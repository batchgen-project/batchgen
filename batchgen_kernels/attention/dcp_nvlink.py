"""Ordered, single-node decode collectives over peer-mapped CUDA storage.

Construct collectively before warmup, with one workspace per independent
stream of collectives. All participants submit the same operations and shapes
in the same order. A graph may replay on another stream if ordered after the
previous use. Keep the workspace alive until every referencing graph retires.
Peer CTAs on different ranks must be able to run concurrently.
Outputs are borrowed until the next invocation of the same operation.
"""

from __future__ import annotations

import socket
from importlib import import_module

import torch
import torch.distributed as dist

class NvlinkUnavailable(RuntimeError):
    """A member of the process group cannot participate in CUDA IPC."""


def _exchange(group, value):
    records = [None] * dist.get_world_size(group)
    dist.all_gather_object(records, value, group=group)
    return records


def _check(records):
    for rank, (error, _) in enumerate(records):
        if error is not None:
            raise NvlinkUnavailable(f"rank {rank}: {error}")


def _collect(group, operation):
    try:
        record = (None, operation())
    except Exception as exc:
        record = (f"{type(exc).__name__}: {exc}", None)
    records = _exchange(group, record)
    _check(records)
    return [value for _, value in records]


def _check_peers(records, visible, local_rank, local_device):
    host, _, geometry = records[local_rank]
    for rank, (peer_host, uuid, shape) in enumerate(records):
        if peer_host != host or shape != geometry:
            raise NvlinkUnavailable(
                "IPC requires one host and identical workspace geometry"
            )
        if rank != local_rank:
            ordinal = visible.get(uuid)
            if (
                ordinal is None
                or ordinal == local_device
                or not torch.cuda.can_device_access_peer(local_device, ordinal)
            ):
                raise NvlinkUnavailable(
                    f"no CUDA peer access to group rank {rank}"
                )


class DcpNvlinkWorkspace:
    """Double-buffered staging and fixed-capacity outputs on the current GPU."""

    def __init__(self, group, max_batch, num_heads, head_dim, *, max_width=2048, max_k=2048):
        self._native = None
        self.group = group
        self.rank = dist.get_rank(group)
        self.size = dist.get_world_size(group)
        self.max_batch = max_batch
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_width = max_width
        self.max_k = max_k
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Initialize IPC workspace before CUDA graph capture")

        geometry = (max_batch, num_heads, head_dim, max_width, max_k)

        def identify():
            if not (1 <= self.size <= 8 and 0 < max_batch <= 65535 and num_heads > 0
                    and num_heads % self.size == 0 and head_dim > 0
                    and 0 <= max_width <= 2048 and max_k > 0):
                raise ValueError("unsupported IPC workspace geometry")
            if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
                raise NvlinkUnavailable("requires an SM80+ CUDA device")
            self._ops = import_module("batchgen_kernels.attention._C_dcp_nvlink")
            ordinal = torch.cuda.current_device()
            self.device = torch.device("cuda", ordinal)
            self._visible = {
                str(torch.cuda.get_device_properties(i).uuid): i
                for i in range(torch.cuda.device_count())
            }
            uuid = str(torch.cuda.get_device_properties(ordinal).uuid)
            # All ranks must launch the same CTA ids and agree on their chunk offsets.
            native_geometry = self._ops.storage_geometry(self.size, *geometry)
            return socket.gethostname(), uuid, (geometry, native_geometry)

        peers = _collect(group, identify)
        native = None

        def export():
            nonlocal native
            _check_peers(peers, self._visible, self.rank, self.device.index)

            def empty(n, dtype):
                return torch.empty(n, device=self.device, dtype=dtype)

            self._combined = empty(max_batch * num_heads // self.size * head_dim, torch.bfloat16)
            self._positions = empty(max_batch * max_k, torch.int64)
            self._counts = empty(max_batch, torch.int32)
            self._holders = empty(self.size * max_batch, torch.bool)
            self._present = torch.empty_like(self._holders)
            native = self._ops.Workspace(self.rank, self.size, *geometry)
            return native.handle() if self.size > 1 else b""

        handles = _collect(group, export)

        def connect():
            if self.size > 1:
                native.connect(handles)
            torch.cuda.synchronize(self.device)

        try:
            _collect(group, connect)
        except Exception:
            native.disconnect()
            dist.barrier(group=self.group)
            raise
        self._native = native

    def close(self):
        """Collective teardown after every referencing graph has been retired."""
        if self._native is not None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Cannot close IPC workspace during capture")
            native = self._native
            self._unmap()
            # All importers must close their IPC mappings before any exporter
            # frees its cudaMalloc'd storage on native destruction.
            dist.barrier(group=self.group)
            del native
            self._combined = self._positions = None
            self._counts = self._holders = self._present = None

    def _unmap(self):
        torch.cuda.synchronize(self.device)
        self._native.disconnect()
        self._native = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if getattr(self, "_native", None) is not None:
            # GC is local; close imported peer mappings before freeing local storage.
            self._unmap()

    def _check_open(self):
        if self._native is None:
            raise RuntimeError("IPC workspace is closed")

    def dcp_push_combine(self, local_out, local_lse, holders=None):
        """Merge natural-log partial states. Return a borrowed [B, H/G, D] view."""
        self._check_open()
        b, h, d = local_out.shape
        if not 0 <= b <= self.max_batch or (h, d) != (self.num_heads, self.head_dim):
            raise ValueError("partial attention states exceed prepared geometry")
        result = self._combined[:b * (h // self.size) * d].view(b, h // self.size, d)
        self._ops.dcp_push_combine(self._native, local_out, local_lse, holders, result)
        return result

    def dcp_topk_merge(self, scores, positions, k, interleave, total_seqlen=None):
        """Return borrowed local positions, counts and group-wide winner presence.

        A live local position must map to an unsigned 32-bit global position
        under the group's interleaved page ownership. If supplied, total_seqlen
        must be identical on every peer. Rows of length <= k skip communication.
        """
        self._check_open()
        b, w = scores.shape
        if not (0 <= b <= self.max_batch and w <= self.max_width and 0 <= k <= self.max_k):
            raise ValueError("candidates exceed prepared geometry")
        if positions.dtype not in (torch.int32, torch.int64):
            raise ValueError("positions must be int32 or int64")
        packed = self._positions.view(positions.dtype)[:b * k].view(b, k)
        counts = self._counts[:b]
        holders = self._holders[:self.size * b].view(self.size, b)
        args = (self._native, scores, positions, interleave, packed, counts, holders)
        if total_seqlen is None:
            self._ops.dcp_topk_merge(*args)
        else:
            self._ops.dcp_topk_merge(*args, total_seqlen)
        return packed, counts, holders

    def selection_presence(self, selects_topk, holders, present):
        """Use sparse winner presence only for rows whose indexer selects top-k."""
        result = self._present[:holders.numel()].view_as(holders)
        return torch.where(selects_topk.unsqueeze(0), holders, present, out=result)
