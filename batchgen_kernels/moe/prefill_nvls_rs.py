"""NVLS multicast BF16 reduce-scatter workspace for prefill MoE stripes.

Standalone kernel wrapper inside ``batchgen_kernels`` (never imports
``batchgen``). Allocates two symmetric BF16 slots backed by NVSwitch multicast
memory via ``torch.distributed._symmetric_memory`` and runs a CTA-capped
``multimem.ld_reduce`` kernel (FP32 internal accumulation, BF16 output) with
both pre-read and post-read ``mc_barrier_rel_acq`` fences.
"""

from __future__ import annotations

import socket

import torch
import torch.distributed as dist

from batchgen_kernels import load_extension
from batchgen_kernels.common.peer_storage import (
    NvlinkUnavailable,
    _check_peers,
    _collect,
)

_EXTENSION = "batchgen_kernels.moe._C_prefill_nvls_rs"
DEFAULT_MAX_CTAS = 24
MAX_SUPPORTED_CTAS = 256


def _load_ext():
    try:
        return load_extension(_EXTENSION, allow_dev_jit=False)
    except ImportError as exc:
        raise NvlinkUnavailable(
            f"AOT extension {_EXTENSION} is not built: {exc}"
        ) from exc


def _allocate_multicast_buffer(group, device, size_bytes: int):
    """Collectively allocate symmetric memory and verify a multicast VA."""
    import torch.distributed._symmetric_memory as symm

    local = None
    handle = None
    group = dist.group.WORLD if group is None else group

    def allocate(dedicated: bool = False):
        nonlocal local
        if not dedicated and callable(getattr(symm, "empty", None)):
            local = symm.empty((size_bytes,), dtype=torch.uint8, device=device)
        else:
            local = symm._SymmetricMemory.empty_strided_p2p(
                (size_bytes,), (1,), torch.uint8, device
            )

    def rendezvous():
        nonlocal handle
        if callable(getattr(symm, "rendezvous", None)):
            handle = symm.rendezvous(local, group)
        else:
            handle = symm._SymmetricMemory.rendezvous(local, group.group_name)
        mc_ptr = int(getattr(handle, "multicast_ptr", 0) or 0)
        if not mc_ptr:
            raise RuntimeError("symmetric memory has no NVSwitch multicast pointer")
        return int(getattr(handle, "offset", 0))

    try:
        _collect(group, allocate)
        offsets = _collect(group, rendezvous)
        if len(set(offsets)) != 1:
            # Suballocated pool offsets can diverge across ranks; fall back to
            # a dedicated symmetric allocation with uniform offset 0.
            handle = None
            local = None
            _collect(group, lambda: allocate(dedicated=True))
            if len(set(_collect(group, rendezvous))) != 1:
                raise NvlinkUnavailable(
                    "unequal symmetric allocation offsets across ranks"
                )
    except Exception:
        handle = None
        local = None
        raise
    return local, handle


class PrefillNvlsReduceScatterWorkspace:
    """Two-slot symmetric BF16 NVLS reduce-scatter workspace for prefill.

    Construct and close collectively across all ranks in ``group``.
    All ranks must invoke :meth:`reduce_scatter` in the same order with
    identical ``(slot_idx, rows)`` on an ordered stream.
    """

    def __init__(
        self,
        group,
        device,
        max_rows: int,
        hidden_size: int,
        *,
        max_ctas: int = DEFAULT_MAX_CTAS,
    ):
        self.group = group
        self.device = None
        self.rank = -1
        self.world_size = 0
        self.max_rows = int(max_rows)
        self.hidden_size = int(hidden_size)
        self.max_ctas = int(max_ctas)
        self._local = None
        self._multicast_handle = None
        self._native = None
        self._closed = False

        if self.max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")
        if self.hidden_size <= 0 or self.hidden_size % 8 != 0:
            raise ValueError(
                f"hidden_size must be a positive multiple of 8, got {hidden_size}"
            )
        if not 1 <= self.max_ctas <= MAX_SUPPORTED_CTAS:
            raise ValueError(
                f"max_ctas must be in [1, {MAX_SUPPORTED_CTAS}], got {max_ctas}"
            )
        if not dist.is_initialized():
            raise NvlinkUnavailable(
                "distributed process group is not initialized"
            )
        self.world_size = int(dist.get_world_size(group))
        if self.world_size < 2:
            raise NvlinkUnavailable(
                f"NVLS reduce-scatter requires world_size >= 2, got {self.world_size}"
            )
        self.rank = int(dist.get_rank(group))

        def identify():
            dev = torch.device(device)
            if dev.type != "cuda" or not torch.cuda.is_available():
                raise NvlinkUnavailable(
                    f"NVLS reduce-scatter requires a CUDA device, got {device!r}"
                )
            index = torch.cuda.current_device() if dev.index is None else dev.index
            cap = torch.cuda.get_device_capability(index)
            if cap[0] < 9:
                raise NvlinkUnavailable(
                    f"NVLS multimem requires SM90+, got SM{cap[0]}{cap[1]}"
                )
            self.device = torch.device("cuda", index)
            ext = _load_ext()
            ws_type = ext.PrefillNvlsRsWorkspace
            nbytes = int(ws_type.storage_bytes(self.max_rows, self.hidden_size))
            self._type = ws_type
            return (
                socket.gethostname(),
                str(torch.cuda.get_device_properties(index).uuid),
                (self.max_rows, self.hidden_size, self.max_ctas, nbytes),
            )

        peers = _collect(group, identify)

        def validate_topology():
            visible = {
                str(torch.cuda.get_device_properties(i).uuid): i
                for i in range(torch.cuda.device_count())
            }
            _check_peers(peers, visible, self.rank, self.device.index)

        _collect(group, validate_topology)

        nbytes = peers[self.rank][2][-1]
        timeout = (
            dist.constants.default_pg_nccl_timeout
            if dist.get_backend(group) == "nccl"
            else dist.constants.default_pg_timeout
        )
        timeout_ns = int(timeout.total_seconds() * 1_000_000_000)

        try:
            self._local, self._multicast_handle = _allocate_multicast_buffer(
                group, self.device, nbytes
            )

            def initialize():
                mc_ptr = int(self._multicast_handle.multicast_ptr)
                with torch.cuda.device(self.device):
                    self._native = self._type(
                        self._local,
                        mc_ptr,
                        self.rank,
                        self.world_size,
                        self.max_rows,
                        self.hidden_size,
                        self.max_ctas,
                        timeout_ns,
                    )
                    torch.cuda.synchronize(self.device)

            _collect(group, initialize)
        except Exception:
            if self._native is not None:
                self._native.release()
                self._native = None
            self._multicast_handle = None
            self._local = None
            raise

    @property
    def is_closed(self) -> bool:
        return self._closed or self._native is None

    def get_slot(self, slot_idx: int, rows: int) -> torch.Tensor:
        """Return contiguous BF16 view ``[rows, hidden_size]`` of symmetric slot ``slot_idx``."""
        if self.is_closed:
            raise RuntimeError("PrefillNvlsReduceScatterWorkspace is closed")
        if slot_idx not in (0, 1):
            raise ValueError(f"slot_idx must be 0 or 1, got {slot_idx}")
        if not isinstance(rows, int) or not 1 <= rows <= self.max_rows:
            raise ValueError(
                f"rows must be an int in [1, {self.max_rows}], got {rows}"
            )
        return self._native.slot_tensor(slot_idx, rows)

    def reduce_scatter(
        self,
        slot_idx: int,
        rows: int,
        out_shard: torch.Tensor,
        *,
        stream=None,
    ) -> torch.Tensor:
        """Reduce-scatter symmetric BF16 ``slot_idx[:rows]`` into ``out_shard``."""
        if self.is_closed:
            raise RuntimeError("PrefillNvlsReduceScatterWorkspace is closed")
        if slot_idx not in (0, 1):
            raise ValueError(f"slot_idx must be 0 or 1, got {slot_idx}")
        if not isinstance(rows, int) or not 1 <= rows <= self.max_rows:
            raise ValueError(
                f"rows must be an int in [1, {self.max_rows}], got {rows}"
            )
        if rows % self.world_size != 0:
            raise ValueError(
                f"rows ({rows}) must be divisible by world_size ({self.world_size})"
            )
        rows_per_rank = rows // self.world_size
        if (
            not isinstance(out_shard, torch.Tensor)
            or out_shard.dtype != torch.bfloat16
            or tuple(out_shard.shape) != (rows_per_rank, self.hidden_size)
            or not out_shard.is_contiguous()
        ):
            raise ValueError(
                f"out_shard must be contiguous bfloat16 with shape "
                f"({rows_per_rank}, {self.hidden_size}), got "
                f"{getattr(out_shard, 'dtype', None)} {getattr(out_shard, 'shape', None)}"
            )
        if stream is not None:
            with torch.cuda.stream(stream):
                self._native.reduce_scatter(slot_idx, rows, out_shard)
        else:
            self._native.reduce_scatter(slot_idx, rows, out_shard)
        return out_shard

    def close(self) -> None:
        """Idempotent collective teardown releasing all multicast and physical handles."""
        if self._closed:
            return
        self._closed = True
        native = self._native
        handle = self._multicast_handle
        local = self._local
        if native is None and handle is None and local is None:
            return
        if (
            self.device is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "close PrefillNvlsReduceScatterWorkspace after CUDA graph retirement"
                )
            torch.cuda.synchronize(self.device)
        if dist.is_initialized():
            dist.barrier(group=self.group)
        if native is not None:
            native.release()
        self._native = None
        if dist.is_initialized():
            dist.barrier(group=self.group)
        self._multicast_handle = None
        self._local = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        # GC is local and non-collective; finish local device work before
        # dropping the symmetric references.
        if (
            not getattr(self, "_closed", True)
            and getattr(self, "_native", None) is not None
            and getattr(self, "device", None) is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        ):
            try:
                torch.cuda.synchronize(self.device)
            except Exception:
                pass
