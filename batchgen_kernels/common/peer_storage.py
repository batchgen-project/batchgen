"""Collective setup for CUDA peer mappings used by decode kernels."""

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


def map_peer_storage(group, device, reserve, build):
    """Exchange one IPC lifetime reference per importer. Return exporter and native owner."""
    size = dist.get_world_size(group)
    rank = dist.get_rank(group)
    local = None
    exports = {}

    def export():
        nonlocal local
        local = reserve()
        # PyTorch IPC storage exports include allocator offsets and a
        # separate interprocess lifetime reference for each importer.
        for dst in range(size):
            if dst != rank:
                exports[dst] = local.untyped_storage()._share_cuda_()
        return exports

    def release_unused(handles):
        for handle in handles:
            torch.UntypedStorage._release_ipc_counter_cuda(handle[4], handle[5])

    try:
        handles = _collect(group, export)
    except Exception:
        release_unused(exports.values())
        raise

    imported = set()
    try:
        buffers = []
        for src in range(size):
            if src == rank:
                buffers.append(local)
                continue
            # Map into the CONSUMER'S CUDA context. Device ordinals in an
            # exporting process need not match those in this process.
            handle = handles[src][rank]
            storage = torch.UntypedStorage._new_shared_cuda(
                device.index, *handle[1:]
            )
            imported.add(src)
            buffers.append(
                torch.empty(0, dtype=torch.uint8, device=device).set_(storage)
            )
        native = build(buffers)
        torch.cuda.synchronize(
            device
        )  # All ranks finish initializing flags before any launch.
        error = None
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    status = _exchange(group, (error, imported))
    for dst, handle in exports.items():
        if rank not in status[dst][1]:
            release_unused([handle])
    _check(status)

    return local, native
