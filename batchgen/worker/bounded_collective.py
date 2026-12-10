"""Stateless, probe-driven collective waits at decode boundaries.

Host staging follows a bounded current-stream drain. Collective outputs become
host-readable only after Work completion and, on CUDA, an ordered event.
"""

from __future__ import annotations

import datetime
import inspect
import json
import pickle
import time

import torch
import torch.distributed as dist

MODULE_CONTRACT = {
    "purpose": "Bound boundary collectives and CUDA staging with caller-owned deadline/shutdown probes.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
    "reads": (
        "host_tensor.to", "host_tensor.pin_memory", "input_tensor.device", "tensor.device",
        "work.block_current_stream", "work.exception", "work.is_completed", "work.is_success",
        "work.wait",
    ),
    "writes": ("object_list[]",),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "the current CUDA stream drains under the probe before staging host data onto the device.",
        "an explicitly supplied CUDA stream drains under the same probe before its owner frees resources.",
        "async Work errors and stream completion are checked before collective outputs are read on the host.",
    ),
}


class BoundedCollectiveShutdown(RuntimeError):
    pass


def make_wait_probe(phase, *, deadline_check=None, shutdown_probe=None):
    if deadline_check is None and shutdown_probe is None:
        return None

    def probe():
        if shutdown_probe is not None and shutdown_probe():
            return True
        if deadline_check is not None:
            deadline_check(phase)
        return False

    return probe


def check_dist_work_error(work) -> None:
    if not callable(getattr(work, "is_completed", None)) or not work.is_completed():
        return
    if not callable(getattr(work, "is_success", None)):
        if callable(getattr(work, "exception", None)):
            exc = work.exception()
            if exc is not None:
                raise exc
        return
    # PyTorch 2.9 cannot convert Work.exception()'s std::exception_ptr to Python.
    if work.is_success():
        return
    if callable(getattr(work, "wait", None)):
        try:
            work.wait(datetime.timedelta(0))
        except TypeError as wait_error:
            if hasattr(dist, "Work") and isinstance(work, dist.Work):
                raise
            # Only retry doubles whose wait cannot accept a positional timeout.
            try:
                params = inspect.signature(work.wait).parameters.values()
            except (TypeError, ValueError):
                raise wait_error from None
            if any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL)
                   for p in params):
                raise
            work.wait()
    if callable(getattr(work, "exception", None)):
        try:
            exc = work.exception()
        except TypeError as exc:
            raise RuntimeError("distributed collective work failed") from exc
        if isinstance(exc, BaseException):
            raise exc
    raise RuntimeError("distributed collective work failed")


def drain_cuda_stream_bounded(device, *, probe, sleep_s=0.0005, stream=None) -> bool:
    if probe is not None and probe():
        return False
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device) if stream is None else stream)
    while not event.query():
        if probe is not None and probe():
            return False
        time.sleep(sleep_s)
    return True


def poll_dist_work_bounded(work, *, comm_device, probe, sleep_s=0.0005) -> bool:
    if work is None:
        raise RuntimeError("async collective returned no Work handle")
    is_cuda = str(comm_device).startswith("cuda")
    if is_cuda and callable(getattr(work, "block_current_stream", None)):
        work.block_current_stream()
    else:
        while not work.is_completed():
            check_dist_work_error(work)
            if probe is not None and probe():
                return False
            time.sleep(sleep_s)
        check_dist_work_error(work)
        work.wait()
        check_dist_work_error(work)
    if is_cuda:
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(comm_device))
        while not event.query():
            check_dist_work_error(work)
            if probe is not None and probe():
                return False
            time.sleep(sleep_s)
        check_dist_work_error(work)
    return True


def _stage_to_comm_device(host_tensor, comm_device, *, probe) -> torch.Tensor | None:
    if str(comm_device).startswith("cuda"):
        if not drain_cuda_stream_bounded(comm_device, probe=probe):
            return None
        # CPU-only test doubles need no pinning. A real CUDA pinning failure
        # propagates; it must never silently change the production transfer.
        if torch.cuda.is_available() and callable(getattr(host_tensor, "pin_memory", None)):
            host_tensor = host_tensor.pin_memory()
        return host_tensor.to(comm_device, non_blocking=True)
    if probe is not None and probe():
        return None
    return host_tensor.to(comm_device)


def _comm_device(device, group):
    return device if dist.is_initialized() and dist.get_backend(group) == "nccl" else "cpu"


def bounded_barrier(*, device, probe, group=None) -> bool:
    if not dist.is_initialized() or dist.get_world_size(group) <= 1:
        if probe is not None and probe():
            return False
        return True
    comm_device = _comm_device(device, group)
    if str(device).startswith("cuda"):
        if not drain_cuda_stream_bounded(device, probe=probe):
            return False
    elif probe is not None and probe():
        return False
    return poll_dist_work_bounded(
        dist.barrier(group=group, async_op=True), comm_device=comm_device, probe=probe,
    )


def bounded_all_gather_object(
    local_obj, *, world_size, device, probe, group=None, serializer="pickle",
) -> tuple[bool, list]:
    if serializer not in ("pickle", "json"):
        raise ValueError(f"unsupported object serializer: {serializer}")
    if world_size <= 1:
        if probe is not None and probe():
            return False, []
        return True, [local_obj]
    encode = pickle.dumps if serializer == "pickle" else lambda obj: json.dumps(obj).encode("utf-8")
    decode = pickle.loads if serializer == "pickle" else lambda data: json.loads(data.decode("utf-8"))
    payload = b"" if local_obj is None else encode(local_obj)
    comm_device = _comm_device(device, group)
    local_len = _stage_to_comm_device(
        torch.tensor([len(payload)], dtype=torch.int64, device="cpu"), comm_device, probe=probe,
    )
    if local_len is None:
        return False, []
    lengths_out = [torch.empty_like(local_len) for _ in range(world_size)]
    if not poll_dist_work_bounded(
        dist.all_gather(lengths_out, local_len, group=group, async_op=True),
        comm_device=comm_device, probe=probe,
    ):
        return False, []
    lengths = [int(t.item()) for t in lengths_out]
    max_len = max(lengths, default=0)
    if max_len == 0:
        return True, [None] * world_size
    host = torch.zeros(max_len, dtype=torch.uint8, device="cpu")
    if payload:
        host[:len(payload)] = torch.tensor(list(payload), dtype=torch.uint8, device="cpu")
    local_buf = _stage_to_comm_device(host, comm_device, probe=probe)
    if local_buf is None:
        return False, []
    buffers = [torch.empty_like(local_buf) for _ in range(world_size)]
    if not poll_dist_work_bounded(
        dist.all_gather(buffers, local_buf, group=group, async_op=True),
        comm_device=comm_device, probe=probe,
    ):
        return False, []
    return True, [decode(bytes(buf[:n].tolist())) if n else None for buf, n in zip(buffers, lengths)]


def bounded_broadcast_object_list(object_list, *, src=0, rank, device, probe, group=None) -> bool:
    if not dist.is_initialized() or dist.get_world_size(group) <= 1:
        if probe is not None and probe():
            return False
        return True
    payload = pickle.dumps(object_list) if rank == src else b""
    comm_device = _comm_device(device, group)
    length = _stage_to_comm_device(
        torch.tensor([len(payload)], dtype=torch.int64, device="cpu"), comm_device, probe=probe,
    )
    if length is None:
        return False
    if not poll_dist_work_bounded(
        dist.broadcast(length, src=src, group=group, async_op=True),
        comm_device=comm_device, probe=probe,
    ):
        return False
    host = torch.zeros(int(length.item()), dtype=torch.uint8, device="cpu")
    if payload:
        host[:] = torch.tensor(list(payload), dtype=torch.uint8, device="cpu")
    buffer = _stage_to_comm_device(host, comm_device, probe=probe)
    if buffer is None:
        return False
    if not poll_dist_work_bounded(
        dist.broadcast(buffer, src=src, group=group, async_op=True),
        comm_device=comm_device, probe=probe,
    ):
        return False
    object_list[:] = pickle.loads(bytes(buffer.tolist()))
    return True


def bounded_all_reduce(tensor, *, op, probe, group=None) -> bool:
    if str(tensor.device).startswith("cuda"):
        if not drain_cuda_stream_bounded(tensor.device, probe=probe):
            return False
    elif probe is not None and probe():
        return False
    return poll_dist_work_bounded(
        dist.all_reduce(tensor, op=op, group=group, async_op=True),
        comm_device=tensor.device, probe=probe,
    )


def bounded_all_gather(output_tensors, input_tensor, *, probe, group=None) -> bool:
    if str(input_tensor.device).startswith("cuda"):
        if not drain_cuda_stream_bounded(input_tensor.device, probe=probe):
            return False
    elif probe is not None and probe():
        return False
    return poll_dist_work_bounded(
        dist.all_gather(output_tensors, input_tensor, group=group, async_op=True),
        comm_device=input_tensor.device, probe=probe,
    )
