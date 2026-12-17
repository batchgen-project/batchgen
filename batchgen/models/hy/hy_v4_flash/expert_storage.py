"""Rank-local routed expert storage and streamed prefill measurements."""
import logging
from contextlib import nullcontext

import torch

from batchgen.cuda_graph.vmm_arena import VmmArena, _CARVE_ALIGN_BYTES, _round_up


def prepare_host_tensor(name, tensor, device):
    if name.endswith("_scale_inv") and tensor.dtype != torch.float32:
        tensor = tensor.to(dtype=torch.float32)
        if device.type == "cuda":
            tensor = tensor.pin_memory()
    return tensor


class _CpuArena:
    """CPU contract model. Views retain their storage across logical unmaps."""

    def __init__(self, nbytes):
        self.storage = torch.empty(nbytes, dtype=torch.uint8)
        self.offset = 0
        self.is_mapped = False

    def map(self):
        self.is_mapped = True

    def unmap(self):
        self.is_mapped = False

    def carve(self, shape, dtype):
        start = _round_up(self.offset, _CARVE_ALIGN_BYTES)
        self.offset = start + shape.numel() * dtype.itemsize
        return self.storage[start:self.offset].view(dtype).view(shape)


class ResidentExperts:
    """Share one reservation and refill plan across identical resident layouts."""

    def __init__(self, host, device):
        self.device = device
        self.host = host
        self.views = {}
        size = 0
        for layer in host.values():
            for tensor in layer.values():
                size = _round_up(size, _CARVE_ALIGN_BYTES) + tensor.nbytes
        self.stream = torch.cuda.Stream(device=device) if device.type == "cuda" else None
        self.arena = VmmArena(device, size) if self.stream is not None else _CpuArena(size)
        self.resume()

    @torch.inference_mode()
    def resume(self):
        if self.arena.is_mapped:
            return
        self.arena.map()
        try:
            if not self.views:
                self.views = {
                    i: {k: self.arena.carve(t.shape, t.dtype) for k, t in layer.items()}
                    for i, layer in self.host.items()
                }
            with torch.cuda.stream(self.stream) if self.stream is not None else nullcontext():
                for i, layer in self.host.items():
                    for k, source in layer.items():
                        self.views[i][k].copy_(source, non_blocking=True)
            if self.stream is not None:
                torch.cuda.current_stream(self.device).wait_stream(self.stream)
        except Exception:
            self.suspend()
            raise

    def suspend(self):
        if self.arena.is_mapped:
            if self.stream is not None:
                self.stream.synchronize()
                torch.cuda.current_stream(self.device).synchronize()
            self.arena.unmap()


def stream_buffers(template, device):
    def allocate():
        return {k: torch.empty_like(v, device=device) for k, v in template.items()}

    try:
        return [allocate() for _ in range(2)]
    except torch.cuda.OutOfMemoryError:
        if device.type != "cuda":
            raise
    # Drop the failed allocation's traceback before measuring reclaimable HBM.
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info(device)
    layer = sum(t.nbytes for t in template.values())
    if not layer <= free < 2 * layer:
        raise torch.cuda.OutOfMemoryError(
            f"Cannot justify a single streamed layer: free={free}, layer={layer} bytes")
    logging.warning("Flash streamed prefill reduced to one layer: HBM deficit=%d bytes "
                    "(required=%d free=%d)", 2 * layer - free, 2 * layer, free)
    return [allocate()]


class WaveTiming:
    """Read CUDA events only after completion, including at phase drain."""

    def __init__(self, stream):
        self.stream = stream
        self.start = self.record()
        self.waits = []

    def record(self):
        event = torch.cuda.Event(enable_timing=True)
        event.record(self.stream)
        return event

    def wait(self, ready):
        start = self.record()
        self.stream.wait_event(ready)
        self.waits.append((start, self.record()))

    def finish(self):
        self.end = self.record()

    def report(self):
        wait = sum(a.elapsed_time(b) for a, b in self.waits)
        wall = self.start.elapsed_time(self.end)
        logging.info("Flash prefill weight_wait=%.3f ms compute_wall=%.3f ms", wait, wall)
