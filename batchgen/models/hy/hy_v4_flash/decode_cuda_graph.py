"""Whole-decoder segment for the shared pre-readiness CUDA graph manager."""
import logging
import time

import torch

from batchgen.cuda_graph.graph_manager import BatchSizeBucketing, CUDAGraphManager, TensorSpec


logger = logging.getLogger(__name__)
DECODE_REGIMES = ("dense", "sparse")


class FlashDecodeGraphs:
    """Every capture uses reserved warm-up sequence slots and stable model/cache views."""

    def __init__(self):
        self.manager = None
        self._specs = {}

    def capture(self, examples, forward):
        if self.manager is not None:
            raise RuntimeError("hy_v4_flash refuses CUDA graph capture after readiness")
        if not examples:
            raise ValueError("No Flash decode buckets were supplied")
        start = time.perf_counter()
        device = next(iter(examples.values()))["input_ids"].device
        specs = {}
        for size, buffers in examples.items():
            if (size <= 0 or buffers["input_ids"].shape != (size,) or device.type != "cuda"
                    or any(t.device != device or t.ndim == 0 for t in buffers.values())):
                raise ValueError(f"Invalid hy_v4_flash decode graph inputs for bucket {size}")
            specs[size] = {k: TensorSpec(tuple(v.shape), v.dtype) for k, v in buffers.items()}

        class Segment:
            def __init__(self, regime):
                self.regime = regime

            def get_static_input_specs(self, bucket_size):
                return specs[bucket_size]

            def initialize_static_inputs(self, inputs, bucket_size):
                for name, buf in inputs.items():
                    buf.copy_(examples[bucket_size][name])

            def forward(self, **inputs):
                logits = forward(regime=self.regime, **inputs)
                if logits.dtype != torch.float32 or logits.shape != (inputs["input_ids"].numel(), 120832):
                    raise ValueError("HY4 Flash graph requires FP32 full-vocabulary logits")
                return {"logits": logits}

        manager = CUDAGraphManager(BatchSizeBucketing(sorted(examples)), device=device)
        for regime in DECODE_REGIMES:
            manager.register_segment(regime, Segment(regime))
        manager.warmup_and_capture_all()
        if not all(manager.has_graph(regime, n) for regime in DECODE_REGIMES for n in examples):
            raise RuntimeError("Flash whole-model graph ladder is incomplete")
        self.manager, self.device, self._specs = manager, device, specs
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        if rank == 0:
            logger.info(
                "[HY4_FLASH_DECODE_GRAPH] rank=%d captured whole-model decode ladder "
                "(buckets=%s regimes=%s) in %.2fs",
                rank,
                sorted(examples),
                "+".join(DECODE_REGIMES),
                time.perf_counter() - start,
            )

    def replay(self, *, regime, **inputs):
        size = inputs["input_ids"].numel()
        if self.manager is None or size not in self._specs:
            raise ValueError(f"Uncaptured hy_v4_flash decode bucket {size}")
        specs = self._specs[size]
        if inputs.keys() != specs.keys() or any(
            t.shape != specs[k].shape or t.dtype != specs[k].dtype or t.device != self.device
            for k, t in inputs.items()
        ):
            raise ValueError(f"Decode metadata disagrees with captured bucket {size}")
        return self.manager.replay(regime, size, **inputs)["logits"]
