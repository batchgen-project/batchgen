"""Worker-owned, pre-readiness whole-decoder graphs for V4.1 Flash."""

import torch

from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CUDAGraphManager,
    TensorSpec,
)

MODULE_CONTRACT = {
    "purpose": "Capture the complete V4.1 decode ladder and reject uncaptured launches.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "DecodeGraphs.manager",
        "DecodeGraphs.bucketing",
        "DecodeGraphs.specs",
        "DecodeGraphs.sealed",
    ),
    "allowed_collaborators": ("batchgen.cuda_graph.graph_manager",),
}


def decode_widths(capacity, requested):
    if type(capacity) is not int or capacity <= 0:
        raise ValueError("expected positive decode capacity")
    if requested is None:
        requested = [
            n for n in BatchSizeBucketing.DEFAULT_BUCKET_SIZES if n < capacity
        ] + [capacity]
    widths = tuple(requested)
    if (
        not widths
        or any(type(n) is not int or n <= 0 for n in widths)
        or tuple(sorted(set(widths))) != widths
        or widths[-1] < capacity
    ):
        raise ValueError("decode buckets must increase and cover max_num_seq")
    return widths


class _Decoder:
    def __init__(self, forward, specs, vocab_size, window_shape):
        self.run = forward
        self.specs = specs
        self.vocab_size = vocab_size
        self.window_shape = window_shape

    def get_static_input_specs(self, bucket_size):
        return self.specs

    def get_static_output_specs(self, bucket_size):
        outputs = {"logits": TensorSpec((bucket_size, self.vocab_size), torch.float32)}
        if self.window_shape is not None:
            outputs["window"] = TensorSpec((bucket_size, *self.window_shape), torch.uint8)
        return outputs

    def forward(self, **inputs):
        result = self.run(**inputs)
        expected = self.get_static_output_specs(len(inputs["input_ids"]))
        if result.keys() != expected.keys() or any(
            result[name].dtype != spec.dtype or result[name].shape != spec.shape
            for name, spec in expected.items()
        ):
            raise ValueError("invalid V4.1 decode logits or KV staging layout")
        return result


class DecodeGraphs:
    """Only a complete capture can be published. Replay never captures eagerly."""

    def __init__(self, device, vocab_size, *, window_shape=None):
        self.device = torch.device(device)
        self.vocab_size = vocab_size
        self.window_shape = window_shape
        self.manager = self.bucketing = self.specs = None
        self.sealed = False

    def capture(self, widths, forward):
        if self.manager is not None or self.sealed:
            raise RuntimeError("cannot recapture V4.1 decode graphs")
        if self.device.type != "cuda":
            raise RuntimeError("V4.1 decode capture requires CUDA")
        bucketing = BatchSizeBucketing(list(decode_widths(1, widths)))
        # Slot zero is the private, never-published warmup/padding slot.
        # Inactive lanes use width zero, including on an empty EP peer.
        specs = {
            key: TensorSpec(("batch_size",), dtype)
            for key, dtype in (
                ("input_ids", torch.int64),
                ("positions", torch.int64),
                ("slots", torch.int64),
                ("active", torch.bool),
            )
        }
        segment = _Decoder(forward, specs, self.vocab_size, self.window_shape)
        manager = CUDAGraphManager(bucketing, device=self.device)
        manager.register_segment("decode", segment)
        manager.prepare_static_inputs("decode", bucketing.bucket_sizes)
        manager.warmup_and_capture_all()
        if not all(manager.has_graph("decode", n) for n in bucketing.bucket_sizes):
            raise RuntimeError("incomplete V4.1 whole-model graph ladder")
        self.bucketing, self.manager, self.specs = bucketing, manager, specs

    def seal(self):
        if self.manager is None:
            raise RuntimeError("capture V4.1 graphs before readiness")
        self.sealed = True

    def close(self):
        # Drop the segment's bound forward reference when the phase retires.
        self.manager = self.bucketing = self.specs = None
        self.sealed = True

    def replay(self, global_rows, **inputs):
        if self.manager is None:
            raise RuntimeError("V4.1 decode graphs were not prewarmed")
        if inputs.keys() != self.specs.keys():
            raise ValueError("missing or unexpected V4.1 graph inputs")
        n = len(inputs["input_ids"])
        if not n <= global_rows or global_rows <= 0:
            raise ValueError("invalid EP8 batch maximum")
        for key, spec in self.specs.items():
            value = inputs[key]
            if (
                value.device != self.device
                or value.dtype != spec.dtype
                or value.shape != spec.resolve_shape(n)
            ):
                raise ValueError(f"invalid V4.1 graph input {key}")
        # The manager zero-fills every unused static input suffix and copies
        # only the local rows. All ranks select the same captured EP shape.
        width = self.bucketing.get_padded_size(global_rows)
        result = self.manager.replay("decode", width, **inputs)
        return {key: tensor[:n] for key, tensor in result.items()}
