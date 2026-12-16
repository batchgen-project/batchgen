"""Worker-owned, pre-readiness whole-decoder graphs for V4.1 Flash."""

from copy import copy

import torch

from batchgen.contracts.spec_algorithm import CapturedHiddenStates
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
        "DecodeGraphs.verify_manager",
        "DecodeGraphs.verifiers",
        "_Verifier.batches",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.spec_algorithm",
        "batchgen.cuda_graph.graph_manager",
    ),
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


class _Verifier:
    """Keep graph-produced CSA2 deltas live until acceptance is known."""

    def __init__(self, forward, width, vocab_size, capture_spec):
        self.run, self.width = forward, width
        self.vocab_size, self.capture_spec = vocab_size, capture_spec
        self.batches = {}
        self.specs = {
            name: TensorSpec(("batch_size",), torch.long)
            for name in ("positions", "slots", "widths")
        }
        self.specs["input_ids"] = TensorSpec(("batch_size", width), torch.long)

    def get_static_input_specs(self, bucket_size):
        return self.specs

    def get_static_output_specs(self, bucket_size):
        rows = bucket_size * self.width
        tap = TensorSpec((rows, self.capture_spec.hidden_width), torch.bfloat16)
        return {
            "logits": TensorSpec((rows, self.vocab_size), torch.float32),
            **{f"tap_{i}": tap for i in self.capture_spec.target_layer_ids},
        }

    def forward(self, **inputs):
        batch, logits, taps = self.run(**inputs)
        n = len(inputs["input_ids"])
        if taps.capture_spec != self.capture_spec or tuple(taps) != self.capture_spec.target_layer_ids:
            raise ValueError("invalid V4.1 verify capture spec")
        outputs = {"logits": logits, **{f"tap_{i}": t for i, t in taps.items()}}
        for name, spec in self.get_static_output_specs(n).items():
            if outputs[name].shape != spec.shape or outputs[name].dtype != spec.dtype:
                raise ValueError(f"invalid V4.1 verify output {name}")
        # Capture follows warmup. Hold references to the final graph tensors,
        # including staged_window, compressed pairs, tails and Engram history.
        self.batches[n] = batch
        return outputs


class DecodeGraphs:
    """Only a complete capture can be published. Replay never captures eagerly."""

    def __init__(self, device, vocab_size, *, window_shape=None):
        self.device = torch.device(device)
        self.vocab_size = vocab_size
        self.window_shape = window_shape
        self.manager = self.bucketing = self.specs = None
        self.verify_manager = None
        self.verifiers = {}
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

    def capture_verify(self, width, forward, capture_spec):
        if self.manager is None or self.sealed or self.verify_manager is not None:
            raise RuntimeError("verify capture requires unsealed V4.1 decode graphs")
        if type(width) is not int or width < 1:
            raise ValueError("invalid V4.1 verify width")
        manager = CUDAGraphManager(self.bucketing, device=self.device)
        verifiers = {}
        for q in range(width, 0, -1):
            segment = _Verifier(forward, q, self.vocab_size, capture_spec)
            verifiers[q] = segment
            manager.register_segment(f"verify_{q}", segment)
            manager.prepare_static_inputs(f"verify_{q}", self.bucketing.bucket_sizes)
        manager.warmup_and_capture_all()
        for q, segment in verifiers.items():
            for n in self.bucketing.bucket_sizes:
                if not manager.has_graph(f"verify_{q}", n) or n not in segment.batches:
                    raise RuntimeError("incomplete V4.1 verify graph ladder")
        self.verify_manager, self.verifiers = manager, verifiers

    def release_verify(self):
        self.verify_manager = None
        self.verifiers.clear()

    def seal(self):
        if self.manager is None:
            raise RuntimeError("capture V4.1 graphs before readiness")
        self.sealed = True

    def close(self):
        # Drop the segment's bound forward reference when the phase retires.
        self.release_verify()
        self.manager = self.bucketing = self.specs = None
        self.sealed = True

    def _bucket(self, global_rows, inputs, specs):
        if inputs.keys() != specs.keys():
            raise ValueError("missing or unexpected V4.1 graph inputs")
        n = len(inputs["input_ids"])
        if not n <= global_rows or global_rows <= 0:
            raise ValueError("invalid EP8 batch maximum")
        for key, spec in specs.items():
            value = inputs[key]
            if (
                value.device != self.device
                or value.dtype != spec.dtype
                or value.shape != spec.resolve_shape(n)
            ):
                raise ValueError(f"invalid V4.1 graph input {key}")
        # The manager zero-fills every unused static input suffix and copies
        # only the local rows. All ranks select the same captured EP shape.
        return self.bucketing.get_padded_size(global_rows)

    def replay(self, global_rows, **inputs):
        if self.manager is None:
            raise RuntimeError("V4.1 decode graphs were not prewarmed")
        width = self._bucket(global_rows, inputs, self.specs)
        n = len(inputs["input_ids"])
        result = self.manager.replay("decode", width, **inputs)
        return {key: tensor[:n] for key, tensor in result.items()}

    def replay_verify(self, global_rows, **inputs):
        ids = inputs.get("input_ids")
        if ids is None or ids.ndim != 2:
            raise ValueError("expected verify IDs [B,Q]")
        q = ids.size(1)
        segment = self.verifiers.get(q)
        if segment is None:
            raise RuntimeError(f"uncaptured V4.1 verify width {q}")
        bucket = self._bucket(global_rows, inputs, segment.specs)
        result = self.verify_manager.replay(f"verify_{q}", bucket, **inputs)
        taps = CapturedHiddenStates(
            {i: result[f"tap_{i}"] for i in segment.capture_spec.target_layer_ids},
            capture_spec=segment.capture_spec,
        )
        # Only the transaction's resolved flag is mutable. The worker excludes
        # another replay until this borrow has been committed or aborted.
        return copy(segment.batches[bucket]), result["logits"], taps
