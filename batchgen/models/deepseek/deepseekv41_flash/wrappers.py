"""Stage V4.1 attention and grouped MoE weights, or bind a fixed decode shard."""

import torch
from torch import nn

MODULE_CONTRACT = {
    "purpose": "Own phase-local weight buffers and order pinned copies against layer execution.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "_LayerCopies.buffers",
        "_LayerCopies.ready",
        "_LayerCopies.consumed",
        "_LayerCopies.next_layer",
        "_WeightWrapper.resident",
    ),
    "allowed_collaborators": (),
}


class _LayerCopies:
    """Two reusable slots per module kind. Only the copy stream writes a slot."""

    def __init__(self, layers, stream):
        self.layers = layers
        self.stream = stream
        self.buffers = [{}, {}]
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.next_layer = 0
        with torch.cuda.stream(stream):
            for i, weights in enumerate(layers):
                slot = self.buffers[i % 2]
                for name, tensor in weights.items():
                    if (
                        tensor.device.type != "cpu"
                        or not tensor.is_pinned()
                        or not tensor.is_contiguous()
                    ):
                        raise ValueError(
                            f"layer {i} {name} requires contiguous pinned host storage"
                        )
                    if name not in slot:
                        slot[name] = torch.empty_like(
                            tensor, device=stream.device
                        )
                    if (
                        slot[name].shape != tensor.shape
                        or slot[name].dtype != tensor.dtype
                    ):
                        raise ValueError(
                            f"layer {i} {name} disagrees with the streaming buffer"
                        )

    def _prefetch(self, i):
        b = i % 2
        with torch.cuda.stream(self.stream):
            # Waiting on an event before its first record is a CUDA no-op.
            self.stream.wait_event(self.consumed[b])
            for name, tensor in self.layers[i].items():
                self.buffers[b][name].copy_(tensor, non_blocking=True)
            self.ready[b].record(self.stream)

    def run(self, i, module, args, kwargs):
        if i != self.next_layer:
            raise RuntimeError(
                f"expected streamed layer {self.next_layer}, got {i}"
            )
        if i == 0:
            self._prefetch(i)
        if i + 1 < len(self.layers):
            self._prefetch(i + 1)
        b = i % 2
        compute = torch.cuda.current_stream(self.stream.device)
        compute.wait_event(self.ready[b])
        # Compressor/indexer parameters exist only on source layers.
        weights = {name: self.buffers[b][name] for name in self.layers[i]}
        for tensor in weights.values():
            tensor.record_stream(compute)
        try:
            result = module(*args, weights=weights, **kwargs)
        finally:
            self.consumed[b].record(compute)
        self.next_layer = (i + 1) % len(self.layers)
        return result


class _WeightWrapper(nn.Module):
    """A serving module accepts a mapping of relative tensor names via weights."""

    def __init__(self, module, layer_idx, *, resident=None, copies=None):
        super().__init__()
        if (resident is None) == (copies is None):
            raise ValueError(
                "expected exactly one of resident weights and streamed copies"
            )
        self.module = module
        self.layer_idx = layer_idx
        self.resident = resident
        self.copies = copies

    def forward(self, *args, **kwargs):
        if self.resident is not None:
            return self.module(*args, weights=self.resident, **kwargs)
        return self.copies.run(self.layer_idx, self.module, args, kwargs)


class DeepSeekV41FlashAttnWrapper(_WeightWrapper):
    """DP attention, including the layer's optional compressor and indexer."""


class DeepSeekV41FlashExpertWrapper(_WeightWrapper):
    """One grouped MoE call, including the shared expert and local routed experts."""


def bind_layer_weights(model, layers, layout, device):
    """Install wrappers once, before graph capture. No weight copies during replay."""
    if len(model.layers) != len(layers):
        raise ValueError(
            "V4.1 serving model layer count disagrees with checkpoint"
        )
    stream = (
        torch.cuda.Stream(device=device) if layout.phase == "prefill" else None
    )
    for name, wrapper in (
        ("attn", DeepSeekV41FlashAttnWrapper),
        ("ffn", DeepSeekV41FlashExpertWrapper),
    ):
        weights = [layer[name] for layer in layers]
        copies = _LayerCopies(weights, stream) if stream is not None else None
        for i, block in enumerate(model.layers):
            resident = None
            if copies is None:
                resident = {
                    k: v.to(device=device, non_blocking=True)
                    for k, v in weights[i].items()
                }
            wrapped = wrapper(
                getattr(block, name), i, resident=resident, copies=copies
            )
            setattr(block, name, wrapped)
