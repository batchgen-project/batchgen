"""Stage V4.1 attention and grouped MoE weights, or bind a fixed decode shard."""

import torch
from torch import nn

from batchgen.cuda_graph.vmm_arena import VmmArena

from .serving_fp4_moe import DeepSeekV41FP4MoEBackend
from .serving_mxfp8 import interleave_mx_scales

MODULE_CONTRACT = {
    "purpose": "Own phase-local weight buffers and order pinned copies against layer execution.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "_LayerCopies.buffers",
        "_LayerCopies.ready",
        "_LayerCopies.consumed",
        "_LayerCopies.next_layer",
        "_LayerCopies.packed",
        "_LayerCopies.backends",
        "_WeightWrapper.resident",
        "ResidentExperts.arena",
        "ResidentExperts.copies",
        "ResidentExperts.backends",
    ),
    "allowed_collaborators": (
        "batchgen.cuda_graph.vmm_arena",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
    ),
}


def _expert_views(weights, allocate):
    """Point the per-expert DMA destinations directly into grouped matrices."""
    ids = sorted(
        int(k.split(".")[1])
        for k in weights
        if k.startswith("experts.") and k.endswith(".w1.weight")
    )
    if not ids or ids != list(range(ids[0], ids[0] + len(ids))):
        raise ValueError("expected one contiguous expert shard")
    views, packed = {}, []
    for projections in (("w1", "w3"), ("w2",)):
        for kind in ("weight", "scale"):
            first = weights[f"experts.{ids[0]}.{projections[0]}.{kind}"]
            n, k = first.shape
            matrix = allocate((len(ids), len(projections) * n, k), torch.uint8)
            packed.append(matrix)
            for j, expert in enumerate(ids):
                for i, proj in enumerate(projections):
                    key = f"experts.{expert}.{proj}.{kind}"
                    src = weights[key]
                    if src.shape != (n, k) or src.dtype != torch.uint8:
                        raise ValueError(f"invalid published FP4 tensor {key}")
                    views[key] = matrix[j, i * n : (i + 1) * n]
    if views.keys() != {k for k in weights if k.startswith("experts.")}:
        raise ValueError("incomplete packed expert mapping")
    return tuple(packed), views


def _pack_dense_scales(resident, device):
    """Cache FlashInfer tiles once per resident layer, before graph capture."""
    if torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] == 12:
        for name, scale in resident.items():
            if name.endswith(".scale") and scale.ndim == 2:
                resident[name] = interleave_mx_scales(scale, block_rows=32)
    return resident


class ResidentExperts:
    """Drop the physical EP shard at suspend while keeping graph addresses."""

    def __init__(self, device, layers):
        self.device = device
        size = sum(
            t.nbytes
            for layer in layers
            for k, t in layer.items()
            if k.startswith("experts.")
        )
        # All four packed matrix sizes are multiples of VmmArena's alignment.
        self.arena = VmmArena(device, size, chunk_bytes=512 << 20)
        self.arena.map()
        self.copies = []
        self.backends = []

    def bind(self, module, weights):
        packed, views = _expert_views(weights, self.arena.carve)
        for key, dst in views.items():
            src = weights[key]
            if not src.is_pinned() or not src.is_contiguous():
                raise ValueError(f"{key} requires contiguous pinned storage")
            dst.copy_(src, non_blocking=True)
            self.copies.append((dst, src))
        module.bind_resident(packed)
        self.backends.append(module.backend)
        resident = {
            name: src.to(device=self.device, non_blocking=True)
            for name, src in weights.items()
            if name not in views
        }
        projections = ("shared_experts.w1.", "shared_experts.w3.")
        if all(p + kind in resident for p in projections for kind in ("weight", "scale")):
            for kind in ("weight", "scale"):
                resident["shared_experts.w13." + kind] = torch.cat(
                    [resident.pop(p + kind) for p in projections], dim=0
                )
        return _pack_dense_scales(resident, self.device)

    def suspend(self):
        if self.arena.is_mapped:
            # Phase boundary. Graph work must finish before cuMemUnmap.
            torch.cuda.synchronize(self.device)
            self.arena.unmap()

    def resume(self):
        if self.arena.is_mapped:
            return
        self.arena.map()
        for dst, src in self.copies:
            dst.copy_(src, non_blocking=True)
        for backend in self.backends:
            backend.restore_layout()
        # Finish phase-entry DMA and repacking before the first decode step.
        torch.cuda.synchronize(self.device)


class _LayerCopies:
    """Two reusable slots per module kind. Only the copy stream writes a slot."""

    def __init__(self, layers, stream, *, group_experts=False):
        self.layers = layers
        self.stream = stream
        self.group_experts = group_experts
        self.buffers = self.packed = None
        self.resume()

    def suspend(self):
        """Streamed slots have no captured addresses and can be released."""
        if self.buffers is None:
            return
        self.stream.synchronize()
        for event in self.consumed:
            event.synchronize()
        self.buffers = self.packed = None
        self.backends = None
        self.ready = self.consumed = None
        if torch.cuda.is_available() and self.stream.device.type == "cuda":
            # Decode remaps its VMM arenas before the primary KV pool returns.
            with torch.cuda.device(self.stream.device):
                torch.cuda.empty_cache()

    def resume(self):
        if self.buffers is not None:
            return
        stream = self.stream
        self.buffers = [{}, {}]
        self.packed = [None, None]
        self.backends = [None, None]
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.consumed = [torch.cuda.Event(), torch.cuda.Event()]
        self.next_layer = 0
        with torch.cuda.stream(stream):
            for i, weights in enumerate(self.layers):
                slot = self.buffers[i % 2]
                if self.group_experts and self.packed[i % 2] is None:
                    self.packed[i % 2], views = _expert_views(
                        weights,
                        lambda shape, dtype: torch.empty(
                            shape, dtype=dtype, device=stream.device
                        ),
                    )
                    slot.update(views)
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
            if (self.packed[b] is not None and self.stream.device.type == "cuda"
                    and torch.cuda.get_device_capability(self.stream.device)[0] == 9):
                # Slot addresses are stable across copies. Refresh the in-place
                # Marlin layout only after the previous consumer has finished.
                if self.backends[b] is None:
                    self.backends[b] = DeepSeekV41FP4MoEBackend.from_packed(
                        *self.packed[b], prepare_humming=False
                    )
                else:
                    self.backends[b].restore_layout()
            self.ready[b].record(self.stream)

    def run(self, i, module, args, kwargs):
        if self.buffers is None:
            raise RuntimeError("V4.1 streamed weight slots are suspended")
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
        weights = {
            name: self.buffers[b][name]
            for name in self.layers[i]
            if self.packed[b] is None or not name.startswith("experts.")
        }
        for tensor in weights.values():
            tensor.record_stream(compute)
        if self.packed[b] is not None:
            weights["packed"] = self.packed[b]
            if self.backends[b] is not None:
                weights["backend"] = self.backends[b]
            for tensor in self.packed[b]:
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
        grouped = name == "ffn" and hasattr(model.layers[0].ffn, "bind_resident")
        copies = (
            _LayerCopies(weights, stream, group_experts=grouped)
            if stream is not None
            else None
        )
        if grouped and copies is None:
            model.expert_store = ResidentExperts(
                device, [*weights, *model.draft_expert_weights]
            )
            model.bind_draft_experts()
        for i, block in enumerate(model.layers):
            resident = None
            if grouped and copies is None:
                resident = model.expert_store.bind(block.ffn, weights[i])
            elif copies is None:
                resident = {
                    k: v.to(device=device, non_blocking=True)
                    for k, v in weights[i].items()
                }
                if name == "attn":
                    projections = ("wq_a.", "wkv.")
                    kinds = ("weight", "scale")
                    if all(p + kind in resident for p in projections for kind in kinds):
                        for kind in kinds:
                            resident["wqkv_a." + kind] = torch.cat(
                                [resident.pop(p + kind) for p in projections], dim=0
                            )
                    _pack_dense_scales(resident, device)
            wrapped = wrapper(
                getattr(block, name), i, resident=resident, copies=copies
            )
            setattr(block, name, wrapped)
