"""GLM-5 decode CUDA graph segment.

This production whole-model path captures the existing GLM-5 decode forward as
one CUDA graph for stable, globally bucketed decode batches. It deliberately keeps
host KV offload outside the graph by redirecting per-layer decode KV callbacks
to static GPU buffers during capture; the worker stages and appends those
buffers after replay.

The segment is intentionally strict: when selected by the server CUDA graph
policy it must either replay a valid whole-model graph or surface a clear
runtime error. Padded rows use explicit -1 slot sentinels so all ranks can
participate in NCCL graph capture/replay even when a rank has no local rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Dict, Iterable

import torch

from batchgen.cuda_graph.graph_manager import TensorSpec
from .spec_seam import validate_capture_layers
from batchgen.models.wrappers import AttnWrapperBase, phase_state
# Phase C: GLM-5-specific ClassVars (_dsa_short_count, glm5_decode_*_slot_indices)
# moved from AttnWrapperBase to GLM5AttnWrapper per audit §A finding #8.
from batchgen.models.glm.glm5.wrappers import GLM5AttnWrapper


class Glm5WholeModelSegment:
    """Graph-capturable GLM-5 decode forward for global padded buckets."""

    def __init__(
        self,
        *,
        model,
        device: torch.device,
        world_size: int,
        max_pages_per_seq: int,
        max_aux_pages_per_seq: int,
        vocab_size: int,
        hidden_size: int,
        max_bucket_size: int,
        max_seqlen: int,
        include_embedding: bool = True,
        include_lm_head: bool = True,
        compare_probe_layers: Iterable[int] | None = None,
        capture_layer_indices: tuple[int, ...] = (),
        layer_segments: Iterable[object] | None = None,
        aux_kv_staging_dtype: torch.dtype = torch.bfloat16,
        stage_kv_for_offload: bool = True,
    ) -> None:
        if not include_embedding:
            raise NotImplementedError(
                "GLM-5 whole-model graph currently captures input_ids -> embedding; "
                "hidden-state input will be added with the padded-slot hardening pass"
            )
        if not include_lm_head:
            raise NotImplementedError(
                "GLM-5 whole-model graph currently returns logits; hidden-state "
                "output will be added with the padded-slot hardening pass"
            )
        if max_pages_per_seq <= 0:
            raise ValueError("max_pages_per_seq must be positive")
        if max_aux_pages_per_seq <= 0:
            raise ValueError("max_aux_pages_per_seq must be positive")
        if max_bucket_size <= 0:
            raise ValueError("max_bucket_size must be positive")
        if max_seqlen <= 0:
            raise ValueError("max_seqlen must be positive")
        if world_size <= 0:
            raise ValueError("world_size must be positive")

        self.model = model
        self.device = device
        self.world_size = int(world_size)
        self.max_pages_per_seq = int(max_pages_per_seq)
        self.max_aux_pages_per_seq = int(max_aux_pages_per_seq)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.max_bucket_size = int(max_bucket_size)
        self.max_seqlen = int(max_seqlen)
        self.include_embedding = bool(include_embedding)
        self.include_lm_head = bool(include_lm_head)

        layers = getattr(getattr(model, "model", None), "layers", None)
        if layers is None:
            raise ValueError("Glm5WholeModelSegment requires model.model.layers")
        self.num_layers = len(layers)
        if self.num_layers <= 0:
            raise ValueError("Glm5WholeModelSegment requires at least one decoder layer")
        probes = sorted({int(layer_idx) for layer_idx in (compare_probe_layers or [])})
        invalid_probes = [layer_idx for layer_idx in probes if layer_idx < 0 or layer_idx >= self.num_layers]
        if invalid_probes:
            raise ValueError(
                f"GLM-5 whole-model probe layers out of range: {invalid_probes}; "
                f"num_layers={self.num_layers}"
            )
        validate_capture_layers(capture_layer_indices, self.num_layers)
        self.capture_layer_indices = capture_layer_indices
        self.compare_probe_layers = tuple(probes)
        self._compare_probe_layer_set = set(self.compare_probe_layers)
        self.layer_segments = list(layer_segments or [])
        if self.layer_segments and len(self.layer_segments) != self.num_layers:
            raise ValueError(
                "GLM-5 whole-model graph layer_segments length must match "
                f"num_layers={self.num_layers}, got {len(self.layer_segments)}"
            )

        attn0 = layers[0].self_attn.module
        indexer0 = getattr(attn0, "indexer", None)
        if indexer0 is None:
            raise ValueError("GLM-5 whole-model graph requires DSA indexer modules")
        self.primary_kv_dim = int(attn0.kv_lora_rank + attn0.qk_rope_head_dim)
        self.aux_kv_dim = int(indexer0.index_head_dim)
        self.index_topk = int(indexer0.index_topk)
        # The aux KV stream need not share the primary's element type: GLM-5.2
        # stages its indexer keys as e4m3 bytes (one fp32 scale per token
        # alongside), everything else stages bf16. Staging the FP8 stream in
        # bf16 would requantize it on the clone, so the dtype is explicit and
        # anything else is rejected here.
        if aux_kv_staging_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError(
                "aux_kv_staging_dtype must be torch.bfloat16 or "
                f"torch.float8_e4m3fn, got {aux_kv_staging_dtype}"
            )
        self.aux_kv_staging_dtype = aux_kv_staging_dtype
        self.aux_kv_is_page_split = aux_kv_staging_dtype is torch.float8_e4m3fn
        # Diagnostic switch: with staging off, capture installs no KV append
        # callbacks and no staging buffers exist, so decode tokens are never
        # appended to host KV. Features reading decode-token host KV
        # (migration, recovery) must not run with this off.
        self.stage_kv_for_offload = bool(stage_kv_for_offload)

        self._kv_buffers: list[dict[str, torch.Tensor | None]] | None = None
        self._aux_kv_buffers: list[dict[str, torch.Tensor | None]] | None = None
        self._kv_key_buffer: torch.Tensor | None = None
        self._aux_kv_key_buffer: torch.Tensor | None = None
        # Page-split aux only: one fp32 scale per (layer, row), staged next to
        # the quantized keys because the host region needs both or neither.
        self._aux_kv_scale_buffer: torch.Tensor | None = None
        self.primary_kv_offload_buffers: list[dict[str, torch.Tensor | None]] | None = None
        self.aux_kv_offload_buffers: list[dict[str, torch.Tensor | None]] | None = None
        self._no_v_cache = True
        self._capture_inputs: dict[str, torch.Tensor] | None = None
        # Capture inputs that have no static buffer (host-resident embed:
        # `input_ids`, used only to derive the capture-time embedding rows).
        self._capture_only_inputs: frozenset[str] = frozenset()
        self._capture_dsa_short_count: int | None = None
        # Decode criticality probe (criticality_probe.py). None, the default,
        # adds nothing to the captured graph.
        self.criticality_probe = None

    @property
    def embed_is_host_resident(self) -> bool:
        """True when ``embed_tokens`` keeps its table in host memory.

        A captured graph cannot gather from host memory, so in this mode the
        embedding lookup moves out of capture: the graph takes the step's
        already-gathered rows through the ``inputs_embeds`` static buffer (see
        ``Glm5CudaGraphAdapter.prepare_replay_inputs``).
        """
        embed = getattr(getattr(self.model, "model", None), "embed_tokens", None)
        return bool(getattr(embed, "host_resident", False))

    def set_capture_inputs(self, **inputs: torch.Tensor) -> None:
        specs = set(self.get_static_input_specs(self.max_bucket_size))
        # Host-resident embed: ``input_ids`` is a capture-only input (it has no
        # static buffer) from which ``initialize_static_inputs`` derives the
        # embedding rows, so warmup stays numerically identical to the
        # device-resident build. ``inputs_embeds`` is correspondingly optional.
        capture_only = {"input_ids"} if self.embed_is_host_resident else set()
        accepted = specs | capture_only
        required = accepted - {"inputs_embeds"}
        missing = required - set(inputs)
        if missing:
            raise ValueError(f"missing GLM-5 whole-model capture inputs: {sorted(missing)}")
        unknown = set(inputs) - accepted
        if unknown:
            raise ValueError(f"unknown GLM-5 whole-model capture inputs: {sorted(unknown)}")
        self._capture_inputs = dict(inputs)
        self._capture_only_inputs = frozenset(capture_only)

    def initialize_static_inputs(
        self,
        static_inputs: Mapping[str, torch.Tensor],
        bucket_size: int,
    ) -> None:
        if self._capture_inputs is None:
            raise RuntimeError(
                "GLM-5 whole-model graph capture requires runtime inputs so warmup "
                "does not mutate real KV cache with fill-value positions"
            )
        input_specs = self.get_static_input_specs(bucket_size)
        for name, target in static_inputs.items():
            spec = input_specs.get(name)
            if spec is not None:
                target.fill_(spec.fill_value)

        for name, source in self._capture_inputs.items():
            if name in self._capture_only_inputs:
                continue
            target = static_inputs[name]
            if name == "rank_token_counts":
                if tuple(source.shape) != tuple(target.shape):
                    raise ValueError(
                        f"GLM-5 whole-model capture input {name} shape {tuple(source.shape)} "
                        f"does not match static shape {tuple(target.shape)} for bucket {bucket_size}"
                    )
                target.copy_(source.to(device=target.device, dtype=target.dtype), non_blocking=True)
                continue
            if source.shape[0] > target.shape[0]:
                raise ValueError(
                    f"GLM-5 whole-model capture input {name} batch dim {source.shape[0]} "
                    f"exceeds static shape {tuple(target.shape)} for bucket {bucket_size}"
                )
            if source.shape[1:] != target.shape[1:]:
                raise ValueError(
                    f"GLM-5 whole-model capture input {name} trailing shape "
                    f"{tuple(source.shape[1:])} does not match static shape "
                    f"{tuple(target.shape[1:])} for bucket {bucket_size}"
                )
            if source.shape[0] > 0:
                target[: source.shape[0]].copy_(
                    source.to(device=target.device, dtype=target.dtype),
                    non_blocking=True,
                )
        if self.embed_is_host_resident and "inputs_embeds" not in self._capture_inputs:
            # Warmup must see the SAME hidden states the device-resident build
            # saw for these ids: warmup runs the real model over real slots, so
            # feeding a zero-filled embeds buffer here would write KV derived
            # from zeros into live pages.
            embeds_target = static_inputs.get("inputs_embeds")
            ids = self._capture_inputs.get("input_ids")
            if embeds_target is None or ids is None:
                raise RuntimeError(
                    "host-resident embed_tokens capture needs the 'inputs_embeds' "
                    "static buffer and the capture-only 'input_ids'"
                )
            rows = int(ids.shape[0])
            if rows > embeds_target.shape[0]:
                raise ValueError(
                    f"GLM-5 whole-model capture input_ids batch dim {rows} exceeds "
                    f"static inputs_embeds shape {tuple(embeds_target.shape)}"
                )
            if rows:
                embeds_target[:rows].copy_(
                    self.model.model.embed_tokens(ids).to(dtype=embeds_target.dtype),
                    non_blocking=True,
                )
        cache_seqlens = static_inputs.get("cache_seqlens")
        primary_slot_indices = static_inputs.get("primary_slot_indices")
        if cache_seqlens is not None and primary_slot_indices is not None:
            valid_rows = primary_slot_indices >= 0
            self._capture_dsa_short_count = int(
                ((cache_seqlens <= self.index_topk) & valid_rows).sum().item()
            )

    def setup_static_buffers(self, bucket_size: int) -> None:
        if bucket_size > self.max_bucket_size:
            raise ValueError(
                f"bucket_size {bucket_size} exceeds max_bucket_size {self.max_bucket_size}"
            )
        if self.stage_kv_for_offload and (
            self._kv_buffers is None or self._aux_kv_buffers is None
        ):
            alloc_size = self.max_bucket_size
            self._kv_key_buffer = torch.zeros(
                self.num_layers,
                alloc_size,
                1,
                1,
                self.primary_kv_dim,
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._aux_kv_key_buffer = torch.zeros(
                self.num_layers,
                alloc_size,
                1,
                1,
                self.aux_kv_dim,
                dtype=self.aux_kv_staging_dtype,
                device=self.device,
            )
            self._aux_kv_scale_buffer = (
                torch.zeros(
                    self.num_layers,
                    alloc_size,
                    dtype=torch.float32,
                    device=self.device,
                )
                if self.aux_kv_is_page_split
                else None
            )
            self._kv_buffers = [
                {"key": self._kv_key_buffer[layer_idx], "value": None}
                for layer_idx in range(self.num_layers)
            ]
            self._aux_kv_buffers = [
                {
                    "key": self._aux_kv_key_buffer[layer_idx],
                    "value": None,
                    "scale": (
                        None
                        if self._aux_kv_scale_buffer is None
                        else self._aux_kv_scale_buffer[layer_idx]
                    ),
                }
                for layer_idx in range(self.num_layers)
            ]
            self.primary_kv_offload_buffers = self._kv_buffers
            self.aux_kv_offload_buffers = self._aux_kv_buffers
            # Must precede every layer segment's own static setup below: the
            # segments bind their host-append output buffers there, and the
            # whole point is that they bind THESE slices instead of private
            # ones, so the fresh rows are already staged when the graph ends.
            self._install_layer_host_kv_staging()
        for layer_segment in self.layer_segments:
            setup = getattr(layer_segment, "setup_static_buffers", None)
            if setup is not None:
                setup(bucket_size)

    def _install_layer_host_kv_staging(self) -> None:
        """Hand each layer segment its row of the staging buffers.

        The producing kernels already write every fresh decode row to a static
        address -- the primary rows through the fused norm+rope launch's ``out=``
        target, a page-split layer's aux rows through the fused writer's
        ``k_fp8_out``/``scales_out``. Pointing those targets at the staging
        buffers makes the staging copies that used to follow them pure
        self-copies, so the captured graph loses them entirely and the bytes
        ``stage_post_graph_kv`` reads are identical by construction.

        A layer segment that cannot take the slices would keep its private
        buffers and leave its staging rows permanently stale, which the offload
        path cannot distinguish from real decode KV, so it fails loud here
        rather than shipping a layer's worth of stale host KV.
        """

        if self._kv_buffers is None:
            raise RuntimeError("GLM-5 whole-model graph KV buffers are not initialized")
        for layer_idx, layer_segment in enumerate(self.layer_segments):
            install = getattr(layer_segment, "set_host_kv_staging", None)
            if install is None:
                raise RuntimeError(
                    "GLM-5 whole-model graph stages decode host KV by binding "
                    "each layer segment's host-append outputs to its staging "
                    f"slice, so layer {layer_idx} "
                    f"({type(layer_segment).__name__}) must expose "
                    "set_host_kv_staging"
                )
            writes_aux = bool(getattr(layer_segment, "WRITES_AUX_HOST_KV", False))
            aux_buffers = self._aux_kv_buffers[layer_idx] if writes_aux else None
            install(
                key=self._kv_buffers[layer_idx]["key"],
                aux_key=None if aux_buffers is None else aux_buffers["key"],
                aux_scale=None if aux_buffers is None else aux_buffers.get("scale"),
            )

    def set_criticality_probe(self, probe) -> None:
        """Hand every layer segment the decode criticality probe.

        Must run before warmup and capture: the probe's spin nodes are issued
        by the segments' forward, so a graph captured before this call has
        none. The layer segments pass it on to their attention and MoE
        segments, and the NCCL MoE path refuses it there.
        """

        if probe is not None:
            if not self.layer_segments:
                raise RuntimeError(
                    "GLM-5 decode criticality probe marks sites inside the "
                    "layer segments, but this whole-model segment composes none"
                )
            probe.validate_num_layers(self.num_layers)
        for layer_idx, layer_segment in enumerate(self.layer_segments):
            install = getattr(layer_segment, "set_criticality_probe", None)
            if install is None:
                raise RuntimeError(
                    "GLM-5 decode criticality probe is installed per layer "
                    f"segment, so layer {layer_idx} "
                    f"({type(layer_segment).__name__}) must expose "
                    "set_criticality_probe"
                )
            install(probe)
        self.criticality_probe = probe

    def release_static_buffers(self, bucket_size: int) -> None:
        for layer_segment in self.layer_segments:
            release = getattr(layer_segment, "release_static_buffers", None)
            if release is not None:
                release(bucket_size)
            # Drop the staging references too, or the layer segments pin the
            # buffers this method is about to release.
            uninstall = getattr(layer_segment, "set_host_kv_staging", None)
            if uninstall is not None:
                uninstall(key=None)
        self._kv_buffers = None
        self._aux_kv_buffers = None
        self._kv_key_buffer = None
        self._aux_kv_key_buffer = None
        self._aux_kv_scale_buffer = None
        self.primary_kv_offload_buffers = None
        self.aux_kv_offload_buffers = None
        self._capture_inputs = None
        self._capture_dsa_short_count = None

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        specs = {
            "input_ids": TensorSpec(("batch_size", 1), torch.int64, fill_value=0),
            "cache_seqlens": TensorSpec(
                ("batch_size",), torch.int32, fill_value=float(self.max_seqlen)
            ),
            "position_ids": TensorSpec(("batch_size", 1), torch.int64, fill_value=0),
            "primary_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=-1),
            "aux_slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=-1),
            "rank_token_counts": TensorSpec((self.world_size,), torch.int64, fill_value=0),
        }
        if self.embed_is_host_resident:
            # Address-stable landing buffer for the out-of-capture host gather,
            # and `input_ids` drops out of the static set on purpose: a caller
            # that still replays by ids (the legacy non-adapter decode branch)
            # would otherwise replay LAST step's embedding rows, which is
            # silent corruption. Without the buffer it gets a loud KeyError
            # from the graph manager instead.
            specs.pop("input_ids")
            specs["inputs_embeds"] = TensorSpec(
                ("batch_size", 1, self.hidden_size), torch.bfloat16, fill_value=0
            )
        if self.layer_segments:
            specs["num_valid_tokens"] = TensorSpec(
                (1,), torch.int32, fill_value=float(bucket_size)
            )
        return specs

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        specs = {
            "hidden_states": TensorSpec(("batch_size", self.hidden_size), torch.bfloat16),
            "logits": TensorSpec(("batch_size", self.vocab_size), torch.bfloat16),
        }
        for layer_idx in self.compare_probe_layers:
            specs[self._probe_output_name(layer_idx)] = TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            )
        # A speculative bucket counts flattened query rows N = B*(K+1).
        for layer_idx in self.capture_layer_indices:
            specs[f"capture_layer_{layer_idx:03d}_hidden"] = TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            )
        return specs

    def _copy_primary_kv(self, layer_idx: int, k_tensor: torch.Tensor, _v_tensor=None) -> None:
        if self._kv_buffers is None:
            raise RuntimeError("GLM-5 whole-model graph KV buffers are not initialized")
        k_tensor = self._normalize_k_tensor(k_tensor, self.primary_kv_dim)
        self._kv_buffers[int(layer_idx)]["key"][: k_tensor.shape[0]].copy_(k_tensor)

    def _copy_aux_kv(
        self,
        layer_idx: int,
        k_tensor: torch.Tensor,
        _v_tensor=None,
        scale_tensor: torch.Tensor | None = None,
    ) -> None:
        """Stage one layer's indexer keys (and their scales) for host offload.

        Bound as ``kv_append_callback_aux`` for the capture/replay window, so
        it takes the same optional trailing scales the real callback takes: a
        page-split FP8 aux stream must carry them, and an AoS stream must not.
        """

        if self._aux_kv_buffers is None:
            raise RuntimeError("GLM-5 whole-model graph aux KV buffers are not initialized")
        k_tensor = self._normalize_k_tensor(k_tensor, self.aux_kv_dim)
        self._aux_kv_buffers[int(layer_idx)]["key"][: k_tensor.shape[0]].copy_(k_tensor)
        scale_buffer = self._aux_kv_buffers[int(layer_idx)].get("scale")
        if (scale_tensor is None) != (scale_buffer is None):
            raise RuntimeError(
                "GLM-5 whole-model graph aux KV staging expects per-token "
                "scales exactly when the aux stream is page-split FP8 "
                f"(got scales={scale_tensor is not None}, "
                f"page_split={scale_buffer is not None})"
            )
        if scale_tensor is not None:
            scale_flat = scale_tensor.reshape(-1)
            scale_buffer[: scale_flat.shape[0]].copy_(scale_flat)

    @staticmethod
    def _normalize_k_tensor(k_tensor: torch.Tensor, expected_dim: int) -> torch.Tensor:
        if k_tensor.dim() == 3:
            k_tensor = k_tensor.unsqueeze(2)
        if k_tensor.dim() != 4:
            raise RuntimeError(
                f"GLM-5 whole-model graph expected 3-D/4-D KV tensor, got {tuple(k_tensor.shape)}"
            )
        if k_tensor.shape[-1] != expected_dim:
            raise RuntimeError(
                f"GLM-5 whole-model graph KV dim mismatch: got {k_tensor.shape[-1]}, "
                f"expected {expected_dim}"
            )
        return k_tensor

    def _set_moe_bucket_state(self, bucket_size: int, rank_token_counts: torch.Tensor) -> None:
        from batchgen.models.glm.glm5.model import Glm5MoE

        Glm5MoE._rank_token_counts = rank_token_counts
        for layer in self.model.model.layers:
            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, Glm5MoE):
                mlp.set_num_tokens_per_rank(int(bucket_size))

    @staticmethod
    def _probe_output_name(layer_idx: int) -> str:
        return f"probe_layer_{int(layer_idx):03d}_hidden"

    def _run_row_validity_prologues(
        self,
        bucket_size: int,
        *,
        cache_seqlens: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        position_ids: torch.Tensor,
        num_valid_tokens: torch.Tensor | None,
    ) -> tuple[tuple, ...]:
        """Compute the layer-invariant row-validity statics ONCE per step.

        Each attention segment used to derive the validity mask and its safe
        index/seqlen buffers itself, from inputs this method hands every layer
        unchanged -- so the identical values were recomputed once per layer.
        The layers of a variant already SHARE one buffer set, so the values
        land in the same tensors either way; running the prologue here, before
        the layer loop and inside the captured region, removes the repeats
        without changing a single value.

        Deduplicated by ``row_validity_prologue_key`` = (variant, buffer-set
        identity). One buffer set must never be claimed by two variants: the
        full and skip masks differ on the aux slot, so a shared set would mean
        the second prologue silently overwrote the first variant's statics.
        """

        ran: dict[tuple, int] = {}
        variant_of_buffers: dict[int, tuple[str, int]] = {}
        for layer_idx, layer_segment in enumerate(self.layer_segments):
            key_fn = getattr(layer_segment, "row_validity_prologue_key", None)
            run_fn = getattr(layer_segment, "run_row_validity_prologue", None)
            if key_fn is None or run_fn is None:
                raise RuntimeError(
                    "GLM-5 whole-model layer-composed graph hoists the "
                    "row-validity prologue to one step-level call, so every "
                    "layer segment must expose row_validity_prologue_key and "
                    "run_row_validity_prologue; layer "
                    f"{layer_idx} ({type(layer_segment).__name__}) exposes "
                    f"key={key_fn is not None} run={run_fn is not None}"
                )
            key = key_fn(bucket_size)
            variant, buffers_id = key
            claimed = variant_of_buffers.setdefault(buffers_id, (variant, layer_idx))
            if claimed[0] != variant:
                raise RuntimeError(
                    "GLM-5 whole-model row-validity prologue: layer "
                    f"{layer_idx} claims variant {variant!r} for the buffer "
                    f"set layer {claimed[1]} already claims as "
                    f"{claimed[0]!r}. The variants' masks differ on the aux "
                    "slot, so one prologue would overwrite the other's "
                    "statics; the full and skip segments must not share a "
                    "buffer set"
                )
            if key in ran:
                continue
            run_fn(
                bucket_size,
                cache_seqlens=cache_seqlens,
                primary_slot_indices=primary_slot_indices,
                aux_slot_indices=aux_slot_indices,
                position_ids=position_ids,
                num_valid_tokens=num_valid_tokens,
            )
            ran[key] = layer_idx
        return tuple(ran)

    def _run_paged_mqa_preps(
        self,
        bucket_size: int,
        *,
        num_valid_tokens: torch.Tensor | None,
    ) -> tuple[tuple, ...]:
        """Compute the shared paged-MQA scorer inputs ONCE per step.

        The DeepGEMM indexer scorer needs the aux page table gathered into
        batch order, both forms of the per-row context lengths, and a work
        schedule derived from the guarded ones. All four depend only on the
        step's statics -- the aux page table plus the row-validity prologue's
        safe slot/seqlen buffers -- and all four land in buffers the indexer
        layers already SHARE, so every one of GLM-5.2's 21 indexer layers was
        recomputing identical values into the same tensors.

        Runs AFTER ``_run_row_validity_prologues``, whose outputs it reads,
        and inside the captured region, like that prologue: its inputs are
        graph-internal derived buffers, not host values.

        Deduplicated by ``paged_mqa_prep_key`` = the identity of the three
        output buffers. A segment that never scores (a skip layer, a bf16 AoS
        aux cache, an ``all_short`` graph) returns ``None`` and is skipped.
        """

        ran: dict[tuple, int] = {}
        for layer_idx, layer_segment in enumerate(self.layer_segments):
            key_fn = getattr(layer_segment, "paged_mqa_prep_key", None)
            run_fn = getattr(layer_segment, "run_paged_mqa_prep", None)
            if key_fn is None or run_fn is None:
                raise RuntimeError(
                    "GLM-5 whole-model layer-composed graph hoists the "
                    "paged-MQA scorer preparation to one step-level call, so "
                    "every layer segment must expose paged_mqa_prep_key and "
                    "run_paged_mqa_prep; layer "
                    f"{layer_idx} ({type(layer_segment).__name__}) exposes "
                    f"key={key_fn is not None} run={run_fn is not None}"
                )
            key = key_fn(bucket_size)
            if key is None or key in ran:
                continue
            run_fn(bucket_size, num_valid_tokens=num_valid_tokens)
            ran[key] = layer_idx
        return tuple(ran)

    def _selected_positions_ready(self, bucket_size: int) -> tuple[bool, ...]:
        """Per layer: may it skip the selected-page-table transform?

        GLM-5.2 runs the indexer on 21 of 78 layers; each of the other 57
        reuses the most recent selection. Within one RUN of reusing layers
        nothing writes the shared top-k and nothing writes the transform's
        other inputs, so the run's first layer's output is bit-identical to
        what every later layer in the run would recompute into the same
        buffers -- 57 launches collapse to 21.

        The run boundary is a layer that SELECTS: it overwrites the shared
        top-k buffer, so the next reusing layer must transform again. A
        selecting layer never skips its own transform either, because its own
        row-validity mask differs from the reusing layers' (it requires a
        valid aux slot), which makes its output a different value in a
        different buffer rather than a shareable one.

        The key is checked as well as the run structure: a reusing layer
        skips only if it would read and write exactly the tensors the
        previous layer just did.
        """

        flags: list[bool] = []
        previous_key: tuple | None = None
        for layer_idx, layer_segment in enumerate(self.layer_segments):
            selects = getattr(layer_segment, "selects_top_k", None)
            if selects is None:
                raise RuntimeError(
                    "GLM-5 whole-model layer-composed graph hoists the "
                    "selected-page-table transform out of each reuse run, so "
                    "every layer segment must expose selects_top_k; layer "
                    f"{layer_idx} ({type(layer_segment).__name__}) does not"
                )
            key = (
                None
                if selects
                else layer_segment.selected_positions_key(bucket_size)
            )
            flags.append(key is not None and key == previous_key)
            previous_key = key
        return tuple(flags)

    def run_model_with_probes(
        self,
        *,
        input_ids: torch.Tensor | None = None,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        cache_seqlens: torch.Tensor | None = None,
        primary_slot_indices: torch.Tensor | None = None,
        aux_slot_indices: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        rank_token_counts: torch.Tensor | None = None,
        use_layer_segments: bool | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # ``inputs_embeds`` is the host-resident path: the rows were gathered
        # outside capture, because a captured graph cannot read host memory.
        # Eager callers (the graph-vs-eager compare probe) still pass ids only
        # and let the module gather from host itself.
        hidden_states = (
            inputs_embeds
            if inputs_embeds is not None
            else self.model.model.embed_tokens(input_ids)
        )
        outputs: dict[str, torch.Tensor] = {}
        if self.layer_segments and use_layer_segments is not False:
            required = {
                "cache_seqlens": cache_seqlens,
                "primary_slot_indices": primary_slot_indices,
                "aux_slot_indices": aux_slot_indices,
                "num_valid_tokens": num_valid_tokens,
                "rank_token_counts": rank_token_counts,
            }
            missing = [name for name, value in required.items() if value is None]
            if missing:
                raise RuntimeError(
                    "GLM-5 whole-model layer-composed graph missing inputs: "
                    f"{missing}"
                )
            # ONE prologue per step instead of one per layer: its inputs are
            # the step-level statics below, passed unchanged to every layer.
            # With the host-resident embedding the ids static is retired and
            # the gathered rows carry the bucket dimension instead.
            bucket_source = input_ids if input_ids is not None else inputs_embeds
            if bucket_source is None:
                raise RuntimeError(
                    "whole-model capture needs input_ids or inputs_embeds to "
                    "size the bucket"
                )
            bucket_size = int(bucket_source.shape[0])
            self._run_row_validity_prologues(
                bucket_size,
                cache_seqlens=cache_seqlens,
                primary_slot_indices=primary_slot_indices,
                aux_slot_indices=aux_slot_indices,
                position_ids=position_ids,
                num_valid_tokens=num_valid_tokens,
            )
            # Second step-level prologue: the indexer scorer's shared paged
            # inputs and work schedule. Reads the first prologue's safe
            # slot/seqlen buffers, so it must follow it.
            self._run_paged_mqa_preps(
                bucket_size,
                num_valid_tokens=num_valid_tokens,
            )
            # Which layers may skip the selected-page-table transform because
            # the first layer of their reuse run already recorded it.
            selected_positions_ready = self._selected_positions_ready(bucket_size)
            # Residual carried in the fused-add form: each layer hands back
            # (residual, mlp_output) unsummed and the NEXT layer's
            # input_layernorm performs the add as part of its own launch. The
            # standalone per-layer `residual + mlp_output` therefore survives
            # only ONCE, after the last layer, instead of once per layer.
            residual = None
            for layer_idx, layer_segment in enumerate(self.layer_segments):
                graph_out = layer_segment.forward(
                    hidden_states=hidden_states,
                    position_ids=position_ids,
                    cache_seqlens=cache_seqlens,
                    primary_slot_indices=primary_slot_indices,
                    aux_slot_indices=aux_slot_indices,
                    num_valid_tokens=num_valid_tokens,
                    rank_token_counts=rank_token_counts,
                    row_validity_ready=True,
                    paged_mqa_prep_ready=True,
                    selected_positions_ready=selected_positions_ready[layer_idx],
                    residual=residual,
                    defer_residual_add=True,
                )
                hidden_states = graph_out["hidden_states"]
                residual = graph_out["residual"]
                # No staging copy here: `_install_layer_host_kv_staging` bound
                # this layer's host-append outputs to the staging slices, so
                # `graph_out["primary_k_tensor"]` (and a page-split layer's
                # indexer pair) ARE those slices and the rows are already in
                # place. Copying them would be a self-copy.
                if layer_idx in self.capture_layer_indices:
                    outputs[f"capture_layer_{layer_idx:03d}_hidden"] = (
                        residual + hidden_states
                    ).reshape(-1, self.hidden_size)
                if layer_idx in self._compare_probe_layer_set:
                    # The probe wants this layer's OUTPUT hidden state, which is
                    # exactly the add the chain defers, so a probed layer pays
                    # for materializing it. Probes are a debug path
                    # (debug_state.glm5_whole_model_graph_probe_layers), off by
                    # default, so this never costs a production launch.
                    outputs[self._probe_output_name(layer_idx)] = (
                        residual + hidden_states
                    )[:, -1, :]
            # The one surviving standalone add: the last layer has no successor
            # whose input norm could absorb it.
            hidden_states = residual + hidden_states
        else:
            for layer_idx, layer in enumerate(self.model.model.layers):
                hidden_states, _, _ = layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_value=None,
                    use_cache=False,
                )
                if layer_idx in self.capture_layer_indices:
                    outputs[f"capture_layer_{layer_idx:03d}_hidden"] = hidden_states.reshape(
                        -1, self.hidden_size
                    ).clone()
                if layer_idx in self._compare_probe_layer_set:
                    outputs[self._probe_output_name(layer_idx)] = hidden_states[:, -1, :]

        hidden_states = self.model.model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        outputs["hidden_states"] = hidden_states[:, -1, :]
        outputs["logits"] = logits[:, -1, :]
        return outputs

    def forward(
        self,
        cache_seqlens: torch.Tensor,
        position_ids: torch.Tensor,
        primary_slot_indices: torch.Tensor,
        aux_slot_indices: torch.Tensor,
        rank_token_counts: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> Mapping[str, torch.Tensor]:
        # Exactly one of the two embedding entry points. `input_ids` is absent
        # from the static set when the table is host-resident (see
        # get_static_input_specs), and present otherwise.
        if (input_ids is None) == (inputs_embeds is None):
            raise RuntimeError(
                "GLM-5 whole-model graph needs exactly one of 'input_ids' or "
                "'inputs_embeds'; host-resident embed_tokens supplies the "
                "latter because a captured graph cannot read host memory"
            )
        bucket_size = int(
            (input_ids if input_ids is not None else inputs_embeds).shape[0]
        )
        self._set_moe_bucket_state(bucket_size, rank_token_counts)

        old_cache_seqlens = AttnWrapperBase.current_phase_state().cache_seqlens
        old_position_ids = AttnWrapperBase.current_phase_state().position_ids
        old_max_seqlen = AttnWrapperBase.current_phase_state().max_seqlen
        old_kv_cb = AttnWrapperBase.current_phase_state().kv_append_callback
        old_aux_cb = AttnWrapperBase.current_phase_state().kv_append_callback_aux
        old_dsa_short_count = GLM5AttnWrapper._dsa_short_count
        old_primary_slots = GLM5AttnWrapper.glm5_decode_primary_slot_indices
        old_aux_slots = GLM5AttnWrapper.glm5_decode_aux_slot_indices
        try:
            phase_state.bind_step(
                AttnWrapperBase,
                cache_seqlens=cache_seqlens,
                position_ids=position_ids,
                max_seqlen=self.max_seqlen,
            )
            # Serves ONLY a build with no layer segments, where the decode
            # wrappers run and stage through this callback indirection. The
            # production path composes layer segments, which stage by writing
            # their host-append outputs straight into the staging slices
            # (`_install_layer_host_kv_staging`) and never reach these.
            phase_state.bind_kv_append(
                AttnWrapperBase,
                kv_append_callback=(
                    self._copy_primary_kv if self.stage_kv_for_offload else None
                ),
                kv_append_callback_aux=(
                    self._copy_aux_kv if self.stage_kv_for_offload else None
                ),
            )
            GLM5AttnWrapper._dsa_short_count = self._capture_dsa_short_count
            GLM5AttnWrapper.glm5_decode_primary_slot_indices = primary_slot_indices
            GLM5AttnWrapper.glm5_decode_aux_slot_indices = aux_slot_indices
            # Count the probe's spin nodes per forward (its slope denominator).
            if self.criticality_probe is not None:
                self.criticality_probe.begin_forward()
            outputs = self.run_model_with_probes(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=position_ids,
                cache_seqlens=cache_seqlens,
                primary_slot_indices=primary_slot_indices,
                aux_slot_indices=aux_slot_indices,
                num_valid_tokens=num_valid_tokens,
                rank_token_counts=rank_token_counts,
            )
            if self.criticality_probe is not None:
                self.criticality_probe.end_forward()
        finally:
            phase_state.bind_step(
                AttnWrapperBase,
                cache_seqlens=old_cache_seqlens,
                position_ids=old_position_ids,
                max_seqlen=old_max_seqlen,
            )
            phase_state.bind_kv_append(
                AttnWrapperBase,
                kv_append_callback=old_kv_cb,
                kv_append_callback_aux=old_aux_cb,
            )
            GLM5AttnWrapper._dsa_short_count = old_dsa_short_count
            GLM5AttnWrapper.glm5_decode_primary_slot_indices = old_primary_slots
            GLM5AttnWrapper.glm5_decode_aux_slot_indices = old_aux_slots

        return outputs


def make_glm5_whole_model_graph_segment_name() -> str:
    return "glm5_whole_model"


def compare_glm5_whole_model_graph_logits(
    *,
    eager_logits: torch.Tensor,
    graph_logits: torch.Tensor,
    eager_hidden_states: torch.Tensor | None = None,
    graph_hidden_states: torch.Tensor | None = None,
    eager_probe_hidden_states: Mapping[str, torch.Tensor] | None = None,
    graph_probe_hidden_states: Mapping[str, torch.Tensor] | None = None,
    eager_tokens: torch.Tensor | None = None,
    graph_tokens: torch.Tensor | None = None,
    atol: float = 1e-2,
    rtol: float = 1e-2,
) -> dict[str, object]:
    """Compare eager and graph logits without changing decode control flow."""
    if eager_logits.shape != graph_logits.shape:
        return {
            "ok": False,
            "shape_match": False,
            "eager_shape": tuple(int(dim) for dim in eager_logits.shape),
            "graph_shape": tuple(int(dim) for dim in graph_logits.shape),
            "max_abs": float("inf"),
            "mean_abs": float("inf"),
            "argmax_mismatch": -1,
            "token_mismatch": -1,
        }

    eager_f = eager_logits.detach().to(torch.float32)
    graph_f = graph_logits.detach().to(torch.float32)
    diff = (eager_f - graph_f).abs()
    max_abs = float(diff.max().item()) if diff.numel() else 0.0
    mean_abs = float(diff.mean().item()) if diff.numel() else 0.0
    logits_ok = bool(torch.allclose(eager_f, graph_f, atol=atol, rtol=rtol))
    argmax_mismatch = int(
        (torch.argmax(eager_f, dim=-1) != torch.argmax(graph_f, dim=-1)).sum().item()
    )

    token_mismatch = 0
    token_shape_match = True
    if eager_tokens is not None and graph_tokens is not None:
        token_shape_match = eager_tokens.shape == graph_tokens.shape
        if token_shape_match:
            token_mismatch = int((eager_tokens != graph_tokens).sum().item())
        else:
            token_mismatch = -1

    hidden_ok = True
    hidden_shape_match = True
    hidden_max_abs = 0.0
    hidden_mean_abs = 0.0
    if eager_hidden_states is not None or graph_hidden_states is not None:
        if eager_hidden_states is None or graph_hidden_states is None:
            hidden_ok = False
            hidden_shape_match = False
            hidden_max_abs = float("inf")
            hidden_mean_abs = float("inf")
        else:
            hidden_shape_match = eager_hidden_states.shape == graph_hidden_states.shape
            if hidden_shape_match:
                eager_h = eager_hidden_states.detach().to(torch.float32)
                graph_h = graph_hidden_states.detach().to(torch.float32)
                hidden_diff = (eager_h - graph_h).abs()
                hidden_max_abs = float(hidden_diff.max().item()) if hidden_diff.numel() else 0.0
                hidden_mean_abs = float(hidden_diff.mean().item()) if hidden_diff.numel() else 0.0
                hidden_ok = bool(torch.allclose(eager_h, graph_h, atol=atol, rtol=rtol))
            else:
                hidden_ok = False
                hidden_max_abs = float("inf")
                hidden_mean_abs = float("inf")

    probe_first_mismatch = ""
    probe_max_abs = 0.0
    probe_mean_abs = 0.0
    probe_shape_match = True
    probe_ok = True
    if eager_probe_hidden_states is not None or graph_probe_hidden_states is not None:
        eager_probe_hidden_states = eager_probe_hidden_states or {}
        graph_probe_hidden_states = graph_probe_hidden_states or {}
        if set(eager_probe_hidden_states) != set(graph_probe_hidden_states):
            probe_ok = False
            probe_shape_match = False
            probe_first_mismatch = "probe_key_set"
            probe_max_abs = float("inf")
            probe_mean_abs = float("inf")
        else:
            for name in sorted(eager_probe_hidden_states):
                eager_probe = eager_probe_hidden_states[name]
                graph_probe = graph_probe_hidden_states[name]
                if eager_probe.shape != graph_probe.shape:
                    probe_ok = False
                    probe_shape_match = False
                    probe_first_mismatch = name
                    probe_max_abs = float("inf")
                    probe_mean_abs = float("inf")
                    break
                eager_p = eager_probe.detach().to(torch.float32)
                graph_p = graph_probe.detach().to(torch.float32)
                probe_diff = (eager_p - graph_p).abs()
                cur_max = float(probe_diff.max().item()) if probe_diff.numel() else 0.0
                cur_mean = float(probe_diff.mean().item()) if probe_diff.numel() else 0.0
                probe_max_abs = max(probe_max_abs, cur_max)
                probe_mean_abs = max(probe_mean_abs, cur_mean)
                cur_ok = bool(torch.allclose(eager_p, graph_p, atol=atol, rtol=rtol))
                if not cur_ok and not probe_first_mismatch:
                    probe_first_mismatch = name
                    probe_ok = False

    return {
        "ok": bool(
            logits_ok
            and hidden_ok
            and probe_ok
            and argmax_mismatch == 0
            and token_shape_match
            and token_mismatch == 0
        ),
        "shape_match": True,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "hidden_shape_match": hidden_shape_match,
        "hidden_max_abs": hidden_max_abs,
        "hidden_mean_abs": hidden_mean_abs,
        "probe_shape_match": probe_shape_match,
        "probe_first_mismatch": probe_first_mismatch,
        "probe_max_abs": probe_max_abs,
        "probe_mean_abs": probe_mean_abs,
        "argmax_mismatch": argmax_mismatch,
        "token_mismatch": token_mismatch,
        "token_shape_match": token_shape_match,
    }
