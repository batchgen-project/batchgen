# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Routed MXFP4 MoE over the resident, shuffled expert store.

Both flashinfer_trtllm and bg_sm100 consume the same tile-128 weight blocks.
Under bg_sm100, small decode buckets use the native runner and larger buckets
use trtllm-gen, retaining a single resident copy of the shuffled weights.

What the fused call replaces — and what it does NOT:

    REPLACED  : dispatch_scatter_3d + grouped marlin S1(gate+up+SiTU) + S3
                (down) + fp32 top-k combine over the EP-global latent rows of
                ONE MoE layer. The flashinfer ``TrtllmFp4RoutedRunner``
                (MXFP4 weights x MXFP8 activations, ActivationType.Situ with
                the checkpoint-canonical gate_scale 4.0 / linear_scale 25.0) fuses its
                own dispatch, both grouped GEMMs, the SiTU epilogue, and the
                weighted top-k combine; the MXFP8 activation quantization
                happens per call in ``run_fused``.
    UNCHANGED : router (sigmoid top-16), latent down/up projections, the EP
                all_gather + reduce_scatter collectives and their dtypes
                (the fused output is written into the same FP32 combine
                buffer the marlin path fills), shared expert, post-combine
                norm, CUDA-graph bucketing/capture flow.

Routing contract: the precomputed per-token (topk_ids int32, topk_weights
fp32) feed the runner's Unpacked-Precomputed routing mode. ``-1`` ids are the
documented inactive-slot marker (graph padding rows arrive as all ``-1``);
non-local experts are skipped by (local_expert_offset, local_num_experts).

Weight source: startup shuffles the host store for the resolved EP/TP layout.
Build and refill copy those bytes into views of the manager-owned resident
arena, with no dequantization or layout conversion. Unmapping the arena on
decode release returns the weight HBM; the shard and weight pack retain their
virtual addresses for the next map/refill and for captured decode graphs
(C6, K7, K9). The bf16 assembly helpers below are reference utilities only.

Numerics: MXFP8 activation quantization sets the error floor relative to a bf16
reference on decode shapes, so adoption is gated on accuracy parity against the
marlin baselines rather than a kernel-level tolerance.

Resident prefill uses the same packed weights and chunks the gathered rows.
DeepEP low-latency exchange is incompatible with fused routing.
"""

from collections.abc import Sequence
import contextlib
import logging
import sys
import time
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)

MOE_DECODE_IMPL_MARLIN = "marlin"
MOE_DECODE_IMPL_FLASHINFER = "flashinfer_trtllm"
MOE_DECODE_IMPL_BG_SM100 = "bg_sm100"
BG_SM100_SMALL_BATCH_MAX_TOKENS = 512
_VALID_IMPLS = (MOE_DECODE_IMPL_MARLIN, MOE_DECODE_IMPL_FLASHINFER, MOE_DECODE_IMPL_BG_SM100)

# Sequential layer calls share scratch, but each runner owns its weight maps.
_BG_SM100_WORKSPACE_CACHE: dict = {}

# Shape-keyed permute-index cache shared across layers AND across the
# per-configure rebuilds (host-side index tensors; tiny).
_PERMUTE_CACHE: dict = {}
# One MoELayer per (device, geometry): every MoE layer of the model has the same
# geometry and the layers run sequentially on one stream, so they share the
# runner and its workspace (the flashinfer contract requires separate
# instances only for CONCURRENT graphs).
_MOE_LAYER_CACHE: dict = {}

# Blackwell (SM10x) clean-cold measurements. Decode uses exact shapes. For
# ragged SM103 prefill stripes, a measured bucket supplies only a candidate.
# (SM major, experts, local experts, local intermediate, hidden, tokens)
_CALIBRATED_TRTLLM_FP4_TACTICS = {
    (10, 896, 896, 384, 3584, 1): (8, 1069),
    (10, 896, 896, 384, 3584, 2): (8, 330),
    (10, 896, 896, 384, 3584, 4): (8, 411),
    (10, 896, 896, 384, 3584, 8): (8, 887),
    (10, 896, 896, 384, 3584, 16): (8, 887),
    (10, 896, 896, 384, 3584, 32): (8, 462),
    (10, 896, 896, 384, 3584, 64): (16, 768),
    (10, 896, 896, 384, 3584, 96): (16, 768),
    (10, 896, 896, 384, 3584, 128): (16, 376),
    (10, 896, 896, 384, 3584, 160): (16, 376),
    (10, 896, 896, 384, 3584, 192): (16, 369),
    (10, 896, 896, 384, 3584, 256): (16, 369),
    (10, 896, 896, 384, 3584, 320): (16, 180),
    (10, 896, 896, 384, 3584, 360): (16, 180),
    (10, 896, 896, 384, 3584, 512): (16, 180),
    (10, 896, 112, 3072, 3584, 128): (8, 883),
    (10, 896, 112, 3072, 3584, 256): (16, 761),
    (10, 896, 112, 3072, 3584, 360): (16, 369),
    (10, 896, 112, 3072, 3584, 16384): (128, 20),
    (10, 896, 112, 3072, 3584, 32768): (128, 12),
    (10, 896, 112, 3072, 3584, 54272): (256, 1),
    (10, 896, 112, 3072, 3584, 64128): (128, 0),
    (10, 896, 112, 3072, 3584, 65536): (256, 1),
    (10, 896, 112, 3072, 3584, 119808): (256, 1),
    (10, 896, 112, 3072, 3584, 128256): (128, 0),
    (10, 896, 112, 3072, 3584, 131072): (256, 1),
}

# Measured secondary fallback tactics for exact SM103 prefill entries whose
# primary winner is tile-128.
_CALIBRATED_TRTLLM_FP4_PREFILL_FALLBACKS = {
    (10, 896, 112, 3072, 3584, 64128): ((256, 1),),
    (10, 896, 112, 3072, 3584, 128256): ((256, 1),),
}


def _normalize_tactic(tactic):
    """Normalize a runner tactic sequence (tuple, list, tvm_ffi.Array) to int tuple."""
    if not isinstance(tactic, Sequence) or isinstance(tactic, (str, bytes, bytearray)):
        return None
    out = []
    for item in tactic:
        if isinstance(item, bool):
            return None
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            return None
    return tuple(out) if out else None


def _calibrated_tactic_candidates(shape, capability, ceiling):
    """Calibrated tactics to try for one shape, in preference order.

    An exact measured shape returns its calibrated winner (plus any explicit
    measured fallback). A ragged SM103 prefill stripe above 16K tokens without
    an exact entry tries the enclosing power-of-two bucket first, then the next
    lower measured bucket (and for >65,536 tokens, the measured 128-tile
    fallback if the 256-tile winner is rejected). Buckets stay inside the
    planned chunk ceiling, and the real pack keeps the runner's shape checks
    and launch (no padding).
    """
    exact = _CALIBRATED_TRTLLM_FP4_TACTICS.get(shape)
    if exact is not None:
        fallbacks = _CALIBRATED_TRTLLM_FP4_PREFILL_FALLBACKS.get(shape, ())
        return (exact, *fallbacks)
    tokens = int(shape[-1])
    if tuple(capability) != (10, 3) or tokens <= 16_384:
        return ()
    bucket = 1 << (tokens - 1).bit_length()
    buckets = (bucket, bucket >> 1) if bucket <= ceiling else (bucket >> 1,)
    candidates = []
    for size in buckets:
        tactic = _CALIBRATED_TRTLLM_FP4_TACTICS.get((*shape[:-1], size))
        if tactic is not None and tactic not in candidates:
            candidates.append(tactic)
    if tokens > 65_536 and candidates:
        for size in (128_256, 64_128):
            if size <= ceiling:
                fallback = _CALIBRATED_TRTLLM_FP4_TACTICS.get((*shape[:-1], size))
                if fallback is not None and fallback not in candidates:
                    candidates.append(fallback)
                break
    return tuple(candidates)


def normalize_moe_decode_impl(value):
    """Validate and canonicalize the decode-MoE implementation name."""
    if value is None or value == "":
        return MOE_DECODE_IMPL_MARLIN
    v = str(value).strip().lower()
    if v not in _VALID_IMPLS:
        raise ValueError(
            f"the decode-MoE impl must be one of {_VALID_IMPLS}, got {value!r}"
        )
    return v


def is_shuffled_native_fp4_impl(value) -> bool:
    return normalize_moe_decode_impl(value) in (MOE_DECODE_IMPL_FLASHINFER, MOE_DECODE_IMPL_BG_SM100)


def assert_fused_decode_supported(*, decode_impl=MOE_DECODE_IMPL_FLASHINFER,
                                  compact_dispatch=False, deepep=False):
    """Resident prefill uses native routing. DeepEP supplies incompatible rows."""
    if deepep:
        raise RuntimeError(
            f"--enable-deepep and the {decode_impl} decode impl are "
            "mutually exclusive: the fused kernel performs its own "
            "dispatch/combine from the EP-gathered rows"
        )


def _moe_config(num_experts, top_k, num_local, expert_start, hidden, inter,
                tune_max_num_tokens=None):
    from flashinfer.fused_moe import api as fapi

    kwargs = {}
    if tune_max_num_tokens is not None:
        # Decode keeps the default. Prefill passes its planned grouped chunk
        # bound, which applies independently of tactic calibration.
        kwargs["execution"] = fapi.ExecutionConfig(
            tune_max_num_tokens=int(tune_max_num_tokens))
    return fapi.MoEConfig(
        routing=fapi.RoutingConfig(num_experts=int(num_experts), top_k=int(top_k)),
        quant=fapi.QuantConfig(
            weight=fapi.QuantFormat.MXFP4, activation=fapi.QuantFormat.MXFP8
        ),
        experts=fapi.ExpertConfig(
            intermediate_size=int(inter),
            local_expert_offset=int(expert_start),
            local_num_experts=int(num_local),
        ),
        activation=fapi.SiTU(),
        backend=fapi.BackendOptions(candidates=(fapi.TrtllmFp4Config(),)),
        **kwargs,
    )


def _get_moe_layer(cfg, device):
    from flashinfer.fused_moe import MoELayer

    key = (
        str(device),
        cfg.routing.num_experts,
        cfg.routing.top_k,
        cfg.experts.intermediate_size,
        cfg.experts.local_expert_offset,
        cfg.experts.local_num_experts,
        int(getattr(cfg.execution, "tune_max_num_tokens", 0) or 0),
    )
    layer = _MOE_LAYER_CACHE.get(key)
    if layer is None:
        layer = MoELayer(cfg, device=device)
        _MOE_LAYER_CACHE[key] = layer
    return layer


@dataclass(frozen=True)
class FlashinferDaRoutingContext:
    runner: object
    tactic: tuple
    tile_n: int
    slot: object
    da_body_workspace: tuple
    hybrid_key: tuple | None


def _allocate_da_routing_slot(
    slot_cls,
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    num_local_experts: int,
    tile_n: int,
    weights_dtype: torch.dtype,
    device: torch.device,
):
    """Allocate a graph-stable ``TrtllmMoERoutingMetadataSlot`` directly.

    FlashInfer's ``trtllm_moe_allocate_routing_metadata_multi_tile`` enforces
    ``top_k <= 8`` for its own multi-tile router, whereas the prepared DA body
    execution path consumes ``TrtllmMoERoutingMetadataSlot`` for any ``top_k``
    (including ``top_k = 16``).
    """
    expanded = int(num_tokens) * int(top_k)
    occupied = min(int(num_local_experts), expanded)
    num_ctas = occupied + (expanded - occupied) // int(tile_n)

    def _i32(*shape):
        return torch.empty(shape, dtype=torch.int32, device=device)

    return slot_cls(
        tile_n=int(tile_n),
        total_num_padded_tokens=_i32(1),
        expanded_idx_to_permuted_idx=_i32(expanded),
        permuted_idx_to_token_idx=_i32(num_ctas * int(tile_n) + 1),
        expert_weights=torch.empty(
            (int(num_tokens), int(top_k)), dtype=weights_dtype, device=device
        ),
        expert_count_histogram=_i32(2 * max(int(num_experts), 256)),
        num_tokens_per_expert=_i32(int(num_experts)),
        cta_idx_xy_to_batch_idx=_i32(num_ctas),
        cta_idx_xy_to_mn_limit=_i32(num_ctas),
        num_non_exiting_ctas=_i32(1),
    )


def _bind_direct_output(inputs, out):
    direct = (
        out is not None and isinstance(inputs, list) and len(inputs) > 0
        and isinstance(inputs[0], torch.Tensor)
        and inputs[0].shape == out.shape and inputs[0].dtype == out.dtype
        and inputs[0].device == out.device and out.is_contiguous()
    )
    if direct:
        inputs[0] = out
    return direct


class FlashinferTrtllmLayerShard:
    """One MoE layer's local expert shard in trtllm-gen shuffled MXFP4 layout.

    Mirrors the attribute surface the graph segment and release accounting
    read from :class:`MXFP4LayerShard` (``num_local`` / ``N`` / ``K_latent`` /
    ``nbytes``); the marlin-specific pointer arrays and s1/s3 callables are
    deliberately absent so any marlin-path consumer fails loudly instead of
    running mixed implementations.
    """

    def __init__(self, num_local, N, K_latent, moe_layer, quant, weight_pack, view,
                 *, arena=None, weight_blocks=(), tp_slice=None,
                 decode_impl=MOE_DECODE_IMPL_FLASHINFER):
        self.num_local = int(num_local)
        self.N = int(N)
        self.K_latent = int(K_latent)
        self._decode_impl = decode_impl
        self._moe_layer = moe_layer
        self._quant = quant
        self._weight_pack = weight_pack
        # Keeps the packed weight tensors alive (the pack holds views).
        self._view = view
        self.arena = arena
        self._copy_plan = None
        # The group the copy plan was chosen for (see _shuffled_copy_plan).
        self._copy_tp_group = None
        self._weight_blocks = weight_blocks
        self._tp_slice = tp_slice
        self._bg_sm100_runner = None
        self._bg_sm100_bound_blocks = ()
        self._released = False

    @property
    def prefill_chunk_rows(self):
        ceiling = int(self._moe_layer.config.execution.tune_max_num_tokens)
        if self._decode_impl == MOE_DECODE_IMPL_BG_SM100:
            ceiling = min(ceiling, self._max_decode_tokens)
        return ceiling

    def uses_bg_sm100_for_tokens(self, tokens: int) -> bool:
        return (
            self._decode_impl == MOE_DECODE_IMPL_BG_SM100
            and 1 <= tokens <= BG_SM100_SMALL_BATCH_MAX_TOKENS
        )

    def release(self):
        """Drop this shard's references after all consuming graphs are retired.

        The manager owns the arena and shared backend workspaces. Phase suspend
        must only unmap the arena, retaining both runners for map/refill.
        """
        self._bg_sm100_runner = None
        self._bg_sm100_bound_blocks = ()
        self._moe_layer = None
        self._weight_pack = None
        self._view = {}
        self._copy_plan = None
        self._weight_blocks = ()
        self._quant = None
        self._released = True

    def nbytes(self):
        """Unique tensor bytes, excluding arena alignment/reservation padding.

        Merge byte ranges, not storage sizes: carved weights can share one
        arena storage, while the three scalar-scale fields alias one tensor.
        Counting a whole backing storage for each view would overcount other
        layers; counting each field would overcount the scalar scales (K3).
        """
        ranges = {}
        for value in self._view.values():
            if isinstance(value, torch.Tensor):
                if not value.is_contiguous():
                    raise RuntimeError("native FP4 weight view must be contiguous")
                begin = value.data_ptr()
                end = begin + value.numel() * value.element_size()
                ranges.setdefault(value.device, []).append((begin, end))
        total = 0
        for spans in ranges.values():
            covered_end = 0
            for begin, end in sorted(spans):
                total += max(0, end - max(begin, covered_end))
                covered_end = max(covered_end, end)
        return total

    def require_resident(self, context):
        if self._released:
            raise RuntimeError(f"{context}: the native FP4 shard has been released")
        if self.arena is not None and not self.arena.is_mapped:
            raise RuntimeError(
                f"{context}: the native FP4 shard's arena is unmapped; "
                "map and refill it before access"
            )

    def _calibrated_winner(self, pack, mode, eligible, shape, tactics):
        """First calibrated tactic (in preference order) a runner accepts."""
        layer = self._moe_layer
        # Cache legality per actual M, never per calibration bucket.
        cache = getattr(layer, "_batchgen_calibrated_tactics", None)
        if cache is None:
            cache = layer._batchgen_calibrated_tactics = {}
        key = (int(pack.num_tokens), mode, eligible)
        if key not in cache:
            cache[key] = None
            valid = {}
            for tactic in tactics:
                for index in eligible:
                    if index not in valid:
                        runner = layer.runners[index]
                        get_tactics = getattr(runner, "get_valid_tactics", None)
                        # TRT-LLM exposes tile/tactic pairs as Python tuples,
                        # lists, or tvm_ffi.Array (collections.abc.Sequence).
                        # A scalar tactic ID from another runner cannot
                        # validate a pair.
                        if callable(get_tactics):
                            raw_tactics = get_tactics(
                                runner.pack_inputs(pack, self._weight_pack), None
                            )
                            valid[index] = frozenset(
                                norm
                                for norm in (_normalize_tactic(t) for t in raw_tactics)
                                if norm is not None
                            )
                        else:
                            valid[index] = frozenset()
                    if tactic in valid[index]:
                        cache[key] = (layer.runners[index], tactic)
                        break
                if cache[key] is not None:
                    logger.info(
                        "[FLASHINFER_TRTLLM_TACTIC] calibrated tactic %s selected for "
                        "shape=%s mode=%s", tactic, shape, mode,
                    )
                    break
            else:
                logger.warning(
                    "[FLASHINFER_TRTLLM_TACTIC] calibrated tactics %s unavailable for shape=%s "
                    "mode=%s eligible=%s; using FlashInfer selection",
                    ", ".join(str(t) for t in tactics), shape, mode, eligible,
                )
        return cache[key]

    def _cached_winner(self, pack, out):
        """Return the selected winner and its LRU key (only hybrid winners have one)."""
        layer = self._moe_layer
        cfg = layer.config
        ceiling = cfg.execution.tune_max_num_tokens
        if not cfg.finalize.do_finalize or pack.num_tokens > ceiling:
            return None, None

        tactics = ()
        hidden = getattr(pack, "hidden_states_q", None)
        if getattr(hidden, "is_cuda", False):
            capability = torch.cuda.get_device_capability(hidden.device)
            tokens = int(pack.num_tokens)
            shape = (
                capability[0],
                int(cfg.routing.num_experts), int(cfg.experts.local_num_experts),
                int(cfg.experts.intermediate_size), self.K_latent, tokens,
            )
            tactics = _calibrated_tactic_candidates(shape, capability, ceiling)

        layer_mod = sys.modules.get(type(layer).__module__)
        map_bucket = getattr(layer_mod, "map_to_hybrid_bucket", None)
        use_hybrid = out is not None and map_bucket is not None
        if not tactics and not use_hybrid:
            return None, None

        mode = pack.routing_input_mode
        eligible = tuple(
            i for i, runner in enumerate(layer.runners)
            if mode in runner.supported_routing_modes and runner.accepts(pack, self._weight_pack)
        )
        if tactics:
            winner = self._calibrated_winner(pack, mode, eligible, shape, tactics)
            if winner is not None:
                return winner, None
        if use_hybrid:
            key = (map_bucket(pack.num_tokens, ceiling), mode, eligible)
            return layer._winners.get(key), key
        return None, None

    def _run_pack(self, pack, *, out=None):
        """Execute a prepared ``MoEActivationPack`` on this layer shard."""
        layer = self._moe_layer
        winner, hybrid_key = self._cached_winner(pack, out)
        if winner is not None:
            runner, tactic = winner
            inputs = runner.pack_inputs(pack, self._weight_pack)
            direct = _bind_direct_output(inputs, out)
            if direct and hybrid_key is not None:
                layer._winners.move_to_end(hybrid_key)
            if direct or hybrid_key is None:
                layer._last_winner_backend = runner.backend_key
                result = runner.forward(inputs, tactic=tactic, **runner.launch_kwargs_for(inputs))
                if out is not None and not direct:
                    out.copy_(result)
                    return out
                return result
        result = layer(pack, self._weight_pack)
        if out is not None:
            out.copy_(result)
            return out
        return result

    def _check_bg_sm100_tokens(self, tokens):
        if not 1 <= tokens <= self._max_decode_tokens:
            raise ValueError(f"bg_sm100 expects 1..{self._max_decode_tokens} tokens, got {tokens}")

    def _check_decode_tokens(self, tokens):
        if self._decode_impl == MOE_DECODE_IMPL_BG_SM100:
            self._check_bg_sm100_tokens(tokens)
        elif tokens < 1:
            raise ValueError(f"routed MXFP4 MoE expects positive tokens, got {tokens}")

    def run_fused(self, latent_bf16, topk_ids_i32, topk_weights_f32, *, out=None):
        """EP-global latent rows -> combined routed latent rows (one layer).

        ``latent_bf16`` [T, K_latent] bf16 (contiguous), ``topk_ids_i32``
        [T, top_k] int32 with -1 inactive slots, ``topk_weights_f32``
        [T, top_k] fp32. When ``out`` is supplied (pre-allocated contiguous
        ``[T, K_latent]`` BF16 buffer, e.g. the routed slice of a combined
        AllReduce buffer), writes directly into ``out`` once the backend
        winner is cached, avoiding a per-layer D2D copy inside CUDA graphs.
        CUDA-graph capturable: the backend winner must already be cached for
        this token count (the graph warmup iterations do that).
        """
        self.require_resident("run_fused")
        tokens = int(latent_bf16.shape[0])
        self._check_decode_tokens(tokens)
        if self.uses_bg_sm100_for_tokens(tokens):
            from flashinfer import mxfp8_quantize

            q, sf = mxfp8_quantize(latent_bf16, is_sf_swizzled_layout=False)
            return self.run_fused_prequantized(
                q, sf.view(q.shape[0], self.K_latent // 32),
                topk_ids_i32, topk_weights_f32, out=out,
            )
        from flashinfer.fused_moe import api as fapi
        from flashinfer.fused_moe.core import RoutingInputMode

        q, sf = fapi.TrtllmFp4Config.prepare_activations(
            latent_bf16, quant=self._quant
        )
        pack = fapi.MoEActivationPack(
            hidden_states_q=q,
            hidden_states_scale=sf,
            topk_ids=topk_ids_i32,
            topk_weights=topk_weights_f32,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )
        return self._run_pack(pack, out=out)

    def route_native(self, topk_ids):
        """Return the prepared runner for the ordered consumer of this route."""
        self.require_resident("route_native")
        if self._decode_impl != MOE_DECODE_IMPL_BG_SM100:
            raise ValueError("route_native requires the bg_sm100 decode implementation")
        self._check_bg_sm100_tokens(topk_ids.shape[0])
        if not self.uses_bg_sm100_for_tokens(int(topk_ids.shape[0])):
            raise ValueError("route_native requires a bg_sm100 small decode bucket")
        self._bg_sm100_runner.route(topk_ids)
        return self._bg_sm100_runner

    def gate_and_route_native(
        self, front_logits, bias, routed_scaling_factor, num_valid_tokens,
        topk_indices, topk_weights,
    ):
        """Return the prepared runner after fused expert selection and routing."""
        self.require_resident("gate_and_route_native")
        if self._decode_impl != MOE_DECODE_IMPL_BG_SM100:
            raise ValueError("gate_and_route_native requires the bg_sm100 decode implementation")
        tokens = int(front_logits.shape[0])
        self._check_bg_sm100_tokens(tokens)
        if not self.uses_bg_sm100_for_tokens(tokens):
            raise ValueError("gate_and_route_native requires a bg_sm100 small decode bucket")
        self._bg_sm100_runner.gate_and_route_native(
            front_logits, bias, routed_scaling_factor, num_valid_tokens,
            topk_indices, topk_weights,
        )
        return self._bg_sm100_runner

    def run_fused_prequantized(
        self, latent_q, latent_sf, topk_ids_i32, topk_weights_f32, *, out=None
    ):
        """Run fused trtllm-gen MoE directly from pre-quantized MXFP8 activations.

        ``latent_q`` is contiguous ``[T, K_latent]`` float8_e4m3fn and
        ``latent_sf`` is contiguous ``[T, K_latent // 32]`` uint8 or
        float8_e4m3fn carrying non-swizzled UE8M0 scale bytes (matching
        ``flashinfer.mxfp8_quantize(..., is_sf_swizzled_layout=False)``).
        FlashInfer's TRTLLM FP4 runner validates ``hidden_states_scale`` as a
        ``float8_e4m3fn`` view of those UE8M0 bytes, matching
        ``prepare_trtllm_fp4_activations``.
        Skips the standalone ``prepare_activations`` quantize kernel when the
        upstream router kernel already produced bit-identical MXFP8 outputs.
        """
        self.require_resident("run_fused_prequantized")
        tokens = int(latent_q.shape[0])
        self._check_decode_tokens(tokens)
        if self.uses_bg_sm100_for_tokens(tokens):
            if out is None:
                out = torch.empty((tokens, self.K_latent), dtype=torch.bfloat16, device=latent_q.device)
            if latent_sf.dtype == torch.float8_e4m3fn:
                latent_sf = latent_sf.view(torch.uint8)
            self._bg_sm100_runner(latent_q, latent_sf, topk_ids_i32, topk_weights_f32, out)
            return out
        pack = self._prequantized_pack(latent_q, latent_sf, topk_ids_i32, topk_weights_f32)
        return self._run_pack(pack, out=out)

    @staticmethod
    def _prequantized_pack(latent_q, latent_sf, topk_ids_i32, topk_weights_f32):
        from flashinfer.fused_moe import api as fapi
        from flashinfer.fused_moe.core import RoutingInputMode

        if latent_sf.dtype == torch.uint8:
            latent_sf = latent_sf.view(torch.float8_e4m3fn)
        return fapi.MoEActivationPack(
            hidden_states_q=latent_q,
            hidden_states_scale=latent_sf,
            topk_ids=topk_ids_i32,
            topk_weights=topk_weights_f32,
            routing_input_mode=RoutingInputMode.UnpackedPrecomputed,
        )

    def get_or_prepare_da_routing_context(
        self, latent_q, latent_sf, topk_ids_i32, topk_weights_f32, *, out=None
    ):
        """Prepare the selected tactic's routing slot and workspace before capture."""
        bucket = int(latent_q.shape[0])
        self._check_decode_tokens(bucket)
        if self.uses_bg_sm100_for_tokens(bucket):
            return None
        from batchgen_kernels.moe.routing import (
            has_build_trtllm_moe_routing_metadata_pdl,
        )

        layer = self._moe_layer
        cfg = layer.config
        if not (1 <= bucket <= 512 and 1 <= cfg.routing.num_experts <= 1024
                and 1 <= cfg.routing.top_k <= 32 and bucket * cfg.routing.top_k <= 8192
                and cfg.finalize.do_finalize and torch.cuda.is_available()):
            return None

        try:
            import flashinfer.fused_moe.core as core
        except ModuleNotFoundError as exc:
            if exc.name in ("flashinfer", "flashinfer.fused_moe", "flashinfer.fused_moe.core"):
                return None
            raise
        slot_cls = getattr(core, "TrtllmMoERoutingMetadataSlot", None)
        if slot_cls is None or not hasattr(core, "RoutingInputMode"):
            return None

        self.require_resident("get_or_prepare_da_routing_context")
        key = (bucket, core.RoutingInputMode.UnpackedPrecomputed, out is not None)
        cache = getattr(layer, "_batchgen_da_routing_cache", None)
        contexts = cache.get(key) if cache is not None else None
        capturing = torch.cuda.is_current_stream_capturing()
        if capturing and contexts is None:
            return None
        if not has_build_trtllm_moe_routing_metadata_pdl():
            return None

        pack = self._prequantized_pack(latent_q, latent_sf, topk_ids_i32, topk_weights_f32)
        winner, hybrid_key = self._cached_winner(pack, out)
        if winner is None:
            return None
        runner, tactic = winner
        tactic = _normalize_tactic(tactic)
        if not (tactic is not None and len(tactic) == 2
                and tactic[0] in (8, 16, 32, 64) and hasattr(runner, "_inner")):
            return None
        winner_key = (id(runner), tuple(tactic), hybrid_key)
        if contexts is not None and winner_key in contexts:
            return contexts[winner_key]
        if capturing:
            return None

        tile_n = int(tactic[0])
        weights_dtype = torch.float32
        slot = _allocate_da_routing_slot(
            slot_cls,
            num_tokens=bucket,
            num_experts=cfg.routing.num_experts,
            top_k=cfg.routing.top_k,
            num_local_experts=cfg.experts.local_num_experts,
            tile_n=tile_n,
            weights_dtype=weights_dtype,
            device=topk_ids_i32.device,
        )
        inputs = runner.pack_inputs(pack, self._weight_pack)
        _bind_direct_output(inputs, out)
        launch_state = runner.launch_kwargs_for(inputs)["launch_state"]
        workspace = tuple(runner._inner.forward(
            inputs, tactic=list(tactic), do_preparation=True,
            da_routing_metadata=slot.tensors(), **launch_state.static_kwargs,
        ))
        context = FlashinferDaRoutingContext(runner, tuple(tactic), tile_n, slot, workspace, hybrid_key)
        if cache is None:
            cache = layer._batchgen_da_routing_cache = {}
        # Captured graphs retain device pointers, so earlier winners' buffers
        # must stay alive even if a later eager call selects a different tactic.
        cache.setdefault(key, {})[winner_key] = context
        logger.info("[FLASHINFER_TRTLLM_DA_ROUTING] prepared bucket=%d tile_n=%d tactic=%s",
                    bucket, tile_n, tactic)
        return context

    def run_fused_prequantized_with_routing_metadata(
        self, latent_q, latent_sf, topk_ids_i32, topk_weights_f32, *, da_context, out=None
    ):
        """Execute the finalized expert body with the current shard's weights."""
        self.require_resident("run_fused_prequantized_with_routing_metadata")
        pack = self._prequantized_pack(latent_q, latent_sf, topk_ids_i32, topk_weights_f32)
        runner = da_context.runner
        inputs = runner.pack_inputs(pack, self._weight_pack)
        direct = _bind_direct_output(inputs, out)
        if direct and da_context.hybrid_key is not None:
            self._moe_layer._winners.move_to_end(da_context.hybrid_key)
        self._moe_layer._last_winner_backend = runner.backend_key
        launch_state = runner.launch_kwargs_for(inputs)["launch_state"]
        runner._inner.forward(
            inputs, tactic=list(da_context.tactic), da_routing_metadata=da_context.slot.tensors(),
            da_body_workspace=da_context.da_body_workspace, **launch_state.static_kwargs,
        )
        if out is not None and not direct:
            out.copy_(inputs[0])
        return inputs[0] if out is None else out


_MARLIN_DEQUANT_TABLES: dict = {}


def _stage_registration_boundary_packed(packed, scale):
    """Return ``packed``, or a pageable copy when it straddles a pinned boundary."""
    if packed.device.type != "cpu" or scale.device.type != "cpu":
        return packed
    if not packed.is_contiguous() or not scale.is_contiguous():
        return packed
    if not packed.is_pinned() or scale.is_pinned():
        return packed
    packed_end = packed.data_ptr() + packed.numel() * packed.element_size()
    if packed_end != scale.data_ptr():
        return packed
    return packed.clone()


def _dequant_marlin_bf16(marlin_qw, marlin_s, out, BN=32, BK=128):
    """Dequantize a Marlin-order MXFP4 projection ``[K//16, N*2]`` -> ``[N, K]`` bf16."""
    import triton

    from batchgen.ops.moe.marlin_weight_prep import _get_scale_perms, get_weight_perm
    from batchgen_kernels.triton.marlin_prefill import _dequant_marlin_kernel

    key = str(out.device)
    tables = _MARLIN_DEQUANT_TABLES.get(key)
    if tables is None:
        perm = get_weight_perm(4)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(perm.numel())
        scale_perm, _ = _get_scale_perms()
        inv_s = [0] * len(scale_perm)
        for i, p in enumerate(scale_perm):
            inv_s[p] = i
        tables = (
            inv.to(device=out.device, dtype=torch.int32),
            torch.tensor(inv_s, device=out.device, dtype=torch.int32),
        )
        _MARLIN_DEQUANT_TABLES[key] = tables
    invp, invs = tables
    K = int(marlin_qw.shape[0]) * 16
    N = int(marlin_qw.shape[1]) // 2
    grid = (triton.cdiv(N, BN), triton.cdiv(K, BK))
    _dequant_marlin_kernel[grid](
        marlin_qw, marlin_s, invp, invs, out, N, K, BN=BN, BK=BK, num_warps=4,
    )
    return out


def _dequant_projection_bf16(packed, scale, device, *, marlin_dequant_fn=None):
    """One stored projection -> exact bf16 [n_out, k_in] on ``device``.

    Stored-marlin int32 goes through the Triton Marlin dequant kernel (or an
    injected ``marlin_dequant_fn``); plain packed-nibble uint8 sources go
    through ``_mxfp4_dequant_via_unpack`` (CPU) — both are exact dequants of
    the same MXFP4 values.
    """
    if packed.dtype == torch.int32:
        packed = _stage_registration_boundary_packed(packed, scale)
        k_in = int(packed.shape[0]) * 16
        n_out = int(packed.shape[1]) // 2
        out = torch.empty(n_out, k_in, dtype=torch.bfloat16, device=device)
        dequant_fn = _dequant_marlin_bf16 if marlin_dequant_fn is None else marlin_dequant_fn
        return dequant_fn(
            packed.to(device, non_blocking=True),
            scale.to(device, non_blocking=True),
            out,
        )
    from batchgen.ops.moe.marlin_weight_prep import _mxfp4_dequant_via_unpack

    return _mxfp4_dequant_via_unpack(packed, scale).to(device)


def assemble_layer_bf16(expert_sources, device, *, marlin_dequant_fn=None):
    """Stage one layer's local experts as exact bf16 (w1cat, w2).

    Returns ``w1cat`` [E, 2N, K_latent] in the ``[up, gate]`` row order
    ``prepare_trtllm_fp4_weights`` documents (rows [:N] = w3/up, rows [N:] =
    w1/gate) and ``w2`` [E, K_latent, N].
    """
    num_local = len(expert_sources)
    if num_local == 0:
        raise ValueError("assemble_layer_bf16: no local experts")
    w1_packed0 = expert_sources[0]["w1"][0]
    if w1_packed0.dtype == torch.int32:
        K_latent = int(w1_packed0.shape[0]) * 16
        N = int(w1_packed0.shape[1]) // 2
    else:
        N = int(w1_packed0.shape[0])
        K_latent = int(w1_packed0.shape[1]) * 2
    w1cat = torch.empty(
        num_local, 2 * N, K_latent, dtype=torch.bfloat16, device=device
    )
    w2 = torch.empty(num_local, K_latent, N, dtype=torch.bfloat16, device=device)
    for i, src in enumerate(expert_sources):
        w1cat[i, :N] = _dequant_projection_bf16(
            *src["w3"], device, marlin_dequant_fn=marlin_dequant_fn,
        )  # up
        w1cat[i, N:] = _dequant_projection_bf16(
            *src["w1"], device, marlin_dequant_fn=marlin_dequant_fn,
        )  # gate
        w2[i] = _dequant_projection_bf16(
            *src["w2"], device, marlin_dequant_fn=marlin_dequant_fn,
        )
    return w1cat, w2


def flashinfer_shuffled_weight_layout(expert_sources, tp_slice=None):
    """Ordered (shape, dtype) declarations for g1_w, g1_s, g2_w, g2_s."""
    E = len(expert_sources)
    if E == 0:
        raise ValueError("build_layer_shard_flashinfer_shuffled: no experts")
    w1p0, _ = expert_sources[0]["w1"]
    if w1p0.dtype != torch.uint8:
        raise ValueError(
            f"shuffled build expects uint8 containers, got {w1p0.dtype}")
    N_full = int(w1p0.shape[0])
    K = int(w1p0.shape[1]) * 2
    if tp_slice is not None:
        tp_rank, tp_size = (int(v) for v in tp_slice)
    else:
        tp_rank, tp_size = 0, 1
    if tp_size <= 0 or not 0 <= tp_rank < tp_size or N_full % tp_size:
        raise ValueError(f"invalid native FP4 TP slice {tp_slice} for N={N_full}")
    n_loc = N_full // tp_size
    if K <= 0 or n_loc <= 0 or K % 32 or n_loc % 32:
        raise ValueError(f"native FP4 requires K and local N divisible by 32: {K}, {n_loc}")
    # Invariant (K3, K9): the arena owns the weight storage; sizing and carve
    # obtain their shapes from exactly this one declaration, never marlin's.
    return (
        ((E, 2 * n_loc, K // 2), torch.uint8),
        ((E, 2 * n_loc * (K // 32)), torch.uint8),
        ((E, K, n_loc // 2), torch.uint8),
        ((E, K * (n_loc // 32)), torch.uint8),
    )


# (device, N, K, tp_rank, tp_size) -> verified in-order {operand: ByteWindow}.
# Stores only Python ByteWindow metadata (0 B GPU); the traced GPU int64
# gather indices are discarded immediately after validating in-order layout.
_RANK_WINDOWS_CACHE: dict = {}


def _rank_windows(N, K, tp_rank, tp_size, device):
    """Per operand, the EP-store byte window that IS this rank's operand.

    The store always holds the EP (whole-expert) shuffled layout. A rank's
    operands are a fixed byte selection of it, traced from the shuffle itself
    (``expert_layout_device.tp_from_ep_gather_maps``; EP is rank 0 of 1, whose
    windows are the whole operands). For the native geometry every selection
    is one contiguous or evenly strided window already in operand order, so
    the build is copy-engine copies straight into the arena. A selection that
    would need reordering on the device is refused by name: weights do not
    move through compute-stream gathers.
    """
    from batchgen.ops.moe.expert_layout_device import (
        OPERANDS,
        tp_from_ep_gather_maps,
    )

    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    key = (str(dev), int(N), int(K), int(tp_rank), int(tp_size))
    cached = _RANK_WINDOWS_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    maps = tp_from_ep_gather_maps(
        N, K, tp_rank, tp_size, dev, _PERMUTE_CACHE, cache_index=False,
    )
    for name in OPERANDS:
        index, window = maps.index[name], maps.windows[name]
        in_order = window.nbytes == index.numel() and torch.equal(
            index.reshape(-1),
            torch.arange(index.numel(), device=index.device))
        if not in_order:
            raise RuntimeError(
                f"{name}: rank {tp_rank} of {tp_size} is not an in-order "
                f"window of the EP-shuffled store (window {window}, "
                f"{index.numel()} bytes needed); its build would need a "
                "device gather, which this path does not do")
    windows = dict(maps.windows)
    _RANK_WINDOWS_CACHE[key] = windows
    return dict(windows)


def _shuffled_copy_plan(expert_sources, device, weight_blocks, tp_slice, tp_group=None):
    """Trace rank windows once, while binding the fixed-address weight pack.

    With a TP group whose ranks hold the slices in ``tp_slice`` order, the
    rank-interleaved operands refill through whole-expert H2D plus an
    all-to-all (``ExpertSplitA2ACopy``); otherwise every operand is a direct
    window copy (``ShuffledLayerCopy``).
    """
    from batchgen.ops.moe.expert_layout_device import (
        ExpertSplitA2ACopy,
        ShuffledLayerCopy,
    )

    n_loc = weight_blocks[0].shape[1] // 2
    K = weight_blocks[0].shape[2] * 2
    tp_rank, tp_size = (0, 1) if tp_slice is None else (int(v) for v in tp_slice)
    windows = _rank_windows(n_loc * tp_size, K, tp_rank, tp_size, device)
    split = _expert_split_operands(
        expert_sources, device, windows, n_loc * tp_size, K, tp_rank, tp_size, tp_group)
    if split:
        return ExpertSplitA2ACopy(
            expert_sources, windows, weight_blocks, tp_rank=tp_rank, tp_size=tp_size,
            tp_group=tp_group, split=split,
        )
    return ShuffledLayerCopy(expert_sources, windows, weight_blocks)


def _expert_split_operands(expert_sources, device, windows, N, K, tp_rank, tp_size, tp_group):
    """Operands to refill by whole-expert H2D + all-to-all, else ``()``.

    Needs an initialized TP group of exactly ``tp_size`` ranks in which this
    process is ``tp_rank``, experts divisible over it, and operands whose
    windows are rank-interleaved across the WHOLE host part for every rank
    (checked against each rank's traced window, never assumed from the
    model). Every input is identical on all ranks of a uniform TP layout, so
    all ranks take the same branch before the first collective; a ragged
    layout's window count never equals the group size.
    """
    from batchgen.ops.moe.expert_layout_device import (
        OPERANDS,
        _ep_operand_parts,
        rank_interleaved_operands,
    )

    if tp_group is None or tp_size < 2 or len(expert_sources) % tp_size:
        return ()
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return ()
    if dist.get_world_size(tp_group) != tp_size or dist.get_rank(tp_group) != tp_rank:
        return ()
    parts = _ep_operand_parts(expert_sources[0])
    part_bytes = {
        name: int(parts[name][0].numel()) for name in OPERANDS
        if windows[name].rows > 1 and len(parts[name]) == 1
    }
    if not part_bytes:
        return ()
    rank_windows = [
        windows if r == tp_rank else _rank_windows(N, K, r, tp_size, device)
        for r in range(tp_size)
    ]
    return rank_interleaved_operands(rank_windows, part_bytes)


def refill_layer_shard_flashinfer_shuffled(shard, expert_sources=None, *, tp_group=None,
                                           scratch=None, copy_stream=None):
    """Queue a refill. The owner drains the stream after the last layer.

    ``tp_group`` selects the transport exactly as in the build (a change
    re-plans against the same host store and arena views); ``scratch`` is
    the layer loop's reusable ``ExpertSplitScratch``. When ``copy_stream``
    is provided, only ``plan.enqueue`` runs on it so persistent state stays
    on the caller's stream.
    """
    shard.require_resident("refill_layer_shard_flashinfer_shuffled")
    plan = shard._copy_plan
    sources = plan.sources if expert_sources is None else expert_sources
    expected = flashinfer_shuffled_weight_layout(sources, shard._tp_slice)
    actual = tuple((tuple(t.shape), t.dtype) for t in shard._weight_blocks)
    if actual != expected:
        raise RuntimeError("native FP4 refill layout does not match the recorded shard")
    if shard._decode_impl == MOE_DECODE_IMPL_BG_SM100:
        pairs = zip(shard._weight_blocks, shard._bg_sm100_bound_blocks, strict=True)
        if any(block.data_ptr() != bound.data_ptr() for block, bound in pairs):
            raise RuntimeError("bg_sm100 refill changed an address bound in the weight maps")
    if sources is not plan.sources:
        # Explicit callers may supply fresh views of the same host store.
        # The phase loop passes no sources and never walks the experts.
        if any(a.data_ptr() != b.data_ptr()
               for old, new in zip(plan.sources, sources, strict=True)
               for name in ("w1", "w3", "w2")
               for a, b in zip(old[name], new[name], strict=True)):
            raise RuntimeError("native FP4 refill host store address changed")
    start = time.perf_counter()
    if tp_group is not shard._copy_tp_group:
        shard._copy_plan = _shuffled_copy_plan(
            plan.sources, shard._weight_blocks[0].device, shard._weight_blocks,
            shard._tp_slice, tp_group,
        )
        shard._copy_tp_group = tp_group
        plan = shard._copy_plan
    with (torch.cuda.stream(copy_stream) if copy_stream is not None
          else contextlib.nullcontext()):
        plan.enqueue(shard._weight_blocks, scratch)
    shard.build_stage_seconds = {"enqueue": time.perf_counter() - start, "prepare": 0.0}


def _prepare_flashinfer_shard(weight_blocks, arena, tp_slice, *, num_experts, top_k, expert_start):
    from flashinfer.fused_moe import api as fapi
    from flashinfer.fused_moe.prepare import (
        _activation_param_view,
        _gemm1_rows,
        _normalize_activation,
    )

    g1_w, g1_s, g2_w, g2_s = weight_blocks
    E, K, half_n = g2_w.shape
    n_loc = 2 * half_n
    device = g2_w.device
    cfg = _moe_config(num_experts, top_k, E, expert_start, K, n_loc)
    act = _normalize_activation(cfg.activation)
    if _gemm1_rows(n_loc, act) != 2 * n_loc:
        raise ValueError(
            f"expected a gated activation (gemm1 rows 2*{n_loc}), got "
            f"{type(act).__name__}")
    ones = torch.ones(E, device=device, dtype=torch.float32)
    view = {
        "gemm1_weights": g1_w,
        "gemm1_weights_scale": g1_s.view(torch.float8_e4m3fn).reshape(
            E, 2 * n_loc, K // 32),
        "gemm2_weights": g2_w,
        "gemm2_weights_scale": g2_s.view(torch.float8_e4m3fn).reshape(
            E, K, n_loc // 32),
        "output1_scale_scalar": ones,
        "output1_scale_gate_scalar": ones,
        "output2_scale_scalar": ones,
    }
    view.update(_activation_param_view(act, E, device))
    wpack = fapi.MoEWeightPack()
    wpack.prepare_for("trtllm_fp4_routed", view)
    layer = _get_moe_layer(cfg, device)
    return FlashinferTrtllmLayerShard(
        E, n_loc, K, layer, cfg.quant, wpack, view,
        arena=arena, weight_blocks=weight_blocks, tp_slice=tp_slice,
    )


def build_layer_shard_flashinfer_shuffled(
    expert_sources, device, *, num_experts, top_k, expert_start, arena,
    tp_slice=None, decode_impl=MOE_DECODE_IMPL_FLASHINFER, max_decode_tokens=512,
    tp_group=None, scratch=None, copy_stream=None,
):
    """Carve arena views, then copy this rank's already-shuffled host bytes.

    Startup (``expert_store_shuffle``) wrote the trtllm-gen layout for this
    launch. Build and refill do no permute, interleave, dequant or dtype
    conversion of the store: host bytes land as stored, except that with a
    ``tp_group`` rank-interleaved operands cross PCIe as whole experts and
    are split over the group (``_shuffled_copy_plan``). ``scratch`` is the
    layer loop's reusable ``ExpertSplitScratch`` (``None`` allocates per
    call). When ``copy_stream`` is provided, only ``plan.enqueue`` executes
    on it so persistent shard/workspace allocations stay on the caller's
    stream and cannot pin transient copy-stream segments.
    """
    decode_impl = normalize_moe_decode_impl(decode_impl)
    if not is_shuffled_native_fp4_impl(decode_impl):
        raise ValueError(f"shuffled weight blocks cannot serve {decode_impl!r}")

    t0 = time.perf_counter()
    layout = flashinfer_shuffled_weight_layout(expert_sources, tp_slice)
    E, twice_n_loc, half_k = layout[0][0]
    n_loc, K = twice_n_loc // 2, half_k * 2
    if tp_slice is not None and (expert_start != 0 or E != int(num_experts)):
        raise ValueError(
            "TP-MoE shard must hold ALL experts at offset 0: got "
            f"expert_start={expert_start}, num_local={E}, num_experts={num_experts}")
    weight_blocks = tuple(arena.carve(shape, dtype) for shape, dtype in layout)
    plan = _shuffled_copy_plan(expert_sources, device, weight_blocks, tp_slice, tp_group)
    with (torch.cuda.stream(copy_stream) if copy_stream is not None
          else contextlib.nullcontext()):
        plan.enqueue(weight_blocks, scratch)
    t_copy = time.perf_counter() - t0

    # Both runners bind these same arena views; preparing the FlashInfer pack
    # adds scalar/activation parameters, never a second expert-weight copy.
    shard = _prepare_flashinfer_shard(
        weight_blocks, arena, tp_slice, num_experts=num_experts, top_k=top_k,
        expert_start=expert_start,
    )
    if decode_impl == MOE_DECODE_IMPL_BG_SM100:
        from batchgen.ops.moe.fused_moe_mxfp4_backends import (
            BatchGenSm100Mxfp4RoutedRunner,
        )
        from batchgen_kernels.moe import mxfp4_decode

        kwargs = {}
        if hasattr(mxfp4_decode, "create_workspace"):
            dev = weight_blocks[0].device
            key = (dev, num_experts, top_k, K, n_loc, max_decode_tokens)
            if key not in _BG_SM100_WORKSPACE_CACHE:
                _BG_SM100_WORKSPACE_CACHE[key] = mxfp4_decode.create_workspace(
                    dev, num_experts=num_experts, top_k=top_k, hidden=K,
                    inter=n_loc, max_tokens=max_decode_tokens,
                )
            kwargs["workspace"] = _BG_SM100_WORKSPACE_CACHE[key]
        runner = BatchGenSm100Mxfp4RoutedRunner(
            *weight_blocks, num_experts=num_experts, top_k=top_k,
            expert_start=expert_start, max_tokens=max_decode_tokens, **kwargs,
        )
        # Retain independent tensor views of the storage bound to the runner.
        # Rebinding a refill destination cannot change these reference views.
        shard._bg_sm100_bound_blocks = tuple(block.detach() for block in weight_blocks)
        shard._decode_impl = decode_impl
        shard._bg_sm100_runner = runner
        shard._max_decode_tokens = max_decode_tokens
    shard._copy_plan = plan
    shard._copy_tp_group = tp_group
    shard.build_stage_seconds = {
        "enqueue": t_copy,
        "prepare": time.perf_counter() - t0 - t_copy,
    }
    logger.debug(
        "%s shuffled layer shard: %d experts, %.2f GiB, %.2fs",
        decode_impl, E, shard.nbytes() / (1024**3), time.perf_counter() - t0,
    )
    return shard


def autotune_fused_shard(shard, latent, topk_ids, topk_weights, iters=8):
    """Run the flashinfer autotuner on one (token-count, shard) point.

    Call OUTSIDE graph capture with the static buffers seeded to valid
    routing (the autotuner executes real kernels). Winner/tactic caches are
    shared by all layers through the shared ``MoELayer``.
    """
    if shard.uses_bg_sm100_for_tokens(int(latent.shape[0])):
        return
    try:
        from flashinfer.autotuner import autotune
    except Exception:  # pragma: no cover - older flashinfer without autotuner
        logger.warning("flashinfer autotuner unavailable; heuristic tactics")
        return
    with torch.inference_mode(), autotune(True):
        for _ in range(int(iters)):
            shard.run_fused(latent, topk_ids, topk_weights)
    torch.cuda.synchronize()
