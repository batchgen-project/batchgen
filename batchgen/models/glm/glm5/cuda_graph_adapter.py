"""GLM-5 reference implementation of `ModelCudaGraphAdapter`.

Single source of truth for GLM-5 decode CUDA-graph capture strategy, capture
signature, eligibility, replay-input preparation, post-graph KV staging, and
eager-vs-graph comparison.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

import torch

from batchgen.config.graph_span_policy import graph_context_span_cap_tokens
from batchgen.cuda_graph.adapter import (
    BatchState,
    CapturePlan,
    CaptureReuseDecision,
    CaptureSetupContext,
    DebugOpts,
    GraphDecision,
    GraphMode,
    ModelCudaGraphAdapter,
    SegmentBundle,
)
from batchgen.cuda_graph.buckets import generate_bucket_sizes
from batchgen.cuda_graph.composition import CaptureContext
from batchgen.cuda_graph.flags import DecodeGraphFlags
from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CapturableSegment,
    CUDAGraphManager,
)
from batchgen.models.glm.glm5.criticality_probe import (
    DEBUG_KEY as CRITICALITY_PROBE_DEBUG_KEY,
    CriticalityProbe,
    CriticalityProbeSpec,
)
from batchgen.models.wrappers.attention import AttnWrapperBase

logger = logging.getLogger(__name__)


SEGMENT_NAME_WHOLE_MODEL = "glm5_whole_model"


@dataclass
class _Glm5AdapterContext:
    """Stashed state from `build_segments` so step-time methods have it
    without the worker passing it in repeatedly.
    """
    model: torch.nn.Module
    bucketing: BatchSizeBucketing
    gpu_kv_manager: Any
    world_size: int
    rank: int
    device: torch.device
    max_seqlen_cap: int
    whole_model_segment: Optional[CapturableSegment]
    bundle: SegmentBundle
    num_heads: int
    index_topk: int


class Glm5CudaGraphAdapter(ModelCudaGraphAdapter):
    """GLM-5 adapter — full-model graph (today's release path).

    Constructor consumes fields the `GLM5Initializer` already owns.
    """

    DEFAULT_NUM_BUCKETS = 9

    # The decode criticality probe request of the current round
    # (criticality_probe.py), or None. Part of the capture signature, so a
    # graph captured for another request never replays. Class-level defaults
    # so an adapter built without __init__ starts with no request.
    _round_criticality_probe_request: Hashable = None
    _round_criticality_probe_spec: Any = None
    # One-entry parse cache for criticality_probe_request: (raw flag, spec).
    _criticality_probe_parsed: Optional[Tuple[Any, Any]] = None

    def __init__(
        self,
        *,
        model_config: Any,
        engine_config: Any,
        world_size: int,
        rank: int,
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.world_size = int(world_size)
        self.rank = int(rank)
        self._ctx: Optional[_Glm5AdapterContext] = None
        # Worker informs the adapter when a bucket is successfully captured;
        # eligibility() consults this to decide if a fallback is needed.
        self._captured_signatures: Dict[Tuple[str, int], Hashable] = {}
        self._failed_buckets: set = set()
        self._capture_attempted: bool = False
        self._fallback_warned: set = set()
        self._state_change_logged: bool = False
        self._all_short: bool = False
        self._index_topk: int = 0
        self._unavailable_reason: Optional[str] = None
        self._table_sig: Any = None
        self._whole_model_active: bool = False
        self._num_valid_tokens_buf: Optional[torch.Tensor] = None
        self._num_valid_tokens_bsz: int = -1
        self._debug_cache_key: Any = None
        self._debug_cache_opts: Optional[DebugOpts] = None

    # ---- Boot-time ------------------------------------------------------

    def is_supported(self, engine_config: Any) -> bool:
        return True

    def select_buckets(self, engine_config: Any) -> List[int]:
        max_bucket = int(getattr(engine_config, "max_batch_size", None) or 32)
        num_buckets = int(
            getattr(engine_config, "cuda_graph_num_buckets", None)
            or self.DEFAULT_NUM_BUCKETS
        )
        return generate_bucket_sizes(max_bucket, num_buckets)

    def advertised_modes(self) -> List[GraphMode]:
        return [GraphMode.WHOLE_MODEL]

    def build_segments(
        self,
        *,
        model: torch.nn.Module,
        bucketing: BatchSizeBucketing,
        gpu_kv_manager: Any,
        world_size: int,
        rank: int,
        device: torch.device,
        max_seqlen_cap: int,
    ) -> SegmentBundle:
        from batchgen.models.glm.glm5.whole_model_cuda_graph_segments import (
            Glm5WholeModelSegment,
        )

        attn0 = model.model.layers[0].self_attn.module
        indexer0 = getattr(attn0, "indexer", None)
        if indexer0 is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter requires DSA indexer; this model is not GLM-5-DSA"
            )

        primary_manager = getattr(gpu_kv_manager, "primary", gpu_kv_manager)
        aux_manager = getattr(gpu_kv_manager, "auxiliary", None)
        if aux_manager is None:
            raise RuntimeError("Glm5CudaGraphAdapter requires auxiliary GPU KV manager")

        # Page-table width comes from the managers' CUDA-graph storage, the
        # same source the worker's capture path reads
        # (GPUPagedKVCacheManager exposes no max_pages_per_sequence attribute).
        max_pages_per_seq = int(
            primary_manager.get_cuda_graph_page_table_storage().shape[1]
        )
        max_aux_pages_per_seq = int(
            aux_manager.get_cuda_graph_page_table_storage().shape[1]
        )
        vocab_size = int(model.config.vocab_size)
        hidden_size = int(model.config.hidden_size)
        num_heads = int(attn0.num_heads)
        index_topk = int(indexer0.index_topk)

        whole_segment = Glm5WholeModelSegment(
            model=model,
            device=device,
            world_size=world_size,
            max_pages_per_seq=max_pages_per_seq,
            max_aux_pages_per_seq=max_aux_pages_per_seq,
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_bucket_size=max(bucketing.bucket_sizes),
            max_seqlen=max_seqlen_cap,
            # The aux pool's own element type decides how its keys are staged:
            # e4m3 for a page-split FP8 indexer cache, bf16 for AoS.
            aux_kv_staging_dtype=aux_manager.config.kv_dtype,
        )
        bundle = SegmentBundle(whole_model=whole_segment)

        self._ctx = _Glm5AdapterContext(
            model=model,
            bucketing=bucketing,
            gpu_kv_manager=gpu_kv_manager,
            world_size=world_size,
            rank=rank,
            device=device,
            max_seqlen_cap=max_seqlen_cap,
            whole_model_segment=whole_segment,
            bundle=bundle,
            num_heads=num_heads,
            index_topk=index_topk,
        )
        return bundle

    # ---- Decode criticality probe ----------------------------------------

    def _criticality_probe_spec(self, batchgen_debug: Any):
        if not isinstance(batchgen_debug, dict):
            return None
        raw = batchgen_debug.get(CRITICALITY_PROBE_DEBUG_KEY)
        if raw is None:
            return None
        cached = self._criticality_probe_parsed
        if cached is not None and cached[0] == raw:
            return cached[1]
        spec = CriticalityProbeSpec.parse(raw)
        self._criticality_probe_parsed = (raw, spec)
        return spec

    def criticality_probe_request(
        self, batchgen_debug: Any, *, graph_enabled: bool
    ) -> Optional[Hashable]:
        """``debug_state.glm5_criticality_probe`` as a request, or None.

        Raises ``ValueError`` for a malformed request and for any request
        without the whole-model decode graph it instruments.
        """
        spec = self._criticality_probe_spec(batchgen_debug)
        if spec is None:
            return None
        if not graph_enabled:
            raise ValueError(
                "debug_state.glm5_criticality_probe instruments the GLM-5 "
                "whole-model decode CUDA graph; start the server with "
                "--enable-cuda-graph to use it"
            )
        return spec.signature()

    def set_criticality_probe_request(self, request: Optional[Hashable]) -> None:
        self._round_criticality_probe_request = request
        # The spec behind the round's request, for install_criticality_probe:
        # the per-step mid-round parse may move the cache to another request.
        cached = self._criticality_probe_parsed
        self._round_criticality_probe_spec = (
            cached[1]
            if request is not None and cached is not None
            and cached[1].signature() == request
            else None
        )
        if request is not None and self._round_criticality_probe_spec is None:
            raise RuntimeError(
                "GLM-5 criticality probe request was not produced by this "
                "adapter's criticality_probe_request"
            )

    def install_criticality_probe(
        self,
        request: Hashable,
        *,
        whole_model_segment: Any,
        device: torch.device,
    ) -> Any:
        """Build the request's probe and hand it to every layer segment."""
        spec = self._round_criticality_probe_spec
        if spec is None or spec.signature() != request:
            raise RuntimeError(
                "GLM-5 criticality probe install for a request that is not "
                "this round's; set_criticality_probe_request must record it first"
            )
        probe = CriticalityProbe(spec, device)
        whole_model_segment.set_criticality_probe(probe)
        return probe

    # ---- Capture lifecycle (GraphRuntime._setup_cuda_graphs seam) -------

    @staticmethod
    def _debug_flag_enabled(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return False

    @staticmethod
    def _score_capacity_tokens(
        primary_page_table,
        primary_page_size: int,
        aux_page_table,
        aux_page_size: int,
        *,
        deployment_context_tokens: int,
        span_cap_tokens: Optional[int] = None,
    ) -> int:
        if int(deployment_context_tokens) <= 0:
            raise RuntimeError(
                "the DSA CUDA graph span requires a positive deployment context "
                f"bound, got {deployment_context_tokens}; model_context_length is "
                "set during core initialization and must be available before capture"
            )
        primary_capacity = int(primary_page_table.shape[1]) * int(primary_page_size)
        aux_capacity = int(aux_page_table.shape[1]) * int(aux_page_size)
        capacities = [
            primary_capacity,
            aux_capacity,
            int(deployment_context_tokens),
        ]
        if span_cap_tokens is not None and int(span_cap_tokens) > 0:
            capacities.append(int(span_cap_tokens))
        capacity = min(capacities)
        if capacity <= 0:
            raise RuntimeError(
                "GLM-5 DSA CUDA graph requires positive primary/aux page-table capacity"
            )
        return capacity

    @staticmethod
    def _parse_probe_layers(debug_values: Optional[Dict[str, Any]], num_layers: int) -> Tuple[int, ...]:
        if not isinstance(debug_values, dict):
            return ()
        value = debug_values.get("glm5_whole_model_graph_probe_layers")
        if value is None:
            return ()
        if isinstance(value, str):
            if value.strip().lower() == "all":
                return tuple(range(num_layers))
            return tuple(int(part.strip()) for part in value.split(",") if part.strip())
        if isinstance(value, (list, tuple)) and all(
            isinstance(item, int) and not isinstance(item, bool) for item in value
        ):
            return tuple(value)
        raise ValueError(
            "debug_state.glm5_whole_model_graph_probe_layers must be \"all\", a "
            f"comma-separated index string or a list of ints, got {value!r}"
        )

    @staticmethod
    def _parse_compare_tolerance(
        debug_values: Optional[Dict[str, Any]],
        key: str,
    ) -> float:
        if not isinstance(debug_values, dict):
            return 1e-2
        value = debug_values.get(key)
        if value is None:
            return 1e-2
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"debug_state.{key} must be a number, got {value!r}")
        try:
            return float(value)
        except ValueError as exc:
            raise ValueError(f"debug_state.{key} must be a number, got {value!r}") from exc

    @classmethod
    def _timing_requested(cls, debug_values: Optional[Dict[str, Any]]) -> bool:
        if not isinstance(debug_values, dict):
            return False
        if cls._debug_flag_enabled(debug_values.get("glm5_whole_model_graph_timing")):
            return True
        return cls._debug_flag_enabled(debug_values.get("glm5_whole_model_graph_compare"))

    @staticmethod
    def _table_signature_from_managers(
        gpu_manager: Any,
        *,
        core_engine: Any = None,
        probe_request: Any = None,
    ) -> Optional[Tuple[Any, Any, Any]]:
        if gpu_manager is None:
            return None
        primary_manager = getattr(gpu_manager, "primary", gpu_manager)
        aux_manager = getattr(
            gpu_manager,
            "auxiliary",
            getattr(core_engine, "gpu_paged_kv_manager_aux", None)
            if core_engine is not None
            else None,
        )
        if aux_manager is None:
            return None

        def _sig(manager):
            get_storage = getattr(manager, "get_cuda_graph_page_table_storage", None)
            get_graph_table = getattr(manager, "get_cuda_graph_page_table", None)
            try:
                if get_storage is not None:
                    table = get_storage()
                else:
                    table = get_graph_table() if get_graph_table is not None else None
            except RuntimeError:
                return None
            if table is None:
                return None
            return (
                int(table.data_ptr()),
                tuple(int(dim) for dim in table.shape),
                str(table.dtype),
                str(table.device),
            )

        return (
            _sig(primary_manager),
            _sig(aux_manager),
            probe_request,
        )

    @classmethod
    def _table_signature(cls, setup_ctx: CaptureSetupContext) -> Optional[Tuple[Any, Any, Any]]:
        return cls._table_signature_from_managers(
            setup_ctx.gpu_kv_manager,
            core_engine=setup_ctx.core_engine,
            probe_request=setup_ctx.criticality_probe_request,
        )

    def check_capture_reuse(
        self,
        existing_manager: Optional[CUDAGraphManager],
        setup_ctx: CaptureSetupContext,
    ) -> CaptureReuseDecision:
        if setup_ctx.max_bsz <= 0:
            logger.info(
                "Rank %s: no global GLM-5 decode rows; skipping whole-model graph capture",
                setup_ctx.rank,
            )
            return CaptureReuseDecision(action="defer", reason="no_global_decode_rows")

        failed = set(self._failed_buckets) | set(setup_ctx.failed_buckets)
        capture_buckets = tuple(
            int(b) for b in setup_ctx.bucketing.bucket_sizes if int(b) not in failed
        )
        if not capture_buckets:
            self._capture_attempted = True
            raise RuntimeError(
                "GLM-5 whole-model CUDA graph required but all configured buckets failed"
            )

        if len(setup_ctx.cur_batch) != setup_ctx.local_bsz:
            logger.info(
                "Rank %s: GLM-5 whole-model graph capture deferred until "
                "decode wrapper state is bound",
                setup_ctx.rank,
            )
            return CaptureReuseDecision(action="defer", reason="wrapper_state_unbound")

        existing_sig = (
            self._table_sig
            if self._table_sig is not None
            else setup_ctx.existing_signature
        )
        capture_attempted = bool(self._capture_attempted or setup_ctx.capture_attempted)
        current_sig = self._table_signature(setup_ctx)
        if existing_manager is not None and existing_sig is not None:
            missing_configured = any(
                not existing_manager.has_bucket_for_all_segments(bucket)
                for bucket in capture_buckets
            )
            if not missing_configured and current_sig == existing_sig:
                self._capture_attempted = True
                return CaptureReuseDecision(
                    action="reuse",
                    capture_buckets=capture_buckets,
                    reason="signature_match",
                    mark_capture_attempted=True,
                )
            if capture_attempted and not setup_ctx.criticality_probe_recapture:
                logger.info(
                    "Rank %s: GLM-5 whole-model CUDA graph state changed after "
                    "configure-time capture; using eager decode instead of recapturing",
                    setup_ctx.rank,
                )
                return CaptureReuseDecision(
                    action="skip_eager",
                    reason="state_changed_after_capture",
                )

        return CaptureReuseDecision(
            action="capture",
            capture_buckets=capture_buckets,
            reason="fresh_capture",
        )

    def prepare_capture(
        self,
        setup_ctx: CaptureSetupContext,
        capture_buckets: Sequence[int],
    ) -> CapturePlan:
        from batchgen.models.glm.glm5.cuda_graph_segments import Glm5FullDsaAttnSegment
        from batchgen.models.glm.glm5.layer_cuda_graph_segments import (
            Glm5DecoderLayerGraphSegment,
        )
        from batchgen.models.glm.glm5.model import Glm5MoE, resolve_glm5_3d_mtp
        from batchgen.models.glm.glm5.moe_cuda_graph_segments import (
            Glm5MoEGraphBufferPool,
            Glm5MoEGraphSegment,
        )
        from batchgen.models.glm.glm5.whole_model_cuda_graph_segments import (
            Glm5WholeModelSegment,
            make_glm5_whole_model_graph_segment_name,
        )

        gpu_manager = setup_ctx.gpu_kv_manager
        primary_manager = getattr(gpu_manager, "primary", gpu_manager)
        aux_manager = getattr(
            gpu_manager,
            "auxiliary",
            getattr(setup_ctx.core_engine, "gpu_paged_kv_manager_aux", None),
        )
        if aux_manager is None:
            raise RuntimeError(
                "GLM-5 whole-model CUDA graph requested but auxiliary GPU KV manager is missing"
            )

        active_sequence_ids = list(setup_ctx.cur_batch)
        primary_manager.ensure_cuda_graph_page_table(active_sequence_ids)
        aux_manager.ensure_cuda_graph_page_table(active_sequence_ids)
        primary_page_table = primary_manager.get_cuda_graph_page_table_storage()
        aux_page_table = aux_manager.get_cuda_graph_page_table_storage()
        if primary_page_table is None or aux_page_table is None:
            raise RuntimeError(
                "GLM-5 whole-model CUDA graph requested but GPU page-table storage is not initialized"
            )

        primary_page_size = int(primary_manager.config.page_size_tokens)
        aux_page_size = int(aux_manager.config.page_size_tokens)
        aux_is_page_split = int(aux_manager.config.kv_dtype.itemsize) == 1
        dep_ctx_tokens = (
            int(setup_ctx.deployment_context_tokens_fn())
            if setup_ctx.deployment_context_tokens <= 0
            and setup_ctx.deployment_context_tokens_fn is not None
            else int(setup_ctx.deployment_context_tokens)
        )
        capacity_seqlen = self._score_capacity_tokens(
            primary_page_table,
            primary_page_size,
            aux_page_table,
            aux_page_size,
            deployment_context_tokens=dep_ctx_tokens,
            span_cap_tokens=graph_context_span_cap_tokens(
                bucket_sizes=setup_ctx.bucketing.bucket_sizes,
                aux_is_page_split=aux_is_page_split,
            ),
        )
        graph_max_seqlen = int(capacity_seqlen)
        if setup_ctx.current_max_seqlen > graph_max_seqlen and setup_ctx.warn_span_exceeded is not None:
            setup_ctx.warn_span_exceeded(setup_ctx.current_max_seqlen, graph_max_seqlen)

        required_seqlen = (
            setup_ctx.required_tokens_fn(active_sequence_ids, primary_page_size)
            if setup_ctx.required_tokens_fn is not None
            else graph_max_seqlen
        )
        layers = setup_ctx.model.model.layers
        first_indexer = next(
            (
                getattr(layer.self_attn.module, "indexer", None)
                for layer in layers
                if getattr(layer.self_attn.module, "indexer", None) is not None
            ),
            None,
        )
        index_topk_cfg = int(getattr(first_indexer, "index_topk", 0) or 0)
        all_short = False
        if setup_ctx.rank == 0:
            logger.info(
                "Rank %s: GLM-5 whole-model graph attention span "
                "required_seqlen=%s index_topk=%s all_short=%s "
                "(general lifetime pinned)",
                setup_ctx.rank,
                required_seqlen,
                index_topk_cfg,
                all_short,
            )

        if setup_ctx.bind_capture_kv_managers is not None:
            setup_ctx.bind_capture_kv_managers(primary_manager, aux_manager)
        primary_k_cache, _ = primary_manager.get_kv_tensors()
        aux_k_cache, _ = aux_manager.get_kv_tensors()
        rank_counts = setup_ctx.rank_token_counts
        if rank_counts is None:
            rank_counts = torch.full(
                (setup_ctx.world_size,),
                setup_ctx.local_bsz,
                dtype=torch.int64,
                device=setup_ctx.device,
            )

        for layer_idx, decoder_layer in enumerate(layers):
            wrapper = decoder_layer.self_attn
            indexer = getattr(wrapper.module, "indexer", None)
            if indexer is None and layer_idx == 0:
                raise RuntimeError(
                    "Layer 0: GLM-5 whole-model graph requires a DSA indexer on the first layer"
                )
            if getattr(wrapper, "_fp8_absorb_weights", None) is None:
                wrapper.initialize_decode_absorb()
            if indexer is not None and (
                getattr(wrapper, "_fused_wqb_weights", None) is None
                or getattr(wrapper, "_indexer_cuda_module", None) is None
            ):
                wrapper.initialize_fused_kernels()
            if getattr(wrapper, "_fp8_absorb_weights", None) is None:
                raise RuntimeError(
                    f"Layer {layer_idx}: GLM-5 whole-model graph requires FP8 absorb weights"
                )
            if (
                getattr(wrapper, "_fp8_qkv_a_proj", None) is None
                or getattr(wrapper, "_fp8_qkv_a_scale", None) is None
            ):
                raise RuntimeError(
                    f"Layer {layer_idx}: GLM-5 whole-model graph requires fused Q-A/KV-A weights"
                )
            if indexer is not None:
                if getattr(wrapper, "_fused_wqb_weights", None) is None:
                    raise RuntimeError(
                        f"Layer {layer_idx}: GLM-5 whole-model graph requires fused WQB weights"
                    )
                if getattr(wrapper, "_indexer_cuda_module", None) is None:
                    raise RuntimeError(
                        f"Layer {layer_idx}: GLM-5 whole-model graph requires fused indexer CUDA module"
                    )

        moe_not_ready = [
            layer_idx
            for layer_idx, decoder_layer in enumerate(layers)
            if hasattr(getattr(decoder_layer, "mlp", None), "experts_per_rank")
            and not getattr(getattr(decoder_layer, "mlp", None), "_fp8_blockwise_ready", False)
        ]
        if moe_not_ready:
            reason = (
                "GLM-5 whole-model CUDA graph requires all local MoE experts "
                "to be persistent and stacked for the 3D FP8 path; unavailable "
                f"for layers {moe_not_ready[:5]}{'...' if len(moe_not_ready) > 5 else ''}. "
                "Single-node partial-persistent expert configs can run eager/mixed "
                "decode, but cannot validate the real whole-model graph."
            )
            raise RuntimeError(reason)

        if setup_ctx.release_stale_graph_state is not None:
            setup_ctx.release_stale_graph_state(empty_cuda_cache=True)

        bucket_sizes = list(setup_ctx.bucketing.bucket_sizes)
        moe_layers = [
            layer.mlp for layer in layers
            if isinstance(getattr(layer, "mlp", None), Glm5MoE)
        ]
        moe_pool = None
        if moe_layers:
            first_moe = moe_layers[0]
            moe_pool = Glm5MoEGraphBufferPool(
                world_size=setup_ctx.world_size,
                hidden_size=first_moe.hidden_size,
                num_experts_per_tok=first_moe.num_experts_per_tok,
                num_local_experts=first_moe.experts_per_rank,
                intermediate_size=first_moe.config.moe_intermediate_size,
                device=setup_ctx.device,
                bucket_sizes=bucket_sizes,
                base_mtp=resolve_glm5_3d_mtp(setup_ctx.world_size * max(bucket_sizes)),
            )

        shared_dsa_buffers: Dict[Any, Any] = {}
        shared_reuse_buffers: Dict[Any, Any] = {}
        last_full_segment = None
        last_cos_table = None
        last_sin_table = None
        last_index_topk = None
        layer_segments = []
        for layer_idx, decoder_layer in enumerate(layers):
            wrapper = decoder_layer.self_attn
            indexer = wrapper.module.indexer
            primary_blocked_k = primary_k_cache[layer_idx]
            if indexer is None:
                if last_full_segment is None:
                    raise RuntimeError(
                        "GLM-5 whole-model graph: first layer has no DSA "
                        "indexer; layer 0 must be a full indexer layer"
                    )
                from batchgen.models.glm.glm5.reuse_topk_segment import (
                    Glm5ReuseTopkAttnSegment,
                )
                dsa_segment = Glm5ReuseTopkAttnSegment(
                    wrapper=wrapper,
                    primary_blocked_k=primary_blocked_k,
                    primary_page_table=primary_page_table,
                    absorb_weights=wrapper._fp8_absorb_weights,
                    cos_table=last_cos_table,
                    sin_table=last_sin_table,
                    max_seqlen=graph_max_seqlen,
                    index_topk=last_index_topk,
                    page_size=primary_page_size,
                    topk_source=last_full_segment,
                    all_short=all_short,
                    shared_buffers=shared_reuse_buffers,
                )
            else:
                aux_blocked_k = aux_k_cache[aux_manager.resolve_physical_layer(layer_idx)]
                dummy = torch.empty(
                    1,
                    1,
                    indexer.rope_head_dim,
                    device=primary_blocked_k.device,
                    dtype=torch.bfloat16,
                )
                cos_table, sin_table = indexer.rotary_emb(dummy, seq_len=graph_max_seqlen)
                dsa_segment = Glm5FullDsaAttnSegment(
                    wrapper=wrapper,
                    primary_blocked_k=primary_blocked_k,
                    aux_blocked_k=aux_blocked_k,
                    primary_page_table=primary_page_table,
                    aux_page_table=aux_page_table,
                    wq_b_weights=wrapper._fused_wqb_weights,
                    absorb_weights=wrapper._fp8_absorb_weights,
                    cuda_module=wrapper._indexer_cuda_module,
                    cos_table=cos_table,
                    sin_table=sin_table,
                    max_seqlen=graph_max_seqlen,
                    index_topk=indexer.index_topk,
                    page_size=primary_page_size,
                    aux_page_size=aux_page_size,
                    all_short=all_short,
                    shared_buffers=shared_dsa_buffers,
                )
                last_full_segment = dsa_segment
                last_cos_table = cos_table
                last_sin_table = sin_table
                last_index_topk = indexer.index_topk
            moe_segment = None
            moe = getattr(decoder_layer, "mlp", None)
            if isinstance(moe, Glm5MoE):
                moe_segment = Glm5MoEGraphSegment(
                    moe,
                    moe_pool,
                    moe.comm,
                    world_size=setup_ctx.world_size,
                    rank=setup_ctx.rank,
                    device=setup_ctx.device,
                )
            layer_segments.append(
                Glm5DecoderLayerGraphSegment(
                    layer=decoder_layer,
                    dsa_segment=dsa_segment,
                    moe_segment=moe_segment,
                    device=setup_ctx.device,
                    world_size=setup_ctx.world_size,
                    capture_local_bsz=setup_ctx.local_bsz,
                    capture_rank_token_counts=rank_counts,
                )
            )

        vocab_size = getattr(setup_ctx.model, "vocab_size", None) or setup_ctx.model.config.vocab_size
        hidden_size = setup_ctx.model.config.hidden_size
        compare_probe_layers = self._parse_probe_layers(setup_ctx.debug_values, len(layers))
        whole_seg = Glm5WholeModelSegment(
            model=setup_ctx.model,
            device=setup_ctx.device,
            world_size=setup_ctx.world_size,
            max_pages_per_seq=primary_page_table.shape[1],
            max_aux_pages_per_seq=aux_page_table.shape[1],
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_bucket_size=setup_ctx.bucketing._max_bucket,
            max_seqlen=graph_max_seqlen,
            include_embedding=True,
            include_lm_head=True,
            compare_probe_layers=compare_probe_layers,
            layer_segments=layer_segments,
            aux_kv_staging_dtype=aux_manager.config.kv_dtype,
            stage_kv_for_offload=not setup_ctx.disable_decode_host_kv_staging,
        )
        segment_name = make_glm5_whole_model_graph_segment_name()
        first_wrapper = layers[0].self_attn.module
        num_heads = int(getattr(first_wrapper, "num_heads", 64))
        bundle = SegmentBundle(whole_model=whole_seg)
        self._ctx = _Glm5AdapterContext(
            model=setup_ctx.model,
            bucketing=setup_ctx.bucketing,
            gpu_kv_manager=gpu_manager,
            world_size=setup_ctx.world_size,
            rank=setup_ctx.rank,
            device=setup_ctx.device,
            max_seqlen_cap=graph_max_seqlen,
            whole_model_segment=whole_seg,
            bundle=bundle,
            num_heads=num_heads,
            index_topk=index_topk_cfg,
        )

        probe = None
        if setup_ctx.criticality_probe_request is not None:
            probe = self.install_criticality_probe(
                setup_ctx.criticality_probe_request,
                whole_model_segment=whole_seg,
                device=setup_ctx.device,
            )

        ordered_buckets = tuple(sorted((int(b) for b in capture_buckets), reverse=True))
        self._all_short = all_short
        self._index_topk = index_topk_cfg
        self._capture_attempted = True
        self._whole_model_active = True
        self._unavailable_reason = None
        logger.info(
            "Rank %s: capturing GLM-5 whole-model CUDA graph "
            "segment=%s buckets=%s, context_capacity=%s",
            setup_ctx.rank,
            segment_name,
            list(capture_buckets),
            graph_max_seqlen,
        )
        return CapturePlan(
            segments=((segment_name, whole_seg),),
            whole_model_segment=whole_seg,
            whole_model_segment_name=segment_name,
            whole_model_graph=True,
            capture_buckets=ordered_buckets,
            per_bucket_capture=True,
            requires_collective_barrier=True,
            max_seqlen_cap=graph_max_seqlen,
            criticality_probe=probe,
            update_criticality_probe=True,
            release_stale_before_capture=False,
            metadata={
                "moe_layers": moe_layers,
                "num_heads": num_heads,
                "capture_buckets_display": list(capture_buckets),
            },
        )

    def bind_capture_inputs(
        self,
        segment: Optional[CapturableSegment],
        bucket: int,
        setup_ctx: CaptureSetupContext,
    ) -> None:
        if segment is None:
            return
        segment.set_capture_inputs(
            input_ids=torch.empty((0, 1), dtype=torch.int64, device=setup_ctx.device),
            cache_seqlens=torch.empty((0,), dtype=torch.int32, device=setup_ctx.device),
            position_ids=torch.empty((0, 1), dtype=torch.int64, device=setup_ctx.device),
            primary_slot_indices=torch.empty((0,), dtype=torch.int32, device=setup_ctx.device),
            aux_slot_indices=torch.empty((0,), dtype=torch.int32, device=setup_ctx.device),
            rank_token_counts=torch.zeros((setup_ctx.world_size,), dtype=torch.int64, device=setup_ctx.device),
            num_valid_tokens=torch.zeros((1,), dtype=torch.int32, device=setup_ctx.device),
        )

    def on_capture_oom(
        self,
        bucket: Optional[int],
        manager: CUDAGraphManager,
        exc: BaseException,
        setup_ctx: CaptureSetupContext,
    ) -> bool:
        if bucket is not None:
            self.record_capture_failure(bucket=int(bucket))
        self._whole_model_active = False
        self._all_short = False
        self._index_topk = 0
        self._table_sig = None
        return False

    def post_capture_finalize(
        self,
        manager: CUDAGraphManager,
        plan: CapturePlan,
        setup_ctx: CaptureSetupContext,
    ) -> Dict[str, Any]:
        for bucket in plan.capture_buckets:
            sig = self.capture_signature(
                bucket=int(bucket),
                gpu_kv_manager=setup_ctx.gpu_kv_manager,
                max_seqlen=int(plan.max_seqlen_cap),
            )
            self.record_capture(
                segment_name=plan.whole_model_segment_name or SEGMENT_NAME_WHOLE_MODEL,
                bucket=int(bucket),
                signature=sig,
            )
        self._table_sig = self._table_signature(setup_ctx)
        self._whole_model_active = True
        moe_layers = plan.metadata.get("moe_layers") or ()
        for mlp in moe_layers[:1]:
            eager_moe_freed = mlp.release_eager_decode_buffers()
            if eager_moe_freed and setup_ctx.rank == 0:
                logger.info(
                    "Rank %s: released the eager MoE decode buffers "
                    "(%.3f GiB) after graph capture",
                    setup_ctx.rank,
                    eager_moe_freed / (1024 ** 3),
                )
        stats = manager.get_capture_stats()
        display_buckets = plan.metadata.get("capture_buckets_display", list(plan.capture_buckets))
        logger.info(
            "Rank %s: GLM-5 whole-model CUDA graph ready in %.0fms for buckets %s",
            setup_ctx.rank,
            stats["total_capture_time_ms"],
            display_buckets,
        )
        if self._timing_requested(setup_ctx.debug_values):
            logger.info(
                "[GLM5_WHOLE_GRAPH_TIMING] rank=%s buckets=%s capture_ms=%.3f",
                setup_ctx.rank,
                display_buckets,
                stats["total_capture_time_ms"],
            )
        return {}

    # ---- Capture-time ---------------------------------------------------

    def capture_signature(
        self,
        *,
        bucket: int,
        gpu_kv_manager: Any,
        max_seqlen: int,
    ) -> Hashable:
        """Page-table-storage fingerprint plus world_size/bucket/max_seqlen.

        Lifted from `_glm5_whole_model_graph_capture_signature` (worker:9823)
        with the additional invariants required to invalidate the graph on
        any of: world_size change, bucket-set change, max_seqlen change, or
        head-count change (audit §A finding #5), plus the requested decode
        criticality probe (None without one), whose spin nodes change the
        captured graph.
        """
        if gpu_kv_manager is None:
            return None
        primary_manager = getattr(gpu_kv_manager, "primary", gpu_kv_manager)
        aux_manager = getattr(gpu_kv_manager, "auxiliary", None)
        if aux_manager is None:
            return None

        def _table_sig(manager):
            get_storage = getattr(manager, "get_cuda_graph_page_table_storage", None)
            get_graph_table = getattr(manager, "get_cuda_graph_page_table", None)
            try:
                if get_storage is not None:
                    table = get_storage()
                else:
                    table = get_graph_table() if get_graph_table is not None else None
            except RuntimeError:
                return None
            if table is None:
                return None
            return (
                int(table.data_ptr()),
                tuple(int(dim) for dim in table.shape),
                str(table.dtype),
                str(table.device),
            )

        num_heads = int(self._ctx.num_heads) if self._ctx else 0
        return (
            SEGMENT_NAME_WHOLE_MODEL,
            int(bucket),
            int(max_seqlen),
            int(self.world_size),
            int(num_heads),
            _table_sig(primary_manager),
            _table_sig(aux_manager),
            self._round_criticality_probe_request,
        )

    def capture_inputs_for(
        self,
        *,
        bucket: int,
        segment_name: str,
        batch_state: BatchState,
    ) -> Dict[str, torch.Tensor]:
        """Empty-but-shape-correct runtime inputs for warmup+capture.

        Mirrors `_make_glm5_whole_model_capture_inputs` (worker:10533): the
        captured graph is forward-only and warmup MUST NOT mutate the real
        KV cache, so the bound inputs have batch dim 0 (capture-time stub)
        except for `rank_token_counts` which is world-size-shaped.
        `Glm5WholeModelSegment.set_capture_inputs` validates this dict against
        `get_static_input_specs` and rejects both unknown and missing keys.
        """
        self._require_ctx()
        device = self._ctx.device
        empty_inputs = {
            "input_ids": torch.empty((0, 1), dtype=torch.int64, device=device),
            "cache_seqlens": torch.empty((0,), dtype=torch.int32, device=device),
            "position_ids": torch.empty((0, 1), dtype=torch.int64, device=device),
            "primary_slot_indices": torch.empty((0,), dtype=torch.int32, device=device),
            "aux_slot_indices": torch.empty((0,), dtype=torch.int32, device=device),
            "rank_token_counts": torch.zeros(
                (self.world_size,), dtype=torch.int64, device=device,
            ),
            "num_valid_tokens": torch.zeros((1,), dtype=torch.int32, device=device),
        }
        host_embed = self._host_resident_embed()
        if host_embed is not None:
            empty_inputs.pop("input_ids")
            empty_inputs["inputs_embeds"] = torch.empty(
                (0, 1, host_embed.embedding_dim),
                dtype=host_embed.host_weight.dtype,
                device=device,
            )
        return empty_inputs

    # ---- Step-time ------------------------------------------------------

    def validate_decode_batch_admission(
        self,
        decode_batch: Sequence[int],
        global_batch: Any,
    ) -> None:
        if decode_batch and self._all_short:
            index_topk = int(self._index_topk or 0)
            if index_topk:
                over_budget = [
                    uuid for uuid in decode_batch
                    if int(global_batch.get_sequence(uuid).kv_token_budget) > index_topk
                ]
                if over_budget:
                    raise RuntimeError(
                        "GLM-5 all_short whole-model graph lifetime cannot admit "
                        f"{len(over_budget)} sequence(s) with kv_token_budget > "
                        f"index_topk={index_topk} (first: {over_budget[0]}); "
                        "restart the server for workloads with longer budgets"
                    )

    def needs_capture_for_batch(
        self,
        existing_manager: Optional[CUDAGraphManager],
        *,
        max_rank_bsz: int,
        gpu_kv_manager: Any,
        log_state_change: bool = False,
        rank: int = 0,
    ) -> bool:
        if self._unavailable_reason:
            return False
        max_bsz = int(max_rank_bsz or 0)
        if max_bsz <= 0:
            return False
        capture_attempted = bool(self._capture_attempted)
        if existing_manager is None or not self._whole_model_active:
            return not capture_attempted
        try:
            bucket = existing_manager.bucketing.get_padded_size(max_bsz)
        except ValueError:
            return False
        if bucket in self._failed_buckets:
            return False
        if not existing_manager.has_bucket_for_all_segments(max_bsz):
            return not capture_attempted
        current_max_seqlen = int(AttnWrapperBase.current_phase_state().max_seqlen or 0)
        captured_max_seqlen = int(self._ctx.max_seqlen_cap) if self._ctx is not None else 0
        if (
            current_max_seqlen > 0
            and captured_max_seqlen > 0
            and current_max_seqlen > captured_max_seqlen
        ):
            if log_state_change and capture_attempted and not self._state_change_logged:
                logger.info(
                    "Rank %s: GLM-5 whole-model CUDA graph max_seqlen %s is below "
                    "current decode max_seqlen %s; using eager decode instead of recapturing",
                    rank,
                    captured_max_seqlen,
                    current_max_seqlen,
                )
                self._state_change_logged = True
            return not capture_attempted
        sig = self._table_signature_from_managers(
            gpu_kv_manager,
            probe_request=self._round_criticality_probe_request,
        )
        if self._table_sig is not None and sig != self._table_sig:
            if log_state_change and capture_attempted and not self._state_change_logged:
                logger.info(
                    "Rank %s: GLM-5 whole-model CUDA graph page-table storage "
                    "changed after configured capture; using eager decode instead of recapturing",
                    rank,
                )
                self._state_change_logged = True
            return not capture_attempted
        return False

    def on_decode_step_pre_forward(
        self,
        *,
        manager: Optional[CUDAGraphManager],
        local_bsz: int,
        max_rank_bsz: int,
        rank_counts: Any,
        gpu_kv_manager: Any,
        decode_iter: int,
        rank: int,
        graph_required: bool = False,
    ) -> None:
        if graph_required and self.needs_capture_for_batch(
            manager,
            max_rank_bsz=max_rank_bsz,
            gpu_kv_manager=gpu_kv_manager,
            log_state_change=True,
            rank=rank,
        ):
            logger.info(
                "Rank %s: GLM-5 whole-model CUDA graph was not captured "
                "during decode configuration; using eager decode instead of "
                "capturing in the decode loop",
                rank,
            )
            self._capture_attempted = True

        debug = AttnWrapperBase.current_phase_state().batchgen_debug
        if not isinstance(debug, dict) or not self._debug_flag_enabled(
            debug.get("glm5_graph_path_log")
        ):
            return
        probe_state = BatchState(
            local_bsz=int(local_bsz),
            max_rank_bsz=int(max_rank_bsz),
            rank_token_counts=rank_counts,
            cache_seqlens=None,
            position_ids=None,
            max_seqlen=int(AttnWrapperBase.current_phase_state().max_seqlen or 0),
            cur_batch_sequence_ids=(),
            gpu_kv_manager=gpu_kv_manager,
            decode_iter=int(decode_iter),
            graph_required=bool(graph_required),
        )
        decision = self.eligibility(probe_state)
        whole_path = (
            "graph"
            if decision.mode is GraphMode.WHOLE_MODEL
            else ("disabled" if not graph_required else "eager")
        )
        counts_repr = (
            None
            if rank_counts is None
            else f"device_tensor(shape={tuple(rank_counts.shape)})"
        )
        logger.info(
            "[GLM5_GRAPH_PATH] rank=%s decode_iter=%s local_bsz=%s "
            "max_rank_bsz=%s rank_counts=%s "
            "whole=%s whole_bucket=%s whole_reason=%s",
            rank,
            decode_iter,
            local_bsz,
            max_rank_bsz,
            counts_repr,
            whole_path,
            decision.bucket,
            decision.reason,
        )

    def eligibility(self, batch_state: BatchState) -> GraphDecision:
        """Single state machine for GLM-5 whole-model decode replay eligibility."""
        def _eager(
            bucket: Optional[int],
            reason: str,
            *,
            span_exceeded: Optional[Tuple[int, int]] = None,
        ) -> GraphDecision:
            return GraphDecision(
                mode=GraphMode.EAGER,
                bucket=bucket,
                reason=reason,
                fail_on_eager=bool(batch_state.graph_required and span_exceeded is None),
                span_exceeded=span_exceeded,
            )

        if self._unavailable_reason:
            return _eager(None, "unavailable")

        if self._ctx is None:
            return _eager(None, "adapter_not_built")

        max_rank_bsz = int(batch_state.max_rank_bsz)
        if max_rank_bsz <= 0:
            return _eager(None, "empty_global_batch")

        bucketing = self._ctx.bucketing
        try:
            bucket = bucketing.get_padded_size(max_rank_bsz)
        except ValueError:
            return _eager(None, "over_bucket")

        if bucket in self._failed_buckets:
            return _eager(bucket, "failed_bucket")

        # max_seqlen check: AttnWrapperBase phase state reflects current decode
        # max_seqlen; segment.max_seqlen is what was captured.
        current_max_seqlen = int(AttnWrapperBase.current_phase_state().max_seqlen or 0)
        captured_max_seqlen = int(self._ctx.max_seqlen_cap)
        if (
            current_max_seqlen > 0
            and captured_max_seqlen > 0
            and current_max_seqlen > captured_max_seqlen
        ):
            return _eager(
                bucket,
                "max_seqlen_exceeds_capture",
                span_exceeded=(current_max_seqlen, captured_max_seqlen),
            )

        # An all_short capture never runs indexer scoring, so rows past
        # index_topk must leave the graph; eager still selects top-k.
        index_topk_cfg = int(self._index_topk or 0)
        if self._all_short and index_topk_cfg > 0 and current_max_seqlen > index_topk_cfg:
            return _eager(bucket, "all_short_exceeded")

        # Capture-signature check.
        sig = self.capture_signature(
            bucket=bucket,
            gpu_kv_manager=self._ctx.gpu_kv_manager,
            max_seqlen=captured_max_seqlen,
        )
        captured_sig = self._captured_signatures.get((SEGMENT_NAME_WHOLE_MODEL, bucket))
        if captured_sig is None:
            return _eager(bucket, "bucket_not_captured")
        if captured_sig != sig:
            return _eager(bucket, "page_table_storage_changed")

        return GraphDecision(mode=GraphMode.WHOLE_MODEL, bucket=bucket, reason="captured")

    def prepare_replay_inputs(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        segment_name: str,
    ) -> Dict[str, torch.Tensor]:
        """Build the kwargs dict for `manager.replay(SEGMENT_NAME_WHOLE_MODEL, ...)`.

        Reuses a pre-allocated 1-element GPU ``num_valid_tokens`` tensor updated
        only when ``local_bsz`` changes (zero per-step allocation or host sync).
        """
        self._require_ctx()

        device = self._ctx.device
        gpu_manager = batch_state.gpu_kv_manager or self._ctx.gpu_kv_manager
        primary_manager = getattr(gpu_manager, "primary", gpu_manager)
        aux_manager = getattr(gpu_manager, "auxiliary", None)
        if aux_manager is None:
            aux_manager = getattr(self._ctx.gpu_kv_manager, "auxiliary", None)
        if aux_manager is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter.prepare_replay_inputs requires auxiliary GPU KV manager"
            )

        local_bsz = int(batch_state.local_bsz)
        active_sequence_ids = list(batch_state.cur_batch_sequence_ids or ())

        def _graph_slots(manager):
            ensure_graph_table = getattr(manager, "ensure_cuda_graph_page_table", None)
            if ensure_graph_table is not None:
                ensure_graph_table(active_sequence_ids)
            slot_indices = manager.page_table_slot_index_tensor
            if slot_indices is None:
                slot_indices = torch.arange(
                    local_bsz, dtype=torch.int32, device=device,
                )
            return slot_indices[:local_bsz].to(dtype=torch.int32, device=device)

        cache_seqlens = batch_state.cache_seqlens
        position_ids = batch_state.position_ids
        if cache_seqlens is None or position_ids is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter.prepare_replay_inputs requires cache_seqlens and position_ids"
            )
        if local_bsz > 0:
            cache_seqlens_i32 = cache_seqlens[:local_bsz].to(dtype=torch.int32, device=device)
            position_ids_i64 = position_ids[:local_bsz].to(dtype=torch.int64, device=device)
        else:
            cache_seqlens_i32 = torch.empty((0,), dtype=torch.int32, device=device)
            position_ids_i64 = torch.empty((0, 1), dtype=torch.int64, device=device)

        if self._num_valid_tokens_buf is None or self._num_valid_tokens_buf.device != device:
            self._num_valid_tokens_buf = torch.empty((1,), dtype=torch.int32, device=device)
            self._num_valid_tokens_bsz = -1
        if self._num_valid_tokens_bsz != local_bsz:
            self._num_valid_tokens_buf.fill_(local_bsz)
            self._num_valid_tokens_bsz = local_bsz

        rank_token_counts = batch_state.rank_token_counts
        if rank_token_counts is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter.prepare_replay_inputs requires rank_token_counts "
                "(globally-synced count per rank)"
            )
        input_ids = batch_state.input_ids
        if input_ids is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter.prepare_replay_inputs requires input_ids "
                "(next-token tensor for this step)"
            )

        replay_inputs = {
            "input_ids": input_ids[:local_bsz],
            "cache_seqlens": cache_seqlens_i32,
            "position_ids": position_ids_i64,
            "primary_slot_indices": _graph_slots(primary_manager),
            "aux_slot_indices": _graph_slots(aux_manager),
            "rank_token_counts": rank_token_counts,
            "num_valid_tokens": self._num_valid_tokens_buf,
        }
        host_embed = self._host_resident_embed()
        if host_embed is not None:
            # The embedding table lives in host memory, which a captured graph
            # cannot read. Gather this step's rows here, outside capture, and
            # hand them to the graph's address-stable `inputs_embeds` buffer.
            # `input_ids` has no static buffer in that build, so sending it
            # would be a KeyError from the graph manager.
            #
            # Full bucket, not just the live rows: the device-resident build
            # fed the graph a bucket-sized `input_ids` buffer whose padding
            # rows were id 0, so its padded hidden states were embed[0], not
            # zeros. `manager.replay` zero-fills any short input, so handing it
            # `local_bsz` rows would silently change what the padded rows carry.
            # Padding is masked downstream, but matching the old bytes exactly
            # is what makes this change provably numerics-neutral.
            bucket = int(
                self._ctx.bucketing.get_padded_size(int(batch_state.max_rank_bsz))
            )
            padded_ids = torch.zeros((bucket, 1), dtype=torch.int64, device=device)
            if local_bsz:
                padded_ids[:local_bsz] = input_ids[:local_bsz].reshape(local_bsz, 1)
            replay_inputs.pop("input_ids")
            replay_inputs["inputs_embeds"] = host_embed(padded_ids)
        return replay_inputs

    def stage_post_graph_kv(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        graph_outputs: Dict[str, torch.Tensor],
    ) -> None:
        """Single-clone contiguous KV staging.

        Lifted from worker:12246-12295 with audit §A finding #6 applied:
        primary/aux contiguous clones only — no per-layer fallback branch.
        """
        self._require_ctx()
        seg = self._ctx.whole_model_segment
        if seg is None:
            return
        bsz = int(batch_state.local_bsz)
        if bsz <= 0:
            return

        primary_cb = AttnWrapperBase.current_phase_state().kv_append_callback
        aux_cb = AttnWrapperBase.current_phase_state().kv_append_callback_aux

        primary_buf = getattr(seg, "_kv_key_buffer", None)
        if primary_cb is not None and primary_buf is not None:
            primary_stage = primary_buf[:, :bsz].clone()
            num_layers = primary_stage.shape[0]
            for layer_idx in range(num_layers):
                primary_cb(layer_idx, primary_stage[layer_idx], None)

        aux_buf = getattr(seg, "_aux_kv_key_buffer", None)
        if aux_cb is not None and aux_buf is not None:
            aux_stage = aux_buf[:, :bsz].clone()
            # One clone for the scales too (page-split aux only): the host
            # region takes the quantized keys and their fp32 per-token scales
            # together, so a layer must never hand over one without the other.
            aux_scale_buf = getattr(seg, "_aux_kv_scale_buffer", None)
            aux_scale_stage = (
                None if aux_scale_buf is None else aux_scale_buf[:, :bsz].clone()
            )
            num_layers = aux_stage.shape[0]
            for layer_idx in range(num_layers):
                aux_cb(
                    layer_idx,
                    aux_stage[layer_idx],
                    None,
                    None if aux_scale_stage is None else aux_scale_stage[layer_idx],
                )

    # ---- Compare / debug ------------------------------------------------

    def run_eager_reference(
        self,
        *,
        segment_name: str,
        batch_state: BatchState,
        captured_inputs: Dict[str, torch.Tensor],
        probe_layers: Iterable[int] = (),
    ) -> Dict[str, torch.Tensor]:
        """Eager-path forward via `Glm5WholeModelSegment.run_model_with_probes`.

        Binds the exact ClassVars the graph forward expects via CaptureContext
        (audit §A findings #8/#9). Does NOT install kv_append_callback — eager
        path does not stage KV; the worker's post-replay path stages from the
        graph buffers only.
        """
        self._require_ctx()
        seg = self._ctx.whole_model_segment
        if seg is None:
            return {}

        ctx_attrs: Dict[str, Any] = {
            "cache_seqlens": captured_inputs.get("cache_seqlens"),
            "position_ids": captured_inputs.get("position_ids"),
            "max_seqlen": int(self._ctx.max_seqlen_cap),
            "kv_append_callback": None,
            "kv_append_callback_aux": None,
        }
        with CaptureContext(AttnWrapperBase, ctx_attrs):
            outputs = seg.run_model_with_probes(
                input_ids=captured_inputs.get("input_ids"),
                inputs_embeds=captured_inputs.get("inputs_embeds"),
                position_ids=captured_inputs["position_ids"],
                cache_seqlens=captured_inputs.get("cache_seqlens"),
                primary_slot_indices=captured_inputs.get("primary_slot_indices"),
                aux_slot_indices=captured_inputs.get("aux_slot_indices"),
                num_valid_tokens=captured_inputs.get("num_valid_tokens"),
                rank_token_counts=captured_inputs.get("rank_token_counts"),
                use_layer_segments=False,
            )
        out: Dict[str, torch.Tensor] = dict(outputs)
        for layer_idx in list(probe_layers):
            probe_key_seg = seg._probe_output_name(int(layer_idx))
            if probe_key_seg in out:
                out[f"hidden_states_layer_{int(layer_idx)}"] = out.pop(probe_key_seg)
        return out

    def debug_options(self, batch_state: BatchState) -> DebugOpts:
        debug = (
            batch_state.debug_values
            if batch_state.debug_values is not None
            else AttnWrapperBase.current_phase_state().batchgen_debug
        )
        env_opts = DecodeGraphFlags.from_env().to_debug_opts()
        if not isinstance(debug, dict) or not debug:
            return env_opts
        cache_key = (id(debug), env_opts)
        if self._debug_cache_key == cache_key and self._debug_cache_opts is not None:
            return self._debug_cache_opts
        compare = bool(
            env_opts.compare_against_eager
            or self._debug_flag_enabled(debug.get("glm5_whole_model_graph_compare"))
        )
        timing = bool(
            env_opts.timing
            or self._debug_flag_enabled(debug.get("glm5_whole_model_graph_timing"))
            or compare
        )
        fail_on_mismatch = bool(
            env_opts.fail_on_mismatch
            or self._debug_flag_enabled(debug.get("glm5_whole_model_graph_compare_fail"))
        )
        log_path = bool(
            env_opts.log_path_breadcrumbs
            or self._debug_flag_enabled(debug.get("glm5_graph_path_log"))
        )
        atol = (
            self._parse_compare_tolerance(debug, "glm5_whole_model_graph_compare_atol")
            if "glm5_whole_model_graph_compare_atol" in debug
            else env_opts.compare_atol
        )
        rtol = (
            self._parse_compare_tolerance(debug, "glm5_whole_model_graph_compare_rtol")
            if "glm5_whole_model_graph_compare_rtol" in debug
            else env_opts.compare_rtol
        )
        ctx_model = getattr(self._ctx, "model", None) if self._ctx is not None else None
        num_layers = (
            len(ctx_model.model.layers)
            if ctx_model is not None and hasattr(ctx_model, "model")
            else int(getattr(self.model_config, "num_hidden_layers", 0) or 0)
        )
        probe_layers = (
            self._parse_probe_layers(debug, num_layers)
            if "glm5_whole_model_graph_probe_layers" in debug
            else env_opts.probe_layers
        )
        opts = DebugOpts(
            compare_against_eager=compare,
            fail_on_mismatch=fail_on_mismatch,
            log_path_breadcrumbs=log_path,
            timing=timing,
            compare_atol=atol,
            compare_rtol=rtol,
            probe_layers=probe_layers,
        )
        self._debug_cache_key = cache_key
        self._debug_cache_opts = opts
        return opts

    def release_all(self, *, manager: Optional[CUDAGraphManager]) -> None:
        super().release_all(manager=manager)
        self._ctx = None
        self._captured_signatures.clear()
        self._failed_buckets.clear()
        self._capture_attempted = False
        self._fallback_warned.clear()
        self._state_change_logged = False
        self._all_short = False
        self._index_topk = 0
        self._unavailable_reason = None
        self._table_sig = None
        self._whole_model_active = False
        self._num_valid_tokens_buf = None
        self._num_valid_tokens_bsz = -1
        self._debug_cache_key = None
        self._debug_cache_opts = None

    def release_context(self) -> None:
        # _ctx pins model + whole_model_segment + gpu_kv_manager + bundle;
        # they must drop here so deep_free_model_memory's empty_cache can
        # release the segment's static KV buffers and the decode model.
        # _failed_buckets is preserved so a stale bucket isn't retried.
        self._ctx = None
        self._captured_signatures.clear()
        self._capture_attempted = False
        self._state_change_logged = False
        self._all_short = False
        self._index_topk = 0
        self._unavailable_reason = None
        self._table_sig = None
        self._whole_model_active = False
        self._num_valid_tokens_buf = None
        self._num_valid_tokens_bsz = -1
        self._debug_cache_key = None
        self._debug_cache_opts = None

    # ---- Worker hooks (Phase B): record capture / failure -----

    def record_capture(self, *, segment_name: str, bucket: int, signature: Hashable) -> None:
        """Worker calls after a successful warmup+capture so `eligibility`
        knows the bucket is ready and pins the signature snapshot.
        """
        self._captured_signatures[(segment_name, int(bucket))] = signature
        self._capture_attempted = True

    def record_capture_failure(self, *, bucket: int) -> None:
        self._failed_buckets.add(int(bucket))
        self._capture_attempted = True

    # ---- Private helpers ------------------------------------------------

    def _require_ctx(self) -> None:
        if self._ctx is None:
            raise RuntimeError(
                "Glm5CudaGraphAdapter has no build context; call build_segments() first"
            )

    def _host_resident_embed(self):
        """``embed_tokens`` when its table is host-resident, else None.

        Duck-typed on the module's ``host_resident`` marker so the adapter does
        not depend on where the table came from.
        """
        if self._ctx is None:
            return None
        embed = getattr(
            getattr(self._ctx.model, "model", None), "embed_tokens", None
        )
        return embed if getattr(embed, "host_resident", False) else None


__all__ = ["Glm5CudaGraphAdapter", "SEGMENT_NAME_WHOLE_MODEL"]
