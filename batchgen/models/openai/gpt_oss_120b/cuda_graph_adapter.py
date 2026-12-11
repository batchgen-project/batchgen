"""GPT-OSS-120B implementation of ``ModelCudaGraphAdapter``.

Owns GPT-OSS decode CUDA-graph pre-warming (sinks + RoPE), segment construction
(``WholeModelSegment`` by default, or per-layer ``FullAttnSegment`` +
``MoEComputeSegment``), post-capture layer activation, and replay input
preparation so ``batchgen/worker/graph_runtime.py`` holds zero GPT-OSS imports
or branches.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Hashable, Iterable, List, Optional, Sequence, Tuple

import torch

from batchgen.cuda_graph.adapter import (
    BatchState,
    CapturePlan,
    CaptureReuseDecision,
    CaptureSetupContext,
    GraphDecision,
    GraphMode,
    ModelCudaGraphAdapter,
    SegmentBundle,
)
from batchgen.cuda_graph.buckets import generate_bucket_sizes
from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CapturableSegment,
    CUDAGraphManager,
)
from batchgen.models.openai.gpt_oss_120b.whole_model_graph_inputs import (
    whole_model_replay_page_inputs,
)

from .speculative import validate_capture_layer_indices

logger = logging.getLogger(__name__)

SEGMENT_NAME_WHOLE_MODEL = "whole_model"


@dataclass
class _GptOssAdapterContext:
    model: torch.nn.Module
    bucketing: BatchSizeBucketing
    gpu_kv_manager: Any
    world_size: int
    rank: int
    device: torch.device
    max_seqlen_cap: int
    whole_model_segment: Optional[CapturableSegment]
    bundle: SegmentBundle
    use_whole_model: bool = True
    has_moe_graph: bool = False


class GptOssCudaGraphAdapter(ModelCudaGraphAdapter):
    """GPT-OSS-120B decode CUDA-graph adapter (whole-model default)."""

    DEFAULT_NUM_BUCKETS = 9

    def __init__(
        self,
        *,
        model_config: Any,
        engine_config: Any,
        world_size: int,
        rank: int,
        use_whole_model: bool = True,
        capture_layer_indices: tuple[int, ...] = (),
    ):
        self.model_config = model_config
        self.engine_config = engine_config
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.use_whole_model = bool(use_whole_model)
        self.capture_layer_indices = validate_capture_layer_indices(
            capture_layer_indices, model_config.num_hidden_layers
        )
        if self.capture_layer_indices and not self.use_whole_model:
            raise ValueError("Static hidden-state capture requires whole-model graphs")
        self._ctx: Optional[_GptOssAdapterContext] = None
        self._captured_signatures: Dict[Tuple[str, int], Hashable] = {}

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
        if self.use_whole_model:
            return [GraphMode.WHOLE_MODEL]
        return [GraphMode.LAYER]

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
        from batchgen.models.openai.gpt_oss_120b.cuda_graph_segments import (
            FullAttnSegment,
            GroupedBF16MoESegment,
            MoEComputeSegment,
            MoESegment,
            SharedMoEBufferPool,
            WholeModelSegment,
        )

        max_rope_len = int(max_seqlen_cap)
        page_size_tokens = int(gpu_kv_manager.config.page_size_tokens)
        max_seq_len = int(getattr(model.config, "max_position_embeddings", max_rope_len))
        max_pages = (max_seq_len + page_size_tokens - 1) // page_size_tokens

        moe_pool = None
        attn_segments: Dict[str, CapturableSegment] = {}
        moe_segments_by_layer: Dict[int, CapturableSegment] = {}
        moe_compute_segments: Dict[str, CapturableSegment] = {}
        has_moe_graph = False

        # Build shared MoE buffer pool once from first persistent EP MoE layer.
        for layer_idx, decoder_layer in enumerate(model.model.layers):
            moe_decode = decoder_layer.mlp
            if (
                hasattr(moe_decode, "persistent_expert_indices")
                and len(moe_decode.persistent_expert_indices) > 0
                and hasattr(moe_decode, "comm")
                and moe_decode.comm is not None
            ):
                grouped_bf16 = moe_decode._bf16_gate_w_t is not None
                if (not grouped_bf16 and device.type == "cuda"
                        and torch.cuda.get_device_capability(device)[0] != 9):
                    raise ValueError("GPT-OSS graphs on this device require prepared BF16 experts")
                if moe_decode.non_persistent_expert_indices:
                    raise ValueError("GPT-OSS CUDA graphs require resident local experts")
                if moe_pool is None:
                    moe_pool = SharedMoEBufferPool(
                        world_size=world_size,
                        hidden_size=moe_decode.hidden_size,
                        total_experts=moe_decode.total_experts,
                        num_experts_per_tok=moe_decode.num_experts_per_tok,
                        num_local_experts=len(moe_decode.persistent_expert_indices),
                        N_intermediate=moe_decode.config.intermediate_size,
                        device=device,
                        use_wgmma=not grouped_bf16,
                    )
                    moe_pool.setup(bucketing.bucket_sizes)
                elif moe_pool.use_wgmma == grouped_bf16:
                    raise ValueError("GPT-OSS MoE layers must use the same graph backend")
                segment_type = GroupedBF16MoESegment if grouped_bf16 else MoESegment
                moe_seg = segment_type(
                    moe_decode,
                    moe_pool,
                    moe_decode.comm,
                    world_size,
                    rank,
                    device,
                )
                decoder_layer._moe_segment = moe_seg
                decoder_layer._moe_bucketing = bucketing
                moe_segments_by_layer[layer_idx] = moe_seg
                if not self.use_whole_model and not os.environ.get("BATCHGEN_MOE_EAGER"):
                    compute_type = GroupedBF16MoESegment if grouped_bf16 else MoEComputeSegment
                    moe_compute_seg = compute_type(
                        moe_decode,
                        moe_pool,
                        moe_decode.comm,
                        world_size,
                        rank,
                        device,
                        **({"compute_only": True} if grouped_bf16 else {}),
                    )
                    moe_compute_segments[f"layer_{layer_idx}_moe"] = moe_compute_seg
                    has_moe_graph = True

        whole_seg: Optional[CapturableSegment] = None
        if self.use_whole_model:
            vocab_size = getattr(model, "vocab_size", None) or model.config.vocab_size
            hidden_size = model.config.hidden_size
            whole_seg = WholeModelSegment(
                model=model,
                moe_pool=moe_pool,
                moe_segments=moe_segments_by_layer,
                device=device,
                max_pages_per_seq=max_pages,
                vocab_size=vocab_size,
                hidden_size=hidden_size,
                max_bucket_size=max(bucketing.bucket_sizes),
                capture_layer_indices=self.capture_layer_indices,
            )
            bundle = SegmentBundle(
                whole_model=whole_seg,
                shared_resources={"moe_pool": moe_pool} if moe_pool is not None else {},
            )
        else:
            flashinfer_graph_plans = {}
            for layer_idx, decoder_layer in enumerate(model.model.layers):
                attn_wrapper = decoder_layer.self_attn
                seg = FullAttnSegment(
                    decoder_layer,
                    attn_wrapper,
                    layer_idx,
                    max_rope_len,
                    max_pages,
                    page_size_tokens,
                )
                seg.flashinfer_graph_plans = flashinfer_graph_plans
                seg.flashinfer_attentions = [layer.self_attn for layer in model.model.layers]
                attn_segments[f"layer_{layer_idx}_full_attn"] = seg
            bundle = SegmentBundle(
                attn=attn_segments,
                moe=moe_compute_segments,
                shared_resources={"moe_pool": moe_pool} if moe_pool is not None else {},
            )

        self._ctx = _GptOssAdapterContext(
            model=model,
            bucketing=bucketing,
            gpu_kv_manager=gpu_kv_manager,
            world_size=world_size,
            rank=rank,
            device=device,
            max_seqlen_cap=max_rope_len,
            whole_model_segment=whole_seg,
            bundle=bundle,
            use_whole_model=self.use_whole_model,
            has_moe_graph=has_moe_graph,
        )
        return bundle

    # ---- Capture lifecycle ----------------------------------------------

    def check_capture_reuse(
        self,
        existing_manager: Optional[CUDAGraphManager],
        setup_ctx: CaptureSetupContext,
    ) -> CaptureReuseDecision:
        return CaptureReuseDecision(
            action="capture",
            capture_buckets=tuple(int(b) for b in setup_ctx.bucketing.bucket_sizes),
            reason="gpt_oss_capture",
        )

    def prepare_capture(
        self,
        setup_ctx: CaptureSetupContext,
        capture_buckets: Sequence[int],
    ) -> CapturePlan:
        max_rope_len = int(
            getattr(setup_ctx.model_config, "max_position_embeddings", 131072)
        )
        # Pre-warm: initialize sinks and RoPE cache before capture.
        for decoder_layer in setup_ctx.model.model.layers:
            wrapper = decoder_layer.self_attn
            if wrapper.sinks is None and wrapper.persistent and hasattr(wrapper.module, "sinks"):
                wrapper.sinks = wrapper.module.sinks.data.to(setup_ctx.device)
            elif wrapper.sinks is not None:
                wrapper.sinks = wrapper.sinks.to(setup_ctx.device)
            dummy = torch.zeros(
                1, 1, wrapper.num_kv_heads, wrapper.head_dim, device=setup_ctx.device
            )
            wrapper.module.rotary_emb(dummy, seq_len=max_rope_len)

        if setup_ctx.bind_capture_kv_manager is not None:
            setup_ctx.bind_capture_kv_manager(setup_ctx.gpu_kv_manager)

        bundle = self.build_segments(
            model=setup_ctx.model,
            bucketing=setup_ctx.bucketing,
            gpu_kv_manager=setup_ctx.gpu_kv_manager,
            world_size=setup_ctx.world_size,
            rank=setup_ctx.rank,
            device=setup_ctx.device,
            max_seqlen_cap=max_rope_len,
        )

        if self.use_whole_model and bundle.whole_model is not None:
            if setup_ctx.rank == 0:
                logging.info(
                    "CUDA graph capture: whole-model × %d buckets %s",
                    len(setup_ctx.bucketing.bucket_sizes),
                    setup_ctx.bucketing.bucket_sizes,
                )
            return CapturePlan(
                segments=((SEGMENT_NAME_WHOLE_MODEL, bundle.whole_model),),
                whole_model_segment=bundle.whole_model,
                whole_model_segment_name=SEGMENT_NAME_WHOLE_MODEL,
                whole_model_graph=True,
                capture_buckets=tuple(int(b) for b in capture_buckets),
                per_bucket_capture=False,
                requires_collective_barrier=True,
                max_seqlen_cap=max_rope_len,
            )

        has_moe_graph = bool(self._ctx and self._ctx.has_moe_graph)
        if setup_ctx.rank == 0:
            num_segs = "attn+moe" if has_moe_graph else "attn"
            logging.info(
                "CUDA graph capture: %d layers (%s) × %d buckets %s",
                len(setup_ctx.model.model.layers),
                num_segs,
                len(setup_ctx.bucketing.bucket_sizes),
                setup_ctx.bucketing.bucket_sizes,
            )
        segments: List[Tuple[str, CapturableSegment]] = [
            *bundle.attn.items(),
            *bundle.moe.items(),
        ]
        return CapturePlan(
            segments=tuple(segments),
            whole_model_segment=None,
            whole_model_segment_name=None,
            whole_model_graph=False,
            capture_buckets=tuple(int(b) for b in capture_buckets),
            per_bucket_capture=False,
            requires_collective_barrier=has_moe_graph,
            max_seqlen_cap=max_rope_len,
        )

    def post_capture_finalize(
        self,
        manager: CUDAGraphManager,
        plan: CapturePlan,
        setup_ctx: CaptureSetupContext,
    ) -> Dict[str, Any]:
        if plan.whole_model_graph:
            for layer in setup_ctx.model.model.layers:
                layer._graph_capture_mode = False
            for bucket in plan.capture_buckets:
                sig = self.capture_signature(
                    bucket=int(bucket),
                    gpu_kv_manager=setup_ctx.gpu_kv_manager,
                    max_seqlen=int(plan.max_seqlen_cap),
                )
                self.record_capture(
                    segment_name=SEGMENT_NAME_WHOLE_MODEL,
                    bucket=int(bucket),
                    signature=sig,
                )
            if setup_ctx.rank == 0:
                stats = manager.get_capture_stats()
                logging.info(
                    "CUDA graphs ready (whole-model): %.0fms",
                    stats["total_capture_time_ms"],
                )
        else:
            has_moe_graph = bool(self._ctx and self._ctx.has_moe_graph)
            for layer_idx, decoder_layer in enumerate(setup_ctx.model.model.layers):
                moe_name = f"layer_{layer_idx}_moe" if has_moe_graph else None
                decoder_layer.enable_cuda_graph(
                    manager,
                    full_attn_name=f"layer_{layer_idx}_full_attn",
                    moe_name=moe_name,
                )
            if setup_ctx.rank == 0:
                stats = manager.get_capture_stats()
                logging.info(
                    "CUDA graphs ready: %.0fms",
                    stats["total_capture_time_ms"],
                )
        return {}

    # ---- Capture-time & Step-time ---------------------------------------

    def capture_signature(
        self,
        *,
        bucket: int,
        gpu_kv_manager: Any,
        max_seqlen: int,
    ) -> Hashable:
        page_size = (
            int(gpu_kv_manager.config.page_size_tokens)
            if gpu_kv_manager is not None and getattr(gpu_kv_manager, "config", None) is not None
            else 0
        )
        return (
            SEGMENT_NAME_WHOLE_MODEL,
            int(bucket),
            int(max_seqlen),
            int(self.world_size),
            page_size,
            self.capture_layer_indices,
        )

    def capture_inputs_for(
        self,
        *,
        bucket: int,
        segment_name: str,
        batch_state: BatchState,
    ) -> Dict[str, torch.Tensor]:
        self._require_ctx()
        device = self._ctx.device
        max_pages = int(self._ctx.whole_model_segment.max_pages_per_seq)
        return {
            "input_ids": torch.empty((0, 1), dtype=torch.int64, device=device),
            "cache_seqlens": torch.empty((0,), dtype=torch.int32, device=device),
            "page_table": torch.empty((0, max_pages), dtype=torch.int32, device=device),
            "slot_indices": torch.empty((0,), dtype=torch.int32, device=device),
        }

    def eligibility(self, batch_state: BatchState) -> GraphDecision:
        if self._ctx is None or not self.use_whole_model:
            return GraphDecision(mode=GraphMode.EAGER, bucket=None, reason="adapter_not_built")
        max_rank_bsz = int(batch_state.max_rank_bsz)
        if max_rank_bsz <= 0:
            return GraphDecision(mode=GraphMode.EAGER, bucket=None, reason="empty_global_batch")
        try:
            bucket = self._ctx.bucketing.get_padded_size(max_rank_bsz)
        except ValueError:
            return GraphDecision(mode=GraphMode.EAGER, bucket=None, reason="over_bucket")
        if (SEGMENT_NAME_WHOLE_MODEL, bucket) not in self._captured_signatures:
            return GraphDecision(mode=GraphMode.EAGER, bucket=bucket, reason="bucket_not_captured")
        return GraphDecision(mode=GraphMode.WHOLE_MODEL, bucket=bucket, reason="captured")

    def prepare_replay_inputs(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        segment_name: str,
    ) -> Dict[str, torch.Tensor]:
        self._require_ctx()
        gpu_manager = batch_state.gpu_kv_manager or self._ctx.gpu_kv_manager
        batch_size = batch_state.local_bsz
        pt_slice, slot_slice = whole_model_replay_page_inputs(
            active_page_table=gpu_manager.page_table_gpu_table,
            slot_index_tensor=gpu_manager.page_table_slot_index_tensor,
            batch_size=batch_size,
            max_pages_per_seq=self._ctx.whole_model_segment.max_pages_per_seq,
            device=self._ctx.device,
        )
        return {
            "input_ids": batch_state.input_ids,
            "cache_seqlens": batch_state.cache_seqlens[:batch_size],
            "page_table": pt_slice,
            "slot_indices": slot_slice,
        }

    def stage_post_graph_kv(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        graph_outputs: Dict[str, torch.Tensor],
    ) -> None:
        return

    def run_eager_reference(
        self,
        *,
        segment_name: str,
        batch_state: BatchState,
        captured_inputs: Dict[str, torch.Tensor],
        probe_layers: Iterable[int] = (),
    ) -> Dict[str, torch.Tensor]:
        self._require_ctx()
        logits = self._ctx.model(captured_inputs["input_ids"], use_cache=False)
        return {"logits": logits}

    def release_all(self, *, manager: Optional[CUDAGraphManager]) -> None:
        super().release_all(manager=manager)
        self._ctx = None
        self._captured_signatures.clear()

    def release_context(self) -> None:
        self._ctx = None
        self._captured_signatures.clear()

    def record_capture(self, *, segment_name: str, bucket: int, signature: Hashable) -> None:
        self._captured_signatures[(segment_name, int(bucket))] = signature

    def _require_ctx(self) -> None:
        if self._ctx is None:
            raise RuntimeError(
                "GptOssCudaGraphAdapter has no build context; call build_segments() first"
            )


__all__ = ["GptOssCudaGraphAdapter", "SEGMENT_NAME_WHOLE_MODEL"]
