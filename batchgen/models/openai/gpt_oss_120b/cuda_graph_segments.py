"""CUDA Graph capturable segments for GPT-OSS-120B decode.

Segments:
  FullAttnSegment: RMSNorm → QKV → RoPE → KV write → FA → O_proj → post-attn norm
  MoESegment: AllGather → router → grouped WGMMA MoE → ReduceScatter
  WholeModelSegment: embedding → 36 decoder layers → final norm → lm_head (single graph)

SharedMoEBufferPool allocates max-bucket-sized buffers ONCE and creates
per-bucket views (slices sharing the same data_ptr). All 36 MoE layers
share a single pool instance — they execute sequentially so no conflicts.

Dynamic metadata (cache_seqlens, page_table) are static-address input buffers
whose contents are updated before each replay. KV cache and cos/sin tables
are at fixed GPU addresses. NCCL collectives use PyNccl (ctypes) for graph
compatibility.
"""

import logging
import os
from typing import Dict, List, Optional

import torch

from batchgen.cuda_graph.graph_manager import TensorSpec
from batchgen.models.wrappers.attention import AttnWrapperBase
from .speculative import validate_capture_layer_indices

logger = logging.getLogger(__name__)


class FullAttnSegment:
    """Full attention block as a single CUDA-graph-capturable segment.

    Inputs:  hidden_states [B, 1, hidden_size], cache_seqlens [B] int32,
             page_table [B, max_pages_per_seq] int32, slot_indices [B] int32
    Outputs: normed [B, 1, hidden_size] (MoE input), residual [B, 1, hidden_size]
    """

    def __init__(self, decoder_layer, attn_wrapper, layer_idx: int, max_seq_len: int,
                 max_pages_per_seq: int, page_size_tokens: int):
        # Pre-attn: RMSNorm
        self.ln_weight = decoder_layer.input_layernorm.weight
        self.ln_eps = decoder_layer.input_layernorm.eps

        # Pre-attn: QKV proj
        self.qkv_proj = attn_wrapper.module.qkv_proj
        self.qkv_weight = self.qkv_proj.weight  # [N, K] BF16
        self.qkv_bias = self.qkv_proj.bias       # [N] BF16 or None

        # Use WGMMA fused kernel when available (SM90+)
        from batchgen.ops.attention.fused_kernels import is_qkv_wgmma_available
        self.use_wgmma = is_qkv_wgmma_available()

        # Dimensions
        self.hidden_size = decoder_layer.hidden_size
        self.q_size = attn_wrapper.q_size
        self.kv_size = attn_wrapper.kv_size
        self.num_heads = attn_wrapper.num_heads
        self.num_kv_heads = attn_wrapper.num_kv_heads
        self.head_dim = attn_wrapper.head_dim

        # Mid: RoPE
        self.rotary_emb = attn_wrapper.module.rotary_emb
        self.max_seq_len = max_seq_len

        # Mid: attention
        self.o_proj = attn_wrapper.module.o_proj
        self.scale = attn_wrapper.scale
        self.sliding_window = attn_wrapper.sliding_window
        self.sinks = attn_wrapper.sinks
        self.layer_idx = layer_idx

        # Post-attn: RMSNorm
        self.post_ln_weight = decoder_layer.post_attention_layernorm.weight
        self.post_ln_eps = decoder_layer.post_attention_layernorm.eps

        # Page table dimensions for static buffer
        self.max_pages_per_seq = max_pages_per_seq
        self.page_size_tokens = page_size_tokens
        self.flashinfer_graph_plans = {}
        self.flashinfer_attentions = (attn_wrapper,)

    def _setup_wgmma_buffers(self, bucket_size: int) -> None:
        """Pre-allocate WGMMA scratch buffers + TMA descs. Must be called before graph capture."""
        if not self.use_wgmma or hasattr(self, '_normed_scratch'):
            return
        from batchgen.ops.attention.fused_kernels import create_qkv_tma_desc
        device = self.qkv_weight.device
        B = bucket_size

        self._normed_scratch = torch.empty(B, self.hidden_size, dtype=torch.bfloat16, device=device)
        self._q_scratch = torch.empty(B, self.q_size, dtype=torch.bfloat16, device=device)
        self._k_scratch = torch.empty(B, self.kv_size, dtype=torch.bfloat16, device=device)
        self._v_scratch = torch.empty(B, self.kv_size, dtype=torch.bfloat16, device=device)

        self._tma_desc_a = create_qkv_tma_desc(self._normed_scratch)
        self._tma_desc_b = create_qkv_tma_desc(self.qkv_weight)

        # Pre-convert cos/sin to BF16
        self._cos_bf16 = self.rotary_emb.cos_cached.to(torch.bfloat16).contiguous()
        self._sin_bf16 = self.rotary_emb.sin_cached.to(torch.bfloat16).contiguous()

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        # Set up WGMMA buffers before graph capture (this is called before capture)
        self._setup_wgmma_buffers(bucket_size)
        from batchgen.models.attention_plans import prepare_decode_graph_plans
        prepare_decode_graph_plans(
            self.flashinfer_attentions, batch=bucket_size,
            max_pages=self.max_pages_per_seq, page_size=self.page_size_tokens,
            device=self.qkv_weight.device, cache=self.flashinfer_graph_plans,
        )
        return {
            "hidden_states": TensorSpec(
                ("batch_size", 1, self.hidden_size), torch.bfloat16
            ),
            "cache_seqlens": TensorSpec(
                ("batch_size",), torch.int32, fill_value=0
            ),
            "page_table": TensorSpec(
                ("batch_size", self.max_pages_per_seq), torch.int32, fill_value=0
            ),
            "slot_indices": TensorSpec(
                ("batch_size",), torch.int32, fill_value=-1  # sentinel: kernel skips tokens with slot < 0
            ),
            "num_valid_tokens": TensorSpec(
                (1,), torch.int32, fill_value=0  # 1-element scalar; kernels skip rows >= this value
            ),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "normed": TensorSpec(
                ("batch_size", 1, self.hidden_size), torch.bfloat16
            ),
            "residual": TensorSpec(
                ("batch_size", 1, self.hidden_size), torch.bfloat16
            ),
            "key": TensorSpec(
                ("batch_size", 1, self.num_kv_heads, self.head_dim), torch.bfloat16
            ),
            "value": TensorSpec(
                ("batch_size", 1, self.num_kv_heads, self.head_dim), torch.bfloat16
            ),
        }

    def forward(
        self, hidden_states: torch.Tensor, cache_seqlens: torch.Tensor,
        page_table: torch.Tensor, slot_indices: torch.Tensor,
        num_valid_tokens: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        from batchgen.ops.attention.fused_kernels import (
            cuda_rmsnorm, cuda_qkv_split, cuda_rope, cuda_add_rmsnorm,
        )
        from batchgen.ops.attention.gqa.batchgen_gqa_decode_bf16 import batchgen_gqa_decode_bf16
        from batchgen.kv_cache.gpu_kv_kernels import run_paged_kv_token_update_fused

        B = hidden_states.shape[0]
        nvt = num_valid_tokens  # 1-element int32 device tensor
        plans = self.flashinfer_graph_plans.get(B, {})
        if self.layer_idx == 0:
            for plan in plans.values():
                plan.refresh_paged(page_table, cache_seqlens)

        # === Pre-attn: RMSNorm → QKV proj → split → reshape + RoPE ===
        normed = cuda_rmsnorm(hidden_states, self.ln_weight, self.ln_eps, num_valid_tokens=nvt)
        current_pos = (cache_seqlens - 1).clamp(min=0)

        if self.use_wgmma:
            from batchgen.ops.attention.fused_kernels import cuda_qkv_wgmma_inplace
            # Pre-built BF16 cos/sin gathered by position
            rope_cos = self._cos_bf16[current_pos]  # [B, head_dim]
            rope_sin = self._sin_bf16[current_pos]  # [B, head_dim]
            # Copy normed input to static scratch buffer (TMA desc points to this address)
            self._normed_scratch[:B].copy_(normed.view(B, self.hidden_size))
            empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=normed.device)
            cuda_qkv_wgmma_inplace(
                self._q_scratch, self._k_scratch, self._v_scratch,
                self._tma_desc_a, self._tma_desc_b,
                self.qkv_bias if self.qkv_bias is not None else empty_bf16,
                rope_cos, rope_sin, self.head_dim, nvt,
                B, self.q_size + 2 * self.kv_size, self.hidden_size,
                self.q_size, self.kv_size,
            )
            query = self._q_scratch[:B].view(B, 1, self.num_heads, self.head_dim)
            key = self._k_scratch[:B].view(B, 1, self.num_kv_heads, self.head_dim)
            value = self._v_scratch[:B].view(B, 1, self.num_kv_heads, self.head_dim)
        else:
            qkv = self.qkv_proj(normed)
            query, key, value = cuda_qkv_split(qkv, self.q_size, self.kv_size, num_valid_tokens=nvt)
            query = query.view(B, 1, self.num_heads, self.head_dim)
            key = key.view(B, 1, self.num_kv_heads, self.head_dim)
            value = value.view(B, 1, self.num_kv_heads, self.head_dim)
            cos, sin = self.rotary_emb(value.transpose(1, 2), seq_len=self.max_seq_len)
            cos = cos[current_pos].unsqueeze(1)
            sin = sin[current_pos].unsqueeze(1)
            query, key = cuda_rope(query, key, cos, sin, num_valid_tokens=nvt)

        # === KV write (direct kernel call with static buffers) ===
        gpu_kv_manager = AttnWrapperBase.current_phase_state().gpu_paged_kv_manager
        k_cache, v_cache, _ = gpu_kv_manager.get_layer_kv_with_page_table(
            self.layer_idx
        )
        run_paged_kv_token_update_fused(
            k_cache=k_cache,
            k_tokens=key.view(B, -1),
            page_table=page_table,
            slot_indices=slot_indices,
            token_indices=current_pos,
            page_size_tokens=self.page_size_tokens,
            v_cache=v_cache,
            v_tokens=value.view(B, -1),
        )
        attn_out, _ = batchgen_gqa_decode_bf16(
            q=query, k_cache=k_cache, v_cache=v_cache,
            cache_seqlens=cache_seqlens, block_table=page_table,
            sinks=self.sinks, softmax_scale=self.scale,
            sliding_window=self.sliding_window,
            flashinfer_plan=plans.get(self.sliding_window),
        )

        # === O_proj ===
        attn_out = attn_out.view(B, 1, self.num_heads * self.head_dim)
        attn_out = self.o_proj(attn_out)

        # === Post-attn: residual add + RMSNorm ===
        normed, residual = cuda_add_rmsnorm(
            hidden_states, attn_out, self.post_ln_weight, self.post_ln_eps,
            num_valid_tokens=nvt,
        )
        return {"normed": normed, "residual": residual, "key": key, "value": value}


# ---------------------------------------------------------------------------
# Shared MoE buffer pool
# ---------------------------------------------------------------------------

class SharedMoEBufferPool:
    """Single buffer pool shared across all MoE layers for CUDA graph capture.

    Allocates max-bucket-sized buffers once. For each bucket size, creates
    correctly-sized views (same data_ptr, different shape) and TMA descriptors.

    Memory usage: ~207MB for max_bucket=256, W=8, H=2880, E=128, K=4.
    Previous per-layer approach: 36 layers × 16 buckets × ~20MB+ = OOM.
    """

    _BLOCK_M = 64

    def __init__(
        self,
        world_size: int,
        hidden_size: int,
        total_experts: int,
        num_experts_per_tok: int,
        num_local_experts: int,
        N_intermediate: int,
        device: torch.device,
        use_wgmma: bool = True,
    ):
        self.W = world_size
        self.H = hidden_size
        self.E = total_experts
        self.K = num_experts_per_tok
        self.E_local = num_local_experts
        self.N_inter = N_intermediate
        self.device = device
        self.use_wgmma = use_wgmma
        self._base = {}
        self._views = {}
        self._tma_descs = {}

    def setup(self, bucket_sizes: List[int]) -> None:
        """Allocate base buffers for max bucket, create per-bucket views + TMA descs."""
        max_B = max(bucket_sizes)
        WB_max = self.W * max_B
        NK_max = WB_max * self.K
        disp_max = max(NK_max, self._BLOCK_M)

        b = self._base
        d = self.device
        H = self.H

        # Base allocations at max size
        b["padded"]          = torch.zeros(max_B, H, dtype=torch.bfloat16, device=d)
        b["all_tokens"]      = torch.zeros(WB_max, H, dtype=torch.bfloat16, device=d)
        b["moe_output"]      = torch.zeros(WB_max, H, dtype=torch.bfloat16, device=d)
        b["local_output"]    = torch.zeros(max_B, H, dtype=torch.bfloat16, device=d)
        if not self.use_wgmma:
            for B in bucket_sizes:
                self._views[B] = {
                    "padded": b["padded"][:B],
                    "all_tokens": b["all_tokens"][:self.W * B],
                    "moe_output": b["moe_output"][:self.W * B],
                    "local_output": b["local_output"][:B],
                }
                self._tma_descs[B] = {}
            return
        b["router_logits"]   = torch.empty(WB_max, self.E, dtype=torch.bfloat16, device=d)
        b["router_f32"]      = torch.empty(WB_max, self.E, dtype=torch.float32, device=d)
        b["topk_indices"]    = torch.empty(WB_max, self.K, dtype=torch.int32, device=d)
        b["topk_weights"]    = torch.empty(WB_max, self.K, dtype=torch.float32, device=d)
        b["expert_counts"]   = torch.zeros(self.E_local, dtype=torch.int32, device=d)
        b["expert_offsets"]  = torch.empty(self.E_local + 1, dtype=torch.int32, device=d)
        b["expert_counters"] = torch.zeros(self.E_local, dtype=torch.int32, device=d)
        b["topk_pos"]        = torch.full((NK_max,), -1, dtype=torch.int32, device=d)
        b["dispatched_x"]    = torch.zeros(disp_max, H, dtype=torch.bfloat16, device=d)
        b["intermediate"]    = torch.zeros(disp_max, self.N_inter, dtype=torch.bfloat16, device=d)
        b["sorted_output"]   = torch.zeros(disp_max, H, dtype=torch.bfloat16, device=d)

        total_bytes = sum(t.nelement() * t.element_size() for t in b.values())
        logger.info(
            f"SharedMoEBufferPool: allocated {total_bytes / 1024**2:.1f}MB base buffers "
            f"(max_bucket={max_B}, W={self.W}, H={H})"
        )

        for B in bucket_sizes:
            self._create_views(B)

    def _create_views(self, B: int) -> None:
        from batchgen.ops.moe.fused_wgmma_grouped import create_tma_descriptor

        WB = self.W * B
        NK = WB * self.K
        disp = max(NK, self._BLOCK_M)
        b = self._base

        v = {}
        v["padded"]          = b["padded"][:B]
        v["all_tokens"]      = b["all_tokens"][:WB]
        v["router_logits"]   = b["router_logits"][:WB]
        v["router_f32"]      = b["router_f32"][:WB]
        v["topk_indices"]    = b["topk_indices"][:WB]
        v["topk_weights"]    = b["topk_weights"][:WB]
        v["expert_counts"]   = b["expert_counts"]        # always E_local
        v["expert_offsets"]  = b["expert_offsets"]        # always E_local+1
        v["expert_counters"] = b["expert_counters"]       # always E_local
        v["topk_pos"]        = b["topk_pos"][:NK]
        v["dispatched_x"]    = b["dispatched_x"][:disp]
        v["intermediate"]    = b["intermediate"][:disp]
        v["sorted_output"]   = b["sorted_output"][:disp]
        v["moe_output"]      = b["moe_output"][:WB]
        v["local_output"]    = b["local_output"][:B]
        self._views[B] = v

        # TMA descriptors for WGMMA kernels — must be created before graph capture
        self._tma_descs[B] = {
            "dispatched": create_tma_descriptor(v["dispatched_x"]),
            "intermediate": create_tma_descriptor(v["intermediate"]),
        }

    def get(self, bucket_size: int):
        """Return (views_dict, tma_descs_dict) for this bucket."""
        return self._views[bucket_size], self._tma_descs[bucket_size]


# ---------------------------------------------------------------------------
# MoE segment (lightweight — references shared pool)
# ---------------------------------------------------------------------------

class GroupedBF16MoESegment:
    """Blackwell graph backend using the model's grouped BF16 computation.

    Shared fixed-address collective buffers belong to the graph pool. Temporary
    grouped-MM allocations belong to the CUDA graph allocator. Both whole-model
    and layer graphs use the same router, expert offsets and weighted reduction.
    """

    def __init__(self, moe_decode, pool, comm, world_size, rank, device, *, compute_only=False):
        if moe_decode._bf16_gate_w_t is None or pool.use_wgmma:
            raise ValueError("Grouped BF16 graph requires prepared BF16 experts and a BF16 pool")
        if moe_decode.non_persistent_expert_indices:
            raise ValueError("Grouped BF16 graphs require resident local experts")
        self.moe = moe_decode
        self.pool, self.comm = pool, comm
        self.world_size, self.rank, self.device = world_size, rank, device
        self.hidden_size = moe_decode.hidden_size
        self.compute_only = compute_only

    def setup_static_buffers(self, bucket_size):
        self.comm.disabled = False

    def get_static_input_specs(self, bucket_size):
        name = "padded" if self.compute_only else "hidden_states"
        return {name: TensorSpec(("batch_size", self.hidden_size), torch.bfloat16)}

    def get_static_output_specs(self, bucket_size):
        rows = self.world_size * bucket_size if self.compute_only else "batch_size"
        return {"moe_output": TensorSpec((rows, self.hidden_size), torch.bfloat16)}

    @torch.inference_mode()
    def forward(self, hidden_states=None, *, padded=None):
        import torch.distributed as dist
        inputs = padded if self.compute_only else hidden_states
        batch = inputs.shape[0]
        buffers, _ = self.pool.get(batch)
        with self.comm.change_state(enable=True):
            self.comm.all_gather(buffers["all_tokens"], inputs,
                                 stream=torch.cuda.current_stream(self.device))
        indices, weights = self.moe.route_tokens(buffers["all_tokens"])
        buffers["moe_output"].copy_(self.moe._grouped_forward_bf16(
            buffers["all_tokens"], indices, weights, self.moe.expert_start,
            len(self.moe.persistent_expert_indices),
        ))
        if self.compute_only:
            return {"moe_output": buffers["moe_output"]}
        with self.comm.change_state(enable=True):
            self.comm.all_reduce(buffers["moe_output"], op=dist.ReduceOp.SUM,
                                 stream=torch.cuda.current_stream(self.device))
        start = self.rank * batch
        buffers["local_output"].copy_(buffers["moe_output"][start:start + batch])
        return {"moe_output": buffers["local_output"]}


class MoESegment:
    """MoE block as a CUDA-graph-capturable segment (EP, persistent experts only).

    Lightweight wrapper: holds only per-layer model weights and references
    the SharedMoEBufferPool for all intermediate buffers. No buffer ownership.

    Pipeline: AllGather → router (bf16 matmul + f32 cast) → gate_topk_softmax →
    dispatch → WGMMA stage1 → WGMMA stage2 → reduce_weighted_scatter →
    reduce_scatter

    Inputs:  hidden_states [B, H] bf16
    Outputs: moe_output [B, H] bf16
    """

    def __init__(self, moe_decode, pool: SharedMoEBufferPool, comm,
                 world_size: int, rank: int, device: torch.device):
        import torch.distributed as dist
        self.dist = dist

        self.pool = pool
        self.comm = comm
        self.world_size = world_size
        self.rank = rank
        self.device = device
        self.hidden_size = moe_decode.hidden_size
        self.num_experts_per_tok = moe_decode.num_experts_per_tok
        self.total_experts = moe_decode.total_experts
        self.expert_start = moe_decode.expert_start
        self.num_local_experts = len(moe_decode.persistent_expert_indices)

        # Fused gate context: caches weight transpose + TMA descriptor at init
        # Replaces: cuBLAS mm + router_bias_cast + gate_topk_softmax (3 kernels → 2)
        from batchgen.ops.moe.routing import FusedGateContext
        _bias = getattr(moe_decode.router, 'bias', None)
        _bias_bf16 = _bias.to(torch.bfloat16) if _bias is not None else None
        self.fused_gate_ctx = FusedGateContext(
            moe_decode.router.weight,  # [E, K_dim] BF16 (nn.Linear weight)
            _bias_bf16,
            topk=self.num_experts_per_tok,
        )
        self._fused_gate_warmed = False

        # Weight pointer arrays (at fixed GPU addresses)
        self.gate_ptrs = moe_decode.gate_ptrs
        self.gate_scale_ptrs = moe_decode.gate_scale_ptrs
        self.up_ptrs = moe_decode.up_ptrs
        self.up_scale_ptrs = moe_decode.up_scale_ptrs
        self.down_ptrs = moe_decode.down_ptrs
        self.down_scale_ptrs = moe_decode.down_scale_ptrs
        self.gate_weight_ref = moe_decode.gate_weight_ref
        self.gate_scale_ref = moe_decode.gate_scale_ref
        self.down_weight_ref = moe_decode.down_weight_ref
        self.down_scale_ref = moe_decode.down_scale_ref
        self.gate_bias_ptrs = getattr(moe_decode, 'gate_bias_ptrs', None)
        self.up_bias_ptrs = getattr(moe_decode, 'up_bias_ptrs', None)
        self.down_bias_ptrs = getattr(moe_decode, 'down_bias_ptrs', None)

        self.N_intermediate = self.gate_weight_ref.shape[0]
        self.s1_stride_weight_n = self.gate_weight_ref.shape[1]
        self.s1_stride_scale_n = self.gate_scale_ref.shape[1]
        self.s2_stride_weight_n = self.down_weight_ref.shape[1]
        self.s2_stride_scale_n = self.down_scale_ref.shape[1]

    def setup_static_buffers(self, bucket_size: int) -> None:
        """Warmup fused gate TMA descriptor (once, against full base buffer)."""
        if not self._fused_gate_warmed:
            self.fused_gate_ctx.warmup(self.pool._base["all_tokens"])
            self._fused_gate_warmed = True

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "hidden_states": TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            ),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "moe_output": TensorSpec(
                ("batch_size", self.hidden_size), torch.bfloat16
            ),
        }

    def forward(self, hidden_states: torch.Tensor) -> Dict[str, torch.Tensor]:
        """CUDA-graph-compatible forward: no allocations, no CPU driver calls."""
        from batchgen.ops.moe.routing import (
            dispatch_count_gather_cuda,
            reduce_weighted_scatter_cuda,
        )
        from batchgen.ops.moe.fused_wgmma_grouped import (
            fused_mxfp4_grouped_stage1_inplace,
            fused_mxfp4_grouped_stage2_inplace,
        )

        B = hidden_states.shape[0]
        H = self.hidden_size
        W = self.world_size
        WB = W * B
        bufs, tma = self.pool.get(B)

        # 1. Copy input to padded buffer
        bufs["padded"].copy_(hidden_states)

        # 2. AllGather (PyNccl, graph-compatible)
        with self.comm.change_state(enable=True):
            self.comm.all_gather(
                bufs["all_tokens"], bufs["padded"],
                stream=torch.cuda.current_stream(self.device),
            )

        # 3+4. Fused gate: WGMMA GEMM + bias + TopK + Softmax (2 kernels)
        self.fused_gate_ctx.forward(
            bufs["all_tokens"],
            logits=bufs["router_f32"],
            topk_indices=bufs["topk_indices"],
            topk_weights=bufs["topk_weights"],
        )

        # 5. Dispatch: count+prefix_sum + gather (2 fused kernels)
        dispatch_count_gather_cuda(
            bufs["all_tokens"], bufs["topk_indices"],
            self.expert_start, self.num_local_experts,
            expert_counts=bufs["expert_counts"],
            expert_offsets=bufs["expert_offsets"],
            expert_counters=bufs["expert_counters"],
            dispatched_x=bufs["dispatched_x"],
            topk_pos=bufs["topk_pos"],
        )

        # 6. WGMMA Stage 1 (gate + up + SwiGLU)
        fused_mxfp4_grouped_stage1_inplace(
            bufs["dispatched_x"], bufs["intermediate"],
            tma["dispatched"], bufs["expert_offsets"],
            self.gate_ptrs, self.gate_scale_ptrs,
            self.up_ptrs, self.up_scale_ptrs,
            self.N_intermediate,
            self.s1_stride_weight_n, self.s1_stride_scale_n,
            gate_bias_ptrs=self.gate_bias_ptrs,
            up_bias_ptrs=self.up_bias_ptrs,
        )

        # 7. WGMMA Stage 2 (down projection)
        fused_mxfp4_grouped_stage2_inplace(
            bufs["intermediate"], bufs["sorted_output"],
            tma["intermediate"], bufs["expert_offsets"],
            self.down_ptrs, self.down_scale_ptrs,
            H,
            self.s2_stride_weight_n, self.s2_stride_scale_n,
            down_bias_ptrs=self.down_bias_ptrs,
        )

        # 8. Reduce: weighted scatter-add back to original token order
        reduce_weighted_scatter_cuda(
            bufs["sorted_output"], bufs["topk_pos"], bufs["topk_weights"],
            WB, H, self.num_experts_per_tok,
            output=bufs["moe_output"],
        )

        # 9. AllReduce in-place (proven graph-compatible)
        with self.comm.change_state(enable=True):
            self.comm.all_reduce(
                bufs["moe_output"], op=self.dist.ReduceOp.SUM,
                stream=torch.cuda.current_stream(self.device),
            )

        # 10. Extract local rank's slice
        start = self.rank * B
        return {"moe_output": bufs["moe_output"][start:start + B]}


# ---------------------------------------------------------------------------
# MoE compute segment (graph-capturable, all_reduce done eagerly after)
# ---------------------------------------------------------------------------

class MoEComputeSegment:
    """Graph-capturable MoE: all_gather → router → dispatch → WGMMA → scatter.

    all_reduce + local slice are done eagerly after graph replay (minimal
    perf gain vs significant capture time cost).

    Graph input:  padded [B, H] bf16 (local rank's tokens, zero-padded to bucket)
    Graph output: moe_output [W*B, H] bf16 (pre-allreduce, full global token order)
    """

    def __init__(self, moe_decode, pool: SharedMoEBufferPool,
                 comm, world_size: int, rank: int, device: torch.device):
        self.pool = pool
        self.comm = comm
        self.world_size = world_size
        self.rank = rank
        self.device = device
        self.hidden_size = moe_decode.hidden_size
        self.num_experts_per_tok = moe_decode.num_experts_per_tok
        self.total_experts = moe_decode.total_experts
        self.expert_start = moe_decode.expert_start
        self.num_local_experts = len(moe_decode.persistent_expert_indices)

        # Fused gate context: caches weight transpose + TMA descriptor at init
        from batchgen.ops.moe.routing import FusedGateContext
        _bias = getattr(moe_decode.router, 'bias', None)
        _bias_bf16 = _bias.to(torch.bfloat16) if _bias is not None else None
        self.fused_gate_ctx = FusedGateContext(
            moe_decode.router.weight,
            _bias_bf16,
            topk=self.num_experts_per_tok,
        )
        self._fused_gate_warmed = False

        # Weight pointer arrays (for eager_compute)
        self.gate_ptrs = moe_decode.gate_ptrs
        self.gate_scale_ptrs = moe_decode.gate_scale_ptrs
        self.up_ptrs = moe_decode.up_ptrs
        self.up_scale_ptrs = moe_decode.up_scale_ptrs
        self.down_ptrs = moe_decode.down_ptrs
        self.down_scale_ptrs = moe_decode.down_scale_ptrs
        self.gate_weight_ref = moe_decode.gate_weight_ref
        self.gate_scale_ref = moe_decode.gate_scale_ref
        self.down_weight_ref = moe_decode.down_weight_ref
        self.down_scale_ref = moe_decode.down_scale_ref
        self.gate_bias_ptrs = getattr(moe_decode, 'gate_bias_ptrs', None)
        self.up_bias_ptrs = getattr(moe_decode, 'up_bias_ptrs', None)
        self.down_bias_ptrs = getattr(moe_decode, 'down_bias_ptrs', None)

        self.N_intermediate = self.gate_weight_ref.shape[0]
        self.s1_stride_weight_n = self.gate_weight_ref.shape[1]
        self.s1_stride_scale_n = self.gate_scale_ref.shape[1]
        self.s2_stride_weight_n = self.down_weight_ref.shape[1]
        self.s2_stride_scale_n = self.down_scale_ref.shape[1]

    def setup_static_buffers(self, bucket_size: int) -> None:
        """Enable NCCL communicator and warmup fused gate TMA for graph capture."""
        self.comm.disabled = False
        if not self._fused_gate_warmed:
            self.fused_gate_ctx.warmup(self.pool._base["all_tokens"])
            self._fused_gate_warmed = True

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        return {
            "padded": TensorSpec(("batch_size", self.hidden_size), torch.bfloat16),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        # Output is moe_output [W*B, H] — pre-allreduce, full global token order.
        # all_reduce + local slice happen eagerly after graph replay.
        # Note: shape is W*bucket_size on dim 0, not bucket_size, so graph_manager
        # won't auto-slice it (which is what we want).
        WB = self.world_size * bucket_size
        return {
            "moe_output": TensorSpec((WB, self.hidden_size), torch.bfloat16),
        }

    def forward(self, padded: torch.Tensor) -> Dict[str, torch.Tensor]:
        """all_gather → router → gate → dispatch → WGMMA → scatter.

        all_reduce and local slice are done eagerly after graph replay.
        """
        from batchgen.ops.moe.routing import (
            dispatch_count_gather_cuda,
            reduce_weighted_scatter_cuda,
        )
        from batchgen.ops.moe.fused_wgmma_grouped import (
            fused_mxfp4_grouped_stage1_inplace,
            fused_mxfp4_grouped_stage2_inplace,
        )

        B = padded.shape[0]
        W = self.world_size
        WB = W * B
        H = self.hidden_size
        bufs, tma = self.pool.get(B)

        # 0. AllGather (PyNccl ctypes — enqueues on current stream)
        self.comm.all_gather(
            bufs["all_tokens"], padded,
            stream=torch.cuda.current_stream(self.device),
        )
        all_tokens = bufs["all_tokens"]

        # 1+2. Fused gate: WGMMA GEMM + bias + TopK + Softmax (2 kernels)
        self.fused_gate_ctx.forward(
            all_tokens,
            logits=bufs["router_f32"],
            topk_indices=bufs["topk_indices"],
            topk_weights=bufs["topk_weights"],
        )

        # 3. Dispatch: count+prefix_sum + gather (2 fused kernels)
        dispatch_count_gather_cuda(
            all_tokens, bufs["topk_indices"],
            self.expert_start, self.num_local_experts,
            expert_counts=bufs["expert_counts"],
            expert_offsets=bufs["expert_offsets"],
            expert_counters=bufs["expert_counters"],
            dispatched_x=bufs["dispatched_x"],
            topk_pos=bufs["topk_pos"],
        )

        # 4. WGMMA Stage 1 (gate + up + SwiGLU)
        fused_mxfp4_grouped_stage1_inplace(
            bufs["dispatched_x"], bufs["intermediate"],
            tma["dispatched"], bufs["expert_offsets"],
            self.gate_ptrs, self.gate_scale_ptrs,
            self.up_ptrs, self.up_scale_ptrs,
            self.N_intermediate,
            self.s1_stride_weight_n, self.s1_stride_scale_n,
            gate_bias_ptrs=self.gate_bias_ptrs,
            up_bias_ptrs=self.up_bias_ptrs,
        )

        # 5. WGMMA Stage 2 (down projection)
        fused_mxfp4_grouped_stage2_inplace(
            bufs["intermediate"], bufs["sorted_output"],
            tma["intermediate"], bufs["expert_offsets"],
            self.down_ptrs, self.down_scale_ptrs,
            H,
            self.s2_stride_weight_n, self.s2_stride_scale_n,
            down_bias_ptrs=self.down_bias_ptrs,
        )

        # 6. Reduce: weighted scatter-add back to original token order
        # No zero_() needed: reduce kernel writes all N×H elements (acc starts at 0.0f)
        reduce_weighted_scatter_cuda(
            bufs["sorted_output"], bufs["topk_pos"], bufs["topk_weights"],
            WB, H, self.num_experts_per_tok,
            output=bufs["moe_output"],
        )

        return {"moe_output": bufs["moe_output"]}


# ---------------------------------------------------------------------------
# Whole-model segment (single CUDA graph for entire decode pass)
# ---------------------------------------------------------------------------

class WholeModelSegment:
    """Captures the entire decode forward pass in a single CUDA graph.

    Embedding → 36 decoder layers (attention + MoE) → final RMSNorm → lm_head.

    All layers run eagerly within the graph (no per-layer graph replay).
    NCCL collectives (all_gather + all_reduce per MoE layer) are captured.
    KV cache writes happen at fixed GPU addresses.
    Per-layer KV tensors are copied to static buffers for host offloading
    after graph replay.

    Inputs:  input_ids [B, 1] int64, cache_seqlens [B] int32,
             page_table [B, max_pages] int32, slot_indices [B] int32
    Outputs: logits [B, vocab_size] bfloat16
    """

    def __init__(
        self,
        model,  # GptOss instance
        moe_pool: Optional[SharedMoEBufferPool],
        moe_segments: Optional[Dict[int, 'MoESegment']],  # layer_idx → MoESegment
        device: torch.device,
        max_pages_per_seq: int,
        vocab_size: int,
        hidden_size: int,
        max_bucket_size: int = 128,
        capture_layer_indices: tuple[int, ...] = (),
    ):
        self.model = model
        self.max_bucket_size = max_bucket_size
        self.moe_pool = moe_pool
        self.moe_segments = moe_segments or {}
        self.device = device
        self.max_pages_per_seq = max_pages_per_seq
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size

        # KV dimensions for offload buffers
        layers = model.model.layers
        self.num_layers = len(layers)
        self.capture_layer_indices = validate_capture_layer_indices(
            capture_layer_indices, self.num_layers
        )
        self._capture_buffers = {}
        attn0 = layers[0].self_attn
        self.num_kv_heads = attn0.num_kv_heads
        self.head_dim = attn0.head_dim

        # Per-layer KV buffers allocated in setup_static_buffers
        self.flashinfer_graph_plans = {}
        self._kv_buffers = None

        # Use WGMMA fused kernel when available (SM90+)
        from batchgen.ops.attention.fused_kernels import is_qkv_wgmma_available
        self.use_wgmma = is_qkv_wgmma_available()

    def setup_static_buffers(self, bucket_size: int) -> None:
        """Allocate KV offload buffers, enable graph capture mode, enable NCCL.

        Called once per bucket size during graph capture. KV buffers are
        allocated ONCE at the largest bucket size and reused — they must
        stay at fixed GPU addresses since copy_() into them gets baked
        into every captured graph.
        """
        # Allocate KV buffers only once at max_bucket_size. All captured
        # graphs (for any bucket) bake copy_() to these same GPU addresses.
        # Smaller buckets write only their first `bucket_size` rows.
        if self._kv_buffers is None:
            alloc_size = self.max_bucket_size
            self._kv_buffers = []
            for _ in range(self.num_layers):
                self._kv_buffers.append({
                    "key": torch.zeros(
                        alloc_size, 1, self.num_kv_heads, self.head_dim,
                        dtype=torch.bfloat16, device=self.device,
                    ),
                    "value": torch.zeros(
                        alloc_size, 1, self.num_kv_heads, self.head_dim,
                        dtype=torch.bfloat16, device=self.device,
                    ),
                })

        if not self._capture_buffers:
            self._capture_buffers = {
                idx: torch.empty(
                    self.max_bucket_size, 1, self.hidden_size,
                    dtype=torch.bfloat16, device=self.device,
                )
                for idx in self.capture_layer_indices
            }

        # Pre-allocate WGMMA scratch buffers + TMA descriptors (must happen before capture)
        if self.use_wgmma and not hasattr(self, '_normed_scratch'):
            from batchgen.ops.attention.fused_kernels import create_qkv_tma_desc

            layers = self.model.model.layers
            attn0 = layers[0].self_attn
            q_size = attn0.q_size
            kv_size = attn0.kv_size
            H = self.hidden_size
            B = self.max_bucket_size

            # Static scratch buffers (fixed GPU addresses, reused across layers)
            self._normed_scratch = torch.empty(B, H, dtype=torch.bfloat16, device=self.device)
            self._q_scratch = torch.empty(B, q_size, dtype=torch.bfloat16, device=self.device)
            self._k_scratch = torch.empty(B, kv_size, dtype=torch.bfloat16, device=self.device)
            self._v_scratch = torch.empty(B, kv_size, dtype=torch.bfloat16, device=self.device)

            # TMA descriptors: input buffer (shared across layers) + per-layer weight
            self._tma_desc_a = create_qkv_tma_desc(self._normed_scratch)
            self._tma_desc_b = {}
            for idx, layer in enumerate(layers):
                weight = layer.self_attn.module.qkv_proj.weight
                self._tma_desc_b[idx] = create_qkv_tma_desc(weight)

            # Pre-convert cos/sin from FP32 to BF16 (rotary_emb is shared across layers)
            rotary_emb = self.model.model._shared_rotary_emb
            self._cos_bf16 = rotary_emb.cos_cached.to(torch.bfloat16).contiguous()
            self._sin_bf16 = rotary_emb.sin_cached.to(torch.bfloat16).contiguous()

            self._wgmma_q_size = q_size
            self._wgmma_kv_size = kv_size
            self._wgmma_N = q_size + 2 * kv_size
            self._wgmma_K = H
            self._empty_bf16 = torch.empty(0, dtype=torch.bfloat16, device=self.device)

        # Set capture mode flag so layers run eagerly (no per-layer graph replay)
        for layer in self.model.model.layers:
            layer._graph_capture_mode = True

        # Enable NCCL and warmup fused gate for all MoE segments
        for seg in self.moe_segments.values():
            seg.comm.disabled = False
            if not seg._fused_gate_warmed:
                seg.fused_gate_ctx.warmup(seg.pool._base["all_tokens"])
                seg._fused_gate_warmed = True

    def get_static_input_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        from batchgen.models.attention_plans import prepare_decode_graph_plans
        from batchgen.ops.attention.gqa.flashinfer_gqa import is_blackwell
        if is_blackwell():
            manager = AttnWrapperBase.current_phase_state().gpu_paged_kv_manager
            prepare_decode_graph_plans(
                [layer.self_attn for layer in self.model.model.layers], batch=bucket_size,
                max_pages=self.max_pages_per_seq, page_size=manager.config.page_size_tokens,
                device=self.device, cache=self.flashinfer_graph_plans,
            )
        return {
            "input_ids": TensorSpec(("batch_size", 1), torch.int64, fill_value=0),
            "cache_seqlens": TensorSpec(("batch_size",), torch.int32, fill_value=0),
            "page_table": TensorSpec(
                ("batch_size", self.max_pages_per_seq), torch.int32, fill_value=0
            ),
            "slot_indices": TensorSpec(("batch_size",), torch.int32, fill_value=-1),
        }

    def get_static_output_specs(self, bucket_size: int) -> Dict[str, TensorSpec]:
        specs = {
            "logits": TensorSpec(("batch_size", self.vocab_size), torch.bfloat16),
        }
        for idx in self.capture_layer_indices:
            specs[f"capture_layer_{idx:03d}_hidden"] = TensorSpec(
                ("batch_size", 1, self.hidden_size), torch.bfloat16
            )
        return specs

    def forward(
        self,
        input_ids: torch.Tensor,
        cache_seqlens: torch.Tensor,
        page_table: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Full decode forward: embed → layers → norm → lm_head."""
        from batchgen.ops.attention.fused_kernels import (
            cuda_rmsnorm, cuda_qkv_split, cuda_rope, cuda_add_rmsnorm,
        )
        from batchgen.ops.attention.gqa.batchgen_gqa_decode_bf16 import batchgen_gqa_decode_bf16
        from batchgen.kv_cache.gpu_kv_kernels import run_paged_kv_token_update_fused

        B = input_ids.shape[0]
        model = self.model.model  # GptOssModel
        plans = self.flashinfer_graph_plans.get(B, {})
        for plan in plans.values():
            plan.refresh_paged(page_table, cache_seqlens)

        # === Embedding ===
        hidden_states = model.embed_tokens(input_ids)  # [B, 1, H]

        # === Pre-compute RoPE cos/sin (shared across all 36 layers) ===
        current_pos = (cache_seqlens - 1).clamp(min=0)
        if self.use_wgmma:
            from batchgen.ops.attention.fused_kernels import cuda_qkv_wgmma_inplace
            rope_cos = self._cos_bf16[current_pos]  # [B, head_dim]
            rope_sin = self._sin_bf16[current_pos]  # [B, head_dim]

        # === Decoder layers ===
        for layer_idx, decoder_layer in enumerate(model.layers):
            # -- Attention (eager, captured into graph) --
            attn_wrapper = decoder_layer.self_attn

            # Pre-attn RMSNorm
            normed = cuda_rmsnorm(
                hidden_states,
                decoder_layer.input_layernorm.weight,
                decoder_layer.input_layernorm.eps,
            )

            # QKV proj + split + reshape + RoPE
            if self.use_wgmma:
                # Copy normed into scratch buffer (fixed GPU address for TMA)
                self._normed_scratch[:B].copy_(normed.view(B, -1))

                cuda_qkv_wgmma_inplace(
                    self._q_scratch, self._k_scratch, self._v_scratch,
                    self._tma_desc_a, self._tma_desc_b[layer_idx],
                    attn_wrapper.module.qkv_proj.bias,
                    rope_cos, rope_sin,
                    attn_wrapper.head_dim,
                    None,  # num_valid_tokens
                    B, self._wgmma_N, self._wgmma_K,
                    self._wgmma_q_size, self._wgmma_kv_size,
                )
                query = self._q_scratch[:B].view(B, 1, attn_wrapper.num_heads, attn_wrapper.head_dim)
                key = self._k_scratch[:B].view(B, 1, attn_wrapper.num_kv_heads, attn_wrapper.head_dim)
                value = self._v_scratch[:B].view(B, 1, attn_wrapper.num_kv_heads, attn_wrapper.head_dim)
            else:
                qkv = attn_wrapper.module.qkv_proj(normed)
                query, key, value = cuda_qkv_split(qkv, attn_wrapper.q_size, attn_wrapper.kv_size)
                query = query.view(B, 1, attn_wrapper.num_heads, attn_wrapper.head_dim)
                key = key.view(B, 1, attn_wrapper.num_kv_heads, attn_wrapper.head_dim)
                value = value.view(B, 1, attn_wrapper.num_kv_heads, attn_wrapper.head_dim)
                cos, sin = attn_wrapper.module.rotary_emb(
                    value.transpose(1, 2), seq_len=attn_wrapper.module.rotary_emb.max_seq_len_cached
                )
                cos = cos[current_pos].unsqueeze(1)
                sin = sin[current_pos].unsqueeze(1)
                query, key = cuda_rope(query, key, cos, sin)

            # Copy KV to static offload buffers (baked into graph for host offloading)
            if self._kv_buffers is not None:
                self._kv_buffers[layer_idx]["key"][:B].copy_(key)
                self._kv_buffers[layer_idx]["value"][:B].copy_(value)

            # KV write to GPU paged cache. The page table is the static
            # input, so only the fixed-address cache tensors are needed; they
            # exist on a rank that holds no sequence and has never built an
            # active page table, which still has to capture this graph.
            gpu_kv_manager = AttnWrapperBase.current_phase_state().gpu_paged_kv_manager
            k_cache, v_cache = gpu_kv_manager.get_layer_kv_cache(layer_idx)
            run_paged_kv_token_update_fused(
                k_cache=k_cache,
                k_tokens=key.view(B, -1),
                page_table=page_table,
                slot_indices=slot_indices,
                token_indices=current_pos,
                page_size_tokens=gpu_kv_manager.config.page_size_tokens,
                v_cache=v_cache,
                v_tokens=value.view(B, -1),
            )

            # Flash attention decode
            attn_out, _ = batchgen_gqa_decode_bf16(
                q=query, k_cache=k_cache, v_cache=v_cache,
                cache_seqlens=cache_seqlens, block_table=page_table,
                sinks=attn_wrapper.sinks, softmax_scale=attn_wrapper.scale,
                sliding_window=attn_wrapper.sliding_window,
                flashinfer_plan=plans.get(attn_wrapper.sliding_window),
            )

            # O_proj
            attn_out = attn_out.view(B, 1, attn_wrapper.num_heads * attn_wrapper.head_dim)
            attn_out = attn_wrapper.module.o_proj(attn_out)

            # Post-attn: residual add + RMSNorm
            normed, residual = cuda_add_rmsnorm(
                hidden_states, attn_out,
                decoder_layer.post_attention_layernorm.weight,
                decoder_layer.post_attention_layernorm.eps,
            )

            # -- MoE (all_gather + router + dispatch + WGMMA + scatter + all_reduce) --
            moe_seg = self.moe_segments.get(layer_idx)
            if moe_seg is not None:
                bucket = normed.shape[0]  # already padded to bucket size
                bufs, tma = moe_seg.pool.get(bucket)
                bufs["padded"].copy_(normed.view(B, -1))
                moe_out = moe_seg.forward(bufs["padded"])
                hidden_states = residual + moe_out["moe_output"].view(B, 1, -1)
            else:
                hidden_states = residual + decoder_layer.mlp(normed)

            if layer_idx in self.capture_layer_indices:
                self._capture_buffers[layer_idx][:B].copy_(hidden_states)

        # === Final norm + lm_head ===
        hidden_states = model.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)  # [B, 1, vocab]
        logits = logits.squeeze(1)  # [B, vocab]

        outputs = {"logits": logits}
        for idx in self.capture_layer_indices:
            outputs[f"capture_layer_{idx:03d}_hidden"] = self._capture_buffers[idx][:B]
        return outputs
