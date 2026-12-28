# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Kimi-Linear serving compute functions (injected into model modules by the
ParallelStrategyManager via types.MethodType).

Contents:
  - NoPE-MLA prefill / paged decode (adapted from batchgen.ops.attention.mla
    fa3/flashmla backends with all RoPE calls removed; q_lora_rank=None
    direct q_proj path; optional output gate).
  - KDA prefill / decode using the validated kernels:
      prefill: token-major QKV convolution with pooled state write,
               fla chunk_kda (batch-1 or varlen) and strided gated RMSNorm
      decode:  causal_conv1d_update (CUDA, pooled) + fla
               fused_recurrent_kda_fwd (pooled, ssm_state_indices,
               inplace_final_state)
  - MoE forward: PREFILL streams every expert per rank (pure DP, no
    collectives), in the hidden space on the 48B and in the 3584 LATENT space
    on K3 (routed_expert_down_proj / norm / up_proj — LatentMoE).
    DECODE (decode_moe_mode="resident_ep", M4 P0.3) uses the
    resident EP-8 shard: all-gather tokens -> local experts via
    fused_moe_bf16 (masked routing) -> all-reduce partial sums
    (batchgen.ops.moe.fused_moe_bf16_resident seam).

KDA state pools are owned by the KDAStateGPUManager (M5.1 unification); the
KDALayerState objects consumed here hold fixed-address VIEWS of the manager's
tensors (see wrappers.py). This module only implements the math.
"""

import inspect
import logging
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from batchgen.ops.attention.varlen_dispatch import varlen_attention_func
from batchgen.distributed.device_communicators.mixed_comm_adapter import (
    gemm_allreduce_inputs_eligible,
)
from batchgen.models.wrappers.expert import skip_idle_streamed_experts

from .config import is_k3_model_type
from .wrappers import KimiLinearExpertWrapper

logger = logging.getLogger(__name__)
_KDA_FUSED_DECODE_IMPORT_FAILED = False

# Outcome of the first ``_kda_fused_decode`` resolution in this process. The
# startup Triton prewarm's ``kda_decode`` entries run that switch with the
# live module and state pools, so the recorded outcome reflects the
# production dtypes/shapes/strides; ``log_kda_fused_decode_startup_coverage``
# logs it once after the prewarm.
_KDA_FUSED_DECODE_STATUS = {"outcome": None, "reason": None}
_KDA_FUSED_COVERAGE_WARNED = False


def _record_kda_fused_decode_outcome(outcome, reason) -> None:
    """Keep the first resolved decode backend for startup reporting."""
    if _KDA_FUSED_DECODE_STATUS["outcome"] is None:
        _KDA_FUSED_DECODE_STATUS["outcome"] = outcome
        _KDA_FUSED_DECODE_STATUS["reason"] = reason


def _warn_kda_fused_coverage_miss_once(reason: str) -> None:
    """One WARNING when a K3 decode step misses the AOT kernel's coverage
    and re-runs the FLA chain."""
    global _KDA_FUSED_COVERAGE_WARNED
    if _KDA_FUSED_COVERAGE_WARNED:
        return
    _KDA_FUSED_COVERAGE_WARNED = True
    logger.warning(
        "K3 fused KDA decode coverage miss; using FLA chain: %s", reason
    )


def log_kda_fused_decode_startup_coverage(*, rank=0) -> None:
    """Log the fused-KDA-decode outcome recorded during startup.

    Called after the Triton prewarm, whose ``kda_decode`` entries exercised
    ``_kda_fused_decode`` with the live dtypes/shapes/strides; a miss is
    recorded loudly so the FLA chain cannot be mistaken for the optimized
    path on production K3.
    """
    outcome = _KDA_FUSED_DECODE_STATUS["outcome"]
    reason = _KDA_FUSED_DECODE_STATUS["reason"]
    if outcome == "fused":
        logger.info(
            "[K3] rank=%s fused KDA decode coverage: PASS "
            "(AOT kernel serves decode)", rank,
        )
    elif outcome == "flashinfer-auto":
        logger.info("[K3] rank=%s fused KDA decode coverage: PASS (%s)", rank, outcome)
    elif outcome == "fla-non-k3":
        logger.info(
            "[K3] rank=%s KDA decode uses the FLA chain (%s)", rank, reason,
        )
    elif outcome is None:
        logger.warning(
            "[K3] rank=%s fused KDA decode coverage was not exercised at "
            "startup (no KDA decode prewarm ran)", rank,
        )
    else:
        logger.warning(
            "[K3] rank=%s fused KDA decode coverage: MISS (%s: %s); the FLA "
            "chain serves every decode step", rank, outcome, reason,
        )

# ============================================================================
#  NoPE-MLA
# ============================================================================


def _wait_streamed_sp8_cross_launch(module):
    """Host-enqueue the pending cross-node weight calls before a TP collective.

    Installed on the underlying attention module by the PSM for streamed-SP8
    prefill only, and removed again on release, so decode and every other
    prefill mode see no attribute and pay nothing. The next layer's
    cross-node broadcast gate opened at the end of the previous layer's MoE;
    under ``NCCL_LAUNCH_ORDER_IMPLICIT=1`` this all-reduce is the next TP8
    launch, so every rank must observe the same cross-then-TP8 host order
    here or the implicit ordering serializes them against each other.
    """
    order_wait = getattr(module, "_streamed_sp8_order_wait", None)
    if order_wait is not None:
        order_wait()


def _begin_streamed_sp8_profile(module):
    profiler = getattr(module, "_streamed_sp8_profiler", None)
    if (
        profiler is not None
        and not profiler._prefill_profile_enabled
    ):
        profiler = None
    span = profiler.begin_profile_span() if profiler is not None else None
    return profiler, span


def _end_streamed_sp8_profile(profiler, name, start):
    if profiler is not None:
        profiler.end_profile_span(name, start)


def _reduce_mla_tp_output(module, output):
    """Sum the row-parallel MLA output projection across the TP group."""
    if getattr(module, "attn_tp_size", 1) > 1:
        import torch.distributed as dist

        _wait_streamed_sp8_cross_launch(module)
        profiler, span = _begin_streamed_sp8_profile(module)
        # Streamed prefill retains the local row slice after the full NCCL
        # reduction used by the resident/reference path. The decode-only
        # transport returns its own output when it uses the custom kernel.
        reduce = getattr(module, "_decode_tp_all_reduce", None)
        if reduce is None:
            dist.all_reduce(output, group=module.attn_tp_group)
        else:
            output = reduce(output)
        if getattr(module, "_streamed_sp8_output_row_shard", False):
            from .moe_tp_reshard import scatter_rows

            output = scatter_rows(
                output, module.attn_tp_size, module.attn_tp_rank
            ).clone()
        _end_streamed_sp8_profile(profiler, "attention_reduce", span)
    return output


def mla_prefill_nope(self, hidden_states, attention_mask, position_ids):
    """NoPE MLA prefill (sdpa fallback path; FA3 varlen upgrade is P1).

    Args:
        hidden_states: (bsz, seq_len, hidden)
        attention_mask: (bsz, seq_len) 1/0 padding mask
        position_ids: unused (NoPE)

    Returns:
        attn_output: (bsz, seq_len, hidden)
        offload_kv: (bsz, seq_len, kv_lora_rank + qk_rope_head_dim)
    """
    bsz, seq_len, _ = hidden_states.shape

    if self.q_lora_rank is not None:
        q_states = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    else:
        q_states = self.q_proj(hidden_states)
    q_states = q_states.view(bsz, seq_len, self.num_heads, self.q_head_dim)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv, k_pe = torch.split(
        compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    normed_kv = self.kv_a_layernorm(kv)
    offload_kv = torch.cat([normed_kv, k_pe], dim=-1)

    kv_full = self.kv_b_proj(normed_kv)
    kv_full = kv_full.view(bsz, seq_len, self.num_heads, -1)
    k_nope, value_states = torch.split(
        kv_full, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
    )

    query_states = q_states  # (bsz, seq, H, q_head_dim) — NoPE, no rotation
    key_states = torch.cat(
        [k_nope, k_pe.view(bsz, seq_len, 1, self.qk_rope_head_dim)
                  .expand(-1, -1, self.num_heads, -1)],
        dim=-1,
    )

    # causal + padding mask -> (bsz, 1, seq, seq) additive
    q = query_states.transpose(1, 2)
    k = key_states.transpose(1, 2)
    v = value_states.transpose(1, 2)
    causal = torch.full(
        (seq_len, seq_len), torch.finfo(q.dtype).min, device=q.device
    ).triu(1)
    attn_mask = causal.unsqueeze(0).unsqueeze(0)
    if attention_mask is not None:
        pad = (1.0 - attention_mask[:, None, None, :].to(q.dtype)) * torch.finfo(
            q.dtype
        ).min
        attn_mask = attn_mask + pad
    out = F.scaled_dot_product_attention(
        q, k, v, attn_mask=attn_mask, scale=self.scaling
    )
    out = out.transpose(1, 2).reshape(bsz, seq_len, -1).contiguous()
    if self.use_output_gate:
        out = out * self.g_proj(hidden_states).sigmoid()
    return _reduce_mla_tp_output(self, self.o_proj(out)), offload_kv


def mla_prefill_nope_prepacked(
    self, hidden_states_2d, position_ids, cu_seqlens, max_seqlen, num_sequences,
    pool=None, pool_batch=None, pool_layer=None, sequence_lengths=None,
):
    """NoPE MLA prefill for PREPACKED (varlen) sequences.

    Adapted from batchgen.ops.attention.mla.fa3_backend.mla_prefill_flashattention3_prepacked
    with: (1) no rotary embedding (NoPE), (2) direct q_proj (q_lora_rank=None),
    (3) optional output gate.

    Args:
        hidden_states_2d: (total_tokens, hidden)
        position_ids: (total_tokens,) — unused (NoPE)
        cu_seqlens: (num_sequences + 1,) int32
        max_seqlen: int
        num_sequences: int
        pool: the in-wave prefill prefix pool, with ``pool_batch`` the chunk
            being prefilled and ``pool_layer`` this layer's dense pool row;
            all three are None for the plain packed prefill.

    Returns:
        attn_output: (total_tokens, hidden)
        offload_kv: (total_tokens, kv_lora_rank + qk_rope_head_dim)

    With a pool chunk the q/k/v math is unchanged — the pool holds the same
    EXPANDED per-head K (192) and V (128) this attention builds — and only the
    attention call differs: the chunk's K/V is written into the pool and every
    row then attends its pooled ancestors plus its own tokens through its page
    table. The write covers the whole chunk before the attention of THIS layer,
    which is what lets a tail read a segment computed beside it in the same
    chunk (``same_chunk_ancestors``). The 576-wide latent is returned either
    way: the Host cache keeps the latent, never the expanded heads.
    """
    total_tokens = hidden_states_2d.shape[0]

    if self.q_lora_rank is not None:
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states_2d)))
    else:
        q = self.q_proj(hidden_states_2d)
    q = q.view(total_tokens, self.num_heads, self.q_head_dim)
    q_nope, q_pe = torch.split(
        q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
    )

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states_2d)
    compressed_kv, k_pe = torch.split(
        compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    normed_kv = self.kv_a_layernorm(compressed_kv)
    offload_kv = torch.cat([normed_kv, k_pe], dim=-1)  # (total, 576)

    kv = self.kv_b_proj(normed_kv)
    kv = kv.view(total_tokens, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
    k_nope, value_states = torch.split(
        kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
    )

    query_states = q.new_empty(total_tokens, self.num_heads, self.q_head_dim)
    query_states[:, :, : self.qk_nope_head_dim] = q_nope
    query_states[:, :, self.qk_nope_head_dim :] = q_pe

    key_states = q.new_empty(total_tokens, self.num_heads, self.q_head_dim)
    k_pe_h = k_pe.view(total_tokens, 1, self.qk_rope_head_dim)
    key_states[:, :, : self.qk_nope_head_dim] = k_nope
    key_states[:, :, self.qk_nope_head_dim :] = k_pe_h  # broadcast over heads

    query_states = query_states.contiguous()
    key_states = key_states.contiguous()
    value_states = value_states.contiguous()

    if pool_batch is None:
        attn_output = varlen_attention_func(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=self.scaling,
            causal=True,
            sequence_lengths_q=sequence_lengths,
            sequence_lengths_k=sequence_lengths,
        )
        if isinstance(attn_output, tuple):
            attn_output = attn_output[0]
    else:
        from batchgen.prefix_reuse.executor import pool_prefill_attention

        attn_output, _ = pool_prefill_attention(
            pool=pool,
            layer_idx=pool_layer,
            batch=pool_batch,
            query=query_states,
            key=key_states,
            value=value_states,
            sinks=None,
            softmax_scale=self.scaling,
            sliding_window=None,
        )

    attn_output = attn_output.reshape(total_tokens, self.num_heads * self.v_head_dim).contiguous()
    if self.use_output_gate:
        attn_output = attn_output * self.g_proj(hidden_states_2d).sigmoid()
    attn_output = self.o_proj(attn_output)
    attn_output = _reduce_mla_tp_output(self, attn_output)
    return attn_output, offload_kv


def mla_materialize_pool_segment(
    self, latent, *, pool, pool_layer, slots
):
    """Expand a committed MLA latent into this layer's prefix-pool slots.

    M3 Slice 3. ``latent`` is ``[tokens, kv_lora_rank + qk_rope_head_dim]``
    exactly as ``mla_prefill_nope_prepacked`` returned it for the wave that
    computed this prefix: the Host cache keeps ``offload_kv``, so the layer
    norm is already in the stored bytes and only the expansion is left.

    That expansion is the SAME module code the computed path runs -- this
    layer's ``kv_b_proj``, the same split, the same per-head assembly with
    ``k_pe`` broadcast over heads, the same ``index_copy_`` into the same pool
    tensors at the same slots. A pooled segment and a materialized segment of
    the same geometry therefore differ in who wrote the pages, not in what
    the pages mean, which is what makes the load-against-compute oracle a
    comparison rather than a reinterpretation.

    ``slots`` are this slab's pool slots, in token order.

    A DSA (K3.1) pool holds the LATENT itself rather than the expanded heads --
    its sparse attention is the absorbed ``qv`` form, so there is no V row and
    no projection to apply. The load is then the plain write of the stored
    bytes into the same slots, which is again exactly what the computed path
    writes (``dsa_sparse_prefill``). ``pool.v is None`` is that case.
    """

    total_tokens = latent.shape[0]
    if int(slots.numel()) != total_tokens:
        raise ValueError(
            f"materializing {total_tokens} token(s) into {int(slots.numel())} "
            "pool slot(s)"
        )
    if latent.shape[-1] != self.kv_lora_rank + self.qk_rope_head_dim:
        raise ValueError(
            f"a materialized MLA latent is "
            f"{self.kv_lora_rank + self.qk_rope_head_dim} wide, got "
            f"{latent.shape[-1]}"
        )
    if pool.v is None:
        k_cache = pool.k[pool_layer]
        k_cache.view(-1, k_cache.shape[-1])[slots] = latent.to(k_cache.dtype)
        return total_tokens
    normed_kv, k_pe = torch.split(
        latent, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
    )
    kv = self.kv_b_proj(normed_kv)
    kv = kv.view(total_tokens, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
    k_nope, value_states = torch.split(
        kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1
    )
    key_states = kv.new_empty(total_tokens, self.num_heads, self.q_head_dim)
    k_pe_h = k_pe.view(total_tokens, 1, self.qk_rope_head_dim)
    key_states[:, :, : self.qk_nope_head_dim] = k_nope
    key_states[:, :, self.qk_nope_head_dim :] = k_pe_h  # broadcast over heads
    key_states = key_states.contiguous()
    value_states = value_states.contiguous()

    k_cache, v_cache = pool.k[pool_layer], pool.v[pool_layer]
    k_cache.view(-1, *k_cache.shape[-2:]).index_copy_(0, slots, key_states)
    v_cache.view(-1, *v_cache.shape[-2:]).index_copy_(0, slots, value_states)
    return total_tokens


def dsa_materialize_pool_segment_index_keys(
    self, index_keys, *, pool, indexer_row, slots
):
    """Write a committed prefix's INDEX KEYS into this layer's indexer row.

    The auxiliary region's pages are the index keys themselves, so unlike the
    latent there is nothing to project: the loader has already turned the
    page-split FP8 bytes back into ``[tokens, index_head_dim]`` keys and this
    writes them into the same pool slots the computed path writes
    (``dsa_sparse_prefill``, ``indexer_flat[pool.slots]``). The suffix's scorer
    then gathers cached and new keys out of one row without knowing which is
    which.

    These are the keys the stored bytes REPRESENT, i.e. what decode scores
    against for the same tokens -- not the pre-quantization keys the wave that
    computed the prefix scored. A cached prefix is served from the cache, and
    this is the cache's value.
    """

    total_tokens = index_keys.shape[0]
    if int(slots.numel()) != total_tokens:
        raise ValueError(
            f"materializing {total_tokens} index key(s) into "
            f"{int(slots.numel())} pool slot(s)"
        )
    if pool.indexer is None:
        raise RuntimeError(
            "this prefill prefix pool has no indexer rows, so a DSA prefix's "
            "index keys have nowhere to land and its suffix would select over "
            "its own keys only"
        )
    row = pool.indexer[indexer_row]
    width = int(row.shape[-1])
    if int(index_keys.shape[-1]) != width:
        raise ValueError(
            f"a materialized index key is {width} wide in the pool, got "
            f"{int(index_keys.shape[-1])}"
        )
    row.view(-1, width)[slots] = index_keys.to(row.dtype)
    return total_tokens


def _project(module, hidden_flat: torch.Tensor, *, normalize_kv: bool = True):
    """``(q_a, q_nope [B, H, nope], q_pe [B, H, rope], offload_kv [B, 1, 576])``
    — the dense NoPE-MLA decode projections, shared statement for statement by
    the eager step, the captured span, and the K3.1 DSA steps (NoPE: ``k_pe``
    is carried unrotated). ``q_a`` is None on the ``q_lora_rank=None`` direct
    path (no low-rank query for an indexer to consume). With ``normalize_kv=False``
    the fourth result is the raw latent for a fused RMSNorm/encode/cache writer.
    """
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    bsz = hidden_flat.shape[0]
    if module.q_lora_rank is not None:
        q_a = small_m_bf16_linear(hidden_flat, module.q_a_proj.weight)
        q_a = module.q_a_layernorm(q_a)
        q = small_m_bf16_linear(q_a, module.q_b_proj.weight)
    else:
        q_a = None
        q = small_m_bf16_linear(hidden_flat, module.q_proj.weight)
    new_compressed_kv = small_m_bf16_linear(
        hidden_flat, module.kv_a_proj_with_mqa.weight).view(bsz, 1, -1)
    q = q.view(bsz, 1, module.num_heads, module.q_head_dim).transpose(1, 2)
    q_nope, q_pe = torch.split(
        q, [module.qk_nope_head_dim, module.qk_rope_head_dim], dim=-1)
    if not normalize_kv:
        return q_a, q_nope.squeeze(2), q_pe.squeeze(2), new_compressed_kv
    kv, k_pe = torch.split(
        new_compressed_kv, [module.kv_lora_rank, module.qk_rope_head_dim], dim=-1)
    normed_kv = module.kv_a_layernorm(kv)
    offload_kv = torch.cat([normed_kv, k_pe], dim=-1)
    return q_a, q_nope.squeeze(2), q_pe.squeeze(2), offload_kv


def _absorb(module, q_nope: torch.Tensor, *, out: Optional[torch.Tensor] = None):
    """Absorb the projected query heads and return value weights for local output heads."""
    kv_b_proj = module.kv_b_proj.weight.detach().view(
        -1, module.qk_nope_head_dim + module.v_head_dim, module.kv_lora_rank
    )
    q_absorb = getattr(module, "_dcp_w_uk", None)
    if q_absorb is None:
        q_absorb = kv_b_proj[:, : module.qk_nope_head_dim, :]
    out_absorb = kv_b_proj[:, module.qk_nope_head_dim:, :]
    if out is not None:
        expected = (*q_nope.shape[:2], q_absorb.shape[-1])
        if out.shape != expected or out.stride(-1) != 1 or out.device != q_nope.device:
            raise ValueError("absorbed query output requires [B, heads, latent] with inner stride one")
        if out.dtype == q_nope.dtype == q_absorb.dtype:
            torch.bmm(q_nope.transpose(0, 1), q_absorb, out=out.transpose(0, 1))
        else:
            # Keep the original accumulation dtype, then convert at the query
            # storage boundary. In particular FP32 weights must stay FP32.
            out.copy_(torch.einsum("bhd,hdc->bhc", q_nope, q_absorb))
        return out, out_absorb
    return torch.einsum("bhd,hdc->bhc", q_nope, q_absorb), out_absorb


def _decode_output_projection(module, x, proj, reduce, *, reduce_output=True):
    """A bias-free decode row projection can write the reduced output directly."""
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    fused = getattr(module, "_decode_tp_gemm_all_reduce", None)
    if getattr(proj, "bias", None) is None:
        if (
            reduce_output and fused is not None
            and not getattr(module, "_streamed_sp8_output_row_shard", False)
            and gemm_allreduce_inputs_eligible(x, proj.weight)
        ):
            return fused(x, proj.weight)
        output = small_m_bf16_linear(x, proj.weight)
    else:
        output = proj(x)
    return reduce(module, output) if reduce_output else output


def dense_decode_serving(self, x):
    """SiTU dense layer with a row-parallel down projection during decode."""
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    rows = x.reshape(-1, x.shape[-1])
    if (rows.size(0) > 512 or
            (getattr(self, "_gate_up_fused", None) is None and x.is_cuda
             and torch.cuda.is_current_stream_capturing())):
        return self._unfused_dense_forward(x)
    gate_up = small_m_bf16_linear(rows, self._fused_gate_up_weight())
    output = _decode_output_projection(
        self, self.act_fn(gate_up), self.down_proj, type(self)._reduce_tp_output,
    )
    return output.view(*x.shape[:-1], output.size(-1))


def _out_absorb(attn_out, weight):
    """Write the per-head products straight into contiguous [B*Q, H*D]."""
    rows = attn_out.flatten(0, 1)
    if torch.is_grad_enabled() and (rows.requires_grad or weight.requires_grad):
        return torch.bmm(rows.transpose(0, 1), weight.mT).transpose(0, 1).contiguous().view(rows.size(0), -1)
    out = rows.new_empty((rows.size(0), rows.size(1), weight.size(1)))
    # Each head's matrix has a row stride of H*D in the destination.
    torch.bmm(rows.transpose(0, 1), weight.mT, out=out.transpose(0, 1))
    return out.view(rows.size(0), -1)


def _finish(module, attn_out: torch.Tensor, out_absorb: torch.Tensor,
            hidden_flat: torch.Tensor, *,
            precomputed_gate: Optional[torch.Tensor] = None,
            reduce_output: bool = True) -> torch.Tensor:
    """Out-absorb, sigmoid output gate, ``o_proj``, TP reduce: ``[B, hidden]``."""
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    attn_output = _out_absorb(attn_out, out_absorb)
    if module.use_output_gate:
        if precomputed_gate is not None:
            if attn_output.is_cuda:
                from batchgen.ops.moe.routing import (
                    fused_sigmoid_mul_pdl_cuda,
                    has_fused_sigmoid_mul_pdl,
                )

                if (
                    attn_output.dtype == torch.bfloat16
                    and precomputed_gate.dtype == torch.bfloat16
                    and has_fused_sigmoid_mul_pdl()
                ):
                    attn_output = fused_sigmoid_mul_pdl_cuda(
                        attn_output, precomputed_gate
                    )
                else:
                    from .kv_layout import fused_sigmoid_mul_triton

                    attn_output = fused_sigmoid_mul_triton(attn_output, precomputed_gate)
            else:
                attn_output = attn_output * precomputed_gate.sigmoid()
        else:
            gate = small_m_bf16_linear(hidden_flat, module.g_proj.weight).sigmoid()
            attn_output = attn_output * gate
    return _decode_output_projection(
        module, attn_output, module.o_proj, _reduce_mla_tp_output, reduce_output=reduce_output,
    )


def mla_decode_nope_core(
    attn,
    hidden_states: torch.Tensor,
    *,
    cache_seqlens: torch.Tensor,
    bind_kv_write,
    mla_schedule=None,
    kv_step=None,
    reduce_output=True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The ONE dense NoPE-MLA decode step, graph-safe by construction.

    Identical math for the eager step and the captured span; the ONLY seam
    where the two spellings differ — how the step's new latent token reaches
    the paged KV and which block table the dense decode reads — is injected:

        ``bind_kv_write(k_tensor) -> (blocked_k, block_table, k_tensor)``

    The eager binding writes through the manager
    (``update_layer_decode_new_token``) and returns its live block table; the
    captured binding writes with the fused static-table kernel (padding rows
    dropped by ``num_valid_tokens``) and returns the bucket's static table,
    whose address a graph may bake in. The dense paged decode itself goes
    through the capability-selected seam
    (``batchgen.ops.attention.mla.paged_decode``): flash_mla on Hopper, flashinfer
    trtllm-gen on Blackwell. It avoids the legacy BatchGen MLA backend, which
    would import fa3_backend and DeepGEMM for nothing.

    Args:
        attn: KimiMLAAttention module (unwrapped).
        hidden_states: (bsz, 1, hidden) post-input_layernorm activations.
        cache_seqlens: (bsz,) int32 context length including the new token.
        bind_kv_write: the KV write/table seam described above.
        mla_schedule: the step's ``paged_decode.DecodeSchedule`` shared by
            every MLA layer (whole-model graph), or None, which records one
            inside the seam.
        kv_step: the step's ``kv_shard.KVShardStep`` (this rank's local
            lengths) shared by every MLA layer, or None, which derives it
            from ``cache_seqlens`` here.

    How the attention group holds the KV is ``attn.kv_shard``
    (``batchgen.ops.attention.mla.kv_shard``): replicated KV attends this rank's
    heads over every token; context-parallel KV gathers the group's query
    heads, attends all of them over this rank's tokens, and merges the
    partials back to this rank's heads. ``bind_kv_write`` returns this rank's
    block table either way.

    Returns:
        (attn_output (bsz, 1, hidden), k_tensor (bsz, 1, 1, kv_dim)).
    """
    from batchgen.ops.attention.mla.paged_decode import mla_paged_decode

    bsz = hidden_states.shape[0]
    hidden_2d = hidden_states.squeeze(1)

    _, q_nope, q_pe, offload_kv = _project(attn, hidden_2d)
    k_tensor = offload_kv.view(bsz, 1, 1, offload_kv.size(-1))
    blocked_k, block_table, k_tensor = bind_kv_write(k_tensor)

    absorbed_q, out_absorb = _absorb(attn, q_nope)
    qk_head_dim = attn.kv_lora_rank + attn.qk_rope_head_dim
    query_states = torch.empty(
        bsz, attn.num_heads, 1, qk_head_dim,
        dtype=blocked_k.dtype, device=blocked_k.device,
    )
    query_states[:, :, :, : attn.kv_lora_rank] = absorbed_q.view(
        bsz, attn.num_heads, 1, attn.kv_lora_rank
    )
    query_states[:, :, :, attn.kv_lora_rank :] = q_pe.unsqueeze(2)
    query_states = query_states.view(bsz, 1, attn.num_heads, qk_head_dim)

    kv = attn.kv_shard
    step = kv_step if kv_step is not None else kv.step(cache_seqlens)
    attention = mla_paged_decode(
        kv.gather_query(query_states),
        blocked_k,
        block_table,
        step.local_seqlens,
        attn.kv_lora_rank,
        attn.scaling,
        schedule=mla_schedule,
        return_lse=kv.needs_lse,
    )
    out, lse = attention if kv.needs_lse else (attention, None)
    attn_out = kv.combine(out, lse, step)

    attn_output = _finish(
        attn, attn_out, out_absorb, hidden_2d,
        **({"reduce_output": False} if not reduce_output else {}),
    )
    return attn_output.view(bsz, 1, -1), k_tensor


def mla_decoding_nope_with_pagekv(
    self,
    hidden_states: torch.Tensor,
    q_position_ids: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen: int,
    weight_scale: Optional[dict] = None,
    gpu_paged_kv_manager=None,
    layer_idx: int = 0,
    batch_slice: Optional[tuple] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """NoPE MLA decode over paged KV: the eager binding of
    ``mla_decode_nope_core`` (adapted long ago from
    mla_decoding_flashmla_attn_mode_3_pure_bf16_with_pagekv, RoPE removed).
    The manager owns the paged write and the live block table; the math is
    the core's, shared with the captured span.

    Returns:
        attn_output: (bsz, 1, hidden)
        k_tensor: (bsz, 1, 1, 576) new KV (already written into pages)
    """
    if gpu_paged_kv_manager is None:
        raise ValueError("gpu_paged_kv_manager must be provided")
    bsz, q_len, _ = hidden_states.size()
    if bsz == 0:
        return hidden_states, torch.empty(
            0, 1, 1, self.kv_lora_rank + self.qk_rope_head_dim,
            dtype=hidden_states.dtype, device=hidden_states.device,
        )
    if q_len != 1:
        raise ValueError("decode path only supports q_len=1")

    manager_device = gpu_paged_kv_manager.device
    sequence_lengths = q_position_ids.squeeze(-1).to(
        dtype=torch.int32, device=manager_device
    )

    def bind_kv_write(k_tensor):
        # NoPE: no rotation on k_pe; the manager assigns the slot and writes.
        k_tensor = k_tensor.to(manager_device)
        gpu_paged_kv_manager.update_layer_decode_new_token(
            k_tensor=k_tensor,
            v_tensor=None,
            sequence_lengths=sequence_lengths,
            layer_idx=layer_idx,
            batch_slice=batch_slice,
        )
        blocked_k, _, block_table = (
            gpu_paged_kv_manager.get_layer_kv_with_page_table(
                layer_idx=layer_idx
            )
        )
        if batch_slice is not None:
            start_idx, end_idx = batch_slice
            block_table = block_table[start_idx:end_idx]
        return blocked_k, block_table, k_tensor

    return mla_decode_nope_core(
        self,
        hidden_states,
        cache_seqlens=cache_seqlens,
        bind_kv_write=bind_kv_write,
    )


_DSA_DECODE_FRONT_WEIGHT = "_dsa_decode_front_weight"
_DSA_DECODE_FRONT_SIZES = "_dsa_decode_front_sizes"
_DSA_DECODE_QA_WEIGHT = "_dsa_decode_qa_weight"
_DSA_DECODE_QA_SIZES = "_dsa_decode_qa_sizes"


def fuse_dsa_decode_projections(self) -> bool:
    """Fuse K3.1 DSA's independent decode projections into two BF16 GEMM slabs.

    Slab 1 (``_dsa_decode_front_weight``, consumes ``hidden_states``):
      ``[q_a_proj | kv_a_proj_with_mqa | g_proj (if use_output_gate) | indexer.wk | indexer.weights_proj]``
      Replaces 5 skinny GEMMs (total N=3808 on K3.1 TP8) with ONE GEMM.
    Slab 2 (``_dsa_decode_qa_weight``, consumes ``q_a_layernorm(q_a)``):
      ``[q_b_proj | indexer.wq_b]``
      Replaces 2 GEMMs (total N=6400 on K3.1 TP8) with ONE GEMM.

    Every original ``Linear.weight`` parameter is rebound as a zero-copy view
    into the slab so prefill keeps its exact numerical path with zero weight
    duplication.
    """
    if getattr(self, _DSA_DECODE_FRONT_WEIGHT, None) is not None:
        return True
    indexer = getattr(self, "indexer", None)
    if indexer is None or getattr(self, "q_lora_rank", None) is None:
        return False

    front_mods = [
        ("q_a_proj", getattr(self, "q_a_proj", None)),
        ("kv_a_proj_with_mqa", getattr(self, "kv_a_proj_with_mqa", None)),
    ]
    if bool(getattr(self, "use_output_gate", False)):
        front_mods.append(("g_proj", getattr(self, "g_proj", None)))
    front_mods.append(("indexer.wk", getattr(indexer, "wk", None)))
    front_mods.append(("indexer.weights_proj", getattr(indexer, "weights_proj", None)))

    front_weights = []
    for _, mod in front_mods:
        w = getattr(mod, "weight", None)
        if w is None or w.ndim != 2 or w.is_meta or w.dtype != torch.bfloat16:
            return False
        if getattr(mod, "bias", None) is not None:
            return False
        front_weights.append(w)

    hidden = int(front_weights[0].shape[1])
    device = front_weights[0].device
    if any(int(w.shape[1]) != hidden or w.device != device for w in front_weights):
        return False

    qa_mods = [
        ("q_b_proj", getattr(self, "q_b_proj", None)),
        ("indexer.wq_b", getattr(indexer, "wq_b", None)),
    ]
    qa_weights = []
    for _, mod in qa_mods:
        w = getattr(mod, "weight", None)
        if w is None or w.ndim != 2 or w.is_meta or w.dtype != torch.bfloat16:
            return False
        if getattr(mod, "bias", None) is not None:
            return False
        qa_weights.append(w)
    qa_in = int(qa_weights[0].shape[1])
    if any(int(w.shape[1]) != qa_in or w.device != device for w in qa_weights):
        return False

    def _pack_slab(mods, weights, k_dim):
        sizes = tuple(int(w.shape[0]) for w in weights)
        total = sum(sizes)
        pad = (-total) % 16
        with torch.no_grad():
            parts = [w.detach() for w in weights]
            if pad:
                parts.append(parts[0].new_zeros((pad, k_dim)))
            slab = torch.cat(parts, dim=0).contiguous()
        off = 0
        for (_, mod), sz in zip(mods, sizes):
            mod.weight = torch.nn.Parameter(slab[off : off + sz], requires_grad=False)
            off += sz
        return slab, sizes

    front_slab, front_sizes = _pack_slab(front_mods, front_weights, hidden)
    qa_slab, qa_sizes = _pack_slab(qa_mods, qa_weights, qa_in)
    self.register_buffer(_DSA_DECODE_FRONT_WEIGHT, front_slab, persistent=False)
    setattr(self, _DSA_DECODE_FRONT_SIZES, front_sizes)
    self.register_buffer(_DSA_DECODE_QA_WEIGHT, qa_slab, persistent=False)
    setattr(self, _DSA_DECODE_QA_SIZES, qa_sizes)
    return True


# ============================================================================
#  KDA
# ============================================================================


_KDA_DECODE_FUSED_WEIGHT = "_kda_decode_fused_weight"
_KDA_DECODE_FUSED_SIZES = "_kda_decode_fused_sizes"
_KDA_DECODE_MAIN_ROWS = "_kda_decode_main_rows"
KDA_DECODE_SMALL_BATCH_ROWS = 64
KDA_PREFILL_GATE_OVERLAP_MIN_TOKENS = 256
_KDA_AUX_STREAMS: dict = {}
_KDA_PREFILL_AUX_EVENTS: dict = {}


def _use_kda_decode_overlap(rows: int) -> bool:
    """Overlap the forget-gate chain where it beats the full-slab GEMM."""
    return rows <= KDA_DECODE_SMALL_BATCH_ROWS


def fuse_kda_decode_projections(self, *, device=None) -> bool:
    """Fuse K3's independent projections into one GEMM weight.

    K3's KDA layer has four large projections (Q/K/V/full-rank output gate),
    one small per-head beta projection, and the low-rank forget gate
    ``f_a_proj -> f_b_proj``.  All of them read the same hidden rows.
    Large-batch decode uses all six in one GEMM. Prefill uses the first four
    together and projects beta and f_a separately into dense outputs.

    The slab layout ``[q | k | v | g | beta | zero pad to 16 rows | f_a]`` keeps
    the main projection boundary aligned and preserves each weight as a view.

    For DP prefill, copy host weights directly into a separate device slab.
    TP prefill and decode share the slab and the original weight views.
    Returns ``False`` for non-K3/low-rank variants or mixed/ineligible dtypes.
    """
    if getattr(self, _KDA_DECODE_FUSED_WEIGHT, None) is not None:
        return True
    if not bool(getattr(self, "use_full_rank_gate", False)):
        return False

    names = ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj")
    weights = []
    for name in names:
        projection = getattr(self, name, None)
        weight = getattr(projection, "weight", None)
        if weight is None or weight.ndim != 2 or weight.is_meta:
            return False
        if getattr(projection, "bias", None) is not None:
            return False
        weights.append(weight)

    hidden_size = weights[0].shape[1]
    dtype = weights[0].dtype
    source_device = weights[0].device
    if any(
        weight.shape[1] != hidden_size
        or weight.dtype != dtype
        or weight.device != source_device
        for weight in weights
    ):
        return False

    # The order is part of the serving contract consumed by _kda_project.
    sizes = tuple(int(weight.shape[0]) for weight in weights)
    main_sizes, f_a_rows = sizes[:-1], sizes[-1]
    total = sum(main_sizes)
    # Pad the main GEMM output dimension to a multiple of 16 with zero rows so
    # tensor-core GEMM backends stay on aligned fast paths.  _kda_project slices
    # the first ``total`` columns of the main GEMM output before splitting.
    padded_rows = (-total) % 16
    main_rows = total + padded_rows
    with torch.no_grad():
        parts = [weight.detach() for weight in weights[:-1]]
        if padded_rows:
            parts.append(parts[0].new_zeros((padded_rows, hidden_size)))
        parts.append(weights[-1].detach())
        if device is None:
            fused = torch.cat(parts, dim=0)
        else:
            fused = torch.empty(
                (main_rows + f_a_rows, hidden_size), dtype=dtype, device=device
            )
            offset = 0
            for part in parts:
                fused.narrow(0, offset, part.shape[0]).copy_(part, non_blocking=True)
                offset += part.shape[0]
    self.register_buffer(_KDA_DECODE_FUSED_WEIGHT, fused, persistent=False)
    setattr(self, _KDA_DECODE_FUSED_SIZES, main_sizes)
    setattr(self, _KDA_DECODE_MAIN_ROWS, main_rows)

    # Each source projection's weight is a view of its slab rows; the padding
    # rows sit between beta and f_a and belong to no projection.
    starts = [0]
    for size in main_sizes:
        starts.append(starts[-1] + size)
    starts = starts[:-1] + [main_rows]
    for name, start, size in zip(names, starts, sizes):
        projection = getattr(self, name)
        projection.weight = torch.nn.Parameter(
            fused[start : start + size], requires_grad=False
        )
    return True


def _kda_aux_stream(reference: torch.Tensor):
    """Shared auxiliary stream of ``reference``'s device (``None`` on CPU).

    One stream serves every KDA layer: layers run in sequence, and each fork
    waits on the main stream before it starts.  The stream must exist before
    CUDA graph capture; the startup prewarm runs ``kda_decode_serving`` eagerly
    for that purpose.
    """
    if not reference.is_cuda:
        return None
    stream = _KDA_AUX_STREAMS.get(reference.device)
    if stream is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "KDA auxiliary stream was not created before CUDA graph capture; "
                "run the KDA decode prewarm first"
            )
        stream = torch.cuda.Stream(device=reference.device)
        _KDA_AUX_STREAMS[reference.device] = stream
    return stream


def _kda_small_batch_forget_gate(module, hidden_states_2d):
    """Run the dependent forget-gate projections on the current stream."""
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

    f_a = small_m_bf16_linear(hidden_states_2d, module.f_a_proj.weight)
    if module.f_b_proj.bias is not None:
        # Keep the bias inside the GEMM's final BF16 rounding boundary.
        return F.linear(f_a, module.f_b_proj.weight, module.f_b_proj.bias)
    return small_m_bf16_linear(f_a, module.f_b_proj.weight)


def _kda_prefill_aux_events(reference: torch.Tensor):
    """Cached ``(start_event, done_event)`` pair per device for prefill overlap."""
    device = reference.device
    events = _KDA_PREFILL_AUX_EVENTS.get(device)
    if events is None:
        if device.type == "cuda":
            with torch.cuda.device(device):
                events = (torch.cuda.Event(), torch.cuda.Event())
        else:
            events = (torch.cuda.Event(), torch.cuda.Event())
        _KDA_PREFILL_AUX_EVENTS[device] = events
    return events


def _should_overlap_kda_prefill_gates(hidden_states_2d: torch.Tensor) -> bool:
    """Overlap prefill gate projections on CUDA when >= 256 tokens and not capturing."""
    return (
        hidden_states_2d.is_cuda
        and hidden_states_2d.shape[0] >= KDA_PREFILL_GATE_OVERLAP_MIN_TOKENS
        and not torch.cuda.is_current_stream_capturing()
    )


def _kda_f_b_linear(proj, f_a):
    if proj.bias is None:
        return torch.mm(f_a, proj.weight.t())
    return F.linear(f_a, proj.weight, proj.bias)


@contextmanager
def _kda_async_gate_projections(module, hidden_states_2d, aux_stream):
    """Overlap ``f_a_proj -> f_b_proj`` and ``b_proj`` behind ``kda_conv``.

    Uses cached per-device events to order ``aux_stream`` after the compute
    stream, runs both independent gate paths on ``aux_stream``, and joins the
    compute stream right before ``chunk_kda`` consumes ``f`` and ``beta`` (or
    on any early exception). Cross-stream allocator lifetimes are recorded on
    both streams so PyTorch's caching allocator never reuses storage early.
    """
    compute_stream = torch.cuda.current_stream(hidden_states_2d.device)
    start_event, done_event = _kda_prefill_aux_events(hidden_states_2d)

    start_event.record(compute_stream)
    aux_stream.wait_event(start_event)
    hidden_states_2d.record_stream(aux_stream)
    try:
        with torch.cuda.stream(aux_stream):
            f_a = module.f_a_proj(hidden_states_2d)
            f = _kda_f_b_linear(module.f_b_proj, f_a)
            beta = module.b_proj(hidden_states_2d)
            done_event.record(aux_stream)
    except Exception:
        done_event.record(aux_stream)
        compute_stream.wait_event(done_event)
        raise
    f.record_stream(compute_stream)
    beta.record_stream(compute_stream)
    try:
        yield f, beta
    finally:
        compute_stream.wait_event(done_event)


def _kda_prefill_gate_projections(module, hidden_states_2d, pending_f):
    if pending_f is not None:
        aux_stream = _kda_aux_stream(hidden_states_2d)
        if aux_stream is not None:
            return pending_f.enter_context(
                _kda_async_gate_projections(module, hidden_states_2d, aux_stream)
            )
    f_a = module.f_a_proj(hidden_states_2d)
    f = _kda_f_b_linear(module.f_b_proj, f_a)
    beta = module.b_proj(hidden_states_2d)
    return f, beta


def _kda_project(self, hidden_states_2d, *, decode=False,
                 return_mixed_qkv=False, pending_f=None):
    """Run all KDA projections on packed (total_tokens, hidden) input.

    Returns q, k, v (total, proj), f gate (total, H, K), beta raw (total, H),
    and the output gate z (total, H, K).
    """
    num_heads, head_dim = self.num_heads, self.head_dim
    fused = getattr(self, _KDA_DECODE_FUSED_WEIGHT, None)
    if fused is not None:
        from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

        sizes = getattr(self, _KDA_DECODE_FUSED_SIZES)
        main_rows = getattr(self, _KDA_DECODE_MAIN_ROWS)

        if not decode:
            # Keep all six weights in one slab. Only Q/K/V/z share a 49152-col
            # output; projecting f_a -> f_b and beta from their named views
            # avoids strided beta packing across 49408-col rows on 64K prefill
            # and overlaps both independent gate chains behind kda_conv on aux.
            qkvg_sizes = sizes[:-1]
            fused_states = F.linear(hidden_states_2d, fused[: sum(qkvg_sizes)])
            q, k, v, z = fused_states.split(qkvg_sizes, dim=-1)
            f, beta = _kda_prefill_gate_projections(
                self, hidden_states_2d, pending_f
            )
        elif _use_kda_decode_overlap(hidden_states_2d.shape[0]):
            # Small-batch regime: the main GEMM stops at the padded main
            # boundary and the forget-gate chain overlaps it on the auxiliary
            # stream, which only has to wait for the shared input.
            aux = _kda_aux_stream(hidden_states_2d)
            if aux is None:
                fused_states = small_m_bf16_linear(
                    hidden_states_2d, fused[:main_rows]
                )
                f = _kda_small_batch_forget_gate(self, hidden_states_2d)
            else:
                main = torch.cuda.current_stream(hidden_states_2d.device)
                aux.wait_stream(main)
                with torch.cuda.stream(aux):
                    f = _kda_small_batch_forget_gate(self, hidden_states_2d)
                fused_states = small_m_bf16_linear(
                    hidden_states_2d, fused[:main_rows]
                )
                main.wait_stream(aux)
                if not torch.cuda.is_current_stream_capturing():
                    # f's storage lifetime is tied to the auxiliary stream it
                    # was allocated on; record the consuming stream so the
                    # caching allocator does not reuse it while main still
                    # reads it. During capture the graph pool owns the storage.
                    f.record_stream(main)
        else:
            fused_states = small_m_bf16_linear(hidden_states_2d, fused)
            f_a = fused_states[:, main_rows:]
            f = _kda_f_b_linear(self.f_b_proj, f_a)
        if decode:
            q, k, v, z, beta = torch.split(
                fused_states[:, : sum(sizes)], sizes, dim=-1
            )
        f = f.view(-1, num_heads, head_dim)
        z = z.view(-1, num_heads, head_dim)
        if return_mixed_qkv:
            mixed_qkv = fused_states[:, : 3 * num_heads * head_dim]
            return q, k, v, f, beta, z, mixed_qkv
        return q, k, v, f, beta, z

    q = self.q_proj(hidden_states_2d)
    k = self.k_proj(hidden_states_2d)
    v = self.v_proj(hidden_states_2d)
    # No activation between the low-rank stacks (matches model.py:605 and
    # fla's nn.Sequential(Linear, Linear) reference; silu here drifted the
    # gate by up to 6.6e-2 vs the validated oracle — P-6(c) finding).
    if self.use_full_rank_gate:
        z = self.g_proj(hidden_states_2d).view(-1, num_heads, head_dim)
    else:
        z = self.g_b_proj(self.g_a_proj(hidden_states_2d))
        z = z.view(-1, num_heads, head_dim)
    f, beta = _kda_prefill_gate_projections(
        self, hidden_states_2d, None if decode else pending_f
    )
    f = f.view(-1, num_heads, head_dim)
    if return_mixed_qkv:
        return q, k, v, f, beta, z, None
    return q, k, v, f, beta, z


def _kda_fused_conv_args(conv):
    """Expose a K3 ShortConvolution in the fused kernel's native layout.

    K3 stores the depthwise weights as FP32 ``[channels, 1, 4]``.  Squeezing
    the singleton axis produces a stride-preserving ``[channels, 4]`` view;
    no per-layer transpose or dtype conversion is allowed on the decode path.
    """
    weight = getattr(conv, "weight", None)
    if weight is None or weight.dtype is not torch.float32:
        return None
    if weight.ndim == 3:
        if weight.shape[1] != 1:
            return None
        weight = weight[:, 0, :]
    if weight.ndim != 2 or weight.shape[1] != 4:
        return None
    bias = getattr(conv, "bias", None)
    if bias is not None and (
        bias.dtype is not torch.float32 or bias.ndim != 1
        or bias.shape[0] != weight.shape[0]
    ):
        return None
    return weight, bias


def _kda_o_norm_eps(attention):
    """Return the output-norm epsilon across the supported FLA APIs.

    The local K3 model shim calls this field ``variance_epsilon``, while the
    FLA ``FusedRMSNormGated`` used by the serving runtime exposes the same
    value as ``eps``.  Keep the model config as a final fallback so the fused
    kernel receives the checkpoint's configured epsilon instead of failing at
    graph capture.
    """
    eps = getattr(attention.o_norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(attention.o_norm, "eps", None)
    if eps is None:
        eps = getattr(getattr(attention, "config", None), "rms_norm_eps", None)
    if eps is None:
        raise AttributeError(
            "KDA output norm exposes neither variance_epsilon nor eps, and "
            "the attention config has no rms_norm_eps"
        )
    return eps


@lru_cache(maxsize=None)
def _flashinfer_kda_backend(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device) < (10, 0):
        return None
    try:
        from flashinfer import kda_decode
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("flashinfer kda_decode backend unavailable: %s", exc)
        return None
    backend = getattr(kda_decode, "fused_kda_decode", None)
    if not getattr(kda_decode, "_FUSED_KDA_DECODE_AVAILABLE", False) or not callable(backend):
        return None
    # Older installations can expose the operator without explicit backend selection.
    parameters = inspect.signature(backend).parameters
    if "backend" not in parameters:
        return None
    if "state_indices_mode" not in parameters:
        raise RuntimeError("FlashInfer vk KDA decode requires state_indices_mode support")
    return backend


def supports_flashinfer_kda_decode(module, device, recurrent_dtype, conv_dtype):
    """Check the resident layer and pool contract before choosing a layout."""
    if not is_k3_model_type(getattr(getattr(module, "config", None), "model_type", None)):
        return False
    fused = getattr(module, _KDA_DECODE_FUSED_WEIGHT, None)
    if (fused is None or fused.dtype != torch.bfloat16
            or module.f_b_proj.weight.dtype != torch.bfloat16):
        return False
    heads = module.num_heads
    if (not module.use_full_rank_gate or module.head_dim != 128
            or module.conv_size != 4 or heads not in (8, 12, 16, 24, 32, 48, 64, 96)
            or recurrent_dtype != torch.float32 or conv_dtype != torch.bfloat16
            or not callable(_flashinfer_kda_backend(torch.device(device)))):
        return False
    channels = heads * module.head_dim
    for conv in (module.q_conv1d, module.k_conv1d, module.v_conv1d):
        if (conv.bias is not None or conv.weight.dtype != torch.float32
                or conv.weight.shape != (channels, 1, 4)):
            return False
    for vector, size in ((module.A_log, heads), (module.dt_bias, channels),
                         (module.o_norm.weight, module.head_dim)):
        if (vector.dtype != torch.float32 or vector.shape != (size,)
                or not vector.is_contiguous()):
            return False
    return module.gate_lower_bound is None or module.gate_lower_bound < 0


def prepare_flashinfer_kda_conv_weight(module):
    """Pack immutable resident weights once per model build, before capture."""
    weights = [c.weight.detach().squeeze(1).T for c in
               (module.q_conv1d, module.k_conv1d, module.v_conv1d)]
    module.register_buffer("_flashinfer_kda_conv_weight",
                           torch.stack(weights).contiguous(), persistent=False)


def _flashinfer_kda_step(module, mixed_qkv, f, beta, z, state, output_buffer):
    conv = getattr(state, "conv_qkv_pool", None)
    recurrent = getattr(state, "recurrent_pool_with_null", None)
    indices = getattr(state, "cur_decode_slots_plus1", None)
    if conv is None or recurrent is None or indices is None:
        raise RuntimeError("vk KDA decode requires null-aware conv and recurrent pools "
                           "and cur_decode_slots_plus1")
    if mixed_qkv is None or not supports_flashinfer_kda_decode(
            module, conv.device, recurrent.dtype, conv.dtype):
        raise RuntimeError("vk KDA decode requires a compatible FlashInfer backend, "
                           "full-rank projections and native KDA weights")
    channels = 3 * module.num_heads * module.head_dim
    history = module.conv_size - 1
    if conv.shape[1:] != (channels, history) or conv.stride() != (history * channels, 1, channels):
        raise RuntimeError("vk KDA decode requires a channel-contiguous convolution pool")
    weight = getattr(module, "_flashinfer_kda_conv_weight", None)
    if weight is None:
        raise RuntimeError("vk KDA convolution weights must be packed before decode")
    try:
        output = _flashinfer_kda_backend(conv.device)(
            x=mixed_qkv, weight=weight, conv_state=conv, raw_gate=f.unsqueeze(0),
            raw_beta=beta.unsqueeze(0), A_log=module.A_log, dt_bias=module.dt_bias,
            state_indices=indices, state=recurrent, output_gate=z.unsqueeze(0),
            norm_weight=module.o_norm.weight, lower_bound=module.gate_lower_bound,
            norm_eps=_kda_o_norm_eps(module), output=output_buffer, backend="auto",
            state_indices_mode="unique_or_null",
        )
    except (TypeError, ValueError, ImportError) as exc:
        raise RuntimeError(f"Invalid FlashInfer vk KDA decode contract: {exc}") from exc
    _record_kda_fused_decode_outcome("flashinfer-auto", None)
    return output.view(mixed_qkv.shape[0], module.num_heads * module.head_dim)


def _kda_fused_decode(self, mixed_qkv, f, beta, z, kda_state, slot_ids, output_buffer=None):
    """Dispatch by recurrent layout. A vk pool can only run FlashInfer.

    ``None`` means the established FLA chain must be used.  The fallback is
    intentionally retained for non-K3 variants and for installations whose
    wheel predates this optional kernel.  Production K3 startup records the
    outcome: the Triton prewarm's ``kda_decode`` entries run this switch with
    the live dtypes/shapes/strides, and
    :func:`log_kda_fused_decode_startup_coverage` logs the recorded result
    after the prewarm; any coverage miss here also logs one WARNING naming
    the first failing check, so the FLA chain cannot be mistaken for the
    optimized path.
    """
    global _KDA_FUSED_DECODE_IMPORT_FAILED
    layout = getattr(kda_state, "recurrent_layout", "kv")
    if layout == "vk":
        return _flashinfer_kda_step(self, mixed_qkv, f, beta, z, kda_state, output_buffer)
    if layout != "kv":
        raise ValueError(f"Unknown KDA recurrent_layout {layout!r}")
    if mixed_qkv is None or not bool(getattr(self, "use_full_rank_gate", False)):
        _record_kda_fused_decode_outcome(
            "fla-non-k3", "no full-rank gate / no fused qkv projection")
        return None
    try:
        from batchgen_kernels.attention.kda_fused_decode import (
            coverage_gap,
            kda_fused_decode,
        )
    except (ImportError, ModuleNotFoundError) as exc:
        _record_kda_fused_decode_outcome("fla-extension-missing", str(exc))
        if not _KDA_FUSED_DECODE_IMPORT_FAILED:
            logger.warning(
                "K3 fused KDA decode extension unavailable; using FLA chain: %s",
                exc,
            )
            _KDA_FUSED_DECODE_IMPORT_FAILED = True
        return None

    q_args = _kda_fused_conv_args(self.q_conv1d)
    k_args = _kda_fused_conv_args(self.k_conv1d)
    v_args = _kda_fused_conv_args(self.v_conv1d)
    if q_args is None or k_args is None or v_args is None:
        missing = ", ".join(
            name for name, args in (
                ("q_conv1d", q_args), ("k_conv1d", k_args),
                ("v_conv1d", v_args),
            ) if args is None
        )
        reason = (f"{missing} weight/bias not in the fused kernel's native "
                  f"fp32 [channels, 4] layout")
        _record_kda_fused_decode_outcome("fla-coverage-miss", reason)
        _warn_kda_fused_coverage_miss_once(reason)
        return None
    q_weight, q_bias = q_args
    k_weight, k_bias = k_args
    v_weight, v_bias = v_args
    f_flat = f.reshape(f.shape[0], -1)
    z_flat = z.reshape(z.shape[0], -1)
    gap = coverage_gap(
        mixed_qkv, f_flat, beta,
        kda_state.conv_q, kda_state.conv_k, kda_state.conv_v,
        q_weight, k_weight, v_weight, q_bias, k_bias, v_bias,
        self.A_log, self.dt_bias, z_flat, self.o_norm.weight,
        kda_state.recurrent_pool, slot_ids,
    )
    if gap is not None:
        _record_kda_fused_decode_outcome("fla-coverage-miss", gap)
        _warn_kda_fused_coverage_miss_once(gap)
        return None
    onorm_eps = _kda_o_norm_eps(self)
    try:
        output = kda_fused_decode(
            mixed_qkv, f_flat, beta,
            kda_state.conv_q, kda_state.conv_k, kda_state.conv_v,
            q_weight, k_weight, v_weight, q_bias, k_bias, v_bias,
            self.A_log, self.dt_bias, z_flat, self.o_norm.weight,
            kda_state.recurrent_pool, slot_ids,
            scale=self.head_dim ** -0.5,
            onorm_eps=onorm_eps,
            lower_bound=self.gate_lower_bound,
        )
    except ImportError as exc:
        # AOT import can succeed while the extension's transitive CUDA image
        # is absent from an old wheel. Do not repeatedly probe every KDA layer.
        _record_kda_fused_decode_outcome("fla-extension-missing", str(exc))
        if not _KDA_FUSED_DECODE_IMPORT_FAILED:
            logger.warning(
                "K3 fused KDA decode failed to load; using FLA chain: %s", exc
            )
            _KDA_FUSED_DECODE_IMPORT_FAILED = True
        return None
    _record_kda_fused_decode_outcome("fused", None)
    return output


def _conv_parameter_key(tensor):
    if tensor is None:
        return None
    # The weight loader rebinds Parameters. Also cover same-object storage
    # replacement and in-place updates on tensors with version counters.
    # Inference tensors have no version counter and are immutable while bound.
    version = None if tensor.is_inference() else tensor._version
    return id(tensor), tensor.data_ptr(), tensor.device, tensor.dtype, version


def _conv_weights(conv, dtype):
    """Cache each ShortConvolution's activation-precision filter locally."""
    weight, bias = conv.weight, getattr(conv, "bias", None)
    if weight.dtype == dtype and (bias is None or bias.dtype == dtype):
        return weight, bias
    key = (dtype, _conv_parameter_key(weight), _conv_parameter_key(bias))
    cached = getattr(conv, "_kda_conv_cast", None)
    if cached is None or cached[0] != key:
        pair = (weight.detach().to(dtype), None if bias is None else bias.detach().to(dtype))
        conv._kda_conv_cast = (key, pair)
        return pair
    return cached[1]


def _linear_no_bias_into(linear, x, out):
    """Evaluate a 2-D bias-free ``nn.Linear`` into caller-owned storage."""
    if linear.bias is not None:
        raise ValueError("linear output reuse requires bias=False")
    if x.ndim != 2 or out.ndim != 2:
        raise ValueError("linear output reuse requires 2-D tensors")
    if out.shape != (x.shape[0], linear.weight.shape[0]):
        raise ValueError("linear output reuse received an incompatible output")
    return torch.mm(x, linear.weight.t(), out=out)


# fla's chunk_kda internal chunk size (its `chunk_size` kwarg default). Every
# segment cut must be a multiple of this measured from the start of the
# sequence it falls in, so that a segment's per-sequence chunk grid is exactly
# the restriction of the unsegmented grid. See _kda_segment_plan.
_KDA_CHUNK_SIZE = 64

# In FLA's width-128 forward the large live temporaries are q_l2/k_l2,
# w/u/kg, v_new, output, Aqk+Akk (one width), FP32 gate cumsum (two)
# and h (two at 64 tokens/chunk). Per-sequence states, ragged chunk padding
# and narrow per-head statistics are additional to this dense scratch budget.
KDA_PREFILL_SEGMENT_TOKENS = 65536
_KDA_DENSE_SCRATCH_BYTES = 18 << 30
_AUTO_KDA_SEGMENT = object()


def _kda_chunk_segment_tokens(num_heads, head_dim):
    """Bound the dense FLA temporaries and keep cuts on its chunk grid."""
    bytes_per_token = 12 * num_heads * head_dim * 2
    tokens = min(KDA_PREFILL_SEGMENT_TOKENS, _KDA_DENSE_SCRATCH_BYTES // bytes_per_token)
    # Keep both T and NT (64-token chunks) divisible by 16 for prewarm.
    alignment = 16 * _KDA_CHUNK_SIZE
    if tokens < alignment:
        raise ValueError("KDA workspace cannot fit one aligned segment")
    return tokens // alignment * alignment


@lru_cache(maxsize=1)
def _get_strided_gated_rmsnorm_kernel():
    """Import Triton only when the serving or prewarm path runs on CUDA."""
    import triton
    import triton.language as tl

    @triton.jit
    def _strided_gated_rmsnorm_kernel(
        o, z, weight, out, stride_z_t, eps,
        H: tl.constexpr, D: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        # Adjacent programs read adjacent heads of a token. Flattening the
        # grid also avoids the CUDA grid-y limit at 65536 tokens. The slab
        # exceeds 2**31 elements at full prefill width.
        pid = tl.program_id(0)
        blocks = (H + BLOCK_H - 1) // BLOCK_H
        t = (pid // blocks).to(tl.int64)
        heads = (pid % blocks) * BLOCK_H + tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        offsets = heads[:, None] * D + d[None, :]
        dense = t * (H * D) + offsets
        valid = (heads[:, None] < H) & (d[None, :] < D)
        x = tl.load(o + dense, mask=valid, other=0.0).to(tl.float32)
        g = tl.load(z + t * stride_z_t + offsets, mask=valid, other=0.0).to(tl.float32)
        w = tl.load(weight + d, mask=d < D, other=0.0).to(tl.float32)
        inv = 1.0 / tl.sqrt(tl.sum(x * x, axis=1) / D + eps)
        y = (x * inv[:, None]) * w[None, :] * tl.sigmoid(g)
        tl.store(out + dense, y.to(out.dtype.element_ty), mask=valid)

    return _strided_gated_rmsnorm_kernel


_STRIDED_GATED_RMSNORM_CUDA_FALLBACK_WARNED = False


def _warn_strided_gated_rmsnorm_cuda_fallback_once() -> None:
    global _STRIDED_GATED_RMSNORM_CUDA_FALLBACK_WARNED
    if _STRIDED_GATED_RMSNORM_CUDA_FALLBACK_WARNED:
        return
    _STRIDED_GATED_RMSNORM_CUDA_FALLBACK_WARNED = True
    logger.warning(
        "[K3] AOT batchgen_kernels.attention._C_strided_gated_rmsnorm unavailable "
        "on CUDA; using Triton _strided_gated_rmsnorm_kernel"
    )


def _strided_gated_rmsnorm(module, o, z, *, out):
    """Kimi's shared [D] gain follows RMSNorm and precedes sigmoid(z).

    Each program owns disjoint token-head rows, so the caller can reuse o.
    T only sizes the grid. Neither the gate nor the output needs packing.
    """
    tokens, heads, dim = o.shape
    norm = module.o_norm
    weight = norm.weight
    if (z.shape != o.shape or out.shape != o.shape or weight.shape != (dim,)
            or not o.is_contiguous() or not out.is_contiguous()
            or z.stride(-2) != dim or z.stride(-1) != 1 or weight.stride(0) != 1):
        raise ValueError("KDA gated RMSNorm requires [T,H,D] rows and a shared [D] gain")
    if (o.dtype != torch.bfloat16 or z.dtype != o.dtype or out.dtype != o.dtype
            or weight.dtype not in (torch.float32, torch.bfloat16)
            or any(x.device != o.device for x in (z, weight, out))):
        raise ValueError("KDA gated RMSNorm requires BF16 rows and a BF16 or FP32 gain on one device")
    if (getattr(norm, "activation", "sigmoid") != "sigmoid"
            or not getattr(norm, "norm_before_gate", True)
            or getattr(norm, "bias", None) is not None):
        raise ValueError("KDA requires bias-free RMSNorm followed by a sigmoid gate")
    if tokens:
        eps = float(_kda_o_norm_eps(module))
        try:
            from batchgen_kernels.attention.strided_gated_rmsnorm import (
                strided_gated_rmsnorm_cuda,
                supports_strided_gated_rmsnorm_cuda,
            )
        except ImportError as exc:
            logger.warning("CUDA strided_gated_rmsnorm kernel unavailable: %s", exc)
            supports_strided_gated_rmsnorm_cuda = None
            strided_gated_rmsnorm_cuda = None
        if (
            supports_strided_gated_rmsnorm_cuda is not None
            and supports_strided_gated_rmsnorm_cuda(o, z, weight, out)
        ):
            return strided_gated_rmsnorm_cuda(o, z, weight, out, eps)
        if torch.cuda.is_available() and o.is_cuda:
            _warn_strided_gated_rmsnorm_cuda_fallback_once()
        block_h = 4
        grid = (tokens * ((heads + block_h - 1) // block_h),)
        _get_strided_gated_rmsnorm_kernel()[grid](
            o, z, weight, out, z.stride(0), eps,
            H=heads, D=dim, BLOCK_H=block_h, BLOCK_D=1 << (dim - 1).bit_length(),
            num_warps=4,
        )
    return out


def _kda_segment_plan(cu_list, segment_tokens):
    """Plan a segmented sweep over a packed (varlen) token range.

    Args:
        cu_list: cu_seqlens as a Python list of ints, ``cu_list[-1] == total``.
        segment_tokens: target segment size; must be a multiple of
            ``_KDA_CHUNK_SIZE``.

    Returns:
        List of ``(start, end, seq_lo, seq_hi, bounds)``: ``[start, end)`` is
        the packed token range of the segment, sequences ``seq_lo:seq_hi``
        overlap it, and ``bounds`` is the segment-relative cu_seqlens for those
        sequences (``bounds[0] == 0``, ``bounds[-1] == end - start``).

    Every cut is either a sequence boundary or ``k * _KDA_CHUNK_SIZE`` tokens
    from the start of the sequence it falls in.  That is what makes the sweep
    EXACT: each sequence's chunk grid inside a segment is the restriction of
    the grid the unsegmented call would have used, so chunk-local work
    (gate cumsum, WY transform, intra-chunk attention) is unchanged and only
    the inter-chunk recurrent state crosses the boundary — in fp32, through the
    state pool.
    """
    if segment_tokens <= 0 or segment_tokens % _KDA_CHUNK_SIZE:
        raise ValueError(
            "segment_tokens ({}) must be a positive multiple of the chunk_kda "
            "chunk size ({})".format(segment_tokens, _KDA_CHUNK_SIZE)
        )
    # Reject zero-length sequences ANYWHERE, not just at the ends. A segment is
    # identified by its token range, so a sequence with no tokens is invisible
    # to the sweep and its state slot would silently never be written. Checking
    # the input is the only check that catches an INTERIOR one; the coverage
    # assertion below cannot, because the segments around it still tile the
    # token axis perfectly.
    if len(cu_list) < 2 or cu_list[0] != 0 or any(
            b <= a for a, b in zip(cu_list, cu_list[1:])):
        raise ValueError(
            "cu_seqlens must start at 0 and be strictly increasing; got {}. A "
            "zero-length sequence would be dropped from the segmented sweep "
            "(and the conv1d kernel cannot handle one either)".format(cu_list)
        )
    total = cu_list[-1]
    plan = []
    start, cut_seq, lo = 0, 0, 0
    while start < total:
        end = start + segment_tokens
        if end >= total:
            end = total
        else:
            # Snap the cut back to a chunk boundary of the sequence it lands
            # in. `start` is itself such a boundary and segment_tokens is a
            # multiple of _KDA_CHUNK_SIZE, so end > start always holds.
            while cu_list[cut_seq + 1] <= end:
                cut_seq += 1
            seq_start = cu_list[cut_seq]
            n_chunks = (end - seq_start) // _KDA_CHUNK_SIZE
            end = seq_start + n_chunks * _KDA_CHUNK_SIZE
        while cu_list[lo + 1] <= start:
            lo += 1
        hi = lo
        while cu_list[hi + 1] < end:
            hi += 1
        bounds = [min(max(c, start), end) - start for c in cu_list[lo:hi + 2]]
        plan.append((start, end, lo, hi + 1, bounds))
        start = end
    # Every sequence must be visited by at least one segment, or its recurrent
    # state slot is never written. This guards the planner loop itself (the
    # precondition above guards its input) — a sequence dropped here would
    # produce a plausible-looking output and a stale state.
    covered = set()
    for _, _, lo, hi, _ in plan:
        covered.update(range(lo, hi))
    if covered != set(range(len(cu_list) - 1)):
        raise ValueError(
            "segment plan misses sequences {} of {}; cu_seqlens={} "
            "segment_tokens={}".format(
                sorted(set(range(len(cu_list) - 1)) - covered),
                len(cu_list) - 1, cu_list, segment_tokens)
        )
    return plan


# One-entry cache of the segment plan for the current prefill microbatch.
# The worker builds ``prepack_cu_seqlens`` on the device once per microbatch
# and every KDA layer receives that same tensor object, so keying on identity
# is exact.  Without it each of the 69 KDA layers re-ran ``cu_seqlens.tolist()``
# (a device sync) and built one small device tensor per segment from host
# memory (a pageable copy that drains the stream): 128 stalls per layer at
# exact 64K, measured as ~100 ms/layer of idle inside the chunk sweep.
_KDA_SEGMENT_PLAN_CACHE = {}


@lru_cache(maxsize=1)
def _kda_long_bounds(cu_seqlens):
    # As with the segment plan, each packed batch owns immutable bounds.
    # Reuse the cast across layers: FLA caches its variable-length chunk
    # indices by tensor identity. A fresh cast would rebuild them 69 times.
    return cu_seqlens.to(torch.long)


def _kda_cached_segment_plan(cu_seqlens, segment_tokens, dtype=torch.long):
    """Return ``[(start, end, seq_lo, seq_hi, bounds_tensor)]`` for this batch."""
    entry = _KDA_SEGMENT_PLAN_CACHE.get("entry")
    if (
        entry is not None
        and entry["cu_seqlens"] is cu_seqlens
        and entry["segment_tokens"] == segment_tokens
        and entry["dtype"] == dtype
    ):
        return entry["plan"]
    plan = [
        (
            start, end, lo, hi,
            torch.tensor(bounds, dtype=dtype, device=cu_seqlens.device),
        )
        for start, end, lo, hi, bounds in _kda_segment_plan(
            cu_seqlens.tolist(), segment_tokens
        )
    ]
    _KDA_SEGMENT_PLAN_CACHE["entry"] = {
        "cu_seqlens": cu_seqlens,
        "segment_tokens": segment_tokens,
        "dtype": dtype,
        "plan": plan,
    }
    return plan


def _kda_chunk_segments(chunk_kda_fn, q, k, v, f, beta, cu_seqlens, slot_ids,
                        recurrent_pool, kernel_kwargs, segment_tokens, recurrent_layout="kv",
                        pending_f=None):
    """Carry FP32 state across cuts in pool layout. FLA uses KV, FlashInfer VK."""
    flashinfer = kernel_kwargs.get("backend") == "cute-dsl-persistent"
    native_layout = "vk" if flashinfer else "kv"
    if recurrent_layout not in ("kv", "vk"):
        raise ValueError(f"Unknown KDA recurrent_layout {recurrent_layout!r}")

    def boundary_state(tensor):
        if recurrent_layout != native_layout:
            return tensor.transpose(-1, -2).contiguous()
        return tensor

    if recurrent_pool.dtype != torch.float32:
        raise ValueError("KDA recurrent state must be FP32")
    slots = slot_ids.long()
    total = q.shape[1]

    def run_chunk(q_in, k_in, v_in, f_in, beta_in, active_slots, bounds):
        state = boundary_state(recurrent_pool.index_select(0, active_slots))
        if pending_f is not None:
            pending_f.close()  # Only the first call has an outstanding projection.
        result, recurrent_out = chunk_kda_fn(
            q=q_in, k=k_in, v=v_in, g=f_in, beta=beta_in,
            initial_state=state, cu_seqlens=bounds,
            **kernel_kwargs,
        )
        # A sequence straddling a cut resumes from this partial state.
        recurrent_pool.index_copy_(0, active_slots, boundary_state(recurrent_out))
        return result

    if segment_tokens is None or total <= segment_tokens:
        # Match single-sequence segments below without building varlen indices.
        bounds = None
        if cu_seqlens is not None and cu_seqlens.numel() != 2:
            bounds = cu_seqlens.int() if flashinfer else _kda_long_bounds(cu_seqlens)
        return run_chunk(q, k, v, f, beta, slots, bounds)

    o = torch.empty(q.shape[0], total, v.shape[2], v.shape[3],
                    dtype=v.dtype, device=v.device)
    for start, end, lo, hi, bounds in _kda_cached_segment_plan(
            cu_seqlens, segment_tokens, torch.int32 if flashinfer else torch.long):
        # A segment inside one sequence is a plain batch-1 call: fla's varlen
        # entry prepares chunk indices from ``cu_seqlens`` on every call whose
        # bounds tensor misses its cache (1.6 ms vs 0.75 ms per 4,096-token
        # segment on H200, 128 segments per layer at exact 64K), while the
        # batched kernel is bit-identical for a single sequence.
        o[:, start:end] = run_chunk(
            q[:, start:end], k[:, start:end], v[:, start:end],
            f[:, start:end], beta[:, start:end],
            slots[lo:hi], None if hi - lo == 1 else bounds,
        )
    return o


def _kda_prefill_qkv(q, k, v, conv_weights, state, cu_seqlens, slot_ids, has_initial_state):
    """One token-major launch for the width-four CUDA convolution."""
    pools = (state.conv_q, state.conv_k, state.conv_v)
    if q.is_cuda and conv_weights[0][0].shape[-1] == 4:
        from .kda_conv_triton import kda_qkv_conv1d_triton

        return kda_qkv_conv1d_triton(
            q, k, v, conv_weights, pools, cu_seqlens, slot_ids, has_initial_state,
        )
    return tuple(
        _kda_prefill_conv(x, w, b, pool, cu_seqlens, slot_ids, has_initial_state)
        for x, (w, b), pool in zip((q, k, v), conv_weights, pools)
    )


def _kda_prefill_conv(x, weight, bias, conv_pool, cu_seqlens, slot_ids,
                      has_initial_state):
    """Native channel-major convolution for other filter widths."""
    from batchgen_kernels.conv1d import causal_conv1d_fwd

    return causal_conv1d_fwd(
        x, weight, bias=bias,
        conv_states=conv_pool, query_start_loc=cu_seqlens,
        cache_indices=slot_ids, has_initial_state=has_initial_state,
        # CUDA can only transpose back into dense inputs. For slab views
        # let FLA pack each segment of the channel-major result instead.
        overwrite_x=x.is_contiguous(),
    )


def _persistent_kda(kernel, *, q, k, v, g, beta, initial_state, A_log, dt_bias, **kwargs):
    """FlashInfer 0.7.3 requires heads divisible by eight and at least two tokens."""
    _, tokens, heads, dim = q.shape
    extra = -heads % 8
    if extra:
        # TP8 has 12 independent heads. Discard the four dummy heads on return.
        q, k, v, g = (F.pad(x, (0, 0, 0, extra)) for x in (q, k, v, g))
        beta = F.pad(beta, (0, extra))
        initial_state = F.pad(initial_state, (0, 0, 0, 0, 0, extra))
        A_log = F.pad(A_log, (0, extra))
        dt_bias = F.pad(dt_bias.reshape(-1), (0, extra * dim))
    if tokens == 1:
        # Prepend an identity step. Zero K gives no update and a -inf gate
        # logit gives log-decay zero for the bounded sigmoid gate.
        pad = (0, 0, 0, 0, 1, 0)
        q, k, v = (F.pad(x, pad) for x in (q, k, v))
        g = F.pad(g, pad, value=-torch.inf)
        beta = F.pad(beta, (0, 0, 1, 0))
    out, state = kernel(q=q, k=k, v=v, g=g, beta=beta, initial_state=initial_state,
                        A_log=A_log, dt_bias=dt_bias, **kwargs)
    if extra or tokens == 1:
        out = out[:, -tokens:, :heads].contiguous()
        state = state[:, :heads]
    return out, state


@lru_cache(maxsize=None)
def _flashinfer_kda_prefill_backend(device):
    """Resolve the optional persistent kernel once per CUDA device."""
    if device is None or device.type != "cuda":
        return None
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        return None
    try:
        from flashinfer.cute_dsl.availability import is_cute_dsl_available
        from flashinfer.kda import recurrent_kda
    except ImportError as exc:
        logger.warning("flashinfer recurrent_kda backend unavailable: %s", exc)
        return None
    if callable(recurrent_kda) and is_cute_dsl_available():
        from functools import partial

        return partial(_persistent_kda, recurrent_kda)
    return None


def _kda_kernel_kwargs(self, *, flashinfer=False):
    """Both backends consume raw BF16 logits and fuse the sigmoid."""
    options = (
        dict(backend="cute-dsl-persistent", beta_is_logit=True)
        if flashinfer else dict(use_beta_sigmoid_in_kernel=True)
    )
    return dict(
        A_log=self.A_log, dt_bias=self.dt_bias,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        lower_bound=self.gate_lower_bound,
        output_final_state=True,
        **options,
    )


def _kda_prefill_levels(self, chunk_kda_fn, kda_state, pool_levels, q, k, v, f,
                        beta, conv_weights, kernel_kwargs, segment_tokens, pending_f=None):
    """Run one KDA layer over a prefill-prefix-pool chunk, level by level.

    A full-attention layer serves the whole chunk in one call because it writes
    every row's KV before attending; a recurrent layer cannot, since a row that
    continues a pooled segment must start from the state that segment ended
    with. The chunk's rows are grouped by level (``prefix_reuse/levels.py``) and
    each level runs as one packed call, preceded by the FORK: the parent's
    recurrent row and its three conv rows are copied into the child's slot, in
    THIS layer's pools only. The parent's own slot is never written, so the
    later levels of this chunk and the later chunks of the wave still read it.

    Exact for the reason the segmented sweep is: a segment ends on a page
    multiple and the page is ``_KDA_CHUNK_SIZE``, so a child resumes on the
    chunk grid the unsegmented call would have used, with the fp32 recurrent
    state and the raw conv rows crossing the cut unchanged.

    ``chunk_kda_fn`` is passed in for the same reason ``_kda_chunk_segments``
    takes it: fla is CUDA-only (tests/unit/test_k3_kda_pool_levels.py).
    """
    from einops import rearrange

    num_heads, head_dim = self.num_heads, self.head_dim
    if not pool_levels:
        raise ValueError("KDA pool prefill needs at least one level")
    o = None
    if len(pool_levels) > 1:
        o = v.new_empty((1, q.shape[0], num_heads, head_dim))
    for level in pool_levels:
        if level.fork_children is not None:
            for pool in (kda_state.recurrent_pool, kda_state.conv_q,
                         kda_state.conv_k, kda_state.conv_v):
                pool.index_copy_(
                    0, level.fork_children,
                    pool.index_select(0, level.fork_parents),
                )
        lo, hi = level.token_start, level.token_end
        q_l, k_l, v_l = _kda_prefill_qkv(
            q[lo:hi], k[lo:hi], v[lo:hi], conv_weights, kda_state,
            level.bounds, level.slots, level.has_initial_state,
        )
        level_out = _kda_chunk_segments(
            chunk_kda_fn,
            rearrange(q_l, "l (h d) -> 1 l h d", h=num_heads),
            rearrange(k_l, "l (h d) -> 1 l h d", h=num_heads),
            rearrange(v_l, "l (h d) -> 1 l h d", h=num_heads),
            f[lo:hi].unsqueeze(0), beta[lo:hi].unsqueeze(0),
            level.bounds, level.slots, kda_state.recurrent_pool,
            kernel_kwargs, segment_tokens,
            recurrent_layout=getattr(kda_state, "recurrent_layout", "kv"),
            pending_f=pending_f,
        )
        if o is None:
            return level_out
        o[:, lo:hi] = level_out
        del q_l, k_l, v_l, level_out
    return o


def kda_prefill_serving(self, hidden_states_2d, cu_seqlens, slot_ids,
                        has_initial_state, kda_state,
                        segment_tokens=_AUTO_KDA_SEGMENT,
                        pool_levels=None, *, reduce_output=True):
    """KDA prefill for PREPACKED (varlen) sequences.

    Args:
        hidden_states_2d: (total_tokens, hidden) — densely packed varlen tokens.
        cu_seqlens: (num_sequences + 1,) int32 cumulative lengths.
        slot_ids: (num_sequences,) int32 KDA state-pool slot per sequence.
        has_initial_state: (num_sequences,) bool or None.
        kda_state: KDALayerState (conv/recurrent pools; mutated in place).
        segment_tokens: defaults to the local-head budget. None or a value
            >= total_tokens reproduces the single-call path exactly.
        pool_levels: the chunk's levels while a prefill prefix pool wave is
            running (``prefix_reuse/levels.state_levels``); None is the plain
            packed prefill, where no row continues a pooled segment.
        reduce_output: False returns this rank's row-parallel ``o_proj``
            partial without the attention-TP collective. Only the startup
            Triton prewarm passes it, because its rank-partitioned phase must
            not enter a collective the other ranks are not running.

    Returns:
        (total_tokens, hidden) attention output.

    The projections, the convs and the output projection run over the WHOLE
    packed range. Only chunk_kda is segmented (``_kda_segment_plan``).
    The gated output norm reads the projection slab in one launch.
      - Re-running an nn.Linear at a smaller M changes the cuBLAS kernel choice
        and therefore the result by ~3e-7, which this model amplifies without
        bound (see tests/gpu/test_kimi_k3_kda_fla_parity.py, test_F docstrings).
        Keep the token dimension fixed for every projection.
      - Convs need the raw three-row halo across cuts. They read the full
        projection views and return dense tensors for the segmented sweep.
    With ``pool_levels`` the projections still run over the whole range — the
    GEMM rule above is absolute — while the convs and the chunk sweep run once
    per level (``_kda_prefill_levels``), which is a reordering of the same
    per-sequence work, not a reshaping of it.
    """
    from einops import rearrange
    chunk_kda = _flashinfer_kda_prefill_backend(hidden_states_2d.device)
    flashinfer = chunk_kda is not None
    if not flashinfer:
        from fla.ops.kda import chunk_kda

    if segment_tokens is _AUTO_KDA_SEGMENT:
        segment_tokens = _kda_chunk_segment_tokens(self.num_heads, self.head_dim)
    total = hidden_states_2d.shape[0]
    num_heads, head_dim = self.num_heads, self.head_dim

    profiler, span = _begin_streamed_sp8_profile(self)
    # _kda_chunk_segments closes the context before its first use of f and beta.
    # Exiting the stack also joins on errors before the convolution finishes.
    with ExitStack() as overlap:
        pending_f = (
            overlap
            if _should_overlap_kda_prefill_gates(hidden_states_2d)
            else None
        )
        q, k, v, f, beta, z = _kda_project(
            self, hidden_states_2d, pending_f=pending_f
        )
        _end_streamed_sp8_profile(profiler, "kda_project", span)
        span = profiler.begin_profile_span() if profiler is not None else None

        # conv (silu) with final-state write into the pools at slot_ids.
        conv_weights = tuple(
            _conv_weights(conv, q.dtype) for conv in (self.q_conv1d, self.k_conv1d, self.v_conv1d)
        )
        kernel_kwargs = _kda_kernel_kwargs(self, flashinfer=flashinfer)
        if pool_levels is not None:
            # The convs and the chunk sweep interleave per level, so they share one
            # span instead of reporting a conv phase this path does not have.
            o = _kda_prefill_levels(
                self, chunk_kda, kda_state, pool_levels, q, k, v, f, beta,
                conv_weights, kernel_kwargs, segment_tokens, pending_f=pending_f,
            )
            _end_streamed_sp8_profile(profiler, "kda_chunk", span)
        else:
            q, k, v = _kda_prefill_qkv(
                q, k, v, conv_weights, kda_state, cu_seqlens, slot_ids, has_initial_state,
            )
            _end_streamed_sp8_profile(profiler, "kda_conv", span)
            span = profiler.begin_profile_span() if profiler is not None else None

            q = rearrange(q, "l (h d) -> 1 l h d", h=num_heads)
            k = rearrange(k, "l (h d) -> 1 l h d", h=num_heads)
            v = rearrange(v, "l (h d) -> 1 l h d", h=num_heads)
            f = f.unsqueeze(0)        # (1, total, H, K)
            beta = beta.unsqueeze(0)  # (1, total, H)

            o = _kda_chunk_segments(
                chunk_kda, q, k, v, f, beta, cu_seqlens, slot_ids,
                kda_state.recurrent_pool, kernel_kwargs, segment_tokens,
                recurrent_layout=getattr(kda_state, "recurrent_layout", "kv"),
                pending_f=pending_f,
            )
            _end_streamed_sp8_profile(profiler, "kda_chunk", span)
    span = profiler.begin_profile_span() if profiler is not None else None

    del q, k, v, f, beta
    o = o.view(total, num_heads, head_dim)
    _strided_gated_rmsnorm(self, o, z, out=o)
    del z  # Release the shared projection slab before the output GEMM.
    # All projections from ``hidden_states_2d`` have completed, so its storage
    # is dead until this attention result is returned. Reuse that exact
    # (total, hidden) allocation for the row-parallel output projection. At
    # exact 64K K3 this avoids a late 896 MiB allocation while preserving the
    # same bias-free GEMM (verified bit-identical at the production shape).
    o = _linear_no_bias_into(
        self.o_proj,
        o.reshape(total, num_heads * head_dim),
        hidden_states_2d,
    )
    _end_streamed_sp8_profile(profiler, "kda_output", span)
    if not reduce_output:
        return o
    # M2a head-parallel KDA: sum the row-parallel o_proj shards. Streamed-SP8
    # retains only this rank's token rows; every other phase all-reduces.
    return _reduce_mla_tp_output(self, o)


def kda_decode_serving(self, hidden_states, kda_state, *, cu_seqlens=None,
                       reduce_output=True, output_buffer=None):
    """KDA single-token decode over pooled state.

    Args:
        hidden_states: (bsz, 1, hidden)
        kda_state: layer state (cur_decode_slots must be set by the wrapper).
        reduce_output: False skips the attention-TP collective; see
            ``kda_prefill_serving``. Only the startup Triton prewarm passes it.

    Returns:
        (bsz, 1, hidden) attention output.
    """
    bsz = hidden_states.shape[0]
    device = hidden_states.device
    num_heads, head_dim = self.num_heads, self.head_dim

    hidden_2d = hidden_states.squeeze(1)
    q, k, v, f, beta, z, mixed_qkv = _kda_project(
        self, hidden_2d, decode=True, return_mixed_qkv=True
    )

    slot_ids = kda_state.cur_decode_slots  # (bsz,) int32

    fused_output = _kda_fused_decode(
        self, mixed_qkv, f, beta, z, kda_state, slot_ids, output_buffer
    )
    if fused_output is not None:
        o = _decode_output_projection(
            self, fused_output, self.o_proj, _reduce_mla_tp_output, reduce_output=reduce_output,
        )
        return o.unsqueeze(1)

    # Established correctness fallback for Kimi-Linear-48B, old wheels, and
    # any K3 tensor layout outside the AOT kernel's covered contract.
    from fla.ops.kda.fused_recurrent import fused_recurrent_kda_fwd

    from batchgen_kernels.conv1d import causal_conv1d_update

    qw, qb = _conv_weights(self.q_conv1d, q.dtype)
    q = causal_conv1d_update(
        q, kda_state.conv_q, qw, bias=qb,
        conv_state_indices=slot_ids,
    )
    kw, kb = _conv_weights(self.k_conv1d, k.dtype)
    k = causal_conv1d_update(
        k, kda_state.conv_k, kw, bias=kb,
        conv_state_indices=slot_ids,
    )
    vw, vb = _conv_weights(self.v_conv1d, v.dtype)
    v = causal_conv1d_update(
        v, kda_state.conv_v, vw, bias=vb,
        conv_state_indices=slot_ids,
    )

    q = q.view(1, bsz, num_heads, head_dim)
    k = k.view(1, bsz, num_heads, head_dim)
    v = v.view(1, bsz, num_heads, head_dim)
    f = f.view(1, bsz, num_heads, head_dim)
    beta = beta.view(1, bsz, num_heads)
    if cu_seqlens is None:
        cu = torch.arange(bsz + 1, dtype=torch.long, device=device)
    else:
        cu = cu_seqlens

    o = torch.empty(1, bsz, num_heads, head_dim, dtype=v.dtype, device=device)
    fused_recurrent_kda_fwd(
        q=q, k=k, v=v, g=f, beta=beta,
        A_log=self.A_log, dt_bias=self.dt_bias,
        initial_state=kda_state.recurrent_pool,
        output_final_state=True,
        inplace_final_state=True,
        cu_seqlens=cu,
        ssm_state_indices=slot_ids,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        lower_bound=self.gate_lower_bound,
        out=o,
    )

    o = self.o_norm(o.reshape(bsz, num_heads, head_dim), z)
    o = _decode_output_projection(
        self, o.reshape(bsz, num_heads * head_dim), self.o_proj,
        _reduce_mla_tp_output, reduce_output=reduce_output,
    )
    return o.unsqueeze(1)


# ============================================================================
#  MoE (EP)
# ============================================================================


def _grouped_moe_bf16(x, w13, w2, weights, ids):
    """Reference grouped BF16 MoE over the local EP shard (Phase 0; correct,
    O(num_local_experts) loop — replaced by a fused kernel in Phase 1).

    Args:
        x: (T, H) tokens.
        w13: (E_local, 2I, H) stacked gate+up weights.
        w2: (E_local, H, I) down weights.
        weights: (T, top_k) routing weights (already scaled), zeroed for
            non-local experts.
        ids: (T, top_k) local expert index (clamped to [0, E_local)).

    Returns:
        (T, H) summed local-expert contribution.
    """
    T, H = x.shape
    E = w13.shape[0]
    out = torch.zeros_like(x)
    for e in range(E):
        mask = ids == e                     # (T, top_k)
        tok_sel = mask.any(dim=1)
        if not bool(tok_sel.any()):
            continue
        tok_idx = tok_sel.nonzero(as_tuple=False).squeeze(-1)
        xe = x.index_select(0, tok_idx)     # (n, H)
        h = xe @ w13[e].t()                 # (n, 2I)
        gate, up = h.chunk(2, dim=-1)
        h = F.silu(gate) * up
        ye = h @ w2[e].t()                  # (n, H)
        w = (weights * mask).sum(dim=1).index_select(0, tok_idx).unsqueeze(-1)
        out.index_add_(0, tok_idx, ye * w.to(ye.dtype))
    return out


def _require_k3_latent_moe(self):
    """A ``kimi_k3`` config MUST reach the LatentMoE path — or die here.

    ``KimiSparseMoeBlock.use_latent_moe`` is derived from
    ``config.routed_expert_hidden_size``, which K3 declares under
    ``text_config`` (3584). A config that says ``model_type == 'kimi_k3'`` but
    arrives WITHOUT that key — a truncated dict, a hand-built config, a
    ``routed_expert_hidden_size`` that got filtered out by
    ``from_hf_dict``'s unknown-key filter — builds hidden-space experts and
    runs the 7168 hidden straight into 3584-wide latent weights. Same class of
    silent-default bug as the 896 -> 256 expert undercount
    (``config.require_num_routed_experts``), so it fails loudly instead.

    SCOPE, precisely: the only trigger is ``model_type == 'kimi_k3'``. A config
    that never went through ``KimiLinearConfig.from_hf_dict`` at all is NOT
    caught here — ``from_hf_dict`` is what stamps ``'kimi_k3'`` (config.py
    :169-170); without it the field holds the dataclass default
    ``'kimi_linear'`` and this guard returns silently. That case is covered
    elsewhere, loudly: ``Parallel_Strategy_Manager._is_k3`` keys off the same
    attribute, so a K3 with a stripped ``model_type`` fails the skeleton lookup
    first with all 1026 skeleton params missing.
    """
    cfg = getattr(self, "config", None)
    if not is_k3_model_type(getattr(cfg, "model_type", None)):
        return                      # 48B (and every other model): no LatentMoE
    if not getattr(self, "use_latent_moe", False):
        raise RuntimeError(
            "Kimi-K3 MoE reached the hidden-space (non-latent) branch: "
            "config.routed_expert_hidden_size is None. K3's routed experts "
            "live in a LATENT space (w1/w3: 3584->3072, w2: 3072->3584) fed "
            "by routed_expert_down_proj (7168->3584); running them on the "
            "7168 hidden is wrong math. Load the real config.json so "
            "text_config.routed_expert_hidden_size=3584 is parsed."
        )
    if not getattr(self, "latent_moe_use_norm", False):
        raise RuntimeError(
            "Kimi-K3 MoE has latent_moe_use_norm=False, but the checkpoint "
            "ships block_sparse_moe.routed_expert_norm on every MoE layer "
            "(k3/tensor_map.py:326-330). Skipping that norm silently changes "
            "the routed_expert_up_proj input scale."
        )


def _reduce_fused_moe_tp_output(module, output, group):
    """Sum the fused routed/shared partials across the decode TP group."""
    reduce = getattr(module, "_decode_tp_all_reduce", None)
    if reduce is not None:
        return reduce(output)

    torch.distributed.all_reduce(output, group=group)
    return output


def _merge_resident_prefill_shared(routed, shared):
    """Add the shared path without allocating a second full hidden output."""
    routed.add_(shared)
    return routed


def moe_forward_resident_ep_decode(self, hidden_states, resident):
    """KimiSparseMoeBlock DECODE forward — resident EP-8 + fused BF16 MoE.

    The routed-expert math (pad -> all_gather -> router on global tokens ->
    fused_moe_bf16 on the local shard -> all_reduce -> local slice) lives in
    the ResidentEPMoELayer seam; this function only adds the DP-local shared
    expert. Empty ranks (0 rows) MUST still reach resident.forward — the
    collectives run on every rank, every decode step (worker :9746 no-skip
    invariant); only the returned local slice is empty.

    HIDDEN-SPACE ONLY: the resident shard stacks w1/w2/w3 and routes in the
    hidden space, so a LatentMoE config has no representation here.
    """
    if getattr(self, "use_latent_moe", False):
        # M3.1a (A13): MXFP4 LatentMoE resident decode. The resident layer runs
        # the full latent expert path (routed_expert_down_proj once/token ->
        # grouped MXFP4 S1(SiTU)+S3 on the resident shard -> fp32 top-k combine
        # -> routed_expert_norm -> routed_expert_up_proj); THIS seam only adds
        # the DP-local shared expert, exactly like the BF16 branch below. A
        # latent config MUST have built ResidentEPMXFP4MoELayer (PSM
        # is_mxfp4_quantized branch); the BF16 stacked shard has no latent seam
        # and is refused here rather than silently run in the wrong space.
        from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
            ResidentEPMXFP4MoELayer,
        )

        if not isinstance(resident, ResidentEPMXFP4MoELayer):
            raise RuntimeError(
                "LatentMoE decode reached moe_forward_resident_ep_decode with a "
                f"non-MXFP4 resident ({type(resident).__name__}): the BF16 "
                "stacked shard (fused_moe_bf16_resident) has no "
                "routed_expert_down/norm/up latent seam. A K3 latent config must "
                "build ResidentEPMXFP4MoELayer via the PSM is_mxfp4_quantized "
                "branch."
            )
        # M3.1b (A13/A16): the EP all_gather/all_reduce now live INSIDE
        # resident.forward. Under TP-G decode the G ranks of a group hold the
        # SAME rows (replicated attention) but the resident layer is a DP
        # contract, so — exactly like the BF16 branch below — scatter the
        # group's rows into G distinct DP slices, route each through the
        # UNCHANGED latent forward, then gather back to the full group batch.
        identity = hidden_states
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_dim)
        G = int(getattr(self, "attn_tp_size", 1))
        if G > 1 and getattr(resident, "latent_tp_size", 1) > 1:
            # The resident returns [B_grp, H/G] output columns. Shared
            # partials are reduced separately before adding the gathered output.
            from .moe_tp_reshard import all_gather_columns, scatter_rows

            x_local = scatter_rows(x, G, self.attn_tp_rank)
            local_columns = resident.forward(x_local, self.gate, x_group=x)
            shared = getattr(self, "shared_experts", None)
            shared_out = None
            if shared is not None:
                shared_out = _reduce_fused_moe_tp_output(
                    self, shared._ffn(identity.reshape(-1, self.hidden_dim)), self.attn_tp_group
                )
            total = all_gather_columns(local_columns, G, self.attn_tp_group)
            if shared_out is not None:
                total.add_(shared_out)
            return total.reshape(orig_shape)
        if G > 1:
            from .moe_tp_reshard import all_gather_rows, scatter_rows

            B_grp = x.shape[0]
            x_local = scatter_rows(x, G, self.attn_tp_rank)
            routed_local = resident.forward(x_local, self.gate)
            routed = all_gather_rows(
                routed_local, B_grp, G, self.attn_tp_rank, self.attn_tp_group
            )
        else:
            routed = resident.forward(x, self.gate)
        out = routed.reshape(orig_shape)
        if getattr(self, "shared_experts", None) is not None:
            shared = self.shared_experts(identity)
            if getattr(self, "_resident_ep_prefill_enabled", False):
                out = _merge_resident_prefill_shared(out, shared)
            else:
                out = out + shared
        return out

    identity = hidden_states
    orig_shape = hidden_states.shape
    x = hidden_states.reshape(-1, self.hidden_dim)

    # M2b: under DP-(world/G) x TP-G decode the G ranks of a group hold the SAME
    # rows (replicated attention), but ResidentEPMoELayer is a DP-32 contract.
    # Scatter the group's rows into G distinct slices (DP-32 restored), route
    # each slice through the UNCHANGED resident forward, then gather back to the
    # full group batch (attention downstream needs all rows on every rank). An
    # empty rank (B_grp<G) still runs resident.forward + the gather (lockstep).
    G = int(getattr(self, "attn_tp_size", 1))
    if G > 1:
        from .moe_tp_reshard import all_gather_rows, scatter_rows

        B_grp = x.shape[0]
        x_local = scatter_rows(x, G, self.attn_tp_rank)
        routed_local = resident.forward(x_local, self.gate)
        routed = all_gather_rows(
            routed_local, B_grp, G, self.attn_tp_rank, self.attn_tp_group
        )
    else:
        routed = resident.forward(x, self.gate)

    out = routed.reshape(orig_shape)
    if getattr(self, "shared_experts", None) is not None:
        out = out + self.shared_experts(identity)
    return out


def moe_forward_serving(self, hidden_states):
    """KimiSparseMoeBlock serving forward.

    DECODE with a materialized resident shard (decode_moe_mode="resident_ep",
    injected by the PSM at configure_decoding) dispatches to
    moe_forward_resident_ep_decode — no streaming, one all_gather +
    all_reduce per layer. Everything below serves PREFILL (and the
    decode_moe_mode="streamed" fallback): pure DP with streamed experts.

    Each rank independently processes its own tokens; the routed experts are
    host-offloaded and streamed to GPU per layer by the copy engine. After
    routing, the experts with no routed tokens are declared idle
    (``skip_idle_streamed_experts``) so their slots are released or never
    copied; the experts with tokens then run in ascending index order
    (== weight-copy-task order). No cross-rank collectives.

    LatentMoE (K3, ``config.routed_expert_hidden_size``): the routed experts
    do NOT live in the hidden space. Op order, from the eager reference
    (kimi_k3/model.py::KimiSparseMoeBlock, bit-exact to the HF oracle):

        router(identity)                    # PRE-down 7168 hidden, fp32
        x = routed_expert_down_proj(x)      # 7168 -> 3584, ONCE per token,
                                            #   BEFORE dispatch
        y = sum_k w_k * expert_k(x)         # experts in the 3584 latent,
                                            #   combine in FP32
        y = routed_expert_norm(y)           # ONCE, post-combine, pre-up
        y = routed_expert_up_proj(y)        # 3584 -> 7168
        out = y + shared_experts(identity)  # shared expert in HIDDEN space

    Two ways to get the seam wrong, and they are NOT the same kind of wrong —
    stated separately because conflating them mis-sold the evidence once
    already:

      * norm per expert instead of once post-combine, or after up_proj instead
        of before: a DIFFERENT FUNCTION. MEASURED err_ratio 1.486e-01 and
        8.180e-01 against the eager reference. Numeric parity catches these.
      * down-proj per (token, expert) instead of once per token: the SAME
        function, 16x wasted FLOPs. ``routed_expert_down_proj`` is a bias-free
        ``nn.Linear``, so applying it to a duplicated row is idempotent —
        MEASURED err_ratio 0.000e+00 (bf16) / 2.259e-07 (fp32) with the
        duplication in place. Numeric parity CANNOT see this; it is pinned
        instead by the call-count hook test
        (``tests/gpu/test_kimi_linear_latent_moe_serving.py``, which asserts
        one down-proj call with T rows, not T*top_k).

    Requires (set by the PSM):
        self.experts   — ModuleList of KimiLinearExpertWrapper (streamed)
        self.gate      — router; returns (topk_idx, topk_weight[, ...])
        self.shared_experts — resident BF16 shared expert (or None)
        LatentMoE only: self.routed_expert_{down_proj,norm,up_proj}
    """
    _require_k3_latent_moe(self)

    resident = getattr(self, "_resident_ep_moe", None)
    resident_prefill = bool(
        getattr(self, "_resident_ep_prefill_enabled", False)
    )
    if resident is not None and (
        KimiLinearExpertWrapper.phase == "decode" or resident_prefill
    ):
        return moe_forward_resident_ep_decode(self, hidden_states, resident)

    streamed_sp8 = getattr(self, "_streamed_sp8_moe", None)
    if (
        streamed_sp8 is not None
        and getattr(self, "_streamed_sp8_prefill_enabled", False)
        and KimiLinearExpertWrapper.phase == "prefill"
    ):
        profiler = type(streamed_sp8)
        profile = profiler._prefill_profile_enabled
        moe_span = profiler.begin_profile_span() if profile else None
        orig_shape = hidden_states.shape
        x = hidden_states.reshape(-1, self.hidden_dim)
        G = int(getattr(self, "attn_tp_size", 1))
        if G == 1:
            # Each DP rank owns its rows. Only the routed experts exchange
            # activations, with one common stride for this entire pass.
            pad = getattr(self, "_streamed_sp8_local_rows_pad", None)
            if pad is None:
                raise RuntimeError("DP prefill requires EP local_rows_pad")
            shared = getattr(self, "shared_experts", None)
            if shared is None or getattr(shared, "_tp_size", 1) != 1:
                raise RuntimeError("DP prefill requires a full-width shared expert")
            routed = streamed_sp8.forward(
                x, self.gate, x.shape[0], local_rows_pad=pad, shared=shared
            )
            if profile:
                profiler.end_profile_span("moe_serving_total", moe_span)
            streamed_sp8.buffer.allow_cross_launch()
            return routed.reshape(orig_shape)
        if G < 1:
            raise ValueError("invalid streamed-SP8 attention group size")
        from .moe_tp_reshard import (
            all_gather_rows,
            all_gather_rows_add_,
            balanced_row_split,
            scatter_rows,
        )

        global_rows = getattr(self, "_streamed_sp8_global_rows", None)
        input_sharded = bool(
            getattr(self, "_streamed_sp8_sharded_carry", False)
            and global_rows is not None
        )
        num_rows = int(global_rows if input_sharded else x.shape[0])
        splits = balanced_row_split(num_rows, G)
        local_start, local_end = splits[self.attn_tp_rank]
        if input_sharded:
            if x.shape[0] != local_end - local_start:
                raise ValueError(
                    "streamed-SP8 MoE input has the wrong local row count"
                )
            x_local = x
        else:
            x_local = scatter_rows(x, G, self.attn_tp_rank)
        # The layer is expert-parallel inside the node, so it needs the node's
        # pre-split row count to pad this slice to the shared ntp stride its
        # node-local latent gather and reduce-scatter are laid out on.
        routed_local = streamed_sp8.forward(x_local, self.gate, num_rows)
        if getattr(self, "shared_experts", None) is not None:
            shared_span = profiler.begin_profile_span() if profile else None
            if input_sharded:
                # Shared-expert weights are row-parallel over their
                # intermediate dimension, so every TP rank still needs every
                # input row. Reassemble those rows, run the unchanged local
                # weight shard, then preserve the established BF16 all-reduce
                # before retaining this rank's row slice. Calling
                # ``forward_into`` on distinct local rows would all-reduce
                # unrelated tokens and is mathematically wrong. A direct
                # reduce-scatter was rejected by the world-8 parity gate: its
                # different NCCL reduction order exceeded the max-error budget.
                gather_span = (
                    profiler.begin_profile_span() if profile else None
                )
                shared_input = all_gather_rows(
                    x,
                    num_rows,
                    G,
                    self.attn_tp_rank,
                    self.attn_tp_group,
                )
                if profile:
                    profiler.end_profile_span(
                        "shared_input_gather", gather_span
                    )
                shared_partial = self.shared_experts._ffn_into(
                    shared_input, shared_input
                )
                reduce_span = (
                    profiler.begin_profile_span() if profile else None
                )
                import torch.distributed as dist

                dist.all_reduce(
                    shared_partial, group=self.attn_tp_group
                )
                shared_output = scatter_rows(
                    shared_partial, G, self.attn_tp_rank
                ).clone()
                del shared_partial
                if profile:
                    profiler.end_profile_span(
                        "shared_expert_reduce", reduce_span
                    )
            else:
                shared_output = self.shared_experts.forward_into(x, x)
            if profile:
                profiler.end_profile_span("shared_expert", shared_span)
        else:
            shared_output = x.zero_()
        if input_sharded:
            shared_output.add_(routed_local)
            out = shared_output.reshape(orig_shape)
            if profile:
                profiler.end_profile_span("moe_serving_total", moe_span)
            streamed_sp8.buffer.allow_cross_launch()
            return out

        routed_gather_span = (
            profiler.begin_profile_span() if profile else None
        )
        all_gather_rows_add_(
            x,
            routed_local,
            num_rows,
            G,
            self.attn_tp_rank,
            self.attn_tp_group,
        )
        if profile:
            profiler.end_profile_span(
                "routed_output_gather", routed_gather_span
            )
        out = x.reshape(orig_shape)
        # Every TP8 collective of this layer -- the node-local latent/routing
        # gathers, the FP32 reduce-scatter, the routed-output all-gather above
        # and the shared expert's row-parallel all-reduce -- has now been
        # issued. Only here may the parked prefetch thread launch the next
        # layer's cross-node broadcasts, so under NCCL_LAUNCH_ORDER_IMPLICIT=1
        # their payloads overlap the next layer's attention compute instead of
        # pushing the peers' wait into one of the collectives above (E1).
        if profile:
            profiler.end_profile_span("moe_serving_total", moe_span)
        streamed_sp8.buffer.allow_cross_launch()
        return out

    identity = hidden_states
    orig_shape = hidden_states.shape
    x = hidden_states.reshape(-1, self.hidden_dim)
    num_tokens = x.shape[0]
    device = x.device
    use_latent = bool(getattr(self, "use_latent_moe", False))

    # Routing reads the PRE-down-proj hidden (`identity`), never the latent.
    if num_tokens == 0:
        # Empty DP rank: KimiMoEGate dies on scores.view(0, -1). Build empty
        # routing instead so every streamed expert below is declared idle and
        # its slot released (first-smoke finding).
        topk_idx = x.new_empty((0, self.gate.top_k), dtype=torch.long)
        topk_weight = x.new_empty((0, self.gate.top_k))
    else:
        gate_out = self.gate(identity)
        topk_idx, topk_weight = gate_out[0], gate_out[1]
    K = topk_idx.shape[-1]

    if use_latent:
        # ONCE per token, before dispatch — a token routed to 16 experts is
        # projected once, not 16 times.
        x = self.routed_expert_down_proj(x)
    expert_dim = x.shape[-1]

    flat_expert_idx = topk_idx.reshape(-1)
    token_indices = torch.arange(num_tokens, device=device).repeat_interleave(K)

    results = torch.zeros(num_tokens, expert_dim, device=device,
                          dtype=torch.float32)

    # One host sync for every expert's count. Idle streamed experts release
    # their slots before any expert of this layer loads; only experts with
    # tokens run.
    num_experts = len(self.experts)
    token_counts = torch.bincount(flat_expert_idx, minlength=num_experts).tolist()
    skip_idle_streamed_experts(self.experts, range(num_experts), token_counts)

    for expert_idx, expert in enumerate(self.experts):
        if expert is None or token_counts[expert_idx] == 0:
            continue
        mask = flat_expert_idx == expert_idx
        sel = mask.nonzero(as_tuple=False).squeeze(-1)
        expert_token_idx = token_indices[sel]
        tokens_for_expert = x.index_select(0, expert_token_idx)
        expert_output = expert(tokens_for_expert)
        w = topk_weight.reshape(-1)[sel].unsqueeze(-1)
        results.index_add_(0, expert_token_idx,
                           expert_output.float() * w.float())

    # FP32 combine -> model dtype, exactly where the reference downcasts
    # (kimi_k3/model.py::_moe_combine's trailing `.type(new_x.dtype)`).
    y = results.to(identity.dtype)
    if use_latent:
        if self.latent_moe_use_norm:
            y = self.routed_expert_norm(y)
        y = self.routed_expert_up_proj(y)

    out = y.reshape(orig_shape)
    if getattr(self, "shared_experts", None) is not None:
        out = out + self.shared_experts(identity)
    return out
