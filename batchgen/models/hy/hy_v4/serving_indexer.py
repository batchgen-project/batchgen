"""HY4-A49B serving DSA indexer (page-split FP8 + MQA logits + fast_topk_2048).

Assumes full-layer indexer parameters (``wk``, ``k_norm.{weight,bias}``,
``wq_b``) have been permuted once at materialization via
``permute_indexer_tail_rope_to_front`` so that the leading 64 dims receive
interleaved RoPE (mathematically identical to HY4's tail-64 interleaved RoPE,
enabling zero-overhead reuse of ``fused_indexer_k_norm_rope_write_fp8`` and
``paged_mqa_score_and_topk`` with ``apply_hadamard=False``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .rotary import apply_rope_interleaved


def _is_sm120() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 12


def ensure_rotary_tables(rotary, max_pos: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Ensure contiguous FP32 ``[max_pos, rope_dim // 2]`` cos/sin tables exist on ``device``."""
    cos_cache = getattr(rotary, "_cos_cache", None)
    sin_cache = getattr(rotary, "_sin_cache", None)
    if (
        cos_cache is not None
        and sin_cache is not None
        and cos_cache.device == device
        and cos_cache.shape[0] >= max_pos
    ):
        return cos_cache, sin_cache
    positions = torch.arange(max_pos, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, rotary.inv_freq.to(device=device, dtype=torch.float32))
    cos_cache = freqs.cos().contiguous()
    sin_cache = freqs.sin().contiguous()
    rotary._cos_cache = cos_cache
    rotary._sin_cache = sin_cache
    return cos_cache, sin_cache


def batch_aux_slot_indices(
    current_batch: Sequence[int],
    aux_manager,
    device: torch.device,
) -> torch.Tensor:
    """Resolve auxiliary page-table slot indices in current batch order (int32)."""
    slot_map = aux_manager._gpu_page_table_manager.seq_id_to_slot
    return torch.tensor(
        [int(slot_map[int(s)]) for s in current_batch],
        dtype=torch.int32,
        device="cpu", pin_memory=device.type == "cuda",
    ).to(device, non_blocking=True)


def write_decode_index_keys_fp8(
    indexer,
    hidden_2d: torch.Tensor,
    *,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
    aux_blocked_k: torch.Tensor,
    aux_page_table: torch.Tensor,
    slot_indices: torch.Tensor,
    page_size: int,
    rope_positions: Optional[torch.Tensor] = None,
    k_fp8_out: Optional[torch.Tensor] = None,
    scales_out: Optional[torch.Tensor] = None,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize every row; negative slots suppress only the paged store.

    ``positions`` addresses the paged cache. Only rotary table lookup uses
    the image-adjusted ``rope_positions``.
    ``num_valid_tokens`` suppresses the padded suffix. Non-contiguous finished
    or capped rows MUST also carry slot -1. The kernel checks that sentinel
    before reading token indices or the page table, while still filling the
    row-local FP8/scales outputs used by deferred host offload.
    """
    from batchgen_kernels.attention.dsa.indexer.indexer_k_norm_rope_write_fp8 import (
        fused_indexer_k_norm_rope_write_fp8,
    )
    k_raw = F.linear(hidden_2d, indexer.wk.weight).to(torch.bfloat16).contiguous()
    pos_i32 = positions.to(device=k_raw.device, dtype=torch.int32).contiguous()
    rope_i32 = pos_i32 if rope_positions is None else rope_positions.to(
        device=k_raw.device, dtype=torch.int32,
    ).contiguous()
    return fused_indexer_k_norm_rope_write_fp8(
        aux_cache=aux_blocked_k,
        k_raw=k_raw,
        ln_weight=indexer.k_norm.weight.data.contiguous(),
        ln_bias=indexer.k_norm.bias.data.contiguous(),
        ln_eps=float(indexer.k_norm.eps),
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        positions=rope_i32,
        page_table=aux_page_table,
        slot_indices=slot_indices.to(device=aux_page_table.device, dtype=torch.int32),
        token_indices=pos_i32,
        page_size_tokens=int(page_size),
        apply_hadamard=False,
        k_fp8_out=k_fp8_out,
        scales_out=scales_out,
        num_valid_tokens=num_valid_tokens,
    )


def dense_causal_topk(lengths: torch.Tensor, topk: int) -> torch.Tensor:
    """Exact dense indexer contract: ascending causal prefix and int32 -1 padding."""
    keys = torch.arange(topk, dtype=torch.int32, device=lengths.device)
    return torch.where(keys[None] < lengths[:, None], keys[None], -1)


def project_index_q_and_gates(
    indexer,
    q_a_norm: torch.Tensor,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Project permuted index Q (leading-64 interleaved RoPE) and FP32 head gates."""
    from batchgen_kernels.attention.dsa.fused_indexer_score import compute_head_gates

    n = hidden_2d.shape[0]
    r = indexer.rope_dim
    q = F.linear(q_a_norm, indexer.wq_b.weight).view(
        n, indexer.index_n_heads, indexer.index_head_dim
    )
    q_rot = apply_rope_interleaved(q[..., :r], cos.unsqueeze(1), sin.unsqueeze(1))
    q_idx = torch.cat((q_rot, q[..., r:]), dim=-1).to(torch.bfloat16).contiguous()
    gates = compute_head_gates(
        hidden_2d,
        indexer.weights_proj.weight.data,
        indexer.index_n_heads,
        indexer.index_head_dim,
    )
    return q_idx, gates


def quantize_index_q_and_fold_gates(
    q_idx: torch.Tensor,
    gates: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize indexer Q per-(token, head) to FP8 and fold scales into gates.

    Because ``ReLU(q . k) == s * ReLU((q / s) . k)`` for every ``s > 0``, folding
    per-(token, head) ``q_scale`` into ``head_gates`` preserves exact score scaling
    before FP8 rounding while keeping every head inside full e4m3 dynamic range,
    matching packed prefill and upstream vLLM's indexer Q quantization. Uses the
    same amax floor (1e-4) and reciprocal multiply contract as ``quantize_indexer_k_fp8``.
    """
    amax = q_idx.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4)
    q_scales = amax / 448.0
    q_fp8 = (q_idx * (1.0 / q_scales)).to(torch.float8_e4m3fn).contiguous()
    score_weights = (gates * q_scales.squeeze(-1)).contiguous()
    return q_fp8, score_weights


def require_sm120_paged_scorer(device):
    """Reject older DeepGEMM-only scorers before scheduling or warming logits."""
    try:
        from batchgen_kernels.attention.dsa import paged_mqa_scorer
        from batchgen_kernels.triton.sm120_mqa_logits import sm120_paged_mqa_logits
    except ImportError as exc:
        raise RuntimeError("HY4 SM120 requires the Triton paged MQA scorer") from exc
    uses_triton = getattr(paged_mqa_scorer, "_uses_triton", None)
    if not callable(sm120_paged_mqa_logits) or uses_triton is None or not uses_triton(device):
        raise RuntimeError("HY4 SM120 requires paged_mqa_scorer with Triton support")
    return paged_mqa_scorer


def score_decode_long_rows(
    indexer,
    hidden_2d: torch.Tensor,
    q_a_norm: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    cache_seqlens: torch.Tensor,
    max_seqlen: int,
    aux_blocked_k: torch.Tensor,
    aux_page_table: torch.Tensor,
    aux_slots: torch.Tensor,
    page_size: int,
    index_topk: int,
) -> torch.Tensor:
    """Score paged FP8 aux cache and return ``[B, topk]`` int64 logical positions."""
    if _is_sm120():
        scorer = require_sm120_paged_scorer(hidden_2d.device)
    else:
        from batchgen_kernels.attention.dsa import paged_mqa_scorer as scorer

    bsz = hidden_2d.shape[0]
    device = hidden_2d.device
    q_idx, gates = project_index_q_and_gates(indexer, q_a_norm, hidden_2d, cos, sin)
    q_fp8, score_weights = quantize_index_q_and_fold_gates(q_idx, gates)
    q_fp8_4d = q_fp8.view(bsz, 1, indexer.index_n_heads, indexer.index_head_dim)
    seqlens_i32 = cache_seqlens.to(device=device, dtype=torch.int32).contiguous()
    width = min(int(index_topk), int(max_seqlen))
    block_table = torch.empty(
        (bsz, int(aux_page_table.shape[1])), dtype=torch.int32, device=device
    )
    context_lens = torch.empty((bsz, 1), dtype=torch.int32, device=device)
    selected = torch.empty((bsz, width), dtype=torch.int32, device=device)
    scorer.paged_mqa_score_and_topk_out(
        q=q_idx,
        aux_blocked_k=aux_blocked_k,
        aux_page_table=aux_page_table,
        aux_slot_indices=aux_slots.to(device=device, dtype=torch.int32),
        head_gates=score_weights,
        cache_seqlens=seqlens_i32,
        q_fp8=q_fp8_4d,
        block_table=block_table,
        context_lens=context_lens,
        top_k_indices=selected,
        topk=width,
        max_seqlen=int(max_seqlen),
        index_head_dim=int(indexer.index_head_dim),
        page_size=int(page_size),
        q_prequantized=True,
    )
    cap = (seqlens_i32.long() - 1).clamp(min=0)
    clamped = torch.minimum(selected.long(), cap.unsqueeze(-1))
    if width < index_topk:
        clamped = F.pad(clamped, (0, index_topk - width), value=-1)
    return clamped


def build_packed_causal_bounds(
    cu_seqlens: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(causal_starts, causal_ends, causal_lengths)`` int32 ``[T]`` for packed prefill."""
    t = position_ids.numel()
    device = position_ids.device
    seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(torch.int64)
    seq_ids = torch.repeat_interleave(
        torch.arange(seq_lens.numel(), device=device), seq_lens, output_size=t
    )
    starts = cu_seqlens[:-1].to(torch.int64)[seq_ids]
    pos = position_ids.to(torch.int64)
    ends = starts + pos + 1
    lengths = pos + 1
    return (
        starts.to(torch.int32).contiguous(),
        ends.to(torch.int32).contiguous(),
        lengths.to(torch.int32).contiguous(),
    )


def compute_prefill_index_keys_bf16(
    indexer,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Project BF16 permuted prefill index keys (leading-64 interleaved RoPE)."""
    r = indexer.rope_dim
    k = F.linear(hidden_2d, indexer.wk.weight)
    k = F.layer_norm(
        k.float(),
        indexer.k_norm.normalized_shape,
        indexer.k_norm.weight.float(),
        indexer.k_norm.bias.float(),
        indexer.k_norm.eps,
    ).to(k.dtype)
    k_rot = apply_rope_interleaved(k[:, :r].unsqueeze(0), cos, sin).squeeze(0)
    return torch.cat((k_rot, k[:, r:]), dim=-1).contiguous()


@dataclass(frozen=True)
class HyV4PoolPrefill:
    """Addressing for one in-wave prefix-pool chunk (shared across all 78 layers)."""

    slots: torch.Tensor
    key_slots: torch.Tensor
    causal_starts: torch.Tensor
    causal_ends: torch.Tensor
    causal_lengths: torch.Tensor
    max_cache_seqlen: int


def build_hy4_pool_prefill(
    *,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    position_ids: torch.Tensor,
    slots: torch.Tensor,
    page_tokens: int,
    max_cache_seqlen: int,
) -> HyV4PoolPrefill:
    """Address a pool chunk whose rows hold ancestor pages followed by their own."""
    device = page_table.device
    rows = int(cache_seqlens.numel())
    cache = cache_seqlens.to(torch.int64)
    key_offsets = torch.zeros(rows + 1, dtype=torch.int64, device=device)
    key_offsets[1:] = torch.cumsum(cache, 0)
    total_keys = int(key_offsets[-1])
    key_rows = torch.repeat_interleave(
        torch.arange(rows, device=device), cache, output_size=total_keys
    )
    t = torch.arange(total_keys, device=device) - key_offsets[:-1][key_rows]
    key_slots = (
        page_table.to(torch.int64)[key_rows, t // page_tokens] * page_tokens
        + t % page_tokens
    )
    pos = position_ids.reshape(-1).to(device=device, dtype=torch.int64)
    q_lengths = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    q_rows = torch.repeat_interleave(
        torch.arange(rows, device=device), q_lengths, output_size=pos.numel()
    )
    starts = key_offsets[:-1][q_rows]
    ends = starts + pos + 1
    lengths = pos + 1
    return HyV4PoolPrefill(
        slots=slots.to(device=device, dtype=torch.int64),
        key_slots=key_slots.contiguous(),
        causal_starts=starts.to(torch.int32).contiguous(),
        causal_ends=ends.to(torch.int32).contiguous(),
        causal_lengths=lengths.to(torch.int32).contiguous(),
        max_cache_seqlen=int(max_cache_seqlen),
    )


def map_topk_to_pool_slots_(
    topk_indices: torch.Tensor,
    key_slots: torch.Tensor,
    rows_per_step: int = 8192,
) -> torch.Tensor:
    """Replace key-list offsets by pool slot indices in place; -1 stays -1."""
    for start in range(0, topk_indices.shape[0], rows_per_step):
        view = topk_indices[start : start + rows_per_step]
        mapped = key_slots[view.clamp(min=0).to(torch.int64)].to(torch.int32)
        view.copy_(torch.where(view >= 0, mapped, view))
    return topk_indices


def dense_pool_causal_slots(
    pool_ctx: HyV4PoolPrefill,
    *,
    rows_per_step: int = 4096,
) -> torch.Tensor:
    """Build causal pool slots with -1 padding to sparse prefill's 128-slot tile."""
    total_tokens = int(pool_ctx.causal_lengths.numel())
    width = ((max(1, int(pool_ctx.max_cache_seqlen)) + 127) // 128) * 128
    device = pool_ctx.causal_lengths.device
    out = torch.full((total_tokens, width), -1, dtype=torch.int32, device=device)
    max_key_idx = max(int(pool_ctx.key_slots.numel()) - 1, 0)
    ar = torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
    for start in range(0, total_tokens, rows_per_step):
        end = min(start + rows_per_step, total_tokens)
        lengths = pool_ctx.causal_lengths[start:end].to(torch.int64).unsqueeze(1)
        starts = pool_ctx.causal_starts[start:end].to(torch.int64).unsqueeze(1)
        valid = ar < lengths
        idx = (starts + ar).clamp(max=max_key_idx)
        mapped = pool_ctx.key_slots[idx].to(torch.int32)
        out[start:end] = torch.where(valid, mapped, -1)
    return out


def _score_mqa_topk_chunked(
    indexer,
    q_a_norm: torch.Tensor,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    k_pair: Tuple[torch.Tensor, torch.Tensor],
    causal_starts: torch.Tensor,
    causal_ends: torch.Tensor,
    causal_lengths: torch.Tensor,
    max_seqlen: int,
    index_topk: int,
) -> torch.Tensor:
    if _is_sm120():
        try:
            from batchgen_kernels.triton.sm120_mqa_logits import sm120_causal_mqa_logits as score
        except ImportError as exc:
            raise RuntimeError("HY4 SM120 requires sm120_causal_mqa_logits") from exc
    else:
        from deep_gemm import fp8_mqa_logits as score
    from batchgen_kernels.attention.dsa.fast_topk_cuda import fast_topk_2048_out

    total_tokens = hidden_2d.shape[0]
    device = hidden_2d.device
    topk_out = torch.empty((total_tokens, index_topk), dtype=torch.int32, device=device)
    score_width = ((int(max_seqlen) + 255) // 256) * 256
    # Chunk query rows to bound [chunk, score_width] fp32 logits buffer (~128 MiB cap).
    chunk_rows = max(256, min(4096, (32 * 1024 * 1024) // max(score_width, 1)))

    for start in range(0, total_tokens, chunk_rows):
        end = min(start + chunk_rows, total_tokens)
        q_idx, gates = project_index_q_and_gates(
            indexer,
            q_a_norm[start:end],
            hidden_2d[start:end],
            cos[start:end],
            sin[start:end],
        )
        q_fp8, score_weights = quantize_index_q_and_fold_gates(q_idx, gates)
        logits = score(
            q_fp8,
            k_pair,
            score_weights,
            causal_starts[start:end],
            causal_ends[start:end],
            max_seqlen_k=score_width,
            clean_logits=False,
        )
        chunk_out = topk_out[start:end]
        fast_topk_2048_out(logits, causal_lengths[start:end], chunk_out)
        valid = chunk_out >= 0
        chunk_out.copy_(
            torch.where(valid, chunk_out + causal_starts[start:end].unsqueeze(-1), chunk_out)
        )
        del q_idx, gates, q_fp8, score_weights, logits

    return topk_out


def prefill_index_keys_and_topk(
    indexer,
    q_a_norm: torch.Tensor,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    causal_starts: torch.Tensor,
    causal_ends: torch.Tensor,
    causal_lengths: torch.Tensor,
    max_seqlen: int,
    index_topk: int,
    compute_topk: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compute prefill FP8 index keys (for host offload) and optional packed-global top-k."""
    from batchgen_kernels.attention.dsa.indexer_k_quant import quantize_indexer_k_fp8

    k_perm = compute_prefill_index_keys_bf16(indexer, hidden_2d, cos, sin)
    k_fp8, k_scales = quantize_indexer_k_fp8(k_perm)

    if not compute_topk:
        return k_fp8, k_scales, None

    # Short packed sequences use all causal keys on the sparse MLA backend.
    # Each row indexes the flat packed KV tensor, not its sequence-local prefix.
    if max_seqlen <= index_topk:
        slots = dense_causal_topk(causal_lengths, max_seqlen)
        return k_fp8, k_scales, torch.where(slots >= 0, slots + causal_starts[:, None], -1)

    topk_out = _score_mqa_topk_chunked(
        indexer,
        q_a_norm,
        hidden_2d,
        cos,
        sin,
        k_pair=(k_fp8.contiguous(), k_scales.contiguous()),
        causal_starts=causal_starts,
        causal_ends=causal_ends,
        causal_lengths=causal_lengths,
        max_seqlen=max_seqlen,
        index_topk=index_topk,
    )
    return k_fp8, k_scales, topk_out


def prefill_pooled_index_keys_and_topk(
    indexer,
    q_a_norm: torch.Tensor,
    hidden_2d: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    indexer_flat: torch.Tensor,
    pool_ctx: HyV4PoolPrefill,
    index_topk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Write BF16 index keys to pool and return ``(k_perm, topk_pool_slots)``."""
    k_perm = compute_prefill_index_keys_bf16(indexer, hidden_2d, cos, sin)
    indexer_flat[pool_ctx.slots] = k_perm.to(indexer_flat.dtype)

    if pool_ctx.max_cache_seqlen <= index_topk:
        return k_perm, dense_pool_causal_slots(pool_ctx)

    from batchgen_kernels.attention.dsa.indexer_k_quant import quantize_indexer_k_fp8

    score_k = indexer_flat[pool_ctx.key_slots]
    score_k_fp8, score_k_scales = quantize_indexer_k_fp8(score_k)
    del score_k
    topk_out = _score_mqa_topk_chunked(
        indexer,
        q_a_norm,
        hidden_2d,
        cos,
        sin,
        k_pair=(score_k_fp8.contiguous(), score_k_scales.contiguous()),
        causal_starts=pool_ctx.causal_starts,
        causal_ends=pool_ctx.causal_ends,
        causal_lengths=pool_ctx.causal_lengths,
        max_seqlen=pool_ctx.max_cache_seqlen,
        index_topk=index_topk,
    )
    del score_k_fp8, score_k_scales
    map_topk_to_pool_slots_(topk_out, pool_ctx.key_slots)
    return k_perm, topk_out
