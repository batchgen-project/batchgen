"""HY4-A49B serving DSA indexer (page-split FP8 + DeepGEMM + fast_topk_2048).

Assumes full-layer indexer parameters (``wk``, ``k_norm.{weight,bias}``,
``wq_b``) have been permuted once at materialization via
``permute_indexer_tail_rope_to_front`` so that the leading 64 dims receive
interleaved RoPE (mathematically identical to HY4's tail-64 interleaved RoPE,
enabling zero-overhead reuse of ``fused_indexer_k_norm_rope_write_fp8`` and
``paged_mqa_score_and_topk`` with ``apply_hadamard=False``).
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.model import apply_rope_interleaved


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
        device=device,
    )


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
    k_fp8_out: Optional[torch.Tensor] = None,
    scales_out: Optional[torch.Tensor] = None,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused LayerNorm + leading-64 interleaved RoPE + FP8 e4m3 quant + page-split write."""
    from batchgen_kernels.attention.dsa.indexer.indexer_k_norm_rope_write_fp8 import (
        fused_indexer_k_norm_rope_write_fp8,
    )

    k_raw = F.linear(hidden_2d, indexer.wk.weight).to(torch.bfloat16).contiguous()
    pos_i32 = positions.to(device=k_raw.device, dtype=torch.int32).contiguous()
    return fused_indexer_k_norm_rope_write_fp8(
        aux_cache=aux_blocked_k,
        k_raw=k_raw,
        ln_weight=indexer.k_norm.weight.data.contiguous(),
        ln_bias=indexer.k_norm.bias.data.contiguous(),
        ln_eps=float(indexer.k_norm.eps),
        cos_cache=cos_cache,
        sin_cache=sin_cache,
        positions=pos_i32,
        page_table=aux_page_table,
        slot_indices=slot_indices.to(device=aux_page_table.device, dtype=torch.int32),
        token_indices=pos_i32,
        page_size_tokens=int(page_size),
        apply_hadamard=False,
        k_fp8_out=k_fp8_out,
        scales_out=scales_out,
        num_valid_tokens=num_valid_tokens,
    )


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
    """Score paged FP8 aux cache with DeepGEMM and return ``[B, topk]`` int64 logical positions."""
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import paged_mqa_score_and_topk_out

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
    paged_mqa_score_and_topk_out(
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
    k_perm = torch.cat((k_rot, k[:, r:]), dim=-1).contiguous()
    k_fp8, k_scales = quantize_indexer_k_fp8(k_perm)

    if not compute_topk:
        return k_fp8, k_scales, None

    import deep_gemm
    from batchgen_kernels.attention.dsa.fast_topk_cuda import fast_topk_2048_out

    total_tokens = hidden_2d.shape[0]
    device = hidden_2d.device
    topk_out = torch.empty((total_tokens, index_topk), dtype=torch.int32, device=device)
    score_width = ((int(max_seqlen) + 255) // 256) * 256
    # Chunk query rows to bound [chunk, score_width] fp32 logits buffer (~128 MiB cap).
    chunk_rows = max(256, min(4096, (32 * 1024 * 1024) // max(score_width, 1)))
    k_pair = (k_fp8.contiguous(), k_scales.contiguous())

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
        logits = deep_gemm.fp8_mqa_logits(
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
        # Convert sequence-local offsets to packed-global offsets; keep -1 as -1.
        valid = chunk_out >= 0
        chunk_out.copy_(torch.where(valid, chunk_out + causal_starts[start:end].unsqueeze(-1), chunk_out))
        del q_idx, gates, q_fp8, score_weights, logits

    return k_fp8, k_scales, topk_out
