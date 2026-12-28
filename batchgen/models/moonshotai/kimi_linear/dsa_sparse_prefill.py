# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #
"""Kimi-K3.1 DSA prefill attention: each prompt token attends to its top-k.

A query token whose causal context holds at most ``index_topk`` keys has
nothing to select, and the reference oracle proves sparse == dense there, so
a packed batch whose longest row fits in ``index_topk`` keeps the unchanged
dense K3 prefill. Once a row is longer, every query beyond the first
``index_topk`` positions must attend only to its indexer-selected keys — dense
prefill there is a different model. This module is that sparse prefill.

Selection mirrors the production page-split DSA prefill: the causal
ReLU-gated FP8 scorer ``deep_gemm.fp8_mqa_logits`` over packed-global
``[start, end)`` key ranges, then ``fast_topk_2048_out`` (dense prefix for a
short row, exact top-2048 for a long one) and an offset to packed-global key
indices. Kimi-K3.1's indexer weights are bf16, so the activations are
quantized with ``act_quant`` instead of reusing FP8 weight scales.

Attention uses the packed causal sparse MLA dispatch, with one live row
per query token. Hopper uses FlashAttention-3 ``qv``. Blackwell packs the
absorbed BF16 query and its position channels into a reusable trtllm-gen
tile, padding 96 heads to 128 for one launch per chunk.

Everything else is the dense prefill's own statement: the projections, the
NoPE latent written to the Host cache, the absorbed query and out-absorb, the
sigmoid output gate, ``o_proj`` and the TP reduce.

This is also the pooled form. Under the in-wave prefill prefix pool a row
continues a prefix that is already KV in the pool, so its keys are not only
the ones this chunk computes: ``build_dsa_pool_prefill`` turns the chunk's
page table into a per-row key list over pool slots, the chunk's own keys are
written into the pool before the scorer gathers that list, and the selected
indices are mapped back to pool slots for attention. Both regions take part --
the latent pool row carries attention's KV, the indexer pool row carries the
keys selection scores -- which is why a DSA pool wave is refused unless both
rows are handed in. Prefill then stays the sparse path for every pooled wave,
short rows included, exactly as it does for a long packed batch: the selection
is the identity whenever a row sees at most ``index_topk`` keys.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

from batchgen.ops.attention.mla.sparse_dispatch import (
    SparseMlaShapeError,
    prepare_sparse_mla_prefill_kv,
    sparse_mla_prefill as sparse_mla_prefill,
    sparse_mla_prefill_chunk,
    sparse_mla_prefill_plan,
)

from .dsa_decode import _head_gates
from .dsa_index_rotation import check_index_head_dim, index_q_rows
from .kv_layout import fused_sigmoid_mul_triton
from .serving_modules import _reduce_mla_tp_output

#: ``fast_topk_2048_out`` is the only top-k the production causal scorer has.
PREFILL_TOPK = 2048

# Cap the FP32 MQA logits workspace so deep_gemm.fp8_mqa_logits and
# fast_topk_2048_out saturate all SMs instead of fragmenting into tiny calls.
_PREFILL_LOGITS_TARGET_BYTES = 2 * 1024 ** 3
_PREFILL_LOGITS_MIN_ROWS = 4
_PREFILL_LOGITS_MAX_ROWS = 8192
_PREFILL_LOGITS_ROW_ALIGN = 4

_DSA_PREFILL_FRONT_WEIGHT = "_dsa_prefill_front_weight"
_DSA_PREFILL_FRONT_SIZES = "_dsa_prefill_front_sizes"
_DSA_PREFILL_FRONT_NAMES = "_dsa_prefill_front_names"
_DSA_PREFILL_QA_WEIGHT = "_dsa_prefill_qa_weight"
_DSA_PREFILL_QA_SIZES = "_dsa_prefill_qa_sizes"


def _prefill_logits_chunk_rows(score_width: int) -> int:
    """Derive a high-occupancy FP32 logits chunk height in [4, 8192]."""
    row_bytes = max(int(score_width) * 4, 1)
    raw = _PREFILL_LOGITS_TARGET_BYTES // row_bytes
    aligned = (min(_PREFILL_LOGITS_MAX_ROWS, raw) // _PREFILL_LOGITS_ROW_ALIGN) * _PREFILL_LOGITS_ROW_ALIGN
    return max(_PREFILL_LOGITS_MIN_ROWS, aligned)


def fuse_dsa_prefill_projections(module) -> bool:
    """Fuse DSA prefill BF16 projections into two contiguous GEMM slabs.

    Slab 1 (``_dsa_prefill_front_weight``, consumes ``hidden_2d``):
      ``[q_a_proj | kv_a_proj_with_mqa | g_proj (if use_output_gate) | indexer.wk]``
      Keeps ``indexer.weights_proj`` separate so head-gate accumulation stays FP32.
    Slab 2 (``_dsa_prefill_qa_weight``, consumes ``q_a_layernorm(q_a)``):
      ``[q_b_proj | indexer.wq_b]``

    Every original ``Linear.weight`` parameter is rebound as a zero-copy view
    into its slab so there is no weight duplication.
    """
    if getattr(module, _DSA_PREFILL_FRONT_WEIGHT, None) is not None:
        return True
    indexer = getattr(module, "indexer", None)
    if indexer is None or getattr(module, "q_lora_rank", None) is None:
        return False

    front_mods = [
        ("q_a_proj", getattr(module, "q_a_proj", None)),
        ("kv_a_proj_with_mqa", getattr(module, "kv_a_proj_with_mqa", None)),
    ]
    if bool(getattr(module, "use_output_gate", False)):
        front_mods.append(("g_proj", getattr(module, "g_proj", None)))
    wk = getattr(indexer, "wk", None)
    if wk is not None:
        front_mods.append(("indexer.wk", wk))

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
        ("q_b_proj", getattr(module, "q_b_proj", None)),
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

    def _pack(mods, weights):
        sizes = tuple(int(w.shape[0]) for w in weights)
        with torch.no_grad():
            slab = torch.cat([w.detach() for w in weights], dim=0).contiguous()
        off = 0
        for (_, mod), sz in zip(mods, sizes):
            mod.weight = torch.nn.Parameter(slab[off : off + sz], requires_grad=False)
            off += sz
        return slab, sizes

    front_slab, front_sizes = _pack(front_mods, front_weights)
    qa_slab, qa_sizes = _pack(qa_mods, qa_weights)
    module.register_buffer(_DSA_PREFILL_FRONT_WEIGHT, front_slab, persistent=False)
    setattr(module, _DSA_PREFILL_FRONT_SIZES, front_sizes)
    setattr(module, _DSA_PREFILL_FRONT_NAMES, tuple(name for name, _ in front_mods))
    module.register_buffer(_DSA_PREFILL_QA_WEIGHT, qa_slab, persistent=False)
    setattr(module, _DSA_PREFILL_QA_SIZES, qa_sizes)
    return True


@dataclass(frozen=True)
class DsaPoolPrefill:
    """One prefix-pool chunk's addressing, shared by every DSA layer.

    A pooled row continues a prefix that is already KV in the pool -- computed
    by an earlier row of this wave or LOADED from the prefix cache -- so its
    query tokens must select over the cached keys as well as their own.

    ``key_slots`` lists every row's keys ``[0, cache_len)`` as pool slots, rows
    concatenated; a query token's causal range is its row's span in that list
    up to and including its own absolute position, which is exactly the
    packed-row range of the no-pool form shifted by the prefix length. Top-k
    indices over that list are mapped back to pool slots, so both the scorer
    and attention read the pool directly and nothing re-materializes a key.
    """

    slots: torch.Tensor  # int64 [T]: pool slot of each query token
    key_slots: torch.Tensor  # int64 [K]
    causal_starts: torch.Tensor  # int32 [T]
    causal_ends: torch.Tensor  # int32 [T]
    max_cache_seqlen: int


def build_dsa_pool_prefill(
    *,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    position_ids: torch.Tensor,
    slots: torch.Tensor,
    page_tokens: int,
    max_cache_seqlen: int,
) -> DsaPoolPrefill:
    """Address a pool chunk whose rows hold ancestor pages then their own.

    Pooled segments and tails start on page boundaries, so a row's key at
    absolute position ``t`` sits in slot ``t % page_tokens`` of its
    ``t // page_tokens``-th page.
    """

    device = page_table.device
    rows = cache_seqlens.numel()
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
    q_lengths = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int64)
    q_rows = torch.repeat_interleave(
        torch.arange(rows, device=device), q_lengths,
        output_size=position_ids.numel(),
    )
    starts = key_offsets[:-1][q_rows]
    ends = starts + position_ids.to(torch.int64) + 1
    return DsaPoolPrefill(
        slots=slots.to(torch.int64),
        key_slots=key_slots.contiguous(),
        causal_starts=starts.to(torch.int32).contiguous(),
        causal_ends=ends.to(torch.int32).contiguous(),
        max_cache_seqlen=int(max_cache_seqlen),
    )


def _map_topk_to_pool_slots_(
    topk_indices: torch.Tensor,
    key_slots: torch.Tensor,
    rows_per_step: int = 8192,
) -> torch.Tensor:
    """Replace key-list offsets by pool slots in place; ``-1`` stays ``-1``.

    Chunked over query rows so a 512K-token prefill chunk never materializes
    multi-GiB full-tensor int64 intermediates.
    """
    step = max(1, int(rows_per_step))
    target_dtype = topk_indices.dtype
    for start in range(0, topk_indices.shape[0], step):
        view = topk_indices[start:start + step]
        mapped = key_slots[view.clamp(min=0).to(torch.int64)].to(target_dtype)
        view.copy_(torch.where(view >= 0, mapped, view))
    return topk_indices


def map_topk_to_pool_slots(
    topk_indices: torch.Tensor,
    key_slots: torch.Tensor,
    rows_per_step: int = 8192,
) -> torch.Tensor:
    """Key-list offsets -> pool slots; ``-1`` padding stays ``-1``."""
    out = topk_indices.clone().contiguous()
    return _map_topk_to_pool_slots_(out, key_slots, rows_per_step=rows_per_step)


def packed_causal_ranges(cu_seqlens: torch.Tensor,
                         total_tokens: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Packed-global ``[start, end)`` key range of every query token.

    Token ``i`` of the packed batch belongs to the row starting at
    ``cu_seqlens[r]`` and may see keys ``[cu_seqlens[r], i]``: ``end = i + 1``.
    int32, contiguous.
    """
    cu = cu_seqlens.to(torch.int64)
    bounds_error = f"cu_seqlens must run 0..{total_tokens} over the packed tokens"
    if cu.dim() != 1 or cu.numel() < 2:
        raise ValueError(bounds_error)
    lengths = cu[1:] - cu[:-1]
    bounds_ok = (cu[0] == 0) & (cu[-1] == total_tokens)
    nonempty = (lengths > 0).all()
    empty_error = "every packed row must hold at least one token"
    if cu.is_cuda:
        # A packed causal selection must have a resident first key. Keep
        # validation on the producing stream, with no scalar readback.
        torch._assert_async(bounds_ok, bounds_error)
        torch._assert_async(nonempty, empty_error)
    elif not bounds_ok:
        raise ValueError(bounds_error)
    elif not nonempty:
        raise ValueError(empty_error)
    starts = torch.repeat_interleave(cu[:-1], lengths, output_size=total_tokens)
    ends = torch.arange(1, total_tokens + 1, device=cu.device, dtype=torch.int64)
    return starts.to(torch.int32).contiguous(), ends.to(torch.int32).contiguous()


def _prefill_index_topk():
    """Production causal scorer + top-k (GPU). Returns the callable."""
    return _score_and_select_prefill


def _topk_accepts_row_starts(fn) -> bool:
    import inspect

    try:
        return "row_starts" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _score_and_select_prefill(
    *,
    q_idx: torch.Tensor,
    index_keys: torch.Tensor,
    head_gates: torch.Tensor,
    causal_starts: torch.Tensor,
    causal_ends: torch.Tensor,
    max_seqlen: int,
    topk: int,
) -> torch.Tensor:
    """``[T, topk]`` int32 packed-global key indices, ``-1`` padded.

    ``deep_gemm.fp8_mqa_logits`` computes ``sum_h w_h relu(q_h . k)`` with the
    per-token K scale folded in; with ``w = head_gates * q_scale`` that is the
    reference ``sum_h (gate_h) relu(D^-0.5 q_h . k)`` (``head_gates`` already
    carries ``H^-0.5 * D^-0.5``). Chunked over query rows so the fp32 logits
    stay bounded, exactly as the production prefill scorer chunks.
    """
    if int(topk) != PREFILL_TOPK:
        raise NotImplementedError(
            f"the causal prefill top-k is fast_topk_2048 only; index_topk={topk}"
        )
    import deep_gemm

    from batchgen.ops.quantization.act_quant import act_quant
    from batchgen_kernels.attention.dsa.fast_topk_cuda import fast_topk_2048_out

    try:
        from batchgen_kernels.attention.dsa.fast_topk_cuda import (
            has_quant_strided_q_and_weights,
            quant_strided_q_and_weights_cuda,
        )
    except ImportError as exc:
        logger.warning("CUDA quant_strided_q_and_weights kernel unavailable: %s", exc)
        has_quant_strided_q_and_weights = None
        quant_strided_q_and_weights_cuda = None

    total = q_idx.shape[0]
    k_fp8, k_scale = act_quant(index_keys.contiguous(), use_ue8m0=False)
    k_fp8_with_scale = (k_fp8, k_scale.squeeze(-1).contiguous())
    lengths = (causal_ends - causal_starts).contiguous()
    output = torch.empty(total, PREFILL_TOPK, dtype=torch.int32, device=q_idx.device)
    score_width = ((int(max_seqlen) + 255) // 256) * 256
    rows = _prefill_logits_chunk_rows(score_width)
    starts_i32 = (
        causal_starts
        if causal_starts.dtype == torch.int32
        else causal_starts.to(torch.int32)
    )
    use_fused_row_starts = _topk_accepts_row_starts(fast_topk_2048_out)
    use_fused_q_quant = (
        has_quant_strided_q_and_weights is not None
        and q_idx.is_cuda
        and q_idx.dtype == torch.bfloat16
        and q_idx.ndim == 3
        and q_idx.shape[2] == 128
        and q_idx.stride(2) == 1
        and q_idx.stride(1) == 128
        and head_gates.is_cuda
        and head_gates.dtype == torch.float32
        and has_quant_strided_q_and_weights()
    )
    offset_step = min(rows, total) if total > 0 else 1
    mask_buf = None if use_fused_row_starts else torch.empty(
        (offset_step, PREFILL_TOPK), dtype=torch.bool, device=q_idx.device
    )
    tmp_buf = None if use_fused_row_starts else torch.empty(
        (offset_step, PREFILL_TOPK), dtype=torch.int32, device=q_idx.device
    )
    q_fp8_buf = (
        torch.empty(
            (offset_step, q_idx.shape[1], 128),
            dtype=torch.float8_e4m3fn,
            device=q_idx.device,
        )
        if use_fused_q_quant
        else None
    )
    weights_buf = (
        torch.empty(
            (offset_step, q_idx.shape[1]),
            dtype=torch.float32,
            device=q_idx.device,
        )
        if use_fused_q_quant
        else None
    )
    for start in range(0, total, rows):
        end = min(start + rows, total)
        n = end - start
        if use_fused_q_quant:
            q_fp8 = q_fp8_buf[:n]
            weights = weights_buf[:n]
            quant_strided_q_and_weights_cuda(
                q_idx[start:end], head_gates[start:end], q_fp8, weights
            )
        else:
            q_fp8, q_scale = act_quant(q_idx[start:end].contiguous(), use_ue8m0=False)
            weights = (head_gates[start:end].unsqueeze(-1) * q_scale).squeeze(-1).contiguous()
        logits = deep_gemm.fp8_mqa_logits(
            q_fp8,
            k_fp8_with_scale,
            weights,
            causal_starts[start:end],
            causal_ends[start:end],
            max_seqlen_k=score_width,
            clean_logits=False,
        )
        chunk_out = output[start:end]
        if use_fused_row_starts:
            fast_topk_2048_out(
                logits, lengths[start:end], chunk_out, row_starts=starts_i32[start:end]
            )
        else:
            fast_topk_2048_out(logits, lengths[start:end], chunk_out)
            # Apply packed-global row offsets in place while the small chunk is
            # still hot in L2, reusing pre-allocated scratch without per-chunk allocs.
            mask = mask_buf[:n]
            tmp = tmp_buf[:n]
            torch.ge(chunk_out, 0, out=mask)
            torch.add(chunk_out, starts_i32[start:end].unsqueeze(-1), out=tmp)
            torch.where(mask, tmp, chunk_out, out=chunk_out)
    return output


def _offset_to_packed_global_(
    indices: torch.Tensor,
    starts: torch.Tensor,
    rows_per_step: int = 8192,
) -> torch.Tensor:
    """In-place row-relative top-k indices -> packed-global; ``-1`` kept."""
    total = indices.shape[0]
    if total == 0:
        return indices
    step = min(max(1, int(rows_per_step)), total)
    starts_typed = starts if starts.dtype == indices.dtype else starts.to(indices.dtype)
    mask_buf = torch.empty(
        (step, indices.shape[1]), dtype=torch.bool, device=indices.device
    )
    tmp_buf = torch.empty(
        (step, indices.shape[1]), dtype=indices.dtype, device=indices.device
    )
    for start in range(0, total, step):
        end = min(start + step, total)
        n = end - start
        view = indices[start:end]
        row_starts = starts_typed[start:end].unsqueeze(-1)
        mask = mask_buf[:n]
        tmp = tmp_buf[:n]
        torch.ge(view, 0, out=mask)
        torch.add(view, row_starts, out=tmp)
        torch.where(mask, tmp, view, out=view)
    return indices


def offset_to_packed_global(indices: torch.Tensor, starts: torch.Tensor) -> torch.Tensor:
    """Row-relative top-k indices -> packed-global key indices; ``-1`` kept."""
    return _offset_to_packed_global_(indices.clone().contiguous(), starts)


def _absorb(x, weight):
    """[T,H,K] @ [H,K,N] -> dense [T,H,N] via strided batched GEMM."""
    out = x.new_empty((*x.shape[:2], weight.shape[-1]))
    torch.bmm(x.transpose(0, 1), weight, out=out.transpose(0, 1))
    return out


def _gate_output(x, gate):
    """The fused CUDA gate applies sigmoid and multiplication in FP32."""
    if gate.shape != x.shape or gate.dtype != x.dtype or gate.device != x.device:
        raise SparseMlaShapeError("the MLA output gate must match its activation")
    if x.is_cuda:
        return fused_sigmoid_mul_triton(x, gate, out=x)
    return (x.float() * gate.float().sigmoid()).to(x.dtype)


def dsa_sparse_prefill(
    module,
    hidden_2d: torch.Tensor,
    index_keys: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    pool: DsaPoolPrefill | None = None,
    latent_pool: torch.Tensor | None = None,
    indexer_pool: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sparse MLA prefill of a packed batch: ``(attn_output [T, hidden],
    offload_kv [T, kv_lora_rank + qk_rope_head_dim])``.

    ``index_keys`` are this chunk's ``[T, 128]`` bf16 index keys
    (``dsa_prefill.prefill_index_keys``), the same keys the Host write stores.

    With ``pool`` the rows continue prefixes already resident in the in-wave
    prefix pool. This layer's latent and index keys are written to their pool
    slots first; the scorer then gathers each row's WHOLE key list -- cached
    prefix keys and this chunk's own, in one packed tensor -- so a suffix query
    selects over cached and new keys together, and attention reads the latent
    pool (``latent_pool``, this layer's row) through the selected slots. The
    no-pool form is the same statement with every row's prefix empty.
    """
    indexer = module.indexer
    check_index_head_dim(indexer.index_head_dim)
    total = hidden_2d.shape[0]
    if index_keys.shape != (total, indexer.index_head_dim):
        raise ValueError(
            f"index_keys must be [{total}, {indexer.index_head_dim}], got "
            f"{tuple(index_keys.shape)}"
        )
    if pool is not None:
        if latent_pool is None or indexer_pool is None:
            raise RuntimeError(
                "a Kimi-K3.1 DSA pool-prefill layer needs both this layer's "
                "latent pool row and its indexer pool row; without the "
                "indexer row the suffix would select over its own keys only "
                "and silently ignore the cached prefix"
            )
        if int(pool.slots.numel()) != total:
            raise ValueError(
                f"the pool chunk names {int(pool.slots.numel())} slot(s) for "
                f"{total} query token(s)"
            )
    elif latent_pool is not None or indexer_pool is not None:
        raise RuntimeError(
            "pool rows were given without a pool chunk to address them"
        )
    # Validate before writing any pool rows. In particular a decode cache
    # with a quantized latent format cannot store the prefill keys.
    if hidden_2d.is_cuda and any(
        t is not None and t.dtype != torch.bfloat16
        for t in (hidden_2d, module.kv_b_proj.weight, index_keys, latent_pool, indexer_pool)
    ):
        raise SparseMlaShapeError("sparse MLA prefill requires BF16 activations, weights and KV")
    heads, lora = module.num_heads, module.kv_lora_rank

    # ---- the dense prefill's projections (fused slabs when resident) ----
    front_w = getattr(module, _DSA_PREFILL_FRONT_WEIGHT, None)
    front_sizes = getattr(module, _DSA_PREFILL_FRONT_SIZES, None)
    if front_w is None:
        front_w = getattr(module, "_dsa_decode_front_weight", None)
        front_sizes = getattr(module, "_dsa_decode_front_sizes", None)
    use_front_slab = (
        front_w is not None
        and front_sizes is not None
        and front_w.dtype == hidden_2d.dtype
        and front_w.device == hidden_2d.device
        and len(front_sizes) >= (3 if module.use_output_gate else 2)
    )

    precomputed_gate = None
    if use_front_slab:
        n_q_a = int(front_sizes[0])
        n_kv_a = int(front_sizes[1])
        n_g = int(front_sizes[2]) if module.use_output_gate else 0
        active_front = n_q_a + n_kv_a + n_g
        front_out = F.linear(hidden_2d, front_w[:active_front])
        q_a_raw = front_out[:, :n_q_a]
        compressed_kv = front_out[:, n_q_a : n_q_a + n_kv_a]
        if module.use_output_gate:
            precomputed_gate = front_out[:, n_q_a + n_kv_a : active_front]
        q_a = module.q_a_layernorm(q_a_raw)
        compressed_kv_c, k_pe = torch.split(
            compressed_kv, [lora, module.qk_rope_head_dim], dim=-1
        )
        normed_kv = module.kv_a_layernorm(compressed_kv_c)
        offload_kv = torch.cat([normed_kv, k_pe], dim=-1)
        del front_out, q_a_raw, compressed_kv, compressed_kv_c, k_pe, normed_kv
    else:
        q_a = module.q_a_layernorm(module.q_a_proj(hidden_2d))
        compressed_kv = module.kv_a_proj_with_mqa(hidden_2d)
        compressed_kv, k_pe = torch.split(
            compressed_kv, [lora, module.qk_rope_head_dim], dim=-1
        )
        normed_kv = module.kv_a_layernorm(compressed_kv)
        offload_kv = torch.cat([normed_kv, k_pe], dim=-1)

    qa_w = getattr(module, _DSA_PREFILL_QA_WEIGHT, None)
    qa_sizes = getattr(module, _DSA_PREFILL_QA_SIZES, None)
    if qa_w is None:
        qa_w = getattr(module, "_dsa_decode_qa_weight", None)
        qa_sizes = getattr(module, "_dsa_decode_qa_sizes", None)
    use_qa_slab = (
        qa_w is not None
        and qa_sizes is not None
        and len(qa_sizes) >= 2
        and qa_w.dtype == q_a.dtype
        and qa_w.device == q_a.device
    )

    qa_out = None
    if use_qa_slab:
        n_q_b = int(qa_sizes[0])
        n_wq_b = int(qa_sizes[1])
        qa_out = F.linear(q_a, qa_w[: n_q_b + n_wq_b])
        q = qa_out[:, :n_q_b].unflatten(-1, (heads, module.q_head_dim))
        q_idx_raw = qa_out[:, n_q_b : n_q_b + n_wq_b].unflatten(
            -1, (indexer.index_n_heads, indexer.index_head_dim)
        )
    else:
        q = module.q_b_proj(q_a).view(total, heads, module.q_head_dim)
        q_idx_raw = None
    q_nope, q_pe = torch.split(q, [module.qk_nope_head_dim, module.qk_rope_head_dim], dim=-1)

    # ---- selection ----
    profiler = getattr(module, "_streamed_sp8_profiler", None)
    profile = profiler is not None and profiler._prefill_profile_enabled
    span = profiler.begin_profile_span() if profile else None
    if pool is None:
        starts, ends = packed_causal_ranges(cu_seqlens, total)
        score_keys = index_keys.to(torch.bfloat16)
        score_width = int(max_seqlen)
    else:
        # The chunk's own keys land in the pool first, so the gather below
        # returns cached prefix keys and new keys in one causal order.
        starts, ends = pool.causal_starts, pool.causal_ends
        indexer_flat = indexer_pool.view(-1, index_keys.shape[-1])
        indexer_flat[pool.slots] = index_keys.to(indexer_flat.dtype)
        score_keys = indexer_flat[pool.key_slots].to(torch.bfloat16)
        score_width = pool.max_cache_seqlen
    if q_idx_raw is None:
        q_idx_raw = F.linear(q_a, indexer.wq_b.weight).view(
            total, indexer.index_n_heads, indexer.index_head_dim)
    # Keep q_idx as a zero-copy strided view into qa_out; the fused strided
    # BF16->FP8 quantizer reads directly from the slab without a 12.6 GB copy.
    q_idx = index_q_rows(q_idx_raw)
    if q_idx.dtype != torch.bfloat16:
        q_idx = q_idx.to(torch.bfloat16)
    del q_idx_raw
    gates = _head_gates()(
        hidden_2d, indexer.weights_proj.weight.data,
        indexer.index_n_heads, indexer.index_head_dim)
    topk = int(indexer.index_topk)
    indices = _prefill_index_topk()(
        q_idx=q_idx,
        index_keys=score_keys,
        head_gates=gates,
        causal_starts=starts,
        causal_ends=ends,
        max_seqlen=int(score_width),
        topk=topk,
    )
    del q_idx, score_keys, gates, q_a
    # Packed and pooled causal ranges both include the current token.
    # Every selection therefore starts with a resident key, even at t=0.
    selected = (ends - starts).clamp_(min=1, max=topk)

    if profile:
        profiler.end_profile_span("dsa_indexer", span)
        span = profiler.begin_profile_span()

    # ---- attention: zero-copy chunked q_absorb -> sparse_mla -> out_absorb ----
    kv_b = module.kv_b_proj.weight.view(heads, -1, lora)
    q_absorb = kv_b[:, : module.qk_nope_head_dim, :]
    out_absorb = kv_b[:, module.qk_nope_head_dim:, :]
    out_absorb_t = out_absorb.transpose(1, 2)
    if pool is None:
        kv_rows = offload_kv.view(total, offload_kv.shape[-1])
    else:
        latent_flat = latent_pool.view(-1, offload_kv.shape[-1])
        latent_flat[pool.slots] = offload_kv
        # Pool slots ARE the token rows of the selection, so the kernel's KV
        # source is the whole pool row.
        kv_rows = latent_flat
        indices = _map_topk_to_pool_slots_(indices, pool.key_slots)
    indices_i32 = indices if indices.dtype == torch.int32 else indices.to(torch.int32)
    del indices

    width = lora + module.qk_rope_head_dim
    chunk_rows, h_pad, kernel = sparse_mla_prefill_plan(heads, lora, width, topk)
    prepared_kv = prepare_sparse_mla_prefill_kv(kv_rows, kernel=kernel)
    chunk_cap = min(total, chunk_rows)
    # Zeroed ONCE so padded heads [heads:h_pad] stay zero across all chunks.
    q_tile = torch.zeros(
        (chunk_cap, h_pad, width), dtype=q_nope.dtype, device=q_nope.device
    )

    gate_input = None
    if module.use_output_gate:
        gate_input = precomputed_gate if precomputed_gate is not None else module.g_proj(hidden_2d)

    attn_heads = torch.empty(
        (total, heads, module.v_head_dim), dtype=q_nope.dtype, device=q_nope.device
    )
    scale = float(module.scaling)
    for start in range(0, total, chunk_rows):
        end = min(start + chunk_rows, total)
        m = end - start
        q_chunk = q_tile[:m]
        torch.bmm(
            q_nope[start:end].transpose(0, 1),
            q_absorb,
            out=q_chunk[:, :heads, :lora].transpose(0, 1),
        )
        q_chunk[:, :heads, lora:].copy_(q_pe[start:end])
        chunk_latent = sparse_mla_prefill_chunk(
            q_chunk,
            kv_rows,
            indices_i32[start:end],
            selected[start:end],
            scale,
            num_heads=heads,
            kv_lora_rank=lora,
            prepared_kv=prepared_kv,
        )
        torch.bmm(
            chunk_latent[:, :heads, :].transpose(0, 1),
            out_absorb_t,
            out=attn_heads[start:end].transpose(0, 1),
        )
        del chunk_latent
    del q, q_nope, q_pe, qa_out, q_tile, prepared_kv, indices_i32, selected

    attn_output = attn_heads.view(total, heads * module.v_head_dim)
    if module.use_output_gate:
        attn_output = _gate_output(attn_output, gate_input)
        del precomputed_gate, gate_input
    attn_output = module.o_proj(attn_output)
    attn_output = _reduce_mla_tp_output(module, attn_output)
    if profile:
        profiler.end_profile_span("dsa_sparse_attn", span)
    return attn_output, offload_kv
