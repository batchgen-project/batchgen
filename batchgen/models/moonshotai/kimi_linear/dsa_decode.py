# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #
"""Kimi-K3.1 DSA decode: one sparse full-attention layer step.

Two entry points share every statement below: ``dsa_decode_forward`` is the
eager step (the wrapper's), ``dsa_decode_graph_safe`` the one a captured
decode span runs (``cuda_graph_segments``); its docstring lists the only
differences a capture forces.

Route B: the index keys live in DeepGEMM's page-split FP8 layout and are scored
by the ReLU-gated ``fp8_paged_mqa_logits``; attention over the selected keys
runs through ``batchgen.ops.attention.mla.sparse_dispatch`` (FlashAttention-3
against a page-size-1 view on Hopper, flashinfer trtllm-gen sparse MLA on
Blackwell) over the resident latent cache, so the selected KV is never
gathered. These are the production
page-split DSA kernels; this module drives them for Kimi's NoPE gated MLA.

Per step, in order:

1. **Index key of the new token** — ``fused_indexer_k_norm_rope_write_fp8``
   (LayerNorm + identity RoPE + no Hadamard + e4m3 quantize + page write, one
   launch), BEFORE any scoring, so the new token can select itself. Always
   written, even when nothing is scored: the aux cache must stay complete for
   later steps.
2. **Mode.** A query that sees at most ``index_topk`` keys has nothing to
   select (the reference oracle proves sparse == dense there). When EVERY row
   of the batch is such a row, the layer runs the unchanged dense K3 decode
   (``serving_modules.mla_decoding_nope_with_pagekv``) for bf16 KV. Packed
   FP8 uses sparse indices for every visible token of a short row.
3. **Selection** for rows with more than ``index_topk`` keys: Q =
   ``wq_b(q_a)`` (no rotation on this route), head gates =
   ``weights_proj(h) * H^-0.5 * D^-0.5``, ``paged_mqa_score_and_topk``. Since
   ``relu(c x) = c relu(x)`` for ``c > 0``, the kernel's
   ``sum_h gate_h relu(q_h . k)`` orders keys exactly as the reference
   ``sum_h (w_h H^-0.5) relu(D^-0.5 q_h . k)`` does, up to FP8 rounding.
4. **Sparse attention**: ``transform_selected_positions_out`` maps each row's
   logical selection (all keys for a short row, its top-k for a long one) to
   physical token ids, the sparse seam's token rows, with the absorbed
   query: ``softmax(scale (q_pe . k_pe + q_abs . c)) c`` — the same MLA
   attention FlashMLA computes over the 576-wide latent.
5. Out-absorb, sigmoid output gate, ``o_proj``, TP reduce — the dense path's
   own statements.

Every kernel is reached through a module-level seam resolved on first use, so
the CPU tests run this exact orchestration against reference kernels.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from batchgen.ops.attention.mla.kv_shard import KVShardSelection
from batchgen.ops.attention.mla.sparse_dispatch import sparse_mla_decode

from .dsa_index_rotation import (
    KERNEL_INDEX_HEAD_DIM,
    check_index_head_dim,
    decode_writer_rotation_args,
    index_q_rows,
)
from .kv_layout import (
    MLA_KV_FP8_TOKEN_BYTES,
    concat_and_cast_q_fp8_triton,
    encode_primary_kv,
)
from .primary_kv_decode import decode_packed_primary_kv
from .serving_modules import (
    _absorb,
    _finish,
    _project,
    mla_decoding_nope_with_pagekv,
)

# --------------------------------------------------------------------------- #
#  Kernel seams                                                               #
# --------------------------------------------------------------------------- #


def _fused_index_k_writer():
    from batchgen_kernels.attention.dsa.indexer.indexer_k_norm_rope_write_fp8 import (
        fused_indexer_k_norm_rope_write_fp8,
    )

    return fused_indexer_k_norm_rope_write_fp8


def _paged_scorer():
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import (
        paged_mqa_score_and_topk,
    )

    return paged_mqa_score_and_topk


def _head_gates():
    from batchgen_kernels.attention.dsa.fused_indexer_score import (
        compute_head_gates,
    )

    return compute_head_gates


def _selected_positions():
    from batchgen_kernels.attention.dsa.selected_page_table import (
        transform_selected_positions_out,
    )

    return transform_selected_positions_out


def _paged_scorer_out():
    """Graph-capturable scorer: slot indirection + ``num_valid_tokens``, every
    cross-step buffer the caller's."""
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import (
        paged_mqa_score_and_topk_out,
    )

    return paged_mqa_score_and_topk_out


def _paged_scorer_prepared_out():
    from batchgen_kernels.attention.dsa.paged_mqa_scorer import (
        paged_mqa_score_and_topk_prepared_out,
    )

    return paged_mqa_score_and_topk_prepared_out


def _compute_head_gates_cached(hidden_flat: torch.Tensor, indexer) -> torch.Tensor:
    """Compute pre-scaled FP32 head gates using a cached FP32 scaled weight."""
    w = indexer.weights_proj.weight.data
    n_heads = int(indexer.index_n_heads)
    head_dim = int(indexer.index_head_dim)
    scale = (n_heads ** -0.5) * (head_dim ** -0.5)
    key = (w.data_ptr(), tuple(w.shape), w.dtype, w.device, scale)
    cached_key = getattr(indexer, "_cached_head_gate_w_key", None)
    cached_w = getattr(indexer, "_cached_head_gate_w_fp32", None)
    if cached_w is None or cached_key != key:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return _head_gates()(hidden_flat, w, n_heads, head_dim)
        cached_w = (w.float() * scale).contiguous()
        indexer._cached_head_gate_w_fp32 = cached_w
        indexer._cached_head_gate_w_key = key
    return F.linear(hidden_flat.float(), cached_w)


def _latent_token_writer():
    """The graph-safe paged latent write the dense K3 graph span uses."""
    from batchgen_kernels.triton.kv_cache import run_paged_kv_token_update_fused

    return run_paged_kv_token_update_fused


# --------------------------------------------------------------------------- #
#  Small helpers                                                              #
# --------------------------------------------------------------------------- #


def batch_slot_indices(current_batch: Sequence[int], seq_id_to_slot,
                       batch_size: int, device) -> torch.Tensor:
    """Page-table slot of each decode row, int32, in batch order."""
    if len(current_batch) != batch_size:
        raise RuntimeError(
            "Kimi-K3.1 DSA decode batch/slot mismatch: "
            f"batch_size={batch_size}, current_batch={len(current_batch)}"
        )
    missing = [int(s) for s in current_batch if int(s) not in seq_id_to_slot]
    if missing:
        raise RuntimeError(
            f"Kimi-K3.1 DSA decode: no aux page-table slot for {missing[:8]}"
        )
    return torch.tensor(
        [int(seq_id_to_slot[int(s)]) for s in current_batch],
        dtype=torch.int32, device=device,
    )


def rows_in_batch_order(table: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
    """``table[slot]`` per decode row: the batch-row-ordered table DeepGEMM
    reads (it has no slot indirection). Contiguous int32."""
    rows = table.index_select(0, slot_indices.to(device=table.device, dtype=torch.long))
    return rows.to(torch.int32).contiguous()


def clamp_to_last_token(indices: torch.Tensor, cache_seqlens: torch.Tensor) -> torch.Tensor:
    """Cap each row's selected positions at its last valid token."""
    cap = (cache_seqlens.to(device=indices.device, dtype=torch.long) - 1).clamp(min=0)
    return torch.minimum(indices.to(torch.long), cap.unsqueeze(-1))


# --------------------------------------------------------------------------- #
#  Steps                                                                      #
# --------------------------------------------------------------------------- #


def write_decode_index_keys(
    module,
    hidden_flat: torch.Tensor,
    aux_manager,
    layer_idx: int,
    aux_slot_indices: torch.Tensor,
    token_indices: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize + page-write this step's index keys; return the host pair.

    ``(k_fp8 [B, 1, 1, 128] e4m3, scales [B] fp32)`` — exactly what the aux
    Host-append callback takes for a page-split region (every row, whoever
    stores it). ``token_indices`` are the new tokens' GLOBAL positions; the
    aux manager turns them into this rank's write targets (under decode
    context parallel only the owning rank writes a token, at its local
    position).
    """
    aux_blocked_k, _, aux_page_table = aux_manager.get_layer_kv_with_page_table(layer_idx)
    write_tokens, write_slots = aux_manager.decode_write_targets(
        token_indices.to(device=aux_page_table.device, dtype=torch.int32),
        aux_slot_indices.to(device=aux_page_table.device, dtype=torch.int32),
    )
    return write_index_keys_into(
        module,
        hidden_flat,
        aux_blocked_k=aux_blocked_k,
        aux_page_table=aux_page_table,
        slot_indices=write_slots,
        token_indices=write_tokens,
        page_size=int(aux_manager.config.page_size_tokens),
    )


def write_index_keys_into(
    module,
    hidden_flat: torch.Tensor,
    *,
    aux_blocked_k: torch.Tensor,
    aux_page_table: torch.Tensor,
    slot_indices: torch.Tensor,
    token_indices: torch.Tensor,
    page_size: int,
    num_valid_tokens: Optional[torch.Tensor] = None,
    k_raw: Optional[torch.Tensor] = None,
    k_fp8_out: Optional[torch.Tensor] = None,
    scales_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The fused writer launch over an explicit aux table — the eager step's
    live table, or a captured graph's static one. Rows at or beyond
    ``num_valid_tokens`` write nothing into the cache (graph padding); the
    returned host-append sources cover every row."""
    indexer = module.indexer
    check_index_head_dim(indexer.index_head_dim)
    bsz = hidden_flat.shape[0]
    if k_raw is None:
        k_raw = F.linear(hidden_flat, indexer.wk.weight)
    if k_raw.dtype != torch.bfloat16:
        k_raw = k_raw.to(torch.bfloat16)
    if not (
        k_raw.dim() == 2
        and k_raw.stride(1) == 1
        and k_raw.stride(0) >= KERNEL_INDEX_HEAD_DIM
    ):
        k_raw = k_raw.contiguous()
    if k_raw.data_ptr() % 16 or (k_raw.stride(0) * k_raw.element_size()) % 16:
        # contiguous() can retain an unaligned offset on an already dense view.
        k_raw = k_raw.clone(memory_format=torch.contiguous_format)
    k_fp8 = (
        k_fp8_out
        if k_fp8_out is not None
        else torch.empty(
            bsz, 1, 1, KERNEL_INDEX_HEAD_DIM,
            dtype=torch.float8_e4m3fn, device=k_raw.device,
        )
    )
    scales = (
        scales_out
        if scales_out is not None
        else torch.empty(bsz, dtype=torch.float32, device=k_raw.device)
    )
    rotation = decode_writer_rotation_args(bsz, k_raw.device)
    _fused_index_k_writer()(
        aux_cache=aux_blocked_k,
        k_raw=k_raw,
        ln_weight=indexer.k_norm.weight.data.contiguous(),
        ln_bias=indexer.k_norm.bias.data.contiguous(),
        ln_eps=float(indexer.k_norm.eps),
        cos_cache=rotation["cos_cache"],
        sin_cache=rotation["sin_cache"],
        positions=rotation["positions"],
        page_table=aux_page_table,
        slot_indices=slot_indices,
        token_indices=token_indices,
        page_size_tokens=int(page_size),
        apply_hadamard=bool(rotation["apply_hadamard"]),
        k_fp8_out=k_fp8,
        scales_out=scales,
        num_valid_tokens=num_valid_tokens,
    )
    return k_fp8, scales


def select_long_rows(
    module,
    hidden_flat: torch.Tensor,
    q_a_normed: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen: int,
    aux_manager,
    layer_idx: int,
    aux_slot_indices: torch.Tensor,
    long_mask: torch.Tensor,
    kv_step,
):
    """The layer's ``KVShardSelection``: logical positions ``[B, width]`` in
    this rank's KV of each LONG row's selected keys (clamped to its last
    local token); short rows hold ``-1`` and are never read — the selection
    transform takes every key of a short row by itself.

    Each rank scores the index keys it holds (``kv_step.local_seqlens``),
    ``width`` wide (the longest local KV bounds it, uniformly over the
    group); the layout's KV object turns those candidates into the selection
    (``attn.kv_shard.select``): replicated KV takes them as they are, context
    parallel runs the group's global top-k and keeps this rank's winners."""
    indexer = module.indexer
    kv = module.kv_shard
    index_topk = int(indexer.index_topk)
    bsz = hidden_flat.shape[0]
    local_max = kv.local_max_length(int(max_seqlen))
    width = min(index_topk, local_max)
    device = hidden_flat.device
    positions = torch.full((bsz, width), -1, dtype=torch.long, device=hidden_flat.device)
    scores = (
        torch.full((bsz, width), float("-inf"), dtype=torch.float32, device=device)
        if kv.needs_scores else None
    )

    long_rows = long_mask.nonzero(as_tuple=True)[0]
    q_idx = F.linear(q_a_normed[long_rows], indexer.wq_b.weight).view(
        long_rows.numel(), indexer.index_n_heads, indexer.index_head_dim)
    q_idx = index_q_rows(q_idx).to(torch.bfloat16).contiguous()
    gates = _head_gates()(
        hidden_flat[long_rows],
        indexer.weights_proj.weight.data,
        indexer.index_n_heads,
        indexer.index_head_dim,
    )
    aux_blocked_k, _, aux_page_table = aux_manager.get_layer_kv_with_page_table(layer_idx)
    long_seqlens = kv_step.local_seqlens[long_rows].to(torch.int32).contiguous()
    scored = _paged_scorer()(
        q=q_idx,
        aux_blocked_k=aux_blocked_k,
        block_table=rows_in_batch_order(
            aux_page_table, aux_slot_indices[long_rows.to(aux_slot_indices.device)]),
        head_gates=gates,
        cache_seqlens=long_seqlens,
        topk=width,
        max_seqlen=local_max,
        index_head_dim=int(indexer.index_head_dim),
        page_size=int(aux_manager.config.page_size_tokens),
        **({"return_scores": True} if kv.needs_scores else {}),
    )
    selected, selected_scores = scored if kv.needs_scores else (scored, None)
    positions[long_rows] = clamp_to_last_token(selected, long_seqlens)
    if scores is not None:
        scores[long_rows] = selected_scores
    return kv.select(positions, scores, long_mask, kv_step,
                     min(index_topk, int(max_seqlen)), total_seqlen=cache_seqlens)


def _gather_split_query(kv, q_pe, absorbed_q, dtype):
    # Gather in BF16: collective transports need not support FP8. The sparse
    # attention seam quantizes the complete absorbed query before the launch.
    if dtype == torch.float8_e4m3fn:
        dtype = torch.bfloat16
    return (
        kv.gather_query(q_pe.to(dtype).contiguous()),
        kv.gather_query(absorbed_q.to(dtype).contiguous()),
    )


def sparse_mla_attention(
    module,
    q_pe: torch.Tensor,
    absorbed_q: torch.Tensor,
    mla_blocked_k: torch.Tensor,
    primary_page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    selection,
    page_size: int,
    kv_step,
    num_valid_tokens: Optional[torch.Tensor] = None,
    clamp_long_indices: bool = False,
    precomputed_query: Optional[torch.Tensor] = None,
    precomputed_q_pe: Optional[torch.Tensor] = None,
    precomputed_q_nope: Optional[torch.Tensor] = None,
    precomputed_physical: Optional[torch.Tensor] = None,
    precomputed_lengths: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sparse MLA over the selected PHYSICAL tokens; ``[B, 1, H, kv_lora_rank]``
    for this rank's heads (``batchgen.ops.attention.mla.sparse_dispatch``).

    ``primary_page_table`` rows are batch rows, the convention the dense K3
    decode hands FlashMLA, so no slot indirection is passed. Rows at or beyond
    ``num_valid_tokens`` are graph padding whose output is ignored. Flat FP8
    represents them (and, under shard merging with a selection presence mask,
    every shard-empty row) by resident token zero and length one; other
    layouts retain an empty selection with length zero.

    ``cache_seqlens`` are the whole sequences' lengths (they decide which rows
    select by top-k); ``kv_step.local_seqlens`` bound the positions in this
    rank's KV; ``selection`` is the layer's ``KVShardSelection``. Through the
    layout's KV object the query heads are gathered, the attention runs over
    this rank's selected keys, and the partials are merged back to this
    rank's heads (identities under replicated KV). A precomputed flat FP8
    query contains this rank's projected heads. Only the packing overlaps
    selection, so any query collective follows the top-k collective.
    """
    kv = module.kv_shard
    top_k = selection.positions
    bsz, index_topk = top_k.shape
    device = primary_page_table.device
    flat_fp8 = mla_blocked_k.dtype == torch.float8_e4m3fn
    # Query packing is independent of selection. Flat FP8 gives every empty
    # row resident token zero and length one, so MLA needs no masking. Under
    # shard merging that row's finite partial is excluded by the selection's
    # presence mask, which is exact: a rank is present for a row iff it holds
    # a winner (top-k rows) or a key (other rows), i.e. iff its length is
    # nonzero. Without that mask an empty shard keeps length zero until MLA
    # restores its zero output and -inf LSE.
    exact_presence = not kv.needs_lse or selection.present is not None
    safe_empty = flat_fp8 and exact_presence
    if (precomputed_physical is None) != (precomputed_lengths is None):
        raise ValueError("precomputed physical IDs and lengths must be supplied together")
    if precomputed_physical is not None:
        if not safe_empty or kv.needs_scores or selection.counts is not None:
            raise ValueError("precomputed physical selection requires flat FP8 without shard merging")
        if precomputed_physical.shape != (bsz, index_topk) or precomputed_lengths.shape != (bsz,):
            raise ValueError("precomputed physical selection shape mismatch")
        for tensor in (precomputed_physical, precomputed_lengths):
            if tensor.dtype != torch.int32 or tensor.device != device or not tensor.is_contiguous():
                raise ValueError("precomputed physical selection must be contiguous int32 on the page-table device")
        physical, lengths = precomputed_physical, precomputed_lengths
    else:
        physical = torch.empty(bsz, index_topk, dtype=torch.int32, device=device)
        lengths = torch.empty(bsz, dtype=torch.int32, device=device)
        _selected_positions()(
            primary_page_table,
            kv_step.local_seqlens.to(device=device, dtype=torch.int32),
            top_k.to(device),
            physical,
            lengths,
            page_size=int(page_size),
            num_valid_tokens=num_valid_tokens,
            selection_seqlens=cache_seqlens.to(device=device, dtype=torch.int32),
            selected_counts=selection.counts,
            **({"clamp_long_indices": True} if clamp_long_indices else {}),
            **({"safe_empty": True} if safe_empty else {}),
        )
    if mla_blocked_k.dtype == torch.uint8:
        query = precomputed_query
        if query is None:
            query = kv.gather_query(torch.cat([absorbed_q, q_pe], dim=-1).to(torch.bfloat16))
        out, lse = decode_packed_primary_kv(
            query, mla_blocked_k, primary_page_table, physical, lengths,
            float(module.scaling), return_lse=kv.needs_lse,
        )
    else:
        fp8_query = (
            precomputed_query if flat_fp8 and precomputed_query is not None
            and precomputed_query.dtype == torch.float8_e4m3fn else None
        )
        if fp8_query is not None:
            q_pe_q, q_nope_q = q_pe, absorbed_q
            if kv.needs_lse:
                # Collectives must follow top-k on the main stream. Gathering
                # bytes also works on transports without an FP8 dtype. For
                # replicated projections gather_query only checks the shape.
                fp8_query = kv.gather_query(fp8_query.view(torch.uint8)).view(fp8_query.dtype)
                if fp8_query.shape[2] != q_pe.shape[2]:
                    # The sparse seam uses these views for geometry only.
                    q_nope_q, q_pe_q = fp8_query.split(
                        [absorbed_q.shape[-1], q_pe.shape[-1]], dim=-1,
                    )
        elif precomputed_q_pe is not None and precomputed_q_nope is not None:
            q_pe_q, q_nope_q = precomputed_q_pe, precomputed_q_nope
        elif precomputed_query is not None:
            lora = absorbed_q.shape[-1]
            q_pe_q = precomputed_query[..., lora:].contiguous()
            q_nope_q = precomputed_query[..., :lora].contiguous()
        else:
            q_pe_q, q_nope_q = _gather_split_query(kv, q_pe, absorbed_q, mla_blocked_k.dtype)
        attention = sparse_mla_decode(
            q_pe_q, q_nope_q,
            mla_blocked_k, physical, lengths, float(module.scaling),
            **({"return_lse": True} if kv.needs_lse else {}),
            **({"lengths_are_safe": True} if safe_empty else {}),
            **({"mask_empty_lse": False} if safe_empty and kv.needs_lse else {}),
            **({"precomputed_query": fp8_query} if fp8_query is not None else {}),
        )
        out, lse = attention if kv.needs_lse else (attention, None)
    return kv.combine(out, lse, kv_step, present=selection.present)


# --------------------------------------------------------------------------- #
#  The layer step                                                             #
# --------------------------------------------------------------------------- #


class KimiDsaDecodeResult(NamedTuple):
    attn_output: torch.Tensor          # [B, 1, hidden]
    k_tensor: torch.Tensor             # [B, 1, 1, storage width] written to pages
    index_k_fp8: Optional[torch.Tensor]  # [B, 1, 1, 128] e4m3 (host append)
    index_scales: Optional[torch.Tensor]  # [B] fp32 (host append)
    mode: str                          # "dense" | "sparse" | "empty"


def dsa_decode_forward(
    module,
    hidden_states: torch.Tensor,
    q_position_ids: torch.Tensor,
    cache_seqlens: torch.Tensor,
    max_seqlen: int,
    gpu_paged_kv_manager,
    gpu_paged_kv_manager_aux,
    layer_idx: int,
    current_batch: Sequence[int],
) -> KimiDsaDecodeResult:
    """One Kimi-K3.1 DSA layer decode step. See the module docstring."""
    if gpu_paged_kv_manager is None or gpu_paged_kv_manager_aux is None:
        raise RuntimeError(
            f"Kimi-K3.1 DSA layer {layer_idx} needs both the primary (latent) and "
            "the auxiliary (index-key) GPU KV managers"
        )
    bsz, q_len, _ = hidden_states.shape
    storage_dtype = getattr(gpu_paged_kv_manager.config, "kv_dtype", hidden_states.dtype)
    fp8 = storage_dtype in (torch.uint8, torch.float8_e4m3fn)
    if bsz == 0:
        attn_output, k_tensor = mla_decoding_nope_with_pagekv(
            module, hidden_states, q_position_ids, cache_seqlens, max_seqlen,
            None, gpu_paged_kv_manager, layer_idx, None,
        )
        if fp8:
            width = MLA_KV_FP8_TOKEN_BYTES if storage_dtype == torch.uint8 else k_tensor.shape[-1]
            k_tensor = k_tensor.new_empty((0, 1, 1, width), dtype=storage_dtype)
        return KimiDsaDecodeResult(attn_output, k_tensor, None, None, "empty")
    if q_len != 1:
        raise ValueError("decode path only supports q_len=1")

    hidden_flat = hidden_states.squeeze(1)
    token_indices = q_position_ids.squeeze(-1)
    aux_slots = batch_slot_indices(
        list(current_batch),
        gpu_paged_kv_manager_aux._gpu_page_table_manager.seq_id_to_slot,
        bsz,
        gpu_paged_kv_manager_aux.device,
    )
    index_k_fp8, index_scales = write_decode_index_keys(
        module, hidden_flat, gpu_paged_kv_manager_aux, layer_idx, aux_slots,
        token_indices,
    )

    index_topk = int(module.indexer.index_topk)
    long_mask = cache_seqlens.to(hidden_flat.device) > index_topk
    has_long = (not fp8 or max_seqlen > index_topk) and bool(long_mask.any())
    if not fp8 and not has_long:
        attn_output, k_tensor = mla_decoding_nope_with_pagekv(
            module, hidden_states, q_position_ids, cache_seqlens, max_seqlen,
            None, gpu_paged_kv_manager, layer_idx, None,
        )
        return KimiDsaDecodeResult(
            attn_output, k_tensor, index_k_fp8, index_scales, "dense")

    manager_device = gpu_paged_kv_manager.device
    blocked_k, _, block_table = gpu_paged_kv_manager.get_layer_kv_with_page_table(
        layer_idx=layer_idx)
    fused_kv = storage_dtype == torch.float8_e4m3fn and hidden_flat.is_cuda
    q_a, q_nope, q_pe, offload_kv = _project(
        module, hidden_flat, **({"normalize_kv": False} if fused_kv else {}),
    )
    if fused_kv:
        from .kv_layout import rmsnorm_pack_fp8_kv_and_write_paged_triton

        write_tokens, write_slots = gpu_paged_kv_manager.decode_write_targets(
            token_indices.to(dtype=torch.int32, device=manager_device),
            torch.arange(bsz, dtype=torch.int32, device=manager_device),
        )
        k_tensor = rmsnorm_pack_fp8_kv_and_write_paged_triton(
            offload_kv.view(bsz, -1), module.kv_a_layernorm.weight,
            float(module.kv_a_layernorm.variance_epsilon),
            k_cache=blocked_k, page_table=block_table, slot_indices=write_slots,
            token_indices=write_tokens, page_size_tokens=int(gpu_paged_kv_manager.config.page_size_tokens),
        )
    else:
        k_tensor = encode_primary_kv(offload_kv, storage_dtype).view(bsz, 1, 1, -1)
        k_tensor = k_tensor.to(manager_device)
        gpu_paged_kv_manager.update_layer_decode_new_token(
            k_tensor=k_tensor,
            v_tensor=None,
            sequence_lengths=token_indices.to(dtype=torch.int32, device=manager_device),
            layer_idx=layer_idx,
            batch_slice=None,
        )
    absorbed_q, out_absorb = _absorb(module, q_nope)

    kv_step = module.kv_shard.step(cache_seqlens.to(torch.int32))
    if has_long:
        selection = select_long_rows(
            module, hidden_flat, q_a, cache_seqlens, max_seqlen,
            gpu_paged_kv_manager_aux, layer_idx, aux_slots, long_mask, kv_step,
        )
    else:
        width = graph_score_width(index_topk, max_seqlen)
        unused = torch.full((bsz, width), -1, dtype=torch.int32, device=manager_device)
        selection = KVShardSelection(unused, None, kv_step.present)
    attn_out = sparse_mla_attention(
        module,
        q_pe.unsqueeze(1),
        absorbed_q.unsqueeze(1),
        blocked_k,
        block_table,
        cache_seqlens,
        selection,
        int(gpu_paged_kv_manager.config.page_size_tokens),
        kv_step,
    )
    attn_output = _finish(module, attn_out, out_absorb, hidden_flat)
    return KimiDsaDecodeResult(
        attn_output.view(bsz, 1, -1), k_tensor, index_k_fp8, index_scales, "sparse")


# --------------------------------------------------------------------------- #
#  The dense path's own statements (``_project`` / ``_absorb`` / ``_finish``)  #
#  live once in ``serving_modules`` and are shared by the eager and graph      #
#  steps here and by the dense decode core.                                    #
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
#  The graph-safe step                                                         #
# --------------------------------------------------------------------------- #


class KimiDsaGraphStep(NamedTuple):
    attn_output: torch.Tensor   # [bucket, 1, hidden]
    k_tensor: torch.Tensor      # [bucket, 1, 1, storage width] (host append)
    index_k_fp8: torch.Tensor   # [bucket, 1, 1, 128] e4m3 (aux host append)
    index_scales: torch.Tensor  # [bucket] fp32 (aux host append)


def graph_score_width(index_topk: int, max_seqlen: int) -> int:
    """Top-k width a captured step scores at: ``index_topk``, unless the
    graph's whole context capacity is smaller — then every row is short and
    the selection transform takes each row's keys by itself."""
    if int(max_seqlen) <= 0:
        raise ValueError(f"max_seqlen must be positive, got {max_seqlen}")
    return min(int(index_topk), int(max_seqlen))


def dsa_decode_graph_safe(
    module,
    hidden_states: torch.Tensor,
    *,
    layer_idx: int,
    page_table: torch.Tensor,
    slot_indices: torch.Tensor,
    write_slot_indices: Optional[torch.Tensor] = None,
    token_indices: torch.Tensor,
    cache_seqlens: torch.Tensor,
    num_valid_tokens: torch.Tensor,
    page_size_tokens: int,
    blocked_k: torch.Tensor,
    aux_blocked_k: torch.Tensor,
    aux_page_table: torch.Tensor,
    aux_page_size: int,
    max_seqlen: int,
    kv_step=None,
    mqa_prologue=None,
    k_out: Optional[torch.Tensor] = None,
    index_k_out: Optional[torch.Tensor] = None,
    index_scales_out: Optional[torch.Tensor] = None,
    reduce_output: bool = True,
    precomputed_physical: Optional[torch.Tensor] = None,
    precomputed_lengths: Optional[torch.Tensor] = None,
    kv_writer=None,
) -> KimiDsaGraphStep:
    """One Kimi-K3.1 DSA layer decode step with no host synchronization.

    Optional physical ID/length buffers are filled by fused top-k and passed
    directly to sparse attention. They are supported only for prepared,
    width-2048 flat-FP8 selection without selected scores or shard LSE merging.

    The eager step's math with exactly the differences a capture forces:

    1. one path for every batch: each row is scored, and the selection
       transform takes a short row's keys by itself (its top-k is never read),
       so there is no data-dependent dense/sparse switch;
    2. every table is the caller's STATIC one, in batch-row order
       (``slot_indices`` is the identity row map), never the managers' live
       tables whose addresses may move between steps;
    3. bucket padding rows (``>= num_valid_tokens``) write nothing to either
       cache and select nothing (length 0);
    4. the scorer's context width is the graph's static capacity
       ``max_seqlen``, not the batch maximum.

    ``blocked_k`` / ``aux_blocked_k`` are this layer's cache views, bound by
    the caller once per graph geometry.

    ``cache_seqlens`` are the whole sequences' lengths; the tables, slots and
    token indices are THIS rank's. ``slot_indices`` address the tables for
    reading (the scorer); ``write_slot_indices`` are the rows this rank
    writes, ``-1`` where another rank of a decode context-parallel group
    stores the new token, and ``token_indices`` this rank's write positions.
    ``kv_step`` is the step's ``KVShardStep`` shared by every layer, or None,
    which derives it here.
    """
    bsz = hidden_states.shape[0]
    hidden_flat = hidden_states.squeeze(1)
    indexer = module.indexer
    base_write_slots = slot_indices if write_slot_indices is None else write_slot_indices
    effective_write_slots = (
        base_write_slots if kv_writer is None else torch.full_like(slot_indices, -1)
    )

    front_w = getattr(module, "_dsa_decode_front_weight", None)
    qa_w = getattr(module, "_dsa_decode_qa_weight", None)
    use_fused_proj = (
        front_w is not None
        and qa_w is not None
        and hidden_flat.dtype == torch.bfloat16
    )

    precomputed_gate = None
    wp_raw = None
    q_idx_raw = None
    if use_fused_proj:
        from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear

        front_out = small_m_bf16_linear(hidden_flat, front_w)
        front_sizes = module._dsa_decode_front_sizes
        off = 0
        q_a_raw = front_out[:, off : off + front_sizes[0]]
        off += front_sizes[0]
        kv_a_raw = front_out[:, off : off + front_sizes[1]]
        off += front_sizes[1]
        if bool(getattr(module, "use_output_gate", False)):
            precomputed_gate = front_out[:, off : off + front_sizes[2]]
            off += front_sizes[2]
            wk_raw = front_out[:, off : off + front_sizes[3]]
            off += front_sizes[3]
            wp_raw = front_out[:, off : off + front_sizes[4]]
        else:
            wk_raw = front_out[:, off : off + front_sizes[2]]
            off += front_sizes[2]
            wp_raw = front_out[:, off : off + front_sizes[3]]

        # 1+2. Fork index-K write + primary-KV norm/pack/write onto aux_stream
        # while the main stream runs q_a_layernorm -> fused [q_b | wq_b] ->
        # fused Q-FP8 + head-gates (completely independent branches of front_out).
        _dsa_aux = getattr(module, "_dsa_aux_stream", None)
        if (
            _dsa_aux is None
            and hidden_flat.is_cuda
            and not torch.cuda.is_current_stream_capturing()
        ):
            _dsa_aux = torch.cuda.Stream(device=hidden_flat.device)
            module._dsa_aux_stream = _dsa_aux
            module._dsa_ev_kv = torch.cuda.Event()
            module._dsa_ev_qa = torch.cuda.Event()
        cur_stream = (
            torch.cuda.current_stream(device=hidden_flat.device)
            if _dsa_aux is not None and hidden_flat.is_cuda
            else None
        )
        ev_kv_done = getattr(module, "_dsa_ev_kv", None) if cur_stream is not None else None
        ev_qa_ready = getattr(module, "_dsa_ev_qa", None) if cur_stream is not None else None

        def _write_k_and_kv():
            ik_fp8, ik_sc = write_index_keys_into(
                module,
                hidden_flat,
                aux_blocked_k=aux_blocked_k,
                aux_page_table=aux_page_table,
                slot_indices=effective_write_slots,
                token_indices=token_indices,
                page_size=aux_page_size,
                num_valid_tokens=num_valid_tokens,
                k_raw=wk_raw,
                k_fp8_out=index_k_out,
                scales_out=index_scales_out,
            )
            if blocked_k.dtype in (torch.uint8, torch.float8_e4m3fn) and kv_a_raw.is_cuda:
                from .kv_layout import (
                    rmsnorm_pack_fp8_kv_and_write_paged_triton,
                )

                kt = rmsnorm_pack_fp8_kv_and_write_paged_triton(
                    kv_a_raw,
                    module.kv_a_layernorm.weight,
                    float(module.kv_a_layernorm.variance_epsilon),
                    k_cache=blocked_k,
                    page_table=page_table,
                    slot_indices=effective_write_slots,
                    token_indices=token_indices,
                    page_size_tokens=int(page_size_tokens),
                    num_valid_tokens=num_valid_tokens,
                    k_out=k_out,
                )
            else:
                kv, k_pe = torch.split(
                    kv_a_raw.view(bsz, 1, -1),
                    [module.kv_lora_rank, module.qk_rope_head_dim],
                    dim=-1,
                )
                normed_kv = module.kv_a_layernorm(kv)
                offload_kv = torch.cat([normed_kv, k_pe], dim=-1)
                kt = encode_primary_kv(offload_kv, blocked_k.dtype).view(bsz, 1, 1, -1)
                _latent_token_writer()(
                    k_cache=blocked_k,
                    k_tokens=kt.view(bsz, -1),
                    page_table=page_table,
                    slot_indices=effective_write_slots,
                    token_indices=token_indices,
                    page_size_tokens=int(page_size_tokens),
                    num_valid_tokens=num_valid_tokens,
                )
            return ik_fp8, ik_sc, kt

        if _dsa_aux is not None and cur_stream is not None:
            # front_out stays live in Python scope past cur_stream.wait_event(ev_kv_done)
            # below, so it cannot be freed while _dsa_aux reads it; omit record_stream
            # to avoid pinning per-layer allocations inside CUDA graph capture.
            _dsa_aux.wait_stream(cur_stream)
            with torch.cuda.stream(_dsa_aux):
                index_k_fp8, index_scales, k_tensor = _write_k_and_kv()
                if ev_kv_done is not None:
                    ev_kv_done.record(_dsa_aux)
        else:
            index_k_fp8, index_scales, k_tensor = _write_k_and_kv()

        ln_mod = module.q_a_layernorm
        ln_w = getattr(ln_mod, "weight", None)
        if (
            q_a_raw.is_cuda
            and q_a_raw.dtype == torch.bfloat16
            and ln_w is not None
            and ln_w.dtype == torch.bfloat16
            and q_a_raw.stride(1) == 1
            and q_a_raw.shape[1] % 8 == 0
        ):
            from batchgen_kernels.attention.dsa.fast_topk_cuda import (
                has_dsa_pdl_helpers,
                strided_rmsnorm_bf16_pdl,
            )

            if has_dsa_pdl_helpers():
                q_a = strided_rmsnorm_bf16_pdl(
                    q_a_raw, ln_w, float(ln_mod.variance_epsilon)
                )
            else:
                q_a = ln_mod(q_a_raw)
        else:
            q_a = ln_mod(q_a_raw)
        qa_out = small_m_bf16_linear(q_a, qa_w)
        qa_sizes = module._dsa_decode_qa_sizes
        q_raw = qa_out[:, : qa_sizes[0]]
        q_idx_raw = qa_out[:, qa_sizes[0] : qa_sizes[0] + qa_sizes[1]]
        q = q_raw.unflatten(-1, (module.num_heads, module.q_head_dim))
        q_nope, q_pe = torch.split(
            q, [module.qk_nope_head_dim, module.qk_rope_head_dim], dim=-1
        )
        if ev_qa_ready is not None:
            ev_qa_ready.record(cur_stream)
    else:
        _dsa_aux = None
        cur_stream = None
        ev_kv_done = None
        ev_qa_ready = None
        # 1. this step's index keys, before anything scores the cache
        index_k_fp8, index_scales = write_index_keys_into(
            module,
            hidden_flat,
            aux_blocked_k=aux_blocked_k,
            aux_page_table=aux_page_table,
            slot_indices=write_slot_indices,
            token_indices=token_indices,
            page_size=aux_page_size,
            num_valid_tokens=num_valid_tokens,
            k_fp8_out=index_k_out,
            scales_out=index_scales_out,
        )

        # 2. projections + the new latent token over the static table
        fused_kv = blocked_k.dtype == torch.float8_e4m3fn and hidden_flat.is_cuda
        q_a, q_nope, q_pe, offload_kv = _project(
            module, hidden_flat, **({"normalize_kv": False} if fused_kv else {}),
        )
        if fused_kv:
            from .kv_layout import rmsnorm_pack_fp8_kv_and_write_paged_triton

            k_tensor = rmsnorm_pack_fp8_kv_and_write_paged_triton(
                offload_kv.view(bsz, -1), module.kv_a_layernorm.weight,
                float(module.kv_a_layernorm.variance_epsilon),
                k_cache=blocked_k, page_table=page_table, slot_indices=effective_write_slots,
                token_indices=token_indices, page_size_tokens=int(page_size_tokens),
                num_valid_tokens=num_valid_tokens, k_out=k_out,
            )
        else:
            k_tensor = encode_primary_kv(offload_kv, blocked_k.dtype).view(bsz, 1, 1, -1)
            _latent_token_writer()(
                k_cache=blocked_k,
                k_tokens=k_tensor.view(bsz, -1),
                page_table=page_table,
                slot_indices=effective_write_slots,
                token_indices=token_indices,
                page_size_tokens=int(page_size_tokens),
                num_valid_tokens=num_valid_tokens,
            )

    if kv_writer is not None:
        kv_writer(layer_idx, k_tensor)
        kv_writer(
            layer_idx,
            index_k_fp8.reshape(bsz, 1, 1, -1),
            scales=index_scales,
            auxiliary=True,
        )

    # 3. score every row over the keys this rank holds.
    # On the fused CUDA path, overlap _absorb(q_nope) on _dsa_aux with
    # _paged_scorer (mqa_logits + topk_2048), which only consumes q_fp8 + aux_blocked_k.
    kv = module.kv_shard
    if kv_step is None:
        kv_step = kv.step(cache_seqlens)
    local_max = kv.local_max_length(int(max_seqlen))
    width = graph_score_width(indexer.index_topk, local_max)
    device = hidden_flat.device
    q_fp8_buf = torch.empty(
        bsz, 1, indexer.index_n_heads, indexer.index_head_dim,
        dtype=torch.float8_e4m3fn, device=device,
    )
    q_prequantized = False
    if (
        use_fused_proj
        and q_idx_raw is not None
        and wp_raw is not None
        and q_idx_raw.is_cuda
    ):
        from batchgen_kernels.attention.dsa.fast_topk_cuda import (
            fuse_q_fp8_head_gates_pdl,
            has_dsa_pdl_helpers,
        )

        n_heads = int(indexer.index_n_heads)
        h_dim = int(indexer.index_head_dim)
        gate_scale = (n_heads ** -0.5) * (h_dim ** -0.5)
        gates = torch.empty(bsz, n_heads, dtype=torch.float32, device=device)
        if has_dsa_pdl_helpers() and q_idx_raw.stride(1) == 1 and wp_raw.stride(1) == 1:
            fuse_q_fp8_head_gates_pdl(
                q_idx_raw,
                wp_raw,
                gate_scale=gate_scale,
                q_fp8_out=q_fp8_buf,
                head_gates_out=gates,
            )
        else:
            from .kv_layout import fuse_q_fp8_and_head_gates_triton

            fuse_q_fp8_and_head_gates_triton(
                q_idx_raw,
                wp_raw,
                num_heads=n_heads,
                head_dim=h_dim,
                gate_scale=gate_scale,
                q_fp8_out=q_fp8_buf,
                head_gates_out=gates,
            )
        q_idx = q_idx_raw.unflatten(-1, (n_heads, h_dim))
        q_prequantized = True
    else:
        q_idx = F.linear(q_a, indexer.wq_b.weight).view(
            bsz, indexer.index_n_heads, indexer.index_head_dim)
        q_idx = index_q_rows(q_idx).to(torch.bfloat16).contiguous()
        gates = _compute_head_gates_cached(hidden_flat, indexer)

    # Ensure index-K and primary-KV writes on _dsa_aux have landed before scoring.
    precomputed_query = None
    precomputed_q_pe = precomputed_q_nope = None

    def absorb_query():
        if blocked_k.dtype == torch.uint8:
            q_buf = torch.empty(
                (bsz, 1, q_nope.shape[1], module.kv_lora_rank + q_pe.shape[-1]),
                dtype=torch.bfloat16, device=device,
            )
            absorbed, value_weight = _absorb(
                module, q_nope, out=q_buf[:, 0, :, :module.kv_lora_rank],
            )
            q_buf[..., module.kv_lora_rank:].copy_(q_pe.unsqueeze(1))
            return absorbed, value_weight, q_buf
        absorbed, value_weight = _absorb(module, q_nope)
        return absorbed, value_weight, None

    if _dsa_aux is not None and cur_stream is not None:
        # _absorb(q_nope) only depends on qa_out (ready at ev_qa_ready, before
        # fuse_q_fp8_and_head_gates_triton); _paged_scorer only depends on
        # _write_k_and_kv (ready at ev_kv_done). Split the two events so
        # absorb_query overlaps fuse_q_fp8 and _paged_scorer without waiting.
        if ev_qa_ready is not None:
            _dsa_aux.wait_event(ev_qa_ready)
        else:
            _dsa_aux.wait_stream(cur_stream)
        with torch.cuda.stream(_dsa_aux):
            absorbed_q, out_absorb, packed_query = absorb_query()
            if blocked_k.dtype == torch.float8_e4m3fn:
                precomputed_query = concat_and_cast_q_fp8_triton(
                    absorbed_q, q_pe,
                ).unsqueeze(1)
            elif not kv.needs_scores:
                if packed_query is not None:
                    precomputed_query = kv.gather_query(packed_query)
                else:
                    precomputed_q_pe, precomputed_q_nope = _gather_split_query(
                        kv, q_pe.unsqueeze(1), absorbed_q.unsqueeze(1), blocked_k.dtype
                    )
                    precomputed_q_pe.record_stream(cur_stream)
                    precomputed_q_nope.record_stream(cur_stream)
        absorbed_q.record_stream(cur_stream)
        if precomputed_query is not None:
            precomputed_query.record_stream(cur_stream)
        if ev_kv_done is not None:
            cur_stream.wait_event(ev_kv_done)
        else:
            cur_stream.wait_stream(_dsa_aux)
    else:
        absorbed_q, out_absorb, packed_query = absorb_query()

    fuse_physical = (
        not kv.needs_scores and not kv.needs_lse
        and blocked_k.dtype == torch.float8_e4m3fn
        and width == 2048 and mqa_prologue is not None
    )
    if (precomputed_physical is None) != (precomputed_lengths is None):
        raise ValueError("precomputed physical IDs and lengths must be supplied together")
    if precomputed_physical is not None and not fuse_physical:
        raise ValueError("physical output buffers require the fused flat-FP8 top-k path")
    if fuse_physical and precomputed_physical is None:
        precomputed_physical = torch.empty(bsz, width, dtype=torch.int32, device=device)
        precomputed_lengths = torch.empty(bsz, dtype=torch.int32, device=device)
    # The fused scorer writes physical IDs directly; the logical buffer only
    # carries selection geometry in that path and no consumer reads its data.
    top_k = torch.empty(bsz, width, dtype=torch.int32, device=device)
    scores = (
        torch.empty(bsz, width, dtype=torch.float32, device=device)
        if kv.needs_scores else None
    )
    if mqa_prologue is not None:
        block_table, context_lens, deep_gemm_context_lens, schedule_meta = mqa_prologue
        _paged_scorer_prepared_out()(
            q=q_idx,
            aux_blocked_k=aux_blocked_k,
            head_gates=gates,
            cache_seqlens=kv_step.local_seqlens,
            q_fp8=q_fp8_buf,
            block_table=block_table,
            context_lens=context_lens,
            deep_gemm_context_lens=deep_gemm_context_lens,
            schedule_meta=schedule_meta,
            top_k_indices=top_k,
            topk=width,
            max_seqlen=local_max,
            index_head_dim=int(indexer.index_head_dim),
            page_size=int(aux_page_size),
            num_valid_tokens=num_valid_tokens,
            q_prequantized=q_prequantized,
            **({"top_k_scores": scores} if scores is not None else {}),
            **({
                "primary_page_table": page_table,
                "physical_token_ids": precomputed_physical,
                "selected_lengths": precomputed_lengths,
                "primary_page_size": int(page_size_tokens),
                "clamp_long_indices": True,
                "safe_empty": True,
            } if fuse_physical else {}),
        )
    else:
        _paged_scorer_out()(
            q=q_idx,
            aux_blocked_k=aux_blocked_k,
            aux_page_table=aux_page_table,
            aux_slot_indices=slot_indices,
            head_gates=gates,
            cache_seqlens=kv_step.local_seqlens,
            q_fp8=q_fp8_buf,
            block_table=torch.empty(bsz, aux_page_table.shape[1],
                                    dtype=torch.int32, device=device),
            context_lens=torch.empty(bsz, 1, dtype=torch.int32, device=device),
            top_k_indices=top_k,
            topk=width,
            max_seqlen=local_max,
            index_head_dim=int(indexer.index_head_dim),
            page_size=int(aux_page_size),
            num_valid_tokens=num_valid_tokens,
            q_prequantized=q_prequantized,
            **({"top_k_scores": scores} if scores is not None else {}),
        )
    clamp_in_transform = not kv.needs_scores
    if clamp_in_transform:
        selection = KVShardSelection(top_k, None, None)
    else:
        # The scorer reads only each row's first local_seqlens columns: a live
        # slot names a local position below its length, a dead one is -1 with
        # a -inf score. Clamping to the last token would be the identity, so
        # the int32 indices go to the selection as they are.
        selection = kv.select(
            top_k, scores,
            cache_seqlens > int(indexer.index_topk), kv_step,
            graph_score_width(indexer.index_topk, max_seqlen),
            total_seqlen=cache_seqlens,
        )

    # 4. attention over the selection
    if _dsa_aux is not None and cur_stream is not None:
        cur_stream.wait_stream(_dsa_aux)
    if packed_query is not None and precomputed_query is None:
        # Keep context-parallel query gathering after selection collectives.
        precomputed_query = kv.gather_query(packed_query)
    attn_out = sparse_mla_attention(
        module,
        q_pe.unsqueeze(1),
        absorbed_q.unsqueeze(1),
        blocked_k,
        page_table,
        cache_seqlens,
        selection,
        int(page_size_tokens),
        kv_step,
        num_valid_tokens=num_valid_tokens,
        clamp_long_indices=clamp_in_transform,
        precomputed_query=precomputed_query,
        precomputed_q_pe=precomputed_q_pe,
        precomputed_q_nope=precomputed_q_nope,
        **({"precomputed_physical": precomputed_physical,
            "precomputed_lengths": precomputed_lengths} if fuse_physical else {}),
    )
    attn_out = torch.where(
        (cache_seqlens > 0).reshape(bsz, *([1] * (attn_out.ndim - 1))),
        attn_out,
        0,
    )
    if precomputed_gate is not None:
        attn_output = _finish(
            module, attn_out, out_absorb, hidden_flat,
            precomputed_gate=precomputed_gate,
            **({"reduce_output": False} if not reduce_output else {}),
        )
    else:
        attn_output = _finish(
            module, attn_out, out_absorb, hidden_flat,
            **({"reduce_output": False} if not reduce_output else {}),
        )
    return KimiDsaGraphStep(
        attn_output.view(bsz, 1, -1), k_tensor, index_k_fp8, index_scales)


def dsa_verify_multi_token(
    module, hidden_states: torch.Tensor, *, layer_idx: int,
    start_positions: torch.Tensor, page_table: torch.Tensor,
    aux_page_table: torch.Tensor, num_valid_sequences: torch.Tensor,
    page_size_tokens: int, blocked_k: torch.Tensor,
    aux_blocked_k: torch.Tensor, aux_page_size: int, max_seqlen: int,
    valid_token_widths=None, kv_writer=None,
) -> KimiDsaGraphStep:
    """Causal DSA verify over flat N=B*S rows using sparse_mla_decode.

    Tables are in SEQUENCE batch order; start_positions holds each committed
    prefix length. The caller reserves pages for the entire proposed span,
    including page crossings, before invoking this method. All proposed KV
    is written first; row (b,t) can see only prefix[b]+t+1 tokens. Rejected
    suffix KV stays unreachable: the caller publishes accepted cache lengths
    and appends only accepted rows to Host KV after acceptance.

    Padding consists of whole sequences at the batch tail. Primary BF16 and
    auxiliary page-split e4m3/FP32 storage pass through the existing writer
    and sparse-attention seams unchanged. Kernel seams remain mockable on CPU.
    """
    if hidden_states.ndim != 3 or hidden_states.shape[1] < 1:
        raise ValueError("verify hidden_states must be [batch, positive width, hidden]")
    batch, width, hidden = hidden_states.shape
    if batch == 0:
        return KimiDsaGraphStep(
            hidden_states.new_empty((0, width, hidden)),
            blocked_k.new_empty((0, width, 1, blocked_k.shape[-1])),
            torch.empty((0, width, 1, module.indexer.index_head_dim),
                        dtype=torch.float8_e4m3fn, device=hidden_states.device),
            torch.empty((0, width), dtype=torch.float32, device=hidden_states.device),
        )
    if (start_positions.shape != (batch,)
            or start_positions.dtype not in (torch.int32, torch.int64)
            or start_positions.device != hidden_states.device):
        raise ValueError("start_positions must be [batch] integers on the hidden device")
    if page_table.shape[0] != batch or aux_page_table.shape[0] != batch:
        raise ValueError("verify page tables must be in sequence batch order")
    if (num_valid_sequences.shape != (1,)
            or num_valid_sequences.dtype not in (torch.int32, torch.int64)
            or num_valid_sequences.device != hidden_states.device):
        raise ValueError("num_valid_sequences must be a device integer scalar vector")
    torch._assert_async(
        ((num_valid_sequences >= 0) & (num_valid_sequences <= batch)).all(),
        "num_valid_sequences outside verify batch",
    )
    valid = torch.arange(batch, device=hidden_states.device) < num_valid_sequences
    widths = torch.full_like(start_positions, width) if valid_token_widths is None else valid_token_widths
    torch._assert_async(
        ((~valid) | ((start_positions >= 0) & (widths >= 0) & (widths <= width)
                     & (start_positions + widths <= max_seqlen))).all(),
        "verify span outside reserved context capacity",
    )
    positions = start_positions[:, None] + torch.arange(width, device=hidden_states.device)
    causal = torch.minimum(positions + 1, (start_positions + widths)[:, None])
    lengths = torch.where((valid & (widths > 0))[:, None], causal, 0).reshape(batch * width).to(torch.int32)
    slots = torch.arange(batch * width, dtype=torch.int32, device=hidden_states.device)
    writable = valid[:, None] & (torch.arange(width, device=hidden_states.device) < widths[:, None])
    write_slots = torch.where(writable.reshape(-1), slots, -1)
    step = dsa_decode_graph_safe(
        module, hidden_states.reshape(batch * width, 1, hidden), layer_idx=layer_idx,
        page_table=page_table.repeat_interleave(width, dim=0),
        aux_page_table=aux_page_table.repeat_interleave(width, dim=0),
        slot_indices=slots, write_slot_indices=write_slots,
        token_indices=positions.clamp(max=max_seqlen - 1).reshape(batch * width).to(torch.int32),
        cache_seqlens=lengths, num_valid_tokens=num_valid_sequences * width,
        page_size_tokens=page_size_tokens, blocked_k=blocked_k,
        aux_blocked_k=aux_blocked_k, aux_page_size=aux_page_size,
        max_seqlen=max_seqlen, kv_writer=kv_writer,
    )
    return KimiDsaGraphStep(
        step.attn_output.reshape(batch, width, hidden),
        step.k_tensor.reshape(batch, width, *step.k_tensor.shape[2:]),
        step.index_k_fp8.reshape(batch, width, *step.index_k_fp8.shape[2:]),
        step.index_scales.reshape(batch, width),
    )
