"""Fused Triton kernels for HY4-A49B decode and prefill hot paths.

All kernels are CUDA-graph safe (no host synchronization or dynamic control flow
on host scalars) and preserve exact FP32 math semantics of the HY4 eager
reference:

  - ``fused_hy4_router_topk``: FP32 sigmoid + selection-only bias + top-k +
    raw-score renormalization + optional resident-EP local filtering and
    padded-row masking.
  - ``fused_interleaved_rope_q_and_kv``: interleaved RoPE on ``q_rope`` and
    ``k_rope`` fused with ``kv_a_layernorm`` and contiguous ``[c_kv, k_rope]``
    packing.
  - ``fused_sigmoid_gate``: FP32 sigmoid gating when attention already applied the sink.
  - ``fused_sink_sigmoid_gate``: FP32 learnable-sink softmax rescaling fused
    with pre-``o_proj`` elementwise sigmoid gating.
  - ``fused_silu_mul_packed``: FP32 SiLU * up activation over a packed
    ``[gate; up]`` projection (shared expert).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only test environments
    HAS_TRITON = False
    triton = None
    tl = None


logger = logging.getLogger(__name__)


@lru_cache(maxsize=None)
def _warn_ihc_eager(reason: str) -> None:
    logger.warning("fused_ihc_pre_rmsnorm uses eager execution: %s", reason)


if HAS_TRITON:

    @triton.jit
    def _router_logits_kernel(
        x_ptr, w_ptr, out_ptr, M,
        stride_xm, stride_xk, stride_we, stride_wk,
        E: tl.constexpr, K: tl.constexpr, K_SPLIT: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        experts = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
        split_id = tl.program_id(2)
        ks = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_E), dtype=tl.float32)
        k_base = split_id * K_SPLIT
        # Fixed reduction order at every batch size, including a single row.
        for start in range(tl.cdiv(K_SPLIT, BLOCK_K)):
            cols = k_base + start * BLOCK_K + ks
            x = tl.load(x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xk,
                        (rows[:, None] < M) & (cols[None, :] < K), 0.0)
            w = tl.load(w_ptr + experts[:, None] * stride_we + cols[None, :] * stride_wk,
                        (experts[:, None] < E) & (cols[None, :] < K), 0.0)
            acc = tl.dot(x, tl.trans(w), acc)
        split_off = split_id * M * E
        tl.store(out_ptr + split_off + rows[:, None] * E + experts[None, :], acc,
                 (rows[:, None] < M) & (experts[None, :] < E))

    @triton.jit
    def _router_logits_reduce_kernel(
        partials_ptr, out_ptr, M,
        E: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK_E: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < E
        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        me = M * E
        for s in tl.static_range(SPLIT_K):
            acc += tl.load(partials_ptr + s * me + row * E + e_offs, mask=e_mask, other=0.0)
        tl.store(out_ptr + row * E + e_offs, acc, mask=e_mask)

    @triton.jit
    def _pack_router_tokens_kernel(
        x_ptr, w_ptr, ids_ptr, out_ptr, stride_x, stride_w, stride_ids,
        H: tl.constexpr, TOP_K: tl.constexpr, WIDTH: tl.constexpr, BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * stride_x + col, col < H, 0.0)
        wc = col - H
        ic = wc - 2 * TOP_K
        w = tl.load(w_ptr + row * stride_w + wc // 2,
                    (wc >= 0) & (wc < 2 * TOP_K), 0.0)
        ids = tl.load(ids_ptr + row * stride_ids + ic // 2,
                      (ic >= 0) & (ic < 2 * TOP_K), 0)
        shift = (col % 2) * 16
        wb = (w.to(tl.uint32, bitcast=True) >> shift).to(tl.uint16)
        ib = (ids.to(tl.uint32, bitcast=True) >> shift).to(tl.uint16)
        bits = tl.where(col < H, x.to(tl.uint16, bitcast=True),
                        tl.where(wc < 2 * TOP_K, wb,
                                 tl.where(ic < 2 * TOP_K, ib, 0)))
        # Metadata halves can encode BF16 NaNs. Store integers, never convert.
        tl.store(out_ptr.to(tl.pointer_type(tl.uint16)) + row * WIDTH + col,
                 bits, col < WIDTH)

    @triton.jit
    def _filter_router_tokens_kernel(
        w_ptr, ids_ptr, out_w_ptr, out_ids_ptr,
        local_slot_ptr, replica_count_ptr, replica_rank_ptr,
        stride_w, stride_ids,
        SLOTS: tl.constexpr, TOP_K: tl.constexpr,
        START: tl.constexpr, COUNT: tl.constexpr,
        NUM_EXPERTS: tl.constexpr, USE_EPLB: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        slots = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        row, k = slots // TOP_K, slots % TOP_K
        ids = tl.load(ids_ptr + row * stride_ids + k, slots < SLOTS, -1)
        weights = tl.load(w_ptr + row * stride_w + k, slots < SLOTS, 0.0)
        if USE_EPLB:
            in_range = (slots < SLOTS) & (ids >= 0) & (ids < NUM_EXPERTS)
            safe_id = tl.where(in_range, ids, 0)
            local = tl.load(local_slot_ptr + safe_id, mask=in_range, other=-1)
            rc = tl.load(replica_count_ptr + safe_id, mask=in_range, other=1)
            rr = tl.load(replica_rank_ptr + safe_id, mask=in_range, other=-1)
            valid = in_range & (local >= 0) & ((row % rc) == rr)
        else:
            local = ids - START
            valid = (local >= 0) & (local < COUNT)
        tl.store(out_ids_ptr + slots, tl.where(valid, local, -1), slots < SLOTS)
        tl.store(out_w_ptr + slots, tl.where(valid, weights, 0.0), slots < SLOTS)

    @triton.jit
    def _ihc_pre_stage1_tiled(
        x_ptr,
        w_ptr,
        partial_ptr,
        M,
        K_TOTAL: tl.constexpr,
        HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARTIAL_STRIDE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        split_idx = tl.program_id(1)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_mask = m_offs < M
        k_offs = split_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K_TOTAL

        x = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * K_TOTAL + k_offs[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_sq = tl.sum(x * x, axis=1)

        out_base = partial_ptr + (m_offs.to(tl.int64) * NUM_SPLITS + split_idx) * PARTIAL_STRIDE
        tl.store(out_base, sum_sq, mask=m_mask)
        for c in tl.static_range(HC_MULT):
            wp = tl.load(w_ptr + c * K_TOTAL + k_offs, mask=k_mask, other=0.0)
            pm = tl.sum(x * wp[None, :], axis=1)
            tl.store(out_base + 1 + c, pm, mask=m_mask)
        for c in tl.static_range(HC_MULT):
            wq = tl.load(w_ptr + (HC_MULT + c) * K_TOTAL + k_offs, mask=k_mask, other=0.0)
            qm = tl.sum(x * wq[None, :], axis=1)
            tl.store(out_base + 1 + HC_POW2 + c, qm, mask=m_mask)


    @triton.jit
    def _ihc_post_and_pre_stage1_tiled(
        sub_ptr,
        x_ptr,
        post_prev_ptr,
        w_ptr,
        partial_ptr,
        num_valid_ptr,
        M,
        stride_sm, stride_sd,
        stride_xm, stride_xc, stride_xd,
        stride_pm, stride_pc,
        HIDDEN_SIZE: tl.constexpr,
        K_TOTAL: tl.constexpr,
        HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        PARTIAL_STRIDE: tl.constexpr,
        HAS_VALID_TOKENS: tl.constexpr,
    ):
        tl.static_assert(HIDDEN_SIZE % BLOCK_K == 0)
        split_idx = tl.program_id(1)
        splits_per_ch = HIDDEN_SIZE // BLOCK_K
        channel = split_idx // splits_per_ch
        d_offs = (split_idx % splits_per_ch) * BLOCK_K + tl.arange(0, BLOCK_K)
        k_offs = channel * HIDDEN_SIZE + d_offs
        rows = (tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
        row_mask = rows < M
        valid = row_mask
        if HAS_VALID_TOKENS:
            valid = valid & (rows < tl.load(num_valid_ptr).to(tl.int64))

        x_addr = (x_ptr + rows[:, None] * stride_xm + channel * stride_xc
                  + d_offs[None, :] * stride_xd)
        residual = tl.load(x_addr, mask=row_mask[:, None], other=0.0).to(tl.float32)
        sub = tl.load(
            sub_ptr + rows[:, None] * stride_sm + d_offs[None, :] * stride_sd,
            mask=valid[:, None], other=0.0,
        ).to(tl.float32)
        gate = tl.load(post_prev_ptr + rows * stride_pm + channel * stride_pc,
                       mask=valid, other=0.0).to(tl.float32)
        # Match the store/reload boundary between separate post and pre kernels.
        updated = (residual + gate[:, None] * sub).to(x_ptr.dtype.element_ty)
        tl.store(x_addr, updated, mask=valid[:, None])
        x = tl.where(valid[:, None], updated.to(tl.float32), residual)

        # The pre stage still processes padded rows, using their original carrier.
        out_base = partial_ptr + (rows * NUM_SPLITS + split_idx) * PARTIAL_STRIDE
        tl.store(out_base, tl.sum(x * x, axis=1), mask=row_mask)
        for c in tl.static_range(HC_MULT):
            wp = tl.load(w_ptr + c * K_TOTAL + k_offs)
            tl.store(out_base + 1 + c, tl.sum(x * wp[None, :], axis=1), mask=row_mask)
        for c in tl.static_range(HC_MULT):
            wq = tl.load(w_ptr + (HC_MULT + c) * K_TOTAL + k_offs)
            tl.store(out_base + 1 + HC_POW2 + c,
                     tl.sum(x * wq[None, :], axis=1), mask=row_mask)


    @triton.jit
    def _ihc_pre_stage2_rmsnorm(
        x_ptr,
        partial_ptr,
        scale_ptr,
        base_ptr,
        norm_w_ptr,
        out_ptr,
        post_ptr,
        HIDDEN_SIZE: tl.constexpr,
        K_TOTAL: tl.constexpr,
        HC_MULT: tl.constexpr,
        HC_POW2: tl.constexpr,
        NUM_SPLITS: tl.constexpr,
        PARTIAL_STRIDE: tl.constexpr,
        BLOCK_D: tl.constexpr,
        MAGNITUDE: tl.constexpr,
        NORM_EPS: tl.constexpr,
        HC_EPS: tl.constexpr,
        RMS_EPS: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        hc_idx = tl.arange(0, HC_POW2)
        hc_mask = hc_idx < HC_MULT

        partial_row = partial_ptr + tok * NUM_SPLITS * PARTIAL_STRIDE
        sum_sq = tl.zeros((), dtype=tl.float32)
        pre_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
        post_mix = tl.zeros((HC_POW2,), dtype=tl.float32)
        for s in tl.static_range(NUM_SPLITS):
            p = partial_row + s * PARTIAL_STRIDE
            sum_sq += tl.load(p)
            pre_mix += tl.load(p + 1 + hc_idx, mask=hc_mask, other=0.0)
            post_mix += tl.load(p + 1 + HC_POW2 + hc_idx, mask=hc_mask, other=0.0)

        inv_rms_hc = tl.rsqrt(sum_sq / K_TOTAL + NORM_EPS)
        pre_scale = tl.load(scale_ptr)
        post_scale = tl.load(scale_ptr + 1)
        pre_base = tl.load(base_ptr + hc_idx, mask=hc_mask, other=0.0)
        post_base = tl.load(base_ptr + HC_MULT + hc_idx, mask=hc_mask, other=0.0)
        pre = tl.sigmoid(pre_mix * inv_rms_hc * pre_scale + pre_base) + HC_EPS
        post = MAGNITUDE * tl.sigmoid(post_mix * inv_rms_hc * post_scale + post_base) + HC_EPS
        tl.store(post_ptr + tok * HC_MULT + hc_idx, post, mask=hc_mask)

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HIDDEN_SIZE
        x_row = x_ptr + tok * K_TOTAL
        red = tl.zeros((BLOCK_D,), dtype=tl.float32)
        for c in tl.static_range(HC_MULT):
            ch = tl.load(x_row + c * HIDDEN_SIZE + d_offs, mask=d_mask, other=0.0).to(tl.float32)
            g = tl.sum(tl.where(hc_idx == c, pre, 0.0), axis=0)
            red += g * ch
        red_bf16 = red.to(out_ptr.dtype.element_ty).to(tl.float32)
        var = tl.sum(red_bf16 * red_bf16, axis=0) / HIDDEN_SIZE
        inv_rms = tl.rsqrt(var + RMS_EPS)
        nw = tl.load(norm_w_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        out = (red_bf16 * inv_rms * nw).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + tok * HIDDEN_SIZE + d_offs, out, mask=d_mask)


    @triton.jit
    def _hy4_router_topk_kernel(
        logits_ptr,
        bias_ptr,
        valid_mask_ptr,
        out_weights_ptr,
        out_indices_ptr,
        local_slot_ptr,
        replica_count_ptr,
        replica_rank_ptr,
        stride_ls,
        stride_lm,
        stride_wm,
        stride_im,
        routed_scaling_factor,
        expert_start,
        num_local_experts,
        NUM_EXPERTS: tl.constexpr,
        BLOCK_E: tl.constexpr,
        TOP_K: tl.constexpr,
        TOP_K_POW2: tl.constexpr,
        NORM_TOPK_PROB: tl.constexpr,
        FILTER_LOCAL: tl.constexpr,
        HAS_VALID_MASK: tl.constexpr,
        SPLIT_K: tl.constexpr,
        USE_EPLB: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        k_offs = tl.arange(0, TOP_K_POW2)
        k_mask = k_offs < TOP_K

        if HAS_VALID_MASK:
            is_valid = tl.load(valid_mask_ptr + row) != 0
            if not is_valid:
                tl.store(
                    out_weights_ptr + row * stride_wm + k_offs,
                    0.0,
                    mask=k_mask,
                )
                pad_id = -1 if FILTER_LOCAL else 0
                tl.store(
                    out_indices_ptr + row * stride_im + k_offs,
                    pad_id,
                    mask=k_mask,
                )
                return

        e_offs = tl.arange(0, BLOCK_E)
        e_mask = e_offs < NUM_EXPERTS
        if SPLIT_K == 1:
            lg = tl.load(
                logits_ptr + row * stride_lm + e_offs,
                mask=e_mask,
                other=-1e38,
            ).to(tl.float32)
        else:
            lg = tl.zeros((BLOCK_E,), dtype=tl.float32)
            for s in tl.static_range(SPLIT_K):
                lg += tl.load(
                    logits_ptr + s * stride_ls + row * stride_lm + e_offs,
                    mask=e_mask,
                    other=0.0,
                ).to(tl.float32)
            lg = tl.where(e_mask, lg, -1e38)
        scores = tl.sigmoid(lg)
        bias = tl.load(bias_ptr + e_offs, mask=e_mask, other=0.0).to(tl.float32)
        sel = tl.where(e_mask, scores + bias, -1e38)

        # Iteratively extract top-K in registers (exact tie-break to lowest id).
        sum_w = tl.zeros((), dtype=tl.float32)
        for k in tl.static_range(TOP_K):
            best_idx = tl.argmax(sel, axis=0).to(tl.int32)
            best_score = tl.sum(
                tl.where(e_offs == best_idx, scores, 0.0), axis=0
            )
            sel = tl.where(e_offs == best_idx, -1e38, sel)
            sum_w += best_score
            if FILTER_LOCAL:
                if USE_EPLB:
                    slot = tl.load(local_slot_ptr + best_idx)
                    rc = tl.load(replica_count_ptr + best_idx)
                    rr = tl.load(replica_rank_ptr + best_idx)
                    is_local = (slot >= 0) & ((row % rc) == rr)
                    stored_id = tl.where(is_local, slot, -1)
                else:
                    local_id = best_idx - expert_start
                    is_local = (local_id >= 0) & (local_id < num_local_experts)
                    stored_id = tl.where(is_local, local_id, -1)
            else:
                stored_id = best_idx
            tl.store(out_indices_ptr + row * stride_im + k, stored_id)
            tl.store(out_weights_ptr + row * stride_wm + k, best_score)

        raw_w = tl.load(
            out_weights_ptr + row * stride_wm + k_offs, mask=k_mask, other=0.0
        )
        if NORM_TOPK_PROB:
            w = raw_w / (sum_w + 1e-20) * routed_scaling_factor
        else:
            w = raw_w * routed_scaling_factor
        if FILTER_LOCAL:
            ids = tl.load(
                out_indices_ptr + row * stride_im + k_offs,
                mask=k_mask,
                other=-1,
            )
            w = tl.where(ids >= 0, w, 0.0)
        tl.store(out_weights_ptr + row * stride_wm + k_offs, w, mask=k_mask)

    @triton.jit
    def _interleaved_rope_q_and_kv_kernel(
        q_rope_ptr,
        kv_a_ptr,
        kv_norm_w_ptr,
        cos_ptr,
        sin_ptr,
        q_out_ptr,
        new_kv_ptr,
        stride_qn,
        stride_qh,
        stride_qd,
        stride_kvn,
        stride_cn,
        stride_sn,
        stride_qon,
        stride_qoh,
        stride_out_kvn,
        eps,
        H_LOCAL: tl.constexpr,
        KV_LORA: tl.constexpr,
        HALF_ROPE: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        half_offs = tl.arange(0, HALF_ROPE)
        even_offs = half_offs * 2
        odd_offs = even_offs + 1

        c = tl.load(cos_ptr + n * stride_cn + half_offs).to(tl.float32)
        s = tl.load(sin_ptr + n * stride_sn + half_offs).to(tl.float32)

        # 1. Interleaved RoPE on q_rope [N, H_LOCAL, 2*HALF_ROPE] -> contiguous q_out
        q_row = q_rope_ptr + n * stride_qn
        qo_row = q_out_ptr + n * stride_qon
        for h in range(H_LOCAL):
            qh = q_row + h * stride_qh
            x1 = tl.load(qh + even_offs * stride_qd).to(tl.float32)
            x2 = tl.load(qh + odd_offs * stride_qd).to(tl.float32)
            y1 = (x1 * c - x2 * s).to(q_out_ptr.dtype.element_ty)
            y2 = (x2 * c + x1 * s).to(q_out_ptr.dtype.element_ty)
            qoh = qo_row + h * stride_qoh
            tl.store(qoh + even_offs, y1)
            tl.store(qoh + odd_offs, y2)

        # 2. RMSNorm on kv_a [N, :KV_LORA] -> new_kv [N, :KV_LORA]
        kv_row = kv_a_ptr + n * stride_kvn
        out_kv_row = new_kv_ptr + n * stride_out_kvn
        kv_offs = tl.arange(0, KV_LORA)
        x_kv = tl.load(kv_row + kv_offs).to(tl.float32)
        var = tl.sum(x_kv * x_kv, axis=0) / KV_LORA
        inv_rms = tl.rsqrt(var + eps)
        w = tl.load(kv_norm_w_ptr + kv_offs).to(tl.float32)
        c_kv = (x_kv * inv_rms * w).to(new_kv_ptr.dtype.element_ty)
        tl.store(out_kv_row + kv_offs, c_kv)

        # 3. Interleaved RoPE on k_rope [N, KV_LORA:] -> new_kv [N, KV_LORA:]
        k1 = tl.load(kv_row + KV_LORA + even_offs).to(tl.float32)
        k2 = tl.load(kv_row + KV_LORA + odd_offs).to(tl.float32)
        kr1 = (k1 * c - k2 * s).to(new_kv_ptr.dtype.element_ty)
        kr2 = (k2 * c + k1 * s).to(new_kv_ptr.dtype.element_ty)
        tl.store(out_kv_row + KV_LORA + even_offs, kr1)
        tl.store(out_kv_row + KV_LORA + odd_offs, kr2)

    @triton.jit
    def _sigmoid_gate_kernel(
        ov_ptr, gate_ptr, out_ptr,
        stride_on, stride_oh, stride_ov, stride_gn, stride_gv, stride_outn,
        V_DIM: tl.constexpr, BLOCK_V: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        v = tl.arange(0, BLOCK_V)
        mask = v < V_DIM
        col = h * V_DIM + v
        ov = tl.load(ov_ptr + n * stride_on + h * stride_oh + v * stride_ov,
                     mask=mask, other=0.0).to(tl.float32)
        gate = tl.load(gate_ptr + n * stride_gn + col * stride_gv,
                       mask=mask, other=0.0).to(tl.float32)
        gated = (ov * tl.sigmoid(gate)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + n * stride_outn + col, gated, mask=mask)

    @triton.jit
    def _sink_sigmoid_gate_kernel(
        ov_ptr,
        lse_ptr,
        sink_ptr,
        gate_ptr,
        out_ptr,
        stride_on,
        stride_oh,
        stride_ov,
        stride_ln,
        stride_lh,
        stride_gn,
        stride_outn,
        V_DIM: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        v_offs = tl.arange(0, BLOCK_V)
        v_mask = v_offs < V_DIM

        lse_val = tl.load(lse_ptr + n * stride_ln + h * stride_lh).to(tl.float32)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        sink_scale = tl.sigmoid(lse_val - sink_val)

        ov = tl.load(
            ov_ptr + n * stride_on + h * stride_oh + v_offs * stride_ov,
            mask=v_mask,
            other=0.0,
        ).to(tl.float32)
        gl = tl.load(
            gate_ptr + n * stride_gn + (h * V_DIM + v_offs),
            mask=v_mask,
            other=0.0,
        ).to(tl.float32)
        gated = (ov * sink_scale * tl.sigmoid(gl)).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + n * stride_outn + (h * V_DIM + v_offs),
            gated,
            mask=v_mask,
        )

    @triton.jit
    def _silu_mul_packed_kernel(
        gu_ptr,
        out_ptr,
        stride_gun,
        stride_outn,
        I_DIM,
        BLOCK_I: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        bi = tl.program_id(1)
        offs = bi * BLOCK_I + tl.arange(0, BLOCK_I)
        mask = offs < I_DIM
        row = gu_ptr + n * stride_gun
        g = tl.load(row + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(row + I_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        y = (g * tl.sigmoid(g) * u).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + n * stride_outn + offs, y, mask=mask)


def router_metadata_columns(top_k: int) -> int:
    """FP32 weights + int32 ids, padded to a 16-byte collective boundary."""
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    return ((4 * top_k + 7) // 8) * 8


def _router_split_k(k: int) -> int:
    """Fixed K-split factor depending solely on K (never on batch size M)."""
    return 8 if (k >= 1024 and k % 512 == 0) else 1


def _hy4_router_logits_partials(x: torch.Tensor, weight: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Compute fixed-order BF16->FP32 router GEMM partials ``[SPLIT_K, M, E]``."""
    m, k = x.shape
    e = weight.shape[0]
    split_k = _router_split_k(k)
    k_split = k // split_k
    block_e = 16 if split_k > 1 else 32
    partials = torch.empty((split_k, m, e), dtype=torch.float32, device=x.device)
    if m:
        _router_logits_kernel[(triton.cdiv(m, 16), triton.cdiv(e, block_e), split_k)](
            x, weight, partials, m, x.stride(0), x.stride(1), weight.stride(0), weight.stride(1),
            E=e, K=k, K_SPLIT=k_split, BLOCK_M=16, BLOCK_E=block_e, BLOCK_K=64,
            num_warps=4, num_stages=3,
        )
    return partials, split_k


def hy4_router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """BF16 GEMM with FP32 output and a batch-size-independent reduction order.

    Routing before/after a gather must use the same algorithm: a library GEMM
    may select different split-K reductions for different numbers of rows.
    """
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]
            or weight.shape[0] <= 0 or weight.shape[1] <= 0):
        raise ValueError("Incompatible router input and weight shapes")
    if x.device != weight.device:
        raise ValueError("Router input and weight must share a device")
    if not x.is_cuda:
        return torch.nn.functional.linear(x.float(), weight.float())
    if not HAS_TRITON or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("The CUDA router requires Triton and BF16 inputs/weights")
    m = x.shape[0]
    e = weight.shape[0]
    partials, split_k = _hy4_router_logits_partials(x, weight)
    if split_k == 1:
        return partials.squeeze(0)
    out = torch.empty((m, e), dtype=torch.float32, device=x.device)
    if m:
        _router_logits_reduce_kernel[(m,)](
            partials, out, m, E=e, SPLIT_K=split_k,
            BLOCK_E=max(2, triton.next_power_of_2(e)),
            num_warps=4,
        )
    return out


def fused_hy4_router_gemm_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    expert_start: Optional[int] = None,
    num_local_experts: Optional[int] = None,
    valid_mask: Optional[torch.Tensor] = None,
    eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused fixed-order Split-K router GEMM + sigmoid/bias/top-k/renorm (+ EP filter)."""
    if (x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]
            or weight.shape[0] <= 0 or weight.shape[1] <= 0):
        raise ValueError("Incompatible router input and weight shapes")
    if x.device != weight.device:
        raise ValueError("Router input and weight must share a device")
    e = weight.shape[0]
    if (
        not HAS_TRITON
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or e > 512
        or top_k > 32
    ):
        logits = (
            hy4_router_logits(x, weight)
            if (x.is_cuda and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16)
            else torch.nn.functional.linear(x.float(), weight.float())
        )
        return fused_hy4_router_topk(
            logits,
            bias,
            top_k=top_k,
            norm_topk_prob=norm_topk_prob,
            routed_scaling_factor=routed_scaling_factor,
            expert_start=expert_start,
            num_local_experts=num_local_experts,
            valid_mask=valid_mask,
            eplb_tables=eplb_tables,
        )
    partials, split_k = _hy4_router_logits_partials(x, weight)
    return _fused_hy4_router_topk_cuda(
        partials,
        bias,
        split_k=split_k,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        expert_start=expert_start,
        num_local_experts=num_local_experts,
        valid_mask=valid_mask,
        eplb_tables=eplb_tables,
    )


def pack_router_tokens(x, weights, ids):
    """Pack tokens and routing metadata without converting any metadata bits."""
    if (x.ndim != 2 or weights.ndim != 2 or ids.shape != weights.shape
            or weights.shape[0] != x.shape[0]):
        raise ValueError("Incompatible token/routing shapes")
    if x.dtype != torch.bfloat16 or weights.dtype != torch.float32 or ids.dtype != torch.int32:
        raise ValueError("Packing requires BF16 tokens, FP32 weights and int32 ids")
    if any(t.device != x.device or t.stride(1) != 1 for t in (x, weights, ids)):
        raise ValueError("Packing requires one device and contiguous columns")
    m, h = x.shape
    top_k = weights.shape[1]
    if h <= 0 or h % 8:
        raise ValueError("Packed token width must be aligned to 16 bytes")
    width = h + router_metadata_columns(top_k)
    out = torch.empty((m, width), dtype=x.dtype, device=x.device)
    if not x.is_cuda:
        bits = out.view(torch.int16)
        bits.zero_()
        bits[:, :h].copy_(x.view(torch.int16))
        bits[:, h:h + 2 * top_k].copy_(weights.view(torch.int16))
        bits[:, h + 2 * top_k:h + 4 * top_k].copy_(ids.view(torch.int16))
    elif m:
        if not HAS_TRITON:
            raise RuntimeError("CUDA routing metadata packing requires Triton")
        _pack_router_tokens_kernel[(m, triton.cdiv(width, 256))](
            x, weights, ids, out, x.stride(0), weights.stride(0), ids.stride(0),
            H=h, TOP_K=top_k, WIDTH=width, BLOCK=256,
        )
    return out


def unpack_router_tokens(
    packed,
    hidden_size,
    top_k,
    *,
    expert_start,
    num_local_experts,
    eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
):
    """Return a zero-copy token view and locally filtered routing metadata."""
    width = hidden_size + router_metadata_columns(top_k)
    if (packed.ndim != 2 or packed.shape[1] != width or hidden_size <= 0 or hidden_size % 8
            or packed.dtype != torch.bfloat16 or not packed.is_contiguous()):
        raise ValueError("Invalid packed routing buffer")
    if expert_start < 0 or num_local_experts <= 0:
        raise ValueError("Invalid local expert range")
    tokens = packed[:, :hidden_size]
    w = packed[:, hidden_size:hidden_size + 2 * top_k].view(torch.float32)
    ids = packed[:, hidden_size + 2 * top_k:hidden_size + 4 * top_k].view(torch.int32)
    use_eplb = eplb_tables is not None
    if use_eplb:
        local_slot, replica_count, replica_rank = eplb_tables
        num_e = int(local_slot.shape[0])
    else:
        local_slot = replica_count = replica_rank = ids
        num_e = 0
    if not packed.is_cuda:
        if use_eplb:
            in_range = (ids >= 0) & (ids < num_e)
            safe_id = torch.where(in_range, ids, 0).long()
            slot = local_slot[safe_id]
            rc = replica_count[safe_id]
            rr = replica_rank[safe_id]
            rows = torch.arange(ids.shape[0], dtype=torch.int32, device=ids.device).unsqueeze(1)
            valid = in_range & (slot >= 0) & ((rows % rc) == rr)
            return tokens, torch.where(valid, w, 0.0), torch.where(valid, slot, -1)
        local = ids - expert_start
        valid = (local >= 0) & (local < num_local_experts)
        return tokens, torch.where(valid, w, 0.0), torch.where(valid, local, -1)
    if not HAS_TRITON:
        raise RuntimeError("CUDA routing metadata unpacking requires Triton")
    out_w = torch.empty(w.shape, dtype=torch.float32, device=packed.device)
    out_ids = torch.empty(ids.shape, dtype=torch.int32, device=packed.device)
    if ids.numel():
        _filter_router_tokens_kernel[(triton.cdiv(ids.numel(), 256),)](
            w, ids, out_w, out_ids,
            local_slot, replica_count, replica_rank,
            w.stride(0), ids.stride(0),
            SLOTS=ids.numel(), TOP_K=top_k, START=expert_start, COUNT=num_local_experts,
            NUM_EXPERTS=num_e, USE_EPLB=use_eplb, BLOCK=256,
        )
    return tokens, out_w, out_ids


def fused_ihc_pre_rmsnorm(
    x: torch.Tensor,
    hc_weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    magnitude: float,
    hc_eps: float,
    ihc_norm_eps: float,
    rms_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reduce ``[tokens, hc, hidden]`` and normalize, preserving the BF16 boundary.

    iHC mixes, gates, variance and RMS scaling stay FP32. The channel sum
    rounds to the carrier dtype *before* computing the second RMS variance,
    exactly as separate ``HyV4HCPre`` and ``HyV4RMSNorm`` calls do.
    """
    if x.ndim != 3:
        raise ValueError("iHC expects [tokens, hc, hidden]")
    m, hc, hidden = x.shape
    k_total = hc * hidden
    if (hc_weight.shape != (2 * hc, k_total)
            or hc_scale.shape != (2,) or hc_base.shape != (2 * hc,)
            or norm_weight.shape != (hidden,)):
        raise ValueError("iHC/RMSNorm weight shapes do not match the carrier")
    if any(t.dtype != torch.float32 for t in (hc_weight, hc_scale, hc_base)):
        raise ValueError("iHC weights, scale and base must be FP32")
    if any(t.device != x.device for t in (hc_weight, hc_scale, hc_base, norm_weight)):
        raise ValueError("iHC/RMSNorm tensors must share a device")
    if not HAS_TRITON or not x.is_cuda:
        _warn_ihc_eager("Triton unavailable" if not HAS_TRITON else "non-CUDA input")
        flat = x.flatten(1).float()
        inv_rms = torch.rsqrt(flat.square().mean(-1, keepdim=True) + ihc_norm_eps)
        mixes = torch.nn.functional.linear(flat, hc_weight) * inv_rms
        pre = torch.sigmoid(mixes[:, :hc] * hc_scale[0] + hc_base[:hc]) + hc_eps
        post = magnitude * torch.sigmoid(
            mixes[:, hc:] * hc_scale[1] + hc_base[hc:]
        ) + hc_eps
        reduced = torch.sum(pre.unsqueeze(-1) * x.float(), dim=1).to(x.dtype).float()
        variance = reduced.pow(2).mean(-1, keepdim=True)
        normalized = reduced * torch.rsqrt(variance + rms_eps)
        return (norm_weight.float() * normalized).to(x.dtype), post

    hc_pow2 = triton.next_power_of_2(hc)
    num_splits = triton.cdiv(k_total, 1024)
    partial_stride = 1 + 2 * hc_pow2
    partial = torch.empty((m, num_splits, partial_stride), dtype=torch.float32, device=x.device)
    out = torch.empty((m, hidden), dtype=x.dtype, device=x.device)
    post = torch.empty((m, hc), dtype=torch.float32, device=x.device)
    if m == 0:
        return out, post
    x = x.contiguous()
    block_m = 8 if m <= 8 else 16
    _ihc_pre_stage1_tiled[(triton.cdiv(m, block_m), num_splits)](
        x, hc_weight.contiguous(), partial, m,
        K_TOTAL=k_total, HC_MULT=hc, HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits, BLOCK_M=block_m, BLOCK_K=1024,
        PARTIAL_STRIDE=partial_stride, num_warps=8, enable_fp_fusion=False,
    )
    _ihc_pre_stage2_rmsnorm[(m,)](
        x, partial, hc_scale.contiguous(), hc_base.contiguous(),
        norm_weight.contiguous(), out, post,
        HIDDEN_SIZE=hidden, K_TOTAL=k_total, HC_MULT=hc, HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride,
        BLOCK_D=triton.next_power_of_2(hidden), MAGNITUDE=float(magnitude),
        NORM_EPS=float(ihc_norm_eps), HC_EPS=float(hc_eps), RMS_EPS=float(rms_eps),
        num_warps=8, enable_fp_fusion=False,
    )
    return out, post


def fused_ihc_post_and_pre_rmsnorm(
    sub_out: torch.Tensor,
    x: torch.Tensor,
    post_prev: torch.Tensor,
    hc_weight: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    magnitude: float,
    hc_eps: float,
    ihc_norm_eps: float,
    rms_eps: float,
    num_valid_tokens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Update the iHC carrier in place, then reduce and normalize every row.

    Equivalent to in-place ``hy4_hc_post`` followed by ``fused_ihc_pre_rmsnorm``.
    The post update rounds to the carrier dtype before either pre reduction.
    ``num_valid_tokens`` masks only the update, never the pre/RMSNorm outputs;
    it is a scalar or one-element int32/int64 tensor on the carrier's device.
    """
    if x.ndim != 3:
        raise ValueError("iHC expects [tokens, hc, hidden]")
    m, hc, hidden = x.shape
    k_total = hc * hidden
    if hc <= 0 or hidden <= 0:
        raise ValueError("iHC channel and hidden dimensions must be positive")
    if sub_out.shape != (m, hidden) or post_prev.shape != (m, hc):
        raise ValueError("iHC sub_out/post_prev shapes do not match the carrier")
    if (hc_weight.shape != (2 * hc, k_total)
            or hc_scale.shape != (2,) or hc_base.shape != (2 * hc,)
            or norm_weight.shape != (hidden,)):
        raise ValueError("iHC/RMSNorm weight shapes do not match the carrier")
    if any(t.dtype != torch.float32 for t in (post_prev, hc_weight, hc_scale, hc_base)):
        raise ValueError("iHC post gates, weights, scale and base must be FP32")
    float_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    if x.dtype not in float_dtypes or sub_out.dtype != x.dtype:
        raise ValueError("iHC carrier and sub_out must share a BF16, FP16 or FP32 dtype")
    if norm_weight.dtype not in float_dtypes:
        raise ValueError("iHC RMSNorm weight must be BF16, FP16 or FP32")
    if any(t.device != x.device for t in
           (sub_out, post_prev, hc_weight, hc_scale, hc_base, norm_weight)):
        raise ValueError("iHC/RMSNorm tensors must share a device")
    if num_valid_tokens is not None:
        if (not isinstance(num_valid_tokens, torch.Tensor)
                or num_valid_tokens.ndim > 1 or num_valid_tokens.numel() != 1
                or num_valid_tokens.dtype not in (torch.int32, torch.int64)
                or num_valid_tokens.device != x.device):
            raise ValueError("num_valid_tokens must be a scalar or one-element int32/int64 "
                             "tensor on the carrier device")

    if not HAS_TRITON or not x.is_cuda:
        _warn_ihc_eager("Triton unavailable" if not HAS_TRITON else "non-CUDA input")
        updated = (x.float() + post_prev.unsqueeze(-1) * sub_out.float().unsqueeze(1)).to(x.dtype)
        if num_valid_tokens is not None:
            valid = (torch.arange(m, device=x.device) < num_valid_tokens).view(-1, 1, 1)
            updated = torch.where(valid, updated, x)
        x.copy_(updated)
        return fused_ihc_pre_rmsnorm(
            x, hc_weight, hc_scale, hc_base, norm_weight,
            magnitude=magnitude, hc_eps=hc_eps, ihc_norm_eps=ihc_norm_eps, rms_eps=rms_eps,
        )

    # A tile belongs to one channel, including for small/nonstandard hidden sizes.
    block_k = min(256, hidden & -hidden)
    hc_pow2 = triton.next_power_of_2(hc)
    num_splits = k_total // block_k
    partial_stride = 1 + 2 * hc_pow2
    out = torch.empty((m, hidden), dtype=x.dtype, device=x.device)
    post = torch.empty((m, hc), dtype=torch.float32, device=x.device)
    if m == 0:
        return out, post
    partial = torch.empty((m, num_splits, partial_stride), dtype=torch.float32, device=x.device)
    block_m = 8 if m <= 8 else 16
    _ihc_post_and_pre_stage1_tiled[(triton.cdiv(m, block_m), num_splits)](
        sub_out, x, post_prev, hc_weight.contiguous(), partial,
        num_valid_tokens if num_valid_tokens is not None else x, m,
        sub_out.stride(0), sub_out.stride(1), x.stride(0), x.stride(1), x.stride(2),
        post_prev.stride(0), post_prev.stride(1),
        HIDDEN_SIZE=hidden, K_TOTAL=k_total, HC_MULT=hc, HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits, BLOCK_M=block_m, BLOCK_K=block_k,
        PARTIAL_STRIDE=partial_stride, HAS_VALID_TOKENS=num_valid_tokens is not None,
        num_warps=4, enable_fp_fusion=False,
    )
    _ihc_pre_stage2_rmsnorm[(m,)](
        x.contiguous(), partial, hc_scale.contiguous(), hc_base.contiguous(),
        norm_weight.contiguous(), out, post,
        HIDDEN_SIZE=hidden, K_TOTAL=k_total, HC_MULT=hc, HC_POW2=hc_pow2,
        NUM_SPLITS=num_splits, PARTIAL_STRIDE=partial_stride,
        BLOCK_D=triton.next_power_of_2(hidden), MAGNITUDE=float(magnitude),
        NORM_EPS=float(ihc_norm_eps), HC_EPS=float(hc_eps), RMS_EPS=float(rms_eps),
        num_warps=8, enable_fp_fusion=False,
    )
    return out, post


def fused_hy4_router_topk(
    logits: torch.Tensor,
    bias: torch.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    expert_start: Optional[int] = None,
    num_local_experts: Optional[int] = None,
    valid_mask: Optional[torch.Tensor] = None,
    eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 sigmoid + selection bias + top-k + renorm (+ optional EP filter)."""
    m, num_experts = logits.shape
    filter_local = (
        (expert_start is not None and num_local_experts is not None)
        or eplb_tables is not None
    )
    if (
        not HAS_TRITON
        or not logits.is_cuda
        or num_experts > 512
        or top_k > 32
    ):
        scores = torch.sigmoid(logits.float())
        biased = scores + bias.float().unsqueeze(0)
        _, topk_indices = torch.topk(biased, k=top_k, dim=-1)
        topk_weights = scores.gather(-1, topk_indices)
        if norm_topk_prob:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
        topk_weights = topk_weights * float(routed_scaling_factor)
        if filter_local:
            if eplb_tables is not None:
                local_slot, replica_count, replica_rank = eplb_tables
                slot = local_slot[topk_indices]
                rc = replica_count[topk_indices]
                rr = replica_rank[topk_indices]
                rows = torch.arange(m, dtype=torch.int32, device=logits.device).unsqueeze(1)
                local_mask = (slot >= 0) & ((rows % rc) == rr)
                local_ids = slot
            else:
                local_ids = topk_indices - int(expert_start)
                local_mask = (local_ids >= 0) & (local_ids < int(num_local_experts))
            if valid_mask is not None:
                local_mask = local_mask & valid_mask.bool().unsqueeze(-1)
            topk_indices = torch.where(
                local_mask, local_ids, torch.full_like(local_ids, -1)
            ).to(torch.int32)
            topk_weights = topk_weights * local_mask.to(topk_weights.dtype)
        elif valid_mask is not None:
            vm = valid_mask.bool().unsqueeze(-1)
            topk_weights = topk_weights * vm.to(topk_weights.dtype)
        return topk_weights, topk_indices

    if logits.stride(1) != 1:
        raise ValueError("Router logits must have contiguous columns")
    return _fused_hy4_router_topk_cuda(
        logits.unsqueeze(0),
        bias,
        split_k=1,
        top_k=top_k,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
        expert_start=expert_start,
        num_local_experts=num_local_experts,
        valid_mask=valid_mask,
        eplb_tables=eplb_tables,
    )


def _fused_hy4_router_topk_cuda(
    logits_or_partials: torch.Tensor,
    bias: torch.Tensor,
    *,
    split_k: int,
    top_k: int,
    norm_topk_prob: bool,
    routed_scaling_factor: float,
    expert_start: Optional[int] = None,
    num_local_experts: Optional[int] = None,
    valid_mask: Optional[torch.Tensor] = None,
    eplb_tables: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    _, m, num_experts = logits_or_partials.shape
    use_eplb = eplb_tables is not None
    filter_local = (
        (expert_start is not None and num_local_experts is not None)
        or use_eplb
    )
    bias_c = bias.contiguous()
    out_w = torch.empty((m, top_k), dtype=torch.float32, device=logits_or_partials.device)
    idx_dtype = torch.int32 if filter_local else torch.int64
    out_i = torch.empty((m, top_k), dtype=idx_dtype, device=logits_or_partials.device)
    has_vm = valid_mask is not None
    if has_vm and (valid_mask.shape != (m,) or valid_mask.stride(0) != 1):
        raise ValueError("Router valid_mask must be a contiguous row mask")
    vm_tensor = valid_mask if has_vm else out_i

    if m == 0:
        return out_w, out_i

    if use_eplb:
        local_slot, replica_count, replica_rank = eplb_tables
    else:
        local_slot = replica_count = replica_rank = out_i

    block_e = max(2, triton.next_power_of_2(num_experts))
    top_k_pow2 = max(2, triton.next_power_of_2(top_k))
    _hy4_router_topk_kernel[(m,)](
        logits_or_partials,
        bias_c,
        vm_tensor,
        out_w,
        out_i,
        local_slot,
        replica_count,
        replica_rank,
        logits_or_partials.stride(0),
        logits_or_partials.stride(1),
        out_w.stride(0),
        out_i.stride(0),
        float(routed_scaling_factor),
        int(expert_start) if (expert_start is not None) else 0,
        int(num_local_experts) if (num_local_experts is not None) else 0,
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        TOP_K=top_k,
        TOP_K_POW2=top_k_pow2,
        NORM_TOPK_PROB=bool(norm_topk_prob),
        FILTER_LOCAL=filter_local,
        HAS_VALID_MASK=has_vm,
        SPLIT_K=split_k,
        USE_EPLB=use_eplb,
        num_warps=4 if split_k > 1 else 1,
    )
    return out_w, out_i


def fused_interleaved_rope_q_and_kv(
    q_rope: torch.Tensor,
    kv_a_raw: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused interleaved RoPE for ``q_rope`` + ``kv_a_layernorm`` + ``k_rope``."""
    n, h_local, rope_dim = q_rope.shape
    kv_lora = int(kv_norm_weight.shape[0])
    half_rope = rope_dim // 2
    assert (
        HAS_TRITON
        and q_rope.is_cuda
        and kv_a_raw.is_cuda
        and (kv_lora & (kv_lora - 1)) == 0
        and (half_rope & (half_rope - 1)) == 0
        and kv_a_raw.shape == (n, kv_lora + rope_dim)
    )
    if any(t.stride(-1) != 1 for t in (kv_a_raw, cos, sin)):
        raise ValueError("RoPE inputs must have contiguous columns")
    q_out = torch.empty((n, h_local, rope_dim), dtype=q_rope.dtype, device=q_rope.device)
    new_kv = torch.empty(
        (n, kv_lora + rope_dim), dtype=kv_a_raw.dtype, device=kv_a_raw.device
    )
    _interleaved_rope_q_and_kv_kernel[(n,)](
        q_rope,
        kv_a_raw,
        kv_norm_weight.contiguous(),
        cos,
        sin,
        q_out,
        new_kv,
        q_rope.stride(0),
        q_rope.stride(1),
        q_rope.stride(2),
        kv_a_raw.stride(0),
        cos.stride(0),
        sin.stride(0),
        q_out.stride(0),
        q_out.stride(1),
        new_kv.stride(0),
        float(eps),
        H_LOCAL=h_local,
        KV_LORA=kv_lora,
        HALF_ROPE=half_rope,
        num_warps=4,
    )
    return q_out, new_kv


def fused_sigmoid_gate(o_v: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Gate strided [N, H, V] attention values directly into contiguous [N, H * V]."""
    n, h_local, v_dim = o_v.shape
    if gate_logits.shape != (n, h_local * v_dim) or gate_logits.device != o_v.device:
        raise ValueError("Gate logits must have shape (N, H * V) on the attention device")
    if not HAS_TRITON or not o_v.is_cuda:
        gate = torch.sigmoid(gate_logits.float()).reshape(o_v.shape)
        return (o_v.float() * gate).to(o_v.dtype).reshape(n, h_local * v_dim)
    out = torch.empty(gate_logits.shape, dtype=o_v.dtype, device=o_v.device)
    if out.numel():
        _sigmoid_gate_kernel[(n, h_local)](
            o_v, gate_logits, out, *o_v.stride(), *gate_logits.stride(), out.stride(0),
            V_DIM=v_dim, BLOCK_V=max(16, triton.next_power_of_2(v_dim)), num_warps=4,
        )
    return out


def fused_sink_sigmoid_gate(
    o_v: torch.Tensor,
    lse_nh: torch.Tensor,
    sink: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused FP32 learnable sink + pre-``o_proj`` elementwise sigmoid gate."""
    n, h_local, v_dim = o_v.shape
    if gate_logits.shape != (n, h_local * v_dim) or gate_logits.stride(1) != 1:
        raise ValueError("Gate logits must have shape (N, H * V) with contiguous columns")
    out = torch.empty((n, h_local * v_dim), dtype=o_v.dtype, device=o_v.device)
    block_v = max(16, triton.next_power_of_2(v_dim))
    _sink_sigmoid_gate_kernel[(n, h_local)](
        o_v,
        lse_nh,
        sink.contiguous(),
        gate_logits,
        out,
        o_v.stride(0),
        o_v.stride(1),
        o_v.stride(2),
        lse_nh.stride(0),
        lse_nh.stride(1),
        gate_logits.stride(0),
        out.stride(0),
        V_DIM=v_dim,
        BLOCK_V=block_v,
        num_warps=4,
    )
    return out


def fused_silu_mul_packed(gu: torch.Tensor) -> torch.Tensor:
    """Fused FP32 SiLU(gate) * up over a packed ``[N, 2*I]`` projection."""
    n, two_i = gu.shape
    i_dim = two_i // 2
    if not HAS_TRITON or not gu.is_cuda:
        g, u = gu[:, :i_dim], gu[:, i_dim:]
        return (torch.nn.functional.silu(g.float()) * u.float()).to(gu.dtype)
    gu_c = gu.contiguous()
    out = torch.empty((n, i_dim), dtype=gu.dtype, device=gu.device)
    block_i = 256
    grid = (n, triton.cdiv(i_dim, block_i))
    _silu_mul_packed_kernel[grid](
        gu_c,
        out,
        gu_c.stride(0),
        out.stride(0),
        i_dim,
        BLOCK_I=block_i,
        num_warps=4,
    )
    return out
