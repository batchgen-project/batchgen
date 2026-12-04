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
  - ``fused_sink_sigmoid_gate``: FP32 learnable-sink softmax rescaling fused
    with pre-``o_proj`` elementwise sigmoid gating.
  - ``fused_silu_mul_packed``: FP32 SiLU * up activation over a packed
    ``[gate; up]`` projection (shared expert).
"""

from __future__ import annotations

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


if HAS_TRITON:

    @triton.jit
    def _hy4_router_topk_kernel(
        logits_ptr,
        bias_ptr,
        valid_mask_ptr,
        out_weights_ptr,
        out_indices_ptr,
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
        lg = tl.load(
            logits_ptr + row * stride_lm + e_offs,
            mask=e_mask,
            other=-1e38,
        ).to(tl.float32)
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
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 sigmoid + selection bias + top-k + renorm (+ optional EP filter)."""
    m, num_experts = logits.shape
    filter_local = expert_start is not None and num_local_experts is not None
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
            local_ids = topk_indices - int(expert_start)
            local_mask = (local_ids >= 0) & (local_ids < int(num_local_experts))
            if valid_mask is not None:
                local_mask = local_mask & valid_mask.bool().unsqueeze(-1)
            topk_indices = torch.where(
                local_mask, local_ids, torch.full_like(local_ids, -1)
            )
            topk_weights = topk_weights * local_mask.to(topk_weights.dtype)
        elif valid_mask is not None:
            vm = valid_mask.bool().unsqueeze(-1)
            topk_weights = topk_weights * vm.to(topk_weights.dtype)
        return topk_weights, topk_indices

    logits_c = logits.contiguous()
    bias_c = bias.contiguous()
    out_w = torch.empty((m, top_k), dtype=torch.float32, device=logits.device)
    idx_dtype = torch.int32 if filter_local else torch.int64
    out_i = torch.empty((m, top_k), dtype=idx_dtype, device=logits.device)
    has_vm = valid_mask is not None
    vm_tensor = valid_mask.to(torch.uint8).contiguous() if has_vm else out_i

    block_e = max(2, triton.next_power_of_2(num_experts))
    top_k_pow2 = max(2, triton.next_power_of_2(top_k))
    _hy4_router_topk_kernel[(m,)](
        logits_c,
        bias_c,
        vm_tensor,
        out_w,
        out_i,
        logits_c.stride(0),
        out_w.stride(0),
        out_i.stride(0),
        float(routed_scaling_factor),
        int(expert_start) if filter_local else 0,
        int(num_local_experts) if filter_local else 0,
        NUM_EXPERTS=num_experts,
        BLOCK_E=block_e,
        TOP_K=top_k,
        TOP_K_POW2=top_k_pow2,
        NORM_TOPK_PROB=bool(norm_topk_prob),
        FILTER_LOCAL=filter_local,
        HAS_VALID_MASK=has_vm,
        num_warps=4,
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
    kv_a_c = kv_a_raw.contiguous()
    cos_c = cos.contiguous()
    sin_c = sin.contiguous()
    q_out = torch.empty((n, h_local, rope_dim), dtype=q_rope.dtype, device=q_rope.device)
    new_kv = torch.empty(
        (n, kv_lora + rope_dim), dtype=kv_a_raw.dtype, device=kv_a_raw.device
    )
    _interleaved_rope_q_and_kv_kernel[(n,)](
        q_rope,
        kv_a_c,
        kv_norm_weight.contiguous(),
        cos_c,
        sin_c,
        q_out,
        new_kv,
        q_rope.stride(0),
        q_rope.stride(1),
        q_rope.stride(2),
        kv_a_c.stride(0),
        cos_c.stride(0),
        sin_c.stride(0),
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


def fused_sink_sigmoid_gate(
    o_v: torch.Tensor,
    lse_nh: torch.Tensor,
    sink: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Fused FP32 learnable sink + pre-``o_proj`` elementwise sigmoid gate."""
    n, h_local, v_dim = o_v.shape
    gate_c = gate_logits.contiguous()
    out = torch.empty((n, h_local * v_dim), dtype=o_v.dtype, device=o_v.device)
    block_v = max(16, triton.next_power_of_2(v_dim))
    _sink_sigmoid_gate_kernel[(n, h_local)](
        o_v,
        lse_nh,
        sink.contiguous(),
        gate_c,
        out,
        o_v.stride(0),
        o_v.stride(1),
        o_v.stride(2),
        lse_nh.stride(0),
        lse_nh.stride(1),
        gate_c.stride(0),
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
