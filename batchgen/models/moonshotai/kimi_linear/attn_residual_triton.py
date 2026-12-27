# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Triton Block-Attention-Residual mixer for Kimi-K3.

The two-kernel decomposition is adapted from SGLang 0.5.18's
``sglang/srt/layers/attn_residual.py`` (Apache-2.0): one CTA scans the hidden
axis for each ``(token, residual-row)`` score, then one CTA per hidden chunk
forms the softmax-weighted output.  Unlike the eager fallback, it never builds
an fp32 ``(token, residual-row, hidden)`` tensor and does not enumerate token
chunks from Python.

This module is imported lazily by :mod:`block_residual` only for supported CUDA
inputs, so the model's import-light CPU tests do not require Triton.
"""

import torch
import triton
import triton.language as tl


def attn_res_score_weight(proj, norm) -> torch.Tensor:
    cached = getattr(norm, "_attn_res_score_weight_fp32", None)
    if cached is None:
        return (norm.weight.float() * proj.weight.squeeze(0).float()).contiguous()
    return cached


_BLOCK_H = 1024
_MAX_ROWS = 16


@triton.jit
def _score_kernel(
    prefix_ptr,
    bank_ptr,
    cw_ptr,
    scores_ptr,
    num_bank_rows,
    eps,
    stride_prefix_token,
    stride_bank_token,
    stride_bank_row,
    stride_score_token,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Scan H once for one ``(token, bank-or-prefix row)`` score."""
    # Form row offsets in 64-bit.  Exact-64K K3 prefill scans 65,536 local
    # tokens against a bank whose token stride is 8 x 7168 elements, so a
    # 32-bit ``token * stride`` wraps negative from token 37,450 and reads
    # rows before this rank's slice of the shared bank buffer.
    token = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1)
    if row > num_bank_rows:
        return

    # Match the eager reference's overflow behavior.  Computing dot(v, w)
    # before RMS normalization can overflow to inf for a still-finite BF16
    # activation; multiplying that inf by rrms=0 then creates NaN.  The eager
    # path normalizes each value first, so scan H twice and form the dot only
    # from ``value * rrms``.
    sumsq = 0.0
    for h0 in tl.static_range(0, H, BLOCK_H):
        offsets = h0 + tl.arange(0, BLOCK_H)
        if row < num_bank_rows:
            value = tl.load(
                bank_ptr
                + token * stride_bank_token
                + row * stride_bank_row
                + offsets
            ).to(tl.float32)
        else:
            value = tl.load(
                prefix_ptr + token * stride_prefix_token + offsets
            ).to(tl.float32)
        sumsq += tl.sum(value * value)

    rrms = 1.0 / tl.sqrt(sumsq / H + eps)
    dotv = 0.0
    for h0 in tl.static_range(0, H, BLOCK_H):
        offsets = h0 + tl.arange(0, BLOCK_H)
        if row < num_bank_rows:
            value = tl.load(
                bank_ptr
                + token * stride_bank_token
                + row * stride_bank_row
                + offsets
            ).to(tl.float32)
        else:
            value = tl.load(
                prefix_ptr + token * stride_prefix_token + offsets
            ).to(tl.float32)
        coefficient = tl.load(cw_ptr + offsets)
        dotv += tl.sum((value * rrms) * coefficient)

    # ``sumsq`` may overflow to +inf even though every BF16 input is finite.
    # PyTorch's eager reference then has rrms=0 and normalizes every value to
    # zero, so the score is exactly zero.  Triton's reassociation of the dot
    # expression may still form an overflowing intermediate and produce NaN;
    # restore the eager result explicitly for this one well-defined case.
    dotv = tl.where(rrms == 0.0, 0.0, dotv)
    tl.store(
        scores_ptr + token * stride_score_token + row,
        dotv,
    )


@triton.jit
def _combine_kernel(
    prefix_ptr,
    bank_ptr,
    scores_ptr,
    output_ptr,
    num_bank_rows,
    stride_prefix_token,
    stride_bank_token,
    stride_bank_row,
    stride_score_token,
    stride_output_token,
    BLOCK_H: tl.constexpr,
    MAX_ROWS: tl.constexpr,
):
    """Softmax the row scores and form one output hidden-axis chunk."""
    token = tl.program_id(0).to(tl.int64)
    hidden_block = tl.program_id(1)

    row_offsets = tl.arange(0, MAX_ROWS)
    valid_rows = row_offsets <= num_bank_rows
    raw_scores = tl.load(
        scores_ptr + token * stride_score_token + row_offsets,
        mask=valid_rows,
        other=float("-inf"),
    )
    score_max = tl.max(raw_scores, axis=0)
    score_exp = tl.where(valid_rows, tl.exp(raw_scores - score_max), 0.0)
    probabilities = score_exp / tl.sum(score_exp, axis=0)

    hidden_offsets = hidden_block * BLOCK_H + tl.arange(0, BLOCK_H)
    accumulator = tl.zeros([BLOCK_H], tl.float32)
    for row in range(0, num_bank_rows + 1):
        if row < num_bank_rows:
            value = tl.load(
                bank_ptr
                + token * stride_bank_token
                + row * stride_bank_row
                + hidden_offsets
            ).to(tl.float32)
        else:
            value = tl.load(
                prefix_ptr + token * stride_prefix_token + hidden_offsets
            ).to(tl.float32)
        probability = tl.sum(
            tl.where(row_offsets == row, probabilities, 0.0), axis=0
        )
        accumulator += probability * value

    tl.store(
        output_ptr + token * stride_output_token + hidden_offsets,
        accumulator.to(output_ptr.dtype.element_ty),
    )


def supports_attn_residual_triton(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
) -> bool:
    """Return whether the production K3 shape can use the Triton path."""
    return (
        prefix_sum.is_cuda
        and not torch.is_grad_enabled()
        and prefix_sum.ndim == 2
        and block_residual.ndim == 3
        and prefix_sum.shape[0] == block_residual.shape[0]
        and prefix_sum.shape[1] == 7168
        and block_residual.shape[2] == 7168
        and 0 < block_residual.shape[1] < _MAX_ROWS
        and prefix_sum.stride(1) == 1
        and block_residual.stride(2) == 1
        and prefix_sum.device == block_residual.device
        and prefix_sum.dtype == block_residual.dtype
    )


def mix_attn_residual_triton(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj,
    norm,
) -> torch.Tensor:
    """Return the pre-norm K3 depth mixture using phase-entry coefficients."""
    if not supports_attn_residual_triton(prefix_sum, block_residual):
        raise ValueError("unsupported Kimi-K3 attention-residual Triton shape")

    num_tokens, hidden = prefix_sum.shape
    if num_tokens == 0:
        return prefix_sum
    num_bank_rows = block_residual.shape[1]
    coefficients = attn_res_score_weight(proj, norm)

    scores = torch.empty(
        (num_tokens, _MAX_ROWS),
        dtype=torch.float32,
        device=prefix_sum.device,
    )
    _score_kernel[(num_tokens, num_bank_rows + 1)](
        prefix_sum,
        block_residual,
        coefficients,
        scores,
        num_bank_rows,
        norm.variance_epsilon,
        prefix_sum.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        scores.stride(0),
        H=hidden,
        BLOCK_H=_BLOCK_H,
        num_warps=8,
    )

    output = torch.empty_like(prefix_sum)
    _combine_kernel[(num_tokens, hidden // _BLOCK_H)](
        prefix_sum,
        block_residual,
        scores,
        output,
        num_bank_rows,
        prefix_sum.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        scores.stride(0),
        output.stride(0),
        BLOCK_H=_BLOCK_H,
        MAX_ROWS=_MAX_ROWS,
        num_warps=4,
    )

    return output


@triton.jit
def _attn_res_rmsnorm_kernel(
    prefix_ptr,
    add_src_ptr,
    idx_ptr,
    valid_ptr,
    prefix_out_ptr,
    bank_ptr,
    cw_ptr,
    ln_w_ptr,
    out_ptr,
    res_eps,
    ln_eps,
    stride_prefix_token,
    stride_add_src_token,
    stride_prefix_out_token,
    stride_bank_token,
    stride_bank_row,
    stride_out_token,
    NUM_BANK_ROWS: tl.constexpr,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    ADD_MODE: tl.constexpr,
    WRITE_PREFIX_OUT: tl.constexpr,
):
    """Single-CTA fused [optional residual add] + Block-Attention-Residual + RMSNorm.

    ADD_MODE:
      0 — read ``prefix_ptr[token]`` directly (no residual add).
      1 — fuse ``prefix_ptr[token] + add_src_ptr[token]`` in BF16/input dtype.
      2 — fuse ``prefix_ptr[token] + (add_src_ptr[idx[token]] if valid[token] else 0)``.

    When ``WRITE_PREFIX_OUT`` is True (used for ADD_MODE 1/2), stores the
    updated prefix row to ``prefix_out_ptr[token]`` in the same memory pass
    (either a contiguous residual buffer or a boundary column of ``bank``),
    eliminating both the separate add/add_gathered_rows_masked launch and its
    HBM round-trip.
    """
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    cw = tl.load(cw_ptr + cols, mask=mask, other=0.0).to(tl.float32)

    row_offsets = tl.arange(0, MAX_ROWS)
    scores = tl.full([MAX_ROWS], float("-inf"), dtype=tl.float32)

    for r in tl.static_range(0, NUM_BANK_ROWS):
        v = tl.load(
            bank_ptr + token * stride_bank_token + r * stride_bank_row + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        sumsq = tl.sum(v * v, axis=0)
        rrms = 1.0 / tl.sqrt(sumsq / H + res_eps)
        dotv = tl.sum((v * rrms) * cw, axis=0)
        dotv = tl.where(rrms == 0.0, 0.0, dotv)
        scores = tl.where(row_offsets == r, dotv, scores)

    if ADD_MODE == 0:
        vp = tl.load(
            prefix_ptr + token * stride_prefix_token + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
    elif ADD_MODE == 1:
        r_val = tl.load(
            prefix_ptr + token * stride_prefix_token + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        x_val = tl.load(
            add_src_ptr + token * stride_add_src_token + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        vp_rounded = (r_val + x_val).to(out_ptr.dtype.element_ty)
        if WRITE_PREFIX_OUT:
            tl.store(
                prefix_out_ptr + token * stride_prefix_out_token + cols,
                vp_rounded,
                mask=mask,
            )
        vp = vp_rounded.to(tl.float32)
    else:
        r_val = tl.load(
            prefix_ptr + token * stride_prefix_token + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        valid = tl.load(valid_ptr + token).to(tl.int32)
        src_row = tl.load(idx_ptr + token).to(tl.int64)
        x_val = tl.load(
            add_src_ptr + src_row * stride_add_src_token + cols,
            mask=mask & (valid != 0),
            other=0.0,
        ).to(tl.float32)
        vp_rounded = (r_val + x_val).to(out_ptr.dtype.element_ty)
        if WRITE_PREFIX_OUT:
            tl.store(
                prefix_out_ptr + token * stride_prefix_out_token + cols,
                vp_rounded,
                mask=mask,
            )
        vp = vp_rounded.to(tl.float32)

    sumsq = tl.sum(vp * vp, axis=0)
    rrms = 1.0 / tl.sqrt(sumsq / H + res_eps)
    dotv = tl.sum((vp * rrms) * cw, axis=0)
    dotv = tl.where(rrms == 0.0, 0.0, dotv)
    scores = tl.where(row_offsets == NUM_BANK_ROWS, dotv, scores)

    valid_rows = row_offsets <= NUM_BANK_ROWS
    score_max = tl.max(scores, axis=0)
    score_exp = tl.where(valid_rows, tl.exp(scores - score_max), 0.0)
    probs = score_exp / tl.sum(score_exp, axis=0)

    p_last = tl.sum(tl.where(row_offsets == NUM_BANK_ROWS, probs, 0.0), axis=0)
    acc = p_last * vp
    for r in tl.static_range(0, NUM_BANK_ROWS):
        v = tl.load(
            bank_ptr + token * stride_bank_token + r * stride_bank_row + cols,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        p = tl.sum(tl.where(row_offsets == r, probs, 0.0), axis=0)
        acc += p * v

    # Match the unfused path's bf16 boundary between depth-mix and RMSNorm.
    acc_rounded = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    ss = tl.sum(acc_rounded * acc_rounded, axis=0)
    inv = 1.0 / tl.sqrt(ss / H + ln_eps)
    ln_w = tl.load(ln_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = acc_rounded * inv * ln_w
    tl.store(
        out_ptr + token * stride_out_token + cols,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def mix_attn_residual_rmsnorm_triton(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj,
    res_norm,
    ln_weight: torch.Tensor,
    ln_eps: float,
) -> torch.Tensor:
    """Fused K3 depth mixer + RMSNorm in a single Triton launch."""
    if not supports_attn_residual_triton(prefix_sum, block_residual):
        raise ValueError("unsupported Kimi-K3 attention-residual Triton shape")

    num_tokens, hidden = prefix_sum.shape
    output = torch.empty_like(prefix_sum)
    if num_tokens == 0:
        return output
    num_bank_rows = int(block_residual.shape[1])
    coefficients = attn_res_score_weight(proj, res_norm)
    _attn_res_rmsnorm_kernel[(num_tokens,)](
        prefix_sum,
        prefix_sum,
        prefix_sum,
        prefix_sum,
        prefix_sum,
        block_residual,
        coefficients,
        ln_weight,
        output,
        float(res_norm.variance_epsilon),
        float(ln_eps),
        prefix_sum.stride(0),
        prefix_sum.stride(0),
        prefix_sum.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        output.stride(0),
        NUM_BANK_ROWS=num_bank_rows,
        H=hidden,
        BLOCK_H=8192,
        MAX_ROWS=_MAX_ROWS,
        ADD_MODE=0,
        WRITE_PREFIX_OUT=False,
        num_warps=8,
    )
    return output


def mix_attn_residual_rmsnorm_add_triton(
    prefix_sum: torch.Tensor,
    add_src: torch.Tensor,
    block_residual: torch.Tensor,
    proj,
    res_norm,
    ln_weight: torch.Tensor,
    ln_eps: float,
    *,
    prefix_out: torch.Tensor | None = None,
    write_prefix_out: bool = True,
):
    """Fused ``(prefix_sum + add_src)`` + K3 depth mixer + RMSNorm in one launch."""
    if (
        not supports_attn_residual_triton(prefix_sum, block_residual)
        or add_src.shape != prefix_sum.shape
        or add_src.dtype != prefix_sum.dtype
        or add_src.device != prefix_sum.device
        or add_src.stride(1) != 1
    ):
        raise ValueError("unsupported Kimi-K3 attention-residual fused-add Triton shape")

    num_tokens, hidden = prefix_sum.shape
    output = torch.empty_like(prefix_sum)
    if write_prefix_out:
        if prefix_out is None:
            prefix_out = torch.empty_like(prefix_sum)
        elif (
            prefix_out.shape != prefix_sum.shape
            or prefix_out.dtype != prefix_sum.dtype
            or prefix_out.device != prefix_sum.device
            or prefix_out.stride(1) != 1
        ):
            raise ValueError("unsupported Kimi-K3 prefix_out Triton shape")
    if num_tokens == 0:
        return output, prefix_out
    num_bank_rows = int(block_residual.shape[1])
    coefficients = attn_res_score_weight(proj, res_norm)
    out_prefix_arg = prefix_out if write_prefix_out else prefix_sum
    _attn_res_rmsnorm_kernel[(num_tokens,)](
        prefix_sum,
        add_src,
        prefix_sum,
        prefix_sum,
        out_prefix_arg,
        block_residual,
        coefficients,
        ln_weight,
        output,
        float(res_norm.variance_epsilon),
        float(ln_eps),
        prefix_sum.stride(0),
        add_src.stride(0),
        out_prefix_arg.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        output.stride(0),
        NUM_BANK_ROWS=num_bank_rows,
        H=hidden,
        BLOCK_H=8192,
        MAX_ROWS=_MAX_ROWS,
        ADD_MODE=1,
        WRITE_PREFIX_OUT=bool(write_prefix_out),
        num_warps=8,
    )
    return output, prefix_out


def mix_attn_residual_rmsnorm_gathered_add_triton(
    prefix_sum: torch.Tensor,
    add_src: torch.Tensor,
    idx: torch.Tensor,
    valid: torch.Tensor,
    block_residual: torch.Tensor,
    proj,
    res_norm,
    ln_weight: torch.Tensor,
    ln_eps: float,
    *,
    prefix_out: torch.Tensor | None = None,
    write_prefix_out: bool = True,
):
    """Fused ``add_gathered_rows_masked`` + K3 depth mixer + RMSNorm in one launch."""
    if (
        not supports_attn_residual_triton(prefix_sum, block_residual)
        or add_src.ndim != 2
        or add_src.shape[1] != prefix_sum.shape[1]
        or add_src.dtype != prefix_sum.dtype
        or add_src.device != prefix_sum.device
        or add_src.stride(1) != 1
        or idx.ndim != 1
        or idx.shape[0] != prefix_sum.shape[0]
        or valid.ndim != 1
        or valid.shape[0] != prefix_sum.shape[0]
        or idx.device != prefix_sum.device
        or valid.device != prefix_sum.device
    ):
        raise ValueError(
            "unsupported Kimi-K3 attention-residual fused-gathered-add Triton shape"
        )

    num_tokens, hidden = prefix_sum.shape
    output = torch.empty_like(prefix_sum)
    if write_prefix_out:
        if prefix_out is None:
            prefix_out = torch.empty_like(prefix_sum)
        elif (
            prefix_out.shape != prefix_sum.shape
            or prefix_out.dtype != prefix_sum.dtype
            or prefix_out.device != prefix_sum.device
            or prefix_out.stride(1) != 1
        ):
            raise ValueError("unsupported Kimi-K3 prefix_out Triton shape")
    if num_tokens == 0:
        return output, prefix_out
    num_bank_rows = int(block_residual.shape[1])
    coefficients = attn_res_score_weight(proj, res_norm)
    out_prefix_arg = prefix_out if write_prefix_out else prefix_sum
    _attn_res_rmsnorm_kernel[(num_tokens,)](
        prefix_sum,
        add_src,
        idx,
        valid,
        out_prefix_arg,
        block_residual,
        coefficients,
        ln_weight,
        output,
        float(res_norm.variance_epsilon),
        float(ln_eps),
        prefix_sum.stride(0),
        add_src.stride(0),
        out_prefix_arg.stride(0),
        block_residual.stride(0),
        block_residual.stride(1),
        output.stride(0),
        NUM_BANK_ROWS=num_bank_rows,
        H=hidden,
        BLOCK_H=8192,
        MAX_ROWS=_MAX_ROWS,
        ADD_MODE=2,
        WRITE_PREFIX_OUT=bool(write_prefix_out),
        num_warps=8,
    )
    return output, prefix_out
