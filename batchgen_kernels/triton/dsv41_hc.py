"""Shifted four-stream hyper-connections. All reductions and mixes use FP32."""

import logging
from functools import cache
from importlib import import_module

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
    "purpose": "Launch HC projection, Sinkhorn and residual kernels.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.moe._C_marlin_grouped_gemm",),
}


@cache
def _native_op(name):
    try:
        module = import_module("batchgen_kernels.moe._C_marlin_grouped_gemm")
    except ImportError as exc:
        logger.warning(
            "Native HC CUDA op %s unavailable; falling back to Triton: %s",
            name,
            exc,
        )
        return None
    return getattr(module, name, None)


def _hc_mixes_split_k(m: int) -> int:
    if not m:
        return 1
    return 128 if m <= 32 else 32


def _hc_partials(x, m, fields, split):
    native = (
        _native_op("dsv41_sm90_hc_sinkhorn_rms")
        if m <= 128 and torch.cuda.get_device_capability(x.device)[0] == 9
        else None
    )
    # Both tails consume the same contiguous split axis.
    return x.new_empty((m, fields, split), dtype=torch.float32), native


@triton.jit
def dsv41_hc_mixes_splitk_partial_kernel(
    X, FN, PARTIALS, m, stride_token, stride_copy,
    D: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = token < m
    split = tl.program_id(1)
    width: tl.constexpr = 4 * D // SPLIT_K
    row = tl.arange(0, 4)
    pair = tl.arange(0, 16)
    sq = tl.zeros((BLOCK_M, BLOCK_K), tl.float32)
    a = tl.zeros((BLOCK_M, 4, BLOCK_K), tl.float32)
    b = tl.zeros((BLOCK_M, 4, BLOCK_K), tl.float32)
    c = tl.zeros((BLOCK_M, 16, BLOCK_K), tl.float32)
    for start in range(0, width, BLOCK_K):
        k = split * width + start + tl.arange(0, BLOCK_K)
        offsets = token[:, None] * stride_token + (k // D * stride_copy + k % D)[None, :]
        x = tl.load(X + offsets, valid[:, None], 0.).to(tl.float32)
        sq += x * x
        p = FN + row[:, None] * (4 * D) + k[None, :]
        q = FN + (pair[:, None] + 8) * (4 * D) + k[None, :]
        a += tl.load(p)[None, :, :] * x[:, None, :]
        b += tl.load(p + 4 * (4 * D))[None, :, :] * x[:, None, :]
        c += tl.load(q)[None, :, :] * x[:, None, :]
    dst = PARTIALS + token * (SPLIT_K * 25) + split
    tl.store(dst, tl.sum(sq, axis=1), valid)
    tl.store(dst[:, None] + (1 + row[None, :]) * SPLIT_K, tl.sum(a, axis=2), valid[:, None])
    tl.store(dst[:, None] + (5 + row[None, :]) * SPLIT_K, tl.sum(b, axis=2), valid[:, None])
    tl.store(dst[:, None] + (9 + pair[None, :]) * SPLIT_K, tl.sum(c, axis=2), valid[:, None])


@triton.jit
def dsv41_hc_mixes_splitk_sinkhorn_kernel(
    PARTIALS, SCALE, BASE, PRE, POST, COMB, INV_RMS, eps,
    SPLIT_PAD: tl.constexpr, D: tl.constexpr, SPLIT_K: tl.constexpr,
    NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr, ITERS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, 4)
    pair = tl.arange(0, 16)
    fields: tl.constexpr = 25 if INV_RMS is None else 26
    src = PARTIALS + token * SPLIT_K * fields
    idx = tl.arange(0, SPLIT_PAD)
    valid = idx < SPLIT_K
    if INV_RMS is not None:
        y_sq = tl.sum(tl.load(src + 25 * SPLIT_K + idx, valid, 0.), axis=0)
        tl.store(INV_RMS + token, tl.rsqrt(y_sq / D + eps))
    sq = tl.sum(tl.load(src + idx, valid, 0.), axis=0)
    inv = tl.rsqrt(sq / (4 * D) + NORM_EPS)
    p = src + idx[:, None] + row[None, :] * SPLIT_K
    a = tl.sum(tl.load(p + SPLIT_K, valid[:, None], 0.), axis=0)
    b = tl.sum(tl.load(p + 5 * SPLIT_K, valid[:, None], 0.), axis=0)
    q = src + idx[:, None] + (9 + pair[None, :]) * SPLIT_K
    c = tl.sum(tl.load(q, valid[:, None], 0.), axis=0)
    pre = a * inv * tl.load(SCALE) + tl.load(BASE + row)
    post = b * inv * tl.load(SCALE + 1) + tl.load(BASE + 4 + row)
    raw = c * inv * tl.load(SCALE + 2) + tl.load(BASE + 8 + pair)
    tl.store(PRE + token * 4 + row, tl.sigmoid(pre) + HC_EPS)
    tl.store(POST + token * 4 + row, 2.0 * tl.sigmoid(post))
    comb = tl.reshape(raw, (4, 4))
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + HC_EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + HC_EPS)
    for _ in range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + HC_EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + HC_EPS)
    tl.store(COMB + token * 16 + pair, tl.reshape(comb, (16,)))


@triton.jit
def dsv41_hc_pre_kernel(
    X, PRE, OUT, stride_token, stride_copy, D: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    row = tl.arange(0, 4)
    offsets = token * stride_token + row[:, None] * stride_copy + col[None, :]
    x = tl.load(X + offsets).to(tl.float32)
    pre = tl.load(PRE + 4 * token + row)
    y = tl.sum(x * pre[:, None], axis=0)
    tl.store(OUT + token * D + col, y.to(tl.bfloat16))


@triton.jit
def _collapse_tile(X, stride_copy, col, p0, p1, p2, p3):
    x0 = tl.load(X + col).to(tl.float32)
    x1 = tl.load(X + stride_copy + col).to(tl.float32)
    x2 = tl.load(X + 2 * stride_copy + col).to(tl.float32)
    x3 = tl.load(X + 3 * stride_copy + col).to(tl.float32)
    return (p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3).to(tl.bfloat16).to(tl.float32)


@triton.jit
def dsv41_hc_pre_rms_kernel(
    X, PRE, W, OUT, stride_token, stride_copy, eps,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(D == 5 * BLOCK)
    token = tl.program_id(0).to(tl.int64)
    mix = PRE + token * 4
    p0 = tl.load(mix)
    p1 = tl.load(mix + 1)
    p2 = tl.load(mix + 2)
    p3 = tl.load(mix + 3)
    src = X + token * stride_token
    lane = tl.arange(0, BLOCK)
    a = _collapse_tile(src, stride_copy, lane, p0, p1, p2, p3)
    b = _collapse_tile(src, stride_copy, lane + 1 * BLOCK, p0, p1, p2, p3)
    c = _collapse_tile(src, stride_copy, lane + 2 * BLOCK, p0, p1, p2, p3)
    d = _collapse_tile(src, stride_copy, lane + 3 * BLOCK, p0, p1, p2, p3)
    e = _collapse_tile(src, stride_copy, lane + 4 * BLOCK, p0, p1, p2, p3)
    _store_rms(a, b, c, d, e, W, OUT, token, eps, D, BLOCK)


@triton.jit
def _store_rms(a, b, c, d, e, W, OUT, token, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    sq = tl.sum(a * a, 0) + tl.sum(b * b, 0) + tl.sum(c * c, 0)
    sq += tl.sum(d * d, 0) + tl.sum(e * e, 0)
    inv = tl.rsqrt(sq / D + eps)
    dst = OUT + token * D
    tl.store(dst + lane, (a * inv * tl.load(W + lane)).to(tl.bfloat16))
    tl.store(dst + lane + 1 * BLOCK, (b * inv * tl.load(W + lane + 1 * BLOCK)).to(tl.bfloat16))
    tl.store(dst + lane + 2 * BLOCK, (c * inv * tl.load(W + lane + 2 * BLOCK)).to(tl.bfloat16))
    tl.store(dst + lane + 3 * BLOCK, (d * inv * tl.load(W + lane + 3 * BLOCK)).to(tl.bfloat16))
    tl.store(dst + lane + 4 * BLOCK, (e * inv * tl.load(W + lane + 4 * BLOCK)).to(tl.bfloat16))


@triton.jit
def dsv41_hc_post_kernel(
    X,
    RESIDUAL,
    POST,
    COMB,
    OUT,
    stride_token,
    stride_copy,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    _post_tile(X, RESIDUAL, POST, COMB, OUT, token, col, stride_token, stride_copy, D)


@triton.jit
def _post_tile(X, RESIDUAL, POST, COMB, OUT, token, col, stride_token, stride_copy,
               D: tl.constexpr, valid=True):
    src = RESIDUAL + token * stride_token + col
    r0 = tl.load(src, valid, 0.).to(tl.float32)
    r1 = tl.load(src + stride_copy, valid, 0.).to(tl.float32)
    r2 = tl.load(src + 2 * stride_copy, valid, 0.).to(tl.float32)
    r3 = tl.load(src + 3 * stride_copy, valid, 0.).to(tl.float32)
    x = tl.load(X + token * D + col, valid, 0.).to(tl.float32)
    streams = ()
    for j in tl.static_range(4):
        weights = COMB + token * 16 + j
        mixed = tl.load(weights, valid, 0.) * r0 + tl.load(weights + 4, valid, 0.) * r1
        mixed += tl.load(weights + 8, valid, 0.) * r2
        mixed += tl.load(weights + 12, valid, 0.) * r3
        y = mixed + tl.load(POST + token * 4 + j, valid, 0.) * x
        h = y.to(tl.bfloat16)
        streams += (h,)
        tl.store(OUT + (token * 4 + j) * D + col, h, valid)
    return streams


@triton.jit
def dsv41_hc_post_pre_rms_kernel(
    X, RESIDUAL, POST, COMB, PRE, W, H_OUT, X_OUT, stride_token, stride_copy, eps,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    tl.static_assert(D == 5 * BLOCK)
    token = tl.program_id(0).to(tl.int64)
    mix = PRE + token * 4
    p0 = tl.load(mix)
    p1 = tl.load(mix + 1)
    p2 = tl.load(mix + 2)
    p3 = tl.load(mix + 3)
    tiles = ()
    for i in tl.static_range(5):
        col = i * BLOCK + tl.arange(0, BLOCK)
        h0, h1, h2, h3 = _post_tile(
            X, RESIDUAL, POST, COMB, H_OUT, token, col, stride_token, stride_copy, D
        )
        y = p0 * h0.to(tl.float32) + p1 * h1.to(tl.float32)
        y += p2 * h2.to(tl.float32)
        y += p3 * h3.to(tl.float32)
        tiles += (y.to(tl.bfloat16).to(tl.float32),)
    a, b, c, d, e = tiles
    _store_rms(a, b, c, d, e, W, X_OUT, token, eps, D, BLOCK)


_D = 5120
_BLOCK = 256  # Both tile sizes divide D exactly.


def _stream(x):
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 3
        or x.shape[-2:] != (4, _D)
        or x.stride(-1) != 1
    ):
        raise ValueError(
            "expected a CUDA BF16 stream [..., 4, 5120] with unit inner stride"
        )
    # The first layer can expand one embedding into four copies with stride 0.
    return x.view(-1, 4, _D)


def _check(tensor, device, shape, dtype=torch.float32):
    if (
        tensor.device != device
        or tensor.dtype != dtype
        or tensor.shape != shape
        or not tensor.is_contiguous()
    ):
        raise ValueError(
            f"expected contiguous {dtype} tensor of shape {shape} on {device}"
        )


def dsv41_hc_mixes(x, hc_fn, hc_scale, hc_base):
    stream = _stream(x)
    _check(hc_fn, x.device, (24, 4 * _D))
    _check(hc_scale, x.device, (3,))
    _check(hc_base, x.device, (24,))
    m = len(stream)
    split = _hc_mixes_split_k(m)
    if m:
        with torch.cuda.device(x.device):
            partials, native_tail = _hc_partials(x, m, 25, split)
            block_m = min(triton.next_power_of_2(m), 8)
            dsv41_hc_mixes_splitk_partial_kernel[(triton.cdiv(m, block_m), split)](
                stream, hc_fn, partials, m, stream.stride(0), stream.stride(1),
                D=_D, SPLIT_K=split, BLOCK_K=32, BLOCK_M=block_m,
                num_warps=4,
            )
            if native_tail is not None:
                p_out, post_out, comb_out, _ = native_tail(
                    partials, hc_scale, hc_base, None, None, 0.0
                )
                return (
                    p_out.view(x.shape[:-1]),
                    post_out.view(x.shape[:-1]),
                    comb_out.view(*x.shape[:-1], 4),
                )
            pre = x.new_empty(x.shape[:-1], dtype=torch.float32)
            post = torch.empty_like(pre)
            comb = pre.new_empty((*pre.shape, 4))
            dsv41_hc_mixes_splitk_sinkhorn_kernel[(m,)](
                partials, hc_scale, hc_base, pre, post, comb, None, 0., SPLIT_PAD=split,
                D=_D, SPLIT_K=split, NORM_EPS=1e-20, HC_EPS=1e-6,
                ITERS=20, num_warps=2 if split == 128 else 1,
            )
            return pre, post, comb
    pre = x.new_empty(x.shape[:-1], dtype=torch.float32)
    return pre, torch.empty_like(pre), pre.new_empty((*pre.shape, 4))


def dsv41_hc_pre(x, pre_mix):
    stream = _stream(x)
    _check(pre_mix, x.device, x.shape[:-1])
    out = x.new_empty((*x.shape[:-2], _D))
    if len(stream):
        with torch.cuda.device(x.device):
            dsv41_hc_pre_kernel[(len(stream), _D // _BLOCK)](
                stream,
                pre_mix,
                out,
                stream.stride(0),
                stream.stride(1),
                D=_D,
                BLOCK=_BLOCK,
            )
    return out


def dsv41_hc_pre_rms(x, pre, weight, eps):
    stream = _stream(x)
    _check(pre, x.device, x.shape[:-1])
    _check(weight, x.device, (_D,))
    out = x.new_empty((*x.shape[:-2], _D))
    if len(stream):
        with torch.cuda.device(x.device):
            dsv41_hc_pre_rms_kernel[(len(stream),)](
                stream, pre, weight, out, stream.stride(0), stream.stride(1),
                eps, D=_D, BLOCK=1024, num_warps=8, enable_fp_fusion=False,
            )
    return out


def dsv41_hc_post(x, residual, post, comb):
    stream = _stream(residual)
    _check(x, residual.device, (*residual.shape[:-2], _D), torch.bfloat16)
    _check(post, residual.device, residual.shape[:-1])
    _check(comb, residual.device, (*residual.shape[:-1], 4))
    out = residual.new_empty(residual.shape)
    if len(stream):
        with torch.cuda.device(residual.device):
            dsv41_hc_post_kernel[(len(stream), _D // _BLOCK)](
                x,
                stream,
                post,
                comb,
                out,
                stream.stride(0),
                stream.stride(1),
                D=_D,
                BLOCK=_BLOCK,
                num_warps=4,
                enable_fp_fusion=False,
            )
    return out


def dsv41_hc_post_pre_rms(x, residual, post, comb, next_pre, next_weight, eps):
    stream = _stream(residual)
    # Tile post across D when one fused CTA per token leaves most SMs idle.
    if 0 < len(stream) < 64:
        h_out = dsv41_hc_post(x, residual, post, comb)
        return h_out, dsv41_hc_pre_rms(h_out, next_pre, next_weight, eps)
    _check(x, residual.device, (*residual.shape[:-2], _D), torch.bfloat16)
    _check(post, residual.device, residual.shape[:-1])
    _check(comb, residual.device, (*residual.shape[:-1], 4))
    _check(next_pre, residual.device, residual.shape[:-1])
    _check(next_weight, residual.device, (_D,))
    h_out = residual.new_empty(residual.shape)
    x_out = x.new_empty(x.shape)
    if len(stream):
        with torch.cuda.device(residual.device):
            dsv41_hc_post_pre_rms_kernel[(len(stream),)](
                x, stream, post, comb, next_pre, next_weight, h_out, x_out,
                stream.stride(0), stream.stride(1), eps,
                D=_D, BLOCK=1024, num_warps=8, enable_fp_fusion=False,
            )
    return h_out, x_out


@triton.jit
def dsv41_hc_post_pre_rms_mixes_stage1_kernel(
    X, RESIDUAL, POST, COMB, PRE, FN, H_OUT, Y_TMP, PARTIALS, m, stride_token, stride_copy,
    D: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr,
):
    width: tl.constexpr = D // SPLIT_K
    split = tl.program_id(1)
    token = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
    valid = token < m
    col = split * width + tl.arange(0, width)
    streams = _post_tile(
        X, RESIDUAL, POST, COMB, H_OUT, token[:, None], col[None, :],
        stride_token, stride_copy, D, valid[:, None],
    )
    dst = PARTIALS + token * (SPLIT_K * 26) + split
    y = tl.zeros((BLOCK_M, width), tl.float32)
    sq = tl.zeros((BLOCK_M, width), tl.float32)
    for j in tl.static_range(4):
        h = streams[j].to(tl.float32)
        y += tl.load(PRE + token * 4 + j, valid, 0.)[:, None] * h
        sq += h * h
    y_bf = y.to(tl.bfloat16)
    tl.store(Y_TMP + token[:, None] * D + col[None, :], y_bf, valid[:, None])
    rounded = y_bf.to(tl.float32)
    tl.store(dst + 25 * SPLIT_K, tl.sum(rounded * rounded, axis=1), valid)
    tl.store(dst, tl.sum(sq, axis=1), valid)

    # Group the 24 projection rows in fours to bound live registers.
    for group in tl.static_range(6):
        row = group * 4 + tl.arange(0, 4)
        acc = tl.zeros((BLOCK_M, 4, width), tl.float32)
        for j in tl.static_range(4):
            w = tl.load(FN + row[:, None] * (4 * D) + j * D + col[None, :])
            acc += streams[j].to(tl.float32)[:, None, :] * w[None, :, :]
        tl.store(dst[:, None] + (1 + row[None, :]) * SPLIT_K, tl.sum(acc, axis=2), valid[:, None])


@triton.jit
def dsv41_hc_rms_apply_kernel(Y_TMP, INV_RMS, W, OUT, D: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    offset = token * D + col
    y = tl.load(Y_TMP + offset).to(tl.float32)
    tl.store(OUT + offset, (y * tl.load(INV_RMS + token) * tl.load(W + col)).to(tl.bfloat16))


def dsv41_hc_post_pre_rms_mixes(
    x, residual, post, comb, next_pre, next_weight, eps, next_fn, next_scale, next_base
):
    """Project the rounded residual while it is still live in the post tile."""
    stream = _stream(residual)
    device = residual.device
    _check(x, device, (*residual.shape[:-2], _D), torch.bfloat16)
    _check(post, device, residual.shape[:-1])
    _check(comb, device, (*residual.shape[:-1], 4))
    _check(next_pre, device, residual.shape[:-1])
    _check(next_weight, device, (_D,))
    _check(next_fn, device, (24, 4 * _D))
    _check(next_scale, device, (3,))
    _check(next_base, device, (24,))
    m = len(stream)
    with torch.cuda.device(device):
        h_out = residual.new_empty(residual.shape)
        if m:
            block_m = min(triton.next_power_of_2(m), 8)
            split = 160
            partials, native_tail = _hc_partials(residual, m, 26, split)
            y_tmp = x.new_empty((m, _D))
            dsv41_hc_post_pre_rms_mixes_stage1_kernel[(triton.cdiv(m, block_m), split)](
                x, stream, post, comb, next_pre, next_fn, h_out, y_tmp, partials,
                m, stream.stride(0), stream.stride(1), D=_D, SPLIT_K=split,
                BLOCK_M=block_m, num_warps=4, enable_fp_fusion=False,
            )
            if native_tail is not None:
                p_out, post_out, comb_out, rms_out = native_tail(
                    partials, next_scale, next_base, y_tmp, next_weight, float(eps)
                )
                return (
                    h_out,
                    rms_out.view(x.shape),
                    p_out.view(residual.shape[:-1]),
                    post_out.view(residual.shape[:-1]),
                    comb_out.view(*residual.shape[:-1], 4),
                )
            x_out = x.new_empty(x.shape)
            pre = residual.new_empty(residual.shape[:-1], dtype=torch.float32)
            post2 = torch.empty_like(pre)
            comb2 = pre.new_empty((*pre.shape, 4))
            inv = pre.new_empty((m,))
            dsv41_hc_mixes_splitk_sinkhorn_kernel[(m,)](
                partials, next_scale, next_base, pre, post2, comb2, inv, eps,
                SPLIT_PAD=triton.next_power_of_2(split), D=_D, SPLIT_K=split,
                NORM_EPS=1e-20, HC_EPS=1e-6, ITERS=20, num_warps=2,
                enable_fp_fusion=False,
            )
            block = min(32 * triton.next_power_of_2(m), _BLOCK)
            dsv41_hc_rms_apply_kernel[(m, _D // block)](
                y_tmp, inv, next_weight, x_out, D=_D, BLOCK=block, num_warps=block // 32,
            )
            return h_out, x_out, pre, post2, comb2
        x_out = x.new_empty(x.shape)
        pre = residual.new_empty(residual.shape[:-1], dtype=torch.float32)
        return h_out, x_out, pre, torch.empty_like(pre), pre.new_empty((*pre.shape, 4))
