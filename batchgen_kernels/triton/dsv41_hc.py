"""Shifted four-stream hyper-connections. All reductions and mixes use FP32."""

import torch
import triton
import triton.language as tl

MODULE_CONTRACT = {
    "purpose": "Launch HC projection, Sinkhorn and residual kernels.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


def _hc_mixes_split_k(m: int) -> int:
    if not m:
        return 1
    return 128 if m <= 4 else 32


@triton.jit
def dsv41_hc_mixes_splitk_partial_kernel(
    X, FN, PARTIALS, stride_token, stride_copy,
    D: tl.constexpr, SPLIT_K: tl.constexpr, BLOCK_K: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    width: tl.constexpr = 4 * D // SPLIT_K
    row = tl.arange(0, 4)
    pair = tl.arange(0, 16)
    sq = tl.zeros((BLOCK_K,), tl.float32)
    a = tl.zeros((4, BLOCK_K), tl.float32)
    b = tl.zeros((4, BLOCK_K), tl.float32)
    c = tl.zeros((16, BLOCK_K), tl.float32)
    # Both configurations cover a split in exactly five tiles.
    for start in range(0, width, BLOCK_K):
        k = split * width + start + tl.arange(0, BLOCK_K)
        x = tl.load(X + token * stride_token + k // D * stride_copy + k % D)
        x = x.to(tl.float32)
        sq += x * x
        p = FN + row[:, None] * (4 * D) + k[None, :]
        q = FN + (pair[:, None] + 8) * (4 * D) + k[None, :]
        a += tl.load(p) * x[None, :]
        b += tl.load(p + 4 * (4 * D)) * x[None, :]
        c += tl.load(q) * x[None, :]
    dst = PARTIALS + (token * SPLIT_K + split) * 25
    tl.store(dst, tl.sum(sq, axis=0))
    tl.store(dst + 1 + row, tl.sum(a, axis=1))
    tl.store(dst + 5 + row, tl.sum(b, axis=1))
    tl.store(dst + 9 + pair, tl.sum(c, axis=1))


@triton.jit
def dsv41_hc_mixes_splitk_sinkhorn_kernel(
    PARTIALS, SCALE, BASE, PRE, POST, COMB,
    D: tl.constexpr, SPLIT_K: tl.constexpr,
    NORM_EPS: tl.constexpr, HC_EPS: tl.constexpr, ITERS: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, 4)
    pair = tl.arange(0, 16)
    src = PARTIALS + token * SPLIT_K * 25
    offsets = tl.arange(0, SPLIT_K) * 25
    sq = tl.sum(tl.load(src + offsets), axis=0)
    inv = tl.rsqrt(sq / (4 * D) + NORM_EPS)
    p = src + offsets[:, None] + row[None, :]
    a = tl.sum(tl.load(p + 1), axis=0)
    b = tl.sum(tl.load(p + 5), axis=0)
    c = tl.sum(tl.load(src + offsets[:, None] + 9 + pair[None, :]), axis=0)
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
               D: tl.constexpr):
    src = RESIDUAL + token * stride_token + col
    r0 = tl.load(src).to(tl.float32)
    r1 = tl.load(src + stride_copy).to(tl.float32)
    r2 = tl.load(src + 2 * stride_copy).to(tl.float32)
    r3 = tl.load(src + 3 * stride_copy).to(tl.float32)
    x = tl.load(X + token * D + col).to(tl.float32)
    streams = ()
    for j in tl.static_range(4):
        weights = COMB + token * 16 + j
        mixed = tl.load(weights) * r0 + tl.load(weights + 4) * r1
        mixed += tl.load(weights + 8) * r2
        mixed += tl.load(weights + 12) * r3
        y = mixed + tl.load(POST + token * 4 + j) * x
        h = y.to(tl.bfloat16)
        streams += (h,)
        tl.store(OUT + (token * 4 + j) * D + col, h)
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
    pre = x.new_empty(x.shape[:-1], dtype=torch.float32)
    post = torch.empty_like(pre)
    comb = pre.new_empty((*pre.shape, 4))
    m = len(stream)
    split = _hc_mixes_split_k(m)
    if m:
        with torch.cuda.device(x.device):
            partials = pre.new_empty((m, split, 25))
            dsv41_hc_mixes_splitk_partial_kernel[(m, split)](
                stream, hc_fn, partials, stream.stride(0), stream.stride(1),
                D=_D, SPLIT_K=split, BLOCK_K=32 if split == 128 else 128,
                num_warps=4,
            )
            dsv41_hc_mixes_splitk_sinkhorn_kernel[(m,)](
                partials, hc_scale, hc_base, pre, post, comb,
                D=_D, SPLIT_K=split, NORM_EPS=1e-20, HC_EPS=1e-6,
                ITERS=20, num_warps=2 if split == 128 else 1,
            )
    return pre, post, comb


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
