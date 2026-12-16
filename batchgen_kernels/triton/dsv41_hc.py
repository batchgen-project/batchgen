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


@triton.jit
def dsv41_hc_mixes_sinkhorn_kernel(
    X,
    FN,
    SCALE,
    BASE,
    PRE,
    POST,
    COMB,
    stride_token,
    stride_copy,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NORM_EPS: tl.constexpr,
    HC_EPS: tl.constexpr,
    ITERS: tl.constexpr,
):
    # One program owns all 24 projections for a token. Keep partial sums
    # across K tiles in registers and reduce once, without a TF32 matmul.
    token = tl.program_id(0).to(tl.int64)
    row = tl.arange(0, 4)
    pair = tl.arange(0, 16)
    sq = tl.zeros((BLOCK_K,), tl.float32)
    a = tl.zeros((4, BLOCK_K), tl.float32)
    b = tl.zeros((4, BLOCK_K), tl.float32)
    c = tl.zeros((16, BLOCK_K), tl.float32)
    for start in range(0, 4 * D, BLOCK_K):
        k = start + tl.arange(0, BLOCK_K)
        x = tl.load(X + token * stride_token + k // D * stride_copy + k % D)
        x = x.to(tl.float32)
        sq += x * x
        p = FN + row[:, None] * (4 * D) + k[None, :]
        q = FN + (pair[:, None] + 8) * (4 * D) + k[None, :]
        a += tl.load(p) * x[None, :]
        b += tl.load(p + 4 * (4 * D)) * x[None, :]
        c += tl.load(q) * x[None, :]

    inv = tl.rsqrt(tl.sum(sq, axis=0) / (4 * D) + NORM_EPS)
    pre = tl.sum(a, axis=1) * inv * tl.load(SCALE) + tl.load(BASE + row)
    post = tl.sum(b, axis=1) * inv * tl.load(SCALE + 1)
    post += tl.load(BASE + 4 + row)
    raw = tl.sum(c, axis=1) * inv * tl.load(SCALE + 2)
    raw += tl.load(BASE + 8 + pair)
    tl.store(PRE + token * 4 + row, tl.sigmoid(pre) + HC_EPS)
    tl.store(POST + token * 4 + row, 2.0 * tl.sigmoid(post))

    # Row softmax counts as the first row normalization. Only that step
    # adds epsilon to the matrix itself instead of to the denominator.
    comb = tl.reshape(raw, (4, 4))
    comb = tl.exp(comb - tl.max(comb, axis=1)[:, None])
    comb = comb / tl.sum(comb, axis=1)[:, None] + HC_EPS
    comb = comb / (tl.sum(comb, axis=0)[None, :] + HC_EPS)
    for _ in range(ITERS - 1):
        comb = comb / (tl.sum(comb, axis=1)[:, None] + HC_EPS)
        comb = comb / (tl.sum(comb, axis=0)[None, :] + HC_EPS)
    tl.store(COMB + token * 16 + pair, tl.reshape(comb, (16,)))


def _hc_mixes_split_k(m: int) -> int:
    # Above 64 tokens keep the single-launch projection and Sinkhorn.
    if 1 <= m <= 4:
        return 64
    return 32 if 5 <= m <= 64 else 1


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
def _collapse_tile(X, pre, stride_copy, col):
    offsets = tl.arange(0, 4)[:, None] * stride_copy + col[None, :]
    x = tl.load(X + offsets).to(tl.float32)
    return tl.sum(x * pre[:, None], axis=0).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _concat_tiles(a, b, WIDTH: tl.constexpr):
    return tl.reshape(tl.permute(tl.join(a, b), (1, 0)), (2 * WIDTH,))


@triton.jit
def dsv41_hc_pre_rms_kernel(
    X, PRE, W, OUT, stride_token, stride_copy, eps,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    pre = tl.load(PRE + token * 4 + tl.arange(0, 4))
    src = X + token * stride_token
    lane = tl.arange(0, BLOCK)
    # The standalone RMS kernel reduces a zero-padded 8192-vector. Preserve
    # its FP32 reduction order even though we collapse only 1024 columns at once.
    tl.static_assert(D == 5 * BLOCK)
    a = _collapse_tile(src, pre, stride_copy, lane)
    b = _collapse_tile(src, pre, stride_copy, BLOCK + lane)
    c = _collapse_tile(src, pre, stride_copy, 2 * BLOCK + lane)
    d = _collapse_tile(src, pre, stride_copy, 3 * BLOCK + lane)
    e = _collapse_tile(src, pre, stride_copy, 4 * BLOCK + lane)
    ab = _concat_tiles(a, b, BLOCK)
    cd = _concat_tiles(c, d, BLOCK)
    ef = _concat_tiles(e, tl.zeros((BLOCK,), tl.float32), BLOCK)
    left = _concat_tiles(ab, cd, 2 * BLOCK)
    right = _concat_tiles(ef, tl.zeros((2 * BLOCK,), tl.float32), 2 * BLOCK)
    padded = _concat_tiles(left, right, 4 * BLOCK)
    inv = tl.rsqrt(tl.sum(padded * padded, axis=0) / D + eps)
    for start in range(0, D, BLOCK):
        col = start + lane
        y = _collapse_tile(src, pre, stride_copy, col)
        w = tl.load(W + col)
        tl.store(OUT + token * D + col, (y * inv * w).to(tl.bfloat16))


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
    row = tl.arange(0, 4)
    offsets = token * stride_token + row[:, None] * stride_copy + col[None, :]
    residual = tl.load(RESIDUAL + offsets).to(tl.float32)
    x = tl.load(X + token * D + col).to(tl.float32)
    for j in tl.static_range(4):
        # comb[input stream, output stream] weights the residual.
        weights = tl.load(COMB + token * 16 + row * 4 + j)
        mixed = tl.sum(residual * weights[:, None], axis=0)
        y = mixed + tl.load(POST + token * 4 + j) * x
        tl.store(OUT + (token * 4 + j) * D + col, y.to(tl.bfloat16))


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
    if split > 1:
        with torch.cuda.device(x.device):
            partials = pre.new_empty((m, split, 25))
            dsv41_hc_mixes_splitk_partial_kernel[(m, split)](
                stream, hc_fn, partials, stream.stride(0), stream.stride(1),
                D=_D, SPLIT_K=split, BLOCK_K=64 if split == 64 else 128,
                num_warps=4,
            )
            dsv41_hc_mixes_splitk_sinkhorn_kernel[(m,)](
                partials, hc_scale, hc_base, pre, post, comb,
                D=_D, SPLIT_K=split, NORM_EPS=1e-20, HC_EPS=1e-6,
                ITERS=20, num_warps=1,
            )
    elif m:
        with torch.cuda.device(x.device):
            dsv41_hc_mixes_sinkhorn_kernel[(len(stream),)](
                stream,
                hc_fn,
                hc_scale,
                hc_base,
                pre,
                post,
                comb,
                stream.stride(0),
                stream.stride(1),
                D=_D,
                BLOCK_K=128,
                NORM_EPS=1e-20,
                HC_EPS=1e-6,
                ITERS=20,
                num_warps=4,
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
                eps, D=_D, BLOCK=1024, num_warps=8,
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
            )
    return out
