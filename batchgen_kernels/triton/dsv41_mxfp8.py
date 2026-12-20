"""Group-32 activation quantization and Hopper FP8 block GEMM for V4.1."""

import torch
import triton
import triton.language as tl

from .ue8m0 import ue8m0_scale

MODULE_CONTRACT = {
    "purpose": "Quantize V4.1 weights and activations, accumulate scaled FP8 products and reduce MoE outputs.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.triton.ue8m0",),
}


@triton.jit
def _quant_128(x):
    sf = tl.div_rn(tl.maximum(tl.max(tl.abs(x), 1), 1e-12), 448.0)
    return tl.clamp(x / sf[:, None], -448.0, 448.0).to(tl.float8e4nv), sf


@triton.jit
def _decode_mxfp4_tile(W, S, offset, col):
    pair = tl.load(W + offset // 2).to(tl.int32)
    code = (pair >> ((col[None, :] & 1) * 4)) & 15
    mag = code & 7
    # E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
    value = tl.where(mag < 4, mag * 0.5, tl.where(mag < 6, mag - 2, mag * 2 - 8))
    exponent = tl.load(S + offset // 32).to(tl.int32)
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    x = tl.where(code < 8, value, -value) * tl.where(exponent == 255, 0., scale)
    return tl.where(tl.abs(x) < float("inf"), x, 0.)


@triton.jit
def _mxfp4_to_fp8_128x128(W, S, Q, SF, K: tl.constexpr):
    # One 128x128 weight block per CTA in 16-row L1-resident strips.
    block = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1).to(tl.int64)
    row_base = block * 128
    col = group * 128 + tl.arange(0, 128)
    amax = tl.full((), 1e-12, tl.float32)
    for sub in tl.static_range(8):
        row = row_base + sub * 16 + tl.arange(0, 16)
        x = _decode_mxfp4_tile(W, S, row[:, None] * K + col[None, :], col)
        amax = tl.maximum(amax, tl.max(tl.abs(x)))
    sf = tl.div_rn(amax, 448.0)
    tl.store(SF + block * (K // 128) + group, sf)
    for sub in tl.static_range(8):
        row = row_base + sub * 16 + tl.arange(0, 16)
        offset = row[:, None] * K + col[None, :]
        x = _decode_mxfp4_tile(W, S, offset, col)
        tl.store(Q + offset, tl.clamp(x / sf, -448.0, 448.0).to(tl.float8e4nv))


def dsv41_mxfp4_to_fp8_128x128(weight, scale):
    """Convert packed E2M1 to dense FP8 with contiguous 128x128 block scales."""
    e, n, half = weight.shape
    k = half * 2
    if (n % 128 or k % 128 or scale.shape != (e, n, k // 32)
            or weight.device != scale.device or any(
                t.dtype != torch.uint8 or not t.is_contiguous() for t in (weight, scale)
            )):
        raise ValueError("expected aligned contiguous MXFP4 weights and UE8M0 bytes")
    q = weight.new_empty((e, n, k), dtype=torch.float8_e4m3fn)
    sf = weight.new_empty((e, n // 128, k // 128), dtype=torch.float32)
    with torch.cuda.device(weight.device):
        _mxfp4_to_fp8_128x128[(e * (n // 128), k // 128)](
            weight, scale, q, sf, k, num_warps=4,
        )
    return q, sf


@triton.jit
def _moe_quant_128(X, ROWS, ROUTES, Q, SF, M, K: tl.constexpr,
                   TOP_K: tl.constexpr, LIMIT: tl.constexpr):
    slot = tl.program_id(0).to(tl.int64)
    groups: tl.constexpr = 2 if K % 256 == 0 else 1
    g = tl.program_id(1) * groups + tl.arange(0, groups)
    col = g[:, None] * 128 + tl.arange(0, 128)[None, :]
    if TOP_K:
        row = tl.load(ROWS + slot).to(tl.int64)
        x = tl.load(X + (slot // TOP_K) * K + col).to(tl.float32)
        live = row >= 0
    else:
        row = slot
        live = tl.load(ROWS + row) >= 0
        gate = tl.load(X + row * (2 * K) + col, live, 0.).to(tl.float32)
        up = tl.load(X + row * (2 * K) + K + col, live, 0.).to(tl.float32)
        gate = tl.minimum(gate, LIMIT)
        x = gate * tl.sigmoid(gate) * tl.clamp(up, -LIMIT, LIMIT)
        if ROUTES is not None:
            x *= tl.load(ROUTES + row)
        x = x.to(tl.bfloat16).to(tl.float32)
    q, sf = _quant_128(x)
    valid = (row >= 0) & (row < M)
    tl.store(Q + row * K + col, q, valid)
    tl.store(SF + g.to(tl.int64) * M + row, tl.where(live, sf, 0.), valid)


def dsv41_moe_gather_quant_fp8_1x128(x, row_dst, topk_routes, m_padded, k, top_k):
    """Scatter live token copies into zero-padded expert segments."""
    if (x.shape != (len(x), k) or not x.is_contiguous() or k % 128 or m_padded % 128
            or x.dtype != torch.bfloat16 or row_dst.device != x.device
            or row_dst.dtype not in (torch.int32, torch.int64) or top_k <= 0
            or row_dst.numel() != len(x) * top_k or topk_routes.numel() != row_dst.numel()):
        raise ValueError("invalid grouped activation layout")
    q = x.new_zeros((m_padded, k), dtype=torch.float8_e4m3fn)
    sf = x.new_zeros((k // 128, m_padded), dtype=torch.float32)
    with torch.cuda.device(x.device):
        _moe_quant_128[(row_dst.numel(), k // (256 if k % 256 == 0 else 128))](
            x, row_dst.contiguous(), None, q, sf, m_padded, k, top_k, 0.,
        )
    return q, sf.t()


def dsv41_moe_swiglu_clamp_quant_fp8_1x128(
    gate_up, m_indices, swiglu_limit=10.0, *, grouped_weights=None,
):
    """Apply optional grouped route weights before BF16 rounding and FP8 quantization."""
    m, n = gate_up.shape
    k = n // 2
    if (m % 128 or n % 256 or not gate_up.is_contiguous()
            or gate_up.dtype != torch.bfloat16 or m_indices.device != gate_up.device
            or m_indices.dtype != torch.int32
            or m_indices.shape != (m,) or not m_indices.is_contiguous()
            or (grouped_weights is not None and (
                grouped_weights.device != gate_up.device or grouped_weights.dtype != torch.float32
                or grouped_weights.shape != (m,) or not grouped_weights.is_contiguous()))):
        raise ValueError("invalid grouped SwiGLU layout")
    q = gate_up.new_empty((m, k), dtype=torch.float8_e4m3fn)
    sf = gate_up.new_empty((k // 128, m), dtype=torch.float32)
    with torch.cuda.device(gate_up.device):
        _moe_quant_128[(m, k // (256 if k % 256 == 0 else 128))](
            gate_up, m_indices, grouped_weights, q, sf, m, k, 0, swiglu_limit,
        )
    return q, sf.t()


@triton.jit
def _quantize_groups(x):
    # Clamp before dividing by 448. Keep non-finites for the shared guard.
    scale = ue8m0_scale(tl.where(tl.abs(x) < 1e-4, 1e-4, x), 1)
    q = tl.clamp(x / scale[:, None], -448.0, 448.0).to(tl.float8e4nv)
    return q, scale


@triton.jit
def dsv41_act_quant_fp8_ue8m0_kernel(
    X, Y, S, M, GROUPS: tl.constexpr, LIMIT: tl.constexpr,
    SWIZZLE: tl.constexpr, BLOCK: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * BLOCK
    i = first + tl.arange(0, BLOCK)
    if SWIZZLE:
        stride: tl.constexpr = ((GROUPS + 3) // 4) * 4
        r, g = i // stride, i % stride
        tile = (r // 128) * (stride // 4) + g // 4
        dst = tile * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + g % 4
        # The last 128-row tile can be almost entirely padding at decode.
        if first >= M * stride:
            tl.store(S + dst, 0)
            return
        valid = (r < M) & (g < GROUPS)
        group = r * GROUPS + g
    else:
        group = i
        valid = group < M * GROUPS
    offset = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    if LIMIT is not None:
        src = offset + (group // GROUPS)[:, None] * (GROUPS * 32)
        gate = tl.load(X + src, valid[:, None], 0).to(tl.float32)
        up = tl.load(X + src + GROUPS * 32, valid[:, None], 0).to(tl.float32)
        gate = tl.minimum(gate, LIMIT)
        act = gate * tl.sigmoid(gate) * tl.clamp(up, -LIMIT, LIMIT)
        x = act.to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(X + offset, valid[:, None], 0).to(tl.float32)
    q, scale = _quantize_groups(x)
    tl.store(Y + offset, q, valid[:, None])
    exp = scale.to(tl.uint32, bitcast=True) >> 23
    if SWIZZLE:
        tl.store(S + dst, tl.where(valid, exp, 0))
    else:
        tl.store(S + group, exp, valid)


@triton.jit(do_not_specialize=["M", "aligned_m"])
def dsv41_act_quant_fp8_mn_fp32_kernel(
    X, Y, S, M, aligned_m, GROUPS: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr,
):
    group = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    r, g = group // GROUPS, group % GROUPS
    valid = r < M
    offset = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    if LIMIT is not None:
        src = offset + r[:, None] * (GROUPS * 32)
        gate = tl.load(X + src, valid[:, None], 0).to(tl.float32)
        up = tl.load(X + src + GROUPS * 32, valid[:, None], 0).to(tl.float32)
        gate = tl.minimum(gate, LIMIT)
        act = gate * tl.sigmoid(gate) * tl.clamp(up, -LIMIT, LIMIT)
        x = act.to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(X + offset, valid[:, None], 0).to(tl.float32)
    q, scale = _quantize_groups(x)
    tl.store(Y + offset, q, valid[:, None])
    tl.store(S + g * aligned_m + r, scale, valid)


@triton.jit
def decode_ue8m0_bytes(exp):
    # The zero byte is 2**-127 (an FP32 subnormal), 255 denotes NaN.
    bits = tl.where(exp == 0, 0x00400000, exp.to(tl.int32) << 23)
    return tl.where(exp == 255, 0x7FC00000, bits).to(tl.float32, bitcast=True)


@triton.jit
def dsv41_fp8_block32_gemm_kernel(
    A,
    AS,
    W,
    WS,
    OUT,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    tiles = tl.cdiv(N, BLOCK_N)
    m = (pid // tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = (pid % tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in range(K // 32):
        k = block * 32 + tl.arange(0, 32)
        a = tl.load(A + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0.0)
        sa = tl.load(AS + m * (K // 32) + block, m < M, 127)
        sw = tl.load(WS + (n // 32) * (K // 32) + block, n < N, 127)
        # Each K tile has its own pair of scales, so scale the partial dot
        # before adding it to the running FP32 accumulator.
        dot = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        acc += (
            dot
            * decode_ue8m0_bytes(sa)[:, None]
            * decode_ue8m0_bytes(sw)[None, :]
        )
    mask = (m[:, None] < M) & (n[None, :] < N)
    tl.store(OUT + m[:, None] * N + n[None, :], acc.to(tl.bfloat16), mask)


def dsv41_act_quant_fp8_ue8m0(x):
    """Return E4M3FN data and linear UE8M0 scales."""
    return _quantize(x, None, False)


def dsv41_act_quant_fp8_ue8m0_swizzled(x):
    """Write the padded FlashInfer scale tiles alongside the FP8 payload."""
    return _quantize(x, None, True)


def dsv41_swiglu_clamp_quant_fp8_ue8m0(gate_up, limit, *, swizzle=False):
    """Round the clamped SwiGLU to BF16 before group quantization."""
    return _quantize(gate_up, float(limit), swizzle)


def dsv41_act_quant_fp8_mn_fp32(x):
    """Emit the decoded group scales directly in Hopper's TMA layout."""
    return _quantize(x, None, False, mn_fp32=True)


def dsv41_swiglu_clamp_quant_fp8_mn_fp32(gate_up, limit):
    """Fuse BF16-rounded clamped SwiGLU and Hopper activation quantization."""
    return _quantize(gate_up, float(limit), False, mn_fp32=True)


def _quantize(x, limit, swizzle, *, mn_fp32=False):
    width = 64 if limit is not None else 32
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or x.size(-1) == 0
        or x.size(-1) % width
        or not x.is_contiguous()
    ):
        raise ValueError(
            f"expected contiguous CUDA BF16 [..., K] with K divisible by {width}"
        )
    m = x.numel() // x.size(-1)
    groups = x.size(-1) // width
    y = x.new_empty((*x.shape[:-1], groups * 32), dtype=torch.float8_e4m3fn)
    if mn_fp32:
        aligned_m = (m + 3) // 4 * 4
        buf = x.new_empty((groups, aligned_m), dtype=torch.float32)
        if not m:
            # PyTorch assigns stride 1 to the outer axis of a zero-width buffer.
            return y, buf.as_strided((0, groups), (1, 0))
        with torch.cuda.device(x.device):
            dsv41_act_quant_fp8_mn_fp32_kernel[(triton.cdiv(m * groups, 32),)](
                x, y, buf, m, aligned_m, groups, limit, BLOCK=32
            )
        return y, buf.t()[:m]
    shape = (
        (triton.cdiv(m, 128) * triton.cdiv(groups, 4) * 512,)
        if swizzle else (*x.shape[:-1], groups)
    )
    scales = x.new_empty(shape, dtype=torch.uint8)
    if m:
        with torch.cuda.device(x.device):
            dsv41_act_quant_fp8_ue8m0_kernel[(triton.cdiv(scales.numel(), 32),)](
                x, y, scales, m, groups, limit, swizzle, BLOCK=32
            )
    return y, scales if swizzle else scales.view(torch.float8_e8m0fnu)


@triton.jit
def _store_norm_groups(norm, Y, Q, S, row, start, D: tl.constexpr,
                       BLOCK: tl.constexpr, MN: tl.constexpr, SWIZZLE: tl.constexpr, aligned_m):
    groups: tl.constexpr = D // 32
    col = start + tl.arange(0, BLOCK)
    if Y is not None:
        tl.store(Y + row * D + col, norm, col < D)
    q, scale = _quantize_groups(tl.reshape(norm.to(tl.float32), (BLOCK // 32, 32)))
    tl.store(Q + row * D + col, tl.reshape(q, (BLOCK,)), col < D)
    g = start // 32 + tl.arange(0, BLOCK // 32)
    if MN:
        tl.store(S + g * aligned_m + row, scale, g < groups)
    else:
        exp = scale.to(tl.uint32, bitcast=True) >> 23
        if SWIZZLE:
            tiles: tl.constexpr = (groups + 3) // 4
            tile = (row // 128) * tiles + g // 4
            dst = tile * 512 + (row % 32) * 16 + ((row // 32) % 4) * 4 + g % 4
            tl.store(S + dst, exp, g < groups)
        else:
            tl.store(S + row * groups + g, exp, g < groups)


@triton.jit
def dsv41_rms_norm_quant_fp8_kernel(
    X, W, Y, Q, S, eps, M, aligned_m, stride_m, D: tl.constexpr, BLOCK: tl.constexpr,
    MN: tl.constexpr, SWIZZLE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if SWIZZLE:
        # Extra programs clear padding only, including unused groups in a tile.
        if row >= M:
            tiles: tl.constexpr = (D // 32 + 3) // 4
            dst = (row - M) * 512 + tl.arange(0, 512)
            r = (dst // 512 // tiles) * 128 + (dst % 512 // 16) + (dst % 16 // 4) * 32
            g = (dst // 512 % tiles) * 4 + dst % 4
            tl.store(S + dst, 0, (r >= M) | (g >= D // 32))
            return
    # Match dsv41_rms_norm's reduction tree even for multi-block rows.
    X_row = X + row * stride_m
    lane = tl.arange(0, BLOCK)
    if D <= BLOCK:
        x = tl.load(X_row + lane, lane < D, 0.).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        w = tl.load(W + lane, lane < D, 0.).to(tl.float32)
        norm = (x * inv * w).to(tl.bfloat16)
        _store_norm_groups(norm, Y, Q, S, row, 0, D, BLOCK, MN, SWIZZLE, aligned_m)
    else:
        sq = tl.zeros((BLOCK,), tl.float32)
        for start in range(0, D, BLOCK):
            i = start + lane
            x = tl.load(X_row + i, i < D, 0.).to(tl.float32)
            sq += x * x
        inv = tl.rsqrt(tl.sum(sq, 0) / D + eps)
        for start in range(0, D, BLOCK):
            i = start + lane
            x = tl.load(X_row + i, i < D, 0.).to(tl.float32)
            w = tl.load(W + i, i < D, 0.).to(tl.float32)
            norm = (x * inv * w).to(tl.bfloat16)
            _store_norm_groups(norm, Y, Q, S, row, start, D, BLOCK, MN, SWIZZLE, aligned_m)


def dsv41_rms_norm_quant_fp8(x, weight, eps, *, mn_fp32=False, swizzle=False, return_norm=False):
    """Quantize BF16-rounded RMSNorm, optionally retaining its indexer input."""
    if (not x.is_cuda or x.dtype != torch.bfloat16 or x.ndim < 1
            or not x.size(-1) or x.size(-1) % 32
            or (x.ndim not in (2, 3) and not x.is_contiguous())):
        raise ValueError("expected CUDA BF16 [..., D] with D divisible by 32 and 2D/3D or contiguous layout")
    d = x.size(-1)
    if x.stride(-1) != 1 or (x.ndim == 3 and x.size(1) > 1
                             and x.stride(0) != x.size(1) * x.stride(1)):
        x = x.contiguous()
    stride_m = d
    if x.ndim == 2 or (x.ndim == 3 and x.size(1) == 1):
        stride_m = x.stride(0)
    elif x.ndim == 3:
        stride_m = x.stride(1)
    if (weight.device != x.device or weight.shape != (d,) or not weight.is_contiguous()
            or weight.dtype not in (torch.float32, torch.bfloat16)):
        raise ValueError("expected contiguous FP32 or BF16 weight [D] on x.device")
    if mn_fp32 and swizzle:
        raise ValueError("MN-major and swizzled scale layouts are mutually exclusive")
    m, groups = x.numel() // d, d // 32
    aligned_m = (m + 3) // 4 * 4
    norm = x.new_empty(x.shape) if return_norm else None
    q = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
    padding_tiles = 0
    if mn_fp32:
        buf = x.new_empty((groups, aligned_m), dtype=torch.float32)
        scales = buf.as_strided((m, groups), (1, aligned_m))
    elif swizzle:
        tiles = triton.cdiv(m, 128) * triton.cdiv(groups, 4)
        scales = x.new_empty((tiles * 512,), dtype=torch.uint8)
        if m % 128 or groups % 4:
            padding_tiles = tiles
    else:
        scales = x.new_empty((*x.shape[:-1], groups), dtype=torch.uint8)
    if m:
        block = triton.next_power_of_2(d) if d <= 8192 else 1024
        with torch.cuda.device(x.device):
            dsv41_rms_norm_quant_fp8_kernel[(m + padding_tiles,)](
                x, weight, norm, q, scales, eps, m, aligned_m, stride_m, d, block, mn_fp32,
                swizzle, num_warps=8 if block >= 4096 else 4,
            )
    if not mn_fp32 and not swizzle:
        scales = scales.view(torch.float8_e8m0fnu)
    return (norm, q, scales) if return_norm else (q, scales)


def _select_fp8_gemm_config(m: int, n: int, k: int):
    """Return mode, M/N tile sizes, split count, warps and stages."""
    blocks = k // 32
    if m == 1 and k % 128 == 0 and n >= 512:
        # TP8 wo_b uses one split per 128-wide K tile.
        split = 8 if (n, k) == (5120, 1024) else 1
        while (n // 64) * split < 128 and 2 * split <= min(16, k // 128):
            split *= 2
        return "gemv", 1, 64, split, 4, 3
    if 0 < m <= 16:
        bm, bn = 16, (64 if n <= 2048 else 128)
        target, limit = 132, 8
    elif m <= 64:
        bm = 32
        bn = 128 if m > 32 and (n + 127) // 128 >= 16 else 64
        target, limit = 132, 8
    else:
        bm, bn = 64, (64 if n <= 2048 else 128)
        target, limit = 132, 4

    # Stop at the first power of two filling the target grid.
    tiles = ((m + bm - 1) // bm) * ((n + bn - 1) // bn)
    split = 1
    while 0 < tiles * split < target and split * 2 <= min(limit, blocks):
        split *= 2
    return "gemm", bm, bn, split, 4, 4 if blocks >= 4 else 2


@triton.jit
def dsv41_fp8_block32_gemm_splitk_kernel(
    A, AS, W, WS, DST, M,
    N: tl.constexpr, K: tl.constexpr, BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    tiles = tl.cdiv(N, BLOCK_N)
    m = (pid // tiles) * BLOCK_M + tl.arange(0, BLOCK_M)
    n = (pid % tiles) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for block in range(split, K // 32, SPLIT_K):
        k = block * 32 + tl.arange(0, 32)
        x = tl.load(A + m[:, None] * K + k[None, :], m[:, None] < M, 0.0)
        w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0.0)
        if AS is None:
            a, scale = _quantize_groups(x.to(tl.float32))
        else:
            a = x
            sa = tl.load(AS + m * (K // 32) + block, m < M, 127)
            scale = decode_ue8m0_bytes(sa)
        sw = tl.load(WS + (n // 32) * (K // 32) + block, n < N, 127)
        dot = tl.dot(a, tl.trans(w), out_dtype=tl.float32)
        acc += (
            dot
            * scale[:, None]
            * decode_ue8m0_bytes(sw)[None, :]
        )
    mask = (m[:, None] < M) & (n[None, :] < N)
    dst = DST + m[:, None] * N + n[None, :]
    if SPLIT_K == 1:
        tl.store(dst, acc.to(tl.bfloat16), mask)
    else:
        tl.store(dst + split.to(tl.int64) * M * N, acc, mask)


@triton.jit
def dsv41_fp8_block32_gemv_splitk_kernel(
    A, AS, W, WS, DST, N: tl.constexpr, K: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
):
    n = tl.program_id(0).to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(1)
    acc = tl.zeros((BLOCK_N,), tl.float32)
    for tile in range(split, K // 128, SPLIT_K):
        k = tile * 128 + tl.arange(0, 128)
        x = tl.load(A + k).to(tl.float32)
        group = tile * 4 + tl.arange(0, 4)
        if AS is None:
            q, scale = _quantize_groups(tl.reshape(x, (4, 32)))
            a = tl.reshape(q.to(tl.float32), (128,))
        else:
            a = x
            scale = decode_ue8m0_bytes(tl.load(AS + group))
        w = tl.load(W + n[:, None] * K + k[None, :], n[:, None] < N, 0.)
        products = tl.reshape(w.to(tl.float32) * a[None, :], (BLOCK_N, 4, 32))
        dot = tl.sum(products, axis=2)
        sw = tl.load(WS + (n[:, None] // 32) * (K // 32) + group[None, :],
                     n[:, None] < N, 127)
        scales = scale[None, :] * decode_ue8m0_bytes(sw)
        acc += tl.sum(dot * scales, axis=1)
    if SPLIT_K == 1:
        tl.store(DST + n, acc.to(tl.bfloat16), n < N)
    else:
        tl.store(DST + split.to(tl.int64) * N + n, acc, n < N)


# AS=None specializes the same reduction at compile time, preserving the
# prequantized path's group order and FP32 split boundaries.
@triton.jit
def dsv41_fp8_block32_gemv_bf16_splitk_kernel(
    X, W, WS, DST, N: tl.constexpr, K: tl.constexpr,
    BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
):
    dsv41_fp8_block32_gemv_splitk_kernel(X, None, W, WS, DST, N, K, BLOCK_N, SPLIT_K)


@triton.jit
def dsv41_fp8_block32_gemm_bf16_splitk_kernel(
    X, W, WS, DST, M, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, SPLIT_K: tl.constexpr,
):
    dsv41_fp8_block32_gemm_splitk_kernel(
        X, None, W, WS, DST, M, N, K, BLOCK_M, BLOCK_N, SPLIT_K
    )


@triton.jit
def dsv41_fp8_splitk_reduce_kernel(
    PARTIALS, OUT, size, SPLIT_K: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    acc = tl.zeros((BLOCK_SIZE,), tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(PARTIALS + i + split * size.to(tl.int64), i < size, 0.0)
    tl.store(OUT + i, acc.to(tl.bfloat16), i < size)


def dsv41_fp8_block32_linear_bf16(x, weight, weight_scale):
    """Fuse activation quantization into the small-M Hopper projection."""
    if x.ndim < 2 or weight.ndim != 2 or not x.is_cuda or x.dtype != torch.bfloat16:
        raise ValueError("expected CUDA BF16 [..., K] and weight [N, K]")
    n, k = weight.shape
    if (not n or not k or n % 32 or k % 32 or x.size(-1) != k
            or not 1 <= x.numel() // k <= 16 or weight_scale.shape != (n // 32, k // 32)
            or any(t.device != x.device or not t.is_contiguous() for t in (x, weight, weight_scale))):
        raise ValueError("expected contiguous block-32 operands on one device and 1..16 rows")
    if weight.dtype != torch.float8_e4m3fn or weight_scale.dtype not in (torch.uint8, torch.float8_e8m0fnu):
        raise TypeError("expected E4M3FN weight and UE8M0 scales")
    out = _launch_block32(x.flatten(0, -2), None, weight, weight_scale)
    return out.view(*x.shape[:-1], n)


def dsv41_fp8_block32_gemm(a, a_scale, weight, weight_scale):
    return _launch_block32(a, a_scale, weight, weight_scale)


def _launch_block32(a, a_scale, weight, weight_scale):
    """Launch on validated contiguous [M,K] and [N,K] E4M3FN operands."""
    m, k = a.shape
    n = weight.size(0)
    out = a.new_empty((m, n), dtype=torch.bfloat16)
    if m and n:
        mode, bm, bn, split, warps, stages = _select_fp8_gemm_config(m, n, k)
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn), split)
        with torch.cuda.device(a.device):
            dst = out
            if split > 1:
                dst = out.new_empty((split, m, n), dtype=torch.float32)
            sw = weight_scale.view(torch.uint8)
            if a_scale is None:
                gemv = dsv41_fp8_block32_gemv_bf16_splitk_kernel
                gemm = dsv41_fp8_block32_gemm_bf16_splitk_kernel
                args = (a, weight, sw, dst)
            else:
                gemv = dsv41_fp8_block32_gemv_splitk_kernel
                gemm = dsv41_fp8_block32_gemm_splitk_kernel
                args = (a, a_scale.view(torch.uint8), weight, sw, dst)
            if mode == "gemv":
                gemv[grid](*args, n, k, bn, split, num_warps=warps, num_stages=stages)
            else:
                gemm[grid](*args, m, n, k, bm, bn, split, num_warps=warps, num_stages=stages)
            if split > 1:
                dsv41_fp8_splitk_reduce_kernel[(triton.cdiv(m * n, 256),)](
                    dst, out, m * n, split, 256, num_warps=4,
                )
    return out


@triton.jit
def dsv41_moe_quantize_kernel(
    X,
    ROWS,
    SF_ROWS,
    ROUTES,
    Y,
    S,
    TOTAL_LIVE,
    K: tl.constexpr,
    TOP_K: tl.constexpr,
    GROUPS: tl.constexpr,
    SWIGLU: tl.constexpr,
    NATIVE_MX: tl.constexpr,
):
    # One slot is one (token, selected expert) pair. Only live slots read
    # GEMM output, even when the backend requires padding between experts.
    slot = tl.program_id(0).to(tl.int64)
    row = tl.load(ROWS + slot).to(tl.int64)
    if row >= tl.load(TOTAL_LIVE):
        return
    g = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    col = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    if SWIGLU:
        gate = tl.load(X + row * (2 * K) + col).to(tl.float32)
        up = tl.load(X + row * (2 * K) + K + col).to(tl.float32)
        gate = tl.minimum(gate, 10.0)
        weighted = gate * tl.sigmoid(gate) * tl.clamp(up, -10.0, 10.0)
        weighted *= tl.load(ROUTES + slot)
        x = weighted.to(tl.bfloat16).to(tl.float32)
    else:
        x = tl.load(X + (slot // TOP_K) * K + col).to(tl.float32)
    q, scale = _quantize_groups(x)
    if NATIVE_MX:
        tl.store(Y + row * K + col, q)
        # FlashInfer 128x4 tiles: [row/128, g/4, row%32, (row/32)%4, g%4].
        r = tl.load(SF_ROWS + slot).to(tl.int64)
        tile = (r // 128) * (K // 128) + (g // 4)
        dst = tile * 512 + (r % 32) * 16 + ((r // 32) % 4) * 4 + g % 4
        tl.store(S + dst, scale.to(tl.uint32, bitcast=True) >> 23)
    else:
        # Hopper WGMMA consumes BF16 activations. Round them through the
        # released FP8 format before supplying the activation operand.
        tl.store(Y + row * K + col, q.to(tl.float32) * scale[:, None])


@triton.jit
def dsv41_moe_reduce_kernel(
    X, ROWS, OUT, TOTAL_LIVE, H: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    total_live = tl.load(TOTAL_LIVE)
    for lane in tl.static_range(TOP_K):
        row = tl.load(ROWS + token * TOP_K + lane).to(tl.int64)
        total += tl.load(X + row * H + col, row < total_live, 0.0).to(tl.float32)
    tl.store(OUT + token * H + col, total.to(tl.bfloat16))


@triton.jit
def dsv41_moe_reduce_add_kernel(
    X, ROWS, OUT, TOTAL_LIVE, SHARED, H: tl.constexpr, TOP_K: tl.constexpr, BLOCK: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    total = tl.zeros((BLOCK,), tl.float32)
    total_live = tl.load(TOTAL_LIVE)
    for lane in tl.static_range(TOP_K):
        row = tl.load(ROWS + token * TOP_K + lane).to(tl.int64)
        live = (row >= 0) & (row < total_live) & (col < H)
        total += tl.load(X + row * H + col, live, 0.0).to(tl.float32)
    subtotal = total.to(tl.bfloat16)
    if SHARED is not None:
        shared = tl.load(SHARED + token * H + col, col < H, 0.).to(tl.float32)
        subtotal = (subtotal.to(tl.float32) + shared).to(tl.bfloat16)
    tl.store(OUT + token * H + col, subtotal, col < H)


def dsv41_moe_reduce(down, rows, total_live, *, shared=None, out=None):
    """Sum [tokens, top_k] routes in lane order, then add the shared expert."""
    if (not down.is_cuda or down.ndim != 2 or not down.is_contiguous()
            or down.dtype != torch.bfloat16 or not down.size(1)):
        raise ValueError("expected contiguous CUDA BF16 down [rows, hidden]")
    if (rows.ndim != 2 or not rows.size(1) or total_live.numel() != 1
            or any(t.device != down.device or t.dtype not in (torch.int32, torch.int64)
                   or not t.is_contiguous() for t in (rows, total_live))):
        raise ValueError("expected contiguous integer rows [tokens, top_k] and scalar total_live")
    tokens, top_k = rows.shape
    hidden = down.size(1)
    for t in (shared, out):
        if t is not None and (t.shape != (tokens, hidden) or t.device != down.device
                              or t.dtype != torch.bfloat16 or not t.is_contiguous()):
            raise ValueError("expected contiguous BF16 [tokens, hidden] on down.device")
    if out is None:
        out = down.new_empty((tokens, hidden))
    if tokens:
        with torch.cuda.device(down.device):
            dsv41_moe_reduce_add_kernel[(tokens, triton.cdiv(hidden, 256))](
                down, rows, out, total_live, shared, hidden, top_k, 256,
            )
    return out
