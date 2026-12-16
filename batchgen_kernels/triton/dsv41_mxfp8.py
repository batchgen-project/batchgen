"""Group-32 activation quantization and Hopper FP8 block GEMM for V4.1."""

import torch
import triton
import triton.language as tl

from .ue8m0 import ue8m0_scale

MODULE_CONTRACT = {
    "purpose": "Quantize V4.1 activations and accumulate scaled FP8 products.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.triton.ue8m0",),
}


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
