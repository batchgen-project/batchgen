"""Fused V4.1 normalization, interleaved RoPE and KV encoding."""

import math

import torch
import triton
import triton.language as tl

from .ue8m0 import ue8m0_scale

MODULE_CONTRACT = {
    "purpose": "Normalize, rotate and quantize V4.1 rows and transfer windows and EP8 packets.",
    "state_lifetime": "process",
    "owned_mutable_state": ("_INV_FREQ_CACHE",),
    "allowed_collaborators": ("batchgen_kernels.triton.ue8m0",),
}

_INV_FREQ_CACHE = {}
_REAL = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def dsv41_ep8_pack_kernel(
    X, Ids, Scales, Packet, Meta, xs, xi, ids, idi, ss, si,
    D: tl.constexpr, K: tl.constexpr, COLS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + row * xs + col * xi, col < D, 0)
    tl.store(Packet + row * COLS + col, x, col < D)
    if tile == 0:
        i = tl.arange(0, 16)
        expert = tl.load(Ids + row * ids + i * idi, i < K, 0).to(tl.float32)
        weight = tl.load(Scales + row * ss + (i - K) * si, (i >= K) & (i < 2 * K), 0.)
        tl.store(Meta + row * (COLS // 2) + i, tl.where(i < K, expert, weight),
                 i < (COLS - D) // 2)


@triton.jit
def dsv41_ep8_local_kernel(
    Packet, Meta, X, Ids, Scales, base,
    D: tl.constexpr, K: tl.constexpr, COLS: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(Packet + row * COLS + col, col < D, 0)
    tl.store(X + row * D + col, x, col < D)
    if tile == 0:
        i = tl.arange(0, 8)
        meta = Meta + row * (COLS // 2) + i
        local = tl.load(meta, i < K, 0.).to(tl.int32) - base
        weight = tl.load(meta + K, i < K, 0.)
        owned = (local >= 0) & (local < E)
        tl.store(Ids + row * K + i, tl.where(owned, local, 0), i < K)
        tl.store(Scales + row * K + i, tl.where(owned, weight, 0.), i < K)


def dsv41_ep8_pack(x, ids, scales, packet):
    rows, hidden = x.shape
    k = ids.size(1)
    if k not in (3, 6) or scales.shape != ids.shape or len(ids) != rows:
        raise ValueError("expected three or six EP8 routes per row")
    meta = packet[:, hidden:].view(torch.float32)
    with torch.cuda.device(x.device):
        dsv41_ep8_pack_kernel[(rows, triton.cdiv(hidden, 1024))](
            x, ids, scales, packet, meta, *x.stride(), *ids.stride(), *scales.stride(),
            hidden, k, packet.size(1), 1024,
        )
    return packet


def dsv41_ep8_local(packet, hidden, k, rank, experts):
    rows, cols = packet.shape
    if k not in (3, 6) or cols < hidden + 4 * k:
        raise ValueError("invalid EP8 packet width")
    x = packet.new_empty((rows, hidden))
    ids = packet.new_empty((rows, k), dtype=torch.long)
    scales = packet.new_empty((rows, k), dtype=torch.float32)
    meta = packet[:, hidden:].view(torch.float32)
    with torch.cuda.device(packet.device):
        dsv41_ep8_local_kernel[(rows, triton.cdiv(hidden, 1024))](
            packet, meta, x, ids, scales, rank * experts, hidden, k, cols, experts, 1024,
        )
    return x, ids, scales


@triton.jit
def dsv41_rms_norm_kernel(X, W, Y, eps, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * D
    lane = tl.arange(0, BLOCK)
    if D <= BLOCK:
        x = tl.load(X + row + lane, lane < D, 0.).to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
        w = tl.load(W + lane, lane < D, 0.).to(tl.float32)
        tl.store(Y + row + lane, x * inv * w, lane < D)
    else:
        sq = tl.zeros((BLOCK,), tl.float32)
        for start in range(0, D, BLOCK):
            i = start + lane
            x = tl.load(X + row + i, i < D, 0.).to(tl.float32)
            sq += x * x
        inv = tl.rsqrt(tl.sum(sq, 0) / D + eps)
        for start in range(0, D, BLOCK):
            i = start + lane
            x = tl.load(X + row + i, i < D, 0.).to(tl.float32)
            w = tl.load(W + i, i < D, 0.).to(tl.float32)
            tl.store(Y + row + i, x * inv * w, i < D)


@triton.jit
def dsv41_rotary_kernel(
    X, Pos, Freq, Y, stride_b, stride_q, Q: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, R: tl.constexpr, INVERSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // H
    pos = tl.load(Pos + token // Q * stride_b + token % Q * stride_q).to(tl.float32)
    base = row * D
    for start in range(0, D - R, 512):
        i = start + tl.arange(0, 512)
        prefix = tl.load(X + base + i, i < D - R, 0)
        tl.store(Y + base + i, prefix, i < D - R)
    for start in range(0, R // 2, 64):
        pair = start + tl.arange(0, 64)
        angle = pos * tl.load(Freq + pair, pair < R // 2, 0.)
        c = tl.cos(angle)
        s = tl.sin(angle)
        if INVERSE:
            s = -s
        j = start * 2 + tl.arange(0, 128)
        offset = base + (D - R) + j
        values = tl.load(X + offset, j < R, 0.).to(tl.float32)
        even, odd = tl.split(tl.reshape(values, (64, 2)))
        result = tl.join(even * c - odd * s, even * s + odd * c)
        tl.store(Y + offset, tl.reshape(result, (128,)), j < R)


@triton.jit
def _fp8(x):
    scale = ue8m0_scale(tl.where(tl.abs(x) < 1e-4, 1e-4, x), 1)
    q = tl.clamp(tl.div_rn(x, scale[:, None]), -448., 448.).to(tl.float8e4nv)
    return q, scale


@triton.jit
def dsv41_fp8_kernel(X, Y, D: tl.constexpr, PACK: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tl.cdiv(D, 256)
    g = pid % tl.cdiv(D, 256) * 8 + tl.arange(0, 8)
    i = g[:, None] * 32 + tl.arange(0, 32)[None, :]
    x = tl.load(X + row * D + i, i < D, 0.).to(tl.float32)
    q, scale = _fp8(x)
    if PACK:
        dst = Y + row * (D + tl.cdiv(D, 32))
        tl.store(dst + i, q.to(tl.uint8, bitcast=True), i < D)
        exponent = (scale.to(tl.uint32, bitcast=True) >> 23).to(tl.uint8)
        tl.store(dst + D + g, exponent, g * 32 < D)
    else:
        tl.store(Y + row * D + i, q.to(tl.float32) * scale[:, None], i < D)


@triton.jit
def _e2m1(v):
    a = tl.abs(v)
    code = (a > 0.25).to(tl.uint8)
    code += (a >= 0.75).to(tl.uint8) + (a >= 1.75).to(tl.uint8) + (a >= 3.5).to(tl.uint8)
    code += (a > 1.25).to(tl.uint8) + (a > 2.5).to(tl.uint8) + (a > 5.).to(tl.uint8)
    sign = (v.to(tl.uint32, bitcast=True) >> 31).to(tl.uint8)
    return (code | (sign << 3)).to(tl.uint8)


@triton.jit
def _fp4_scale(amax):
    raw = tl.div_rn(tl.maximum(amax, 6. * 2. ** -126), 6.)
    bits = tl.maximum(raw.to(tl.uint32, bitcast=True), 0x00800000)
    return ((bits + 0x007fffff) & 0x7f800000).to(tl.float32, bitcast=True)


@triton.jit
def _round_fp4(values):
    raw = tl.reshape(values.to(tl.uint16, bitcast=True), (4, 32))
    x = (raw.to(tl.uint32) << 16).to(tl.float32, bitcast=True)
    scale = _fp4_scale(tl.max(tl.abs(x), 1))[:, None]
    # Reconstruct subnormal magnitudes in units of the smallest normal.
    # Division can flush their numerator. Restore the sign even for zero.
    mag_bits = raw & 0x7fff
    tiny = mag_bits < 128
    # Only the two lowest scales can round a subnormal to a nonzero level.
    units = mag_bits.to(tl.float32) * (2. ** -7)
    small = tl.where(scale == 2. ** -126, units,
                     tl.where(scale == 2. ** -125, units * 0.5, 0.))
    ratio = tl.div_rn(tl.where(tiny, 0., tl.abs(x)), scale)
    code = _e2m1(tl.where(tiny, small, ratio)) | ((raw >> 12).to(tl.uint8) & 8)
    mag = (code & 7).to(tl.float32)
    level = tl.where(mag < 4, mag * 0.5, tl.where(mag == 7, 6., mag - 2.))
    # Preserve negative zero when small negative values round to zero.
    product = (level * scale).to(tl.uint32, bitcast=True)
    product = tl.where((level == 0.5) & (scale == 2. ** -126), 0x00400000, product)
    bits = product | ((code.to(tl.uint32) & 8) << 28)
    return tl.reshape((bits >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True), (128,))


@triton.jit
def dsv41_round_fp4_uncompressed_kernel(X, Y):
    i = tl.program_id(0).to(tl.int64) * 128 + tl.arange(0, 128)
    tl.store(Y + i, _round_fp4(tl.load(X + i)))


@triton.jit
def dsv41_rotary_round_kernel(
    X, Pos, Freq, Y, stride_b, stride_q, Q: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, R: tl.constexpr, INVERSE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // H
    pos = tl.load(Pos + token // Q * stride_b + token % Q * stride_q).to(tl.float32)
    lane = tl.arange(0, D)
    i = row * D + lane
    x = tl.load(X + i)
    pair = tl.arange(0, D // 2) - (D - R) // 2
    angle = pos * tl.load(Freq + pair, pair >= 0, 0.)
    c = tl.cos(angle)
    s = tl.sin(angle)
    if INVERSE:
        s = -s
    even, odd = tl.split(tl.reshape(x.to(tl.float32), (D // 2, 2)))
    result = tl.join(even * c - odd * s, even * s + odd * c)
    # Preserve the intermediate store's rounding before taking group maxima.
    rotated = tl.where(lane < D - R, x, tl.reshape(result, (D,)).to(x.dtype))
    if INVERSE:
        q, scale = _fp8(tl.reshape(rotated.to(tl.float32), (D // 32, 32)))
        tl.store(Y + i, tl.reshape(q.to(tl.float32) * scale[:, None], (D,)))
    else:
        tl.store(Y + i, _round_fp4(rotated))


@triton.jit
def dsv41_quantize_fp4_pack_kernel(X, Y, D: tl.constexpr, GROUP: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // tl.cdiv(D, GROUP * 8)
    g = pid % tl.cdiv(D, GROUP * 8) * 8 + tl.arange(0, 8)
    i = g[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    x = tl.load(X + row * D + i, i < D, 0.).to(tl.float32)
    a = tl.abs(x)
    amax = tl.max(tl.where(a < float("inf"), a, float("inf")), 1)
    amax = tl.inline_asm_elementwise(
        "{ .reg .pred ok; setp.lt.f32 ok, $1, 0f7F800000; @!ok trap; mov.b32 $0, $1; }",
        constraints="=f,f", args=[amax], dtype=tl.float32, is_pure=False, pack=1,
    )
    if GROUP == 16:
        f8 = tl.div_rn(tl.maximum(amax, 6. * 2. ** -9), 6.).to(tl.float8e4nv)
        scale = f8.to(tl.float32)
        byte = f8.to(tl.uint8, bitcast=True)
    else:
        scale = _fp4_scale(amax)
        byte = (scale.to(tl.uint32, bitcast=True) >> 23).to(tl.uint8)
    code = _e2m1(tl.div_rn(x, scale[:, None]))
    lo, hi = tl.split(tl.reshape(code, (8, GROUP // 2, 2)))
    j = g[:, None] * (GROUP // 2) + tl.arange(0, GROUP // 2)[None, :]
    dst = Y + row * (D // 2 + tl.cdiv(D, GROUP))
    tl.store(dst + j, lo | (hi << 4), j < D // 2)
    tl.store(dst + D // 2 + g, byte, g * GROUP < D)


def _width(x):
    if (not isinstance(x, torch.Tensor) or not x.ndim or not x.size(-1)
            or x.dtype not in _REAL or not x.is_contiguous()):
        raise ValueError("expected contiguous floating x with positive width")
    return x.size(-1)


def _check(t, name, device, shape, types):
    if (not isinstance(t, torch.Tensor) or t.device != device
            or t.shape != shape or t.dtype not in types):
        raise ValueError(f"expected {name} {shape} on {device} with dtype in {types}")


def _output(x, out, width, dtype):
    shape = (*x.shape[:-1], width)
    if out is not None:
        _check(out, "out", x.device, shape, (dtype,))
        if not out.is_contiguous():
            raise ValueError("expected contiguous out")
    if not x.is_cuda:
        raise ValueError("expected CUDA x")
    return torch.empty(shape, device=x.device, dtype=dtype) if out is None else out


def dsv41_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-20,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    d = _width(x)
    _check(weight, "weight", x.device, (d,), _REAL)
    if not weight.is_contiguous():
        raise ValueError("expected contiguous weight")
    out = _output(x, out, d, x.dtype)
    rows = x.numel() // d
    if rows:
        block = triton.next_power_of_2(d) if d <= 8192 else 1024
        with torch.cuda.device(x.device):
            dsv41_rms_norm_kernel[(rows,)](
                x, weight, out, eps, d, block, num_warps=8 if block >= 4096 else 4,
            )
    return out


def _inv_freq(device, compressed, base, length, factor, fast, slow, d):
    key = (device.type, device.index, bool(compressed), float(base), int(length),
           float(factor), float(fast), float(slow), int(d))
    cached = _INV_FREQ_CACHE.get(key)
    if cached is not None:
        freq, ready = cached
        if not torch.cuda.is_current_stream_capturing():
            ready.wait()
        return freq

    # Match eager CUDA pow and reciprocal rounding even at long positions.
    channels = torch.linspace(0, d - 2, d // 2, device=device, dtype=torch.float32)
    freq = 1.0 / (base ** (channels / d))
    if compressed and length > 0:
        def boundary(beta):
            return d * math.log(length / (beta * 2 * math.pi)) / (2 * math.log(base))

        lo = max(0, math.floor(boundary(fast)))
        hi = min(d - 1, math.ceil(boundary(slow)))
        ramp = (channels * 0.5 - lo) / max(hi - lo, 1e-3)
        smooth = 1 - ramp.clamp(0, 1)
        freq = freq / factor * (1 - smooth) + freq * smooth
    # A cold capture owns its allocations. Never publish them to other graphs.
    if not torch.cuda.is_current_stream_capturing():
        ready = torch.cuda.Event()
        ready.record()
        _INV_FREQ_CACHE[key] = freq, ready
    return freq


def _run_rotary(
    x: torch.Tensor, positions: torch.Tensor, *, compressed: bool,
    base: float | None = None, original_seq_len: int = 65536, rope_factor: float = 16.0,
    beta_fast: float = 32.0, beta_slow: float = 1.0, inverse: bool = False,
    rotary_dim: int = 64, out: torch.Tensor | None = None, fused=False,
) -> torch.Tensor:
    """Warm each configuration before capture for a single-launch replay."""
    d = _width(x)
    if x.ndim not in (3, 4):
        raise ValueError("expected [B,Q,D] or [B,Q,H,D]")
    if not 0 < rotary_dim <= d or rotary_dim % 2:
        raise ValueError("expected positive even rotary_dim no larger than D")
    _check(positions, "positions", x.device, x.shape[:2], (torch.int32, torch.int64))
    out = _output(x, out, d, x.dtype)
    rows = x.numel() // d
    if not rows:
        return out
    if base is None:
        base = 160000.0 if compressed else 10000.0
    with torch.cuda.device(x.device):
        freq = _inv_freq(x.device, compressed, base, original_seq_len, rope_factor,
                         beta_fast, beta_slow, rotary_dim)
        heads = x.size(2) if x.ndim == 4 else 1
        kernel = dsv41_rotary_round_kernel if fused else dsv41_rotary_kernel
        kernel[(rows,)](
            x, positions, freq, out, *positions.stride(), x.size(1), heads, d,
            rotary_dim, inverse, num_warps=4,
        )
    return out


def dsv41_rotary(
    x: torch.Tensor, positions: torch.Tensor, *, compressed: bool,
    base: float | None = None, original_seq_len: int = 65536, rope_factor: float = 16.0,
    beta_fast: float = 32.0, beta_slow: float = 1.0, inverse: bool = False,
    rotary_dim: int = 64, out: torch.Tensor | None = None,
) -> torch.Tensor:
    return _run_rotary(
        x, positions, compressed=compressed, base=base, original_seq_len=original_seq_len,
        rope_factor=rope_factor, beta_fast=beta_fast, beta_slow=beta_slow, inverse=inverse,
        rotary_dim=rotary_dim, out=out,
    )


def dsv41_rotary_inv_round_fp8(x, positions, *, compressed, **kwargs):
    if _width(x) != 512:
        raise ValueError("expected attention output of width 512")
    return _run_rotary(x, positions, compressed=compressed, inverse=True, fused=True, **kwargs)


def dsv41_rotary_round_fp4(x, positions, **kwargs):
    if _width(x) != 128 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 index queries of width 128")
    return _run_rotary(x, positions, compressed=True, inverse=False, fused=True, **kwargs)


def _run_fp8(x, out, pack):
    d = _width(x)
    width = d + triton.cdiv(d, 32) if pack else d
    out = _output(x, out, width, torch.uint8 if pack else x.dtype)
    if x.numel():
        grid = (x.numel() // d * triton.cdiv(d, 256),)
        with torch.cuda.device(x.device):
            dsv41_fp8_kernel[grid](x, out, d, pack, num_warps=4)
    return out


def dsv41_round_fp8_groups(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _run_fp8(x, out, False)


def dsv41_quantize_window_pack(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    return _run_fp8(x, out, True)


def dsv41_quantize_fp4_pack(
    x: torch.Tensor, *, compressed: bool, out: torch.Tensor | None = None,
) -> torch.Tensor:
    d = _width(x)
    if d % 2:
        raise ValueError("packed FP4 requires an even head width")
    group = 16 if compressed else 32
    out = _output(x, out, d // 2 + triton.cdiv(d, group), torch.uint8)
    if x.numel():
        grid = (x.numel() // d * triton.cdiv(d, group * 8),)
        with torch.cuda.device(x.device):
            dsv41_quantize_fp4_pack_kernel[grid](x, out, d, group, num_warps=4)
    return out


def dsv41_round_fp4_uncompressed(x):
    if _width(x) != 128 or x.dtype != torch.bfloat16:
        raise ValueError("expected BF16 index queries of width 128")
    out = _output(x, None, 128, x.dtype)
    if x.numel():
        with torch.cuda.device(x.device):
            dsv41_round_fp4_uncompressed_kernel[(x.numel() // 128,)](x, out, num_warps=4)
    return out


@triton.jit
def dsv41_window_commit_all_kernel(Ptrs, Stage, Rows, Live, WIDTH: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    if tl.load(Live + token):
        pool = tl.load(Ptrs + layer).to(tl.pointer_type(tl.uint8))
        row = tl.load(Rows + token).to(tl.int64)
        d = tl.arange(0, 1024)
        data = tl.load(Stage + (layer * tl.num_programs(0).to(tl.int64) + token) * WIDTH + d, d < WIDTH, 0)
        tl.store(pool + row * WIDTH + d, data, d < WIDTH)


@triton.jit
def dsv41_decode_window_gather_kernel(Ptrs, Rows, Active, Out, LAYERS: tl.constexpr, WIDTH: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    pool = tl.load(Ptrs + layer).to(tl.pointer_type(tl.uint8))
    row = tl.load(Rows + b).to(tl.int64)
    d = tl.arange(0, 1024)
    data = tl.load(pool + row * WIDTH + d, tl.load(Active + b) & (d < WIDTH), 0)
    tl.store(Out + (b * LAYERS + layer) * WIDTH + d, data, d < WIDTH)


def _window_args(ptrs, rows, mask, layers, width):
    if not ptrs.is_cuda or not 0 < width <= 1024 or layers < 1:
        raise ValueError("invalid CUDA window geometry")
    _check(ptrs, "window_ptrs", ptrs.device, (layers,), (torch.int64,))
    _check(rows, "rows", ptrs.device, mask.shape, (torch.int32, torch.int64))
    _check(mask, "mask", ptrs.device, rows.shape, (torch.bool,))
    if not all(t.is_contiguous() for t in (ptrs, rows, mask)):
        raise ValueError("expected contiguous window metadata")


def dsv41_window_pool_ptrs(pools):
    """Build a contiguous int64 device table of window pool base addresses."""
    if not pools or not pools[0].is_cuda:
        return None
    device = pools[0].device
    return torch.tensor(
        [pool.data_ptr() for pool in pools], dtype=torch.int64, device=device
    )


def dsv41_window_commit_all(window_ptrs, staged_window, dst_rows, live_mask):
    """Live destinations must be unique and in bounds in every layer."""
    layers, b, q, width = staged_window.shape
    _window_args(window_ptrs, dst_rows, live_mask, layers, width)
    _check(staged_window, "staged_window", window_ptrs.device, (layers, b, q, width), (torch.uint8,))
    if not staged_window.is_contiguous() or dst_rows.shape != (b, q):
        raise ValueError("expected contiguous staging and [B,Q] rows")
    if b * q:
        with torch.cuda.device(window_ptrs.device):
            dsv41_window_commit_all_kernel[(b * q, layers)](
                window_ptrs, staged_window, dst_rows, live_mask, width,
            )


def dsv41_decode_window_gather(window_ptrs, rows, active, num_layers=40, width=528):
    """Read active rows from contiguous byte pools, zeroing inactive lanes."""
    _window_args(window_ptrs, rows, active, num_layers, width)
    if rows.ndim != 1:
        raise ValueError("expected [B] rows")
    out = rows.new_empty((rows.numel(), num_layers, width), dtype=torch.uint8)
    if rows.numel():
        with torch.cuda.device(rows.device):
            dsv41_decode_window_gather_kernel[(rows.numel(), num_layers)](
                window_ptrs, rows, active, out, num_layers, width,
            )
    return out
