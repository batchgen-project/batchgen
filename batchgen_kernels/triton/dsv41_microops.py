"""Fused V4.1 normalization, interleaved RoPE and KV encoding."""

import math

import torch
import triton
import triton.language as tl

from .ue8m0 import ue8m0_scale

MODULE_CONTRACT = {
    "purpose": "Normalize and rotate V4.1 rows, encode, publish and index KV caches, and transfer EP8 packets.",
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
    D: tl.constexpr, R: tl.constexpr, INVERSE: tl.constexpr, OUT_H: tl.constexpr,
    ZERO_PAD: tl.constexpr = True,
):
    row = tl.program_id(0).to(tl.int64)
    heads: tl.constexpr = OUT_H if ZERO_PAD else H
    token = row // heads
    head = row % heads
    row = token * OUT_H + head
    if ZERO_PAD and OUT_H > H:
        if head >= H:
            for start in range(0, D, 512):
                i = start + tl.arange(0, 512)
                tl.store(Y + row * D + i, 0., i < D)
            return
    pos = tl.load(Pos + token // Q * stride_b + token % Q * stride_q).to(tl.float32)
    base = (token * H + head) * D
    for start in range(0, D - R, 512):
        i = start + tl.arange(0, 512)
        prefix = tl.load(X + base + i, i < D - R, 0)
        tl.store(Y + row * D + i, prefix, i < D - R)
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
        tl.store(Y + row * D + (D - R) + j, tl.reshape(result, (128,)), j < R)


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
def _rotate_row(x, pos, Freq, D: tl.constexpr, R: tl.constexpr, INVERSE: tl.constexpr):
    lane = tl.arange(0, D)
    pair = tl.arange(0, D // 2) - (D - R) // 2
    angle = pos * tl.load(Freq + pair, pair >= 0, 0.)
    c = tl.cos(angle)
    s = tl.sin(angle)
    if INVERSE:
        s = -s
    even, odd = tl.split(tl.reshape(x.to(tl.float32), (D // 2, 2)))
    result = tl.join(even * c - odd * s, even * s + odd * c)
    # Preserve the intermediate store's rounding before taking group maxima.
    return tl.where(lane < D - R, x, tl.reshape(result, (D,)).to(x.dtype))


@triton.jit
def dsv41_rotary_round_kernel(
    X, Pos, Freq, Y, stride_b, stride_q, Q: tl.constexpr, H: tl.constexpr,
    D: tl.constexpr, R: tl.constexpr, INVERSE: tl.constexpr,
    xb=None, xq=None, xh=None,
):
    row = tl.program_id(0).to(tl.int64)
    token = row // H
    pos = tl.load(Pos + token // Q * stride_b + token % Q * stride_q).to(tl.float32)
    lane = tl.arange(0, D)
    i = row * D + lane
    if xb is None:
        x = tl.load(X + i)
    else:
        x = tl.load(X + token // Q * xb + token % Q * xq + row % H * xh + lane)
    rotated = _rotate_row(x, pos, Freq, D, R, INVERSE)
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


def _width(x, *, head_view=False):
    if (not isinstance(x, torch.Tensor) or not x.ndim or not x.size(-1)
            or x.dtype not in _REAL or not (x.is_contiguous() or (
                head_view and x.ndim == 4 and x.stride(-1) == 1))):
        raise ValueError("expected contiguous floating x with positive width")
    return x.size(-1)


def _check(t, name, device, shape, types):
    if (not isinstance(t, torch.Tensor) or t.device != device
            or t.shape != shape or t.dtype not in types):
        raise ValueError(f"expected {name} {shape} on {device} with dtype in {types}")


def _output(x, out, width, dtype, pad_heads=None):
    shape = (*x.shape[:-1], width) if pad_heads is None else (*x.shape[:2], pad_heads, width)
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
    rotary_dim: int = 64, pad_heads: int | None = None, out: torch.Tensor | None = None, fused=False,
    zero_pad: bool = True,
) -> torch.Tensor:
    """Warm each configuration before capture for a single-launch replay."""
    d = _width(x, head_view=fused and inverse)
    if x.ndim not in (3, 4):
        raise ValueError("expected [B,Q,D] or [B,Q,H,D]")
    if not 0 < rotary_dim <= d or rotary_dim % 2:
        raise ValueError("expected positive even rotary_dim no larger than D")
    _check(positions, "positions", x.device, x.shape[:2], (torch.int32, torch.int64))
    heads = x.size(2) if x.ndim == 4 else 1
    if pad_heads is not None and (
        fused or x.ndim != 4 or type(pad_heads) is not int or pad_heads < heads
    ):
        raise ValueError("pad_heads requires unfused [B,Q,H,D] input and an integer >= H")
    skip_pad = pad_heads is not None and out is not None and not zero_pad
    out = _output(x, out, d, x.dtype, pad_heads)
    rows = (x if skip_pad else out).numel() // d
    if not rows:
        return out
    if base is None:
        base = 160000.0 if compressed else 10000.0
    with torch.cuda.device(x.device):
        freq = _inv_freq(x.device, compressed, base, original_seq_len, rope_factor,
                         beta_fast, beta_slow, rotary_dim)
        kernel = dsv41_rotary_round_kernel if fused else dsv41_rotary_kernel
        if fused:
            options = dict(xb=x.stride(0), xq=x.stride(1), xh=x.stride(2)) if x.ndim == 4 else {}
        else:
            options = dict(OUT_H=heads if pad_heads is None else pad_heads, ZERO_PAD=not skip_pad)
        kernel[(rows,)](
            x, positions, freq, out, *positions.stride(), x.size(1), heads, d,
            rotary_dim, inverse, num_warps=4, **options,
        )
    return out


def dsv41_rotary(
    x: torch.Tensor, positions: torch.Tensor, *, compressed: bool,
    base: float | None = None, original_seq_len: int = 65536, rope_factor: float = 16.0,
    beta_fast: float = 32.0, beta_slow: float = 1.0, inverse: bool = False,
    rotary_dim: int = 64, pad_heads: int | None = None, out: torch.Tensor | None = None,
    zero_pad: bool = True,
) -> torch.Tensor:
    return _run_rotary(
        x, positions, compressed=compressed, base=base, original_seq_len=original_seq_len,
        rope_factor=rope_factor, beta_fast=beta_fast, beta_slow=beta_slow, inverse=inverse,
        rotary_dim=rotary_dim, pad_heads=pad_heads, out=out, zero_pad=zero_pad,
    )


def dsv41_rotary_inv_round_fp8(x, positions, *, compressed, **kwargs):
    if _width(x, head_view=True) != 512:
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
def dsv41_decode_window_gather_kernel(
    Ptrs, Rows, Active, Out, LAYERS: tl.constexpr, WIDTH: tl.constexpr,
    LAYER_FIRST: tl.constexpr = False,
):
    b = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    pool = tl.load(Ptrs + layer).to(tl.pointer_type(tl.uint8))
    row = tl.load(Rows + b).to(tl.int64)
    d = tl.arange(0, 1024)
    data = tl.load(pool + row * WIDTH + d, tl.load(Active + b) & (d < WIDTH), 0)
    dst = layer * tl.num_programs(0).to(tl.int64) + b if LAYER_FIRST else b * LAYERS + layer
    tl.store(Out + dst * WIDTH + d, data, d < WIDTH)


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


def dsv41_decode_window_gather(window_ptrs, rows, active, num_layers=40, width=528, layer_first: bool = False):
    """Read active rows from contiguous byte pools, zeroing inactive lanes."""
    _window_args(window_ptrs, rows, active, num_layers, width)
    if rows.ndim != 1:
        raise ValueError("expected [B] rows")
    shape = (num_layers, len(rows)) if layer_first else (len(rows), num_layers)
    out = rows.new_empty((*shape, width), dtype=torch.uint8)
    if rows.numel():
        with torch.cuda.device(rows.device):
            dsv41_decode_window_gather_kernel[(rows.numel(), num_layers)](
                window_ptrs, rows, active, out, num_layers, width, layer_first,
            )
    return out


@triton.jit
def _decode_ue8m0_u8(raw):
    # E8M0 byte zero encodes 2**-127, and 255 is NaN.
    bits = raw.to(tl.uint32) << 23
    bits = tl.where(raw == 0, 0x00400000, tl.where(raw == 255, 0x7fc00000, bits))
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _indexer_fp8(x):
    scale = tl.div_rn(tl.maximum(tl.max(tl.abs(x), 0), 1e-6), 448.)
    return tl.clamp(tl.div_rn(x, scale), -448., 448.).to(tl.float8e4nv), scale


@triton.jit(do_not_specialize=["pages", "cols", "Table"])
def dsv41_unpack_indexer_68b_to_fp8_kernel(Pool, Table, K, SF, pages, cols, SLOTS: tl.constexpr):
    row = tl.program_id(0)
    col = row // SLOTS
    page = tl.load(Table + col, col < cols, -1)
    valid = (page >= 0) & (page < pages)
    base = Pool + (page.to(tl.int64) * SLOTS + row % SLOTS) * 68
    i = tl.arange(0, 128)
    # Low nibble first, one UE8M0 scale per 16 packed bytes.
    packed = tl.load(base + i // 2, valid, 0).to(tl.int32)
    code = (packed >> ((i % 2) * 4)) & 15
    m = code & 7
    normal = ((m + 252) << 22).to(tl.float32, bitcast=True)
    mag = tl.where(m < 2, m.to(tl.float32) * 0.5, normal)
    exp = tl.load(base + 64 + i // 32, valid, 127)
    x = tl.where(code < 8, mag, -mag) * _decode_ue8m0_u8(exp)
    x = tl.where(tl.abs(x) < float("inf"), x, 0.)
    fp8, scale = _indexer_fp8(x)
    tl.store(K + row * 128 + i, fp8)
    tl.store(SF + row, tl.where(valid, scale, 1e-6))


def dsv41_unpack_indexer_68b_to_fp8(pool, table_row, k_len, ratio):
    """Decode a single paged indexer prefix without staging dense BF16 keys."""
    if ratio not in (1, 2) or k_len < 0 or not pool.is_cuda or not pool.is_contiguous():
        raise ValueError("expected contiguous CUDA indexer pages and ratio 1 or 2")
    slots = 64 // ratio
    _check(pool, "pool", pool.device, (len(pool), slots, 68), (torch.uint8,))
    _check(table_row, "table_row", pool.device, (table_row.numel(),), (torch.int32,))
    keys = pool.new_empty((k_len, 128), dtype=torch.float8_e4m3fn)
    sf = pool.new_empty((k_len,), dtype=torch.float32)
    if k_len:
        with torch.cuda.device(pool.device):
            dsv41_unpack_indexer_68b_to_fp8_kernel[(k_len,)](
                pool, table_row.contiguous(), keys, sf, len(pool), len(table_row), slots,
                num_warps=1,
            )
    return keys, sf


@triton.jit
def dsv41_quantize_indexer_q_fp8_kernel(Q, Coeff, Q8, W):
    row = tl.program_id(0)
    i = row * 128 + tl.arange(0, 128)
    x = tl.load(Q + i).to(tl.float32)
    fp8, scale = _indexer_fp8(x)
    tl.store(Q8 + i, fp8)
    tl.store(W + row, tl.load(Coeff + row).to(tl.float32) * scale)


def dsv41_quantize_indexer_q_fp8(q, coeff):
    """Fold each positive query scale into its head weight across ReLU."""
    if not q.is_cuda:
        raise ValueError("expected CUDA query")
    _check(q, "q", q.device, (len(q), 32, 128), (torch.bfloat16,))
    _check(coeff, "coeff", q.device, (len(q), 32), (torch.bfloat16, torch.float32))
    q8 = q.new_empty(q.shape, dtype=torch.float8_e4m3fn)
    w = q.new_empty(coeff.shape, dtype=torch.float32)
    if len(q):
        with torch.cuda.device(q.device):
            dsv41_quantize_indexer_q_fp8_kernel[(coeff.numel(),)](
                q.contiguous(), coeff.contiguous(), q8, w, num_warps=1,
            )
    return q8, w


@triton.jit
def _v4_load(Src, row, KIND: tl.constexpr):
    i = tl.arange(0, 512)
    if KIND == "bf16":
        return tl.load(Src + row * 512 + i)
    elif KIND == "window":
        base = Src + row * 528
        x = tl.load(base + i).to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale = _decode_ue8m0_u8(tl.load(base + 512 + tl.arange(0, 16)))
        values = tl.reshape(x, (16, 32)) * scale[:, None]
        return tl.reshape(values, (512,)).to(tl.bfloat16)
    else:
        base = Src + row * 288
        packed = tl.load(base + tl.arange(0, 256)).to(tl.int32)
        code = tl.reshape(tl.join(packed & 15, packed >> 4), (32, 16))
        mag = (code & 7).to(tl.float32)
        level = tl.where(mag < 4, mag * 0.5, tl.where(mag == 7, 6., mag - 2.))
        scale = tl.load(base + 256 + tl.arange(0, 32)).to(tl.float8e4nv, bitcast=True)
        values = tl.where(code >= 8, -level, level) * scale.to(tl.float32)[:, None]
        return tl.reshape(values, (512,)).to(tl.bfloat16)


@triton.jit
def _v4_store(Pool, row, values):
    # FlashMLA separates the 64 payloads from their scales within each page.
    page = Pool + (row // 64) * 37376
    off = row % 64
    payload = page + off * 576
    i = tl.arange(0, 512)
    q, scale = _fp8(tl.reshape(values.to(tl.float32), (8, 64)))
    tl.store(payload + i, tl.reshape(q, (512,)).to(tl.uint8, bitcast=True), i < 448)
    rope = (payload + 448).to(tl.pointer_type(tl.uint16))
    tl.store(rope + (i - 448), values.to(tl.uint16, bitcast=True), i >= 448)
    g = tl.arange(0, 8)
    exponent = (scale.to(tl.uint32, bitcast=True) >> 23).to(tl.uint8)
    tl.store(page + 64 * 576 + off * 8 + g, tl.where(g < 7, exponent, 0))


@triton.jit
def _v4_row(Table, Slots, b, pos, stride_b, stride_c, NCOLS: tl.constexpr, RATIO: tl.constexpr):
    if Slots is not None:
        page = tl.load(Slots + b * stride_b).to(tl.int64) * 3 + (pos // 64) % 3
        return page * 64 + pos % 64
    else:
        col = tl.minimum(tl.maximum(pos // 64, 0), NCOLS - 1)
        page = tl.load(Table + b * stride_b + col * stride_c).to(tl.int64)
        return page * (64 // RATIO) + (pos % 64) // RATIO


@triton.jit
def dsv41_v4_publish_kernel(
    Src, Pool, Starts, Counts, Table, Slots, Window, ss, sc, sb, sCol,
    Q: tl.constexpr, KIND: tl.constexpr, RATIO: tl.constexpr, NCOLS: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    b = tid // Q
    lane = tid % Q
    pos = tl.load(Starts + b * ss).to(tl.int64) + lane
    live = (lane < tl.load(Counts + b * sc)) & (pos % RATIO == RATIO - 1)
    if Window is None:
        if not live:
            return
    values = _v4_load(Src, tid, KIND)
    _publish_values(Pool, Table, Slots, Window, values, tid, b, pos, live, sb, sCol, NCOLS, RATIO)


@triton.jit
def _publish_values(
    Pool, Table, Slots, Window, values, tid, b, pos, live, sb, sCol,
    NCOLS: tl.constexpr, RATIO: tl.constexpr,
):
    if Window is not None:
        # Staging covers every lane, even when no destination page is leased.
        q, scale = _fp8(tl.reshape(values.to(tl.float32), (16, 32)))
        dst = Window + tid * 528
        tl.store(dst + tl.arange(0, 512), tl.reshape(q, (512,)).to(tl.uint8, bitcast=True))
        tl.store(dst + 512 + tl.arange(0, 16), (scale.to(tl.uint32, bitcast=True) >> 23).to(tl.uint8))
        if not live:
            return
    row = _v4_row(Table, Slots, b, pos, sb, sCol, NCOLS, RATIO)
    _v4_store(Pool, row, values)


@triton.jit
def dsv41_kv_rms_rotary_v4_publish_kernel(
    X, W, eps, Positions, Freq, Pool, Starts, Counts, Table, Slots, Window,
    sx_b, sx_q, pb, pq, ss, sc, sb, sCol, Q: tl.constexpr, NCOLS: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    b, lane = tid // Q, tid % Q
    live = lane < tl.load(Counts + b * sc)
    if Window is None:
        if not live:
            return
    i = tl.arange(0, 512)
    x = tl.load(X + b * sx_b + lane * sx_q + i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 512 + eps)
    w = tl.load(W + i).to(tl.float32)
    y = (x * inv * w).to(tl.bfloat16)
    angle_pos = tl.load(Positions + b * pb + lane * pq).to(tl.float32)
    values = _rotate_row(y, angle_pos, Freq, 512, 64, False)
    pos = tl.load(Starts + b * ss).to(tl.int64) + lane
    _publish_values(Pool, Table, Slots, Window, values, tid, b, pos, live, sb, sCol, NCOLS, 1)


@triton.jit
def dsv41_q_kv_rotary_v4_publish_kernel(
    QIn, QOut, KV, W, eps, Positions, Freq, Pool, Starts, Counts, Table, Slots, Window,
    sx_b, sx_q, pb, pq, ss, sc, sb, sCol,
    Q: tl.constexpr, H: tl.constexpr, OUT_H: tl.constexpr,
    ZERO_PAD: tl.constexpr, NCOLS: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    task = tl.program_id(1)
    b, lane = tid // Q, tid % Q
    angle_pos = tl.load(Positions + b * pb + lane * pq).to(tl.float32)
    q_tasks: tl.constexpr = OUT_H if ZERO_PAD else H
    i = tl.arange(0, 512)
    if task < q_tasks:
        out_row = (tid * OUT_H + task) * 512
        if ZERO_PAD and OUT_H > H:
            if task >= H:
                tl.store(QOut + out_row + i, 0.)
                return
        x = tl.load(QIn + (tid * H + task) * 512 + i)
        tl.store(QOut + out_row + i, _rotate_row(x, angle_pos, Freq, 512, 64, False))
        return
    live = lane < tl.load(Counts + b * sc)
    if Window is None:
        if not live:
            return
    x = tl.load(KV + b * sx_b + lane * sx_q + i).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / 512 + eps)
    w = tl.load(W + i).to(tl.float32)
    y = (x * inv * w).to(tl.bfloat16)
    values = _rotate_row(y, angle_pos, Freq, 512, 64, False)
    pos = tl.load(Starts + b * ss).to(tl.int64) + lane
    _publish_values(Pool, Table, Slots, Window, values, tid, b, pos, live, sb, sCol, NCOLS, 1)


@triton.jit
def dsv41_v4_restore_kernel(
    SrcPtrs, DstPtrs, Table, Slots, Positions, Ratios, sb, sc, ss, sp, cols,
    KIND: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    cols64 = tl.full((), cols, tl.int64)
    layer = tl.program_id(1)
    off = tid % 64
    if KIND == "window":
        b = tid // 192
        end = tl.load(Positions + b * sp).to(tl.int64)
        col = (end + 63) // 64 - 1 - (tid % 192) // 64
        if (col < 0) | (col >= cols64) | (col * 64 + off >= end):
            return
        slot = tl.load(Slots + b * ss).to(tl.int64)
        page = tl.load(Table + slot * sb + col * sc).to(tl.int64)
        src_row = page * 64 + off
        dst_row = (slot * 3 + col % 3) * 64 + off
    else:
        b = tid // (cols64 * 64)
        col = (tid // 64) % cols64
        ratio = tl.load(Ratios + layer)
        n = 64 // ratio
        end = tl.load(Positions + b * sp).to(tl.int64)
        if (off >= n) | (col * n + off >= end // ratio):
            return
        slot = tl.load(Slots + b * ss).to(tl.int64)
        page = tl.load(Table + slot * sb + col * sc).to(tl.int64)
        src_row = page * n + off
        dst_row = src_row
    src = tl.load(SrcPtrs + layer).to(tl.pointer_type(tl.uint8))
    dst = tl.load(DstPtrs + layer).to(tl.pointer_type(tl.uint8))
    _v4_store(dst, dst_row, _v4_load(src, src_row, KIND))


_V4_INT = (torch.int32, torch.int64)


@triton.jit
def dsv41_side_kv_commit_all_kernel(
    CompPtrs, Comp, IdxPtrs, Idx, Ratios, Table, Starts, Counts, sb, sc, ss, sn,
    Q: tl.constexpr, PAGE: tl.constexpr, COLS: tl.constexpr,
    COMP_BYTES: tl.constexpr, COMP_PAD: tl.constexpr,
    IDX_BYTES: tl.constexpr, IDX_PAD: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    b, lane = tid // Q, tid % Q
    if lane >= tl.load(Counts + b * sn):
        return
    pos = tl.load(Starts + b * ss).to(tl.int64) + lane
    ratio = tl.load(Ratios + layer)
    if pos % ratio != ratio - 1:
        return
    col = pos // PAGE
    page = tl.load(Table + b * sb + col * sc, (pos >= 0) & (col < COLS), -1).to(tl.int64)
    if page < 0:
        # Like the eager async assertion, fail on an unleased live page.
        tl.inline_asm_elementwise("trap; mov.u32 $0, $1;", constraints="=r,r",
                                  args=[layer], dtype=tl.int32, is_pure=False, pack=1)
        return
    row = page * (PAGE // ratio) + (pos % PAGE) // ratio
    src = layer * tl.num_programs(0).to(tl.int64) + tid
    comp = tl.load(CompPtrs + layer).to(tl.pointer_type(tl.uint8))
    idx = tl.load(IdxPtrs + layer).to(tl.pointer_type(tl.uint8))
    i = tl.arange(0, COMP_PAD)
    comp_data = tl.load(Comp + src * COMP_BYTES + i, i < COMP_BYTES, 0)
    tl.store(comp + row * COMP_BYTES + i, comp_data, i < COMP_BYTES)
    j = tl.arange(0, IDX_PAD)
    idx_data = tl.load(Idx + src * IDX_BYTES + j, j < IDX_BYTES, 0)
    tl.store(idx + row * IDX_BYTES + j, idx_data, j < IDX_BYTES)


@triton.jit
def dsv41_side_meta_commit_all_kernel(
    TailPtrs, Tail, History, Src, Lengths, Table, Starts, Counts,
    sb, sc, ss, sn, hs, hw, PAGE: tl.constexpr, COLS: tl.constexpr,
    Q: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr,
    TAIL_FLOATS: tl.constexpr, TAIL_PAD: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    n = tl.load(Counts + b * sn).to(tl.int64)
    if n <= 0:
        return
    start = tl.load(Starts + b * ss).to(tl.int64)
    end = start + n
    # Decode verification spans at most two pages. Compute the physical
    # destinations in registers so replay can use a different accepted count.
    col = start // PAGE + tl.program_id(2)
    if col * PAGE >= end:
        return
    page = tl.load(Table + b * sb + col * sc, (start >= 0) & (col < COLS), -1).to(tl.int64)
    invalid = (page < 0) | (page >= hs) | (n > PAGE)
    if Tail is not None:
        invalid = invalid | (n > Q)
    if invalid:
        tl.inline_asm_elementwise("trap; mov.u32 $0, $1;", constraints="=r,r",
                                  args=[layer], dtype=tl.int32, is_pure=False, pack=1)
        return
    length = tl.minimum((col + 1) * PAGE, end)
    accepted = length - start
    if layer == 0:
        if Src is not None:
            if n + H > hw:
                tl.inline_asm_elementwise("trap; mov.u32 $0, $1;", constraints="=r,r",
                                          args=[layer], dtype=tl.int32, is_pure=False, pack=1)
                return
            j = tl.arange(0, BLOCK)
            data = tl.load(Src + b * hw + accepted + j, j < H, 0)
            tl.store(History + page * H + j, data, j < H)
        tl.store(Lengths + page, length)
    else:
        if Tail is not None:
            dst = tl.load(TailPtrs + (layer - 1)).to(tl.pointer_type(tl.float32))
            row = ((layer - 1) * tl.num_programs(0).to(tl.int64) + b) * Q + accepted - 1
            i = tl.arange(0, TAIL_PAD)
            tail = tl.load(Tail + row * TAIL_FLOATS + i, (i < TAIL_FLOATS) & (length % 2 == 1), 0)
            tl.store(dst + page * TAIL_FLOATS + i, tail, i < TAIL_FLOATS)


def _side_args(device, b, table, starts, counts, *buffers):
    sb, sc, cols = _v4_mapping(device, b, table, None, 1)
    _check(starts, "starts", device, (b,), _V4_INT)
    _check(counts, "counts", device, (b,), _V4_INT)
    if any(t is not None and not t.is_contiguous() for t in buffers):
        raise ValueError("expected contiguous side buffers")
    return sb, sc, cols


def dsv41_side_kv_commit_all(
    comp_dst_ptrs, comp_src, idx_dst_ptrs, idx_src, ratios, table, starts, counts, page_size,
):
    """Commit unique live rows to byte pools. Ratios must be 1 or 2."""
    _v4_tensor(comp_src, "comp_src", 4, (torch.uint8,))
    device = comp_src.device
    layers, b, q, comp_bytes = comp_src.shape
    _v4_tensor(idx_src, "idx_src", 4, (torch.uint8,), device)
    idx_bytes = idx_src.shape[3]
    _check(idx_src, "idx_src", device, (layers, b, q, idx_bytes), (torch.uint8,))
    if not 1 <= comp_bytes <= 512 or not 1 <= idx_bytes <= 256:
        raise ValueError("expected 1-512 compressed bytes and 1-256 index bytes per row")
    if type(page_size) is not int or page_size <= 0 or page_size % 2:
        raise ValueError("expected positive even page_size")
    _check(comp_dst_ptrs, "comp_dst_ptrs", device, (layers,), (torch.int64,))
    _check(idx_dst_ptrs, "idx_dst_ptrs", device, (layers,), (torch.int64,))
    _check(ratios, "ratios", device, (layers,), (torch.int32,))
    sb, sc, cols = _side_args(device, b, table, starts, counts, comp_src, idx_src,
                              comp_dst_ptrs, idx_dst_ptrs, ratios)
    if layers and b * q:
        with torch.cuda.device(device):
            dsv41_side_kv_commit_all_kernel[(b * q, layers)](
                comp_dst_ptrs, comp_src, idx_dst_ptrs, idx_src, ratios, table, starts, counts,
                sb, sc, starts.stride(0), counts.stride(0), q, page_size, cols,
                comp_bytes, triton.next_power_of_2(comp_bytes),
                idx_bytes, triton.next_power_of_2(idx_bytes),
            )


def dsv41_side_meta_commit_all(
    tail_dst_ptrs, tail_src, history_dst, history_src, lengths_dst, table, starts, counts, page_size=64,
):
    """Snapshot each touched decode page. History needs max(counts) + H columns."""
    if type(page_size) is not int or page_size <= 0 or page_size % 2:
        raise ValueError("expected positive even page_size")
    _v4_tensor(lengths_dst, "lengths_dst", 1, (torch.int64,))
    device = lengths_dst.device
    b = len(starts)
    _v4_tensor(tail_dst_ptrs, "tail_dst_ptrs", 1, (torch.int64,), device)
    layers = len(tail_dst_ptrs)
    q = 0
    tail_floats = 1
    if layers or tail_src is not None:
        _v4_tensor(tail_src, "tail_src", 5, (torch.float32,), device)
        q = tail_src.size(2)
        head_dim = tail_src.size(4)
        if not 1 <= head_dim <= 1024:
            raise ValueError("expected tail head_dim in [1, 1024]")
        _check(tail_src, "tail_src", device, (layers, b, q, 2, head_dim), (torch.float32,))
        tail_floats = 2 * head_dim
    h = hw = 0
    if history_src is not None:
        _v4_tensor(history_dst, "history_dst", 2, _V4_INT, device)
        _v4_tensor(history_src, "history_src", 2, _V4_INT, device)
        h, hw = history_dst.size(1), history_src.size(1)
        if len(history_dst) != len(lengths_dst) or len(history_src) != b or hw < h:
            raise ValueError("invalid history geometry")
    sb, sc, cols = _side_args(device, b, table, starts, counts, tail_dst_ptrs, tail_src,
                          history_dst, history_src, lengths_dst)
    if b:
        with torch.cuda.device(device):
            dsv41_side_meta_commit_all_kernel[(b, layers + 1, 2)](
                tail_dst_ptrs, tail_src, history_dst, history_src, lengths_dst, table,
                starts, counts, sb, sc, starts.stride(0), counts.stride(0), len(lengths_dst), hw,
                page_size, cols,
                q, h, triton.next_power_of_2(max(1, h)),
                tail_floats, triton.next_power_of_2(tail_floats),
            )


def _v4_tensor(t, name, ndim, types, device=None):
    if (not isinstance(t, torch.Tensor) or not t.is_cuda or t.ndim != ndim
            or t.dtype not in types or (device is not None and t.device != device)):
        raise ValueError(f"expected {ndim}D CUDA {name} with dtype in {types} on {device or 'CUDA'}")


@triton.jit
def _convert_pages_v4(Src, Pages, Dst, COUNT, ROWS: tl.constexpr, KIND: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    page = tl.load(Pages + row // ROWS).to(tl.int64)
    valid = (page >= 0) & (page < COUNT)
    tl.device_assert(valid, "invalid V4 source page")
    if valid:
        vals = _v4_load(Src, page * ROWS + row % ROWS, KIND)
        # Bulk page conversion scans full physical pages, including trailing
        # unwritten slots of partially filled pages whose raw arena bytes may
        # decode as NaN/Inf. Masking non-finite lanes avoids trapping in
        # ue8m0_scale; causal attention indices never address unwritten slots.
        finite = tl.abs(vals.to(tl.float32)) < float("inf")
        _v4_store(Dst, row, tl.where(finite, vals, 0.).to(tl.bfloat16))


def _convert_v4(src, page_ids, dst, width, kind):
    _v4_tensor(src, "src", 3, (torch.uint8,))
    _v4_tensor(page_ids, "page_ids", 1, _V4_INT, src.device)
    rows = src.size(1)
    if src.size(2) != width or rows not in ((64,) if width == 528 else (32, 64)):
        raise ValueError("invalid V4 source page geometry")
    count = len(page_ids) * rows
    pages = (count + 63) // 64
    shape = (pages, 64, 1, 584) if dst.ndim == 4 else (pages, 64, 584)
    _check(dst, "dst", src.device, shape, (torch.uint8,))
    if not all(x.is_contiguous() for x in (src, page_ids, dst)):
        raise ValueError("V4 conversion requires contiguous pages and IDs")
    if count:
        with torch.cuda.device(src.device):
            _convert_pages_v4[(count,)](src, page_ids, dst, len(src), rows, kind)


def dsv41_convert_528_to_v4(src_pages, page_ids, dst_v4):
    """Gather valid physical pages and requantize directly into full V4 pages."""
    _convert_v4(src_pages, page_ids, dst_v4, 528, "window")


def dsv41_convert_288_to_v4(src_pages, page_ids, dst_v4):
    """Pack consecutive compressed rows, rounding the final V4 page up to 64."""
    _convert_v4(src_pages, page_ids, dst_v4, 288, "compressed")


@triton.jit
def _varlen_v4_indices_kernel(Rows, Positions, Table, Ids, Out, N, Cols,
                              WIDTH: tl.constexpr, RATIO: tl.constexpr, BLOCK: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    row = tl.load(Rows + t).to(tl.int64)
    end = tl.load(Positions + t).to(tl.int64)
    lane = tl.arange(0, BLOCK)
    offset = t * WIDTH + lane
    if Ids is None:
        last = end + 1 - WIDTH + lane
    else:
        idx = tl.load(Ids + offset, lane < WIDTH, -1).to(tl.int64)
        last = (idx + 1) * RATIO - 1
    col = last // 64
    valid = (row >= 0) & (row < N) & (last >= 0) & (last <= end) & (col < Cols)
    page = tl.load(Table + row * Cols + col, valid, -1)
    flat = page * (64 // RATIO) + (last % 64) // RATIO
    tl.store(Out + offset, tl.where(page >= 0, flat, -1), lane < WIDTH)


def _varlen_v4_indices(rows, positions, table, ids, width, ratio):
    _v4_tensor(rows, "rows", 1, _V4_INT)
    _check(positions, "positions", rows.device, rows.shape, _V4_INT)
    _v4_tensor(table, "compact_table", 2, (torch.int32,), rows.device)
    if ratio not in (1, 2) or width < 1 or not table.numel():
        raise ValueError("invalid packed V4 index geometry")
    if ids is not None:
        _check(ids, "ids", rows.device, (len(rows), width), _V4_INT)
    if any(x is not None and not x.is_contiguous() for x in (rows, positions, table, ids)):
        raise ValueError("expected contiguous packed V4 metadata")
    out = rows.new_empty((len(rows), width), dtype=torch.int32)
    if len(rows):
        with torch.cuda.device(rows.device):
            _varlen_v4_indices_kernel[(len(rows),)](
                rows, positions, table, ids, out, *table.shape, width, ratio,
                triton.next_power_of_2(width),
            )
    return out


def dsv41_varlen_v4_window_indices(row_of_tok, positions, compact_table, window):
    return _varlen_v4_indices(row_of_tok, positions, compact_table, None, window, 1)


def dsv41_varlen_v4_extra_indices(row_of_tok, positions, compact_table, ids, ratio):
    return _varlen_v4_indices(row_of_tok, positions, compact_table, ids, ids.size(-1), ratio)


def _v4_mapping(device, b, table, slots, ratio):
    if type(ratio) is not int or ratio not in (1, 2):
        raise ValueError("expected ratio 1 or 2")
    if (table is None) == (slots is None):
        raise ValueError("expected exactly one of table and slots")
    if slots is not None:
        _check(slots, "slots", device, (b,), _V4_INT)
        return slots.stride(0), 0, 0
    _v4_tensor(table, "table", 2, _V4_INT, device)
    if len(table) != b or not table.size(1):
        raise ValueError("expected table [B, columns] with positive columns")
    return table.stride(0), table.stride(1), table.size(1)


def _publish_args(src, pool, starts, counts, kind, ratio, table, slots, window_out, *, strided=False):
    if kind not in ("bf16", "window", "compressed"):
        raise ValueError("expected bf16, window or compressed source")
    width = {"bf16": 512, "window": 528, "compressed": 288}[kind]
    dtype = torch.bfloat16 if kind == "bf16" else torch.uint8
    _v4_tensor(src, "src", 3, (dtype,))
    b, q, d = src.shape
    if d != width or not (src.stride(-1) == 1 if strided else src.is_contiguous()):
        layout = "inner-contiguous" if strided else "contiguous"
        raise ValueError(f"expected {layout} {kind} source [B,Q,{width}]")
    _v4_tensor(pool, "pool", 4, (torch.uint8,), src.device)
    if pool.shape[1:] != (64, 1, 584) or not pool.is_contiguous() or pool.storage_offset() % 2:
        raise ValueError("expected aligned contiguous V4 pool [pages,64,1,584]")
    _check(starts, "starts", src.device, (b,), _V4_INT)
    _check(counts, "counts", src.device, (b,), _V4_INT)
    sb, sc, cols = _v4_mapping(src.device, b, table, slots, ratio)
    if window_out is not None:
        if kind != "bf16":
            raise ValueError("window_out requires bf16 source")
        _output(src, window_out, 528, torch.uint8)
    return b, q, sb, sc, cols


def dsv41_kv_rms_rotary_v4_publish(
    kv, norm_weight, eps, positions, pool, starts, counts, *, compressed, base,
    original_seq_len, rope_factor, beta_fast, beta_slow, rotary_dim,
    table=None, slots=None, window_out=None,
):
    """Warm the YaRN frequency cache before capture for single-launch publication."""
    if kv.ndim == 4 and kv.size(2) == 1:
        kv = kv.squeeze(2)
    if kv.ndim == 3 and kv.stride(-1) != 1:
        kv = kv.contiguous()
    b, q, sb, sc, cols = _publish_args(
        kv, pool, starts, counts, "bf16", 1, table, slots, window_out, strided=True,
    )
    _check(norm_weight, "norm_weight", kv.device, (512,), (torch.float32, torch.bfloat16))
    _check(positions, "positions", kv.device, (b, q), _V4_INT)
    if not norm_weight.is_contiguous() or rotary_dim != 64:
        raise ValueError("expected contiguous KV weight and rotary_dim=64")
    if base is None:
        base = 160000.0 if compressed else 10000.0
    if b * q:
        with torch.cuda.device(kv.device):
            freq = _inv_freq(kv.device, compressed, base, original_seq_len, rope_factor,
                             beta_fast, beta_slow, rotary_dim)
            dsv41_kv_rms_rotary_v4_publish_kernel[(b * q,)](
                kv, norm_weight, eps, positions, freq, pool, starts, counts, table, slots,
                window_out, kv.stride(0), kv.stride(1), *positions.stride(), starts.stride(0), counts.stride(0),
                sb, sc, q, cols, num_warps=4,
            )
    return window_out


def dsv41_q_kv_rotary_v4_publish(
    q_in, kv, norm_weight, eps, positions, pool, starts, counts, *, compressed, base,
    original_seq_len, rope_factor, beta_fast, beta_slow, rotary_dim,
    pad_heads=None, q_out=None, zero_pad=True, table=None, slots=None, window_out=None,
):
    """Fuse Q rotary (with optional head padding) and KV RMS+rotary+V4 publish in one launch."""
    if _width(q_in) != 512 or q_in.ndim != 4:
        raise ValueError("expected contiguous [B,Q,H,512] q_in")
    heads = q_in.size(2)
    if pad_heads is not None and (type(pad_heads) is not int or pad_heads < heads):
        raise ValueError("pad_heads must be an integer >= H")
    skip_pad = pad_heads is not None and q_out is not None and not zero_pad
    q_out = _output(q_in, q_out, 512, q_in.dtype, pad_heads)
    if kv.ndim == 4 and kv.size(2) == 1:
        kv = kv.squeeze(2)
    if kv.ndim == 3 and kv.stride(-1) != 1:
        kv = kv.contiguous()
    b, q, sb, sc, cols = _publish_args(
        kv, pool, starts, counts, "bf16", 1, table, slots, window_out, strided=True,
    )
    if q_in.shape[:2] != (b, q) or q_in.device != kv.device:
        raise ValueError("q_in and kv must share [B,Q] geometry and device")
    _check(norm_weight, "norm_weight", kv.device, (512,), (torch.float32, torch.bfloat16))
    _check(positions, "positions", kv.device, (b, q), _V4_INT)
    if not norm_weight.is_contiguous() or rotary_dim != 64:
        raise ValueError("expected contiguous KV weight and rotary_dim=64")
    if base is None:
        base = 160000.0 if compressed else 10000.0
    out_h = heads if pad_heads is None else pad_heads
    q_tasks = heads if skip_pad else out_h
    if b * q:
        with torch.cuda.device(kv.device):
            freq = _inv_freq(kv.device, compressed, base, original_seq_len, rope_factor,
                             beta_fast, beta_slow, rotary_dim)
            dsv41_q_kv_rotary_v4_publish_kernel[(b * q, q_tasks + 1)](
                q_in, q_out, kv, norm_weight, eps, positions, freq, pool, starts, counts,
                table, slots, window_out, kv.stride(0), kv.stride(1), *positions.stride(),
                starts.stride(0), counts.stride(0), sb, sc, q, heads, out_h, not skip_pad, cols,
                num_warps=4,
            )
    return q_out, window_out


def dsv41_v4_publish(
    src, pool, starts, counts, *, kind, ratio=1, table=None, slots=None, window_out=None,
):
    """Publish live rows and optionally stage all BF16 inputs as primary window rows."""
    b, q, sb, sc, cols = _publish_args(
        src, pool, starts, counts, kind, ratio, table, slots, window_out,
    )
    if b * q:
        with torch.cuda.device(src.device):
            dsv41_v4_publish_kernel[(b * q,)](
                src, pool, starts, counts, table, slots, window_out,
                starts.stride(0), counts.stride(0), sb, sc, q, kind, ratio, cols,
            )
    return window_out


def dsv41_v4_restore(src_ptrs, dst_ptrs, table, slots, positions, *, kind, columns, ratios=None):
    """Restore committed rows across all layers. Compressed layers supply ratios of 1 or 2."""
    _v4_tensor(src_ptrs, "src_ptrs", 1, (torch.int64,))
    device = src_ptrs.device
    layers = len(src_ptrs)
    _check(dst_ptrs, "dst_ptrs", device, (layers,), (torch.int64,))
    _v4_tensor(table, "table", 2, _V4_INT, device)
    _v4_tensor(slots, "slots", 1, _V4_INT, device)
    _check(positions, "positions", device, slots.shape, _V4_INT)
    if type(columns) is not int or not 0 <= columns <= table.size(1):
        raise ValueError("columns must be within the page table")
    if kind == "compressed":
        _check(ratios, "ratios", device, (layers,), _V4_INT)
        rows = columns * 64
    elif kind == "window" and ratios is None:
        rows = 192
    else:
        raise ValueError("expected window without ratios or compressed with ratios")
    if any(t is not None and not t.is_contiguous() for t in (src_ptrs, dst_ptrs, ratios)):
        raise ValueError("expected contiguous layer pointers and ratios")
    if layers and len(slots) and columns:
        with torch.cuda.device(device):
            dsv41_v4_restore_kernel[(len(slots) * rows, layers)](
                src_ptrs, dst_ptrs, table, slots, positions, ratios, *table.stride(),
                slots.stride(0), positions.stride(0), columns, kind,
            )


@triton.jit
def dsv41_v4_indices_kernel(
    X, Widths, Table, Slots, Indices, Lengths, xb, xq, xk, sw, sb, sc,
    NCOLS: tl.constexpr, Q: tl.constexpr, K: tl.constexpr, RATIO: tl.constexpr,
    WINDOW: tl.constexpr, BLOCK: tl.constexpr,
):
    tid = tl.program_id(0).to(tl.int64)
    b = tid // Q
    src = X + b * xb + (tid % Q) * xq
    active = tl.load(Widths + b * sw) > 0
    if WINDOW:
        end = tl.load(src).to(tl.int64)
    length = 0
    for start in range(0, K, BLOCK):
        i = start + tl.arange(0, BLOCK)
        if WINDOW:
            pos = tl.maximum(end + 1 - K, 0) + i
            valid = active & (i < K) & (pos <= end)
        else:
            idx = tl.load(src + i * xk, i < K, -1).to(tl.int64)
            valid = active & (idx >= 0)
            pos = (idx + 1) * RATIO - 1
        row = _v4_row(Table, Slots, b, pos, sb, sc, NCOLS, RATIO)
        tl.store(Indices + tid * K + i, tl.where(valid, row, -1), i < K)
        length += tl.sum(valid.to(tl.int32), 0)
    tl.store(Lengths + tid, length)


def _v4_indices(x, widths, table, slots, ratio, window):
    b, q = x.shape[:2]
    k = x.size(2) if window is None else window
    _check(widths, "widths", x.device, (b,), _V4_INT)
    mapping = _v4_mapping(x.device, b, table, slots, ratio)
    indices = x.new_empty((b, q, k), dtype=torch.int32)
    lengths = x.new_empty((b * q,), dtype=torch.int32)
    if not k:
        return indices, lengths.zero_()
    if b * q:
        with torch.cuda.device(x.device):
            dsv41_v4_indices_kernel[(b * q,)](
                x, widths, table, slots, indices, lengths,
                x.stride(0), x.stride(1), x.stride(2) if window is None else 0,
                widths.stride(0), *mapping, q, k, ratio, window is not None,
                min(1024, triton.next_power_of_2(k)),
            )
    return indices, lengths


def dsv41_v4_window_indices(positions, widths, sliding_window=128, *, table=None, slots=None):
    """Return chronological window rows and one valid length per query."""
    _v4_tensor(positions, "positions", 2, _V4_INT)
    if type(sliding_window) is not int or sliding_window <= 0:
        raise ValueError("expected a positive integer sliding_window")
    return _v4_indices(positions, widths, table, slots, 1, sliding_window)


def dsv41_v4_extra_indices(ids, widths, table, ratio):
    """Translate selected compressed IDs, preserving invalid entries as -1."""
    _v4_tensor(ids, "ids", 3, _V4_INT)
    return _v4_indices(ids, widths, table, None, ratio, None)
