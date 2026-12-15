"""V4.1 Flash mapped Engram row gather and gated residual update."""

import triton
import triton.language as tl

from .dsv41_mxfp8 import decode_ue8m0_bytes

MODULE_CONTRACT = {
    "purpose": "Decode mapped FP8 Engram rows and gate the projected value.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.triton.dsv41_mxfp8",),
}


@triton.jit
def dsv41_engram_lookup_fp8_ue8m0_kernel(
    WEIGHT_ADDRESS,
    SCALE_ADDRESS,
    HASH_IDS,
    OUT,
    row_start,
    rows,
    stride_token,
    stride_col,
    HASH_COLS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    # One program per hash. Both mapped buffers exceed 2**31 bytes.
    index = tl.program_id(0).to(tl.int64)
    token, head = index // HASH_COLS, index % HASH_COLS
    bucket = tl.load(HASH_IDS + token * stride_token + head * stride_col)
    row = bucket.to(tl.int64) - row_start
    live = (row >= 0) & (row < rows)
    # Scalar addresses can specialize to 32-bit integers for low mappings.
    weight = WEIGHT_ADDRESS.to(tl.int64).to(tl.pointer_type(tl.uint8))
    scales = SCALE_ADDRESS.to(tl.int64).to(tl.pointer_type(tl.uint8))
    col = tl.arange(0, HEAD_DIM)
    group = tl.arange(0, HEAD_DIM // 32)
    data = tl.load(weight + row * HEAD_DIM + col, live, other=0)
    values = data.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    exp = tl.load(scales + row * (HEAD_DIM // 32) + group, live, other=127)
    scale = decode_ue8m0_bytes(exp)
    decoded = tl.reshape(values, (HEAD_DIM // 32, 32)) * scale[:, None]
    tl.store(OUT + index * HEAD_DIM + col, tl.reshape(decoded, (HEAD_DIM,)))


@triton.jit
def dsv41_engram_gate_residual_kernel(
    X,
    KEY,
    VALUE,
    Q_WEIGHT,
    K_WEIGHT,
    IMAGE_MASK,
    OUT,
    stride_x,
    stride_hc,
    stride_key,
    stride_value,
    HC: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    # One reduction per (token, HC stream). Key and value can both be
    # strided views of the same [tokens, (HC + 1) * DIM] WKV projection.
    index = tl.program_id(0).to(tl.int64)
    token, head = index // HC, index % HC
    col = tl.arange(0, BLOCK)
    valid = col < DIM
    channel = head * DIM + col
    x = tl.load(X + token * stride_x + head * stride_hc + col, valid, 0.0)
    key = tl.load(KEY + token * stride_key + channel, valid, 0.0)
    q = tl.load(Q_WEIGHT + channel, valid, 0.0).to(tl.float32)
    k = tl.load(K_WEIGHT + channel, valid, 0.0).to(tl.float32)
    h = x.to(tl.float32)
    key = key.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(h * h, 0) / DIM + 1e-20)
    rstd *= tl.rsqrt(tl.sum(key * key, 0) / DIM + 1e-20)
    dot = tl.sum(h * (q * k) * key, 0) * rstd * (DIM**-0.5)
    root = tl.sqrt(tl.maximum(tl.abs(dot), 1e-6))
    # Test the sign bit so copysign also handles negative zero.
    gate = tl.sigmoid(tl.where(dot.to(tl.int32, bitcast=True) < 0, -root, root))
    value = tl.load(VALUE + token * stride_value + col, valid, 0.0)
    updated = h + gate * value.to(tl.float32)
    if HAS_MASK:
        updated = tl.where(tl.load(IMAGE_MASK + token), h, updated)
    tl.store(OUT + index * DIM + col, updated, valid)
