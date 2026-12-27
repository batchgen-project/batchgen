# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Token-major depthwise Q/K/V convolution for packed Kimi KDA prefill.

Each program rolls a three-row halo through one channel block in registers.
The three inputs can be views into the projection slab, with independent
base pointers and the slab's row stride. Outputs are dense. Tap order, FP32
FMA, SiLU division and BF16 rounding match the width-four CUDA convolution.
"""

import logging

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

_WIDTH = 4
_BLOCK_T = 64
_BLOCK_C = 256
_CUDA_FALLBACK_WARNED = False


def _warn_kda_conv_cuda_fallback_once() -> None:
    global _CUDA_FALLBACK_WARNED
    if _CUDA_FALLBACK_WARNED:
        return
    _CUDA_FALLBACK_WARNED = True
    logging.getLogger(__name__).warning(
        "[K3] AOT batchgen_kernels.conv1d._C_kda_qkv_conv1d unavailable on CUDA; "
        "using Triton _kda_qkv_conv_kernel"
    )


@triton.jit(do_not_specialize=("cu_ptr", "slot_ptr", "init_ptr", "N"))
def _kda_qkv_conv_kernel(
    q, k, v,
    q_out, k_out, v_out,
    qw, kw, vw,
    qb, kb, vb,
    sq, sk, sv,
    cu_ptr, slot_ptr, init_ptr,
    N, stride_x_t, stride_state_slot, stride_state_c, stride_state_l,
    C, pad_slot_id,
    HAS_INIT: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    tb = tl.program_id(0)
    cb = tl.program_id(1)
    branch = tl.program_id(2)

    # Sequence s owns blocks starting at floor(cu[s] / BLOCK_T) + s.
    # The extra block per boundary covers both partial tiles. Find the
    # owner on device, without a CPU readback or a per-layer plan tensor.
    seq = tl.full((), 0, tl.int32)
    hi = N
    while seq + 1 < hi:
        mid = (seq + hi) // 2
        first = tl.load(cu_ptr + mid) // BLOCK_T + mid
        seq = tl.where(first <= tb, mid, seq)
        hi = tl.where(first <= tb, hi, mid)
    # The strided slab can exceed signed 32-bit element offsets.
    start = tl.load(cu_ptr + seq).to(tl.int64)
    end = tl.load(cu_ptr + seq + 1).to(tl.int64)
    base = start + (tb - seq - start // BLOCK_T) * BLOCK_T
    if base >= end:
        return

    if branch == 0:
        x, out, w, b, state = q, q_out, qw, qb, sq
    elif branch == 1:
        x, out, w, b, state = k, k_out, kw, kb, sk
    else:
        x, out, w, b, state = v, v_out, vw, vb, sv

    slot = tl.load(slot_ptr + seq).to(tl.int64)
    cols = cb * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cols < C
    count = tl.minimum(end - base, BLOCK_T).to(tl.int32)
    if slot == pad_slot_id:
        # Padding retains the raw projection and never touches the pool.
        for i in tl.range(0, count, loop_unroll_factor=4):
            raw = tl.load(x + (base + i) * stride_x_t + cols, mask=mask, other=0.0)
            tl.store(out + (base + i) * C + cols, raw, mask=mask)
        return

    w0 = tl.load(w + cols * 4, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(w + cols * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(w + cols * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(w + cols * 4 + 3, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(b + cols, mask=mask, other=0.0).to(tl.float32)
    else:
        bias = tl.zeros((BLOCK_C,), tl.float32)

    history = state + slot * stride_state_slot + cols * stride_state_c
    if base == start:
        if HAS_INIT:
            resume = tl.load(init_ptr + seq) != 0
            x0 = tl.load(history, mask=mask & resume, other=0.0).to(tl.float32)
            x1 = tl.load(history + stride_state_l, mask=mask & resume, other=0.0).to(tl.float32)
            x2 = tl.load(history + 2 * stride_state_l, mask=mask & resume, other=0.0).to(tl.float32)
        else:
            x0 = tl.zeros((BLOCK_C,), tl.float32)
            x1 = tl.zeros((BLOCK_C,), tl.float32)
            x2 = tl.zeros((BLOCK_C,), tl.float32)
    else:
        halo = x + (base - 3) * stride_x_t + cols
        x0 = tl.load(halo, mask=mask, other=0.0).to(tl.float32)
        x1 = tl.load(halo + stride_x_t, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(halo + 2 * stride_x_t, mask=mask, other=0.0).to(tl.float32)

    for i in tl.range(0, count, loop_unroll_factor=8):
        x3 = tl.load(x + (base + i) * stride_x_t + cols, mask=mask, other=0.0).to(tl.float32)
        acc = tl.math.fma(w0, x0, bias)
        acc = tl.math.fma(w1, x1, acc)
        acc = tl.math.fma(w2, x2, acc)
        acc = tl.math.fma(w3, x3, acc)
        y = tl.math.div_rn(acc, 1.0 + libdevice.exp(-acc))
        tl.store(out + (base + i) * C + cols, y.to(out.dtype.element_ty), mask=mask)
        x0, x1, x2 = x1, x2, x3

    # Only the first tile may access the slot. A write by the last tile
    # could race the first tile's initial-state read. For a single tile the
    # registers already contain the exact tail, including any initial rows
    # retained by a sequence shorter than three. The first tile has no
    # preceding input halo, so use up to three input loads for the tail.
    # With just one or two rows beyond this tile, roll those alone.
    if base == start:
        tail_rows = tl.minimum(end - base - count, 3).to(tl.int32)
        for j in tl.range(0, tail_rows, loop_unroll_factor=3):
            tail = x + (end - tail_rows + j) * stride_x_t + cols
            x3 = tl.load(tail, mask=mask, other=0.0).to(tl.float32)
            x0, x1, x2 = x1, x2, x3
        tl.store(history, x0, mask=mask)
        tl.store(history + stride_state_l, x1, mask=mask)
        tl.store(history + 2 * stride_state_l, x2, mask=mask)


def _weight_2d(weight):
    """View a depthwise Conv1d weight as one vector of taps per channel."""
    if weight.ndim == 3 and weight.shape[1] == 1:
        return weight.squeeze(1)
    return weight


def supports_kda_conv_triton(x, weight, conv_states) -> bool:
    """Whether a projection, its filter and its state fit the KDA kernel."""
    weight = _weight_2d(weight)
    return (
        x.is_cuda
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.stride(1) == 1
        and weight.shape == (x.shape[1], _WIDTH)
        and weight.dtype == x.dtype
        and weight.device == x.device
        and conv_states is not None
        and conv_states.ndim == 3
        and conv_states.shape[1:] == (x.shape[1], _WIDTH - 1)
        and conv_states.dtype == x.dtype
        and conv_states.device == x.device
    )


def _launch_conv(inputs, conv_weights, states, cu_seqlens, cache_indices,
                 has_initial_state, pad_slot_id):
    x = inputs[0]
    total, channels = x.shape
    if any(t is None or t.dtype not in (torch.int32, torch.int64)
           for t in (cu_seqlens, cache_indices)):
        raise ValueError("KDA convolution requires integer sequence bounds and slot IDs")
    if has_initial_state is not None and has_initial_state.dtype != torch.bool:
        raise ValueError("KDA initial-state flags must be boolean")
    nseq = cu_seqlens.numel() - 1
    if nseq < 1 and total:
        raise ValueError("KDA convolution needs sequence bounds for all tokens")
    for metadata, size in ((cu_seqlens, nseq + 1), (cache_indices, nseq),
                           (has_initial_state, nseq)):
        if metadata is not None and (
            metadata.shape != (size,) or metadata.device != x.device
            or not metadata.is_contiguous()
        ):
            raise ValueError("KDA convolution needs packed per-sequence metadata")
    weights, biases = zip(*conv_weights)
    has_bias = biases[0] is not None
    for src, weight, bias, pool in zip(inputs, weights, biases, states):
        if (not supports_kda_conv_triton(src, weight, pool)
                or src.shape != x.shape or src.stride() != x.stride()
                or src.device != x.device or pool.stride() != states[0].stride()
                or pool.shape != states[0].shape):
            raise ValueError("incompatible KDA convolution inputs, weights or state pools")
        if (bias is not None) != has_bias or (has_bias and (
            bias.shape != (channels,) or bias.device != x.device
            or bias.dtype != x.dtype or not bias.is_contiguous()
        )):
            raise ValueError("KDA convolution biases must all be absent or dense BF16 vectors")

    branches = len(inputs)
    # Single contiguous slab allocation keeps all branches 32-byte aligned and
    # removes 2 of 3 allocator round-trips per KDA layer.
    out_slab = x.new_empty((branches, total, channels))
    outputs = tuple(out_slab[i] for i in range(branches))
    if not total:
        return outputs
    weights = tuple(_weight_2d(w).contiguous() for w in weights)

    if x.is_cuda:
        from batchgen_kernels.conv1d.kda_qkv_conv1d import (
            kda_qkv_conv1d_cuda,
            supports_kda_qkv_conv1d_cuda,
        )
        if supports_kda_qkv_conv1d_cuda(inputs, weights, states):
            return kda_qkv_conv1d_cuda(
                inputs,
                outputs,
                weights,
                biases,
                states,
                cu_seqlens,
                cache_indices,
                has_initial_state,
                pad_slot_id=pad_slot_id,
            )
        _warn_kda_conv_cuda_fallback_once()

    # Unused arguments alias live pointers, requiring no dummy allocations.
    if not has_bias:
        biases = weights
    if branches == 1:
        inputs, outputs, weights, biases, states = (
            group * 3 for group in (inputs, outputs, weights, biases, states)
        )
    grid = (triton.cdiv(total, _BLOCK_T) + nseq - 1,
            triton.cdiv(channels, _BLOCK_C), branches)
    init = has_initial_state if has_initial_state is not None else cache_indices
    _kda_qkv_conv_kernel[grid](
        *inputs, *outputs, *weights, *biases, *states,
        cu_seqlens, cache_indices, init,
        nseq, x.stride(0), *states[0].stride(), channels, pad_slot_id,
        HAS_INIT=has_initial_state is not None, HAS_BIAS=has_bias,
        BLOCK_T=_BLOCK_T, BLOCK_C=_BLOCK_C, num_warps=4,
    )
    return outputs[:branches]


def kda_qkv_conv1d_triton(q, k, v, conv_weights, conv_states, cu_seqlens,
                         cache_indices, has_initial_state, pad_slot_id=-1):
    """Convolve three [T, C] views and update their [slots, C, 3] pools.

    The views of the fused projection start at columns 0, C and 2*C. Each
    filter is a (weight, optional bias) pair. The launch reads the three
    views directly and returns independent dense Q, K and V tensors.
    """
    if len(conv_weights) != 3 or len(conv_states) != 3:
        raise ValueError("KDA QKV convolution requires three filters and three state pools")
    return _launch_conv(
        (q, k, v), conv_weights, conv_states, cu_seqlens, cache_indices,
        has_initial_state, pad_slot_id,
    )


def kda_causal_conv1d_triton(
    x, weight, bias, conv_states, cu_seqlens, cache_indices,
    has_initial_state, pad_slot_id=-1, *, inplace=True,
):
    """Single-branch convolution, optionally replacing the raw input."""
    (out,) = _launch_conv(
        (x,), ((weight, bias),), (conv_states,), cu_seqlens, cache_indices,
        has_initial_state, pad_slot_id,
    )
    if not inplace:
        return out
    x.copy_(out)
    return x
