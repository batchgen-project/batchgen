"""Blackwell ragged quantization and packed DeepEP scale padding.

The legacy CUDA blockwise quantizer has no UE8M0 mode. Keep it unchanged and
select these kernels explicitly for SM100/SM103.
"""
import torch
import triton
import triton.language as tl

from .ue8m0 import ue8m0_scale


@triton.jit
def _ragged_quant(x, out, scales, counts, starts, K: tl.constexpr,
                  S_ROW, S_BLOCK,
                  BLOCK: tl.constexpr):
    e = tl.program_id(1)
    row_block = tl.program_id(0)
    count = tl.load(counts + e)
    start = tl.load(starts + e).to(tl.int64)
    blocks = tl.arange(0, triton.next_power_of_2(triton.cdiv(K, BLOCK)))
    cols = blocks[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    for row in range(row_block, count, tl.num_programs(0)):
        values = tl.load(x + (start + row) * K + cols, cols < K, 0).to(tl.float32)
        scale = ue8m0_scale(values, 1)
        q = tl.clamp(values / scale[:, None], -448.0, 448.0)
        tl.store(out + (start + row) * K + cols, q, cols < K)
        tl.store(scales + (start + row) * S_ROW + blocks * S_BLOCK,
                 scale, blocks < triton.cdiv(K, BLOCK))


def act_quant_ragged_ue8m0(x, counts, starts, out, scale):
    if x.ndim != 2 or not x.is_contiguous() or x.shape[1] % 128:
        raise ValueError("UE8M0 ragged input must be contiguous [rows, K] with K divisible by 128")
    if scale.shape != (x.shape[1] // 128, x.shape[0]) or scale.dtype != torch.float32:
        raise ValueError("UE8M0 ragged scales must be FP32 [K/128, rows]")
    if out.shape != x.shape or out.dtype not in (torch.uint8, torch.float8_e4m3fn):
        raise ValueError("UE8M0 ragged output must hold one E4M3 byte per input")
    if not out.is_contiguous():
        raise ValueError("UE8M0 ragged output must be contiguous")
    if counts.ndim != 1 or starts.shape != (counts.numel() + 1,):
        raise ValueError("UE8M0 ragged counts/starts must have shapes [E] and [E+1]")
    if counts.dtype != torch.int32 or starts.dtype != torch.int32:
        raise ValueError("UE8M0 ragged counts/starts must be int32")
    if any(t.device != x.device for t in (out, scale, counts, starts)):
        raise ValueError("UE8M0 ragged operands must share a device")
    # Reset every replay: packing reads holes and capacity tails as well as live rows.
    scale.fill_(1.0)
    if x.shape[0] == 0 or counts.numel() == 0:
        return
    _ragged_quant[(min(x.shape[0], 64), counts.numel())](
        x, out.view(torch.float8_e4m3fn), scale, counts, starts, x.shape[1],
        scale.stride(1), scale.stride(0), 128,
    )


@triton.jit
def _pad_packed_scales(scales, counts, ROWS, BLOCKS: tl.constexpr,
                       SE, SR, SB,
                       TILE: tl.constexpr):
    e = tl.program_id(1)
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    row, block = i // BLOCKS, i % BLOCKS
    count = tl.load(counts + e)
    # Four exponent bytes for scale 1.0 (exponent bias 127).
    tl.store(scales + e * SE + row * SR + block * SB, 0x7f7f7f7f,
             (row < ROWS) & (row >= count))


def pad_deepep_ue8m0_scales_(scales, counts, hidden):
    if scales.dtype != torch.int32 or scales.ndim != 3 or scales.shape[2] * 512 != hidden:
        raise ValueError("Blackwell DeepEP must return packed int32 [experts, rows, hidden/512] UE8M0 scales")
    e, rows, blocks = scales.shape
    if counts.shape != (e,):
        raise ValueError("DeepEP counts must contain one live count per expert")
    _pad_packed_scales[(triton.cdiv(rows * blocks, 256), e)](
        scales, counts, rows, blocks, *scales.stride(), 256,
    )
