"""Fused DeepSeek V4.1 router with optional split-K FP32 gate projection."""

from __future__ import annotations

from functools import cache
from importlib import import_module

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

MODULE_CONTRACT = {
    "purpose": "Project gates, select experts with modality bias and emit unbiased weights in expert order.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen_kernels.moe._C_marlin_grouped_gemm",),
}


@cache
def _native_op(name):
    try:
        module = import_module("batchgen_kernels.moe._C_marlin_grouped_gemm")
    except ImportError:
        return None
    return getattr(module, name, None)


@triton.jit
def _route(Logits, Bias, Image, VisionBias, Ids, Weights, scale,
           ep_start, ep_size, foreign_id, MASK_EP: tl.constexpr,
           E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK)
    valid = expert < E
    x = tl.load(Logits + row * E + expert, valid, 0.)
    _select(x, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale,
            ep_start, ep_size, foreign_id, MASK_EP, K)


@triton.jit
def _select(x, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale,
            ep_start, ep_size, foreign_id, MASK_EP: tl.constexpr,
            K: tl.constexpr):
    bias = tl.load(Bias + expert, valid, 0.).to(tl.float32)
    if Image is not None:
        vision = tl.load(VisionBias + expert, valid, 0.).to(tl.float32)
        bias = tl.where(tl.load(Image + row), vision, bias)
    score = tl.sqrt(tl.where(x > 20., x, libdevice.log1p(libdevice.exp(x))))
    ranked = tl.where(valid, score + bias, -float("inf"))

    # Small K (6 backbone, 3 DSpark). Break ties by lowest global expert ID.
    ids = ()
    values = ()
    total = 0.
    for i in tl.static_range(K):
        winner = tl.argmax(ranked, axis=0, tie_break_left=True)
        chosen = expert == winner
        value = tl.sum(tl.where(chosen, score, 0.), axis=0)
        ids += (winner,)
        values += (value,)
        total += value
        ranked = tl.where(chosen, -float("inf"), ranked)

    # Normalize in selection order, then place each pair at its sorted rank.
    for i in tl.static_range(K):
        dst = row * K
        for j in tl.static_range(K):
            dst += (ids[j] < ids[i]).to(tl.int32)
        weight = values[i]
        if K > 1:
            weight = tl.div_rn(weight, total + 1.e-20)
        out_id = ids[i]
        scaled = weight * scale
        if MASK_EP:
            local = out_id - ep_start
            owned = (local >= 0) & (local < ep_size)
            out_id = tl.where(owned, local, foreign_id)
            scaled = tl.where(owned, scaled, 0.)
        tl.store(Ids + dst, out_id)
        tl.store(Weights + dst, scaled)


def _ep_range(ep_rank, ep_experts, ids_dtype):
    if ids_dtype not in (torch.long, torch.int32):
        raise ValueError("ids_dtype must be torch.long or torch.int32")
    if (ep_rank is None) != (ep_experts is None):
        raise ValueError("ep_rank and ep_experts must be supplied together")
    if ep_rank is None:
        return 0, 0
    if ep_rank < 0 or ep_experts <= 0:
        raise ValueError("expected ep_rank >= 0 and ep_experts > 0")
    return ep_rank * ep_experts, ep_experts


def dsv41_router(
    logits, bias, top_k, route_scale, image_mask=None, vision_bias=None,
    ep_rank: int | None = None, ep_experts: int | None = None,
    foreign_id: int = 0, ids_dtype: torch.dtype = torch.long,
):
    start, size = _ep_range(ep_rank, ep_experts, ids_dtype)
    rows, experts = logits.shape
    if not logits.is_cuda or logits.dtype not in (torch.float32, torch.bfloat16) or not logits.is_contiguous():
        raise ValueError("router expects contiguous CUDA FP32/BF16 gate logits")
    if not 1 <= top_k <= min(8, experts):
        raise ValueError("router requires 1 to 8 routes within the expert count")
    if image_mask is None:
        vision_bias = None
    elif (vision_bias is None or image_mask.shape != (rows,)
          or image_mask.device != logits.device or image_mask.dtype != torch.bool):
        raise ValueError("image routing requires a boolean row mask and vision bias")
    else:
        image_mask = image_mask.contiguous()
    for b in (bias, vision_bias):
        if b is not None and (b.shape != (experts,) or b.device != logits.device
                              or not b.is_contiguous()):
            raise ValueError("router requires a contiguous bias vector per modality")
    if (1 <= rows <= 128 and 1 <= experts <= 512 and bias.dtype == torch.float32
            and (vision_bias is None or vision_bias.dtype == torch.float32)
            and torch.cuda.get_device_capability(logits.device)[0] == 9):
        native = _native_op("dsv41_sm90_router_select")
        if native is not None:
            return native(
                logits, bias, image_mask, vision_bias, top_k, float(route_scale),
                start, size, foreign_id, ep_rank is not None, ids_dtype,
            )
    if logits.dtype != torch.float32:
        logits = logits.float()
    ids = torch.empty((rows, top_k), dtype=ids_dtype, device=logits.device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if rows:
        with torch.cuda.device(logits.device):
            _route[(rows,)](
                logits, bias, image_mask, vision_bias, ids, weights, float(route_scale),
                start, size, foreign_id, ep_rank is not None,
                experts, top_k, triton.next_power_of_2(experts), num_warps=1,
            )
    return ids, weights


@triton.jit
def _router_gemv_splitk(
    X, Gate, Partials, rows, stride_m, stride_k,
    H: tl.constexpr, E: tl.constexpr, SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
):
    start = tl.program_id(0).to(tl.int64) * BLOCK_M
    expert = tl.program_id(1) * BLOCK_E + tl.arange(0, BLOCK_E)
    split = tl.program_id(2).to(tl.int64)
    token = start + tl.arange(0, BLOCK_M)
    width: tl.constexpr = H // SPLIT_K
    acc = tl.zeros((BLOCK_M, BLOCK_E, BLOCK_K), tl.float32)
    for offset in range(0, width, BLOCK_K):
        k = split * width + offset + tl.arange(0, BLOCK_K)
        w = tl.load(Gate + expert[:, None] * H + k[None, :],
                    expert[:, None] < E, 0.).to(tl.float32)
        x = tl.load(X + token[:, None] * stride_m + k[None, :] * stride_k,
                    token[:, None] < rows, 0.).to(tl.float32)
        acc += x[:, None, :] * w[None, :, :]
    dst = Partials + (split * rows + token[:, None]) * E + expert[None, :]
    tl.store(dst, tl.sum(acc, axis=2), (token[:, None] < rows) & (expert[None, :] < E))


@triton.jit
def _route_splitk(Partials, Bias, Image, VisionBias, Ids, Weights, scale,
                  ep_start, ep_size, foreign_id, MASK_EP: tl.constexpr, rows,
                  E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, SPLIT_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK)
    valid = expert < E
    split = tl.arange(0, SPLIT_K).to(tl.int64)
    offsets = (split[:, None] * rows + row) * E + expert[None, :]
    logits = tl.sum(tl.load(Partials + offsets, valid[None, :], 0.), axis=0)
    _select(logits, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale,
            ep_start, ep_size, foreign_id, MASK_EP, K)


def dsv41_router_linear(
    x, gate_weight, bias, top_k, route_scale, image_mask=None, vision_bias=None,
    ep_rank: int | None = None, ep_experts: int | None = None,
    foreign_id: int = 0, ids_dtype: torch.dtype = torch.long,
):
    start, size = _ep_range(ep_rank, ep_experts, ids_dtype)
    rows, hidden = x.shape
    experts, width = gate_weight.shape
    if not x.is_cuda or x.dtype != torch.bfloat16 or hidden <= 0 or hidden % 128:
        raise ValueError("router expects CUDA BF16 rows with hidden size divisible by 128")
    if (width != hidden or not 1 <= experts <= 512 or gate_weight.device != x.device
            or gate_weight.dtype not in (torch.float32, torch.bfloat16)
            or not gate_weight.is_contiguous()):
        raise ValueError("expected contiguous FP32 or BF16 gate weights for 1 to 512 experts")
    if not 1 <= top_k <= min(8, experts):
        raise ValueError("router requires 1 to 8 routes within the expert count")
    if image_mask is None:
        vision_bias = None
    elif (vision_bias is None or image_mask.shape != (rows,)
          or image_mask.device != x.device or image_mask.dtype != torch.bool):
        raise ValueError("image routing requires a boolean row mask and vision bias")
    else:
        image_mask = image_mask.contiguous()
    for b in (bias,) if image_mask is None else (bias, vision_bias):
        if b is None or b.shape != (experts,) or b.device != x.device or not b.is_contiguous():
            raise ValueError("router requires a contiguous bias vector per modality")
    sm90_ok = (rows == 1 and gate_weight.dtype == torch.bfloat16) or (32 <= rows <= 128)
    if (sm90_ok and bias.dtype == torch.float32
            and (vision_bias is None or vision_bias.dtype == torch.float32)
            and torch.cuda.get_device_capability(x.device)[0] == 9):
        native = _native_op("dsv41_sm90_router_linear")
        if native is not None:
            return native(
                x, gate_weight, bias, image_mask, vision_bias, top_k, float(route_scale),
                start, size, foreign_id, ep_rank is not None, ids_dtype,
            )
    ids = torch.empty((rows, top_k), dtype=ids_dtype, device=x.device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if rows:
        block_m = min(triton.next_power_of_2(rows), 8)
        block_e = 8 if experts >= 256 else 4
        tiles = triton.cdiv(rows, block_m), triton.cdiv(experts, block_e)
        split_k = 1
        while (tiles[0] * tiles[1] * split_k < 132 and split_k < 16
               and hidden % (2 * split_k * 64) == 0):
            split_k *= 2
        # Short hidden dimensions can exhaust the legal splits first.
        while tiles[0] * tiles[1] * split_k < 132 and block_e > 1:
            block_e //= 2
            tiles = tiles[0], triton.cdiv(experts, block_e)
        grid = (*tiles, split_k)
        with torch.cuda.device(x.device):
            partials = weights.new_empty((split_k, rows, experts))
            _router_gemv_splitk[grid](
                x, gate_weight, partials, rows, x.stride(0), x.stride(1),
                hidden, experts, split_k, block_m, block_e, 64, num_warps=4,
            )
            _route_splitk[(rows,)](
                partials, bias, image_mask, vision_bias, ids, weights, float(route_scale),
                start, size, foreign_id, ep_rank is not None,
                rows, experts, top_k, triton.next_power_of_2(experts), split_k, num_warps=1,
            )
    return ids, weights
