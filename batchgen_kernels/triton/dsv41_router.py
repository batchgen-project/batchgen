"""Fused DeepSeek V4.1 router with optional split-K FP32 gate projection."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

MODULE_CONTRACT = {
    "purpose": "Project gates, select experts with modality bias and emit unbiased weights in expert order.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


@triton.jit
def _route(Logits, Bias, Image, VisionBias, Ids, Weights, scale,
           E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK)
    valid = expert < E
    x = tl.load(Logits + row * E + expert, valid, 0.)
    _select(x, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale, K)


@triton.jit
def _select(x, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale,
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
        tl.store(Ids + dst, ids[i])
        tl.store(Weights + dst, weight * scale)


def dsv41_router(logits, bias, top_k, route_scale, image_mask=None, vision_bias=None):
    rows, experts = logits.shape
    if not logits.is_cuda or logits.dtype != torch.float32 or not logits.is_contiguous():
        raise ValueError("router expects contiguous CUDA FP32 gate logits")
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
    ids = torch.empty((rows, top_k), dtype=torch.long, device=logits.device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if rows:
        with torch.cuda.device(logits.device):
            _route[(rows,)](
                logits, bias, image_mask, vision_bias, ids, weights, float(route_scale),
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
    dst = Partials + (split * rows + start) * E
    width: tl.constexpr = H // SPLIT_K
    if BLOCK_M == 1:
        acc = tl.zeros((BLOCK_E,), tl.float32)
    else:
        # Pad the 8-row CTA to the minimum dot shape.
        lane = tl.arange(0, 16)
        valid = (lane < BLOCK_M) & (start + lane < rows)
        acc = tl.zeros((16, BLOCK_E), tl.float32)
    for offset in range(0, width, BLOCK_K):
        k = split * width + offset + tl.arange(0, BLOCK_K)
        w = tl.load(Gate + expert[:, None] * H + k[None, :],
                    expert[:, None] < E, 0.).to(tl.float32)
        if BLOCK_M == 1:
            x = tl.load(X + start * stride_m + k * stride_k).to(tl.float32)
            acc += tl.sum(w * x[None, :], axis=1)
        else:
            ptr = X + (start + lane[:, None]) * stride_m + k[None, :] * stride_k
            x = tl.load(ptr, valid[:, None], 0.).to(tl.float32)
            acc = tl.dot(x, tl.trans(w), acc, input_precision="tf32x3")
    if BLOCK_M == 1:
        tl.store(dst + expert, acc, expert < E)
    else:
        tl.store(dst + lane[:, None] * E + expert[None, :], acc,
                 valid[:, None] & (expert[None, :] < E))


@triton.jit
def _route_splitk(Partials, Bias, Image, VisionBias, Ids, Weights, scale, rows,
                  E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, SPLIT_K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    expert = tl.arange(0, BLOCK)
    valid = expert < E
    split = tl.arange(0, SPLIT_K).to(tl.int64)
    offsets = (split[:, None] * rows + row) * E + expert[None, :]
    logits = tl.sum(tl.load(Partials + offsets, valid[None, :], 0.), axis=0)
    _select(logits, row, expert, valid, Bias, Image, VisionBias, Ids, Weights, scale, K)


def dsv41_router_linear(x, gate_weight, bias, top_k, route_scale, image_mask=None, vision_bias=None):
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
    ids = torch.empty((rows, top_k), dtype=torch.long, device=x.device)
    weights = torch.empty_like(ids, dtype=torch.float32)
    if rows:
        split_k = 8 if hidden % 1024 == 0 else 1
        block_m = 1 if rows == 1 else (8 if rows <= 8 else 16)
        grid = (triton.cdiv(rows, block_m), triton.cdiv(experts, 16), split_k)
        with torch.cuda.device(x.device):
            partials = weights.new_empty((split_k, rows, experts))
            _router_gemv_splitk[grid](
                x, gate_weight, partials, rows, x.stride(0), x.stride(1),
                hidden, experts, split_k, block_m, 16, 128,
            )
            _route_splitk[(rows,)](
                partials, bias, image_mask, vision_bias, ids, weights, float(route_scale),
                rows, experts, top_k, triton.next_power_of_2(experts), split_k, num_warps=1,
            )
    return ids, weights
