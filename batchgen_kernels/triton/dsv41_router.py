"""Fused DeepSeek V4.1 router after the FP32 gate projection."""

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

MODULE_CONTRACT = {
    "purpose": "Select experts with modality bias and emit unbiased weights in expert order.",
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
