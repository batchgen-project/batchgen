"""Native block-FP8 expert operands and fixed-shape grouped dispatch."""
from dataclasses import dataclass
from functools import lru_cache
from math import prod

import torch

BLOCK = 128
CHUNK = 1024
FP8 = torch.float8_e4m3fn
F32 = torch.float32
BF16 = torch.bfloat16
I32 = torch.int32


@lru_cache(maxsize=1)
def require_kernels():
    import deep_gemm

    from batchgen.quantization.act_quant import act_quant
    from batchgen_kernels.triton import hy4_fp8_routing

    for name in ("fp8_gemm_nt", "m_grouped_fp8_gemm_nt_contiguous",
                 "get_m_alignment_for_contiguous_layout"):
        if not callable(getattr(deep_gemm, name, None)):
            raise RuntimeError(f"HY4 block-FP8 requires deep_gemm.{name}")
    if not callable(act_quant):
        raise RuntimeError("HY4 block-FP8 requires act_quant")
    if deep_gemm.get_m_alignment_for_contiguous_layout() != BLOCK:
        raise RuntimeError("HY4 grouped FP8 requires 128-row contiguous layout alignment")
    return deep_gemm, act_quant, hy4_fp8_routing


def expert_layout(experts, hidden, inter):
    if min(experts, hidden, inter) < 1 or hidden % BLOCK or inter % BLOCK:
        raise ValueError("HY4 FP8 expert weights require positive, block-aligned matrix dimensions")
    return {
        "w13_fp8": ((experts, 2 * inter, hidden), FP8),
        "w2_fp8": ((experts, hidden, inter), FP8),
        "w13_scale": ((experts, 2 * inter // BLOCK, hidden // BLOCK), F32),
        "w2_scale": ((experts, hidden // BLOCK, inter // BLOCK), F32),
    }


def scratch_layout(tokens, experts, topk, hidden, inter):
    """At most 127 padding rows per nonempty expert, rounded down to a full tile."""
    slots = tokens * topk
    active = min(slots, experts)
    rows = ((slots + active * (BLOCK - 1)) // BLOCK) * BLOCK
    return {
        "counts": ((experts,), I32), "cursor": ((experts,), I32),
        "positions": ((tokens, topk), I32), "layout": ((rows,), I32), "sources": ((rows,), I32),
        "input": ((rows, hidden), BF16), "pair": ((rows, 2 * inter), BF16),
        "act": ((rows, inter), BF16), "values": ((rows, hidden), BF16),
    }


def layout_bytes(layout):
    return sum(prod(shape) * dtype.itemsize for shape, dtype in layout.values())


def quant_bytes(rows, width):
    return rows * width + ((rows + 3) // 4 * 4) * ((width + BLOCK - 1) // BLOCK) * F32.itemsize


def workspace_bytes(tokens, experts, topk, hidden, inter):
    layout = scratch_layout(min(tokens, CHUNK), experts, topk, hidden, inter)
    rows, = layout["layout"][0]
    return layout_bytes(layout) + quant_bytes(rows, hidden) + quant_bytes(rows, inter)


def graph_scratch_layout(config, max_bucket, world, tp):
    tokens = max_bucket * (world // tp)
    return scratch_layout(min(CHUNK, tokens), config.n_routed_experts // world,
                          config.num_experts_per_tok, config.hidden_size, config.moe_intermediate_size)


def block_weight_bytes(rows, cols):
    return rows * cols + ((rows + BLOCK - 1) // BLOCK) * ((cols + BLOCK - 1) // BLOCK) * F32.itemsize


def allocate(layout, device):
    return {key: torch.empty(shape, dtype=dtype, device=device)
            for key, (shape, dtype) in layout.items()}


@dataclass
class ExpertStack:
    w13_fp8: torch.Tensor
    w2_fp8: torch.Tensor
    w13_scale: torch.Tensor
    w2_scale: torch.Tensor

    @classmethod
    def empty(cls, experts, hidden, inter, device):
        return cls(**allocate(expert_layout(experts, hidden, inter), device))

    def copy_expert(self, slot, tensors):
        gate, up = self.w13_fp8[slot].chunk(2)
        sg, su = self.w13_scale[slot].chunk(2)
        for key, weight, scale in (("gate_proj", gate, sg), ("up_proj", up, su),
                                   ("down_proj", self.w2_fp8[slot], self.w2_scale[slot])):
            for suffix, dst in (("weight", weight), ("weight_scale_inv", scale)):
                src = tensors[f"{key}.{suffix}"]
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise ValueError(f"HY4 FP8 expert {slot} has incompatible {key}.{suffix}")
                dst.copy_(src, non_blocking=True)


def grouped_moe(stack, x, weights, ids, *, swiglu_limit, out=None, scratch=None, shared_add=None,
                shared_add_row_offset=0, shared_add_rows_per_group=None, shared_add_group_stride=None):
    deep_gemm, act_quant, routing = require_kernels()
    experts, hidden, inter = stack.w2_fp8.shape
    if (x.ndim != 2 or x.shape[1] != hidden or x.dtype != BF16
            or ids.ndim != 2 or ids.shape != weights.shape or ids.shape[0] != x.shape[0]
            or ids.device != x.device or weights.device != x.device or stack.w2_fp8.device != x.device
            or x.stride(1) != 1 or weights.dtype != F32 or ids.dtype not in (I32, torch.int64)
            or not ids.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("invalid HY4 grouped FP8 input or route layout")
    if swiglu_limit != 10.0:
        raise ValueError("HY4 routed FP8 experts require a SwiGLU limit of 10")
    out = x.new_empty(x.shape) if out is None else out
    if out.shape != x.shape or out.device != x.device or out.dtype != BF16 or not out.is_contiguous():
        raise ValueError("invalid HY4 grouped FP8 output buffer")
    group_rows = shared_add_rows_per_group or (len(shared_add) if shared_add is not None else 1)
    stride = shared_add_group_stride or group_rows
    for origin in range(0, x.shape[0], CHUNK):
        sl = slice(origin, origin + CHUNK)
        rows = x[sl].shape[0]
        layout = scratch_layout(rows, experts, ids.shape[1], hidden, inter)
        buf = (allocate(layout, x.device) if scratch is None else
               {key: scratch[key].narrow(0, 0, shape[0]) for key, (shape, _) in layout.items()})
        routing.dispatch(x[sl], ids[sl], buf, BLOCK)
        # SM90 consumes [M, K/128] scales with M-major TMA alignment.
        # Writing this layout during quantization avoids a GEMM-side copy.
        aq = act_quant(buf["input"], block_size=BLOCK, scale_tma_aligned=True)
        gemm = deep_gemm.m_grouped_fp8_gemm_nt_contiguous
        gemm(aq, (stack.w13_fp8, stack.w13_scale), buf["pair"], buf["layout"])
        routing.activate(buf["pair"], buf["act"], swiglu_limit)
        hq = act_quant(buf["act"], block_size=BLOCK, scale_tma_aligned=True)
        gemm(hq, (stack.w2_fp8, stack.w2_scale), buf["values"], buf["layout"])
        routing.combine(buf["values"], buf["positions"], weights[sl], out[sl],
                        shared_add, shared_add_row_offset, group_rows, stride, origin)
        del aq, hq, buf
    return out


def native_linear(x, projection, out=None):
    weight = projection.weight
    scale = projection.weight_scale_inv
    n, k = weight.shape
    if (weight.dtype != torch.float8_e4m3fn or scale.dtype != torch.float32
            or scale.shape != ((n + 127) // 128, (k + 127) // 128)
            or x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[1] != k):
        raise ValueError("invalid HY4 FP8 projection operands")
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) != (9, 0):
        raise RuntimeError("HY4 block-FP8 serving requires SM90")
    if out is None:
        out = x.new_empty((x.shape[0], n))
    elif (out.shape != (x.shape[0], n) or out.dtype != BF16 or out.device != x.device
          or not out.is_contiguous()):
        raise ValueError("invalid HY4 FP8 projection output buffer")
    if x.shape[0]:
        deep_gemm, act_quant, _ = require_kernels()

        activations = act_quant(x.contiguous(), block_size=128, scale_tma_aligned=True)
        deep_gemm.fp8_gemm_nt(activations, (weight, scale), out, disable_ue8m0_cast=True)
    return out
