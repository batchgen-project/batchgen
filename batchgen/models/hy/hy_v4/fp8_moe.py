"""Native block-FP8 expert operands and fixed-shape grouped dispatch."""
from dataclasses import dataclass
from functools import lru_cache
from inspect import signature
from math import prod
from types import SimpleNamespace

import torch

BLOCK = 128
CHUNK = 1024
MASKED_MAX_TOKENS = 1024
FP8 = torch.float8_e4m3fn
F32 = torch.float32
BF16 = torch.bfloat16
I32 = torch.int32


@lru_cache(maxsize=2)
def require_kernels(major=9):
    if major == 12:
        try:
            from batchgen_kernels.triton.sm120_fp8_gemm import sm120_block_fp8_linear
            from batchgen_kernels.triton.sm120_fp8_moe import sm120_grouped_fp8_moe
        except ImportError as exc:
            raise RuntimeError("HY4 SM120 requires Triton sm120_fp8_gemm and sm120_fp8_moe") from exc
        # Older builds hard-code the activation clamp and cannot honor the model contract.
        try:
            signature(sm120_block_fp8_linear).bind(None, None, None, flashinfer_min_m=1)
            signature(sm120_grouped_fp8_moe).bind(None, None, None, None, swiglu_limit=10.0)
        except (TypeError, ValueError) as exc:
            raise RuntimeError("HY4 SM120 requires Triton-only linear and configurable swiglu_limit") from exc
        return sm120_block_fp8_linear, sm120_grouped_fp8_moe
    if major != 9:
        raise RuntimeError("HY4 block-FP8 serving requires SM90 or SM120")

    import deep_gemm

    from batchgen.ops.quantization.act_quant import act_quant
    from batchgen_kernels.triton import hy4_fp8_routing

    for name in ("fp8_gemm_nt", "m_grouped_fp8_gemm_nt_contiguous",
                 "fp8_m_grouped_gemm_nt_masked",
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


def masked_scratch_layout(tokens, experts, topk, hidden, inter):
    """Fixed-shape 3-D scratch for DeepGEMM masked grouped FP8 GEMMs."""
    max_m = max(64, ((tokens + 63) // 64) * 64)
    return {
        "masked_m": ((experts,), I32),
        "positions": ((tokens, topk), I32),
        "sources": ((experts * max_m,), I32),
        "x_fp8": ((experts, max_m, hidden), FP8),
        "x_scale_mn": ((experts, hidden // BLOCK, max_m), F32),
        "pair": ((experts, max_m, 2 * inter), BF16),
        "act_fp8": ((experts, max_m, inter), FP8),
        "act_scale_mn": ((experts, inter // BLOCK, max_m), F32),
        "values": ((experts, max_m, hidden), BF16),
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
    local_experts = config.n_routed_experts // world
    if tokens <= MASKED_MAX_TOKENS:
        return masked_scratch_layout(
            tokens, local_experts, config.num_experts_per_tok,
            config.hidden_size, config.moe_intermediate_size,
        )
    return scratch_layout(min(CHUNK, tokens), local_experts,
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


_MASKED_SCRATCH_KEYS = frozenset({
    "masked_m", "positions", "sources",
    "x_fp8", "x_scale_mn", "pair", "act_fp8", "act_scale_mn", "values",
})
_CONTIG_SCRATCH_KEYS = frozenset({
    "counts", "cursor", "positions", "layout", "sources",
    "input", "pair", "act", "values",
})


def _use_masked_path(rows, scratch):
    """Decide masked vs contiguous path with pre-allocated scratch as single source of truth."""
    if scratch is None:
        return rows <= MASKED_MAX_TOKENS
    if _MASKED_SCRATCH_KEYS.issubset(scratch):
        return True
    if _CONTIG_SCRATCH_KEYS.issubset(scratch):
        return False
    raise ValueError("HY4 grouped FP8 scratch must match masked_scratch_layout or scratch_layout")


def grouped_moe(stack, x, weights, ids, *, swiglu_limit, out=None, scratch=None, shared_add=None,
                shared_add_row_offset=0, shared_add_rows_per_group=None, shared_add_group_stride=None,
                total_experts=None):
    experts, hidden, inter = stack.w2_fp8.shape
    if (x.ndim != 2 or x.shape[1] != hidden or x.dtype != BF16
            or ids.ndim != 2 or ids.shape != weights.shape or ids.shape[0] != x.shape[0]
            or ids.device != x.device or weights.device != x.device or stack.w2_fp8.device != x.device
            or x.stride(1) != 1 or weights.dtype != F32 or ids.dtype not in (I32, torch.int64)
            or not ids.is_contiguous() or not weights.is_contiguous()):
        raise ValueError("invalid HY4 grouped FP8 input or route layout")
    if swiglu_limit != 10.0:
        raise ValueError("HY4 routed FP8 experts require a SwiGLU limit of 10")
    if out is not None and (out.shape != x.shape or out.device != x.device
                            or out.dtype != BF16 or not out.is_contiguous()):
        raise ValueError("invalid HY4 grouped FP8 output buffer")
    group_rows = shared_add_rows_per_group or (len(shared_add) if shared_add is not None else 1)
    stride = shared_add_group_stride or group_rows
    if x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 12:
        _, moe = require_kernels(major=12)
        operands = SimpleNamespace(
            gate_up_proj=stack.w13_fp8, gate_up_proj_scale_inv=stack.w13_scale,
            down_proj=stack.w2_fp8, down_proj_scale_inv=stack.w2_scale,
        )
        routed = moe(x, weights, ids, operands, swiglu_limit=swiglu_limit)
        if shared_add is not None and len(shared_add):
            # DP/TP graph layouts insert one shared shard per strided group.
            groups = len(shared_add) // group_rows
            if (shared_add_row_offset < 0 or stride < group_rows or len(shared_add) % group_rows
                    or shared_add_row_offset + (groups - 1) * stride + group_rows > len(routed)):
                raise ValueError("invalid HY4 shared expert row grouping")
            dest = routed[shared_add_row_offset:].unfold(0, group_rows, stride)[:groups]
            dest.transpose(1, 2).add_(shared_add.view(groups, group_rows, hidden))
        return routed if out is None else out.copy_(routed)

    deep_gemm, act_quant, routing = require_kernels()
    out = x.new_empty(x.shape) if out is None else out
    if x.shape[0] == 0:
        return out
    if _use_masked_path(x.shape[0], scratch):
        if total_experts is None or int(total_experts) < experts:
            raise ValueError("HY4 masked FP8 MoE requires total_experts >= local experts")
        rows = x.shape[0]
        topk = ids.shape[1]
        if scratch is not None:
            buf = scratch
            max_m = buf["x_fp8"].shape[1]
            expected_shapes = {
                "masked_m": (experts,),
                "sources": (experts * max_m,),
                "x_fp8": (experts, max_m, hidden),
                "x_scale_mn": (experts, hidden // BLOCK, max_m),
                "pair": (experts, max_m, 2 * inter),
                "act_fp8": (experts, max_m, inter),
                "act_scale_mn": (experts, inter // BLOCK, max_m),
                "values": (experts, max_m, hidden),
            }
            if (max_m < rows
                    or buf["positions"].ndim != 2
                    or buf["positions"].shape[0] < rows
                    or buf["positions"].shape[1] != topk
                    or any(buf[k].shape != shape for k, shape in expected_shapes.items())):
                raise ValueError("HY4 masked FP8 scratch shape is incompatible with input")
            positions = buf["positions"].narrow(0, 0, rows)
        else:
            layout = masked_scratch_layout(rows, experts, topk, hidden, inter)
            buf = allocate(layout, x.device)
            positions = buf["positions"]
            max_m = buf["x_fp8"].shape[1]
        expected_m = max(1, min(max_m, (rows * topk + int(total_experts) - 1) // int(total_experts)))
        masked_gemm = deep_gemm.fp8_m_grouped_gemm_nt_masked
        routing.masked_route(ids, buf["masked_m"], positions, buf["sources"], max_m)
        routing.masked_gather_quant(
            x, buf["sources"], buf["masked_m"], buf["x_fp8"], buf["x_scale_mn"], BLOCK,
        )
        masked_gemm(
            (buf["x_fp8"], buf["x_scale_mn"].transpose(1, 2)),
            (stack.w13_fp8, stack.w13_scale),
            buf["pair"], buf["masked_m"], expected_m, disable_ue8m0_cast=True,
        )
        routing.masked_clamped_swiglu_quant(
            buf["pair"], buf["masked_m"], buf["act_fp8"], buf["act_scale_mn"], swiglu_limit, BLOCK,
        )
        masked_gemm(
            (buf["act_fp8"], buf["act_scale_mn"].transpose(1, 2)),
            (stack.w2_fp8, stack.w2_scale),
            buf["values"], buf["masked_m"], expected_m, disable_ue8m0_cast=True,
        )
        routing.combine(
            buf["values"].view(experts * max_m, hidden), positions, weights, out,
            shared_add, shared_add_row_offset, group_rows, stride, 0,
        )
        return out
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
    if out is not None and (out.shape != (x.shape[0], n) or out.dtype != BF16
                            or out.device != x.device or not out.is_contiguous()):
        raise ValueError("invalid HY4 FP8 projection output buffer")
    capability = torch.cuda.get_device_capability(x.device) if x.is_cuda else None
    if capability and capability[0] == 12:
        linear, _ = require_kernels(major=12)
        # Keep every row count on the Triton branch, including large prefill waves.
        result = linear(x, weight, scale, flashinfer_min_m=x.shape[0] + 1)
        return result if out is None else out.copy_(result)
    if capability != (9, 0):
        raise RuntimeError("HY4 block-FP8 serving requires SM90 or SM120")
    if out is None:
        out = x.new_empty((x.shape[0], n))
    if x.shape[0]:
        deep_gemm, act_quant, _ = require_kernels()

        activations = act_quant(x.contiguous(), block_size=128, scale_tma_aligned=True)
        deep_gemm.fp8_gemm_nt(activations, (weight, scale), out, disable_ue8m0_cast=True)
    return out
