"""Packed DP and EP8 execution for backbone and DSpark feed-forward layers."""

import torch
from torch import nn
from torch.nn import functional as F

from .serving_fp4_moe import DeepSeekV41FP4MoEBackend
from .serving_mxfp8 import (
    act_quant_for_linear,
    act_quant_fp8_ue8m0,
    fp8_block32_gemm,
    mxfp8_linear,
    swiglu_clamp_mxfp8_linear,
)

PREFILL_MOE_CHUNK_ROWS = 16384

MODULE_CONTRACT = {
    "purpose": "Route tokens, exchange EP8 rows and reduce experts in checkpoint order.",
    "state_lifetime": "phase",
    "owned_mutable_state": ("ServingMoE.backend",),
    "allowed_collaborators": (
        "batchgen_kernels.triton.dsv41_router",
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
    ),
}


def route(x, weights, top_k, route_scale, image_mask, *, ep_rank=None,
          ep_experts=None, foreign_id=0, ids_dtype=torch.long):
    gate = weights["gate.weight"]
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.size(1) == 5120
            and ((x.size(0) == 1 and gate.dtype == torch.bfloat16)
                 or (1 <= x.size(0) <= 64 and gate.dtype == torch.float32))):
        from batchgen_kernels.triton.dsv41_router import dsv41_router_linear

        return dsv41_router_linear(
            x, gate, weights["gate.bias"], top_k, route_scale,
            image_mask, weights.get("gate.bias_vl"),
            ep_rank=ep_rank, ep_experts=ep_experts, foreign_id=foreign_id, ids_dtype=ids_dtype,
        )
    if x.is_cuda and gate.dtype == torch.bfloat16:
        logits = F.linear(x, gate)
    else:
        logits = F.linear(x.float(), gate.float())
    if logits.is_cuda:
        from batchgen_kernels.triton.dsv41_router import dsv41_router

        return dsv41_router(
            logits, weights["gate.bias"], top_k, route_scale,
            image_mask, weights.get("gate.bias_vl"),
            ep_rank=ep_rank, ep_experts=ep_experts, foreign_id=foreign_id, ids_dtype=ids_dtype,
        )

    # CPU reference for model and packet tests.
    scores = F.softplus(logits).sqrt()
    bias = weights["gate.bias"]
    if image_mask is not None:
        bias = torch.where(image_mask[:, None], weights["gate.bias_vl"], bias)
    ids = (scores + bias).topk(top_k, -1).indices
    # Keep the normalisation in topk order. The final sum, by contrast,
    # accumulates in global expert order, including across EP ranks.
    scales = scores.gather(1, ids)
    if top_k > 1:
        scales = scales / (scales.sum(-1, keepdim=True) + 1e-20)
    ids, order = ids.sort(dim=-1)
    return ids, (scales * route_scale).gather(1, order)


def routed_rows(x, ids, scales, backend, comm):
    """Return an FP32 local sum or the BF16 EP8 collective result."""
    if backend.experts in (384, 128):
        total = torch.zeros_like(x, dtype=torch.float32)
        lanes = backend(x, ids, scales, return_lanes=True)
        for contribution in lanes.unbind(1):
            total.add_(contribution)
        return total
    from .serving_ep8 import routed_ep8

    return routed_ep8(x, ids, scales, backend, comm)


def shared_expert(x, weights, limit):
    a, sa = act_quant_for_linear(x) if x.is_cuda else act_quant_fp8_ue8m0(x)

    def linear(name):
        prefix = "shared_experts." + name
        return fp8_block32_gemm(
            a, sa, weights[prefix + ".weight"], weights[prefix + ".scale"]
        )

    if "shared_experts.w13.weight" in weights:
        if x.is_cuda:
            return swiglu_clamp_mxfp8_linear(
                linear("w13"), limit,
                weights["shared_experts.w2.weight"], weights["shared_experts.w2.scale"],
            )
        gate, up = linear("w13").chunk(2, dim=-1)
    else:
        gate, up = linear("w1"), linear("w3")
    gate = gate.float().clamp_max(limit)
    up = up.float().clamp(-limit, limit)
    return mxfp8_linear(
        (F.silu(gate) * up).bfloat16(),
        weights["shared_experts.w2.weight"], weights["shared_experts.w2.scale"],
    )


class ServingMoE(nn.Module):
    def __init__(self, config, comm, *, draft=False, tp_size=1):
        super().__init__()
        self.comm = comm
        self.draft, self.tp_size = draft, tp_size
        self.top_k = (
            config.dspark_num_experts_per_tok if draft else config.num_experts_per_tok
        )
        self.route_scale = config.routed_scaling_factor
        self.limit = config.swiglu_limit
        self.backend = None

    def bind_resident(self, packed):
        self.backend = DeepSeekV41FP4MoEBackend.from_packed(*packed)

    def forward(self, x, image_mask=None, *, weights):
        original = x.shape
        x = x.reshape(-1, original[-1]).contiguous()
        backend = self.backend
        if backend is None:
            backend = weights.get("backend")
        if backend is None:
            # A streamed slot is transient (one prefill forward), so skip
            # persistent dual Humming weight preparation on all 384 experts.
            backend = DeepSeekV41FP4MoEBackend.from_packed(
                *weights["packed"], prepare_humming=False
            )
        if weights["gate.weight"].size(0) != backend.experts * (
            8 if backend.experts in (48, 16) else 1
        ):
            raise ValueError("router and expert layout disagree")
        if self.backend is None and backend.experts in (384, 128):
            # Bind the slot only once: preparing it overwrites the DMA bytes.
            try:
                if len(x) <= PREFILL_MOE_CHUNK_ROWS:
                    return self._prefill(x, image_mask, weights, backend).view(original)
                result = torch.empty_like(x)
                for start in range(0, len(x), PREFILL_MOE_CHUNK_ROWS):
                    chunk = slice(start, start + PREFILL_MOE_CHUNK_ROWS)
                    mask = None if image_mask is None else image_mask[chunk]
                    result[chunk].copy_(self._prefill(x[chunk], mask, weights, backend))
                return result.view(original)
            finally:
                release = getattr(backend, "release_prefill_cache", None)
                if callable(release):
                    release()
        tp_ep8 = self.tp_size == 8 and backend.experts in (48, 16)
        if tp_ep8 and x.is_cuda:
            from .serving_ep8 import routed_tp_ep8, tp_aux_stream

            use_humming = getattr(backend, "_humming", None) is not None and len(x) >= 16
            aux = None if self.draft else tp_aux_stream(self.comm)
            shared_ready = None
            if aux is not None:
                aux_stream, ev_start, ev_done = aux
                ev_start.record(torch.cuda.current_stream(x.device))
                with torch.cuda.stream(aux_stream):
                    aux_stream.wait_event(ev_start)
                    partial = shared_expert(x, weights, self.limit)
                    ev_done.record(aux_stream)
                shared_ready = ev_done
            ids, scales = route(
                x, weights, self.top_k, self.route_scale, image_mask,
                ep_rank=self.comm.rank, ep_experts=backend.experts,
                foreign_id=backend.experts if use_humming else 0,
                ids_dtype=torch.int32 if use_humming else torch.long,
            )
            if aux is None:
                partial = None if self.draft else shared_expert(x, weights, self.limit)
            total = routed_tp_ep8(
                x, ids, scales, backend, self.comm,
                shared_partial=partial, shared_ready=shared_ready, already_masked=True,
            )
            if self.draft:
                total.add_(shared_expert(x, weights, self.limit))
            return total.bfloat16().view(original)
        ids, scales = route(x, weights, self.top_k, self.route_scale, image_mask)
        if tp_ep8:
            from .serving_ep8 import routed_tp_ep8

            partial = None if self.draft else shared_expert(x, weights, self.limit)
            total = routed_tp_ep8(
                x, ids, scales, backend, self.comm, shared_partial=partial, already_masked=False
            )
            if self.draft:
                total.add_(shared_expert(x, weights, self.limit))
            return total.bfloat16().view(original)
        total = routed_rows(x, ids, scales, backend, self.comm)
        # Preserve the DP FP32 accumulator and the EP8 BF16 result dtype.
        total.add_(shared_expert(x, weights, self.limit))
        return total.bfloat16().view(original)

    def _prefill(self, x, image_mask, weights, backend):
        ids, scales = route(x, weights, self.top_k, self.route_scale, image_mask)
        return backend(
            x, ids, scales, return_lanes=False, shared=shared_expert(x, weights, self.limit)
        )
