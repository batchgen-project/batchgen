"""FlashInfer attention adapters for capability 10.x devices.

Each wrapper owns its workspace for its full lifetime, including graph replay.
Page metadata has a shape-derived capacity: unused indices after the
last indptr are ignored, avoiding a device-dependent allocation or host read.
"""

from __future__ import annotations

import math

import torch

from batchgen.ops.attention.flashinfer_plan import (
    _WORKSPACE_BYTES,
    FlashInferPlan,
    _cpu_indices,
    _device,
    _paged_kv_metadata,
    _refresh_query_metadata,
    _upload,
    _validate_indptr,
    _window_left,
    is_blackwell,
    paged_signature,
    prepare_paged,
    prepare_ragged,
    workspace,
)

from .sink_correction import apply_sink_correction


MODULE_CONTRACT = {
    "purpose": "Adapt ragged and paged FlashInfer attention to the GQA tensor and sink contracts.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.ops.attention.gqa.sink_correction",
        "batchgen.ops.attention.flashinfer_plan",
    ),
}

__all__ = [
    "_WORKSPACE_BYTES",
    "FlashInferPlan",
    "_cpu_indices",
    "_device",
    "_paged_kv_metadata",
    "_refresh_query_metadata",
    "_upload",
    "_validate_indptr",
    "_window_left",
    "is_blackwell",
    "paged",
    "paged_signature",
    "prefill",
    "prepare_paged",
    "prepare_ragged",
    "ragged_attention",
    "workspace",
]


def _require_plan(plan, kind, q, k, softmax_scale, sliding_window):
    if plan is None:
        raise ValueError("Blackwell attention requires flashinfer_plan prepared from CPU metadata before the layer loop")
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    sig = plan.signature
    if (plan.kind != kind or sig[0] != q.numel() // (q.shape[-2] * q.shape[-1])
            or sig[2:5] != (q.shape[-2], k.shape[-2], q.shape[-1])
            or sig[6:10] != (q.dtype, q.device, _window_left(sliding_window), scale)):
        raise ValueError("FlashInfer plan does not match attention geometry, dtype, scale or window")
    return plan


def ragged_attention(q, k, v, *, flashinfer_plan, softmax_scale=None,
                     sliding_window=None, return_lse=False):
    """Run ragged attention; expose natural-log LSE in FA's [H, T] layout."""
    plan = _require_plan(flashinfer_plan, "ragged", q, k, softmax_scale, sliding_window)
    if v.shape[-1] != plan.signature[5] or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("FlashInfer plan does not match KV dtype or value head dimension")
    result = plan.wrapper.run(q, k, v, return_lse=return_lse)
    if return_lse:
        output, lse_b2 = result
        lse = (lse_b2.float() * math.log(2.0)).transpose(0, 1).contiguous()
        lse = lse.masked_fill(~plan.valid_queries[None, :], -torch.inf)
    else:
        output, lse = result, None
    return output.masked_fill(~plan.valid_queries[:, None, None], 0), lse


def prefill(q, k, v, *, flashinfer_plan, sinks=None, softmax_scale=None, sliding_window=None):
    output, lse = ragged_attention(
        q, k, v, flashinfer_plan=flashinfer_plan, softmax_scale=softmax_scale,
        sliding_window=sliding_window, return_lse=sinks is not None,
    )
    if sinks is not None:
        output = apply_sink_correction(output, lse, sinks)
    return output, lse


def paged(q, k_cache, v_cache, *, flashinfer_plan, sinks=None,
          softmax_scale=None, sliding_window=None):
    """Run decode [B, S, H, D] or extend [T, H, D], preserving FA's returns."""
    plan = _require_plan(flashinfer_plan, "paged", q, k_cache, softmax_scale, sliding_window)
    if (k_cache.shape[1] != plan.signature[-1] or k_cache.dtype != q.dtype
            or v_cache.dtype != q.dtype or v_cache.shape != k_cache.shape):
        raise ValueError("FlashInfer plan does not match paged KV geometry or dtype")
    query = q.reshape(-1, q.shape[-2], q.shape[-1])
    result = plan.wrapper.run(query, (k_cache, v_cache), return_lse=sinks is not None)
    if sinks is None:
        output, lse = result, None
    else:
        output, lse_b2 = result
        lse_rows = (lse_b2.float() * math.log(2.0)).masked_fill(~plan.valid_queries[:, None], -torch.inf)
        lse = (lse_rows.reshape(q.shape[0], q.shape[1], q.shape[2]).transpose(1, 2).contiguous()
               if q.ndim == 4 else lse_rows.transpose(0, 1).contiguous())
    output = output.reshape(q.shape)
    if sinks is not None:
        output = apply_sink_correction(output, lse, sinks)
    valid = plan.valid_queries.reshape(*q.shape[:-2], 1, 1)
    return output.masked_fill(~valid, 0), lse
