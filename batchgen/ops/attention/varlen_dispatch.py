"""Capability-selected variable-length prefill attention."""

from __future__ import annotations

import logging
from typing import Callable, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


MODULE_CONTRACT = {
    "purpose": "Dispatch packed prefill attention and plan native kernels from host-owned lengths.",
    "state_lifetime": "process",
    "owned_mutable_state": ("_BACKEND_CACHE", "_BACKEND_CAPABILITY", "_FLASHINFER_PLAN"),
    "allowed_collaborators": ("batchgen.ops.attention.flashinfer_plan",),
}

_BACKEND_CACHE: Optional[Callable[..., torch.Tensor]] = None
_BACKEND_CAPABILITY: Optional[tuple[int, int]] = None
_FLASHINFER_PLAN = None


def _detect_capability() -> tuple[int, int]:
    """CUDA capability of the active device; (9, 0) when CUDA is absent.

    Mirrors runtime_preflight's snapshot without importing it: attention is a
    lower layer than the preflight gate (no reverse edge), and both must agree
    because they read the same torch API.
    """
    if not torch.cuda.is_available():
        return (9, 0)
    return tuple(torch.cuda.get_device_capability())


def _sdpa_varlen_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: Optional[float],
    causal: bool,
) -> torch.Tensor:
    sdpa = getattr(F, "scaled_dot_product_attention", None)
    if sdpa is None:
        raise RuntimeError("PyTorch SDPA is unavailable for varlen attention")

    del max_seqlen_q, max_seqlen_k
    outputs = []
    q_bounds = cu_seqlens_q.tolist()
    k_bounds = cu_seqlens_k.tolist()
    for q_start, q_end, k_start, k_end in zip(
        q_bounds[:-1], q_bounds[1:], k_bounds[:-1], k_bounds[1:]
    ):
        q_seq = q[q_start:q_end]
        k_seq = k[k_start:k_end]
        v_seq = v[k_start:k_end]
        if q_seq.shape[0] == 0:
            outputs.append(q_seq.new_empty((0, q.shape[1], v.shape[2])))
            continue

        q_len, k_len = q_seq.shape[0], k_seq.shape[0]
        attn_mask = None
        if causal:
            attn_mask = torch.ones(
                (q_len, k_len), dtype=torch.bool, device=q.device
            ).tril(diagonal=k_len - q_len)
        sdpa_kwargs = {"attn_mask": attn_mask}
        if softmax_scale is not None:
            sdpa_kwargs["scale"] = softmax_scale
        out = sdpa(
            q_seq.transpose(0, 1).unsqueeze(0),
            k_seq.transpose(0, 1).unsqueeze(0),
            v_seq.transpose(0, 1).unsqueeze(0),
            **sdpa_kwargs,
        )
        outputs.append(out.squeeze(0).transpose(0, 1).contiguous())

    if not outputs:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    return torch.cat(outputs, dim=0)


def _flashinfer_varlen_prefill(
    q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
    softmax_scale, causal, sequence_lengths_q, sequence_lengths_k,
):
    """One ragged native launch; planning reads the caller's CPU lengths only.

    Host lengths are authoritative on this backend. Callers must derive both
    the host lengths and device offsets from the same packed layout; checking
    device offset values here would introduce a device read or another kernel.
    The last plan is shared across layers with the same geometry and lengths.
    The portable FA2 backend supports asymmetric MLA QK/V head dimensions on
    capability 10.x; it is selected explicitly, with no dependency fallback.
    """
    from batchgen.ops.attention.flashinfer_plan import workspace

    global _FLASHINFER_PLAN
    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("q, k and v must have shape (tokens, heads, head_dim)")
    if q.shape[2] != k.shape[2] or k.shape[:2] != v.shape[:2]:
        raise ValueError("q/k head dimensions and k/v token and head counts must match")
    if not q.shape[1] or not k.shape[1] or q.shape[1] % k.shape[1]:
        raise ValueError("query heads must be a positive multiple of KV heads")
    if not q.is_floating_point() or not q.dtype == k.dtype == v.dtype:
        raise TypeError("q, k and v must share a floating-point dtype")
    if not q.device == k.device == v.device == cu_seqlens_q.device == cu_seqlens_k.device:
        raise ValueError("q, k, v and cumulative lengths must share a device")
    if (
        cu_seqlens_q.ndim != 1
        or cu_seqlens_q.shape != cu_seqlens_k.shape
        or cu_seqlens_q.numel() == 0
    ):
        raise ValueError("cumulative lengths must be matching nonempty vectors")
    index_types = (torch.int32, torch.int64)
    if cu_seqlens_q.dtype not in index_types or cu_seqlens_k.dtype not in index_types:
        raise TypeError("cumulative lengths must be int32 or int64")
    if sequence_lengths_q is None or sequence_lengths_k is None:
        raise ValueError("Blackwell varlen prefill requires host-owned sequence lengths")
    q_lengths, k_lengths = tuple(sequence_lengths_q), tuple(sequence_lengths_k)
    if (len(q_lengths) != len(k_lengths)
            or any(type(n) is not int or n < 0 for n in (*q_lengths, *k_lengths))):
        raise ValueError("varlen host lengths must be matching nonnegative integer rows")
    if (sum(q_lengths) != q.shape[0] or sum(k_lengths) != k.shape[0]
            or cu_seqlens_q.shape != (len(q_lengths) + 1,)
            or cu_seqlens_k.shape != (len(k_lengths) + 1,)
            or (q_lengths and (max(q_lengths) > max_seqlen_q or max(k_lengths) > max_seqlen_k))):
        raise ValueError("varlen host lengths disagree with the packed geometry")
    if not q_lengths or q.shape[0] == 0:
        return q.new_empty((0, q.shape[1], v.shape[2]))
    try:
        from flashinfer import BatchPrefillWithRaggedKVCacheWrapper
    except ImportError as exc:
        logger.warning("flashinfer top-level ragged wrapper unavailable (%s); trying flashinfer.prefill", exc)
        from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper
    scale = q.shape[-1] ** -0.5 if softmax_scale is None else softmax_scale
    signature = (q_lengths, k_lengths, q.shape[1:], k.shape[1:], v.shape[1:],
                 q.dtype, k.dtype, v.dtype, q.device, scale, causal)
    if _FLASHINFER_PLAN is None or _FLASHINFER_PLAN[0] != signature:
        if q.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("varlen planning must precede CUDA graph capture")
        qo = torch.tensor((0, *q_lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
        kv = torch.tensor((0, *k_lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
        wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            workspace(q.device), kv_layout="NHD", backend="fa2",
        )
        wrapper.plan(qo, kv, q.shape[1], k.shape[1], q.shape[2],
                     head_dim_vo=v.shape[2], causal=causal, sm_scale=scale,
                     q_data_type=q.dtype, kv_data_type=k.dtype, non_blocking=True)
        _FLASHINFER_PLAN = (signature, wrapper)
    return _FLASHINFER_PLAN[1].run(q.contiguous(), k.contiguous(), v.contiguous())


def _select_backend(capability: tuple[int, int]) -> Callable[..., torch.Tensor]:
    if capability[0] == 9:
        try:
            from flash_attn_interface import flash_attn_varlen_func
        except (ImportError, AttributeError) as exc:
            raise RuntimeError("Hopper varlen prefill requires FlashAttention-3") from exc
        return flash_attn_varlen_func
    if capability[0] == 10:
        return _flashinfer_varlen_prefill
    raise RuntimeError(f"varlen prefill unsupported on capability {capability}")


def _backend_for_capability(
    capability: tuple[int, int],
) -> Callable[..., torch.Tensor]:
    global _BACKEND_CACHE, _BACKEND_CAPABILITY
    if _BACKEND_CACHE is None or _BACKEND_CAPABILITY != capability:
        _BACKEND_CACHE = _select_backend(capability)
        _BACKEND_CAPABILITY = capability
    return _BACKEND_CACHE


def varlen_attention_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    sequence_lengths_q=None,
    sequence_lengths_k=None,
) -> torch.Tensor:
    """Run packed prefill with the architecture's required native backend.

    CPU reference tests may call _sdpa_varlen_prefill explicitly. A missing
    production dependency is an error and never changes the selected backend.
    """
    capability = _detect_capability()
    backend = _backend_for_capability(capability)
    kwargs = dict(cu_seqlens_q=cu_seqlens_q, cu_seqlens_k=cu_seqlens_k,
                  max_seqlen_q=max_seqlen_q, max_seqlen_k=max_seqlen_k,
                  softmax_scale=softmax_scale, causal=causal)
    if capability[0] == 10:
        kwargs.update(sequence_lengths_q=sequence_lengths_q,
                      sequence_lengths_k=sequence_lengths_k)
    output = backend(q, k, v, **kwargs)
    return output[0] if isinstance(output, tuple) else output
