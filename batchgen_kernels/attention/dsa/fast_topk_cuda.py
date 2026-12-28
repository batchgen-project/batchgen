"""CUDA top-k helper specialized for GLM-5 DSA index_topk=2048.

The kernel is the AOT extension ``batchgen_kernels.attention._C_dsa_fast_topk``
(source ``batchgen_kernels/src/attention/dsa_fast_topk.cu``), built by
``setup.py`` and mirrored in ``_jit_registry.py``. It is imported on first use
and never compiled at runtime.
"""

from __future__ import annotations

import logging

import torch

logger = logging.getLogger(__name__)

_MODULE = None
_TOPK = 2048
_EXTENSION = "batchgen_kernels.attention._C_dsa_fast_topk"


def _get_module():
    global _MODULE
    if _MODULE is None:
        # Resolved at call time so tests can substitute the loader.
        from batchgen_kernels import load_extension

        _MODULE = load_extension(_EXTENSION, allow_dev_jit=False)
    return _MODULE


def fast_topk_2048_out(
    score: torch.Tensor,
    lengths: torch.Tensor,
    indices: torch.Tensor,
    num_valid_tokens: torch.Tensor | None = None,
    row_starts: torch.Tensor | None = None,
) -> torch.Tensor:
    if score.ndim != 2:
        raise ValueError(f"score must have shape [B, N], got {tuple(score.shape)}")
    if score.dtype != torch.float32:
        raise TypeError(f"score must be float32, got {score.dtype}")
    if lengths.shape != (score.shape[0],):
        raise ValueError(
            f"lengths must have shape {(score.shape[0],)}, got {tuple(lengths.shape)}"
        )
    if lengths.dtype != torch.int32:
        raise TypeError(f"lengths must be int32, got {lengths.dtype}")
    if indices.shape != (score.shape[0], _TOPK):
        raise ValueError(
            f"indices must have shape {(score.shape[0], _TOPK)}, got {tuple(indices.shape)}"
        )
    if indices.dtype != torch.int32:
        raise TypeError(f"indices must be int32, got {indices.dtype}")
    if num_valid_tokens is not None:
        if num_valid_tokens.dtype != torch.int32:
            raise TypeError(f"num_valid_tokens must be int32, got {num_valid_tokens.dtype}")
        if num_valid_tokens.numel() != 1:
            raise ValueError(
                f"num_valid_tokens must contain one element, got {tuple(num_valid_tokens.shape)}"
            )
    if row_starts is not None:
        if row_starts.dtype != torch.int32:
            raise TypeError(f"row_starts must be int32, got {row_starts.dtype}")
        if row_starts.shape != (score.shape[0],):
            raise ValueError(
                f"row_starts must have shape {(score.shape[0],)}, got {tuple(row_starts.shape)}"
            )
    if not score.is_cuda or not lengths.is_cuda or not indices.is_cuda:
        raise ValueError("score, lengths, and indices must be CUDA tensors")
    if num_valid_tokens is not None and not num_valid_tokens.is_cuda:
        raise ValueError("num_valid_tokens must be a CUDA tensor")
    if row_starts is not None and not row_starts.is_cuda:
        raise ValueError("row_starts must be a CUDA tensor")
    mod = _get_module()
    if row_starts is not None:
        mod.fast_topk_2048_out(
            score.contiguous(),
            lengths.contiguous(),
            indices,
            num_valid_tokens.contiguous() if num_valid_tokens is not None else None,
            row_starts.contiguous(),
        )
    else:
        mod.fast_topk_2048_out(
            score.contiguous(),
            lengths.contiguous(),
            indices,
            num_valid_tokens.contiguous() if num_valid_tokens is not None else None,
        )
    return indices


def fast_topk_2048(score: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    indices = torch.empty(score.shape[0], _TOPK, dtype=torch.int32, device=score.device)
    return fast_topk_2048_out(score, lengths, indices)


def fast_topk_2048_transform_out(
    score: torch.Tensor,
    lengths: torch.Tensor,
    primary_page_table: torch.Tensor,
    physical_token_ids: torch.Tensor,
    selected_lengths: torch.Tensor,
    page_size: int,
    num_valid_tokens: torch.Tensor | None = None,
    clamp_long_indices: bool = True,
    safe_empty: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select directly into physical IDs for a page table in batch-row order.

    Lengths describe both the selection extent and the locally resident KV.
    Long-row selection keeps the selector's existing unordered output contract.
    Empty rows optionally select resident token zero, for attention without LSE
    merging. All outputs are caller-owned, including during graph replay.
    """
    if score.ndim != 2:
        raise ValueError("score must have shape [B, N]")
    batch = score.shape[0]
    if lengths.shape != (batch,):
        raise ValueError("lengths must have shape [B]")
    if primary_page_table.ndim != 2 or primary_page_table.shape[0] != batch:
        raise ValueError("primary_page_table must have shape [B, pages]")
    if primary_page_table.shape[1] <= 0 or page_size <= 0:
        raise ValueError("page_size and the number of page columns must be positive")
    if physical_token_ids.shape != (batch, _TOPK):
        raise ValueError("physical_token_ids must have shape [B, 2048]")
    if selected_lengths.shape != (batch,):
        raise ValueError("selected_lengths must have shape [B]")
    for name, tensor, dtype in (
        ("score", score, torch.float32), ("lengths", lengths, torch.int32),
        ("physical_token_ids", physical_token_ids, torch.int32),
        ("selected_lengths", selected_lengths, torch.int32),
    ):
        if tensor.dtype != dtype:
            raise TypeError(f"{name} must be {dtype}, got {tensor.dtype}")
    if primary_page_table.dtype not in (torch.int32, torch.int64):
        raise TypeError("primary_page_table must be int32 or int64")
    tensors = [score, lengths, primary_page_table, physical_token_ids, selected_lengths]
    if num_valid_tokens is not None:
        if num_valid_tokens.dtype != torch.int32:
            raise TypeError("num_valid_tokens must be int32")
        if num_valid_tokens.numel() != 1:
            raise ValueError("num_valid_tokens must contain one element")
        tensors.append(num_valid_tokens)
    if any(t.device != score.device for t in tensors):
        raise ValueError("all top-k tensors must share the score device")
    if not score.is_cuda:
        raise ValueError("all top-k tensors must be CUDA tensors")
    if not physical_token_ids.is_contiguous() or not selected_lengths.is_contiguous():
        raise ValueError("physical_token_ids and selected_lengths must be contiguous")
    _get_module().fast_topk_2048_transform_out(
        score.contiguous(), lengths.contiguous(), primary_page_table.contiguous(),
        physical_token_ids, selected_lengths, int(page_size),
        num_valid_tokens.contiguous() if num_valid_tokens is not None else None,
        bool(clamp_long_indices), bool(safe_empty),
    )
    return physical_token_ids, selected_lengths


def has_dsa_pdl_helpers() -> bool:
    mod = _get_module()
    return hasattr(mod, "strided_rmsnorm_bf16_pdl") and hasattr(mod, "fuse_q_fp8_head_gates_pdl")


def strided_rmsnorm_bf16_pdl(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    if out is None:
        out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
    _get_module().strided_rmsnorm_bf16_pdl(x, weight, float(eps), out)
    return out


def fuse_q_fp8_head_gates_pdl(
    q_bf16_2d: torch.Tensor,
    wp_bf16_2d: torch.Tensor,
    *,
    gate_scale: float,
    q_fp8_out: torch.Tensor,
    head_gates_out: torch.Tensor,
) -> None:
    _get_module().fuse_q_fp8_head_gates_pdl(
        q_bf16_2d, wp_bf16_2d, float(gate_scale), q_fp8_out, head_gates_out
    )


def _try_get_module():
    try:
        return _get_module()
    except ImportError as exc:
        logger.warning("batchgen_kernels.attention._C_dsa_fast_topk unavailable: %s", exc)
        return None


def has_compute_head_gates_bf16() -> bool:
    mod = _try_get_module()
    return mod is not None and hasattr(mod, "compute_head_gates_bf16")


def compute_head_gates_bf16_cuda(
    hidden_bf16: torch.Tensor,
    weight_fp32: torch.Tensor,
    scale: float,
    out_fp32: torch.Tensor | None = None,
) -> torch.Tensor:
    if out_fp32 is None:
        out_fp32 = torch.empty(
            (hidden_bf16.shape[0], weight_fp32.shape[0]),
            dtype=torch.float32,
            device=hidden_bf16.device,
        )
    _get_module().compute_head_gates_bf16(
        hidden_bf16, weight_fp32.contiguous(), float(scale), out_fp32
    )
    return out_fp32


def has_quant_strided_q_and_weights() -> bool:
    mod = _try_get_module()
    return mod is not None and hasattr(mod, "quant_strided_q_and_weights")


def quant_strided_q_and_weights_cuda(
    q_bf16: torch.Tensor,
    head_gates: torch.Tensor,
    q_fp8_out: torch.Tensor,
    weights_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    _get_module().quant_strided_q_and_weights(
        q_bf16, head_gates, q_fp8_out, weights_out
    )
    return q_fp8_out, weights_out


def has_unpack_meta_wire() -> bool:
    mod = _try_get_module()
    return mod is not None and hasattr(mod, "unpack_meta_wire")


def unpack_meta_wire_cuda(
    meta_wire: torch.Tensor,
    count: int,
    sf_out: torch.Tensor,
    ids_out: torch.Tensor,
    weights_out: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _get_module().unpack_meta_wire(
        meta_wire, int(count), sf_out, ids_out, weights_out
    )
    return sf_out, ids_out, weights_out


def has_prefill_absorb_helpers() -> bool:
    mod = _try_get_module()
    return (
        mod is not None
        and hasattr(mod, "transpose_bf16_thd_to_htd")
        and hasattr(mod, "transpose_bf16_htd_to_thd")
        and hasattr(mod, "pack_q_absorb_rope")
        and hasattr(mod, "transpose_sigmoid_mul_bf16")
    )


def transpose_bf16_thd_to_htd_cuda(
    x_thd: torch.Tensor, out_htd: torch.Tensor
) -> torch.Tensor:
    _get_module().transpose_bf16_thd_to_htd(x_thd, out_htd)
    return out_htd


def transpose_bf16_htd_to_thd_cuda(
    x_htd: torch.Tensor, out_thd: torch.Tensor
) -> torch.Tensor:
    _get_module().transpose_bf16_htd_to_thd(x_htd, out_thd)
    return out_thd


def pack_q_absorb_rope_cuda(
    q_abs_htd: torch.Tensor,
    q_pe_thd: torch.Tensor,
    q_out_thd: torch.Tensor,
) -> torch.Tensor:
    _get_module().pack_q_absorb_rope(q_abs_htd, q_pe_thd, q_out_thd)
    return q_out_thd


def transpose_sigmoid_mul_bf16_cuda(
    x_htd: torch.Tensor,
    gate_2d: torch.Tensor,
    out_2d: torch.Tensor,
) -> torch.Tensor:
    _get_module().transpose_sigmoid_mul_bf16(x_htd, gate_2d, out_2d)
    return out_2d


def has_fused_sigmoid_mul_bf16() -> bool:
    mod = _try_get_module()
    return mod is not None and hasattr(mod, "fused_sigmoid_mul_bf16")


def fused_sigmoid_mul_bf16_cuda(
    x: torch.Tensor,
    gate: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    _get_module().fused_sigmoid_mul_bf16(x, gate, out)
    return out
