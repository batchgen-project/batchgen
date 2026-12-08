"""CPU-planned FlashInfer MLA decode with natural-log sink statistics."""

from dataclasses import dataclass
import math

import torch

from batchgen.attention.gqa.flashinfer_gqa import _cpu_indices, _paged_kv_metadata, workspace

MODULE_CONTRACT = {
    "purpose": "Plan MLA decode from CPU metadata and run over unchanged paged latent KV views.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.attention.gqa.flashinfer_gqa",),
}


@dataclass
class FlashInferMLAPlan:
    wrapper: object
    signature: tuple
    valid_rows: torch.Tensor


def prepare_mla_decode(page_table, cache_seqlens, *, page_size, num_heads,
                       head_dim_ckv, head_dim_kpe, dtype, device, softmax_scale,
                       previous=None):
    """Plan once at the step boundary; FA2 MLA scheduling needs exact CPU lengths.

    The SM100 CUTLASS backend does not return LSE. The portable FA2 MLA backend
    supports both LSE and strided views of the packed BF16 latent cache.
    """
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    table = _cpu_indices(page_table, "page_table")
    lengths = _cpu_indices(cache_seqlens, "cache_seqlens")
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer MLA planning must precede CUDA graph capture")
    if table.ndim != 2 or lengths.shape != (table.shape[0],):
        raise ValueError("MLA page table and cache lengths must have the same rows")
    if bool((lengths < 0).any()) or bool((lengths > table.shape[1] * page_size).any()):
        raise ValueError("MLA cache lengths exceed the page-table capacity")
    indptr, indices, _ = _paged_kv_metadata(table, lengths, page_size)
    qo = torch.arange(len(lengths) + 1, dtype=torch.int32)
    signature = (len(lengths), num_heads, head_dim_ckv, head_dim_kpe,
                 page_size, dtype, device, softmax_scale)
    if previous is None or previous.signature != signature:
        wrapper = BatchMLAPagedAttentionWrapper(workspace(device), backend="fa2")
        previous = FlashInferMLAPlan(wrapper, signature, (lengths > 0).to(device, non_blocking=True))
    else:
        previous.valid_rows.copy_((lengths > 0).to(device, non_blocking=True))
    previous.wrapper.plan(qo, indptr, indices, lengths.clamp(min=1), num_heads,
                          head_dim_ckv, head_dim_kpe, page_size, causal=True,
                          sm_scale=softmax_scale, q_data_type=dtype, kv_data_type=dtype)
    return previous


def run_mla_decode(query, blocked_k, head_dim_v, softmax_scale, plan):
    """Return [B, 1, H, Dv] output and natural-log [B, H, 1] LSE."""
    if plan is None:
        raise ValueError("Blackwell MLA LSE requires a flashinfer_plan prepared from CPU metadata")
    expected = (query.shape[0], query.shape[2], head_dim_v, query.shape[-1] - head_dim_v,
                blocked_k.shape[1], query.dtype, query.device, softmax_scale)
    if plan.signature != expected or blocked_k.shape[2] != 1 or blocked_k.dtype != query.dtype:
        raise ValueError("FlashInfer MLA plan does not match query or paged KV geometry")
    # Each slice preserves the page stride and aliases the original KV storage.
    out, lse_b2 = plan.wrapper.run(
        query[:, 0, :, :head_dim_v], query[:, 0, :, head_dim_v:],
        blocked_k[:, :, 0, :head_dim_v], blocked_k[:, :, 0, head_dim_v:],
        return_lse=True,
    )
    out = out.masked_fill(~plan.valid_rows[:, None, None], 0).unsqueeze(1)
    lse = (lse_b2.float() * math.log(2.0)).masked_fill(~plan.valid_rows[:, None], -torch.inf)
    return out, lse.unsqueeze(-1)
