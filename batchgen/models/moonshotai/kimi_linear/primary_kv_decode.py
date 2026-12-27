"""Read Kimi-K3.1 packed primary KV through sparse FlashMLA."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F

from .kv_layout import (
    MLA_KV_FP8_TOKEN_BYTES,
    MLA_KV_LORA_RANK,
    _device_sm_major,
    fp8_decode_padded_heads,
)


_TOPK_BLOCK_SIZE = 64

# Cached initialized FlashMLASchedMeta objects keyed by static geometry
# (device_index, batch, seq_len_q, num_heads_q, page_block_size, num_heads_k, topk).
# Valid across all 24 MLA layers and all steps because sparse decode passes
# topk_length=None (invalid slots marked as -1 in `indices`) and ignores
# cache_seqlens. Only entries initialized OUTSIDE CUDA graph capture are
# stored here so graph-pool tensors never escape into process-global state.
_PACKED_SCHED_META_CACHE: Dict[Tuple[int, int, int, int, int, int, int], Tuple[Any, Any]] = {}


def clear_packed_sched_meta_cache() -> None:
    """Reset the cached FlashMLA tile-scheduler metadata (test hook)."""
    _PACKED_SCHED_META_CACHE.clear()


def _is_capturing(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    return bool(torch.cuda.is_current_stream_capturing())


def decode_packed_primary_kv(
    query: torch.Tensor,
    packed_k: torch.Tensor,
    page_table: torch.Tensor,
    physical_indices: torch.Tensor,
    selected_lengths: torch.Tensor,
    softmax_scale: float,
    *,
    return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Attend to physical-token ids over the resident token-major byte records."""
    if packed_k.dtype != torch.uint8 or packed_k.shape[-1] != MLA_KV_FP8_TOKEN_BYTES:
        raise ValueError("FlashMLA FP8 primary KV expects fp8-packed-656 byte records")
    heads = query.shape[-2]
    sm_major = _device_sm_major(query.device)
    padded_heads = fp8_decode_padded_heads(heads, sm_major=sm_major)
    if padded_heads != heads:
        query = F.pad(query, (0, 0, 0, padded_heads - heads))
    elif not query.is_contiguous():
        query = query.contiguous()
    index_padding = -physical_indices.shape[-1] % _TOPK_BLOCK_SIZE
    if index_padding:
        physical_indices = F.pad(physical_indices, (0, index_padding), value=-1)
    indices = physical_indices.unsqueeze(1)

    from flash_mla import flash_mla_with_kvcache, get_mla_metadata

    topk = int(indices.shape[-1])
    capturing = _is_capturing(query.device)
    dev_idx = query.device.index if query.device.type == "cuda" and query.device.index is not None else -1
    cache_key = (
        dev_idx,
        int(query.shape[0]),
        int(query.shape[1]),
        int(padded_heads),
        int(packed_k.shape[1]),
        int(packed_k.shape[2]),
        topk,
    )
    cached = _PACKED_SCHED_META_CACHE.get(cache_key)
    use_cached = (
        cached is not None
        and (not capturing or bool(getattr(cached[0], "have_initialized", False)))
    )
    if use_cached:
        metadata, num_splits = cached
    else:
        metadata, num_splits = get_mla_metadata(
            selected_lengths, padded_heads, packed_k.shape[2],
            num_heads_q=padded_heads, is_fp8_kvcache=True, topk=topk,
        )

    # Legacy V32 returns natural-log LSE in [B,H,Q]. Split-KV partials use
    # log2 internally, but FlashMLA converts the final LSE before returning it.
    out, lse = flash_mla_with_kvcache(
        query, packed_k, page_table, selected_lengths, MLA_KV_LORA_RANK,
        metadata, num_splits, softmax_scale=softmax_scale, causal=False,
        is_fp8_kvcache=True, indices=indices, use_legacy=True, kv_format="V32",
        heads_per_group=0,
    )
    if not capturing and not use_cached and bool(getattr(metadata, "have_initialized", False)):
        _PACKED_SCHED_META_CACHE[cache_key] = (metadata, num_splits)

    if padded_heads != heads:
        out = out[..., :heads, :]
    # On Blackwell (SM100+), FlashMLA V32 already emits exact 0.0 for rows
    # whose indices are all -1 (graph padding / empty shard), while lse is +inf.
    # On Hopper (SM90), empty rows can emit non-finite output and must be masked.
    if sm_major is None or sm_major < 10:
        empty = selected_lengths == 0
        out = out.masked_fill(empty[:, None, None, None], 0)
        if return_lse:
            lse = lse.transpose(1, 2)[..., :heads].masked_fill(empty[:, None, None], -torch.inf)
        else:
            lse = None
    elif return_lse:
        empty = selected_lengths == 0
        lse = lse.transpose(1, 2)[..., :heads].masked_fill(empty[:, None, None], -torch.inf)
    else:
        lse = None
    return out, lse
