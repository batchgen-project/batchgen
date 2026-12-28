"""Sparse KV gather from paged cache.

Given top-K token indices from the Lightning Indexer, gathers the
corresponding MLA KV entries from the paged GPU cache.
"""

from __future__ import annotations

import torch

try:
	from batchgen_kernels.attention.dsa import fused_paged_gather as _fused_paged_gather
except (ImportError, Exception):
	_fused_paged_gather = None


def sparse_gather_from_paged_kv(
	blocked_k: torch.Tensor,
	block_table: torch.Tensor,
	token_indices: torch.Tensor,
	page_size: int,
	*,
	cache_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
	"""Gather KV entries at specific token positions from paged cache.

	Converts token positions to (page_index, offset) pairs, uses the block
	table to map logical pages to physical pages, then gathers from the
	blocked cache tensor.

	Args:
		blocked_k: [num_pages, page_size, num_k_heads, k_head_dim]
			The full paged KV cache.
		block_table: [batch, max_num_pages_per_seq]
			Maps (batch, logical_page) → physical_page_index.
		token_indices: [batch, topk]
			Absolute token positions to gather (from indexer top-K).
		page_size: Number of tokens per page.
		cache_seqlens: Optional [batch] row lengths. Without lengths the
			caller must mark short-row padding with -1.

	Returns:
		gathered_kv: [batch, topk, num_k_heads, k_head_dim]
			KV entries at the requested positions.
	"""
	if not blocked_k.shape[0] or not block_table.shape[1]:
		return blocked_k.new_zeros((*token_indices.shape, *blocked_k.shape[2:]))

	# The fused kernel expects nonnegative offsets. Redirect padding
	# before dispatch and overwrite it even if the redirected value is NaN.
	if _fused_paged_gather is not None and blocked_k.is_cuda and cache_seqlens is None:
		invalid = (token_indices < 0) | (token_indices >= block_table.shape[1] * page_size)
		result = _fused_paged_gather(
			blocked_k, block_table.masked_fill(block_table >= blocked_k.shape[0], -1),
			token_indices.masked_fill(invalid, 0), page_size,
		)
		_indexable_view(result).masked_fill_(invalid[..., None, None], 0)
		return result

	return _gather_valid_tokens(blocked_k, block_table, token_indices, page_size, cache_seqlens)


def _indexable_view(cache: torch.Tensor) -> torch.Tensor:
	"""Index FP8 as bytes where torch lacks FP8 indexing or masked_fill."""
	return cache.view(torch.uint8) if cache.dtype == torch.float8_e4m3fn else cache


def _gather_valid_tokens(blocked_k, block_table, positions, page_size, cache_seqlens):
	"""Shared torch fallback for dense indexer and sparse MLA gathers."""
	num_pages = blocked_k.shape[0]
	max_pages = block_table.shape[1]
	if not num_pages or not max_pages:
		return blocked_k.new_zeros((*positions.shape, *blocked_k.shape[2:]))

	valid = (positions >= 0) & (positions < max_pages * page_size)
	if cache_seqlens is not None:
		valid &= positions < cache_seqlens[:, None]
	logical = positions.masked_fill(~valid, 0).long() // page_size
	pages = torch.gather(block_table, 1, logical)
	valid &= (pages >= 0) & (pages < num_pages)

	# Filter both coordinates before indexing. Page 0 itself can contain
	# stale NaNs, so explicitly overwrite invalid entries after the load.
	pages = pages.masked_fill(~valid, 0).long()
	offsets = positions.masked_fill(~valid, 0).long() % page_size
	values = _indexable_view(blocked_k)[pages, offsets]
	values.masked_fill_(~valid[..., None, None], 0)
	return values.view(blocked_k.dtype)
