"""Generic DSA gathers must tolerate undefined bytes after KV remaps."""

import pytest
import torch

from batchgen.ops.attention.dsa import indexer, sparse_gather


@pytest.mark.parametrize("dtype", [torch.float32, torch.float8_e4m3fn])
def test_invalid_coordinates_and_partial_pages(dtype):
    cache = torch.full((3, 2, 1, 1), float("nan"))
    cache[1, 0] = 7
    cache[2, :, 0, 0] = torch.tensor([8, 9])
    cache = cache.to(dtype)
    table = torch.tensor([[1, 0], [-1, 3], [2, 2], [0, 0]], dtype=torch.int32)
    lengths = torch.tensor([1, 4, 5, 0])
    expected = torch.tensor([
        [7, 0, 0, 0, 0],
        [0, 0, 0, 0, 0],
        [8, 9, 8, 9, 0],
        [0, 0, 0, 0, 0],
    ])
    dense = indexer._gather_all_from_paged_cache(cache, table, lengths, 2, 5)
    assert torch.equal(dense.float()[..., 0, 0], expected)
    positions = torch.arange(-1, 5).expand(4, -1)
    sparse = sparse_gather.sparse_gather_from_paged_kv(
        cache, table, positions, 2, cache_seqlens=lengths,
    ).float()[..., 0, 0]
    assert not sparse[:, 0].count_nonzero()
    assert torch.equal(sparse[:, 1:], expected)


def test_short_topk_row_masks_padding_without_length_argument():
    config = indexer.IndexerConfig(hidden_size=1, index_n_heads=1, index_head_dim=1, index_topk=2)
    module = indexer.LightningIndexer(config)
    cache = torch.tensor([[[[1.0]], [[float("nan")]]], [[[2.0]], [[3.0]]]])
    table = torch.tensor([[0], [1]])
    indices = module.score_and_select(torch.ones(2, 1, 1), cache, table, torch.tensor([1, 2]), 2)
    assert indices[0].tolist() == [0, -1]
    gathered = sparse_gather.sparse_gather_from_paged_kv(cache, table, indices, 2)
    assert gathered[0].flatten().tolist() == [1.0, 0.0]


def test_empty_table_has_no_readable_page():
    cache = torch.full((1, 2, 1, 1), float("nan"))
    table = torch.empty(1, 0, dtype=torch.int32)
    dense = indexer._gather_all_from_paged_cache(cache, table, torch.tensor([0]), 2, 2)
    sparse = sparse_gather.sparse_gather_from_paged_kv(cache, table, torch.tensor([[-1, 0]]), 2)
    assert not dense.count_nonzero()
    assert not sparse.count_nonzero()


def test_fused_wrappers_sanitize_page_and_token_bounds(monkeypatch):
    cache = torch.full((2, 2, 1, 1), float("nan")).to(torch.float8_e4m3fn)
    table = torch.tensor([[1, 2]])
    lengths = torch.tensor([1])
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    def dense(k, pages, lens, size, width):
        assert pages.tolist() == [[1, -1]]
        return torch.tensor([7, float("nan"), 0, 0]).to(k.dtype).view(1, 4, 1, 1)

    def sparse(k, pages, indices, size):
        assert pages.tolist() == [[1, -1]]
        assert indices.tolist() == [[0, 0, 0]]
        return torch.tensor([7, float("nan"), float("nan")]).to(k.dtype).view(1, 3, 1, 1)

    monkeypatch.setattr(indexer, "_fused_indexer_gather", dense)
    monkeypatch.setattr(sparse_gather, "_fused_paged_gather", sparse)
    result = indexer._gather_all_from_paged_cache(cache, table, lengths, 2, 4)
    assert result.float().flatten().tolist() == [7, 0, 0, 0]
    result = sparse_gather.sparse_gather_from_paged_kv(cache, table, torch.tensor([[0, -1, 4]]), 2)
    assert result.float().flatten().tolist() == [7, 0, 0]
