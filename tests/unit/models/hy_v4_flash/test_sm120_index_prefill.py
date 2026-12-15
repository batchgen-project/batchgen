"""CPU checks for SM120 sequence-local compressed-index scoring."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from batchgen.models.hy.hy_v4_flash import serving_compressed_indexer as index


def test_sm120_tiles_reuse_sequence_pool_and_projections(monkeypatch):
    # The first sequence offsets the packed group addresses for the second.
    plan = index.PackedIndexPlan([0, 1], [0, 2048], [4, 7], [[0], list(range(1, 10))], "cpu")
    pool = index.CompressedPool(10, 2, "cpu")
    monkeypatch.setattr(index, "_is_sm120", lambda device: True)
    monkeypatch.setattr(index, "SM120_SCORE_QUERY_ROWS", 3)
    monkeypatch.setattr(index, "update_pool", Mock())
    pack = Mock(wraps=index._pack_sm120_pool)
    monkeypatch.setattr(index, "_pack_sm120_pool", pack)
    transform = Mock(side_effect=lambda q, pos, rope: (q.to(torch.float8_e4m3fn), q[..., :1]))
    monkeypatch.setattr(index, "transform", transform)
    indexer = SimpleNamespace(
        query_projection=Mock(side_effect=lambda x: x.new_ones((len(x), 16 * 128))),
        head_weight_projection=Mock(side_effect=lambda x: x.new_ones((len(x), 16))),
        rope=None,
    )
    calls = []

    def coarse(q, weights, cu_q, groups, table, cache, max_pools):
        assert cu_q.tolist() == [0, len(q)]
        assert q.shape == (len(groups), 16, 128)
        assert weights.shape == (len(groups), 16)
        calls.append((cu_q, groups.tolist(), table, cache))
        return torch.arange(max_pools).float().expand(len(q), -1)

    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.sm120_compressed_indexer",
        SimpleNamespace(sm120_compressed_indexer_coarse_logits=coarse),
    )
    hidden = torch.ones(11, 32)
    rows = plan.bind(pool)(indexer, hidden, hidden)
    index.update_pool.assert_called_once()
    for op in (pack, transform, indexer.query_projection, indexer.head_weight_projection):
        op.assert_called_once()
    assert [call[1] for call in calls] == [[512, 512, 512], [512, 513, 513], [513]]
    assert calls[0][0] is calls[1][0]
    assert all(table is calls[0][2] and cache is calls[0][3] for _, _, table, cache in calls)
    assert torch.equal(rows[3, :4], torch.arange(4))
    assert (rows[3, 4:] == -1).all()
    assert torch.equal(rows[7], torch.arange(4, 2052))
    assert torch.equal(rows[-1, :-1], torch.arange(8, 2055))
    assert rows[-1, -1] == -1
