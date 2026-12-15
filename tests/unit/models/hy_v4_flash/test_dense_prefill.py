"""Fresh packed attention routing and sequence-aligned tile contracts."""
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import serving_attn as attn


def module(dsa):
    return SimpleNamespace(
        compressed_indexer=object() if dsa else None,
        config=SimpleNamespace(sliding_window=512, index_topk=2048),
        num_heads=2, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128,
        softmax_scale=0.125, post_proj_norm=lambda x: x,
    )


@pytest.mark.parametrize("blackwell,dsa,length,dense,window", [
    (False, False, 512, True, None),
    (False, False, 513, False, None),
    (True, False, 512, True, None),
    (True, False, 2049, True, 512),
    (False, True, 2048, True, None),
    (True, True, 2048, True, None),
    (True, True, 2049, False, None),
])
def test_dense_routing(monkeypatch, blackwell, dsa, length, dense, window):
    monkeypatch.setattr(attn.fi, "is_blackwell", lambda: blackwell)
    plans = []
    monkeypatch.setattr(attn.fi, "prepare_ragged", lambda *a, **kw: plans.append(kw) or kw)
    bounds = [0, length]
    tiles = attn.prepare_dense_tiles(module(dsa), torch.tensor(bounds), length, bounds, torch.empty(1))
    assert (tiles is not None) == dense
    if dense:
        assert tiles[0][-2] == window
    assert [plan["sliding_window"] for plan in plans] == ([window] if dense and blackwell else [])


def test_dsa_index_updated_before_tiled_attention(monkeypatch):
    monkeypatch.setattr(attn, "_DENSE_PREFILL_TILE_TOKENS", 5)
    monkeypatch.setattr(attn.fi, "is_blackwell", lambda: True)
    monkeypatch.setattr(attn.fi, "prepare_ragged", lambda q, k, **kw: q.tolist())
    hidden = torch.arange(24).reshape(12, 2).float()
    ids = torch.arange(12)
    kv = torch.zeros(12, 576)
    monkeypatch.setattr(attn, "project_mla_2d", lambda *a: (hidden, hidden, hidden, kv))
    events = []

    def dense(m, x, nope, rope, new_kv, cu, longest, *, sliding_window, flashinfer_plan):
        assert cu.tolist() == flashinfer_plan and sliding_window is None
        events.append((cu.tolist(), longest))
        return x + 1

    monkeypatch.setattr(attn, "prefill_dense_varlen_mla", dense)
    out = attn.attention(
        module(True), hidden, ids, ids, None, ids, kv.clone().view(1, 12, 576),
        decode=False, rotary_pair=(None, None), index_rows=lambda *a: events.append("index"),
        dense_cu_seqlens=torch.tensor([0, 2, 5, 11, 12]), max_fresh_length=6,
    )
    assert events == ["index", ([0, 2, 5], 3), ([0, 6], 6), ([0, 1], 1)]
    torch.testing.assert_close(out, hidden + 1)
