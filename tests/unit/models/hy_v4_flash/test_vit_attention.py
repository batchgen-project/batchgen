"""Serving rotary tables and index keys spanning a multimodal chunk boundary."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import serving_compressed_indexer as index
from batchgen.models.hy.hy_v4_flash.layers import HyV4RotaryEmbedding
from batchgen.models.hy.hy_v4_flash.processor import (
    THETA, compute_mrope_positions, mrope_cos_sin,
)


@pytest.mark.parametrize("kind", THETA)
@pytest.mark.parametrize("images", [0, 1, 2])
def test_rotary_prefill_decode(kind, images):
    prompt = [9, 7, 1] + ([120118] + [120120] * 6 + [120119]) * images
    grids = [(1, 4, 4)] * images
    xyz, delta = compute_mrope_positions(prompt, grids)
    full, _ = compute_mrope_positions(prompt + [99], grids)
    assert (delta == 0) == (images == 0)
    rope = HyV4RotaryEmbedding(64, 4096, THETA[kind])
    kv = torch.arange(len(prompt))
    tables = rope(xyz)
    for actual, ref in zip(tables, mrope_cos_sin(xyz, kind)):
        assert torch.equal(actual, ref)
    if not images:
        for actual, ref in zip(tables, rope(kv)):
            assert torch.equal(actual, ref)
    for actual, ref in zip(rope(kv[-1:] + 1 + delta), mrope_cos_sin(full, kind)):
        assert torch.equal(actual, ref[-1:])


def test_group_start_in_image_survives_split_and_decode(monkeypatch):
    prompt = [9, 7, 1, 120118] + [120120] * 6 + [120119]
    xyz, delta = compute_mrope_positions(prompt, [(1, 4, 4)])
    pool = index.CompressedPool(1, 1, "cpu")
    indexer = SimpleNamespace(
        token_key_projection=lambda x: x,
        token_key_norm=lambda x: x,
        pool=lambda members: members.mean(1).bfloat16(),
        rope=HyV4RotaryEmbedding(64, 4096, 1e7),
    )
    rotate = Mock(wraps=index.transform)
    monkeypatch.setattr(index, "transform", rotate)
    for start, stop in ((0, 5), (5, 11)):
        plan = index.PackedIndexPlan([0], [start], [stop-start], [[0]], "cpu")
        rows = plan.bind(pool, rope_positions=xyz[:, start:stop])(
            indexer, torch.ones(stop-start, 128), None)
        assert torch.equal(rows[-1, :stop], torch.arange(stop))
        assert torch.equal(rotate.call_args.args[1], xyz[:, start//4*4:stop//4*4:4])

    # Mirror the kernel's physical position stores, including the padded row mask.
    write = MagicMock()

    def store(data, tail, raw, keys, scales, positions, slots, states, *args):
        for row, p in enumerate(positions.tolist()):
            if slots[row] >= 0:
                tail[0, states[row], p % 4, :128] = raw[row]
                tail[0, states[row], p % 4, 128:] = p

    write.__getitem__.return_value.side_effect = store
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.hy4_flash",
                        SimpleNamespace(index_decode_write_kernel=write))
    slots = torch.tensor([0, -1], dtype=torch.int32)
    table = torch.zeros((2, 1), dtype=torch.int32)
    for p in range(11, 16):
        kv = torch.tensor([p, -1], dtype=torch.int32)
        dense, scorer = index.prepare_decode_index("dense", kv, slots, table)
        rows = pool.bind_decode(kv, slots, table, slots, dense, scorer,
                                rope_positions=kv + delta)(indexer, torch.ones(2, 128), None)
        assert torch.equal(rows[0, :p+1], torch.arange(p+1))
        assert (rows[1] == -1).all()
        assert (pool.tail.device[0, 0, p % 4, 128:] == p + delta).all()
        if p == 11:
            assert torch.equal(rotate.call_args.args[1][:, 0], xyz[:, 8])
        if p == 15:
            assert (rotate.call_args.args[1][:, 0] == 12 + delta).all()
