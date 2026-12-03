import json
from pathlib import Path

import pytest
import torch

from batchgen.models.hy.hy_v4.model import (
    HyV4RotaryEmbedding,
    apply_rope_interleaved,
    indexer_scores,
)

from .fixtures.indexer.gen_indexer_oracle import projected_inputs


@pytest.fixture(scope="module")
def oracle_cases():
    path = Path(__file__).with_name("fixtures") / "indexer" / "vectors.json"
    return {case["name"]: case for case in json.loads(path.read_text(encoding="utf-8"))}


def _score_case(case):
    q, k, head_logits, query_positions, key_positions = projected_inputs(case)
    rope = HyV4RotaryEmbedding(64, 4096)
    cos, sin = rope(query_positions)
    q[..., 64:] = apply_rope_interleaved(q[..., 64:], cos[:, None], sin[:, None])
    cos, sin = rope(key_positions)
    k[:, 64:] = apply_rope_interleaved(k[:, 64:], cos, sin)
    valid = torch.zeros((len(q), len(k)), dtype=torch.bool)
    for row, (start, end, invalid) in enumerate(zip(
        case["starts"], case["ends"], case["invalid_keys"], strict=True,
    )):
        valid[row, start:end] = key_positions[start:end] <= query_positions[row]
        valid[row, invalid] = False
    weights = head_logits.float() * (128**-0.5 * 32**-0.5)
    return indexer_scores(q, k, weights, valid_keys=valid, topk=case["topk"])


def test_indexer_matches_frozen_cpu_oracle(oracle_cases):
    n_compared = 0
    for case in oracle_cases.values():
        actual = _score_case(case)
        expected = torch.tensor(case["expected_indices"], dtype=torch.int32)
        torch.testing.assert_close(actual, expected, msg=case["name"])
        n_compared += actual.numel()
    assert n_compared > 0
    assert n_compared == 2079


def test_indexer_boundary_ties_padding_and_empty_rows(oracle_cases):
    actual = _score_case(oracle_cases["ties_offsets_masks"])
    assert actual.dtype == torch.int32
    assert actual.tolist() == [
        [1, 2, 3, 4],     # four keys tie for three remaining slots
        [3, -1, -1, -1],  # two in-range keys explicitly masked
        [-1, -1, -1, -1],
        [1, 3, 6, -1],   # padding and future keys excluded
    ]
    cap = _score_case(oracle_cases["released_cap"])
    assert cap.shape == (1, 2048)
    assert cap[0, -3:].tolist() == [2045, 2046, 2047]
