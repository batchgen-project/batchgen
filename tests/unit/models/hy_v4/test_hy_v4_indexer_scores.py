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


def test_quantize_index_q_and_fold_gates_preserves_order_across_dynamic_range():
    from batchgen.models.hy.hy_v4.serving_indexer import quantize_index_q_and_fold_gates

    torch.manual_seed(7)
    bsz, n_heads, head_dim, seq_k = 2, 32, 128, 64
    q = torch.randn(bsz, n_heads, head_dim, dtype=torch.bfloat16)
    # Mix extreme small (1e-3) and large (1e3 > FP8_MAX=448) heads so unit-scale
    # clamping would underflow or saturate while dynamic per-head scaling stays exact.
    q[:, :16, :] *= 1e-3
    q[:, 16:, :] *= 1e3
    k = torch.randn(seq_k, head_dim, dtype=torch.bfloat16)
    gates = torch.rand(bsz, n_heads, dtype=torch.float32) + 0.1

    q_fp8, folded_gates = quantize_index_q_and_fold_gates(q, gates)
    k_amax = k.abs().float().amax(dim=-1, keepdim=True).clamp(1e-4)
    k_scales = (k_amax / 448.0).squeeze(-1)
    k_fp8 = (k * (1.0 / (k_amax / 448.0))).to(torch.float8_e4m3fn)

    # Exact FP32 reference: sum_h gate_h * ReLU(q_h . k_j)
    ref_scores = torch.einsum("bhd,kd->bhk", q.float(), k.float()).relu()
    ref_total = (ref_scores * gates.unsqueeze(-1)).sum(dim=1)

    # Quantized FP8 MQA score with folded Q scales: sum_h (gate_h * s_q) * ReLU(q_fp8 . k_fp8) * s_k
    q_deq_scores = torch.einsum("bhd,kd->bhk", q_fp8.float(), k_fp8.float()).relu()
    quant_total = (q_deq_scores * folded_gates.unsqueeze(-1)).sum(dim=1) * k_scales.unsqueeze(0)

    assert q_fp8.dtype == torch.float8_e4m3fn
    assert folded_gates.dtype == torch.float32
    rel_err = (quant_total - ref_total).abs().max() / ref_total.abs().max().clamp(min=1e-6)
    assert rel_err < 0.08, f"dynamic FP8 Q+gate folding relative error too large: {rel_err}"
    ref_top16 = set(torch.topk(ref_total[0], 16).indices.tolist())
    quant_top16 = set(torch.topk(quant_total[0], 16).indices.tolist())
    assert len(ref_top16 & quant_top16) >= 14


def test_hy4_hc_post_cpu_fallback_respects_num_valid_tokens_and_rejects_out_of_place():
    from batchgen.models.hy.hy_v4.model import hy4_hc_post

    torch.manual_seed(11)
    x = torch.randn(4, 16, dtype=torch.float32)
    res = torch.randn(4, 4, 16, dtype=torch.float32)
    post = torch.randn(4, 4, dtype=torch.float32)
    orig_head = res[:2].clone()
    orig_tail = res[2:].clone()
    nv = torch.tensor([2], dtype=torch.int32)

    out = hy4_hc_post(x, res, post, inplace=True, num_valid_tokens=nv)
    assert out is res
    torch.testing.assert_close(res[2:], orig_tail)
    expected_head = post[:2].unsqueeze(-1) * x[:2].unsqueeze(-2) + orig_head
    torch.testing.assert_close(res[:2], expected_head)

    with pytest.raises(ValueError, match="inplace=True"):
        hy4_hc_post(x, res.clone(), post, inplace=False, num_valid_tokens=nv)
