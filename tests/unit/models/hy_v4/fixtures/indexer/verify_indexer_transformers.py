"""Adjudicate the frozen HY-V4 indexer cases with Transformers 5.24.1 on CPU.

2026-12-01 (Europe/London). The library's HYV4Indexer.forward is the verdict
source for scoring and top-k. The archived vLLM transcription is the
comparison baseline. From the BatchGen worktree, run:

    set -o pipefail
    PYTHONPATH=/Users/andrew/.workspace-memory/venvs/tf5241-overlay /Users/andrew/.workspace-memory/venvs/batchgen-cpu311/bin/python tests/unit/models/hy_v4/fixtures/indexer/verify_indexer_transformers.py 2>&1 | tee .b3g-out/verify_indexer_transformers.log

The frozen BF16 projections feed the library at the pre-RoPE boundary,
including post-norm K. The fixture stores adjacent rotary pairs, so rearrange
the same coordinates into Transformers' split-half layout. An indexer cache
adapter supplies the frozen key history with library RoPE at the key positions.
The library rotates Q at the query positions and runs both FP32 matmuls, ReLU,
masking and top-k. No projections are regenerated from seeds.

The imports below and the version check in main require the 5.24.1 overlay.
"""

import json
import math
from itertools import groupby
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from transformers.models.hy_v4.modeling_hy_v4 import (
    HYV4Config,
    HYV4Indexer,
    HYV4RotaryEmbedding,
    apply_rotary_pos_emb,
)

from gen_indexer_oracle import projected_inputs, reference_scores


def split_half_layout(x, rope_dim):
    prefix, tail = x.split([x.shape[-1] - rope_dim, rope_dim], dim=-1)
    return torch.cat((prefix, tail[..., ::2], tail[..., 1::2]), dim=-1)


class FrozenKeyHistory:
    def __init__(self, keys, current_rows):
        self.keys = keys
        self.current_rows = current_rows

    def update_indexer(self, current_keys, layer_idx):
        assert layer_idx == 0
        torch.testing.assert_close(
            current_keys, self.keys[:, self.current_rows], rtol=0, atol=0,
        )
        return self.keys


def run_indexer(indexer, rope, frozen, mask):
    q, k, gates, query_positions, key_positions = frozen
    rope_dim = indexer.qk_rope_head_dim
    q = split_half_layout(q, rope_dim)
    k = split_half_layout(k, rope_dim)
    current_rows = query_positions - key_positions[0]
    assert torch.equal(key_positions[current_rows], query_positions)

    hidden = q.new_zeros((1, len(q), indexer.hidden_size))
    q_resid = q.new_zeros((1, len(q), indexer.q_lora_rank))
    query_tables = rope(hidden.float(), query_positions.unsqueeze(0))
    key_tables = rope(hidden.float(), key_positions.unsqueeze(0))
    key_tail = k[None, :, None, -rope_dim:]
    _, key_rotated = apply_rotary_pos_emb(
        key_tail, key_tail, *(table.bfloat16() for table in key_tables), unsqueeze_dim=2,
    )
    keys = torch.cat((k[None, :, :-rope_dim], key_rotated.squeeze(2)), dim=-1)

    captured_scores = []
    original_topk = torch.Tensor.topk

    def capture_topk(scores, *args, **kwargs):
        captured_scores.append(scores.detach().clone())
        return original_topk(scores, *args, **kwargs)

    # The fixture K is the projected, normalized BF16 value just before RoPE.
    with (
        patch.object(indexer.wq_b, "forward", return_value=q.flatten(1).unsqueeze(0)),
        patch.object(indexer.wk, "forward", return_value=k[current_rows].unsqueeze(0)),
        patch.object(indexer.k_norm, "forward", side_effect=lambda x: x),
        patch.object(indexer.weights_proj, "forward", return_value=gates.unsqueeze(0)),
        patch.object(torch.Tensor, "topk", new=capture_topk),
    ):
        indices = indexer(
            hidden,
            q_resid,
            tuple(table.bfloat16() for table in query_tables),
            mask.unsqueeze(0),
            query_positions.unsqueeze(0),
            cache=FrozenKeyHistory(keys, current_rows),
        )
    assert indices.dtype == torch.int32
    (scores,) = captured_scores
    assert scores.dtype == torch.float32
    return scores.squeeze(0), indices.squeeze(0)


def score_ranking(indices, scores):
    """Compare rank groups in top-k order, allowing permutations within exact ties."""
    return [sorted(group) for _, group in groupby(indices, key=scores.__getitem__)]


def score_rows(scores):
    return [
        [value if math.isfinite(value) else str(value) for value in row]
        for row in scores.tolist()
    ]


def compare_case(indexer, rope, case):
    expected_scores, valid = reference_scores(case)
    indexer.index_topk = case["topk"]
    actual_scores, actual_indices = run_indexer(
        indexer, rope, projected_inputs(case), valid,
    )
    expected_rows = case["expected_indices"]
    actual_rows = actual_indices.tolist()
    row_checks = []
    selected = torch.zeros_like(valid)
    for row, (expected, actual, fixture_score_row, tf_score_row, mask_row) in enumerate(zip(
        expected_rows, actual_rows, expected_scores.tolist(), actual_scores.tolist(),
        valid.tolist(), strict=True,
    )):
        expected_keys = [key for key in expected if key != -1]
        actual_keys = [key for key in actual if math.isfinite(tf_score_row[key])]
        extras = sorted(set(actual) - set(expected_keys))
        selected[row, expected_keys] = True
        row_checks.append({
            "query_row": row,
            "valid_set_equal": set(expected_keys) == set(actual_keys),
            "ranking_identical": (
                score_ranking(expected_keys, fixture_score_row)
                == score_ranking(actual_keys, tf_score_row)
            ),
            "transformers_extras": extras,
            "extras_all_masked": all(not mask_row[key] and tf_score_row[key] == -math.inf
                                     for key in extras),
        })

    valid_set_equal = all(row["valid_set_equal"] for row in row_checks)
    ranking_identical = all(row["ranking_identical"] for row in row_checks)
    extras_all_masked = all(row["extras_all_masked"] for row in row_checks)
    finite = expected_scores.isfinite()
    expected_valid = expected_scores[selected].double()
    abs_error = (actual_scores[selected].double() - expected_valid).abs()
    rel_error = torch.where(abs_error == 0, 0, abs_error / expected_valid.abs())
    all_finite_scores = expected_scores[finite].double()
    all_finite_errors = (actual_scores[finite].double() - all_finite_scores).abs()
    max_valid_abs_score = all_finite_scores.abs().max().item() if all_finite_scores.numel() else 0.0
    atol = 4 * 2**-8 * max_valid_abs_score
    max_abs_error = all_finite_errors.max().item() if all_finite_errors.numel() else 0.0
    max_rel_error = rel_error.max().item() if rel_error.numel() else 0.0
    selected_scores_close = bool((abs_error <= atol).all())
    # Ruling B also requires the full finite-score error and ranking in the random case.
    random_requirements_met = case["name"] != "random_non_tied" or (
        max_abs_error <= atol and ranking_identical
    )
    agreed = valid_set_equal and selected_scores_close and extras_all_masked and random_requirements_met
    print(
        f"{case['name']} | {valid_set_equal} | {max_abs_error:.17g} "
        f"| {max_valid_abs_score:.17g} | {atol:.17g} | {ranking_identical} "
        f"| {extras_all_masked} | {'AGREE-under-contract' if agreed else 'DISAGREEMENT'}"
    )
    if not agreed:
        detail = {
            "case": case["name"],
            "vectors.json_indices": expected_rows,
            "transformers_indices": actual_rows,
            "row_checks": row_checks,
            "selected_scores_close": selected_scores_close,
            "random_requirements_met": random_requirements_met,
            "scores_transcribed_from_frozen_inputs": score_rows(expected_scores),
            "transformers_scores": score_rows(actual_scores),
        }
        print("DISAGREEMENT " + json.dumps(detail))
    return agreed, max_rel_error


def main():
    if transformers.__version__ != "5.24.1":
        raise RuntimeError(f"Expected Transformers 5.24.1, got {transformers.__version__}")
    torch.set_num_threads(1)
    config = HYV4Config(
        hidden_size=6144,
        num_hidden_layers=78,
        q_lora_rank=2048,
        index_n_heads=32,
        index_head_dim=128,
        index_topk=2048,
        qk_rope_head_dim=64,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000_000.0},
    )
    assert config.indexer_types.count("full") == 21
    with torch.device("meta"):
        indexer = HYV4Indexer(config, layer_idx=0).eval()
    rope = HYV4RotaryEmbedding(config).eval()
    cases = json.loads(Path(__file__).with_name("vectors.json").read_text(encoding="utf-8"))
    print(f"Transformers {transformers.__version__} ({transformers.__file__}); torch {torch.__version__}; CPU")
    print("BF16 projected inputs, FP32 accumulation, no FP8 or quantization scales")
    print("atol_case = 4 * 2^-8 * max(abs(finite fixture score))")
    print("max_abs_valid_score_err covers all finite fixture scores, including unselected keys")
    print("case | valid_set_equal | max_abs_valid_score_err | max_valid_abs_score | atol "
          "| ranking_identical | extras_all_masked | verdict")
    results = [compare_case(indexer, rope, case) for case in cases]
    print("Relative error on selected scores (information only, denominator = abs(fixture score))")
    for case, (_, max_rel_error) in zip(cases, results, strict=True):
        print(f"  {case['name']}: {max_rel_error:.10g}")
    if not all(agreed for agreed, _ in results):
        print("DISAGREEMENT — STOP")
        return 1
    print("ALL CASES AGREE-under-contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
