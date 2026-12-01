"""Generate the frozen HY4 BF16 scorer vectors on CPU.

Sources from the vLLM 0.34.0 sdist (sha256 and transcribed lines):
  vllm/models/hy_v4/nvidia/attention.py:183-226, 381-392
    c803ecdcb2fbfb44bd60306acf812dcc25c64fbeeac8755906e748439855ca05
  vllm/model_executor/models/deepseek_v2.py:841-854 (parallel scale path)
    e861e7c56e526474f847d2afbfb5b2dc93cf5f8399998d1215ebf0f8bc8c8737
  tests/kernels/attention/test_deepgemm_attention.py:79-103, 160-166
    1c30c6acebcb5af42029f45cf58677755ecfd151a3e16846ab08302669e32e30
  tests/kernels/attention/test_fused_mqa_topk.py:87-115, 495-517
    c5a763b3e00c6e87fa116117ee2476aab63f728cfaff4ba56f3b69545e6fca82

Transcribe the reference FP32 arithmetic using BF16 projection outputs,
without FP8 quantization scales. Python sorting supplies an explicit CPU tie
policy (ascending context index). The CUDA kernels permit any boundary tie.
The vectors use the serving convention of -1 for unused top-k slots. The
Transformers 5.24.1 comparison is in verify_indexer_transformers.py.
"""

import json
import random
from pathlib import Path

import torch


HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
ROPE_THETA = 10_000_000.0


def projected_inputs(case):
    """Expand frozen lane values into projected BF16 tensors before RoPE."""
    lanes = case["lanes"]
    queries = len(case["query_positions"])
    keys = sum(count for count, _ in case["k_runs"])
    q = torch.zeros((queries, HEADS, HEAD_DIM), dtype=torch.bfloat16)
    k = torch.zeros((keys, HEAD_DIM), dtype=torch.bfloat16)
    q[..., lanes] = torch.tensor(case["q"], dtype=torch.bfloat16)
    offset = 0
    for count, values in case["k_runs"]:
        k[offset:offset + count, lanes] = torch.tensor(values, dtype=torch.bfloat16)
        offset += count
    heads = torch.tensor(case["head_logits"], dtype=torch.bfloat16)
    key_positions = torch.arange(case["key_position_start"], case["key_position_start"] + keys)
    query_positions = torch.tensor(case["query_positions"])
    return q, k, heads, query_positions, key_positions


def reference_rope(x, positions):
    inv_freq = ROPE_THETA ** (-torch.arange(0, ROPE_DIM, 2, dtype=torch.float32) / ROPE_DIM)
    phase = (positions[:, None] * inv_freq).view(
        len(positions), *([1] * (x.ndim - 2)), ROPE_DIM // 2,
    )
    tail = x[..., -ROPE_DIM:].float().unflatten(-1, (-1, 2))
    real, imag = tail.unbind(dim=-1)
    rotated = torch.stack((
        real * phase.cos() - imag * phase.sin(),
        imag * phase.cos() + real * phase.sin(),
    ), dim=-1).flatten(-2)
    return torch.cat((x[..., :-ROPE_DIM], rotated.to(x.dtype)), dim=-1)


def reference_scores(case):
    q, k, heads, query_positions, key_positions = projected_inputs(case)
    q = reference_rope(q, query_positions).float()
    k = reference_rope(k, key_positions).float()
    weights = heads.float() * HEAD_DIM**-0.5 * HEADS**-0.5
    cols = torch.arange(len(k))[None, :]
    starts = torch.tensor(case["starts"])[:, None]
    ends = torch.tensor(case["ends"])[:, None]
    mask = (cols >= starts) & (cols < ends)
    mask &= key_positions[None, :] <= query_positions[:, None]
    for mask_row, invalid in zip(mask, case["invalid_keys"], strict=True):
        mask_row[invalid] = False
    score = torch.einsum("mhd,nd->hmn", q, k)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    return logits.masked_fill(~mask, float("-inf")), mask


def reference_topk(case):
    logits, mask = reference_scores(case)
    topk = case["topk"]
    rows = []
    for row, valid in zip(logits.tolist(), mask.tolist(), strict=True):
        ranked = sorted((i for i, keep in enumerate(valid) if keep), key=lambda i: (-row[i], i))
        chosen = ranked[:topk]
        rows.append(chosen + [-1] * (topk - len(chosen)))
    return rows


def oracle_cases():
    two_head_q = [[1, 0], [0, 1]] + [[0, 0]] * (HEADS - 2)
    signed_gates = [2, -3] + [0] * (HEADS - 2)
    yield {
        "name": "ties_offsets_masks",
        "topk": 4,
        "query_positions": [24, 23, 23, 25],
        "key_position_start": 19,
        "starts": [1, 2, 3, 0],
        "ends": [8, 5, 5, 8],
        "invalid_keys": [[], [2, 4], [3, 4], [0, 2, 4, 5]],
        "lanes": [0, 1],
        "q": [two_head_q] * 4,
        "k_runs": [[1, [9, 0]], [1, [4, 0]], [4, [3, 0]], [1, [6, 2]], [1, [10, 0]]],
        "head_logits": [signed_gates] * 4,
    }
    rng = random.Random(411)
    lanes = [0, 11, 64, 65, 94, 95]

    def values(count):
        return [rng.randint(-12, 12) / 4 for _ in range(count)]

    yield {
        "name": "random_non_tied",
        "topk": 5,
        "query_positions": [12, 14, 17],
        "key_position_start": 6,
        "starts": [2, 1, 3],
        "ends": [12, 12, 12],
        "invalid_keys": [[], [2], [6, 8]],
        "lanes": lanes,
        "q": [[values(len(lanes)) for _ in range(HEADS)] for _ in range(3)],
        "k_runs": [[1, values(len(lanes))] for _ in range(12)],
        "head_logits": [values(HEADS) for _ in range(3)],
    }
    yield {
        "name": "released_cap",
        "topk": 2048,
        "query_positions": [2101],
        "key_position_start": 51,
        "starts": [0],
        "ends": [2051],
        "invalid_keys": [[]],
        "lanes": [0],
        "q": [[[1]] + [[0]] * (HEADS - 1)],
        "k_runs": [[2047, [3]], [3, [2]], [1, [1]]],
        "head_logits": [[1] + [0] * (HEADS - 1)],
    }


def main():
    torch.set_num_threads(1)
    cases = list(oracle_cases())
    for case in cases:
        case["expected_indices"] = reference_topk(case)
        if case["name"] == "random_non_tied":
            scores, mask = reference_scores(case)
            for row, keep in zip(scores, mask, strict=True):
                assert row[keep].unique().numel() == row[keep].numel()
    # Keep JSON diffable by case and field while leaving long arrays compact.
    path = Path(__file__).with_name("vectors.json")
    path.write_text(
        "[\n" + ",\n".join(
            "  {\n" + ",\n".join(
                f"    {json.dumps(key)}: {json.dumps(value)}" for key, value in case.items()
            ) + "\n  }" for case in cases
        ) + "\n]\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
