"""CPU unit tests for HY4 whole-model decode CUDA graph helpers and lifecycle."""

from __future__ import annotations

import pytest
import torch

from batchgen.models.hy.hy_v4.decode_cuda_graph import (
    DEFAULT_HY4_TP1_BUCKETS,
    DEFAULT_HY4_TP8_BUCKETS,
    HyV4DecodeStepGraph,
    _build_bucket_row_maps,
)
from batchgen.models.hy.hy_v4.model import project_lm_head


def test_bucket_row_maps_roundtrip_tp8():
    for bucket in DEFAULT_HY4_TP8_BUCKETS:
        maps = _build_bucket_row_maps(bucket, 8, torch.device("cpu"))
        assert maps.local_bucket == bucket // 8
        for valid_rows in range(bucket + 1):
            x = torch.arange(1, bucket + 1, dtype=torch.float32).unsqueeze(-1)
            padded = (
                x.index_select(0, maps.padded_indices[valid_rows])
                * maps.padded_valid[valid_rows].float().unsqueeze(-1)
            )
            back = (
                padded.index_select(0, maps.original_indices[valid_rows])
                * maps.original_valid[valid_rows].float().unsqueeze(-1)
            )
            assert torch.equal(back[:valid_rows], x[:valid_rows])
            assert torch.all(back[valid_rows:] == 0)


def test_bucket_row_maps_rejects_indivisible_tp():
    with pytest.raises(ValueError, match="divisible by tp_size"):
        _build_bucket_row_maps(10, 8, torch.device("cpu"))


def test_default_buckets_match_tp_geometry():
    assert all(b % 8 == 0 for b in DEFAULT_HY4_TP8_BUCKETS)
    assert DEFAULT_HY4_TP8_BUCKETS[-1] == 128
    assert DEFAULT_HY4_TP1_BUCKETS[0] == 1


def test_decode_step_graph_rejects_indivisible_buckets():
    class _Cfg:
        hidden_size = 64
        num_hidden_layers = 2
        index_topk = 16
        index_n_heads = 4
        index_head_dim = 16
        kv_lora_rank = 32
        qk_rope_head_dim = 8
        indexer_types = ("full", "shared")

    with pytest.raises(ValueError, match="must be divisible by tp_size"):
        HyV4DecodeStepGraph(
            model=torch.nn.Module(),
            model_config=_Cfg(),
            device=torch.device("cpu"),
            rank=0,
            world_size=8,
            tp_size=8,
            tp_rank=0,
            tp_group=None,
            max_context_length=1024,
            shared_expert_weights={},
            buckets=(4, 8),
        )


def test_project_lm_head_preserves_fp32_contract():
    lm_head = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    hidden = torch.randn(3, 16, dtype=torch.bfloat16)
    out_fp32 = project_lm_head(lm_head, hidden, enable_fp32=True)
    expected = torch.mm(hidden.float(), lm_head.weight.t().float())
    assert out_fp32.dtype == torch.float32
    assert torch.equal(out_fp32, expected)

    out_bf16 = project_lm_head(lm_head, hidden, enable_fp32=False)
    assert out_bf16.dtype == torch.bfloat16
    assert torch.equal(out_bf16, lm_head(hidden))
