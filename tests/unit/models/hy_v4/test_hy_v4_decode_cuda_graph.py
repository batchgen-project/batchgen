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
    for bucket in (b for b in DEFAULT_HY4_TP8_BUCKETS if b >= 8):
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
    assert DEFAULT_HY4_TP8_BUCKETS[0] == 1
    assert all(b <= 8 or b % 8 == 0 for b in DEFAULT_HY4_TP8_BUCKETS)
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
        num_experts_per_tok = 8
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
            buckets=(4, 10),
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


def test_route_local_ep_matches_gate_plus_local_and_valid_mask():
    from batchgen.models.hy.hy_v4.config import HyV4Config
    from batchgen.models.hy.hy_v4.model import HyV4MoEGate

    torch.manual_seed(0)
    cfg = HyV4Config(
        num_hidden_layers=2,
        hidden_size=32,
        n_routed_experts=16,
        num_experts_per_tok=4,
    )
    gate = HyV4MoEGate(cfg)
    with torch.no_grad():
        gate.weight.normal_(0.0, 0.02)
        gate.e_score_correction_bias.normal_(0.0, 0.05)
    x = torch.randn(10, 32)
    valid_mask = torch.tensor([1, 1, 0, 1, 0, 0, 1, 1, 1, 0], dtype=torch.int32)

    ref_w, ref_i = gate(x)
    local_ids = ref_i - 4
    local_mask = (local_ids >= 0) & (local_ids < 4) & valid_mask.bool().unsqueeze(-1)
    ref_local_i = torch.where(local_mask, local_ids, torch.full_like(local_ids, -1))
    ref_local_w = ref_w * local_mask.to(ref_w.dtype)

    got_w, got_i = gate.route_local_ep(
        x, expert_start=4, num_local_experts=4, valid_mask=valid_mask
    )
    assert torch.equal(got_i, ref_local_i)
    assert torch.allclose(got_w, ref_local_w, atol=1e-6, rtol=1e-6)


def test_folded_shared_ep_reduce_scatter_algebra_tp8_dp4():
    """Verify shared-expert folding into EP reduce_scatter + TP all_gather."""
    torch.manual_seed(7)
    world_size, tp_size = 32, 8
    dp_groups = world_size // tp_size
    bucket = 16
    local_bucket = bucket // tp_size
    hidden = 12
    maps = _build_bucket_row_maps(bucket, tp_size, torch.device("cpu"))

    valid_counts = [0, 3, 11, 16]
    h2d_per_group = [torch.randn(bucket, hidden) for _ in range(dp_groups)]
    # Synthetic routed partial contribution per rank over all 4*bucket global rows.
    routed_partials = [
        torch.randn(world_size * local_bucket, hidden) for _ in range(world_size)
    ]
    # Synthetic TP-sharded shared linear operator per rank.
    shared_w = [torch.randn(hidden, hidden) * 0.1 for _ in range(world_size)]

    # Reference: all_reduce routed, then add TP-all-reduced shared.
    total_routed = sum(routed_partials)
    ref_group_out = []
    for g in range(dp_groups):
        vc = valid_counts[g]
        orig_map = maps.original_indices[vc]
        orig_valid = maps.original_valid[vc].float().unsqueeze(-1)
        routed_g = total_routed[g * bucket : (g + 1) * bucket].index_select(0, orig_map) * orig_valid
        h2d_valid = h2d_per_group[g].clone()
        h2d_valid[vc:] = 0
        shared_g = sum(
            h2d_valid @ shared_w[g * tp_size + r].t() for r in range(tp_size)
        )
        ref_group_out.append(routed_g + shared_g)

    # Folded: each rank adds shared(padded) into partial[g*bucket:(g+1)*bucket],
    # reduce_scatter across world_size, then all_gather across tp_group.
    folded_partials = []
    for rank in range(world_size):
        g = rank // tp_size
        vc = valid_counts[g]
        padded_map = maps.padded_indices[vc]
        padded_valid = maps.padded_valid[vc].float().unsqueeze(-1)
        padded = h2d_per_group[g].index_select(0, padded_map) * padded_valid
        p = routed_partials[rank].clone()
        p[g * bucket : (g + 1) * bucket].add_(padded @ shared_w[rank].t())
        folded_partials.append(p)

    reduced_sum = sum(folded_partials)
    for g in range(dp_groups):
        vc = valid_counts[g]
        orig_map = maps.original_indices[vc]
        orig_valid = maps.original_valid[vc].float().unsqueeze(-1)
        slices = [
            reduced_sum[
                (g * tp_size + r) * local_bucket : (g * tp_size + r + 1) * local_bucket
            ]
            for r in range(tp_size)
        ]
        group_combined = torch.cat(slices, dim=0)
        got = group_combined.index_select(0, orig_map) * orig_valid
        assert torch.allclose(got, ref_group_out[g], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bucket", [1, 2, 4, 8, 16])
def test_2d_hierarchical_and_dp_full_ep_algebra_tp8_dp4(bucket):
    """Verify both dp4_full (bucket < 8) and hier2D (bucket >= 8) EP + folded shared."""
    torch.manual_seed(13 + bucket)
    world_size, tp_size = 32, 8
    dp_size = world_size // tp_size
    hidden = 12

    h2d_per_group = [torch.randn(bucket, hidden) for _ in range(dp_size)]
    # Zero out padded tail rows per DP group asymmetrically.
    for g in range(dp_size):
        vc = min(bucket, g)  # group 0 empty, group 1..3 partial/full
        h2d_per_group[g][vc:] = 0

    routed_w = [torch.randn(hidden, hidden) * 0.05 for _ in range(world_size)]
    shared_w = [torch.randn(hidden, hidden) * 0.05 for _ in range(world_size)]

    ref = []
    for g in range(dp_size):
        r_sum = sum(h2d_per_group[g] @ routed_w[r].t() for r in range(world_size))
        s_sum = sum(
            h2d_per_group[g] @ shared_w[g * tp_size + t].t() for t in range(tp_size)
        )
        ref.append(r_sum + s_sum)

    if bucket < tp_size:
        # Case 4: dp4_full -> dp4 all_gather, routed + folded shared, dp4 reduce_scatter, tp8 all_reduce.
        all_tok_ref = torch.cat(h2d_per_group, dim=0)
        partials = []
        for g in range(dp_size):
            for t in range(tp_size):
                r = g * tp_size + t
                p = all_tok_ref @ routed_w[r].t()
                p[g * bucket : (g + 1) * bucket].add_(h2d_per_group[g] @ shared_w[r].t())
                partials.append(p)
        for g in range(dp_size):
            dp_slices = []
            for t in range(tp_size):
                # dp_group(t) reduce_scatter slice g
                s_gt = sum(
                    partials[gp * tp_size + t][g * bucket : (g + 1) * bucket]
                    for gp in range(dp_size)
                )
                dp_slices.append(s_gt)
            got = sum(dp_slices)
            assert torch.allclose(got, ref[g], atol=1e-5, rtol=1e-5)
    else:
        # Case 3: hier2D -> dp4 AG(lb) + tp8 AG -> routed + folded shared -> tp8 RS + dp4 RS + tp8 AG.
        lb = bucket // tp_size
        # Dispatch layout: [tp_size, dp_size, lb, H]
        all_tok = torch.stack(
            [
                torch.stack(
                    [h2d_per_group[g][t * lb : (t + 1) * lb] for g in range(dp_size)],
                    dim=0,
                )
                for t in range(tp_size)
            ],
            dim=0,
        ).reshape(world_size * lb, hidden)
        partials = []
        for g in range(dp_size):
            for t in range(tp_size):
                r = g * tp_size + t
                p = (all_tok @ routed_w[r].t()).view(tp_size, dp_size, lb, hidden)
                sh = (h2d_per_group[g] @ shared_w[r].t()).view(tp_size, lb, hidden)
                p[:, g, :, :].add_(sh)
                partials.append(p)
        for g in range(dp_size):
            # tp_group(g) reduce_scatter: rank (g, t) gets sum_{t'} partial_{g, t'}[t, :, :, :]
            # dp_group(t) reduce_scatter: rank (g, t) gets sum_{g'} tp_reduced_{g', t}[g, :, :]
            slices = []
            for t in range(tp_size):
                tp_red_per_node = [
                    sum(partials[gp * tp_size + tp][t] for tp in range(tp_size))
                    for gp in range(dp_size)
                ]
                my_slice = sum(tp_red_per_node[gp][g] for gp in range(dp_size))
                slices.append(my_slice)
            got = torch.cat(slices, dim=0)
            assert torch.allclose(got, ref[g], atol=1e-5, rtol=1e-5)
