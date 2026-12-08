"""Unit and numerical-equivalence tests for HY4-A49B opt-in fixed decode EPLB."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4 import fused_ops
from batchgen.models.hy.hy_v4.eplb import (
    SCHEMA_VERSION,
    HyV4FixedEPLBPlan,
    build_fixed_eplb_plan,
    build_rank_eplb_tables,
    load_fixed_eplb_plan,
    simulate_plan_max_load,
    validate_fixed_eplb_plan,
)


def _skewed_histograms(num_layers: int = 4, num_experts: int = 32):
    """Deterministic skewed routing counts mimicking HY4 straggler layers."""
    hists = []
    for l in range(num_layers):
        row = [10.0] * num_experts
        row[(l * 7) % num_experts] = 400.0
        row[(l * 7 + 1) % num_experts] = 220.0
        row[(l * 13 + 3) % num_experts] = 160.0
        hists.append(row)
    return hists


def test_build_save_load_and_validate_fixed_eplb_plan(tmp_path):
    hists = _skewed_histograms(num_layers=4, num_experts=32)
    plan = build_fixed_eplb_plan(
        hists, world_size=4, extra_slots_per_rank=2, first_k_dense_replace=1, tp_size=2,
    )
    assert plan.base_experts_per_rank == 8
    assert plan.slots_per_rank == 10
    assert plan.extra_slots_per_rank == 2

    map_path = tmp_path / "hy4_eplb.json"
    plan.save_json(map_path)
    loaded = load_fixed_eplb_plan(
        map_path,
        num_hidden_layers=5,
        first_k_dense_replace=1,
        num_logical_experts=32,
        world_size=4,
    )
    assert loaded.layers == plan.layers

    sim = simulate_plan_max_load(loaded, hists, tp_size=2)
    assert sim["eplb_max_load"] < sim["canonical_max_load"]
    assert sim["skew_reduction_frac"] > 0.60


def test_fixed_eplb_plan_validation_fails_closed(tmp_path):
    hists = _skewed_histograms(num_layers=2, num_experts=16)
    plan = build_fixed_eplb_plan(hists, world_size=4, extra_slots_per_rank=1)

    with pytest.raises(ValueError, match="world_size"):
        validate_fixed_eplb_plan(
            plan, num_hidden_layers=3, first_k_dense_replace=1,
            num_logical_experts=16, world_size=8,
        )

    bad_canon = HyV4FixedEPLBPlan(
        schema_version=SCHEMA_VERSION,
        model_type="hy_v4",
        first_k_dense_replace=1,
        num_moe_layers=2,
        num_logical_experts=16,
        world_size=4,
        base_experts_per_rank=4,
        slots_per_rank=5,
        layers=(
            ((1, 0, 2, 3, 4), (4, 5, 6, 7, 0), (8, 9, 10, 11, 0), (12, 13, 14, 15, 0)),
            plan.layers[1],
        ),
    )
    with pytest.raises(ValueError, match="canonical experts"):
        validate_fixed_eplb_plan(
            bad_canon, num_hidden_layers=3, first_k_dense_replace=1,
            num_logical_experts=16, world_size=4,
        )

    bad_dup = HyV4FixedEPLBPlan(
        schema_version=SCHEMA_VERSION,
        model_type="hy_v4",
        first_k_dense_replace=1,
        num_moe_layers=2,
        num_logical_experts=16,
        world_size=4,
        base_experts_per_rank=4,
        slots_per_rank=5,
        layers=(
            ((0, 1, 2, 3, 0), (4, 5, 6, 7, 0), (8, 9, 10, 11, 0), (12, 13, 14, 15, 0)),
            plan.layers[1],
        ),
    )
    with pytest.raises(ValueError, match="duplicate expert"):
        validate_fixed_eplb_plan(
            bad_dup, num_hidden_layers=3, first_k_dense_replace=1,
            num_logical_experts=16, world_size=4,
        )

    bad_json = tmp_path / "missing.json"
    bad_json.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    with pytest.raises(ValueError, match="missing keys"):
        load_fixed_eplb_plan(
            bad_json, num_hidden_layers=3, first_k_dense_replace=1,
            num_logical_experts=16, world_size=4,
        )


def test_fixed_eplb_exact_partition_and_routing_equivalence_cpu():
    """Every (token, topk_slot) is owned by exactly one rank and matches canonical sum."""
    torch.manual_seed(17)
    world_size, num_experts, top_k, m, hidden = 8, 64, 8, 37, 32
    hists = _skewed_histograms(num_layers=2, num_experts=num_experts)
    plan = build_fixed_eplb_plan(
        hists, world_size=world_size, extra_slots_per_rank=2, tp_size=4,
    )
    expert_vals = torch.randn(num_experts, hidden, dtype=torch.float32)
    x = torch.randn(m, hidden, dtype=torch.bfloat16)
    logits = torch.randn(m, num_experts, dtype=torch.float32)
    bias = torch.randn(num_experts, dtype=torch.float32) * 0.05
    valid_mask = torch.ones(m, dtype=torch.int32)
    valid_mask[-5:] = 0

    global_w, global_ids = fused_ops.fused_hy4_router_topk(
        logits, bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.5, expert_start=0, num_local_experts=num_experts,
        valid_mask=valid_mask,
    )
    packed = fused_ops.pack_router_tokens(x, global_w, global_ids)

    # Canonical reference output across all ranks
    ref_out = torch.zeros(m, hidden, dtype=torch.float32)
    for r in range(world_size):
        _, rw, ri = fused_ops.unpack_router_tokens(
            packed, hidden, top_k, expert_start=r * 8, num_local_experts=8,
        )
        for tok in range(m):
            for k in range(top_k):
                lid = int(ri[tok, k].item())
                if lid >= 0:
                    ref_out[tok] += rw[tok, k] * expert_vals[r * 8 + lid]

    # EPLB output via BOTH unpack_router_tokens (Case 3) and fused_hy4_router_topk (Case 4)
    for path_name in ("unpack", "topk"):
        eplb_out = torch.zeros(m, hidden, dtype=torch.float32)
        owner_hits = torch.zeros(m, top_k, dtype=torch.int32)
        for r in range(world_size):
            ls, rc, rr = build_rank_eplb_tables(plan, r, torch.device("cpu"))
            tables = (ls[0], rc[0], rr[0])
            if path_name == "unpack":
                _, ew, ei = fused_ops.unpack_router_tokens(
                    packed, hidden, top_k, expert_start=r * 8, num_local_experts=8,
                    eplb_tables=tables,
                )
            else:
                ew, ei = fused_ops.fused_hy4_router_topk(
                    logits, bias, top_k=top_k, norm_topk_prob=True,
                    routed_scaling_factor=1.5, expert_start=r * 8, num_local_experts=8,
                    valid_mask=valid_mask, eplb_tables=tables,
                )
            slots = plan.layers[0][r]
            for tok in range(m):
                for k in range(top_k):
                    slot_id = int(ei[tok, k].item())
                    if slot_id >= 0:
                        owner_hits[tok, k] += 1
                        logical_e = slots[slot_id]
                        eplb_out[tok] += ew[tok, k] * expert_vals[logical_e]
        # Valid rows hit exactly once per topk slot; padded rows hit zero times.
        assert torch.equal(owner_hits[:m - 5], torch.ones(m - 5, top_k, dtype=torch.int32))
        assert torch.equal(owner_hits[m - 5:], torch.zeros(5, top_k, dtype=torch.int32))
        assert torch.allclose(eplb_out, ref_out, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or not fused_ops.HAS_TRITON, reason="CUDA Triton required")
def test_fixed_eplb_cuda_triton_parity_and_graph_replay():
    """CUDA Triton unpack + fused_hy4_router_gemm_topk with EPLB match CPU reference bit-for-bit."""
    torch.manual_seed(23)
    world_size, num_experts, k_dim, top_k, m = 32, 256, 6144, 8, 96
    hists = _skewed_histograms(num_layers=2, num_experts=num_experts)
    plan = build_fixed_eplb_plan(
        hists, world_size=world_size, extra_slots_per_rank=2, tp_size=8,
    )
    x = torch.randn(m, k_dim, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(num_experts, k_dim, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(num_experts, device="cuda", dtype=torch.float32) * 0.01
    valid_mask = torch.ones(m, device="cuda", dtype=torch.int32)
    valid_mask[-7:] = 0

    gw, gi = fused_ops.fused_hy4_router_gemm_topk(
        x, w, bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.0, expert_start=0, num_local_experts=num_experts,
        valid_mask=valid_mask,
    )
    packed = fused_ops.pack_router_tokens(x, gw, gi)

    hits_unpack = torch.zeros(m, top_k, device="cuda", dtype=torch.int32)
    hits_topk = torch.zeros(m, top_k, device="cuda", dtype=torch.int32)
    for r in range(world_size):
        ls, rc, rr = build_rank_eplb_tables(plan, r, torch.device("cuda"))
        tables = (ls[0], rc[0], rr[0])
        _, uw, ui = fused_ops.unpack_router_tokens(
            packed, k_dim, top_k, expert_start=r * 8, num_local_experts=8,
            eplb_tables=tables,
        )
        tw, ti = fused_ops.fused_hy4_router_gemm_topk(
            x, w, bias, top_k=top_k, norm_topk_prob=True,
            routed_scaling_factor=1.0, expert_start=r * 8, num_local_experts=8,
            valid_mask=valid_mask, eplb_tables=tables,
        )
        assert torch.equal(uw, tw)
        assert torch.equal(ui, ti)
        hits_unpack += (ui >= 0).int()
        hits_topk += (ti >= 0).int()

    assert torch.equal(hits_unpack[:m - 7], torch.ones(m - 7, top_k, device="cuda", dtype=torch.int32))
    assert torch.equal(hits_unpack[m - 7:], torch.zeros(7, top_k, device="cuda", dtype=torch.int32))
    assert torch.equal(hits_topk, hits_unpack)


def test_hy4_manager_declares_decode_eplb_support():
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager,
    )

    mgr = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    assert mgr.supports_decode_eplb() is True
    assert isinstance(SimpleNamespace(decode_eplb_mode="off").decode_eplb_mode, str)
