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
    replicate_extra_expert_slots,
    simulate_plan_max_load,
    validate_fixed_eplb_plan,
    validate_rank_eplb_tables,
    verify_fixed_eplb_plan_consistent,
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


    # Non-integer JSON values (float, bool, str) must fail closed before int coercion.
    for bad_val in (0.9, False, "0"):
        bad_raw = plan.to_dict()
        bad_raw["layers"][0][0][0] = bad_val
        p_bad = tmp_path / f"bad_type_{type(bad_val).__name__}.json"
        p_bad.write_text(json.dumps(bad_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON integer"):
            load_fixed_eplb_plan(
                p_bad,
                num_hidden_layers=3,
                first_k_dense_replace=1,
                num_logical_experts=16,
                world_size=4,
            )

    # Top-level bool/float/str metadata fields must also fail closed.
    for bad_field, bad_val in (("slots_per_rank", 5.0), ("world_size", "4"), ("schema_version", True)):
        bad_raw = plan.to_dict()
        bad_raw[bad_field] = bad_val
        p_meta = tmp_path / f"bad_meta_{bad_field}.json"
        p_meta.write_text(json.dumps(bad_raw), encoding="utf-8")
        with pytest.raises(ValueError, match="JSON integer"):
            load_fixed_eplb_plan(
                p_meta,
                num_hidden_layers=3,
                first_k_dense_replace=1,
                num_logical_experts=16,
                world_size=4,
            )


def test_cross_rank_digest_mismatch_rejected_before_p2p(monkeypatch):
    """Mismatched map across ranks (even with identical src_r) must fail uniformly."""
    hists = _skewed_histograms(num_layers=2, num_experts=32)
    plan_a = build_fixed_eplb_plan(hists, world_size=4, extra_slots_per_rank=2, tp_size=4)
    raw_b = plan_a.to_dict()
    orig_e = raw_b["layers"][0][0][8]
    same_src_base = (orig_e // 8) * 8
    alt_e = next(e for e in range(same_src_base, same_src_base + 8) if e not in raw_b["layers"][0][0])
    raw_b["layers"][0][0][8] = alt_e
    plan_b = HyV4FixedEPLBPlan(
        schema_version=raw_b["schema_version"],
        model_type=raw_b["model_type"],
        first_k_dense_replace=raw_b["first_k_dense_replace"],
        num_moe_layers=raw_b["num_moe_layers"],
        num_logical_experts=raw_b["num_logical_experts"],
        world_size=raw_b["world_size"],
        base_experts_per_rank=raw_b["base_experts_per_rank"],
        slots_per_rank=raw_b["slots_per_rank"],
        layers=tuple(tuple(tuple(s) for s in rt) for rt in raw_b["layers"]),
        source="plan_b.json",
    )
    validate_fixed_eplb_plan(
        plan_b, num_hidden_layers=3, first_k_dense_replace=1, num_logical_experts=32, world_size=4
    )
    assert plan_a.canonical_digest() != plan_b.canonical_digest()

    import torch.distributed as dist

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)

    def _gather_same(out_list, local_t, group=None):
        for dst in out_list:
            dst.copy_(local_t)

    monkeypatch.setattr(dist, "all_gather", _gather_same)
    verify_fixed_eplb_plan_consistent(plan_a, rank=0, device=torch.device("cpu"))

    digests = [plan_b.canonical_digest()] + [plan_a.canonical_digest()] * 3

    def _gather_mismatch(out_list, local_t, group=None):
        for r, dst in enumerate(out_list):
            dst.copy_(torch.tensor(list(digests[r]), dtype=torch.uint8))

    monkeypatch.setattr(dist, "all_gather", _gather_mismatch)
    for r in range(4):
        p = plan_b if r == 0 else plan_a
        with pytest.raises(ValueError, match="map mismatch across ranks"):
            verify_fixed_eplb_plan_consistent(p, rank=r, device=torch.device("cpu"))


def test_replicate_extra_expert_slots_p2p_weight_identity(monkeypatch):
    """Verify P2P extra-slot replication copies the exact logical expert weights across ranks."""
    import torch.distributed as dist

    hists = _skewed_histograms(num_layers=1, num_experts=32)
    plan = build_fixed_eplb_plan(hists, world_size=4, extra_slots_per_rank=2, tp_size=4)
    w13_bases = [
        torch.stack([torch.full((4, 8), float(r * 8 + j + 1)) for j in range(8)])
        for r in range(4)
    ]
    w2_bases = [
        torch.stack([torch.full((8, 2), float(-(r * 8 + j + 1))) for j in range(8)])
        for r in range(4)
    ]
    rank_ops = {}

    class _FakeP2POp:
        def __init__(self, op, tensor, peer, group=None):
            self.op = op
            self.tensor = tensor
            self.peer = peer

    class _FakeReq:
        def wait(self):
            pass

    recorded = []

    def _fake_batch(ops):
        recorded.extend(ops)
        return [_FakeReq()]

    monkeypatch.setattr(dist, "P2POp", _FakeP2POp)
    monkeypatch.setattr(dist, "batch_isend_irecv", _fake_batch)
    outputs = {}
    for r in range(4):
        recorded.clear()
        outputs[r] = replicate_extra_expert_slots(
            w13_bases[r], w2_bases[r], plan, 0, rank=r
        )
        rank_ops[r] = list(recorded)

    sends = {}
    recvs = {}
    for r, ops in rank_ops.items():
        for op in ops:
            if op.op is dist.isend:
                sends.setdefault((r, op.peer), []).append(op.tensor)
            elif op.op is dist.irecv:
                recvs.setdefault((op.peer, r), []).append(op.tensor)
    assert set(sends.keys()) == set(recvs.keys())
    for key, send_list in sends.items():
        recv_list = recvs[key]
        assert len(send_list) == len(recv_list)
        for src_t, dst_t in zip(send_list, recv_list):
            dst_t.copy_(src_t)

    for r in range(4):
        w13_full, w2_full = outputs[r]
        assert w13_full.shape[0] == 10
        for slot_idx, logical_e in enumerate(plan.layers[0][r]):
            assert torch.all(w13_full[slot_idx] == float(logical_e + 1))
            assert torch.all(w2_full[slot_idx] == float(-(logical_e + 1)))


def test_decode_step_graph_eplb_pairing_invariant():
    """HyV4DecodeStepGraph.__init__ must fail fast on mismatched or incomplete EPLB state."""
    from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph

    cfg = SimpleNamespace(
        hidden_size=64,
        num_experts_per_tok=2,
        num_hidden_layers=3,
        first_k_dense_replace=1,
        n_routed_experts=16,
        index_topk=4,
        index_n_heads=2,
        index_head_dim=8,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        indexer_types=("full", "full", "full"),
    )
    dummy_tables = (
        torch.full((2, 16), -1, dtype=torch.int32),
        torch.ones((2, 16), dtype=torch.int32),
        torch.full((2, 16), -1, dtype=torch.int32),
    )
    dummy_tables[0][0, 0] = 9
    dummy_tables[2][0, 0] = 0
    dummy_shards = {
        1: (torch.zeros(10, 4, 4), torch.zeros(10, 4, 4)),
        2: (torch.zeros(10, 4, 4), torch.zeros(10, 4, 4)),
    }

    def _make(shards, tables):
        return HyV4DecodeStepGraph(
            model=SimpleNamespace(),
            model_config=cfg,
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            max_context_length=64,
            shared_expert_weights={},
            eplb_shards=shards,
            eplb_tables=tables,
        )

    with pytest.raises(ValueError, match="both be set or both be None"):
        _make(None, dummy_tables)
    with pytest.raises(ValueError, match="both be set or both be None"):
        _make(dummy_shards, None)
    with pytest.raises(ValueError, match="missing MoE layers"):
        _make({1: dummy_shards[1]}, dummy_tables)
    small_shards = {
        1: (torch.zeros(8, 4, 4), torch.zeros(8, 4, 4)),
        2: (torch.zeros(10, 4, 4), torch.zeros(10, 4, 4)),
    }
    with pytest.raises(ValueError, match="references slot 9 >= shard slots 8"):
        _make(small_shards, dummy_tables)


def test_fixed_eplb_refuses_non_persistent_layout(tmp_path):
    """--decode-eplb-mode fixed must fail fast in __init__ for non-persistent layouts."""
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager,
    )
    from batchgen.models.hy.hy_v4.hy_v4_native import PublishedWeights
    from batchgen.contracts.parallel_declaration import (
        ModuleParallelism,
        PHASE_DECODE,
        PHASE_PREFILL,
        PhaseLayout,
        RESIDENCY_RESIDENT,
        RESIDENCY_STREAMED,
        SCHEME_DP,
        SCHEME_EP,
        ServerLayout,
        UnsupportedLayoutError,
    )

    hists = _skewed_histograms(num_layers=2, num_experts=16)
    plan = build_fixed_eplb_plan(hists, world_size=4, extra_slots_per_rank=1, tp_size=4)
    map_p = tmp_path / "m.json"
    plan.save_json(map_p)

    loaded_cfg = SimpleNamespace(
        num_hidden_layers=3,
        first_k_dense_replace=1,
        n_routed_experts=16,
        parameter_server=PublishedWeights.__new__(PublishedWeights),
    )
    non_persistent = ServerLayout(
        prefill=PhaseLayout(
            phase=PHASE_PREFILL,
            world_size=4,
            attention=ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED, 1),
            moe=ModuleParallelism(SCHEME_DP, RESIDENCY_STREAMED, 1),
        ),
        decode=PhaseLayout(
            phase=PHASE_DECODE,
            world_size=4,
            attention=ModuleParallelism(SCHEME_DP, RESIDENCY_RESIDENT, 1),
            moe=ModuleParallelism(SCHEME_EP, RESIDENCY_RESIDENT, 4),
        ),
    )
    engine_cfg = SimpleNamespace(
        Basic_Config=SimpleNamespace(
            world_size=4,
            rank=0,
            enable_cuda_graphs=False,
            server_layout=non_persistent,
            decode_eplb_mode="fixed",
            decode_eplb_map=str(map_p),
        ),
        EP_Config=SimpleNamespace(
            offloading_ratio=0.0,
            enable_offloading=False,
            num_local_expert_per_layer=4,
        ),
    )
    with pytest.raises(UnsupportedLayoutError, match="persistent resident"):
        HyV4ParallelStrategyManager(
            loaded_cfg,
            engine_cfg,
            model_config=SimpleNamespace(),
            core_engine=None,
            skeleton_state_dict=None,
            local_rank=0,
            global_rank=0,
            world_size=4,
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
    """CUDA Triton unpack + fused_hy4_router_gemm_topk + CUDA graph replay with EPLB."""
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

    # Real CUDA graph capture + dynamic input replay on rank 0 EPLB routing + fused_moe_bf16 path.
    from batchgen_kernels.triton.fused_moe_bf16 import fused_moe_bf16

    # Production-shape dual-tile (M=384, H=6144, I=2048, m>=257 hot expert) + negative controls:
    # exercise the real _fused_moe_bf16_dual_tile_tma branch across 4 simulated EP ranks (E=32, base=8, S=10)
    # and verify that zeroing output or dropping a single rank's expert contribution FAILS the assertion.
    ep4_hists = _skewed_histograms(num_layers=2, num_experts=32)
    ep4_plan = build_fixed_eplb_plan(ep4_hists, world_size=4, extra_slots_per_rank=2, tp_size=2)
    h_prod, i_prod, m_prod = 6144, 2048, 384
    x_s = torch.randn(m_prod, h_prod, device="cuda", dtype=torch.bfloat16) * 0.5
    # Bias expert 0 strongly so it receives >= 280 tokens (triggering dual-tile hot64 m >= 257).
    w_s = torch.randn(32, h_prod, device="cuda", dtype=torch.bfloat16) * 0.02
    b_s = torch.randn(32, device="cuda", dtype=torch.float32) * 0.01
    b_s[0] = 6.0
    b_s[1] = 3.0
    vm_s = torch.ones(m_prod, device="cuda", dtype=torch.int32)
    vm_s[-8:] = 0
    # Deterministic per-expert weights scaled for O(1) outputs so negative controls are unmistakable.
    all_w13 = torch.randn(32, 2 * i_prod, h_prod, device="cuda", dtype=torch.bfloat16) * 0.02
    all_w2 = torch.randn(32, h_prod, i_prod, device="cuda", dtype=torch.bfloat16) * 0.02

    ref_moe = torch.zeros(m_prod, h_prod, device="cuda", dtype=torch.float32)
    eplb_moe = torch.zeros(m_prod, h_prod, device="cuda", dtype=torch.float32)
    rank0_eplb_part = None
    rank0_w13 = None
    rank0_w2 = None
    rank0_tables = None
    hot_e0_count = 0
    for r in range(4):
        rw, ri = fused_ops.fused_hy4_router_gemm_topk(
            x_s, w_s, b_s, top_k=top_k, norm_topk_prob=True,
            routed_scaling_factor=1.0, expert_start=r * 8, num_local_experts=8,
            valid_mask=vm_s,
        )
        if r == 0:
            hot_e0_count = int((ri == 0).sum().item())
        ref_moe += fused_moe_bf16(
            x_s, all_w13[r * 8:(r + 1) * 8], all_w2[r * 8:(r + 1) * 8], rw, ri, swiglu_limit=10.0,
        ).float()

        ls_r, rc_r, rr_r = build_rank_eplb_tables(ep4_plan, r, torch.device("cuda"))
        t_r = (ls_r[0], rc_r[0], rr_r[0])
        slots_r = list(ep4_plan.layers[0][r])
        w13_r = all_w13[slots_r].contiguous()
        w2_r = all_w2[slots_r].contiguous()
        ew, ei = fused_ops.fused_hy4_router_gemm_topk(
            x_s, w_s, b_s, top_k=top_k, norm_topk_prob=True,
            routed_scaling_factor=1.0, expert_start=r * 8, num_local_experts=8,
            valid_mask=vm_s, eplb_tables=t_r,
        )
        part_r = fused_moe_bf16(x_s, w13_r, w2_r, ew, ei, swiglu_limit=10.0).float()
        if r == 0:
            rank0_w13, rank0_w2, rank0_tables, rank0_eplb_part = w13_r, w2_r, t_r, part_r
        eplb_moe += part_r

    # Confirm dual-tile hot-expert threshold (m >= 257) was exercised and outputs are non-trivial.
    assert hot_e0_count >= 257, f"expected hot expert >= 257 tokens, got {hot_e0_count}"
    valid_ref = ref_moe[:-8]
    valid_eplb = eplb_moe[:-8]
    assert valid_ref.norm().item() > 10.0
    # Negative controls: zero output and dropping rank 0's contribution MUST fail the tolerance.
    tol_kw = dict(rtol=2e-2, atol=2e-2)
    assert not torch.allclose(torch.zeros_like(valid_ref), valid_ref, **tol_kw)
    assert not torch.allclose(valid_eplb - rank0_eplb_part[:-8], valid_ref, **tol_kw)
    assert torch.allclose(valid_eplb, valid_ref, **tol_kw)
    assert torch.equal(eplb_moe[-8:], torch.zeros_like(eplb_moe[-8:]))

    # Real CUDA graph capture + dynamic input replay of BOTH router and dual-tile fused_moe_bf16
    # WITH non-zero shared_add + row_offset/rows_per_group/group_stride on S=10 EPLB shards.
    static_x = x_s.clone()
    shared_part = torch.randn(96, h_prod, device="cuda", dtype=torch.bfloat16) * 0.4
    shared_kw = dict(
        shared_add=shared_part,
        shared_add_row_offset=12,
        shared_add_rows_per_group=12,
        shared_add_group_stride=48,
    )
    ref_w0, ref_i0 = fused_ops.fused_hy4_router_gemm_topk(
        static_x, w_s, b_s, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.0, expert_start=0, num_local_experts=8,
        valid_mask=vm_s, eplb_tables=rank0_tables,
    )
    ref_y0_noshared = fused_moe_bf16(static_x, rank0_w13, rank0_w2, ref_w0, ref_i0, swiglu_limit=10.0)
    ref_y0 = fused_moe_bf16(static_x, rank0_w13, rank0_w2, ref_w0, ref_i0, swiglu_limit=10.0, **shared_kw)
    # Verify non-zero shared_add was fused at exact strided group slices (and nowhere else).
    expected_with_shared = ref_y0_noshared.float().clone()
    for grp in range(8):
        dst_s = grp * 48 + 12
        src_s = grp * 12
        expected_with_shared[dst_s:dst_s + 12] += shared_part[src_s:src_s + 12].float()
    assert not torch.allclose(ref_y0.float(), ref_y0_noshared.float(), rtol=1e-2, atol=1e-2)
    assert torch.allclose(ref_y0.float(), expected_with_shared, rtol=1e-2, atol=2e-2)

    _ = fused_moe_bf16(static_x, rank0_w13, rank0_w2, ref_w0, ref_i0, swiglu_limit=10.0, **shared_kw)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_w, g_i = fused_ops.fused_hy4_router_gemm_topk(
            static_x, w_s, b_s, top_k=top_k, norm_topk_prob=True,
            routed_scaling_factor=1.0, expert_start=0, num_local_experts=8,
            valid_mask=vm_s, eplb_tables=rank0_tables,
        )
        g_y = fused_moe_bf16(static_x, rank0_w13, rank0_w2, g_w, g_i, swiglu_limit=10.0, **shared_kw)
    g.replay()
    assert torch.equal(g_w, ref_w0)
    assert torch.equal(g_i, ref_i0)
    assert torch.allclose(g_y, ref_y0, rtol=1e-3, atol=1e-3)
    new_x = torch.randn_like(static_x) * 0.5
    static_x.copy_(new_x)
    g.replay()
    exp_w, exp_i = fused_ops.fused_hy4_router_gemm_topk(
        new_x, w_s, b_s, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.0, expert_start=0, num_local_experts=8,
        valid_mask=vm_s, eplb_tables=rank0_tables,
    )
    exp_y = fused_moe_bf16(new_x, rank0_w13, rank0_w2, exp_w, exp_i, swiglu_limit=10.0, **shared_kw)
    assert torch.equal(g_w, exp_w)
    assert torch.equal(g_i, exp_i)
    assert torch.allclose(g_y, exp_y, rtol=1e-3, atol=1e-3)
    assert not torch.allclose(g_y, ref_y0, rtol=1e-2, atol=1e-2)


def test_validate_rank_eplb_tables_full_invariants():
    """All three EPLB tables must satisfy shape/dtype/device/contiguity/bounds invariants."""
    dev = torch.device("cpu")
    hists = _skewed_histograms(num_layers=2, num_experts=16)
    plan = build_fixed_eplb_plan(hists, world_size=4, extra_slots_per_rank=1, tp_size=2)
    ls, rc, rr = build_rank_eplb_tables(plan, 0, dev)
    shards = {
        1: (torch.zeros(5, 4, 2), torch.zeros(5, 2, 2)),
        2: (torch.zeros(5, 4, 2), torch.zeros(5, 2, 2)),
    }
    kw = dict(
        first_k_dense_replace=1,
        num_hidden_layers=3,
        num_logical_experts=16,
        device=dev,
    )
    validate_rank_eplb_tables((ls, rc, rr), shards, **kw)

    # Wrong shape on replica_count / replica_rank
    with pytest.raises(ValueError, match="replica_count has shape"):
        validate_rank_eplb_tables((ls, rc[:, :8], rr), shards, **kw)
    with pytest.raises(ValueError, match="replica_rank has shape"):
        validate_rank_eplb_tables((ls, rc, rr[:1]), shards, **kw)

    # Wrong dtype
    with pytest.raises(ValueError, match="dtype"):
        validate_rank_eplb_tables((ls, rc.to(torch.int64), rr), shards, **kw)

    # Non-contiguous table
    with pytest.raises(ValueError, match="contiguous"):
        validate_rank_eplb_tables((ls, rc, rr.t().contiguous().t()), shards, **kw)

    # replica_count == 0 (would divide/modulo by zero in Triton kernel)
    bad_rc = rc.clone()
    bad_rc[0, 0] = 0
    with pytest.raises(ValueError, match="replica_count must be >= 1"):
        validate_rank_eplb_tables((ls, bad_rc, rr), shards, **kw)

    # replica_rank >= replica_count
    bad_rr = rr.clone()
    bad_rr[0, 0] = rc[0, 0]
    with pytest.raises(ValueError, match="replica_rank must satisfy"):
        validate_rank_eplb_tables((ls, rc, bad_rr), shards, **kw)

    # local_slot >= 0 disagrees with replica_rank >= 0
    bad_rr_neg = rr.clone()
    bad_rr_neg[0, 0] = -1
    with pytest.raises(ValueError, match="agree with replica_rank"):
        validate_rank_eplb_tables((ls, rc, bad_rr_neg), shards, **kw)

    # local_slot < -1
    bad_ls_neg = ls.clone()
    bad_ls_neg[0, 15] = -2
    with pytest.raises(ValueError, match="local_slot must be >= -1"):
        validate_rank_eplb_tables((bad_ls_neg, rc, rr), shards, **kw)

    # local_slot >= shard slots
    small_shards = {
        1: (torch.zeros(4, 4, 2), torch.zeros(4, 2, 2)),
        2: (torch.zeros(4, 4, 2), torch.zeros(4, 2, 2)),
    }
    with pytest.raises(ValueError, match="references slot 4 >= shard slots 4"):
        validate_rank_eplb_tables((ls, rc, rr), small_shards, **kw)

    # All -1 empty ownership table (would silently zero all routed-expert outputs)
    empty_ls = torch.full_like(ls, -1)
    empty_rr = torch.full_like(rr, -1)
    empty_rc = torch.ones_like(rc)
    with pytest.raises(ValueError, match="must cover physical slots 0..4 exactly once"):
        validate_rank_eplb_tables((empty_ls, empty_rc, empty_rr), shards, **kw)

    # Duplicate physical slot assignment (maps two logical experts to slot 0, leaves slot 4 unassigned)
    dup_ls = ls.clone()
    dup_slot4_idx = int((dup_ls[0] == 4).nonzero(as_tuple=True)[0][0].item())
    dup_ls[0, dup_slot4_idx] = 0
    with pytest.raises(ValueError, match="must cover physical slots 0..4 exactly once"):
        validate_rank_eplb_tables((dup_ls, rc, rr), shards, **kw)

    # Exact cross-check against validated plan
    validate_rank_eplb_tables((ls, rc, rr), shards, plan=plan, rank=0, **kw)
    tampered_rc = rc.clone()
    tampered_rc[0, 15] = 99
    with pytest.raises(ValueError, match="disagree with validated plan"):
        validate_rank_eplb_tables((ls, tampered_rc, rr), shards, plan=plan, rank=0, **kw)


def test_eager_decode_fallback_preserves_fixed_eplb_over_bucket_and_empty_dp(monkeypatch):
    """When decode overflows max_bucket (or runs eager), _PhaseMoE executes fixed EPLB (never canonical)."""
    import sys
    import types
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing
    from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import _PhaseMoE
    from batchgen.contracts.parallel_declaration import PHASE_DECODE

    captured_slot_counts = []

    def _mock_fused_moe(all_tokens, w13, w2, masked_weight, local_ids, swiglu_limit=None):
        captured_slot_counts.append(int(w13.shape[0]))
        out = torch.zeros_like(all_tokens, dtype=torch.float32)
        for tok in range(all_tokens.shape[0]):
            for k in range(local_ids.shape[1]):
                s = int(local_ids[tok, k].item())
                if s >= 0:
                    out[tok] += masked_weight[tok, k] * (all_tokens[tok].float() * w13[s, 0, :])
        return out.to(all_tokens.dtype)

    class _StubResidentEPMoELayer:
        num_tokens_per_rank = None

        def __init__(self, layer_idx, w13, w2, comm, world_size, rank, expert_start, swiglu_limit=None):
            self.layer_idx = layer_idx
            self.w13 = w13
            self.w2 = w2
            self.comm = comm
            self.world_size = world_size
            self.rank = rank
            self.expert_start = expert_start
            self.num_local_experts = w13.shape[0]
            self.swiglu_limit = swiglu_limit

        def require_resident(self, _ctx):
            return None

        def forward(self, *_a, **_kw):
            raise AssertionError("canonical resident.forward must not run when fixed EPLB is active")

    stub_res_mod = types.ModuleType("batchgen.ops.moe.fused_moe_bf16_resident")
    stub_res_mod.ResidentEPMoELayer = _StubResidentEPMoELayer
    stub_res_mod._MAX_GLOBAL_TOKENS = 4096
    stub_moe_mod = types.ModuleType("batchgen_kernels.triton.fused_moe_bf16")
    stub_moe_mod.fused_moe_bf16 = _mock_fused_moe
    monkeypatch.setitem(sys.modules, "batchgen.ops.moe.fused_moe_bf16_resident", stub_res_mod)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.fused_moe_bf16", stub_moe_mod)

    # 1. Verify HyV4DecodeStepGraph._synced_bucket returns None when rows exceed max_bucket (129 > 128).
    graph = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
    graph.dp_gloo_group = None
    graph.dp_size = 4
    graph.tp_size = 1
    graph._synced_max_group_batch = 129
    graph._boundary_generation = 1
    graph.bucketing = BatchSizeBucketing([1, 4, 8, 16, 32, 64, 128])
    graph.max_bucket = 128
    graph._fallback_warned = set()
    graph._warn_fallback = lambda msg: graph._fallback_warned.add(msg)
    assert graph._synced_bucket(129) is None
    assert any("exceeds top bucket 128" in m for m in graph._fallback_warned)

    # 2. Verify eager _PhaseMoE._forward_resident_ep runs fixed EPLB (w13_full, w2_full + tables)
    #    for BOTH over-bucket (129 rows) and empty DP group (0 rows with ntp=16), matching canonical EP.
    torch.manual_seed(99)
    world_size, num_experts, base, extra, top_k, hidden = 4, 16, 4, 1, 4, 8
    hists = _skewed_histograms(num_layers=1, num_experts=num_experts)
    plan = build_fixed_eplb_plan(hists, world_size=world_size, extra_slots_per_rank=extra, tp_size=2)

    gate_w = torch.randn(num_experts, hidden, dtype=torch.float32) * 0.2
    gate_bias = torch.randn(num_experts, dtype=torch.float32) * 0.05
    # Distinct per-expert linear transform stored in w13[:, 0, :] (mocked fused_moe_bf16).
    expert_scales = torch.randn(num_experts, hidden, dtype=torch.float32)

    class _MockGate(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(gate_w)
            self.e_score_correction_bias = gate_bias
            self.num_experts_per_tok = top_k
            self.norm_topk_prob = True
            self.routed_scaling_factor = 1.0

        def route_local_ep(self, hidden_states, *, expert_start, num_local_experts, valid_mask=None, eplb_tables=None):
            assert isinstance(valid_mask, torch.Tensor) and valid_mask.dtype == torch.int32, (
                "eager EPLB route_local_ep must pass int32 valid_mask to match prewarmed Triton specialization"
            )
            logits = hidden_states.float() @ self.weight.t()
            return fused_ops.fused_hy4_router_topk(
                logits, self.e_score_correction_bias,
                top_k=self.num_experts_per_tok, norm_topk_prob=True,
                routed_scaling_factor=1.0, expert_start=expert_start,
                num_local_experts=num_local_experts, valid_mask=valid_mask,
                eplb_tables=eplb_tables,
            )

    class _ZeroShared(torch.nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)

    def _run_world_case(per_rank_rows: list[int]):
        ntp = max(per_rank_rows)
        xs = [torch.randn(n, hidden, dtype=torch.bfloat16) for n in per_rank_rows]
        padded_all = torch.cat(
            [
                torch.cat([x, torch.zeros(ntp - x.shape[0], hidden, dtype=torch.bfloat16)], dim=0)
                for x in xs
            ],
            dim=0,
        )

        # Canonical dense reference on padded_all
        ref_logits = padded_all.float() @ gate_w.t()
        gw, gi = fused_ops.fused_hy4_router_topk(
            ref_logits, gate_bias, top_k=top_k, norm_topk_prob=True,
            routed_scaling_factor=1.0, expert_start=0, num_local_experts=num_experts,
        )
        ref_all = torch.zeros_like(padded_all, dtype=torch.float32)
        for tok in range(padded_all.shape[0]):
            for k in range(top_k):
                e = int(gi[tok, k].item())
                ref_all[tok] += gw[tok, k] * (padded_all[tok].float() * expert_scales[e])

        # Run each rank's eager _PhaseMoE._forward_resident_ep with EPLB active
        rank_partials = []

        class _SingleRankCollectComm:
            def __init__(self, r):
                self._r = r

            def change_state(self, enable=True):
                from contextlib import nullcontext
                return nullcontext()

            def all_gather(self, out_t, in_t):
                out_t.copy_(padded_all)

            def reduce_scatter(self, out_t, in_t, op=None):
                rank_partials.append(in_t.float().clone())
                out_t.copy_(in_t[self._r * ntp:(self._r + 1) * ntp])

        _StubResidentEPMoELayer.num_tokens_per_rank = ntp
        gate = _MockGate()
        for r in range(world_size):
            experts = {str(e): torch.nn.Identity() for e in range(r * base, (r + 1) * base)}
            moe = _PhaseMoE(
                gate, _ZeroShared(), experts,
                phase=PHASE_DECODE, expert_range=range(r * base, (r + 1) * base), comm=None,
            )
            slots = list(plan.layers[0][r])
            w13_full = expert_scales[slots].unsqueeze(1).contiguous()
            w2_full = torch.zeros_like(w13_full)
            resident = _StubResidentEPMoELayer(
                layer_idx=1, w13=w13_full[:base], w2=w2_full[:base],
                comm=_SingleRankCollectComm(r), world_size=world_size,
                rank=r, expert_start=r * base, swiglu_limit=10.0,
            )
            moe._resident_ep_moe = resident
            ls, rc, rr = build_rank_eplb_tables(plan, r, torch.device("cpu"))
            moe._eplb_shards = (w13_full, w2_full)
            moe._eplb_layer_tables = (ls[0], rc[0], rr[0])
            out_r = moe._forward_resident_ep(xs[r])
            assert out_r.shape == (per_rank_rows[r], hidden)

        # Sum partials across all EP ranks and compare valid rows against canonical dense reference.
        eplb_sum = sum(rank_partials)
        for r, n in enumerate(per_rank_rows):
            if n > 0:
                s = r * ntp
                assert torch.allclose(eplb_sum[s:s + n], ref_all[s:s + n], rtol=1e-2, atol=2e-2)

    captured_slot_counts.clear()
    # Over-bucket case (129 > 128) + empty DP group (0 rows alongside 16 rows)
    _run_world_case([129, 129, 129, 129])
    _run_world_case([0, 16, 8, 0])
    assert captured_slot_counts and all(s == base + extra for s in captured_slot_counts)


def test_hy4_manager_declares_decode_eplb_support():
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager,
    )

    mgr = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    assert mgr.supports_decode_eplb() is True
    assert isinstance(SimpleNamespace(decode_eplb_mode="off").decode_eplb_mode, str)


def test_decode_step_graph_rank_local_metadata_corruption_fails_closed(monkeypatch):
    """Rank-local missing metadata in an armed decode graph must raise (never asymmetrically fall back)."""
    from batchgen.cuda_graph.graph_manager import BatchSizeBucketing
    from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
    from batchgen.models.wrappers import AttnWrapperBase

    graph = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
    graph.rank = 0
    graph._ladder_captured = True
    graph._step_active = False
    graph.dp_gloo_group = None
    graph.tp_size = 1
    graph.bucketing = BatchSizeBucketing([1, 4, 8, 16])
    graph.max_bucket = 16
    graph.index_topk = 2048
    graph._statics = {4: SimpleNamespace()}
    graph._graph_manager = SimpleNamespace()
    graph._require_signature = lambda *_a, **_kw: None
    graph._synced_bucket = lambda bsz: 4 if bsz <= 4 else None

    # 1. Missing KV manager on one rank -> RuntimeError (not return False)
    ps_no_kv = SimpleNamespace(
        phase="decode", gpu_paged_kv_manager=None, gpu_paged_kv_manager_aux=object(),
        cur_batch=[1, 2], max_seqlen=16, position_ids=torch.zeros(2, 1), cache_seqlens=torch.ones(2),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: ps_no_kv))
    with pytest.raises(RuntimeError, match="missing KV manager"):
        graph.begin_decode_step(torch.zeros(2, 1, dtype=torch.long))

    # 2. Missing position_ids/cache_seqlens after bucket sync -> RuntimeError
    ps_no_pos = SimpleNamespace(
        phase="decode", gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
        cur_batch=[1, 2], max_seqlen=16, position_ids=None, cache_seqlens=None,
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: ps_no_pos))
    with pytest.raises(RuntimeError, match="missing decode metadata"):
        graph.begin_decode_step(torch.zeros(2, 1, dtype=torch.long))

    # 3. Unexpected input_ids shape -> RuntimeError
    ps_bad_ids = SimpleNamespace(
        phase="decode", gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
        cur_batch=[1, 2], max_seqlen=16, position_ids=torch.zeros(2, 1), cache_seqlens=torch.ones(2),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: ps_bad_ids))
    with pytest.raises(RuntimeError, match="unexpected decode input_ids"):
        graph.begin_decode_step(torch.zeros(3, 1, dtype=torch.long))

    # 4. Single-row broadcastable position_ids / cache_seqlens for bsz=2 -> RuntimeError (no silent broadcast)
    ps_bcast_pos = SimpleNamespace(
        phase="decode", gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
        cur_batch=[1, 2], max_seqlen=16, position_ids=torch.zeros(1, 1), cache_seqlens=torch.ones(2),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: ps_bcast_pos))
    with pytest.raises(RuntimeError, match="refusing silent broadcast"):
        graph.begin_decode_step(torch.zeros(2, 1, dtype=torch.long))

    ps_bcast_seq = SimpleNamespace(
        phase="decode", gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object(),
        cur_batch=[1, 2], max_seqlen=16, position_ids=torch.zeros(2, 1), cache_seqlens=torch.ones(1),
    )
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: ps_bcast_seq))
    with pytest.raises(RuntimeError, match="refusing silent broadcast"):
        graph.begin_decode_step(torch.zeros(2, 1, dtype=torch.long))


@pytest.mark.skipif(
    int(__import__("os").environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available(),
    reason="Multi-GPU torchrun NCCL environment required (WORLD_SIZE >= 2)",
)
def test_fixed_eplb_distributed_nccl_e2e():
    """Live multi-GPU NCCL verification of hardened HY4 fixed EPLB (TPxDP=EP, H=6144, I=2048).

    Run via: torchrun --standalone --nproc_per_node=8 -m pytest -v tests/test_hy4_fixed_eplb.py -k distributed_nccl
    """
    import torch.distributed as dist
    from batchgen.distributed.device_communicators.pynccl import PyNcclCommunicator
    from batchgen.models.hy.hy_v4.config import HyV4Config
    from batchgen.models.hy.hy_v4.model import HyV4MoEGate
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import _PhaseMoE
    from batchgen.ops.moe import fused_moe_bf16_resident as res_mod
    from batchgen.contracts.parallel_declaration import PHASE_DECODE

    created_pg = False
    if not dist.is_initialized():
        dist.init_process_group("nccl")
        created_pg = True
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size >= 2 and world_size % 2 == 0
        local_rank = int(__import__("os").environ.get("LOCAL_RANK", str(rank % torch.cuda.device_count())))
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")

        h_dim, i_dim, base, extra, top_k = 6144, 2048, 8, 2, 8
        num_experts = world_size * base
        tp_size = world_size // 2
        dp_rank = rank // tp_size
        tp_rank = rank % tp_size
        tp_groups = [
            dist.new_group(list(range(g * tp_size, (g + 1) * tp_size)))
            for g in range(2)
        ]
        tp_group = tp_groups[dp_rank]
        world_comm = PyNcclCommunicator(dist.group.WORLD, device=device)
        assert world_comm.available

        hists = []
        for _ in range(2):
            row = [10.0] * num_experts
            row[0], row[1], row[min(12, num_experts - 1)] = 500.0, 300.0, 200.0
            hists.append(row)
        plan = build_fixed_eplb_plan(
            hists, world_size=world_size, extra_slots_per_rank=extra,
            first_k_dense_replace=1, tp_size=tp_size,
        )

        # 1. Pre-P2P digest consistency (matching PASS + single-rank tamper uniform FAIL)
        verify_fixed_eplb_plan_consistent(plan, rank=rank, device=device)
        bad_hists = [list(hists[0]), list(hists[1])]
        bad_hists[0][num_experts - 1] = 900.0
        bad_plan = build_fixed_eplb_plan(
            bad_hists, world_size=world_size, extra_slots_per_rank=extra,
            first_k_dense_replace=1, tp_size=tp_size,
        )
        with pytest.raises(ValueError, match="mismatch across ranks"):
            verify_fixed_eplb_plan_consistent(
                bad_plan if rank == world_size - 1 else plan, rank=rank, device=device,
            )

        # 2. Live P2P extra-slot replication & bitwise weight identity across all ranks
        def _make_w(logical_e: int):
            gen = torch.Generator(device=device).manual_seed(10000 + logical_e)
            w13 = (torch.randn((2 * i_dim, h_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
            w2 = (torch.randn((h_dim, i_dim), generator=gen, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
            return w13, w2

        w13_base = torch.empty((base, 2 * i_dim, h_dim), device=device, dtype=torch.bfloat16)
        w2_base = torch.empty((base, h_dim, i_dim), device=device, dtype=torch.bfloat16)
        for li in range(base):
            w13_base[li], w2_base[li] = _make_w(rank * base + li)
        w13_full, w2_full = replicate_extra_expert_slots(w13_base, w2_base, plan, 0, rank=rank)
        for si, le in enumerate(plan.layers[0][rank]):
            ew13, ew2 = _make_w(le)
            assert torch.equal(w13_full[si], ew13)
            assert torch.equal(w2_full[si], ew2)

        # 3. Full bijective + exact-plan 3-table validation
        ls, rc, rr = build_rank_eplb_tables(plan, rank, device)
        validate_rank_eplb_tables(
            (ls, rc, rr), {1: (w13_full, w2_full), 2: (w13_full, w2_full)},
            first_k_dense_replace=1, num_hidden_layers=3, num_logical_experts=num_experts,
            device=device, plan=plan, rank=rank,
        )

        # 4. Eager _PhaseMoE._forward_resident_ep (TPxDP=EP, non-zero shared expert) vs canonical
        cfg = HyV4Config(
            hidden_size=h_dim, n_routed_experts=num_experts, num_experts_per_tok=top_k,
            norm_topk_prob=True, routed_scaling_factor=1.0,
        )
        gate = HyV4MoEGate(cfg).to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            g_gen = torch.Generator(device=device).manual_seed(777)
            gate.weight.copy_(torch.randn((num_experts, h_dim), generator=g_gen, device=device, dtype=torch.bfloat16) * 0.02)
            gate.e_score_correction_bias.zero_()
            gate.e_score_correction_bias[0] = 6.0
            gate.e_score_correction_bias[1] = 3.0

        class _ScaleShared(torch.nn.Module):
            def forward(self, x):
                return x * (0.25 / tp_size)

        experts = {str(e): torch.nn.Identity() for e in range(rank * base, (rank + 1) * base)}
        moe_canon = _PhaseMoE(gate, _ScaleShared(), experts, phase=PHASE_DECODE, expert_range=range(rank * base, (rank + 1) * base), comm=None)
        moe_canon._resident_ep_moe = res_mod.ResidentEPMoELayer(
            layer_idx=1, w13=w13_full[:base], w2=w2_full[:base],
            comm=world_comm, world_size=world_size, rank=rank, expert_start=rank * base, swiglu_limit=10.0,
        )
        moe_canon.attn_tp_size, moe_canon.attn_tp_rank, moe_canon.attn_tp_group = tp_size, tp_rank, tp_group
        moe_canon._shared_tp_sharded = tp_size > 1

        moe_eplb = _PhaseMoE(gate, _ScaleShared(), experts, phase=PHASE_DECODE, expert_range=range(rank * base, (rank + 1) * base), comm=None)
        res_eplb = res_mod.ResidentEPMoELayer(
            layer_idx=1, w13=w13_full[:base], w2=w2_full[:base],
            comm=world_comm, world_size=world_size, rank=rank, expert_start=rank * base, swiglu_limit=10.0,
        )
        res_eplb.forward = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("canonical resident.forward called!"))
        moe_eplb._resident_ep_moe = res_eplb
        moe_eplb.attn_tp_size, moe_eplb.attn_tp_rank, moe_eplb.attn_tp_group = tp_size, tp_rank, tp_group
        moe_eplb._shared_tp_sharded = tp_size > 1
        moe_eplb._eplb_shards = (w13_full, w2_full)
        moe_eplb._eplb_layer_tables = (ls[0], rc[0], rr[0])

        orig_cap = res_mod._MAX_GLOBAL_TOKENS
        try:
            for case_name, dp_rows, cap in [
                ("over_bucket_129_129", [129, 129], 4096),
                ("empty_dp_0_130", [0, 130], 4096),
                ("prod_dual_tile_m384", [192, 192], 4096),
                ("multi_chunk_cap128", [129, 129], 128),
            ]:
                res_mod._MAX_GLOBAL_TOKENS = cap
                my_rows = dp_rows[dp_rank]
                local_sc = (my_rows + tp_size - 1) // tp_size if my_rows > 0 else 0
                ntp_t = torch.tensor([local_sc], device=device, dtype=torch.int64)
                dist.all_reduce(ntp_t, op=dist.ReduceOp.MAX)
                res_mod.ResidentEPMoELayer.set_num_tokens_per_rank(int(ntp_t.item()))

                x_gen = torch.Generator(device=device).manual_seed(500 + dp_rank * 17 + len(case_name))
                x = torch.randn((my_rows, h_dim), generator=x_gen, device=device, dtype=torch.bfloat16) * 0.5
                with torch.inference_mode():
                    out_c = moe_canon._forward_resident_ep(x)
                    out_e = moe_eplb._forward_resident_ep(x)
                assert out_e.shape == (my_rows, h_dim)
                if my_rows > 0:
                    tol = dict(rtol=2e-2, atol=2e-2)
                    assert out_c.float().norm().item() > 10.0
                    assert not torch.allclose(torch.zeros_like(out_c), out_c, **tol)
                    assert not torch.allclose(out_c * 0.5, out_c, **tol)
                    assert torch.allclose(out_e, out_c, **tol)
                dist.barrier()
        finally:
            res_mod._MAX_GLOBAL_TOKENS = orig_cap
    finally:
        if created_pg:
            dist.destroy_process_group()
