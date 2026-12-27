# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU contracts for derived DP8 KDA slot sizing on Kimi-K3.1."""

import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.config.config import EngineConfig
from batchgen.hardware.machine_family import DeviceFacts, MachineFamily
from batchgen.models.moonshotai.kimi_linear import dp8_weights
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.machine_profile import (
    K3_GEOMETRY,
    dcp_query_weight_bytes,
    k3_engine_profile,
)
from batchgen.models.moonshotai.kimi_linear.planner import (
    K31_DP8_KDA_SLOTS,
    KimiLinearPlanner,
    k31_dp8_kda_slot_bytes,
    k31_dp8_prefix_pool_reserve_bytes,
    k31_dp8_prefill_bytes,
    solve_k31_dp8_kda_slots,
)

GIB = 1 << 30
B300 = DeviceFacts((10, 3), 148, int(267.68 * GIB), "x86_64")
H200 = DeviceFacts((9, 0), 132, int(139.81 * GIB), "x86_64")
H20 = DeviceFacts((9, 0), 78, 97871 << 20, "x86_64")


def _plan(
    facts=B300,
    world=8,
    prefill=None,
    *,
    cp=False,
    kv_dtype="fp8_e4m3",
    transport="mixed_comm",
    gpu_memory_frac=0.955,
    planned_row_context=3840,
    num_kda_slots=None,
):
    config = EngineConfig()
    basic = config.Basic_Config
    basic.kv_dtype = kv_dtype
    basic.decode_attention_cp = cp
    basic.decode_comm_backend = transport
    basic.set_max_prompt_length(8192)
    basic.max_decoding_length = 128
    basic.world_size = world
    planner = KimiLinearPlanner(
        is_k3=True,
        attention_group_size=8,
        device_facts=facts,
        prefill_attention_group_size=prefill,
        gpu_memory_frac=gpu_memory_frac,
        planned_row_context=planned_row_context,
        num_kda_slots=num_kda_slots,
    )
    return planner, planner.generate_config(config, "kimi_k31")


def test_dp8_kda_slot_byte_identity_and_linearity():
    # 69 KDA layers x 96 heads x 128 head_dim x (128*4 FP32 recurrent + 3*3*2 BF16 conv) + 8B indices
    expected_null = 69 * 96 * 128 * (128 * 4 + 3 * 3 * 2)
    assert expected_null == 8 * K3_GEOMETRY.kda_null_slot_bytes
    assert k31_dp8_kda_slot_bytes() == expected_null + 8 == 449_372_168

    budget = k3_engine_profile(MachineFamily.B300, 8).decode_budget
    base = k31_dp8_prefill_bytes(529, 0, budget)
    assert base == k31_dp8_prefill_bytes(529, 0, budget, dp8_kda_slots=K31_DP8_KDA_SLOTS)
    for slots in (64, 80, 91, 112):
        assert (
            k31_dp8_prefill_bytes(529, 0, budget, dp8_kda_slots=slots) - base
            == (slots - K31_DP8_KDA_SLOTS) * k31_dp8_kda_slot_bytes()
        )
    with pytest.raises(ValueError, match="dp8_kda_slots must be positive"):
        k31_dp8_prefill_bytes(529, 0, budget, dp8_kda_slots=0)


def test_dp8_slot_budget_raises_dp8_slots_with_zero_decode_kv_loss():
    """BCT config (no-DCP, FP8, mixed_comm, frac=0.955, ctx=3840)."""
    planner_dp8, cfg = _plan()
    _, cfg_tp8 = _plan(prefill=8)

    # 1. Decode slot count and device KV budget are 100% invariant.
    assert cfg.Module_Batching_Config.MoE_decoding_micro_batch_size == 512
    assert cfg.GPU_Buffer_Config.kda_state_slots == 529
    assert cfg.GPU_Buffer_Config.kda_state_slots == cfg_tp8.GPU_Buffer_Config.kda_state_slots
    assert cfg.Basic_Config.decode_graph_buckets == cfg_tp8.Basic_Config.decode_graph_buckets

    # 2. Wide 131,072-row MoE stripe and persistent mixed_comm are preserved.
    batching = cfg.Module_Batching_Config
    assert batching.k3_prefill_grouped_chunk_rows == 131_072
    assert batching.mixed_comm_persistent_across_prefill is True

    # 3. Exact K3 solve funds 81 DP8 KDA slots (65 seqs/rank = 520 seqs/wave)
    #    after holding back the 2x-chunk in-wave prefix pool reserve (2048 pages).
    slots = cfg.GPU_Buffer_Config.dp8_prefill_kda_slots
    assert slots == 81
    assert (slots - cfg.GPU_Buffer_Config.kda_prefix_segment_slots) * 8 == 520

    # 4. Tightness against K3 budget (including persistent transport and prefix pool reserves).
    profile = k3_engine_profile(MachineFamily.B300, 8)
    budget = planner_dp8._launch_budget(profile)
    available = int(budget.budget_gib * GIB)
    ws = batching.prefill_prefix_pool_workspace_bytes
    transport = round(budget.transport_gib * GIB)
    pool_reserve = k31_dp8_prefix_pool_reserve_bytes(batching.prefill_micro_batch_token_cap)
    assert pool_reserve == 2 * 1024 * (24 * 64 * (576 + 128) * 2) == 4_429_185_024
    assert k31_dp8_prefill_bytes(529, ws, budget, dp8_kda_slots=slots) + transport + pool_reserve <= available
    assert k31_dp8_prefill_bytes(529, ws, budget, dp8_kda_slots=slots + 1) + transport + pool_reserve > available

    # 5. Prefix-pool preservation invariant: against baseline live free memory
    #    post-D2P at 63 slots, 81 slots still leaves >2,600 prefix pool pages
    #    (>> 2,048 needed for full 64K chunk + 64K shared prefix).
    live_free_post_d2p_at_63 = 65_604_616_192
    extra_state_bytes = (slots - K31_DP8_KDA_SLOTS) * k31_dp8_kda_slot_bytes()
    projected_live_free = live_free_post_d2p_at_63 - extra_state_bytes
    pool_page_bytes = 24 * 64 * (576 + 128) * 2
    projected_pool_pages = (projected_live_free - ws) // pool_page_bytes
    assert projected_pool_pages >= 2600


def test_c4_b512_dcp_preserves_prefix_pool_reserve():
    """C4 B=512 (DCP, FP8, mixed_comm, frac=0.955, num_kda_slots=512) reserves prefix pool."""
    planner, cfg = _plan(cp=True, planned_row_context=None, num_kda_slots=512)
    assert cfg.Module_Batching_Config.MoE_decoding_micro_batch_size == 512
    assert cfg.GPU_Buffer_Config.kda_state_slots == 529
    slots = cfg.GPU_Buffer_Config.dp8_prefill_kda_slots
    assert slots == 78
    wave_seqs = (slots - cfg.GPU_Buffer_Config.kda_prefix_segment_slots) * 8
    assert wave_seqs == 496

    budget = planner._launch_budget(k3_engine_profile(MachineFamily.B300, 8))
    available = int(budget.budget_gib * GIB)
    ws = cfg.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
    transport = round(budget.transport_gib * GIB)
    pool_reserve = k31_dp8_prefix_pool_reserve_bytes(
        cfg.Module_Batching_Config.prefill_micro_batch_token_cap
    )
    assert k31_dp8_prefill_bytes(529, ws, budget, dp8_kda_slots=slots) + transport + pool_reserve <= available
    assert k31_dp8_prefill_bytes(529, ws, budget, dp8_kda_slots=slots + 1) + transport + pool_reserve > available


def test_tight_dcp_keeps_decode_768_and_baseline_dp8_slots():
    """Tight DCP (ctx=4096) keeps decode users=768 and stays safely at 63 DP8 slots."""
    _, cfg = _plan(cp=True, planned_row_context=4096)
    assert cfg.Module_Batching_Config.MoE_decoding_micro_batch_size == 768
    assert cfg.GPU_Buffer_Config.kda_state_slots == 785
    assert cfg.GPU_Buffer_Config.dp8_prefill_kda_slots == K31_DP8_KDA_SLOTS == 63


def test_default_bf16_and_non_dp8_profiles():
    _, bf16 = _plan(kv_dtype="bfloat16", transport=None, gpu_memory_frac=None, planned_row_context=None)
    _, bf16_tp8 = _plan(
        prefill=8, kv_dtype="bfloat16", transport=None, gpu_memory_frac=None, planned_row_context=None
    )
    assert bf16.GPU_Buffer_Config.kda_state_slots == bf16_tp8.GPU_Buffer_Config.kda_state_slots
    assert bf16.GPU_Buffer_Config.dp8_prefill_kda_slots == 102
    assert bf16_tp8.GPU_Buffer_Config.dp8_prefill_kda_slots is None

    for facts, world in ((H200, 16), (H20, 32), (B300, 16)):
        _, cfg = _plan(
            facts=facts,
            world=world,
            kv_dtype="bfloat16",
            transport=None,
            gpu_memory_frac=None,
            planned_row_context=None,
        )
        assert cfg.Basic_Config.server_layout.prefill.attention.render() == "tp8:resident"
        assert cfg.GPU_Buffer_Config.dp8_prefill_kda_slots is None


def test_solve_k31_dp8_kda_slots_validation():
    budget = k3_engine_profile(MachineFamily.B300, 8).decode_budget.for_launch(
        total_bytes=B300.total_memory_bytes,
        memory_fraction=0.955,
        transport="mixed_comm",
        resident_query_bytes=dcp_query_weight_bytes(),
    )
    with pytest.raises(ValueError, match="min_slots must be positive"):
        solve_k31_dp8_kda_slots(529, 0, budget, min_slots=0)
    with pytest.raises(ValueError, match="extra_reserved_bytes must be non-negative"):
        solve_k31_dp8_kda_slots(529, 0, budget, extra_reserved_bytes=-1)
    with pytest.raises(ValueError, match="prefix_pool_reserve_bytes must be non-negative"):
        solve_k31_dp8_kda_slots(529, 0, budget, prefix_pool_reserve_bytes=-1)
    with pytest.raises(ValueError, match="DP8 prefill baseline .* requires"):
        solve_k31_dp8_kda_slots(529, 260 * GIB, budget)
    with pytest.raises(ValueError, match="chunk_tokens must be non-negative"):
        k31_dp8_prefix_pool_reserve_bytes(-1)
    with pytest.raises(ValueError, match="page_tokens must be positive"):
        k31_dp8_prefix_pool_reserve_bytes(65536, page_tokens=0)
    assert k31_dp8_prefix_pool_reserve_bytes(0) == 0


def test_dp8_arena_bytes_scales_exact_per_slot_delta():
    cfg = KimiLinearConfig.from_json(
        Path(dp8_weights.__file__).parents[1] / "kimi_k3" / "assets" / "config.json"
    )
    cfg.dsa_config = {"index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048}
    layers = [
        NS(self_attn=NS(), mlp=NS())
        if i < cfg.first_k_dense_replace
        else NS(
            self_attn=NS(),
            block_sparse_moe=NS(
                gate=NS(
                    weight=NS(
                        ndim=2,
                        is_meta=False,
                        dtype=torch.bfloat16,
                        shape=(cfg.n_routed_experts, cfg.hidden_size),
                    )
                )
            ),
        )
        for i in range(cfg.num_hidden_layers)
    ]
    psm = NS(
        loaded_model_config=cfg,
        model=NS(model=NS(layers=layers)),
        _latent_projections_sharded=lambda: True,
        _dcp_replicate_q_proj=False,
    )
    base_arena = dp8_weights.dp8_arena_bytes(psm, 63)
    expanded_arena = dp8_weights.dp8_arena_bytes(psm, 91)
    assert expanded_arena - base_arena == (91 - 63) * 8 * K3_GEOMETRY.kda_null_slot_bytes


def test_psm_consumes_planned_dp8_kda_slots(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        KimiLinearKDAWrapper as Owner,
    )
    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        KimiLinearParallelStrategyManager as Strategy,
    )
    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        phase_state,
    )
    from batchgen.models.moonshotai.kimi_linear.vocab_parallel import (
        VocabParallelEmbedding,
        VocabParallelLMHead,
    )
    from tests.triton_cpu_stub import install_triton_cpu_stub

    before = set(sys.modules)
    install_triton_cpu_stub()
    try:
        import batchgen.kv_cache.kda_state_gpu_manager  # noqa: F401
    finally:
        for name in set(sys.modules) - before:
            if name.startswith("triton") and getattr(
                sys.modules[name], "__batchgen_cpu_stub__", False
            ):
                del sys.modules[name]
    from batchgen.cuda_graph import vmm_arena

    seen_arena_slots = []
    arena = NS(
        device=torch.device("cpu"),
        is_mapped=False,
        close=Mock(),
        carve=lambda shape, dtype: torch.empty(shape, dtype=dtype),
    )
    arena.map = Mock(side_effect=lambda: setattr(arena, "is_mapped", True))
    arena.unmap = Mock(side_effect=lambda: setattr(arena, "is_mapped", False))
    monkeypatch.setattr(vmm_arena, "VmmArena", Mock(return_value=arena))
    monkeypatch.setattr(
        dp8_weights,
        "dp8_arena_bytes",
        lambda _psm, slots: (seen_arena_slots.append(slots) or 1024),
    )
    monkeypatch.setattr(phase_state, "bind_phase", Mock())
    for key in ("state_manager", "slot_manager", "layer_pools", "_pool_levels"):
        monkeypatch.setattr(Owner, key, None)
    Owner.init_state_pools([0], 2, 12, 2, 4, 24, "cpu", torch.bfloat16, recurrent_layout="vk")

    m = Strategy.__new__(Strategy)
    m.world_size = m._attn_tp_size = m._streamed_expert_group_size = 8
    m._attn_tp_group = None
    m.rank = m.global_rank = 0
    m._dp8_prefill = True
    m._stream_all_modules = False
    m._kda_segment_slots = 16
    m._prefill_moe_mode = "streamed_sp8"
    m._distributed_weight_transport = "host_rdma"
    m._prefill_moe_scheme = lambda: "ep"
    m._streamed_sp8_buffer = None
    m.loaded_model_config = NS(
        hidden_size=4,
        kda_num_heads=96,
        kda_head_dim=2,
        kda_conv_size=4,
        num_hidden_layers=1,
        is_kda_layer=lambda i: True,
        linear_attn_config=True,
    )
    m.engine_config = NS(
        Basic_Config=NS(device_torch="cpu", decode_graph_buckets=[1]),
        GPU_Buffer_Config=NS(dp8_prefill_kda_slots=91),
    )
    layer = NS(self_attn=NS(module=NS(num_heads=12)))
    m.model = NS(
        model=NS(
            layers=[layer],
            refresh_phase_weights=Mock(),
            embed_tokens=VocabParallelEmbedding(torch.ones(2, 4), 0, None),
        ),
        lm_head=VocabParallelLMHead(torch.ones(2, 4), 16, 8, None),
        modules=lambda: [],
    )
    m._build_weight_copy_task = lambda: {}
    m._decode_moe_is_resident = lambda: False
    m._release_resident_ep_decode = Mock()
    m._init_streamed_sp8_prefill = Mock()
    m._init_decode_graph = Mock()
    refill = Mock(side_effect=lambda group, scratch: scratch.fill_(0))
    monkeypatch.setattr(
        dp8_weights,
        "build_dp8_prefill_bundle",
        Mock(return_value=NS(bindings=[], refill=refill)),
    )

    # Pre-activation limit reads planned 91 - 16 = 75 seqs/rank.
    assert m.prefill_sequence_limits() == {"max_sequences_per_rank": 75}
    m._enter_prefill()
    assert seen_arena_slots == [91]
    assert m.get_prefill_kda_state_manager().get_stats().num_total_state_items == 91
    assert m.prefill_sequence_limits() == {"max_sequences_per_rank": 75}
    m._enter_decoding()

    # Invalid non-positive planned slot count fails fast.
    m.engine_config.GPU_Buffer_Config.dp8_prefill_kda_slots = 0
    with pytest.raises(ValueError, match="dp8_prefill_kda_slots must be positive"):
        m._dp8_kda_slots()
