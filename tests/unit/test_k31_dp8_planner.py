"""CPU contracts for the K3.1 DP8 phase and its prefill memory plan."""

import pytest

from batchgen.config.config import EngineConfig
from batchgen.hardware.machine_family import DeviceFacts, MachineFamily
from batchgen.models.moonshotai.kimi_linear.machine_profile import (
    K3_GEOMETRY,
    dcp_query_weight_bytes,
    k3_engine_profile,
    streamed_prefill_workspace_bytes,
)
from batchgen.models.moonshotai.kimi_linear.planner import (
    KimiLinearPlanner,
    k31_dp8_prefill_bytes,
    k31_dp8_prefill_weight_bytes,
    requested_attention_group_size,
)

GIB = 1 << 30
B300 = DeviceFacts((10, 3), 148, int(267.68 * GIB), "x86_64")


def _plan(facts=B300, world=8, prefill=None, *, cp=False, kv_dtype="bfloat16",
          transport=None, **kwargs):
    config = EngineConfig()
    basic = config.Basic_Config
    basic.kv_dtype = kv_dtype
    basic.decode_attention_cp = cp
    basic.decode_comm_backend = transport
    basic.set_max_prompt_length(8192)
    basic.max_decoding_length = 128
    basic.world_size = world
    planner = KimiLinearPlanner(
        is_k3=True, attention_group_size=8, device_facts=facts,
        prefill_attention_group_size=prefill, **kwargs,
    )
    return planner.generate_config(config, "kimi_k31")


@pytest.mark.parametrize("requested", [None, 1])
def test_dp8_preserves_decode_and_reserves_local_workspace(requested):
    assert requested_attention_group_size(prefill_tp=requested, decode_tp=8, environ={}) == 8
    config = _plan(prefill=requested)
    layout = config.Basic_Config.server_layout
    assert layout.prefill.attention.render() == "dp:resident"
    assert layout.prefill.moe.render() == "ep8:streamed"
    assert layout.decode.attention.render() == "tp8:resident"
    batching = config.Module_Batching_Config
    assert batching.prefill_micro_batch_token_cap == 65536
    dsa_extra = 65536 * 84 * 1088 * 2 + 8192 * (132 * 576 + 180 * 512) * 2
    kda_extra = 65536 * 84 * 128 * 18 * 2
    moe_overlap_ring = 3 * 131072 * 3584 * 4
    assert batching.prefill_prefix_pool_workspace_bytes == (
        streamed_prefill_workspace_bytes(65536)
        + max(dsa_extra, kda_extra)
        + moe_overlap_ring
    )
    assert batching.prefill_prefix_pool_workspace_bytes > 43_578_640_896
    tp8 = _plan(prefill=8)
    assert tp8.Basic_Config.server_layout.prefill.attention.render() == "tp8:resident"
    assert config.GPU_Buffer_Config.kda_state_slots == tp8.GPU_Buffer_Config.kda_state_slots


@pytest.mark.parametrize("facts,world", [
    (DeviceFacts((9, 0), 78, 97871 << 20, "x86_64"), 32),
    (DeviceFacts((9, 0), 132, int(139.81 * GIB), "x86_64"), 16),
    (B300, 16),
])
def test_other_profiles_keep_tp8(facts, world):
    assert _plan(facts, world).Basic_Config.server_layout.prefill.attention.render() == "tp8:resident"
    with pytest.raises(ValueError, match="DP8 prefill"):
        _plan(facts, world, prefill=1)


def test_dp8_memory_identity():
    weights = 61258257408 + 11502465024 + 24310185984 + 9453961216 + 4697620480 + 1453326336
    assert k31_dp8_prefill_weight_bytes() == weights
    budget = k3_engine_profile(MachineFamily.B300, 8).decode_budget
    base = round((budget.non_slot_base_gib + budget.graph_reserve_gib) * GIB)
    state = 69 * 12 * 128 * (128 * 4 + 9 * 2)
    assert k31_dp8_prefill_bytes(353, 123, budget) == (
        base + 24 * 14877184 - (92 - 4) * 112 * 17547264 + weights
        + (354 + 64 * 8) * state + (353 + 63) * 8 + 123
    )


@pytest.mark.parametrize("requested", [None, 1])
@pytest.mark.parametrize("context", [None, 4096, 32768, 32769])
def test_dcp_dp8_funds_both_phases(requested, context):
    from batchgen.contracts.parallel_declaration import KV_CONTEXT_PARALLEL

    cfg = _plan(prefill=requested, cp=True, kv_dtype="fp8_e4m3",
                transport="mixed_comm", gpu_memory_frac=0.955,
                planned_row_context=context)
    layout = cfg.Basic_Config.server_layout
    assert layout.prefill.attention.render() == "dp:resident"
    assert layout.decode.attention.kv_shard == KV_CONTEXT_PARALLEL
    batching = cfg.Module_Batching_Config
    users = batching.MoE_decoding_micro_batch_size
    physical = cfg.GPU_Buffer_Config.kda_state_slots
    assert physical == users + 1 + 16
    assert users % 8 == 0
    buckets = cfg.Basic_Config.decode_graph_buckets
    assert buckets == sorted(set(buckets)) and buckets[-1] == users
    if users >= 480:
        assert {400, 432, 464, 480} <= set(buckets)

    budget = k3_engine_profile(MachineFamily.B300, 8).decode_budget.for_launch(
        total_bytes=B300.total_memory_bytes, memory_fraction=0.955,
        transport="mixed_comm", resident_query_bytes=dcp_query_weight_bytes(),
    )
    limit = int(budget.budget_gib * GIB)
    workspace = batching.prefill_prefix_pool_workspace_bytes
    assert k31_dp8_prefill_bytes(physical, workspace, budget) <= limit
    # Rank zero takes the first page in every stripe, including a partial tail.
    primary = cfg.Host_Paged_KV_Config
    assert primary.bytes_per_token == 576
    page = primary.page_size
    local_tokens = -(-(context or 4096) // (8 * page)) * page
    kv_per_user = local_tokens * 24 * (576 + 128 + 4)
    fixed = round((budget.non_slot_base_gib + budget.graph_reserve_gib) * GIB)
    decode = (fixed + K3_GEOMETRY.kda_null_slot_bytes
              + physical * K3_GEOMETRY.kda_indexed_slot_bytes + users * kv_per_user)
    assert decode <= limit
    if context in (None, 4096):
        assert users == 768
        assert k31_dp8_prefill_bytes(physical + 8, workspace, budget) > limit
    else:
        assert decode + 8 * (K3_GEOMETRY.kda_indexed_slot_bytes + kv_per_user) > limit
        if context == 32768:
            assert 480 <= users <= 512


def test_dcp_dp8_explicit_slots_must_fit_both_phases():
    sizing = dict(cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm",
                  gpu_memory_frac=0.955)
    # Explicit sizes need not be aligned, but include every reserved row.
    cfg = _plan(**sizing, prefill=1, num_kda_slots=769)
    assert cfg.Basic_Config.decode_graph_buckets[-1] == 769
    assert cfg.GPU_Buffer_Config.kda_state_slots == 769 + 17
    for requested in (None, 1):
        with pytest.raises(ValueError, match="DP8 prefill requires .* bytes"):
            _plan(**sizing, prefill=requested, num_kda_slots=776)
    with pytest.raises(ValueError, match="exceeds capacity"):
        _plan(**sizing, prefill=1, num_kda_slots=512, planned_row_context=32768)
    tp = _plan(**sizing, prefill=8)
    assert tp.Module_Batching_Config.MoE_decoding_micro_batch_size == 944


def test_budget_deficit_preserves_tp8_unless_dp_was_requested(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear import planner

    monkeypatch.setattr(planner, "k31_dp8_prefill_weight_bytes", lambda: 268 * GIB)
    assert _plan().Basic_Config.server_layout.prefill.attention.render() == "tp8:resident"
    with pytest.raises(ValueError, match="DP8 prefill requires .* bytes"):
        _plan(prefill=1)
    with pytest.raises(ValueError, match="DP8 prefill cannot fund one decode attention group"):
        _plan(cp=True, kv_dtype="fp8_e4m3")


def test_built_strategy_matches_planner():
    from types import SimpleNamespace

    from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
        KimiLinearParallelStrategyManager as Strategy,
    )
    from batchgen.contracts.parallel_declaration import check_planned_server_layout

    cfg = SimpleNamespace(model_type="kimi_k31", kda_num_heads=96, kda_head_dim=128,
                          n_routed_experts=896, num_dsa_layers=24)
    config = _plan()
    planned = config.Basic_Config.server_layout
    check_planned_server_layout(Strategy, planned, 8)
    manager = Strategy(cfg, config, None, None, {}, 3, 3, 8)
    assert manager._attn_tp_hl == 12
    assert manager.default_prefill_moe_mode() == "streamed_sp8"
    assert manager.parallel_declaration() == planned.declaration()
