"""K3 machine-profile rows: completeness, sources and the derivations.

The derivation tests recompute, from the recorded rates and memory inputs,
the weight-stream crossover and HBM use of every prefill cap and the GPU KV
solve behind kv-solved KDA slot counts. A knob that violates its derivation
must carry an explicit exception reason, and an exception on a knob that
satisfies its derivation is stale and fails too.
"""

import pytest

from batchgen.hardware.machine_family import MachineFamily, signature_for
from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
    custom_allreduce_device_bytes,
)
from batchgen.models.moonshotai.kimi_linear.machine_profile import (
    CUSTOM_AR_META_SIZE_BYTES,
    K3_FAMILY_RATES,
    K3_GEOMETRY,
    K3_PREFILL_ACTIVATION_BYTES_PER_ROW,
    K3_PROFILE_ATTENTION_GROUP_SIZE,
    K3_PROFILES,
    K3_STREAMED_PREFILL_HEADROOM_GIB,
    UnsupportedK3TopologyError,
    decode_custom_allreduce_device_gib,
    decode_mixed_comm_device_gib,
    k3_engine_profile,
    k3_profile_knob_names,
    solve_kda_user_slots,
    streamed_prefill_workspace_bytes,
)

GIB = 1024 ** 3
ROWS = list(K3_PROFILES.values())
IDS = [f"{row.family.value}-w{row.world_size}" for row in ROWS]


def test_the_supported_topologies_are_exactly_these():
    assert sorted((fam.value, world) for fam, world in K3_PROFILES) == [
        ("b300", 8), ("b300", 16), ("gb300", 8), ("h20", 32), ("h200", 16), ("h200", 32),
    ]


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_row_is_complete_and_every_knob_is_sourced(row):
    assert K3_PROFILES[(row.family, row.world_size)] is row
    assert row.world_size == row.num_nodes * signature_for(row.family).gpus_per_node
    knobs = set(k3_profile_knob_names())
    assert set(row.sources) == knobs
    assert all(isinstance(text, str) and text.strip() for text in row.sources.values())
    assert set(row.derivation_exceptions) <= knobs
    for name in knobs:
        value = getattr(row, name)
        assert isinstance(value, (bool, int)), name
        if not isinstance(value, bool):
            assert value >= 0, name
    assert row.decode_budget.source.strip()
    assert K3_PROFILE_ATTENTION_GROUP_SIZE == 8


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_grouped_gemm_tune_ceiling(row):
    # The planner passes grouped chunk rows as moe_tune_max_tokens.
    assert row.prefill_grouped_chunk_rows == {
        MachineFamily.H20: 2_048,
        MachineFamily.H200: 32_768,
        MachineFamily.B300: 65_536,
        MachineFamily.GB300: 65_536,
    }[row.family]


def test_b300_grouped_ceiling_reaches_exact_tactic_lookup(monkeypatch):
    from types import SimpleNamespace

    from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash

    rows = K3_PROFILES[MachineFamily.B300, 8].prefill_grouped_chunk_rows
    cfg = SimpleNamespace(
        routing=SimpleNamespace(num_experts=896),
        experts=SimpleNamespace(local_num_experts=112, intermediate_size=3072),
        execution=SimpleNamespace(tune_max_num_tokens=rows),
        finalize=SimpleNamespace(do_finalize=True),
    )
    layer = SimpleNamespace(config=cfg, runners=[])
    shard = flash.FlashinferTrtllmLayerShard(112, 3072, 3584, layer, None, object(), {})
    pack = SimpleNamespace(
        num_tokens=rows, routing_input_mode="unpacked",
        hidden_states_q=SimpleNamespace(is_cuda=True, device="cuda:0"),
    )
    monkeypatch.setattr(flash.torch.cuda, "get_device_capability", lambda device: (10, 3))
    sentinel = object()
    monkeypatch.setitem(
        flash._CALIBRATED_TRTLLM_FP4_TACTICS, (10, 896, 112, 3072, 3584, rows), sentinel,
    )
    monkeypatch.setattr(shard, "_calibrated_winner", lambda *args: args[-1])
    assert shard.prefill_chunk_rows == rows
    # An exact measured shape is the only candidate.
    assert shard._cached_winner(pack, None) == ((sentinel,), None)
    pack.num_tokens += 1
    assert shard._cached_winner(pack, None) == (None, None)


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_collective_stripe_policy_at_streamed_cap(row):
    tp = K3_PROFILE_ATTENTION_GROUP_SIZE
    cap = row.prefill_micro_batch_token_cap
    threshold = row.prefill_collective_stripe_threshold_rows
    if row.family == MachineFamily.B300 and row.world_size == 8:
        assert threshold == 8_192
        assert cap == 524_288
        assert cap // 2 == 4 * row.prefill_grouped_chunk_rows
        return

    for extra in range(tp):
        node_rows = ((cap + extra + tp - 1) // tp) * tp
        assert node_rows <= threshold
    if row.family in (MachineFamily.B300, MachineFamily.GB300):
        assert cap == 524_288
        assert threshold == cap + tp


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_every_row_prefills_streamed_by_default(row):
    # The parallel strategy manager's server prefill mode is streamed_sp8
    # whenever the LatentMoE projections are TP-sharded (POIS 2026-11-09:
    # every prefill default is streaming).
    assert row.shard_latent_projections is True


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_resident_chunk_rows_exist_exactly_with_a_resident_cap(row):
    assert (row.resident_prefill_chunk_rows > 0) == (
        row.resident_ep_prefill_token_cap > 0
    )


def _exception(row, knob, needed, keyword):
    reason = row.derivation_exceptions.get(knob)
    if needed:
        assert reason is not None and keyword in reason, (
            f"{row.family.value}: {knob} violates its derivation without a "
            f"{keyword!r} exception"
        )
    return reason


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_streamed_cap_against_crossover_and_hbm(row):
    rates = K3_FAMILY_RATES[row.family]
    crossover = rates.stream_seconds_per_layer / rates.compute_seconds_per_row
    cap = row.prefill_micro_batch_token_cap
    hbm_gib = cap * K3_PREFILL_ACTIVATION_BYTES_PER_ROW / GIB
    budget = row.decode_budget
    free_gib = budget.budget_gib - budget.prefill_non_expert_gib

    stream_bound = cap < crossover
    overrun = hbm_gib > free_gib
    reason = row.derivation_exceptions.get("prefill_micro_batch_token_cap")
    if stream_bound:
        _exception(row, "prefill_micro_batch_token_cap", True, "stream-bound")
    if overrun:
        _exception(row, "prefill_micro_batch_token_cap", True, "tracked")
    if not (stream_bound or overrun):
        assert reason is None, f"stale exception on {row.family.value}: {reason}"


def test_workspace_is_one_cap_sized_pass_plus_headroom():
    cap = 262_144
    need = streamed_prefill_workspace_bytes(cap)
    assert need == int(
        cap * K3_PREFILL_ACTIVATION_BYTES_PER_ROW
        + K3_STREAMED_PREFILL_HEADROOM_GIB * GIB
    )
    # measured: a 262,144-row pass raised reserved memory by 66.0 GB
    assert cap * K3_PREFILL_ACTIVATION_BYTES_PER_ROW == pytest.approx(66.0e9, rel=1e-9)
    assert streamed_prefill_workspace_bytes(2 * cap) > need


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_pool_workspace_holds_a_cap_sized_pass(row):
    # The in-wave pool takes the free memory minus the workspace, so a
    # workspace smaller than one cap-sized pass starves the first pool-served
    # wave. A row that knowingly violates this says so.
    if row.prefix_pool_workspace_bytes == 0:
        assert "prefix_pool_workspace_bytes" not in row.derivation_exceptions
        return
    short = row.prefix_pool_workspace_bytes < streamed_prefill_workspace_bytes(
        row.prefill_micro_batch_token_cap
    )
    reason = row.derivation_exceptions.get("prefix_pool_workspace_bytes")
    if short:
        _exception(row, "prefix_pool_workspace_bytes", True, "tracked")
    else:
        assert reason is None, f"stale exception on {row.family.value}: {reason}"


@pytest.mark.parametrize("world_size", [16, 32])
def test_h200_rows_take_the_saturated_cap_and_a_derived_workspace(world_size):
    row = k3_engine_profile(MachineFamily.H200, world_size)
    assert row.prefill_micro_batch_token_cap == 262_144
    assert row.prefix_pool_workspace_bytes == streamed_prefill_workspace_bytes(262_144)
    assert not row.derivation_exceptions
    # several times the crossover: compute hides the weight stream
    rates = K3_FAMILY_RATES[MachineFamily.H200]
    crossover = rates.stream_seconds_per_layer / rates.compute_seconds_per_row
    assert row.prefill_micro_batch_token_cap > 4 * crossover
    # the pass and a non-empty pool both fit in what prefill leaves free
    budget = row.decode_budget
    free_bytes = (budget.budget_gib - budget.prefill_non_expert_gib) * GIB
    assert row.prefix_pool_workspace_bytes < free_bytes


def test_h200_four_node_row_states_what_is_measured_and_what_is_inherited():
    row = k3_engine_profile(MachineFamily.H200, 32)
    two_node = k3_engine_profile(MachineFamily.H200, 16)
    assert row.num_nodes == 4
    assert row.decode_budget.prefill_non_expert_gib == pytest.approx(52.73)
    # an EP32 rank holds half the EP16 resident shard
    assert two_node.decode_budget.non_slot_base_gib - row.decode_budget.non_slot_base_gib == (
        pytest.approx(42.10, abs=0.01)
    )
    assert row.kda_slots_basis.startswith("inherited:")
    for knob in ("kda_user_slots", "resident_ep_prefill_token_cap"):
        assert getattr(row, knob) == getattr(two_node, knob)
        assert "provisional" in row.sources[knob]


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_resident_cap_fits_beside_the_resident_shard(row):
    cap = row.resident_ep_prefill_token_cap
    if cap == 0:
        assert "resident_ep_prefill_token_cap" not in row.derivation_exceptions
        return
    activation = cap * K3_PREFILL_ACTIVATION_BYTES_PER_ROW
    fp32_output = row.world_size * cap * K3_GEOMETRY.hidden_size * 4
    need_gib = (activation + fp32_output) / GIB
    budget = row.decode_budget
    free_gib = (
        budget.budget_gib
        - K3_GEOMETRY.resident_shard_bytes(row.world_size) / GIB
        - budget.prefill_non_expert_gib
    )
    assert need_gib <= free_gib or "tracked" in row.derivation_exceptions.get(
        "resident_ep_prefill_token_cap", ""
    )


@pytest.mark.parametrize("row", ROWS, ids=IDS)
def test_kda_slots_follow_their_stated_basis(row):
    basis = row.kda_slots_basis
    if basis == "kv-solve":
        solved = solve_kda_user_slots(
            row.decode_budget,
            extra_physical_slots=1 + 16,
        )
        assert row.kda_user_slots <= solved
        # the largest TP-size multiple at or below the solve
        assert row.kda_user_slots % 8 == 0
        assert row.kda_user_slots + 8 > solved
    else:
        assert basis.startswith(("measured:", "inherited:")), basis


def test_resident_shard_geometry_matches_the_measured_shards():
    # measured: 168.39 GiB/rank single-node EP8, 84.19 GiB/rank two-node EP16
    assert K3_GEOMETRY.resident_shard_bytes(8) / GIB == pytest.approx(168.39, abs=0.01)
    assert K3_GEOMETRY.resident_shard_bytes(16) / GIB == pytest.approx(84.19, abs=0.01)


def test_custom_ar_device_bytes_identity():
    # (meta + max_size) + max_size + rank_data
    assert CUSTOM_AR_META_SIZE_BYTES == 4_864
    assert custom_allreduce_device_bytes(CUSTOM_AR_META_SIZE_BYTES) == (
        (4_864 + 8 * 1024 * 1024) + 8 * 1024 * 1024 + 8 * 1024 * 1024
    )
    assert decode_custom_allreduce_device_gib() == pytest.approx(
        25_170_688 / GIB
    )


def test_mixed_comm_device_bytes_preserves_b300_360_slots():
    # 8-GPU NVSwitch workspace bytes for mixed_comm transport
    assert decode_mixed_comm_device_gib() == pytest.approx(429_916_160 / GIB)
    row = k3_engine_profile(MachineFamily.B300, 8)
    nccl_base = row.decode_budget.non_slot_base_gib - decode_custom_allreduce_device_gib()
    from dataclasses import replace
    mc_budget = replace(
        row.decode_budget,
        non_slot_base_gib=nccl_base + decode_mixed_comm_device_gib(),
    )
    solved = solve_kda_user_slots(mc_budget, extra_physical_slots=17)
    assert solved >= 360.0
    assert int(solved // 8) * 8 == 360


def test_b300_slot_solve_reproduces_the_stated_derivation():
    row = k3_engine_profile(MachineFamily.B300, 8)
    budget = row.decode_budget
    # measured at frac 0.85 with 273 physical slots: 208.13 GiB in use under
    # the NCCL transport, plus the default-ON custom AR device bytes
    assert budget.non_slot_base_gib == pytest.approx(
        193.85 + decode_custom_allreduce_device_gib(), abs=0.01
    )
    assert budget.budget_gib == pytest.approx(254.30, abs=0.01)
    assert K3_GEOMETRY.kv_bytes_per_token * 4096 / GIB == pytest.approx(0.1055, abs=1e-4)
    solved = solve_kda_user_slots(budget, extra_physical_slots=17)
    # Reconstruct the measured-layout solve before the null row and second
    # int32 index buffer. The extra index covers user and reserved slots.
    row_bytes = (K3_GEOMETRY.kda_slot_bytes
                 + budget.full_length_tokens * K3_GEOMETRY.kv_bytes_per_token)
    memory_delta = K3_GEOMETRY.kda_null_slot_bytes + 4 * (solved + 17)
    historical_solve = solved + memory_delta / row_bytes
    assert historical_solve == pytest.approx(364.7, abs=0.1)
    assert row.kda_user_slots == 360
    assert "provisional" in row.sources["kda_user_slots"]


def test_b300_two_node_base_excludes_the_custom_ar_bytes():
    # custom AR is refused by name at world 16, so the W16 non-slot base is
    # the NCCL-transport W8 base minus the shard halving, with no AR term.
    w8 = k3_engine_profile(MachineFamily.B300, 8)
    w16 = k3_engine_profile(MachineFamily.B300, 16)
    shard_diff = (
        K3_GEOMETRY.resident_shard_bytes(8) - K3_GEOMETRY.resident_shard_bytes(16)
    ) / GIB
    nccl_base = w8.decode_budget.non_slot_base_gib - decode_custom_allreduce_device_gib()
    assert w16.decode_budget.non_slot_base_gib == pytest.approx(
        nccl_base - shard_diff, abs=1e-9
    )


def test_b300_two_node_profile_lookup():
    row = k3_engine_profile(MachineFamily.B300, 16)
    assert row.family is MachineFamily.B300
    assert row.num_nodes == 2
    assert row.world_size == 16


def test_profile_lookup_refuses_unknown_pairs_by_name():
    with pytest.raises(UnsupportedK3TopologyError, match="b200"):
        k3_engine_profile(MachineFamily.B200, 8)
    with pytest.raises(UnsupportedK3TopologyError, match="world_size=4"):
        k3_engine_profile(MachineFamily.GB300, 4)


def test_unsupported_topology_lists_b300_two_node_profile():
    with pytest.raises(UnsupportedK3TopologyError, match=r"supported: .*\bb300 x 16\b"):
        k3_engine_profile(MachineFamily.B300, 32)
