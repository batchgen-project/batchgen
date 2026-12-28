import importlib.util
import sys
import types
from pathlib import Path

import pytest

_config_path = Path(__file__).resolve().parents[1] / "batchgen" / "config" / "config.py"
_config_pkg = types.ModuleType("batchgen.config")
_config_pkg.__path__ = [str(_config_path.parent)]
sys.modules.setdefault("batchgen.config", _config_pkg)
_config_spec = importlib.util.spec_from_file_location("batchgen.config.config", _config_path)
_config_module = importlib.util.module_from_spec(_config_spec)
sys.modules.setdefault("batchgen.config.config", _config_module)
assert _config_spec.loader is not None
_config_spec.loader.exec_module(_config_module)
EngineConfig = _config_module.EngineConfig

from batchgen.hardware.machine_family import (  # noqa: E402
    DeviceFacts,
    UnknownMachineFamilyError,
)
from batchgen.models.moonshotai.kimi_linear.machine_profile import (  # noqa: E402
    dcp_query_weight_bytes,
    K3DecodeBudget,
    K3_GEOMETRY,
    UnsupportedK3TopologyError,
)
from batchgen.models.moonshotai.kimi_linear.planner import (  # noqa: E402
    KimiLinearPlanner,
)


GIB = 1024 ** 3
MIB = 1024 ** 2

# CUDA-reported facts of each machine family (observed totals).
FACTS = {
    "h20": DeviceFacts((9, 0), 78, 97_871 * MIB, "x86_64"),
    "h200": DeviceFacts((9, 0), 132, int(139.81 * GIB), "x86_64"),
    "b200": DeviceFacts((10, 0), 148, 182_640 * MIB, "x86_64"),
    "b300": DeviceFacts((10, 3), 148, int(267.68 * GIB), "x86_64"),
    "gb300": DeviceFacts((10, 3), 152, 283_270 * MIB, "aarch64"),
}


def _plan(
    family,
    *,
    world_size,
    group_size=8,
    is_k3=True,
    capturable=True,
    facts=None,
    model_type="kimi_k3",
    kv_dtype="bfloat16",
    cp=False,
    prefill_tp=None,
    **sizing,
):
    config = EngineConfig()
    config.Basic_Config.kv_dtype = kv_dtype
    config.Basic_Config.decode_attention_cp = cp
    config.Basic_Config.prefill_moe_tp = prefill_tp
    config.Basic_Config.set_max_prompt_length(8192)
    config.Basic_Config.max_decoding_length = 128
    config.Basic_Config.world_size = world_size
    planner = KimiLinearPlanner(
        is_k3=is_k3,
        stream_all_modules=False,
        attention_group_size=group_size,
        device_facts=FACTS[family] if facts is None and family else facts,
        decode_graph_capturable=capturable,
        **sizing,
    )
    return planner.generate_config(config, model_type)


def test_h20_plan_funds_128_slots_latent_only_with_graphs():
    config = _plan("h20", world_size=32)

    # 128 user slots + 1 graph scratch + the prefix-pool segment reserve,
    # which prefill_sequence_limits holds back so admission sees exactly 128.
    assert config.GPU_Buffer_Config.kda_prefix_segment_slots == 16
    assert config.GPU_Buffer_Config.kda_state_slots == 129 + 16
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 128
    assert config.Basic_Config.decode_graph_buckets == [
        1, 2, 4, 8, 16, 24, 32, 64, 96, 128,
    ]
    # the 128-row plan takes the whole-model decode graph like H200 (eager
    # decode at this width is launch-latency-bound)
    assert config.Basic_Config.decode_graph_mode == "graph"
    # H20 keeps the release-and-stream admission cycle (resident handoff off)
    assert config.Module_Batching_Config.resident_ep_prefill_token_cap == 0
    assert config.Module_Batching_Config.k3_resident_prefill_chunk_rows == 0
    assert config.Module_Batching_Config.prefill_micro_batch_token_cap == 16_384
    assert (
        config.Module_Batching_Config.k3_prefill_collective_stripe_threshold_rows
        == 32_768
    )
    assert config.Module_Batching_Config.k3_prefill_grouped_chunk_rows == 2_048
    assert (
        config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        == 24 * GIB
    )
    # latent shards; vocab-parallel stays off until
    # batchgen-k3-vocab-parallel-h20-corruption is fixed
    assert config.Module_Batching_Config.k3_shard_latent_projections is True
    assert config.Module_Batching_Config.k3_shard_vocab_parallel is False


def test_h200_plan_exposes_256_users_plus_separate_graph_scratch():
    config = _plan("h200", world_size=16)

    # TP8-sharded latent projections (8.3 GiB) + vocab-parallel embed/lm_head (3.84 GiB) -> 256 KDA slots/node
    assert config.Module_Batching_Config.k3_shard_latent_projections is True
    assert config.Module_Batching_Config.k3_shard_vocab_parallel is True
    # 256 user slots + 1 graph scratch + the prefix-pool segment reserve, which
    # prefill_sequence_limits holds back so admission still sees exactly 256.
    assert config.GPU_Buffer_Config.kda_prefix_segment_slots == 16
    assert config.GPU_Buffer_Config.kda_state_slots == 257 + 16
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 256
    # the admission cap itself must be a bucket: a full batch with a lower top
    # bucket has no graph and silently runs eager for the whole run
    assert config.Basic_Config.decode_graph_buckets == [
        1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 160, 192, 256,
    ]
    # whole-model CUDA-graph decode on H200 (SGLang: cuda-graph-backend-decode full)
    assert config.Basic_Config.decode_graph_mode == "graph"
    # compute-saturated, not memory-maximal (machine_profile)
    assert (
        config.Module_Batching_Config.prefill_micro_batch_token_cap
        == 8 * 32_768
    )
    assert (
        config.Module_Batching_Config
        .k3_prefill_collective_stripe_threshold_rows
        == 8 * 65_536
    )
    assert (
        config.Module_Batching_Config.k3_prefill_grouped_chunk_rows
        == 32_768
    )
    assert (
        config.Module_Batching_Config.resident_ep_prefill_token_cap == 16_384
    )
    assert config.Module_Batching_Config.k3_resident_prefill_chunk_rows == 2048
    # one cap-sized pass at the measured bytes per row, plus 4 GiB
    assert (
        config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        == int(66.0e9 + 4 * GIB)
    )


def test_h200_four_node_plan_takes_the_h200_cap_and_workspace():
    config = _plan("h200", world_size=32)

    assert config.Module_Batching_Config.prefill_micro_batch_token_cap == 8 * 32_768
    assert (
        config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        == int(66.0e9 + 4 * GIB)
    )
    # decode-side values are the two-node row's until measured on four nodes
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 256
    assert config.GPU_Buffer_Config.kda_state_slots == 257 + 16
    assert config.Module_Batching_Config.k3_shard_latent_projections is True
    assert config.Module_Batching_Config.k3_shard_vocab_parallel is True


def test_b300_single_node_plan_takes_its_own_kv_solved_slots():
    config = _plan("b300", world_size=8)

    # 360 user slots (kv-solve on the measured single-node decode memory) +
    # 1 graph scratch + 16 prefix segments.
    assert config.GPU_Buffer_Config.kda_state_slots == 360 + 1 + 16
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 360
    assert config.Basic_Config.decode_graph_buckets == [
        1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 160, 192, 256, 320, 360,
    ]
    assert config.Module_Batching_Config.k3_shard_latent_projections is True
    assert config.Module_Batching_Config.k3_shard_vocab_parallel is True
    # prefill keeps the values the machine ran under the retired tiers
    assert config.Module_Batching_Config.prefill_micro_batch_token_cap == 524_288
    assert config.Module_Batching_Config.resident_ep_prefill_token_cap == 16_384
    assert config.Module_Batching_Config.k3_resident_prefill_chunk_rows == 2048


def test_blackwell_decode_runs_eager_when_kernel_not_capturable():
    config = _plan("b300", world_size=8, capturable=False)
    assert config.Basic_Config.decode_graph_mode == "eager"


def test_gb300_two_tray_plan_carries_the_inherited_values():
    config = _plan("gb300", world_size=8)
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 256
    assert config.GPU_Buffer_Config.kda_state_slots == 257 + 16


@pytest.mark.parametrize(
    ("family", "world_size"),
    [
        ("h20", 16),   # an EP16 shard does not fit an H20 GPU
        ("h200", 8),   # the EP8 shard does not fit an H200 GPU
        ("h200", 64),  # never measured
        ("b300", 32),  # no K3 row
        ("gb300", 4),  # one tray cannot hold the routed expert set
        ("b200", 8),   # no K3 row
    ],
)
def test_k3_tp8_without_a_profile_row_is_refused_by_name(family, world_size):
    with pytest.raises(UnsupportedK3TopologyError, match=family):
        _plan(family, world_size=world_size)


def test_k3_tp8_on_an_unknown_machine_is_refused_by_name():
    unknown = DeviceFacts((9, 0), 132, 80 * GIB, "x86_64")
    with pytest.raises(UnknownMachineFamilyError):
        _plan(None, world_size=16, facts=unknown)


def test_tp8_plan_without_device_facts_is_refused():
    for is_k3 in (True, False):
        with pytest.raises(ValueError, match="machine family"):
            _plan(None, world_size=16, is_k3=is_k3)


@pytest.mark.parametrize("family", [None, "h20", "h200", "b300"])
def test_non_tp8_k3_plan_is_machine_independent(family):
    config = _plan(family, world_size=8, group_size=1)
    # 4 user slots + 1 graph scratch, no prefix pool, unsharded, eager
    assert config.GPU_Buffer_Config.kda_state_slots == 5
    assert config.GPU_Buffer_Config.kda_prefix_segment_slots == 0
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == 4
    assert config.Module_Batching_Config.k3_shard_latent_projections is False
    assert config.Module_Batching_Config.k3_shard_vocab_parallel is False
    assert config.Basic_Config.decode_graph_mode == "eager"
    assert config.Module_Batching_Config.prefill_micro_batch_token_cap == 262_144
    assert config.Module_Batching_Config.resident_ep_prefill_token_cap == 0


def test_head_parallel_non_tp8_k3_keeps_the_single_prompt_cap():
    config = _plan(None, world_size=8, group_size=4)
    assert config.Module_Batching_Config.prefill_micro_batch_token_cap == 16_384
    assert config.GPU_Buffer_Config.kda_state_slots == 5


def test_nonpositive_group_size_is_refused():
    with pytest.raises(ValueError):
        _plan("h200", world_size=16, group_size=0)


def _indexed_single_node_plan(*, total_gib=267.68, **sizing):
    # Isolate the decode bound. DP8 prefill also limits the pinned KDA rows.
    return _plan(None, world_size=8, model_type="kimi_k31",
                 facts=DeviceFacts((10, 3), 148, int(total_gib * GIB), "x86_64"),
                 prefill_attention_group_size=8,
                 **sizing)


@pytest.mark.parametrize(("kv_dtype", "cp", "context", "fraction", "expected"), [
    ("bf16", False, 4096, 0.95, 336),
    # Flat FP8 on SM103 uses 576 bytes per layer plus 132 indexer bytes.
    ("fp8_e4m3", False, 4096, 0.95, 488),
    ("fp8_e4m3", False, 2048, 0.95, 672),
    ("fp8_e4m3", True, 4096, 0.95, 928),
    # Rank zero owns the ninth local page as soon as the global context grows.
    ("fp8_e4m3", True, 4097, 0.95, 912),
    ("fp8_e4m3", True, 4096, 0.90, 704),
])
def test_indexed_decode_capacity(kv_dtype, cp, context, fraction, expected):
    config = _indexed_single_node_plan(kv_dtype=kv_dtype, cp=cp, planned_row_context=context,
                                       gpu_memory_frac=fraction)
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == expected
    assert config.GPU_Buffer_Config.kda_state_slots == expected + 17
    buckets = config.Basic_Config.decode_graph_buckets
    assert max(buckets) == expected
    for bucket in (360, 512):
        assert (bucket in buckets) == (bucket <= expected)


@pytest.mark.parametrize("slots", [360, 512])
def test_explicit_slots_control_admission_and_capture(slots):
    config = _indexed_single_node_plan(kv_dtype="fp8_e4m3", cp=True, num_kda_slots=slots)
    assert config.GPU_Buffer_Config.kda_state_slots == slots + 17
    buckets = config.Basic_Config.decode_graph_buckets
    assert max(buckets) == slots
    assert 360 in buckets and (512 in buckets) == (slots == 512)


def test_explicit_slots_must_fit_the_declared_context():
    with pytest.raises(ValueError, match="--num-kda-slots 512 exceeds capacity"):
        _indexed_single_node_plan(kv_dtype="fp8_e4m3", num_kda_slots=512, planned_row_context=4096)


@pytest.mark.parametrize(("cp", "expected"), [(False, 544), (True, 1040)])
def test_full_device_budget_funds_flat_decode(cp, expected):
    config = _indexed_single_node_plan(total_gib=275, kv_dtype="fp8_e4m3", cp=cp,
                                       planned_row_context=4096, gpu_memory_frac=0.95)
    assert config.Module_Batching_Config.MoE_decoding_micro_batch_size == expected
    assert {360, 512} <= set(config.Basic_Config.decode_graph_buckets)


def test_dcp_replica_budget_matches_resident_tensors():
    # Twelve of the query projection's heads were already resident. The
    # separate absorb matrix spans every head beside the local K/V shard.
    extra_q = 24 * (96 - 12) * 192 * 1536 * 2
    all_head_k = 24 * 96 * 128 * 512 * 2
    physical_bytes = extra_q + all_head_k
    assert dcp_query_weight_bytes() == physical_bytes
    assert dcp_query_weight_bytes(layers=1) == physical_bytes // 24
    budget = K3DecodeBudget(256, 1, 128, 32, 2, 4096, "test")
    launch = dict(total_bytes=256 * GIB, memory_fraction=1, transport="nccl")
    base = budget.for_launch(**launch)
    cp = budget.for_launch(**launch, resident_query_bytes=dcp_query_weight_bytes())
    assert (cp.non_slot_base_gib - base.non_slot_base_gib) * GIB == physical_bytes
    assert (cp.prefill_non_expert_gib - base.prefill_non_expert_gib) * GIB == physical_bytes


def test_b300_tp8_streams_two_local_expert_layers_without_dense_streaming():
    config = _plan("b300", world_size=8)
    moe = config.Basic_Config.server_layout.prefill.moe
    assert moe.group_size == 8
    assert config.GPU_Buffer_Config.num_prefill_module_buffer == {
        "attn": 0, "kda_attn": 0, "shared_expert": 0, "routed_expert": 224,
    }


@pytest.mark.parametrize("slots", [224, 223, 111])
def test_b300_ring_only_shrinks_on_proven_deficit(caplog, slots):
    planner = KimiLinearPlanner(
        is_k3=True, stream_all_modules=False, attention_group_size=8,
        device_facts=FACTS["b300"],
    )
    planner.world_size = 8
    planner.config = _plan("b300", world_size=8)
    # Isolate prefill from the independent decode KV solve. Reserve every
    # byte except the two live shard buffers and exactly 'slots' ring slots.
    planner.gpu_memory_frac = 1.0
    planner.config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes = (
        FACTS["b300"].total_memory_bytes
        - (2 * 112 + slots) * K3_GEOMETRY.routed_expert_bytes
    )
    caplog.clear()
    planner._plan_prefill_rings()
    ring = planner.config.GPU_Buffer_Config.num_prefill_module_buffer
    assert ring["routed_expert"] == slots
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == int(slots < 224)
    if warnings:
        assert str(slots * K3_GEOMETRY.routed_expert_bytes) in caplog.text


def test_b300_tp_expert_slices_get_two_slots_per_checkpoint_expert():
    config = _plan("b300", world_size=8, prefill_tp=8)
    assert config.GPU_Buffer_Config.num_prefill_module_buffer["routed_expert"] == 2 * 896
