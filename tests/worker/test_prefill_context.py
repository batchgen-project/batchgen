"""Direct stateful tests for ``PrefillEngine`` backed by single-writer state owners.

Covers every structural guard, K15 contract / zero-ferry invariant, direct state-owner
mutation, collective-order invariant, C7 budget arithmetic, host-sync order, and
execution-path runtime contract on CPU without CUDA or ``BatchGenWorker``.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from batchgen.prefix_reuse.config import PrefixKVGroupSemantic
from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState
from batchgen.worker import prefill_engine as prefill_engine_mod
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_engine import (
    AttentionWrapperPrefillModelStateBinder,
    PrefillDeploymentConfig,
    PrefillEngine,
)
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore


def setup_module():
    from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized

    ensure_kv_catalog_initialized()


ENGINE_SOURCE_PATH = (
    Path(__file__).resolve().parents[2]
    / "batchgen"
    / "worker"
    / "prefill_engine.py"
)
ENGINE_CLASSES = {
    "PrefillDeploymentConfig",
    "PrefillModelStateBinder",
    "AttentionWrapperPrefillModelStateBinder",
    "PrefillEngine",
}
METHODS = {
    "_prefill_model_pass_count",
    "_prefill_prefix_pool_enabled",
    "_pool_prefill_group_safe",
    "_prefill_pool_group",
    "_prefill_pool_free_state_slots",
    "_next_pool_segment_sid",
    "_prefix_rank_packing_mode",
    "_prefix_rank_cost_profile_disabled",
    "_prefill_pool_psm_layout",
    "_prefill_pool_page_dims",
    "_prefill_pool_page_bytes",
    "_prefill_pool_segment_host_pages",
    "_pool_probe_debug",
    "_pool_pad_poison_enabled",
    "_cached_prefix_rank_cost_profile",
    "_materialized_prefix_hits",
    "_unmaterializable_frontier",
    "_replace_prefix_lookup_hits",
    "_settle_trajectory_restore_plan",
    "_measure_prefill_prefix_kv_budget",
    "_construct_prefill_pool",
    "_check_pool_plan_identical",
    "_prefill_pool_layout",
    "_allocate_prefill_pool_host_pages",
    "_materialized_segment_loader",
    "_prefix_pool_index_key_carrier",
    "_materialized_pool_index_key_layers",
    "_load_materialized_segments",
    "_plan_prefill_micro_batches",
    "_plan_prefill_pool_wave",
    "_finish_prefill_pool_wave",
    "_new_pool_epilogue_tracer",
    "_record_unsharded_epilogue_gather",
    "_new_pool_kernel_dump_recorder",
    "_new_pool_offload_check_recorder",
    "prefill",
    "_prefill_model_pass",
    "_write_prefill_tokens",
    "_prefill_prepacked_pool",
    "prefill_prepacked",
}


def method_node(name: str) -> ast.FunctionDef:
    tree = ast.parse(ENGINE_SOURCE_PATH.read_text(encoding="utf-8"))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


DELETED_FERRY_SYMBOLS = (
    # 29 *Context dataclasses
    "PrefillPoolParallelContext",
    "PrefillPrefixPoolEnabledContext",
    "PrefillPoolPageBytesContext",
    "PrefillPoolStateSlotsContext",
    "PoolSegmentSidContext",
    "PrefillPoolWaveContext",
    "PrefillModelPassCountContext",
    "PoolProbeContext",
    "PrefixRankCostProfileContext",
    "MaterializedPrefixHitsContext",
    "PrefixLookupReplacementContext",
    "TrajectoryRestoreSettleContext",
    "PrefillPrefixKVBudgetContext",
    "PrefillPoolConstructionContext",
    "PoolPlanIdentityContext",
    "PrefillPoolLayoutContext",
    "PrefillPoolHostPageContext",
    "MaterializedSegmentStagingContext",
    "MaterializedIndexKeyLayersContext",
    "MaterializedSegmentLoadContext",
    "PrefillMicroBatchPlanContext",
    "PrefillPoolWavePlanContext",
    "UnshardedEpilogueGatherContext",
    "PrefillPoolWaveFinishContext",
    "PrefillBatchForwardContext",
    "PrefillModelPassContext",
    "PrefillTokenWritebackContext",
    "PrefillPoolWaveRunContext",
    "PrefillPrepackedRunContext",
    # 6 *Outcome dataclasses + sentinel + prepare attr tables
    "PrefixRankCostProfileCacheOutcome",
    "PrefillPrefixKVBudgetOutcome",
    "PrefillPoolBaseOutcome",
    "PrefillPoolLayoutOutcome",
    "PrefillPoolWaveFinishOutcome",
    "PrepareOutcome",
    "PREFILL_UNCHANGED",
    "PREPARE_DATA_ATTRS",
    "PREPARE_CALLABLE_ATTRS",
)

# Forbidden model-name tokens in L3 prefill_engine.py / prefill_mirror.py
_FORBIDDEN_MODEL_WORDS = (
    "phase_k3_prefill_profile",
    "kimi",
    "glm",
    "gpt",
    "hy4",
    "deepseek",
    "minimax",
    "mixtral",
)

_COLLECTIVE_NAMES = (
    "all_reduce",
    "all_gather",
    "all_gather_into_tensor",
    "broadcast",
    "barrier",
    "reduce",
    "reduce_scatter",
    "send",
    "recv",
    "isend",
    "irecv",
    "gather",
    "scatter",
)

_HOST_SYNC_METHODS = ("item", "tolist", "cpu", "numpy")


def _parent_map(node):
    out = {}
    for parent in ast.walk(node):
        for child in ast.iter_child_nodes(parent):
            out[id(child)] = parent
    return out


def _enclosing(node, target, parents):
    out, cur = [], parents.get(id(target))
    while cur is not None and cur is not node:
        if isinstance(cur, ast.If):
            out.append("if " + ast.unparse(cur.test))
        elif isinstance(cur, ast.For):
            out.append("for " + ast.unparse(cur.target) + " in ...")
        elif isinstance(cur, ast.While):
            out.append("while " + ast.unparse(cur.test))
        elif isinstance(cur, ast.Try):
            out.append("try")
        cur = parents.get(id(cur))
    return list(reversed(out))


def _host_sync_calls(node):
    out = []
    for sub in sorted(
        (n for n in ast.walk(node) if isinstance(n, ast.Call)),
        key=lambda n: (n.lineno, n.col_offset),
    ):
        if (
            isinstance(sub.func, ast.Attribute)
            and sub.func.attr in _HOST_SYNC_METHODS
            and not sub.args
            and not sub.keywords
        ):
            out.append((sub.func.attr, ast.unparse(sub)))
    return out


def _make_runtime(
    *,
    config=None,
    rank=0,
    local_rank=0,
    world_size=1,
    decode_group_size=1,
    model=None,
    parallel_manager=None,
    core_engine=None,
    engine_config=None,
    global_batch=None,
    query_book=None,
    kv_engine=None,
    rank_sync=None,
    obs=None,
    weight_passes=None,
    cross_transport=None,
    model_binder=None,
):
    prefill_state = PrefillRuntimeState()
    kv_state = KVCapacityState()
    prefix_reuse = PrefixReuseState(rank=rank, world_size=world_size)
    traj_store = TrajectoryStore()
    seq_table = SequenceTable()
    phase_runtime = PhaseRuntime()
    rank_ctx = RankContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        local_world_size=max(1, world_size),
        decode_group_size=decode_group_size,
    )
    cfg = config if config is not None else PrefillDeploymentConfig(
        huggingface_ckpt_name="test/model",
        torch_device="cpu",
        enable_prefix_cache=True,
        enable_prepack=True,
    )
    engine = PrefillEngine(
        config=cfg,
        prefill_state=prefill_state,
        kv_state=kv_state,
        prefix_reuse=prefix_reuse,
        traj_store=traj_store,
        seq_table=seq_table,
        phase_runtime=phase_runtime,
        rank_ctx=rank_ctx,
        model=model,
        parallel_manager=parallel_manager,
        core_engine=core_engine,
        engine_config=engine_config,
        global_batch=global_batch,
        query_book=query_book,
        kv_engine=kv_engine,
        rank_sync=rank_sync,
        obs=obs,
        weight_passes=weight_passes,
        cross_transport=cross_transport,
        model_binder=model_binder,
    )
    return SimpleNamespace(
        engine=engine,
        config=cfg,
        prefill_state=prefill_state,
        kv_state=kv_state,
        prefix_reuse=prefix_reuse,
        traj_store=traj_store,
        seq_table=seq_table,
        phase_runtime=phase_runtime,
        rank_ctx=rank_ctx,
    )


class _RecordingBinder:
    """Minimal ``PrefillModelStateBinder`` recording every seam call."""

    def __init__(self, log):
        self.log = log

    def _bind_prefill_host_views(self):
        self.log.append(("bind_host_views",))

    def _bind_prefill_pool_segments(self, wave):
        self.log.append(("bind_pool_segments", wave))

    def _bind_prefill_pool_layer_state(self, wave, pool_layout, *, offload_recorder=None):
        self.log.append(("bind_pool_layer_state", wave, pool_layout, offload_recorder))

    def _install_prefill_pool_rows(self, rows, host_ids, host_starts):
        self.log.append(("install_pool_rows", len(rows.items), list(host_ids), list(host_starts)))

    def _drop_prefill_pool_offload_recorder(self):
        self.log.append(("drop_offload_recorder",))

    def _unbind_prefill_pool_segments(self):
        self.log.append(("unbind_pool_segments",))

    def _bind_prefill_step_metadata(self, attention_mask):
        self.log.append(("bind_metadata", tuple(attention_mask.shape)))

    def _bind_prefill_step_batch(self, cur_batch_local):
        self.log.append(("bind_step_batch", list(cur_batch_local)))

    def _install_prefill_prepack_metadata(self, *args, **kwargs):
        self.log.append(("install_prepack_metadata", len(args)))

    def _retire_prefill_pending_offloads(self, device, reason):
        self.log.append(("retire_offloads", device, reason))

    def _clear_prefill_prefix_materialization(self):
        self.log.append(("clear_prefix_materialization",))

    def _reset_prefill_prepack_metadata(self):
        self.log.append(("reset_prepack_metadata",))

    def _verify_prefill_pool_offload_bytes(self):
        self.log.append(("verify_pool_offload_bytes",))

    def _materialized_pool_layers(self):
        self.log.append(("materialized_pool_layers",))
        return []


class _WeightPasses:
    def __init__(self, log):
        self.log = log

    def scope(self, name):
        log = self.log

        class _Scope:
            def __enter__(self):
                log.append(("scope_enter", name))
                return self

            def __exit__(self, *exc):
                log.append(("scope_exit", name))
                return False

        return _Scope()

    def begin(self, *, carry):
        self.log.append(("begin", carry))

    def end(self):
        self.log.append(("end",))


class _CountingTokens:
    def __init__(self, values):
        self._tensor = torch.tensor(values, dtype=torch.int64)
        self.copies = 0

    def cpu(self):
        self.copies += 1
        return self._tensor

    @property
    def shape(self):
        return self._tensor.shape


# --------------------------------------------------------------------------- #
#  1. Structural, K15 contract, zero-ferry & ownership guards
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", sorted(METHODS))
def test_engine_methods_have_no_worker_no_self_rebinding_no_generators(name):
    node = method_node(name)
    assert node.args.args[0].arg == "self"
    assert not any(
        isinstance(n, ast.arg) and n.arg in {"worker", "_worker"}
        for n in ast.walk(node)
    )
    assert not any(
        isinstance(n, ast.Name) and n.id in {"worker", "_worker"}
        for stmt in node.body
        for n in ast.walk(stmt)
    )
    for stmt in node.body:
        for n in ast.walk(stmt):
            if isinstance(n, ast.Name) and n.id == "self":
                assert isinstance(n.ctx, ast.Load), ast.unparse(stmt)
    assert not any(
        isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(node)
    )
    reduced = {
        id(arg)
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and (
            (
                isinstance(call.func, ast.Name)
                and call.func.id
                in {
                    "sum", "any", "all", "min", "max", "sorted", "next",
                    "tuple", "list", "set", "dict", "frozenset",
                }
            )
            or (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == "join"
            )
        )
        for arg in call.args
    } | {
        id(loop.iter)
        for loop in ast.walk(node)
        if isinstance(loop, (ast.For, ast.AsyncFor))
    }
    assert not [
        ast.unparse(n)
        for n in ast.walk(node)
        if isinstance(n, ast.GeneratorExp) and id(n) not in reduced
    ]


def test_zero_ferry_dataclasses_remain_and_contract_is_process_owned():
    source = ENGINE_SOURCE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(ENGINE_SOURCE_PATH))
    defined_classes = {
        node.name for node in tree.body if isinstance(node, ast.ClassDef)
    }
    defined_names = set(defined_classes)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    defined_names.add(target.id)
    remaining = sorted(set(DELETED_FERRY_SYMBOLS) & defined_names)
    assert remaining == [], f"Ferry symbols still present: {remaining}"
    assert set(ENGINE_CLASSES) == defined_classes

    contract_node = next(
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT"
            for t in node.targets
        )
    )
    contract = ast.literal_eval(contract_node)
    assert contract["state_lifetime"] == "process"
    assert contract["owned_mutable_state"] == ("PrefillEngine._prefill_state",)
    assert contract["writes_via_local"] == ()
    assert contract["mutates"] == ()
    for collab in (
        "batchgen.worker.prefill_state",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.state.trajectory_store",
        "batchgen.worker.state.sequence_table",
        "batchgen.worker.phase_runtime",
    ):
        assert collab in contract["allowed_collaborators"]


def test_engine_file_never_names_worker_or_rebinds_self():
    tree = ast.parse(ENGINE_SOURCE_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg not in {"worker", "_worker"}, ast.dump(node)
        if isinstance(node, ast.Name):
            assert node.id not in {"worker", "_worker"}, node.lineno
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert not (
                    isinstance(target, ast.Name) and target.id == "self"
                ), f"self rebinding at line {node.lineno}"


def test_prefill_engine_and_mirror_have_zero_model_name_words():
    mirror_path = ENGINE_SOURCE_PATH.with_name("prefill_mirror.py")
    for path in (ENGINE_SOURCE_PATH, mirror_path):
        text = path.read_text(encoding="utf-8").lower()
        for word in _FORBIDDEN_MODEL_WORDS:
            assert not re.search(rf"\b{re.escape(word)}\b", text), (
                f"{path.name} still contains model-name word {word!r}"
            )
        # Standalone "k3" word check
        assert not re.search(r"\bk3\b", text), f"{path.name} still contains 'k3'"


def test_prefill_deployment_config_is_frozen():
    cfg = PrefillDeploymentConfig(huggingface_ckpt_name="org/model")
    assert cfg.huggingface_ckpt_name == "org/model"
    assert cfg.enable_prepack is True
    assert cfg.enable_prefix_cache is False
    with pytest.raises(FrozenInstanceError):
        cfg.enable_prepack = False


def test_unbound_engine_fails_loud_on_state_ops_and_allows_pure_helpers():
    unbound = PrefillEngine()
    with pytest.raises(RuntimeError, match="PrefillRuntimeState"):
        unbound._require_prefill_state()
    with pytest.raises(RuntimeError, match="PrefixReuseState"):
        unbound._require_prefix_reuse()
    with pytest.raises(RuntimeError, match="TrajectoryStore"):
        unbound._require_traj_store()
    with pytest.raises(RuntimeError, match="SequenceTable"):
        unbound._require_seq_table()
    with pytest.raises(RuntimeError, match="PhaseRuntime"):
        unbound._require_phase_runtime()
    with pytest.raises(RuntimeError, match="RankContext"):
        unbound._require_rank_ctx()
    with pytest.raises(RuntimeError, match="PrefillModelStateBinder"):
        unbound._require_model_binder()

    # Pure helpers still run without bound state owners.
    assert unbound._debug_flag_enabled("true") is True
    assert unbound._debug_flag_enabled("off") is False
    assert unbound._prefix_rank_packing_mode([], mode="packing_v2") is True
    assert unbound._prefix_rank_packing_mode([], mode="global_idx") is False
    assert unbound._prefix_rank_cost_profile_disabled([], value="off") is True
    assert unbound._pool_prefill_group_safe() is False
    assert (
        unbound._prefix_pool_index_key_carrier(
            SimpleNamespace(kv_dtype=torch.float8_e4m3fn, k_head_dim=132)
        )
        == 132
    )


def test_bind_runtime_updates_only_specified_collaborators():
    rt = _make_runtime()
    m1, m2 = object(), object()
    p1 = object()
    rt.engine.bind_runtime(model=m1, parallel_manager=p1)
    assert rt.engine._model is m1
    assert rt.engine._parallel_manager is p1
    # Updating model alone preserves parallel_manager.
    rt.engine.bind_runtime(model=m2)
    assert rt.engine._model is m2
    assert rt.engine._parallel_manager is p1


def test_attention_wrapper_binder_drives_phase_state_and_host_views():
    calls = []
    phase_state = SimpleNamespace(
        bind_decode_entry=lambda base_cls, **kw: calls.append(("bind_decode_entry", sorted(kw))),
        bind_prepack=lambda cls, **kw: calls.append(("bind_prepack", sorted(kw))),
        bind_prefill_pool=lambda cls, **kw: calls.append(("bind_prefill_pool", sorted(kw))),
        bind_step=lambda cls, **kw: calls.append(("bind_step", sorted(kw))),
    )
    attn_cls = SimpleNamespace()
    cur_state = SimpleNamespace(prefill_pool_layer_map=(0, -1, 1))
    base_cls = SimpleNamespace(
        current_phase_state=lambda: cur_state,
        retire_pending_prefill_offloads=lambda *, device, reason: calls.append(
            ("retire", device, reason)
        ) or 0,
        clear_prefill_pool_segment_pages=lambda: calls.append(("unbind_segs",)),
    )
    kv_state = KVCapacityState()
    kv_state.host_paged_kv_worker_view = object()
    binder = AttentionWrapperPrefillModelStateBinder(
        attn_wrapper_cls=attn_cls,
        attn_wrapper_base_cls=base_cls,
        phase_state=phase_state,
        create_position_ids_fn=lambda mask: mask,
        kv_state=kv_state,
        seq_table=SequenceTable(),
        prefill_state=PrefillRuntimeState(),
        rank_ctx=RankContext(
            rank=0, local_rank=0, world_size=1, local_world_size=1, decode_group_size=1
        ),
    )
    binder._bind_prefill_host_views()
    binder._retire_prefill_pending_offloads("cpu", "end")
    binder._clear_prefill_prefix_materialization()
    binder._reset_prefill_prepack_metadata()
    binder._drop_prefill_pool_offload_recorder()
    binder._unbind_prefill_pool_segments()
    assert ("bind_decode_entry", ["host_paged_kv_worker_view", "host_paged_kv_worker_view_aux"]) in calls
    assert ("retire", "cpu", "end") in calls
    assert ("bind_prepack", ["prefill_prefix_materialization"]) in calls
    assert ("bind_prefill_pool", ["prefill_pool_offload_recorder"]) in calls
    assert (
        "bind_prefill_pool",
        [
            "prefill_pool",
            "prefill_pool_batch",
            "prefill_pool_layer_map",
            "prefill_pool_materialized_segments",
            "prefill_pool_row_starts",
            "prefill_pool_segment_sids",
        ],
    ) in calls


# --------------------------------------------------------------------------- #
#  2. D7.1: PSM readers, page-byte math, slots, SIDs, gates, pass count, probes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("declared,expected", [(True, True), (False, False)])
def test_psm_group_pool_safety_and_pool_group(declared, expected):
    pm = SimpleNamespace(
        supports_group_pool_prefill=lambda: declared,
        attn_tp_group="grp",
    )
    rt = _make_runtime(parallel_manager=pm, decode_group_size=2)
    assert rt.engine._pool_prefill_group_safe() is expected
    assert rt.engine._prefill_pool_group(attn_group_size=1) is None
    assert rt.engine._prefill_pool_group(attn_group_size=2) == "grp"

    pm_missing = SimpleNamespace(attn_tp_group=None)
    rt2 = _make_runtime(parallel_manager=pm_missing, decode_group_size=2)
    with pytest.raises(RuntimeError, match="attention TP process group"):
        rt2.engine._prefill_pool_group(attn_group_size=2)


def test_psm_layout_override_and_page_dims_and_bytes(monkeypatch):
    layout = {
        "num_layers": 2,
        "layer_map": (0, -1, 1),
        "num_kv_heads": 2,
        "k_head_dim": 6,
        "v_head_dim": 4,
    }
    pm = SimpleNamespace(prefill_pool_layout=lambda: dict(layout))
    rt = _make_runtime(parallel_manager=pm)
    geom = SimpleNamespace(
        num_layers=4, num_k_heads=1, k_head_dim=8, kv_dtype=torch.bfloat16
    )
    assert rt.engine._prefill_pool_page_dims(geom) == (2, 2, 6, 4)

    rt_no_override = _make_runtime(parallel_manager=SimpleNamespace())
    assert rt_no_override.engine._prefill_pool_page_dims(geom) == (4, 1, 8, 8)

    cfg_mod = ModuleType("batchgen.kv_cache.host_kv_mananger_config")
    cfg_mod.build_gpu_kv_config = lambda name, lens, *, kv_dtype: geom
    monkeypatch.setitem(sys.modules, cfg_mod.__name__, cfg_mod)
    rt.prefix_reuse.prefix_cache_runtime_config = SimpleNamespace(
        group_specs=(SimpleNamespace(raw_page_tokens=4),)
    )
    # 2 layers * 4 page_tokens * 2 heads * (6 + 4) dims * 2 bytes (bf16) = 320
    assert rt.engine._prefill_pool_page_bytes(host_view_is_dual=lambda: False) == 320


def test_next_pool_segment_sid_mutates_prefix_reuse_in_place():
    rt = _make_runtime()
    rt.prefix_reuse.pool_sid_counter = 10
    first = rt.engine._next_pool_segment_sid()
    second = rt.engine._next_pool_segment_sid()
    assert first < 0
    assert second == first - 1
    assert rt.prefix_reuse.pool_sid_counter == 12


@pytest.mark.parametrize("mode,expected", [("packing_v2", True), ("global_idx", False)])
def test_prefix_rank_packing_mode_and_cost_profile_validation(mode, expected):
    rt = _make_runtime()
    assert rt.engine._prefix_rank_packing_mode([], mode=mode) is expected
    with pytest.raises(ValueError):
        rt.engine._prefix_rank_packing_mode([], mode="bogus")
    assert rt.engine._prefix_rank_cost_profile_disabled([], value="on") is False
    assert rt.engine._prefix_rank_cost_profile_disabled([], value="off") is True
    with pytest.raises(ValueError):
        rt.engine._prefix_rank_cost_profile_disabled([], value="maybe")


def test_prefill_prefix_pool_enabled_gates():
    cfg_on = PrefillDeploymentConfig(
        enable_prefix_cache=True, prefix_integrity=False
    )
    ec_ws = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(prefill_prefix_pool_workspace_bytes=1024)
    )
    rt = _make_runtime(
        config=cfg_on,
        engine_config=ec_ws,
        parallel_manager=SimpleNamespace(
            supports_group_pool_prefill=lambda: True,
            prefill_uses_resident_ep=lambda: False,
        ),
    )
    rt.prefix_reuse.prefix_cache_runtime_config = SimpleNamespace(
        group_specs=(SimpleNamespace(semantic=PrefixKVGroupSemantic.FULL_KV),)
    )
    assert rt.engine._prefill_prefix_pool_enabled(attn_group_size=1) is True
    assert rt.engine._prefill_prefix_pool_enabled(attn_group_size=4) is True

    # Resident EP prefill is refused.
    rt.engine.bind_runtime(
        parallel_manager=SimpleNamespace(
            supports_group_pool_prefill=lambda: True,
            prefill_uses_resident_ep=lambda: True,
        )
    )
    with pytest.raises(RuntimeError, match="joins cross-rank collectives"):
        rt.engine._prefill_prefix_pool_enabled(attn_group_size=4)

    # MLA_LATENT without workspace is refused.
    rt.prefix_reuse.prefix_cache_runtime_config = SimpleNamespace(
        group_specs=(SimpleNamespace(semantic=PrefixKVGroupSemantic.MLA_LATENT),)
    )
    rt.engine.bind_runtime(
        engine_config=SimpleNamespace(
            Module_Batching_Config=SimpleNamespace(prefill_prefix_pool_workspace_bytes=0)
        )
    )
    with pytest.raises(RuntimeError, match="needs the prefill prefix pool"):
        rt.engine._prefill_prefix_pool_enabled(attn_group_size=1)


def test_prefill_model_pass_count_for_empty_wave_and_non_prepack():
    ec = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(MoE_prefill_micro_batch_size=2)
    )
    cfg = PrefillDeploymentConfig(enable_prepack=False)
    rt = _make_runtime(config=cfg, engine_config=ec)
    assert rt.engine._prefill_model_pass_count([]) == 0
    assert rt.engine._prefill_model_pass_count([0, 1, 2]) == 2
    rt.prefill_state.pool_wave = SimpleNamespace(
        plan=SimpleNamespace(chunks=[object(), object(), object()])
    )
    assert rt.engine._prefill_model_pass_count([0, 1]) == 3


def test_pool_probe_debug_filters_keys_and_caches_per_wave():
    rt = _make_runtime()
    rt.phase_runtime.phase_prefill_debug = {
        "prefix_pool_pad_poison": True,
        "unrelated_key": 123,
    }
    wave = SimpleNamespace(
        uuids=("u0",),
        plan=SimpleNamespace(segments=(), chunks=()),
        probe_debug=None,
        probe_debug_read=False,
    )
    first = rt.engine._pool_probe_debug(wave)
    assert first == {"prefix_pool_pad_poison": True}
    assert wave.probe_debug_read is True
    # Subsequent read uses cached dict even if phase_runtime changes.
    rt.phase_runtime.phase_prefill_debug = {}
    assert rt.engine._pool_probe_debug(wave) == {"prefix_pool_pad_poison": True}
    assert rt.engine._pool_pad_poison_enabled(wave) is True


# --------------------------------------------------------------------------- #
#  3. D7.2: Cost-profile cache, frontier validation, lookup replace & settle
# --------------------------------------------------------------------------- #


def test_cached_prefix_rank_cost_profile_mutates_prefix_reuse_in_place(monkeypatch):
    calls = []
    profile_obj = SimpleNamespace(model="test-model", machine="m0", group_size=2)
    mod = ModuleType("batchgen.prefix_reuse.executor_cost")
    mod.find_executor_cost_profile = lambda model_name, cc, mem, world, group_size: (
        calls.append((model_name, cc, mem, world, group_size)) or profile_obj
    )
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            get_device_properties=lambda idx: SimpleNamespace(
                major=9, minor=0, total_memory=80 * (1 << 30)
            ),
        )
    )
    monkeypatch.setattr(prefill_engine_mod, "torch", fake_torch)
    cfg = PrefillDeploymentConfig(
        huggingface_ckpt_name="org/test-model", model_name="test-model"
    )
    rt = _make_runtime(config=cfg)
    assert rt.engine._cached_prefix_rank_cost_profile(False, attn_group_size=2) is profile_obj
    assert calls == [("test-model", (9, 0), 80 * (1 << 30), 1, 2)]
    # Cache hit skips lookup.
    assert rt.engine._cached_prefix_rank_cost_profile(False, attn_group_size=2) is profile_obj
    assert len(calls) == 1
    # Disabled arm caches None without calling resolver.
    assert rt.engine._cached_prefix_rank_cost_profile(True, attn_group_size=2) is None
    assert len(calls) == 1
    assert rt.prefix_reuse.prefix_rank_cost_profiles == {
        False: profile_obj,
        True: None,
    }


@pytest.mark.parametrize(
    "boundary,prompt_len,seq_group,owning_group,expected",
    [
        (0, 16, 0, 0, "boundary_off_the_page_grid"),
        (5, 16, 0, 0, "boundary_off_the_page_grid"),
        (16, 16, 0, 0, "no_private_token_left"),
        (8, 16, 1, 0, "serving_group_is_not_the_owning_group"),
        (8, 16, 0, 0, None),
    ],
)
def test_unmaterializable_frontier_reasons(
    boundary, prompt_len, seq_group, owning_group, expected
):
    rt = _make_runtime()
    seq = SimpleNamespace(prompt_length=prompt_len, decode_dp_group=seq_group)
    assert (
        rt.engine._unmaterializable_frontier(
            seq, boundary=boundary, owning_group_id=owning_group, page_tokens=4
        )
        == expected
    )


def test_replace_prefix_lookup_hits_retains_materialized_and_releases_non_hits():
    released = []
    rt = _make_runtime()
    rt.prefix_reuse.prefix_cache_coordinator = SimpleNamespace(
        release_attachment=lambda h: released.append(h)
    )
    seqs = [SimpleNamespace(global_idx=10), SimpleNamespace(global_idx=11)]
    states = {
        10: PrefixCacheSequenceState(
            lookup_result=SimpleNamespace(attachment_handle=77),
            attached_tokens=12,
            compute_cached_tokens=12,
        ),
        11: PrefixCacheSequenceState(
            lookup_result=SimpleNamespace(attachment_handle=88),
            attached_tokens=8,
            compute_cached_tokens=8,
        ),
    }
    rt.engine._replace_prefix_lookup_hits(
        seqs,
        states,
        chain_tokens=[12, 0],
        retain={0},
        restore_boundaries={0: 12},
    )
    assert released == [88]
    assert states[10].commit_attachment_handles == (77,)
    assert states[10].trajectory_restore_boundary == 12
    assert states[11].commit_attachment_handles == ()
    assert rt.prefix_reuse.prefix_sequence_states[10].trajectory_restore_boundary == 12


def test_settle_trajectory_restore_plan_declines_unplanned_attachments():
    declined = []
    rt = _make_runtime()
    rt.traj_store.trajectory_restorer = SimpleNamespace(
        decline=lambda att, *, reason, detail: declined.append((att.sequence_id, reason, detail))
    )
    att0 = SimpleNamespace(sequence_id=100, boundary_tokens=12)
    att1 = SimpleNamespace(sequence_id=101, boundary_tokens=8)
    rt.traj_store.trajectory_attachments = {100: att0, 101: att1}
    rt.prefix_reuse.prefix_sequence_states = {
        100: PrefixCacheSequenceState(
            lookup_result=None, attached_tokens=12, compute_cached_tokens=12,
            trajectory_restore_boundary=12,
        ),
        101: PrefixCacheSequenceState(
            lookup_result=None, attached_tokens=0, compute_cached_tokens=0,
            trajectory_restore_boundary=0,
        ),
    }
    seqs = [SimpleNamespace(global_idx=100), SimpleNamespace(global_idx=101)]
    rt.engine._settle_trajectory_restore_plan(
        seqs, drops={1: "dropped_reason"}, default_reason="fallback"
    )
    assert 100 in rt.traj_store.trajectory_attachments
    assert 101 not in rt.traj_store.trajectory_attachments
    assert declined == [(101, "not_planned", "at plan time: dropped_reason")]


# --------------------------------------------------------------------------- #
#  4. D7.3 & D7.4: Collectives, budget measurement, pool build & C7 math
# --------------------------------------------------------------------------- #


def test_collectives_keep_position_and_never_depend_on_rank():
    # _measure_prefill_prefix_kv_budget: cuda.synchronize precedes empty_cache and mem_get_info.
    measure = method_node("_measure_prefill_prefix_kv_budget")
    calls = [
        (n.lineno, n.func.attr)
        for n in ast.walk(measure)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in {"synchronize", "empty_cache", "mem_get_info"}
    ]
    sync_lines = [ln for ln, attr in calls if attr == "synchronize"]
    mem_lines = [ln for ln, attr in calls if attr == "mem_get_info"]
    assert sync_lines and mem_lines and min(sync_lines) < min(mem_lines)

    # None of the pool collectives sit under a rank-dependent branch.
    for method_name, collective in (
        ("_construct_prefill_pool", "all_reduce"),
        ("_check_pool_plan_identical", "all_gather"),
        ("_plan_prefill_pool_wave", "all_reduce"),
    ):
        node = method_node(method_name)
        parents = _parent_map(node)
        matches = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == collective
        ]
        assert len(matches) == 1, (method_name, collective)
        guards = _enclosing(node, matches[0], parents)
        for g in guards:
            for rank_tok in ("_rank", "rank_ctx.rank", "owns_host_kv", "local_rank"):
                assert rank_tok not in g, (method_name, g)


def test_measure_budget_and_pool_layout_mutate_prefill_state_in_place(monkeypatch):
    events = []
    fake_cuda = SimpleNamespace(
        synchronize=lambda dev=None: events.append("sync"),
        empty_cache=lambda: events.append("empty_cache"),
        mem_get_info=lambda dev=None: (events.append(("mem_get_info", dev)) or (10240, 1 << 30)),
        memory_reserved=lambda dev=None: 0,
        memory_allocated=lambda dev=None: 0,
    )
    fake_torch = SimpleNamespace(
        tensor=torch.tensor, empty=torch.empty, int64=torch.int64, cuda=fake_cuda
    )
    geom = SimpleNamespace(
        num_layers=2, num_k_heads=1, k_head_dim=8, kv_dtype=torch.bfloat16
    )
    cfg_mod = ModuleType("batchgen.kv_cache.host_kv_mananger_config")
    cfg_mod.build_gpu_kv_config = lambda name, lens, *, kv_dtype: geom
    monkeypatch.setitem(sys.modules, cfg_mod.__name__, cfg_mod)

    pm = SimpleNamespace(
        attn_tp_group="grp",
        supports_group_pool_prefill=lambda: True,
        prefill_uses_resident_ep=lambda: False,
    )
    ec = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(prefill_prefix_pool_workspace_bytes=2048)
    )
    monkeypatch.setattr(prefill_engine_mod, "torch", fake_torch)
    rt = _make_runtime(
        parallel_manager=pm,
        engine_config=ec,
        decode_group_size=2,
    )
    rt.prefix_reuse.prefix_cache_runtime_config = SimpleNamespace(
        group_specs=(
            SimpleNamespace(raw_page_tokens=4, semantic=PrefixKVGroupSemantic.FULL_KV),
        )
    )
    # Free 10240 - workspace 2048 = 8192; page_bytes = 2*4*1*16*2 = 256 -> 32 pages
    rt.engine._measure_prefill_prefix_kv_budget(
        attn_group_size=2, host_view_is_dual=lambda: False
    )
    assert events == ["sync", "empty_cache", ("mem_get_info", 0)]
    assert rt.prefill_state.prefix_kv_budget_bytes == 8192
    assert rt.prefill_state.pool_page_budget == 32


def test_materialized_segment_loader_skips_kv_cache_import_when_unmaterialized():
    rt = _make_runtime()
    wave = SimpleNamespace(materialized=frozenset())
    assert rt.engine._materialized_segment_loader(wave) is None


def test_prefix_pool_index_key_carrier_refuses_non_fp8():
    rt = _make_runtime()
    with pytest.raises(RuntimeError, match="FP8"):
        rt.engine._prefix_pool_index_key_carrier(
            SimpleNamespace(kv_dtype=torch.bfloat16, k_head_dim=64)
        )


def test_plan_prefill_micro_batches_uses_suffix_lengths():
    ec = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(
            prefill_micro_batch_token_cap=16,
            MoE_prefill_micro_batch_size=4,
            prepack_row_capacity=16,
        )
    )
    rt = _make_runtime(engine_config=ec)
    batches, _cap, _clipped = rt.engine._plan_prefill_micro_batches(
        [10, 10], full_seq_lengths=[10, 10], compute_cached_tokens=[0, 0], token_cap=16
    )
    assert len(batches) == 2


# --------------------------------------------------------------------------- #
#  5. D7.5 & D7.6: Host-sync invariants, stream wait, execution runtime
# --------------------------------------------------------------------------- #


def test_write_prefill_tokens_copies_to_cpu_once_outside_loop():
    node = method_node("_write_prefill_tokens")
    parents = _parent_map(node)
    syncs = _host_sync_calls(node)
    assert syncs[0] == ("cpu", "new_tokens.cpu()")
    assert all(kind == "item" for kind, _ in syncs[1:]) and len(syncs) >= 2
    cpu_call = next(
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "cpu"
    )
    assert not any(g.startswith("for ") for g in _enclosing(node, cpu_call, parents))


def test_prefill_prepacked_has_no_direct_collectives_and_keeps_explicit_stream_wait():
    node = method_node("prefill_prepacked")
    direct_collectives = [
        ast.unparse(n)
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr in _COLLECTIVE_NAMES
    ]
    assert direct_collectives == []
    sync_calls = [
        ast.unparse(n)
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "synchronize"
    ]
    assert len(sync_calls) == 1
    assert "current_stream" in sync_calls[0]


def test_write_prefill_tokens_runtime_single_cpu_copy_and_eos():
    seq0 = SimpleNamespace(prompt_length=4, advanced=0, eos_reached=False)
    seq0.advance_one_token = lambda: setattr(seq0, "advanced", seq0.advanced + 1)
    seq1 = SimpleNamespace(prompt_length=5, advanced=0, eos_reached=False)
    seq1.advance_one_token = lambda: setattr(seq1, "advanced", seq1.advanced + 1)
    seqs = {"u0": seq0, "u1": seq1}
    rt = _make_runtime(global_batch=SimpleNamespace(get_sequence=seqs.get))
    rt.seq_table.bind("u0", 0)
    rt.seq_table.bind("u1", 1)

    tokens = _CountingTokens([42, 99])
    appended = []
    rt.engine.bind_runtime(decode_state=SimpleNamespace(batch_logprobs=None))
    rt.traj_store.append_token_for_seq = lambda seq, tok, **kw: appended.append((seq, tok))
    rt.engine._write_prefill_tokens(
        [0, 1], tokens, completion_ctx=SimpleNamespace(eos_token_ids={99}),
    )
    assert tokens.copies == 1
    assert appended == [(seq0, 42), (seq1, 99)]
    assert (seq0.advanced, seq1.advanced) == (1, 1)
    assert (seq0.eos_reached, seq1.eos_reached) == (False, True)


def test_prefill_model_pass_drives_lm_head_and_fp32_cast():
    seen = []

    def _embed(input_ids):
        seen.append(("embed", tuple(input_ids.shape)))
        return torch.ones((input_ids.numel(), 3), dtype=torch.bfloat16)

    def _layer(hidden, **kw):
        seen.append(("layer", tuple(hidden.shape), bool(kw.get("use_cache", False))))
        return (hidden,)

    def _norm(hidden):
        seen.append(("norm", tuple(hidden.shape)))
        return hidden

    class _LMHead:
        weight = torch.ones((5, 3), dtype=torch.bfloat16)

    inner = SimpleNamespace(embed_tokens=_embed, layers=[_layer], norm=_norm)
    model = SimpleNamespace(model=inner, lm_head=_LMHead())
    rt = _make_runtime(model=model)
    ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
    logits = rt.engine._prefill_model_pass(ids, [1, 3], lmhead_fp32=False)
    assert logits.shape == (2, 5)
    assert logits.dtype == torch.float32
    assert torch.allclose(logits, torch.full((2, 5), 3.0))
    assert seen == [
        ("embed", (4,)),
        ("layer", (1, 4, 3), False),
        ("norm", (1, 2, 3)),
    ]


def test_padded_prefill_drives_binder_weight_passes_and_writeback():
    log = []
    seq0 = SimpleNamespace(prompt_length=3, tokens=[1, 2, 3], advanced=0, eos_reached=False)
    seq0.advance_one_token = lambda: setattr(seq0, "advanced", seq0.advanced + 1)
    seq1 = SimpleNamespace(prompt_length=2, tokens=[4, 5], advanced=0, eos_reached=False)
    seq1.advance_one_token = lambda: setattr(seq1, "advanced", seq1.advanced + 1)
    seqs = {"u0": seq0, "u1": seq1}

    def _model_call(ids, attention_mask, use_cache):
        log.append(("forward", tuple(ids.shape), bool(use_cache)))
        return SimpleNamespace(logits=torch.zeros((ids.shape[0], ids.shape[1], 4)))

    ec = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(MoE_prefill_micro_batch_size=2)
    )
    rt = _make_runtime(
        model=_model_call,
        engine_config=ec,
        global_batch=SimpleNamespace(get_sequence=seqs.get),
        weight_passes=_WeightPasses(log),
        model_binder=_RecordingBinder(log),
    )
    rt.seq_table.bind("u0", 0)
    rt.seq_table.bind("u1", 1)

    appended = []
    def select(logits, seqs, **kw):
        assert kw["attn_tp_size"] == 2
        assert kw["model"] is _model_call
        log.append(("select", logits.shape[0]))
        return torch.tensor([7, 8], dtype=torch.int64)

    rt.engine.bind_runtime(
        parallel_manager=SimpleNamespace(
            prepare_model_attention_for_phase=lambda model, phase: log.append(("prepare_attn", phase)),
        ),
        select_tokens=select,
        decode_state=SimpleNamespace(batch_logprobs=None),
    )
    rt.traj_store.append_tokens_for_batch = lambda rows, toks, **kw: appended.append(
        (len(rows), toks.tolist())
    )
    out = rt.engine.prefill(
        [0, 1],
        attn_group_size=2,
        completion_ctx=SimpleNamespace(eos_token_ids={8}),
        feed_watchdog=lambda: log.append(("watchdog",)),
        trajectory_tokens=lambda seq, *, length, dtype: torch.tensor(
            seq.tokens[:length], dtype=dtype
        ),
    )
    assert out.tolist() == [7, 8]
    assert appended == [(2, [7, 8])]
    assert (seq0.advanced, seq1.advanced) == (1, 1)
    assert (seq0.eos_reached, seq1.eos_reached) == (False, True)
    assert ("bind_host_views",) in log
    assert ("prepare_attn", "prefill") in log
    assert ("scope_enter", "prefill") in log
    assert ("scope_exit", "prefill") in log
    assert ("begin", False) in log
    assert ("end",) in log


def test_prefill_prepacked_drives_micro_batches_and_cleans_up_in_finally(monkeypatch):
    log = []
    seq0 = SimpleNamespace(
        global_idx=10, prompt_length=3, tokens=[1, 2, 3], advanced=0, eos_reached=False
    )
    seq0.advance_one_token = lambda: setattr(seq0, "advanced", seq0.advanced + 1)
    seqs = {"u0": seq0}

    def _embed(input_ids):
        log.append(("embed", tuple(input_ids.shape)))
        return torch.zeros((input_ids.numel(), 4), dtype=torch.float32)

    def _layer(hidden, **kw):
        log.append(("layer", tuple(hidden.shape)))
        return (hidden,)

    def _norm(hidden):
        return hidden

    class _LMHead:
        weight = torch.zeros((6, 4), dtype=torch.float32)

        def forward(self, hidden):
            return torch.zeros((hidden.shape[0], 6))

    class _CpuPinTensor:
        def __init__(self, t):
            self._t = t

        def pin_memory(self):
            return self._t

        def to(self, *args, **kwargs):
            return self._t.to(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._t, name)

    fake_stream = SimpleNamespace(synchronize=lambda: log.append(("stream_sync",)))
    fake_torch = SimpleNamespace(
        tensor=lambda *a, **kw: _CpuPinTensor(torch.tensor(*a, **kw)),
        cat=torch.cat,
        arange=torch.arange,
        empty=torch.empty,
        zeros=torch.zeros,
        zeros_like=torch.zeros_like,
        inference_mode=torch.inference_mode,
        no_grad=torch.no_grad,
        nn=torch.nn,
        int32=torch.int32,
        int64=torch.int64,
        long=torch.long,
        float32=torch.float32,
        cuda=SimpleNamespace(
            current_stream=lambda dev=None: fake_stream,
            is_available=lambda: True,
        ),
    )
    ec = SimpleNamespace(
        Module_Batching_Config=SimpleNamespace(
            prefill_micro_batch_token_cap=16,
            MoE_prefill_micro_batch_size=4,
            prepack_row_capacity=16,
        )
    )
    inner = SimpleNamespace(embed_tokens=_embed, layers=[_layer], norm=_norm)
    monkeypatch.setattr(prefill_engine_mod, "torch", fake_torch)
    rt = _make_runtime(
        model=SimpleNamespace(model=inner, lm_head=_LMHead()),
        engine_config=ec,
        global_batch=SimpleNamespace(get_sequence=seqs.get),
        weight_passes=_WeightPasses(log),
        model_binder=_RecordingBinder(log),
    )
    rt.seq_table.bind("u0", 0)

    appended = []
    rt.engine.bind_runtime(
        parallel_manager=SimpleNamespace(
            prepare_model_attention_for_phase=lambda model, phase: log.append(("prepare_attn", phase)),
            log_prefill_timing=lambda: log.append(("log_timing",)),
        ),
        select_tokens=lambda logits, seqs, **kw: torch.tensor([11], dtype=torch.int64),
        decode_state=SimpleNamespace(batch_logprobs=None),
    )
    rt.traj_store.append_token_for_seq = lambda seq, tok, **kw: appended.append((seq.global_idx, tok))
    out = rt.engine.prefill_prepacked(
        [0],
        token_cap=16,
        completion_ctx=SimpleNamespace(eos_token_ids=set()),
        decode_ctx=None,
        feed_watchdog=lambda: log.append(("watchdog",)),
        trajectory_tokens=lambda seq, *, start=0, length=None, dtype=torch.int32: torch.tensor(
            seq.tokens[start : (start + length if length is not None else None)],
            dtype=dtype,
        ),
    )
    assert out.tolist() == [11]
    assert appended == [(10, 11)]
    assert ("stream_sync",) in log
    assert ("retire_offloads", "cpu", "prefill metrics KV-ready boundary") in log
    assert ("reset_prepack_metadata",) in log
    assert ("log_timing",) in log
