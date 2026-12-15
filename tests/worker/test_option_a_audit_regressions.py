"""Regression tests for Option A read-only audit P0/P1 runtime-safety fixes.

Covers all 5 engine-layer defects:
1. decode_engine.handle_decode_cohort_shutdown calls deps.self_exit with the
   exit code returned by RankSyncEngine.self_exit_on_quiesce_deadline, with
   DecodeRoundDeps.self_exit defaulting to os._exit.
2. AttentionWrapperPrefillModelStateBinder._bind_prefill_host_views prefers
   core_engine.host_paged_kv_worker_view and unwraps .primary on kv_state
   fallback so a DualHostKVCoordinator is never bound as primary view.
3. G>1 serve-group prefill mirror works on the direct-owner path both in
   prefill_mirror.mirror_group_host_kv (delegating to TrajectoryStore when
   optional callbacks are None) and in PrefillEngine._config_prefill_for_batch
   (using rank_ctx.decode_group_size even when prefill attn_group_size == 1).
4. PrefixReuseState defaults prefix_cache_debug_stats=False and
   shared_prefix_admission=True, coerces debug_stats/shared_prefix_admission
   with bool() (never dict()), and PrefillEngine uses False (not {}) fallback.
5. PrefillRuntimeState initializes pool_base=(0, 0, 0) (preserving K15 leaf
   allowed_collaborators=()) and PrefillEngine._prefill_prepacked_pool guards
   pool_base or (0, 0, 0) on pre-constructed pool waves.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.sequence import SequenceBatch, SequenceEntry
from batchgen.worker.decode_engine import DecodeRoundDeps, handle_decode_cohort_shutdown
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_engine import (
    AttentionWrapperPrefillModelStateBinder,
    PrefillDeploymentConfig,
    PrefillEngine,
)
from batchgen.worker.prefill_mirror import mirror_group_host_kv
from batchgen.worker.prefill_state import MODULE_CONTRACT as PREFILL_STATE_CONTRACT
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable

REPO = Path(__file__).resolve().parents[2]


def _make_decode_deps(**overrides) -> DecodeRoundDeps:
    base = {
        "rank_ctx": SimpleNamespace(rank=2),
        "torch_device": "cpu",
        "model": SimpleNamespace(),
        "model_config": SimpleNamespace(),
        "engine_config": SimpleNamespace(),
        "parallel_manager": SimpleNamespace(),
        "core_engine": SimpleNamespace(),
        "global_batch": SimpleNamespace(),
        "query_book": SimpleNamespace(),
        "admission_queue": SimpleNamespace(),
        "phase_ctx": SimpleNamespace(),
        "decode_state": SimpleNamespace(),
        "kv_state": SimpleNamespace(),
        "graph_runtime": SimpleNamespace(),
        "phase_runtime": SimpleNamespace(),
        "seq_table": SimpleNamespace(),
        "traj_store": SimpleNamespace(),
        "prefix_reuse": SimpleNamespace(),
        "async_dma": SimpleNamespace(
            pending_async_load_task=None,
            pending_kv_append_tasks=(), pending_offload_tasks=(), poll_retired_offloads=Mock(),
            take_deferred_wait_errors=lambda: (),
            clear_async_load_tensors=lambda: None,
        ),
        "kv_engine": SimpleNamespace(),
        "rank_sync": SimpleNamespace(),
        "obs": SimpleNamespace(),
        "lifecycle": SimpleNamespace(disable_decode_watchdog=lambda: None),
        "weight_passes": SimpleNamespace(),
        "boundary_planner": SimpleNamespace(),
        "boundary_executor": SimpleNamespace(),
        "quiesce_decode": Mock(),
        "sync_seq_metadata_collective": Mock(),
        "host_kv_owner_reports": Mock(),
        "boundary_timing_factory": Mock(),
        "completion_ctx": SimpleNamespace(),
        "completion_outlet": Mock(),
        "phase_state_mod": SimpleNamespace(),
        "attn_wrapper": SimpleNamespace(),
        "attn_wrapper_base": SimpleNamespace(),
        "poll_admissions": Mock(),
        "debug_values": None,
    }
    base.update(overrides)
    return DecodeRoundDeps(**base)


# ---------------------------------------------------------------------------
# Bug 1: decode cohort shutdown must invoke self_exit(exit_code)
# ---------------------------------------------------------------------------


def test_decode_round_deps_self_exit_defaults_to_os_exit() -> None:
    deps = _make_decode_deps()
    assert deps.self_exit is os._exit


def test_handle_decode_cohort_shutdown_invokes_self_exit_with_deadline_code() -> None:
    events = []
    rank_sync = SimpleNamespace(
        mark_cohort_shutdown_observed=lambda: events.append("mark"),
        self_exit_on_quiesce_deadline=Mock(
            side_effect=lambda **kw: (events.append(("diag", kw)), 86)[1]
        ),
    )
    outcome = SimpleNamespace(self_exit_required=True, diagnostics=("stuck-dma",))
    quiesce = Mock(side_effect=lambda *a, **kw: (events.append("quiesce"), outcome)[1])
    exit_calls = []

    deps = _make_decode_deps(
        rank_ctx=SimpleNamespace(rank=5),
        rank_sync=rank_sync,
        quiesce_decode=quiesce,
        self_exit=lambda code: (events.append(("exit", code)), exit_calls.append(code)),
    )

    handle_decode_cohort_shutdown(deps, pending_async_task=None)

    assert exit_calls == [86]
    assert events == [
        "mark",
        "quiesce",
        ("diag", {"rank": 5, "diagnostics": ("stuck-dma",)}),
        ("exit", 86),
    ]


def test_handle_decode_cohort_shutdown_skips_self_exit_when_quiesced() -> None:
    rank_sync = SimpleNamespace(
        mark_cohort_shutdown_observed=Mock(),
        self_exit_on_quiesce_deadline=Mock(),
    )
    outcome = SimpleNamespace(self_exit_required=False, diagnostics=())
    self_exit = Mock()
    deps = _make_decode_deps(
        rank_sync=rank_sync,
        quiesce_decode=Mock(return_value=outcome),
        self_exit=self_exit,
    )

    handle_decode_cohort_shutdown(deps, pending_async_task=None)

    rank_sync.mark_cohort_shutdown_observed.assert_called_once()
    rank_sync.self_exit_on_quiesce_deadline.assert_not_called()
    self_exit.assert_not_called()


# ---------------------------------------------------------------------------
# Bug 2: _bind_prefill_host_views must never bind DualHostKVCoordinator
# ---------------------------------------------------------------------------


def test_bind_prefill_host_views_prefers_core_engine_primary_over_dual_kv_state() -> None:
    primary = SimpleNamespace(tag="primary-view")
    aux = SimpleNamespace(tag="aux-view")
    dual = SimpleNamespace(primary=primary, auxiliary=aux)

    kv_state = KVCapacityState()
    kv_state.update_host_kv_views(worker_view=dual, worker_view_aux=aux)
    core_engine = SimpleNamespace(host_paged_kv_worker_view=primary)
    bound = {}
    phase_state = SimpleNamespace(
        bind_decode_entry=lambda cls, **kw: bound.update(kw)
    )

    binder = AttentionWrapperPrefillModelStateBinder(
        attn_wrapper_cls=object,
        attn_wrapper_base_cls=object,
        phase_state=phase_state,
        create_position_ids_fn=lambda x: x,
        kv_state=kv_state,
        core_engine=core_engine,
    )
    binder._bind_prefill_host_views()

    assert bound["host_paged_kv_worker_view"] is primary
    assert bound["host_paged_kv_worker_view"] is not dual
    assert bound["host_paged_kv_worker_view_aux"] is aux


def test_bind_prefill_host_views_unwraps_dual_primary_when_core_engine_absent() -> None:
    primary = SimpleNamespace(tag="primary-view")
    aux = SimpleNamespace(tag="aux-view")
    dual = SimpleNamespace(primary=primary, auxiliary=aux)

    kv_state = KVCapacityState()
    kv_state.update_host_kv_views(worker_view=dual, worker_view_aux=aux)
    bound = {}
    phase_state = SimpleNamespace(
        bind_decode_entry=lambda cls, **kw: bound.update(kw)
    )

    binder = AttentionWrapperPrefillModelStateBinder(
        attn_wrapper_cls=object,
        attn_wrapper_base_cls=object,
        phase_state=phase_state,
        create_position_ids_fn=lambda x: x,
        kv_state=kv_state,
        core_engine=None,
    )
    binder._bind_prefill_host_views()

    assert bound["host_paged_kv_worker_view"] is primary
    assert bound["host_paged_kv_worker_view"] is not dual
    assert bound["host_paged_kv_worker_view_aux"] is aux


def test_bind_prefill_host_views_passes_single_group_view_through_unchanged() -> None:
    single = SimpleNamespace(tag="single-view")
    kv_state = KVCapacityState()
    kv_state.update_host_kv_views(worker_view=single, worker_view_aux=None)
    bound = {}
    phase_state = SimpleNamespace(
        bind_decode_entry=lambda cls, **kw: bound.update(kw)
    )

    binder = AttentionWrapperPrefillModelStateBinder(
        attn_wrapper_cls=object,
        attn_wrapper_base_cls=object,
        phase_state=phase_state,
        create_position_ids_fn=lambda x: x,
        kv_state=kv_state,
        core_engine=None,
    )
    binder._bind_prefill_host_views()

    assert bound["host_paged_kv_worker_view"] is single
    assert bound["host_paged_kv_worker_view_aux"] is None


# ---------------------------------------------------------------------------
# Bug 3: G>1 direct-owner prefill mirror delegates to TrajectoryStore
# ---------------------------------------------------------------------------


class _FakeDist:
    def __init__(self, world_size: int) -> None:
        self.slots = [None] * world_size
        self.rank = 0
        self.gather_calls = 0

    def all_gather_object(self, out, payload) -> None:
        self.gather_calls += 1
        self.slots[self.rank] = payload
        out[:] = list(self.slots)


class _FakeHostView:
    def __init__(self, tables: dict[int, list[int]]) -> None:
        self.tables = dict(tables)

    def build_page_table(self, global_ids: list[int]) -> list[list[int]]:
        return [list(self.tables[int(gid)]) for gid in global_ids]

    def set_sequence_pages(self, global_id: int, pages: list[int]) -> None:
        self.tables[int(global_id)] = list(pages)


def test_mirror_group_host_kv_direct_owner_path_runs_all_trajectory_and_kda_steps() -> None:
    fake_dist = _FakeDist(world_size=2)
    pool = SequenceBatch()
    seq = SequenceEntry(uuid="u1", global_idx=7, prompt_length=64, max_decode_length=16)
    seq.decode_dp_group = 0
    seq.assigned_rank = 0
    pool.add_sequence(seq)

    events = []
    leader_kda = SimpleNamespace(
        mirror_payload=lambda gids: {gid: {"arena": gid} for gid in gids},
    )
    follower_kda = SimpleNamespace(
        adopt=lambda records: events.append(("kda_adopt", records)),
    )
    follower_committer = object()
    kv_state_token = object()
    core_engine_token = object()
    pm_token = object()

    class _DirectTrajStore:
        def __init__(self, *, is_leader: bool) -> None:
            self._is_leader = is_leader
            self.kda_record_store = leader_kda if is_leader else None
            self.trajectory_frontier_committer = None
            self.trajectory_arena_payload = {}
            self.trajectory_mirrored_restores = {}

        def group_geometry(self, *, decode_attn_tp_size: int, rank: int) -> tuple:
            gr = rank % decode_attn_tp_size
            return decode_attn_tp_size, gr, gr == 0

        def finalize_frontiers(self, *, rank_ctx) -> None:
            events.append(("finalize", rank_ctx.rank))

        def reserve_arenas(
            self,
            uuids,
            *,
            global_batch,
            rank_ctx,
            kv_state,
            prefix_reuse,
            core_engine,
            parallel_manager,
            group_geometry,
        ) -> dict:
            events.append(
                (
                    "reserve",
                    rank_ctx.rank,
                    list(uuids),
                    kv_state is kv_state_token,
                    core_engine is core_engine_token,
                    parallel_manager is pm_token,
                    group_geometry,
                )
            )
            return {7: {"pseudo_sid": -11}}

        def restore_payload(self, *, group_size, is_leader, planned_boundary_for) -> dict:
            return {7: {"boundary": planned_boundary_for(7)}}

        def session_summary(self, *, group_size, is_leader, rank) -> dict:
            return {"sess-a": 0} if is_leader else {}

        def fold_session_groups(self, gathered, *, rank: int = 0) -> None:
            events.append(("fold", rank))

        def set_pass_mirror(self, *, arena_payload: dict, mirrored_restores: dict) -> None:
            self.trajectory_arena_payload = dict(arena_payload)
            self.trajectory_mirrored_restores = dict(mirrored_restores)

        def get_or_build_kda_record_store(
            self,
            *,
            rank_ctx,
            kv_state,
            prefix_reuse,
            model_context_length,
            core_engine,
            parallel_manager,
        ):
            events.append(
                (
                    "build_kda",
                    rank_ctx.rank,
                    model_context_length,
                    kv_state is kv_state_token,
                    core_engine is core_engine_token,
                    parallel_manager is pm_token,
                )
            )
            self.kda_record_store = follower_kda
            return follower_kda

        def get_or_build_committer(
            self,
            *,
            rank_ctx,
            kv_state,
            prefix_reuse,
            core_engine,
            parallel_manager,
        ):
            events.append(("build_committer", rank_ctx.rank))
            self.trajectory_frontier_committer = follower_committer
            return follower_committer

        def adopt_mirrored_arenas(self, arenas: dict, *, committer) -> None:
            events.append(("adopt_arenas", dict(arenas), committer is follower_committer))

    leader_ctx = RankContext(
        rank=0, world_size=2, local_rank=0, local_world_size=2, decode_group_size=2
    )
    follower_ctx = RankContext(
        rank=1, world_size=2, local_rank=1, local_world_size=2, decode_group_size=2
    )
    leader_views = {0: _FakeHostView({7: [10, 11]})}
    follower_views = {0: _FakeHostView({})}

    fake_dist.rank = 0
    mirror_group_host_kv(
        uuids=["u1"],
        trajectory=True,
        rank_ctx=leader_ctx,
        global_batch=pool,
        host_views=leader_views,
        prefill_state=PrefillRuntimeState(),
        prefix_reuse=PrefixReuseState(rank=0, world_size=2),
        traj_store=_DirectTrajStore(is_leader=True),
        kv_state=kv_state_token,
        core_engine=core_engine_token,
        parallel_manager=pm_token,
        model_context_length=8192,
        dist_module=fake_dist,
    )

    fake_dist.rank = 1
    follower_traj = _DirectTrajStore(is_leader=False)
    mirror_group_host_kv(
        uuids=["u1"],
        trajectory=True,
        rank_ctx=follower_ctx,
        global_batch=pool,
        host_views=follower_views,
        prefill_state=PrefillRuntimeState(),
        prefix_reuse=PrefixReuseState(rank=1, world_size=2),
        traj_store=follower_traj,
        kv_state=kv_state_token,
        core_engine=core_engine_token,
        parallel_manager=pm_token,
        model_context_length=8192,
        dist_module=fake_dist,
    )

    assert ("finalize", 0) in events
    assert ("reserve", 0, ["u1"], True, True, True, (2, 0, True)) in events
    assert ("finalize", 1) in events
    assert ("build_kda", 1, 8192, True, True, True) in events
    assert ("kda_adopt", {7: {"arena": 7}}) in events
    assert ("build_committer", 1) in events
    assert ("adopt_arenas", {7: {"pseudo_sid": -11}}, True) in events
    assert follower_views[0].tables[7] == [10, 11]


def test_config_prefill_for_batch_direct_mirror_uses_decode_group_size_and_context_len(
    monkeypatch,
) -> None:
    pool = SequenceBatch()
    seq = SequenceEntry(uuid="u1", global_idx=3, prompt_length=32, max_decode_length=16)
    seq.decode_dp_group = 0
    seq.assigned_rank = 0
    pool.add_sequence(seq)

    captured = {}

    def _fake_mirror(**kwargs) -> None:
        captured.update(kwargs)

    import batchgen.worker.prefill_mirror as pm_mod

    monkeypatch.setattr(pm_mod, "mirror_group_host_kv", _fake_mirror)

    kv_state = KVCapacityState()
    kv_state.update_host_kv_views(worker_view=SimpleNamespace(tag="host-view"))
    core_engine = SimpleNamespace(host_paged_kv_worker_view=SimpleNamespace(tag="core-view"))
    engine_config = SimpleNamespace(Basic_Config=SimpleNamespace(max_model_len=16384))
    parallel_manager = SimpleNamespace(admit=Mock())
    phase_rt = PhaseRuntime()
    phase_rt.update_phase_state(live_phase_key="prefill-key")
    traj = SimpleNamespace(
        reset_pass_mirror=Mock(), host_views_by_group=Mock(return_value={0: "host"}),
        get_or_build_committer=Mock(), adopt_mirrored_arenas=Mock(),
    )

    engine = PrefillEngine(
        config=PrefillDeploymentConfig(enable_prefix_cache=True, torch_device="cpu"),
        prefill_state=PrefillRuntimeState(),
        kv_state=kv_state,
        prefix_reuse=PrefixReuseState(rank=0, world_size=2),
        traj_store=traj,
        seq_table=SequenceTable(),
        phase_runtime=phase_rt,
        rank_ctx=RankContext(
            rank=0, world_size=2, local_rank=0, local_world_size=2, decode_group_size=2
        ),
        global_batch=pool,
        parallel_manager=parallel_manager,
        core_engine=core_engine,
        engine_config=engine_config,
        query_book={},
    )

    engine.bind_runtime(
        async_dma=SimpleNamespace(pending_kv_append_tasks=()), model_context_length=16384,
    )
    monkeypatch.setattr("batchgen.worker.prefill_engine.bind_query_book_slot", Mock(return_value=0))
    engine._config_prefill_for_batch(
        ["u1"],
        token_cap=64,
        attn_group_size=1,  # DP prefill while decode serve-group is 2
        assign_decode_dp_groups=Mock(),
        decode_ctx=None,
        check_local_binding_matches_group=Mock(),
        desired_phase_key=Mock(return_value="prefill-key"),
        install_prefill_weight_copy_pipeline=Mock(),
        owns_local_sequence=Mock(return_value=True),
        persistent_phase_enabled=Mock(return_value=True),
        request_phase_instance_reuse=Mock(),
        trajectory_commit_requested=Mock(return_value=True),
        transition_phase=Mock(return_value=(False, True)),
    )

    assert captured["group_size"] == 2
    assert captured["trajectory"] is True
    assert captured["kv_state"] is kv_state
    assert captured["core_engine"] is core_engine
    assert captured["parallel_manager"] is parallel_manager
    assert captured["model_context_length"] == 16384
    assert captured["host_views"] == {0: "host"}
    arenas = {3: object()}
    captured["adopt_mirrored_trajectory_arenas"](arenas)
    traj.adopt_mirrored_arenas.assert_called_once_with(
        arenas, committer=traj.get_or_build_committer.return_value,
    )


# ---------------------------------------------------------------------------
# Bug 4: prefix_cache_debug_stats and shared_prefix_admission bool semantics
# ---------------------------------------------------------------------------


def test_prefix_reuse_state_bool_defaults_and_update_no_typeerror() -> None:
    state = PrefixReuseState(rank=0, world_size=2)
    assert state.prefix_cache_debug_stats is False
    assert state.shared_prefix_admission is True

    # Shared-prefix credit must NOT be silently disabled on a freshly built store.
    assert (
        state.shared_prefix_credit_enabled(
            enable_prefix_cache=True,
            pool_enabled=True,
            prefill_pool_page_budget=8,
        )
        is True
    )

    # Boolean updates must never fail with TypeError (dict(True)).
    state.update_prefix_cache_state(debug_stats=True, shared_prefix_admission=False)
    assert state.prefix_cache_debug_stats is True
    assert state.shared_prefix_admission is False
    assert (
        state.shared_prefix_credit_enabled(
            enable_prefix_cache=True,
            pool_enabled=True,
            prefill_pool_page_budget=8,
        )
        is False
    )

    state.update_prefix_cache_state(debug_stats=False, shared_prefix_admission=True)
    assert state.prefix_cache_debug_stats is False
    assert state.shared_prefix_admission is True


def test_prefill_engine_uses_false_fallback_for_prefix_cache_debug_stats() -> None:
    src = (REPO / "batchgen" / "worker" / "prefill_engine.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "PrefillEngine"
    )
    prepare_fn = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_prepare_prefill_batch"
    )
    assign = next(
        n
        for n in ast.walk(prepare_fn)
        if isinstance(n, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "prefix_cache_debug_stats"
            for t in n.targets
        )
    )
    unparsed = ast.unparse(assign.value)
    assert "False" in unparsed
    assert "{}" not in unparsed


# ---------------------------------------------------------------------------
# Bug 5: PrefillRuntimeState.pool_base default + pre-constructed pool wave guard
# ---------------------------------------------------------------------------


def test_prefill_runtime_state_initializes_pool_base_and_keeps_k15_leaf_contract() -> None:
    state = PrefillRuntimeState()
    assert state.pool_base == (0, 0, 0)
    assert state.progress_guard is None
    assert PREFILL_STATE_CONTRACT["allowed_collaborators"] == ()

    guard = SimpleNamespace(observe=Mock())
    state_with_guard = PrefillRuntimeState(progress_guard=guard)
    assert state_with_guard.progress_guard is guard
    assert state_with_guard.pool_base == (0, 0, 0)


@pytest.mark.parametrize("explicit_pool_base", [(0, 0, 0), None])
def test_prefill_prepacked_pool_handles_preconstructed_pool_wave_without_typeerror(
    monkeypatch, explicit_pool_base
) -> None:
    pool_state = PrefillRuntimeState()
    if explicit_pool_base is None:
        pool_state.update_pool_state(pool_base=None)

    pool_obj = SimpleNamespace(
        num_pages=4,
        free_pages=4,
        kernel_dump=None,
        k=object(),
        v=object(),
        indexer=object(),
    )
    rows = SimpleNamespace(
        items=[],
        input_ids=torch.tensor([1, 2], dtype=torch.int64),
        tail_rows=torch.tensor([1], dtype=torch.int64),
        tail_wave_indices=[0],
    )
    wave = SimpleNamespace(
        pool=pool_obj,
        uuids=["u1"],
        global_ids=[0],
        segment_sids={},
        materialized=set(),
        plan=SimpleNamespace(
            chunks=["c0"],
            computed_tokens=2,
            prompt_tokens=2,
            segments=[],
            threshold=1,
            peak_pool_pages=1,
        ),
        executor=SimpleNamespace(
            build=lambda c: rows,
            finish=lambda c: None,
            close=lambda: None,
        ),
        row_host_targets=lambda r: ([], []),
    )
    pool_state.update_pool_state(pool_wave=wave)

    seq_table = SequenceTable()
    seq_table.bind("u1", 0)
    batch = SequenceBatch()
    batch.add_sequence(SequenceEntry(uuid="u1", global_idx=0, prompt_length=2, max_decode_length=4))

    binder = SimpleNamespace(
        _bind_prefill_pool_segments=Mock(),
        _bind_prefill_pool_layer_state=Mock(),
        _install_prefill_pool_rows=Mock(),
        _drop_prefill_pool_offload_recorder=Mock(),
        _unbind_prefill_pool_segments=Mock(),
    )
    engine = PrefillEngine(
        config=PrefillDeploymentConfig(torch_device="cpu"),
        prefill_state=pool_state,
        seq_table=seq_table,
        traj_store=SimpleNamespace(free_kda_sequences=Mock()),
        rank_ctx=RankContext(
            rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
        ),
        global_batch=batch,
        parallel_manager=SimpleNamespace(),
        engine_config=SimpleNamespace(
            Module_Batching_Config=SimpleNamespace(
                prefill_prefix_pool_workspace_bytes=10**9
            )
        ),
        weight_passes=SimpleNamespace(begin=Mock(), end=Mock()),
        model_binder=binder,
    )

    monkeypatch.setattr(engine, "_new_pool_epilogue_tracer", lambda w: None)
    monkeypatch.setattr(engine, "_new_pool_offload_check_recorder", lambda w: None)
    monkeypatch.setattr(engine, "_materialized_segment_loader", lambda w, **kw: None)
    monkeypatch.setattr(engine, "_load_materialized_segments", lambda w, r, l: 0)
    monkeypatch.setattr(
        engine, "_prefill_model_pass", lambda *a, **kw: torch.zeros((1, 4))
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1000, 2000))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev=None: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    import batchgen.prefix_reuse.wave_plan as wave_plan_mod

    monkeypatch.setattr(
        wave_plan_mod,
        "prefill_plan_work",
        lambda plan: SimpleNamespace(full_attention_pairs=3, item_rows=1),
    )

    appended = []
    engine.bind_runtime(
        select_tokens=lambda logits, seqs, **kw: torch.tensor([42], dtype=torch.int64),
        decode_state=SimpleNamespace(batch_logprobs=None),
    )
    engine.traj_store.append_token_for_seq = lambda seq, tok, **kw: appended.append((seq.uuid, tok))
    out = engine._prefill_prepacked_pool(
        [0],
        feed_watchdog=lambda: None,
        completion_ctx=SimpleNamespace(eos_token_ids=set()),
    )

    assert out.tolist() == [42]
    assert appended == [("u1", 42)]


# ---------------------------------------------------------------------------
# P0-1..P1-5 (ecdc789d): Worker wiring & ordered shutdown ref-release guards
# ---------------------------------------------------------------------------


def test_worker_wiring_uses_step_obs_prefix_fields_and_direct_rank_sync():
    """Pin prefill collaborators and keyword-only decode synchronization."""
    import ast
    from pathlib import Path

    worker_path = (
        Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    )
    src = worker_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # P0-1: prefix_host_resource_fields lives on StepObservabilityEngine, not KVCapacityEngine.
    assert "self._kv_capacity_engine._prefix_host_resource_fields" not in src
    prefill = (worker_path.parents[1] / "prefill_engine.py").read_text()
    assert "self._obs._prefix_host_resource_fields(decode_ctx)" in prefill
    assert "self._kv_engine._prefix_host_resource_fields" not in prefill

    # Both synchronizers require decode_uuids by keyword.
    wave, = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "select_and_sync_decode_wave_batch"
    ]
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in wave.keywords}
    assert kwargs["rank_sync"] == "self._rank_sync_engine"
    assert kwargs["sync_ctx"] == "sync_ctx"
    engine = ast.parse((worker_path.parents[1] / "decode_engine.py").read_text())
    select = next(fn for fn in engine.body if isinstance(fn, ast.FunctionDef)
                  and fn.name == "select_and_sync_decode_wave_batch")
    for name in ("_sync_decode_uuids_tensor", "_sync_completion_status_tensor"):
        call, = [node for node in ast.walk(select)
                 if isinstance(node, ast.Call) and ast.unparse(node.func) == f"rank_sync.{name}"]
        assert ast.unparse(call) == f"rank_sync.{name}(sync_ctx, decode_uuids=decode_uuids)"

    # Prefill forwards the token count by keyword to the bound rank synchronizer.
    assert "self._rank_sync.sync_prefill_moe_rank_counts(" in prefill
    assert "local_token_count=local_token_count" in prefill

    # No positional adapters remain.
    top_funcs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    assert "_sync_decode_uuids_tensor" not in top_funcs
    assert "_sync_completion_status_tensor" not in top_funcs
    assert "_sync_prefill_moe_rank_counts" not in top_funcs


def test_shutdown_worker_runtime_drops_owner_refs_before_weights_storage():
    """P1-5: _shutdown_worker_runtime clears state-owner & engine refs before Weights_Storage."""
    import ast
    import gc
    import weakref
    from functools import partial
    from pathlib import Path

    from batchgen.worker.kv_capacity_state import KVCapacityState
    from batchgen.worker.phase_runtime import PhaseRuntime
    from batchgen.worker.prefill_engine import PrefillEngine
    from batchgen.worker.state.trajectory_store import TrajectoryStore
    from batchgen.worker.weight_passes import WeightPasses

    loop_path = (
        Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"
    )
    tree = ast.parse(loop_path.read_text(encoding="utf-8"))
    fn_names = {
        "_drop_worker_model_and_kv",
        "_drop_worker_buffers_and_state",
        "_drop_worker_engine_refs",
        "_shutdown_worker_runtime",
    }
    fn_nodes = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in fn_names
    ]
    assert len(fn_nodes) == len(fn_names)
    ns = {"gc": gc, "partial": partial}
    exec(compile(ast.Module(body=fn_nodes, type_ignores=[]), str(loop_path), "exec"), ns)
    _shutdown_worker_runtime = ns["_shutdown_worker_runtime"]

    class _Tracked:
        pass

    core_engine = _Tracked()
    core_engine.terminate = Mock()
    model = _Tracked()
    parallel_manager = _Tracked()
    gpu_kv = _Tracked()
    host_kv = _Tracked()
    buf_pool = _Tracked()
    weights_storage = _Tracked()

    events = []
    core_ref = weakref.ref(core_engine)
    model_ref = weakref.ref(model)
    host_kv_ref = weakref.ref(host_kv)
    buf_pool_ref = weakref.ref(buf_pool)

    class _WorkerWithWeights:
        def __init__(
            self,
            *,
            core_engine_obj,
            model_obj,
            parallel_manager_obj,
            gpu_kv_obj,
            host_kv_obj,
            buf_pool_obj,
            weights_storage_obj,
        ):
            self.rank = 0
            self.core_engine = core_engine_obj
            self.model = model_obj
            self.parallel_manager = parallel_manager_obj
            self.initializer = object()
            self.global_batch = object()
            self._graph = None
            self._kv_state = KVCapacityState()
            self._kv_state.gpu_paged_kv_cache_manager = gpu_kv_obj
            self._kv_state.host_paged_kv_worker_view = host_kv_obj
            self._phase_runtime = PhaseRuntime()
            self._phase_runtime.enter_decode_phase(
                SimpleNamespace(core_engine=core_engine_obj, model=model_obj), rank=0
            )
            self._traj = TrajectoryStore()
            self._traj.bind_parallel_manager(parallel_manager_obj)
            self._traj.update_trajectory_buffer_state(buffer_pool=buf_pool_obj)
            self._weight_passes = WeightPasses(core_engine_obj, rank=0)
            self._prefill_engine = PrefillEngine(
                model=model_obj,
                parallel_manager=parallel_manager_obj,
                core_engine=core_engine_obj,
                global_batch=self.global_batch,
                weight_passes=self._weight_passes,
            )
            self._weights_storage = weights_storage_obj

        @property
        def weights_storage(self):
            return self._weights_storage

        @weights_storage.setter
        def weights_storage(self, value):
            if value is None:
                events.append(
                    (
                        "drop_weights_storage",
                        core_ref() is None,
                        model_ref() is None,
                        host_kv_ref() is None,
                        buf_pool_ref() is None,
                    )
                )
            self._weights_storage = value

    worker = _WorkerWithWeights(
        core_engine_obj=core_engine,
        model_obj=model,
        parallel_manager_obj=parallel_manager,
        gpu_kv_obj=gpu_kv,
        host_kv_obj=host_kv,
        buf_pool_obj=buf_pool,
        weights_storage_obj=weights_storage,
    )
    del core_engine, model, parallel_manager, gpu_kv, host_kv, buf_pool, weights_storage

    _shutdown_worker_runtime(worker)

    assert events == [("drop_weights_storage", True, True, True, True)]
    assert worker._kv_state.gpu_paged_kv_cache_manager is None
    assert worker._kv_state.host_paged_kv_worker_view is None
    assert worker._phase_runtime.held_decode_phase_context is None
    assert worker._traj.buffer_pool is None
    assert worker._traj._parallel_manager is None
    assert worker._prefill_engine is None
    assert worker._weight_passes is None
