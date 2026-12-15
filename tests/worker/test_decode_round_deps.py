"""Shape and single-writer mutation tests for DecodeRoundDeps (Wave 5).

Pins:
1. The frozen deps bundle's exact field inventory, with one
   orchestrator hook.
2. Absorbed worker callbacks mutate the real single-writer owners in place.
3. decode_engine keeps ZERO runtime imports of its import-cycle sibling
   engines and of batchgen.worker.engine.continuous_batching — those collaborators arrive
   as injected deps fields.
"""

import ast
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import DecodeRoundDeps
from batchgen.worker.decode_state import DecodeRuntimeState

EXPECTED_FIELDS = (
    # Immutable rank/config facts & composition-root handles
    "rank_ctx",
    "torch_device",
    "model",
    "model_config",
    "engine_config",
    "parallel_manager",
    "core_engine",
    "global_batch",
    "query_book",
    "admission_queue",
    "phase_ctx",
    # Single-writer state owners
    "decode_state",
    "kv_state",
    "graph_runtime",
    "phase_runtime",
    "seq_table",
    "traj_store",
    "prefix_reuse",
    "async_dma",
    # Collaborating engines and injected sibling-engine seams
    "kv_engine",
    "rank_sync",
    "obs",
    "lifecycle",
    "weight_passes",
    "boundary_planner",
    "boundary_executor",
    "quiesce_decode",
    "sync_seq_metadata_collective",
    "host_kv_owner_reports",
    "boundary_timing_factory",
    "completion_ctx",
    "completion_outlet",
    # Process-wide wrapper seam
    "phase_state_mod",
    "attn_wrapper",
    "attn_wrapper_base",
    # Orchestrator hook and debug snapshot
    "poll_admissions",
    "debug_values",
    # Deployment-static decode configuration facts
    "repetition_ngram_check_interval", "spec_settings", "step_timeout", "response_queue", "scheduler_factory", "create_stepper",
    "enable_decode_preemption",
    "host_kv_watermark",
    "whole_model_graphs_requested",
    "decode_graph_bucket_sizes",
    # Debug / diagnostic toggles
    "decode_assert_enabled",
    "multi_batch_diag",
    "cb_debug",
    # Process self-exit seam (defaults to os._exit)
    "self_exit",
)

ORCHESTRATOR_HOOKS = (
    "poll_admissions",
)


def make_deps(**overrides):
    values = {
        field.name: SimpleNamespace() for field in dataclasses.fields(DecodeRoundDeps)
        if field.default is dataclasses.MISSING
    }
    values.update({name: Mock() for name in ORCHESTRATOR_HOOKS})
    values.update(
        rank_ctx=SimpleNamespace(rank=1, local_rank=0, world_size=1, node_id=0,
                                 decode_group_size=1, owns_host_kv=False),
        torch_device="cuda:0",
        phase_ctx=SimpleNamespace(facts=SimpleNamespace(max_step_tokens=1, page_size=64)),
        model=SimpleNamespace(parameters=Mock()),
        parallel_manager=SimpleNamespace(decode_step_graph=None),
        graph_runtime=SimpleNamespace(
            criticality_probe=None, cuda_graph_adapter=None, criticality_probe_request=None,
        ),
        quiesce_decode=Mock(),
        sync_seq_metadata_collective=Mock(),
        host_kv_owner_reports=Mock(),
        boundary_timing_factory=Mock(),
        completion_outlet=Mock(),
        debug_values=None,
    )
    values.update(overrides)
    return DecodeRoundDeps(**values)


def test_deps_is_a_frozen_dataclass_with_the_exact_field_inventory():
    assert dataclasses.is_dataclass(DecodeRoundDeps)
    assert tuple(f.name for f in dataclasses.fields(DecodeRoundDeps)) == EXPECTED_FIELDS

    deps = make_deps()
    with pytest.raises(dataclasses.FrozenInstanceError):
        deps.decode_state = SimpleNamespace()

    # Deployment-static facts default safely.
    assert deps.enable_decode_preemption is True
    assert deps.host_kv_watermark == 0
    assert deps.whole_model_graphs_requested is False
    assert deps.decode_graph_bucket_sizes == ()
    assert deps.decode_assert_enabled is False
    assert deps.multi_batch_diag is False
    assert deps.cb_debug is False


def test_only_admission_polling_remains_an_orchestrator_hook():
    hook_fields = tuple(
        f.name for f in dataclasses.fields(DecodeRoundDeps)
        if f.name in ORCHESTRATOR_HOOKS
    )
    assert hook_fields == ORCHESTRATOR_HOOKS
    assert not {"decode_model_forward", "select_decode_tokens", "read_debug_values",
                "completion_outlet_factory"}.intersection(DecodeRoundDeps.__annotations__)
    # The retired ferry trio must stay deleted.
    for name in (
        "DecoupledDecodeContext",
        "DecoupledDecodeCallbacks",
        "DecoupledDecodeOutcome",
    ):
        assert not hasattr(decode_engine, name), name


def test_publish_decode_round_obs_mutates_the_real_decode_state_in_place():
    state = DecodeRuntimeState()
    state.update_batch_sizing(tokens_unread=1)
    assert state.decode_tokens_unread == 1
    counters = object()

    deps = make_deps(decode_state=state)
    decode_engine.publish_decode_round_obs(deps, counters)

    assert state.decode_tokens_unread == 0
    assert state.step_counters is counters


def test_handle_decode_cohort_shutdown_marks_then_quiesces_through_injected_seam():
    order = []
    rank_sync = SimpleNamespace(
        mark_cohort_shutdown_observed=lambda: order.append("mark"),
        self_exit_on_quiesce_deadline=Mock(
            side_effect=lambda **kw: (order.append("self_exit_diag"), 86)[1]
        ),
    )
    exit_codes = []
    outcome = SimpleNamespace(self_exit_required=True, diagnostics={"d": 1})
    quiesce = Mock(side_effect=lambda *a, **kw: (order.append("quiesce"), outcome)[1])
    async_dma = SimpleNamespace(
        pending_async_load_task=None,
        pending_kv_append_tasks=(), pending_offload_tasks=(), poll_retired_offloads=Mock(),
        take_deferred_wait_errors=lambda: (),
        clear_async_load_tensors=lambda: None,
    )
    deps = make_deps(
        rank_ctx=SimpleNamespace(rank=3),
        torch_device="cpu",
        rank_sync=rank_sync,
        async_dma=async_dma,
        quiesce_decode=quiesce,
        lifecycle=SimpleNamespace(disable_decode_watchdog=lambda: None),
        self_exit=lambda code: (order.append("self_exit"), exit_codes.append(code)),
    )

    task = object()
    decode_engine.handle_decode_cohort_shutdown(deps, task)

    assert order == ["mark", "quiesce", "self_exit_diag", "self_exit"]
    assert exit_codes == [86]
    args, kwargs = quiesce.call_args
    assert args == (rank_sync,)
    assert kwargs["rank"] == 3
    assert kwargs["torch_device"] == "cpu"
    assert kwargs["pending_async_task"] is task
    rank_sync.self_exit_on_quiesce_deadline.assert_called_once_with(
        rank=3, diagnostics=outcome.diagnostics
    )


def test_sync_decode_sequence_metadata_routes_through_the_injected_collective():
    collective = Mock()
    traj_store = SimpleNamespace(sync_seq_metadata=Mock())
    deps = make_deps(
        rank_ctx=SimpleNamespace(
            rank=1, world_size=4, decode_group_size=2, owns_host_kv=True
        ),
        seq_table=SimpleNamespace(uuid_to_local={"u": 0}),
        traj_store=traj_store,
        sync_seq_metadata_collective=collective,
    )

    decode_engine.sync_decode_sequence_metadata(deps, ["u"])

    (call_args,) = collective.call_args_list
    args, kwargs = call_args
    assert args[0] == ["u"]
    assert args[1] is deps.global_batch
    assert args[2] is deps.seq_table.uuid_to_local
    assert args[3] is traj_store
    assert args[4:] == (1, 4)
    assert kwargs["decode_group_size"]() == 2
    assert kwargs["sync_trajectory_metadata"] is traj_store.sync_seq_metadata
    assert kwargs["owns_host_kv"] is True
    assert kwargs["owner_reports"] is deps.host_kv_owner_reports


def test_graph_rank_counts_refresh_before_replay_and_stay_cached():
    state = SimpleNamespace(
        current_decode_local_batch_size=2,
        current_decode_max_rank_batch_size=2,
        current_decode_rank_token_counts=[2, 2],
    )

    def refresh(ctx, batch, *, reason, decode_state):
        assert ctx is deps.phase_ctx and decode_state is state
        assert reason == "decode_step_batch_change"
        state.current_decode_local_batch_size = len(batch)
        state.current_decode_max_rank_batch_size = 3
        state.current_decode_rank_token_counts = [0, 3]
        return 3

    sync = Mock(side_effect=refresh)
    deps = make_deps(
        decode_state=state,
        graph_runtime=SimpleNamespace(whole_model_graph=True),
        rank_sync=SimpleNamespace(sync_decode_moe_rank_counts=sync),
    )
    resolve = decode_engine.resolve_decode_step_rank_batch_size
    assert resolve(deps, batch=[1, 2]) == (2, (2, 2), False)
    with pytest.raises(RuntimeError, match="coordinated rank-count"):
        resolve(deps, batch=[])
    sync.assert_not_called()
    refresh(deps.phase_ctx, [], reason="decode_step_batch_change", decode_state=state)
    assert resolve(deps, batch=[]) == (3, (0, 3), False)
    sync.assert_not_called()


def test_driver_uses_deps_without_forwarding_shells():
    tree = ast.parse(Path(decode_engine.__file__).read_text())
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not functions.keys() & {
        "feed_watchdog", "feed_decode_watchdog", "enable_decode_watchdog",
        "disable_decode_watchdog", "cohort_shutdown_requested", "log_host_kv_health",
        "sync_decode_moe_rank_counts_for_round", "page_boundary_fast_for_round",
    }
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    partials = {node for node in calls if ast.unparse(node.func) in {"partial", "functools.partial"}}
    assert len(partials) <= 5
    # Only callbacks crossing a module boundary may still require binding.
    for call in calls:
        if isinstance(call.func, ast.Name) and call.func.id in functions:
            assert not partials.intersection(call.args)
            assert not partials.intersection(kw.value for kw in call.keywords)


_SIBLING_FORBIDDEN_IMPORTS = {
    "batchgen.worker.engine.continuous_batching",
    "batchgen.worker.rank_sync_engine",
    "batchgen.worker.async_dma_channel",
    "batchgen.worker.kv_capacity_engine",
    "batchgen.worker.admission.boundary_executor",
    "batchgen.worker.admission.boundary_planner",
}


def test_decode_engine_has_zero_runtime_imports_of_cycle_siblings():
    tree = ast.parse(Path(decode_engine.__file__).read_text())
    offenders = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module in _SIBLING_FORBIDDEN_IMPORTS:
                offenders.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in _SIBLING_FORBIDDEN_IMPORTS:
                    offenders.append((node.lineno, alias.name))
    assert offenders == []
