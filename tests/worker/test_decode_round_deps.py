"""Shape and single-writer mutation tests for DecodeRoundDeps (Wave 4E).

Pins:
1. The frozen deps bundle's exact field inventory, with exactly four
   orchestrator hooks.
2. Absorbed worker callbacks mutate the real single-writer owners in place.
3. decode_engine keeps ZERO runtime imports of its import-cycle sibling
   engines and of batchgen.continuous_batching — those collaborators arrive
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
    "decision_interval",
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
    "completion_outlet_factory",
    # Process-wide wrapper seam
    "phase_state_mod",
    "attn_wrapper",
    "attn_wrapper_base",
    # Orchestrator hooks (the ONLY four)
    "decode_model_forward",
    "select_decode_tokens",
    "poll_admissions",
    "read_debug_values",
    # Deployment-static decode configuration facts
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
    "decode_model_forward",
    "select_decode_tokens",
    "poll_admissions",
    "read_debug_values",
)


def make_deps(**overrides):
    values = {
        name: SimpleNamespace() for name in EXPECTED_FIELDS[:37]
    }
    values.update({name: Mock() for name in ORCHESTRATOR_HOOKS})
    values.update(
        quiesce_decode=Mock(),
        sync_seq_metadata_collective=Mock(),
        host_kv_owner_reports=Mock(),
        boundary_timing_factory=Mock(),
        completion_outlet_factory=Mock(),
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


def test_exactly_four_orchestrator_hooks():
    hook_fields = tuple(
        f.name for f in dataclasses.fields(DecodeRoundDeps)
        if f.name in ORCHESTRATOR_HOOKS
    )
    assert hook_fields == ORCHESTRATOR_HOOKS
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
        pending_kv_append_tasks=(),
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


def test_page_boundary_fast_dispatches_through_the_injected_boundary_modules():
    sentinel = object()
    executor_mod = SimpleNamespace(
        page_boundary_fast=Mock(return_value=sentinel),
        CompletionIO=Mock(),
        BoundaryExecutor=Mock(),
    )
    planner_mod = SimpleNamespace(BoundaryPlanner=Mock())
    timing_factory = Mock()
    outlet = SimpleNamespace(
        gather_completed_tokens=Mock(), report_completion=Mock()
    )
    deps = make_deps(
        boundary_executor=executor_mod,
        boundary_planner=planner_mod,
        boundary_timing_factory=timing_factory,
        completion_outlet_factory=lambda: outlet,
    )

    result = decode_engine.page_boundary_fast_for_round(
        deps, ["u"], [0], None, None, [], [], [],
    )

    assert result is sentinel
    (call_args,) = executor_mod.page_boundary_fast.call_args_list
    args, kwargs = call_args
    assert args[0] is deps.phase_ctx
    assert kwargs["timing"] is timing_factory.return_value
    assert kwargs["boundary_planner"] is planner_mod.BoundaryPlanner.return_value
    assert kwargs["boundary_executor"] is executor_mod.BoundaryExecutor.return_value
    assert kwargs["completion"] is executor_mod.CompletionIO.return_value
    assert kwargs["kv_engine"] is deps.kv_engine
    assert kwargs["decode_state"] is deps.decode_state
    assert kwargs["kv_state"] is deps.kv_state
    assert kwargs["async_dma"] is deps.async_dma
    assert kwargs["rank_sync"] is deps.rank_sync
    assert kwargs["phase_runtime"] is deps.phase_runtime
    executor_mod.CompletionIO.assert_called_once_with(
        gather_completed_tokens=outlet.gather_completed_tokens,
        report_completion=outlet.report_completion,
    )


_SIBLING_FORBIDDEN_IMPORTS = {
    "batchgen.continuous_batching",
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
