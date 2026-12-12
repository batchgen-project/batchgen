import ast
import logging
from dataclasses import FrozenInstanceError
from inspect import getsource, signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    DecodeRoundObservabilityOutcome,
    initialize_decode_round_observability,
)
from tests.worker.test_decode_round_deps import make_deps

_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()


def _run_decoupled_gpu_decode_ast():
    tree = ast.parse(_ENGINE_SOURCE.read_text(), filename=str(_ENGINE_SOURCE))
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
    )


@pytest.fixture
def actions(monkeypatch):
    actions = Mock()
    actions.perf_counter.side_effect = [100.0, 101.0]
    actions.host_capacity_due_all_ranks.return_value = True
    actions.sync_decode_moe_rank_counts.return_value = 3
    actions.model_parameters.return_value = iter([SimpleNamespace(device="cuda:0")])
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=actions.perf_counter)
    )
    monkeypatch.setattr(decode_engine.torch, "empty", actions.empty)
    monkeypatch.setattr(decode_engine.torch.cuda, "Event", actions.event)
    monkeypatch.setattr(decode_engine, "StepCounters", actions.new_step_counters)
    monkeypatch.setattr(decode_engine, "DecodeSamplingResidency", actions.sampling_residency)
    return actions


@pytest.fixture
def obs_inputs(actions):
    return dict(
        deps=make_deps(
            global_batch=[1, 2, 3, 4],
            decode_state=SimpleNamespace(
                cumulative_decode_iterations=8,
                cumulative_decode_boundaries=2,
                cumulative_boundary_ms=12.5,
                cumulative_forward_ms=40.5,
                step_counters=None,
            ),
            kv_engine=SimpleNamespace(_host_capacity_due_all_ranks=actions.host_capacity_due_all_ranks),
            rank_sync=SimpleNamespace(sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts),
            model=SimpleNamespace(parameters=actions.model_parameters),
            graph_runtime=SimpleNamespace(
                criticality_probe=actions.probe,
                cuda_graph_adapter=object(),
                criticality_probe_request=object(),
            ),
            parallel_manager=SimpleNamespace(decode_step_graph=actions.read_decode_step_graph),
        ),
        batch=[1, 2],
        device_memory_query=actions.device_memory_query,
    )


def test_decode_round_observability_direct_params_contract(obs_inputs, actions):
    parameters = signature(initialize_decode_round_observability).parameters
    assert tuple(parameters) == ("deps", "batch", "device_memory_query")

    initializer = ast.parse(getsource(initialize_decode_round_observability))
    assert not any(
        isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
        and node.value.id in {"self", "worker"}
        for node in ast.walk(initializer)
    )

    run = _run_decoupled_gpu_decode_ast()
    assert [
        ast.unparse(node)
        for node in ast.walk(run)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "publish_decode_round_obs"
    ] == ["publish_decode_round_obs(deps, _obs_out.step_counters)"]
    publish_src = ast.unparse(
        ast.parse(getsource(decode_engine.publish_decode_round_obs))
    )
    assert "deps.decode_state.update_batch_sizing(tokens_unread=0)" in publish_src
    assert "deps.decode_state.publish_step_counters(step_counters)" in publish_src

    outcome = initialize_decode_round_observability(**obs_inputs)
    assert isinstance(outcome, DecodeRoundObservabilityOutcome)
    with pytest.raises(FrozenInstanceError):
        outcome.local_iteration = 1

    assert (outcome.local_iteration, outcome.global_batch_size) == (0, 4)
    assert outcome.force_host_boundary is True
    assert outcome.max_batch_size == 3
    assert outcome.page_table_verified_this_batch is True
    assert isinstance(outcome.readback_ring, decode_engine.TokenReadbackRing)
    assert outcome.pending_step is None
    assert outcome.bad_rows_drain_due is False
    assert outcome.sampling_residency is actions.sampling_residency.return_value
    assert (outcome.heartbeat_last_time, outcome.heartbeat_tokens, outcome.hkv_last_time) == (100.0, 0, 101.0)
    assert outcome.device_memory_query is obs_inputs["device_memory_query"]
    actions.device_memory_query.assert_not_called()
    assert outcome.step_split == decode_engine.new_decode_step_split()
    assert isinstance(outcome.forward_event_ring, decode_engine.ForwardEventRing)
    assert outcome.probe is actions.probe
    assert outcome.probe_adapter is obs_inputs["deps"].graph_runtime.cuda_graph_adapter
    assert outcome.probe_round_request is obs_inputs["deps"].graph_runtime.criticality_probe_request
    assert outcome.probe_mismatch_logged is False
    assert outcome.decode_step_graph is actions.read_decode_step_graph.return_value
    assert outcome.cumulative_decode_iterations == 8
    assert outcome.cumulative_decode_boundaries == 2
    assert outcome.cumulative_boundary_ms == 12.5
    assert outcome.cumulative_forward_ms == 40.5


@pytest.mark.parametrize("reuse", [False, True])
def test_step_counters_begin_once_and_return_created_or_reused_object(obs_inputs, actions, reuse):
    if reuse:
        obs_inputs["deps"].decode_state.step_counters = actions.existing_step_counters

    outcome = initialize_decode_round_observability(**obs_inputs)

    if reuse:
        assert outcome.step_counters is actions.existing_step_counters
        actions.new_step_counters.assert_not_called()
    else:
        assert outcome.step_counters is actions.new_step_counters.return_value
        actions.new_step_counters.assert_called_once_with(
            logging.getLogger(decode_engine.__name__), 100.0
        )
    outcome.step_counters.begin_round.assert_called_once_with(100.0)


def test_collective_runs_once_before_pinned_allocation_even_with_no_local_rows(obs_inputs, actions):
    obs_inputs["batch"] = []
    actions.sync_decode_moe_rank_counts.return_value = 0

    initialize_decode_round_observability(**obs_inputs)

    deps = obs_inputs["deps"]
    actions.sync_decode_moe_rank_counts.assert_called_once_with(
        deps.phase_ctx, [], reason="decode_entry", decode_state=deps.decode_state
    )
    assert actions.mock_calls[:3] == [
        call.host_capacity_due_all_ranks(deps.phase_ctx, [], _is_sequence_completed=ANY),
        call.sync_decode_moe_rank_counts(deps.phase_ctx, [], reason="decode_entry", decode_state=deps.decode_state),
        call.empty(1, 1, dtype=decode_engine.torch.long, pin_memory=True),
    ]
    assert actions.mock_calls[-2:] == [call.probe.begin_round(), call.read_decode_step_graph()]


def test_model_device_mismatch_raises_before_sampling_and_heartbeat(obs_inputs, actions):
    actions.model_parameters.return_value = iter([SimpleNamespace(device="cuda:2")])

    with pytest.raises(RuntimeError) as exc_info:
        initialize_decode_round_observability(**obs_inputs)

    assert str(exc_info.value) == (
        "Rank 1: decode device mismatch — model parameters are on cuda:2 but "
        "worker torch_device is cuda:0; the resident sampling tensors would be "
        "allocated on the wrong device"
    )
    actions.sampling_residency.assert_not_called()
    actions.new_step_counters.assert_not_called()
    actions.read_decode_step_graph.assert_not_called()


class RecordingDecodeState(SimpleNamespace):
    def update_batch_sizing(self, *, tokens_unread):
        self.decode_tokens_unread = int(tokens_unread)

    def publish_step_counters(self, counters):
        self.step_counters = counters

    def set_cumulative_iterations(self, iterations):
        self.cumulative_decode_iterations = iterations

    def record_boundary_timing(self, elapsed_ms):
        self.cumulative_boundary_ms += float(elapsed_ms)
        self.cumulative_decode_boundaries += 1

    def add_forward_time(self, elapsed_ms):
        self.cumulative_forward_ms += float(elapsed_ms)

    def invalidate_metadata_cache(self):
        self.decode_metadata_batch_key = None
        self.decode_metadata_cpu_seqlens = None


@pytest.mark.parametrize(
    "existing_counters, expected_counters",
    [
        (
            {
                "cumulative_decode_iterations": 0,
                "cumulative_decode_boundaries": 0,
                "cumulative_boundary_ms": 0.0,
                "cumulative_forward_ms": 0.0,
            },
            (0, 0, 0.0, 0.0),
        ),
        (
            {
                "cumulative_decode_iterations": 8,
                "cumulative_decode_boundaries": 2,
                "cumulative_boundary_ms": 12.5,
                "cumulative_forward_ms": None,
            },
            (8, 2, 12.5, None),
        ),
    ],
)
def test_caller_binds_deps_state_at_round_entry(
    monkeypatch, actions, existing_counters, expected_counters,
):
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

    class UnexpectedResidencyAccess:
        def __contains__(self, uuid):
            raise AssertionError(f"Unexpected residency check for {uuid!r}")

        def mark_resident(self, uuid):
            raise AssertionError(f"Unexpected residency mark for {uuid!r}")

    batch = [1]
    async_dma = DecodeRoundAsyncChannel()
    decode_state = RecordingDecodeState(
        decode_tokens_unread=True,
        step_counters=None,
        **existing_counters,
    )

    def sync_counts(phase_ctx, batch, *, reason, decode_state):
        assert phase_ctx is deps.phase_ctx
        assert decode_state is deps.decode_state
        assert decode_state.decode_tokens_unread is True
        assert (
            decode_state.cumulative_decode_iterations,
            decode_state.cumulative_decode_boundaries,
            decode_state.cumulative_boundary_ms,
            decode_state.cumulative_forward_ms,
        ) == expected_counters
        return 3

    class StopAtWatchdog(Exception):
        pass

    actions.sync_decode_moe_rank_counts.side_effect = sync_counts
    actions.enable_decode_watchdog.side_effect = StopAtWatchdog
    actions.is_available.return_value = True
    monkeypatch.setattr(decode_engine.torch.cuda, "is_available", actions.is_available)
    monkeypatch.setattr(decode_engine.torch.cuda, "mem_get_info", actions.mem_get_info)

    outcomes = []

    def record_outcome(deps, **kwargs):
        outcome = initialize_decode_round_observability(deps, **kwargs)
        assert decode_state.decode_tokens_unread is True
        assert decode_state.step_counters is None
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(
        decode_engine, "initialize_decode_round_observability", record_outcome
    )
    monkeypatch.setattr(
        decode_engine, "bind_decode_entry_model_state",
        lambda *a, **kw: actions.bind_decode_entry_model_state(*a[1:], **kw),
    )
    monkeypatch.setattr(
        decode_engine, "decode_profile_capture_state", lambda deps: Mock(log_suffix=""),
    )
    deps = make_deps(
        kv_engine=SimpleNamespace(_host_capacity_due_all_ranks=actions.host_capacity_due_all_ranks),
        rank_sync=SimpleNamespace(sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts),
        parallel_manager=SimpleNamespace(decode_step_graph=actions.read_decode_step_graph),
        decode_state=decode_state,
        async_dma=async_dma,
        seq_table=SimpleNamespace(local_to_uuid={}),
        kv_state=SimpleNamespace(
            gpu_paged_kv_cache_manager=object(),
            sequences_with_gpu_kv=UnexpectedResidencyAccess(),
        ),
        global_batch=batch,
        model=SimpleNamespace(parameters=actions.model_parameters),
        lifecycle=SimpleNamespace(enable_decode_watchdog=actions.enable_decode_watchdog),
    )

    with pytest.raises(StopAtWatchdog):
        decode_engine.run_decoupled_gpu_decode(deps, ["active"], batch, object())

    actions.sync_decode_moe_rank_counts.assert_called_once_with(
        deps.phase_ctx, batch, reason="decode_entry", decode_state=decode_state
    )
    actions.is_available.assert_called_once_with()
    assert actions.mock_calls.index(call.is_available()) < (
        actions.mock_calls.index(call.perf_counter())
    ) < actions.mock_calls.index(
        call.new_step_counters(logging.getLogger(decode_engine.__name__), 100.0)
    )
    actions.mem_get_info.assert_not_called()
    outcome, = outcomes
    assert decode_state.decode_tokens_unread == 0
    assert decode_state.step_counters is outcome.step_counters
    assert (
        outcome.cumulative_decode_iterations,
        outcome.cumulative_decode_boundaries,
        outcome.cumulative_boundary_ms,
        outcome.cumulative_forward_ms,
    ) == expected_counters
    outcome.device_memory_query()
    actions.mem_get_info.assert_called_once_with("cuda:0")


def test_run_decoupled_gpu_decode_reads_host_kv_page_stats_live_after_boundary(monkeypatch, caplog):
    import time

    import torch

    live_kv_state = SimpleNamespace(
        gpu_paged_kv_cache_manager=SimpleNamespace(is_initialized=False),
        sequences_with_gpu_kv=set(),
        host_kv_page_stats=None,
    )
    monkeypatch.setattr(decode_engine, "BATCHGEN_CB_DEBUG", False)
    fresh_stats = {"used": 42, "total": 100, "free_percent": 58.0}

    def fake_prepare_round(deps, **_kwargs):
        return SimpleNamespace(
            pending_async_task=None,
            pending_load_uuids=[],
            pending_load_local=[],
            pending_load_global=[],
        )

    def fake_init_obs(deps, **_kwargs):
        return decode_engine.DecodeRoundObservabilityOutcome(
            local_iteration=0,
            global_batch_size=1,
            force_host_boundary=True,
            max_batch_size=1,
            page_table_verified_this_batch=True,
            readback_ring=None,
            pending_step=None,
            bad_rows_drain_due=False,
            sampling_residency=None,
            heartbeat_last_time=time.perf_counter(),
            heartbeat_tokens=0,
            hkv_last_time=time.perf_counter(),
            device_memory_query=None,
            step_split=decode_engine.new_decode_step_split(),
            forward_event_ring=Mock(),
            step_counters=Mock(),
            probe=None,
            probe_adapter=None,
            probe_round_request=None,
            probe_mismatch_logged=False,
            decode_step_graph=None,
            cumulative_decode_iterations=0,
            cumulative_decode_boundaries=0,
            cumulative_boundary_ms=0.0,
            cumulative_forward_ms=0.0,
        )

    def fake_page_boundary_fast(
        phase_ctx,
        decode_uuids,
        batch,
        _gpu_manager,
        pending_async_task,
        pending_load_uuids,
        pending_load_local,
        pending_load_global,
        **kwargs,
    ):
        assert decode_uuids == ["u0"]
        assert batch == [0]
        live_kv_state.host_kv_page_stats = fresh_stats
        return (
            [],
            [],
            pending_async_task,
            pending_load_uuids,
            pending_load_local,
            pending_load_global,
            SimpleNamespace(
                total_ms=1.0, total_active=0, total_prefilled=0,
                total_completed_cumulative=1, num_completed=1, num_loaded=0, num_onhold=0,
            ),
            False,
        )

    def noop(*args, **kwargs):
        pass

    monkeypatch.setattr(decode_engine, "prepare_decode_round", fake_prepare_round)
    monkeypatch.setattr(decode_engine, "initialize_decode_round_observability", fake_init_obs)
    executor_mod = SimpleNamespace(
        page_boundary_fast=Mock(side_effect=fake_page_boundary_fast),
        CompletionIO=Mock(),
        BoundaryExecutor=Mock(),
    )
    planner_mod = SimpleNamespace(BoundaryPlanner=Mock())
    timing_factory = Mock()
    outlet = SimpleNamespace(gather_completed_tokens=Mock(), report_completion=Mock())
    monkeypatch.setattr(decode_engine, "finish_decode_round", noop)
    monkeypatch.setattr(decode_engine, "bind_decode_entry_model_state", noop)
    monkeypatch.setattr(
        decode_engine, "decode_profile_capture_state",
        lambda deps: SimpleNamespace(log_suffix="", mark_round_enter=noop, mark_round_exit=noop),
    )
    monkeypatch.setattr(
        decode_engine, "record_decode_step_heartbeat",
        lambda deps, **kw: SimpleNamespace(
            heartbeat_last_time=kw["heartbeat_last_time"],
            heartbeat_tokens=kw["heartbeat_tokens"],
            step_split=kw["step_split"],
            bad_rows_drain_due=kw["bad_rows_drain_due"],
        ),
    )
    monkeypatch.setattr(
        decode_engine, "record_host_kv_health",
        lambda deps, **kw: SimpleNamespace(hkv_last_time=kw["hkv_last_time"]),
    )

    scheduler = Mock()
    scheduler.poll_commit.return_value.commit.action_flags = 1
    from batchgen.contracts.decode_step import STEP_BOUNDARY_ACTIONS
    scheduler.poll_commit.return_value.commit.action_flags = STEP_BOUNDARY_ACTIONS
    monkeypatch.setattr(decode_engine, "collect_step_control_flags", Mock(return_value=0))
    deps = make_deps(
        phase_ctx=SimpleNamespace(facts=SimpleNamespace(page_size=64, max_step_tokens=1,
            crossing_reserve_pages=0, draft_kv_pages_per_seq=0)),
        scheduler_factory=Mock(return_value=scheduler), create_stepper=Mock(), completion_ctx=SimpleNamespace(model_context_length=8192),
        boundary_executor=executor_mod,
        boundary_planner=planner_mod,
        boundary_timing_factory=timing_factory,
        completion_outlet_factory=lambda: outlet,
        rank_ctx=SimpleNamespace(rank=0, local_rank=0, world_size=1, node_id=0,
                                 decode_group_size=1, owns_host_kv=False),
        torch_device="cpu",
        kv_state=live_kv_state,
        decode_state=RecordingDecodeState(
            control_transport=Mock(), boundary_transport=Mock(), completion_delivery=Mock(),
            bind_step_scheduler=Mock(),
            cumulative_decode_iterations=0,
            cumulative_decode_boundaries=0,
            cumulative_boundary_ms=0.0,
            cumulative_forward_ms=0.0,
            decode_group_idx=0,
            step_counters=None,
            decode_tokens_unread=False,
        ),
        seq_table=SimpleNamespace(local_to_uuid={0: "u0"}, bump_row_epoch=noop),
        global_batch=SimpleNamespace(
            get_sequence=lambda _u: SimpleNamespace(global_idx=0),
            get_sequences_by_status=lambda status: [],
        ),
        admission_queue=None,
        model=SimpleNamespace(parameters=lambda: iter(())),
        async_dma=SimpleNamespace(reset_round=noop, clear_async_load_tensors=noop, has_pending_offload_slots=lambda: False, require_retired_offloads=noop),
        lifecycle=SimpleNamespace(
            enable_decode_watchdog=noop,
            disable_decode_watchdog=noop,
            feed_watchdog=noop,
            feed_decode_watchdog=noop,
        ),
        rank_sync=SimpleNamespace(_cohort_shutdown_requested=lambda: False),
    )
    with caplog.at_level(logging.INFO):
        result = decode_engine.run_decoupled_gpu_decode(
            deps, ["u0"], [0], torch.zeros((1, 1), dtype=torch.long),
        )
    assert result == ([], [])
    assert "Host KV: 42/100 pages (58.0% free)" in caplog.text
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


def test_select_tokens_fails_loud_when_logprobs_missing_callbacks():
    import torch

    from batchgen.worker.sampling_residency import select_tokens

    logits = torch.zeros((1, 4), dtype=torch.float32)
    seq = SimpleNamespace(uuid="u0", decoded_length=1, temperature=0.0, top_p=1.0, top_k=0)
    with pytest.raises(ValueError, match="requires owns_host_kv and is_sequence_completed"):
        select_tokens(
            logits,
            batch_sequences=[seq],
            rank=0,
            logged_sampling=False,
            attn_tp_size=1,
            server_layout=None,
            parallel_manager=None,
            decode_batch_all_greedy=lambda _s: True,
            build_sampling_tensors=lambda _s: (None, None, None),
            batch_logprobs={"u0": object()},
            owns_host_kv=None,
            is_sequence_completed=None,
        )


@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_readback_allocates_count_buffers_only_for_variable_width(obs_inputs, actions, width):
    obs_inputs["deps"].phase_ctx.facts.max_step_tokens = width
    outcome = initialize_decode_round_observability(**obs_inputs)
    counts = [c for c in actions.empty.call_args_list if c.kwargs.get("dtype") == decode_engine.torch.int32]
    tokens = [c for c in actions.empty.call_args_list if c.kwargs.get("dtype") == decode_engine.torch.int64]
    assert len(tokens) == outcome.readback_ring.SLOTS
    assert len(counts) == (0 if width == 1 else outcome.readback_ring.SLOTS)
    assert all(c.args == (3, width) and c.kwargs["pin_memory"] for c in tokens)
    assert (outcome.readback_ring._count_buffer_factory is None) == (width == 1)
