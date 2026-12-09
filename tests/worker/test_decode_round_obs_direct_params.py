import ast
import functools
import logging
from dataclasses import FrozenInstanceError
from inspect import Parameter, getsource, signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    DecodeRoundObservabilityOutcome,
    initialize_decode_round_observability,
)

_WORKER_SOURCE = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"


def _run_decoupled_gpu_decode_ast():
    tree = ast.parse(_WORKER_SOURCE.read_text(), filename=str(_WORKER_SOURCE))
    worker_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    return next(
        node for node in worker_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_decoupled_gpu_decode"
    )


def _compile_run_decoupled_gpu_decode(**overrides):
    fn_ast = _run_decoupled_gpu_decode_ast()
    mod = ast.Module(body=[fn_ast], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "functools": functools,
        "torch": decode_engine.torch,
        "DecodeProfileCapture": object,
        "prepare_decode_round": decode_engine.prepare_decode_round,
        "initialize_decode_round_observability": decode_engine.initialize_decode_round_observability,
    }
    ns.update(overrides)
    exec(compile(mod, str(_WORKER_SOURCE), "exec"), ns)
    return ns["_run_decoupled_gpu_decode"]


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
        rank=1,
        batch=[1, 2],
        global_batch=[1, 2, 3, 4],
        cumulative_decode_iterations=8,
        cumulative_decode_boundaries=2,
        cumulative_boundary_ms=12.5,
        cumulative_forward_ms=40.5,
        host_capacity_due_all_ranks=actions.host_capacity_due_all_ranks,
        sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts,
        model_parameters=actions.model_parameters,
        torch_device="cuda:0",
        device_memory_query=actions.device_memory_query,
        step_counters=None,
        probe=actions.probe,
        probe_adapter=object(),
        probe_round_request=object(),
        read_decode_step_graph=actions.read_decode_step_graph,
    )


def test_decode_round_observability_direct_params_contract(obs_inputs, actions):
    parameters = signature(initialize_decode_round_observability).parameters
    assert tuple(parameters) == (
        "rank",
        "batch",
        "global_batch",
        "cumulative_decode_iterations",
        "cumulative_decode_boundaries",
        "cumulative_boundary_ms",
        "cumulative_forward_ms",
        "host_capacity_due_all_ranks",
        "sync_decode_moe_rank_counts",
        "model_parameters",
        "torch_device",
        "device_memory_query",
        "step_counters",
        "probe",
        "probe_adapter",
        "probe_round_request",
        "read_decode_step_graph",
        "max_step_tokens",
    )
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY and (
            parameter.default is Parameter.empty or parameter.name == "max_step_tokens"
        ) for parameter in parameters.values()
    )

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
        if isinstance(node, ast.Assign)
        and any(
            ast.unparse(target) in {"self._decode_tokens_unread", "self._step_counters"}
            for target in node.targets
        )
    ] == ["self._decode_tokens_unread = False", "self._step_counters = _obs_out.step_counters"]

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
    assert outcome.probe is obs_inputs["probe"]
    assert outcome.probe_adapter is obs_inputs["probe_adapter"]
    assert outcome.probe_round_request is obs_inputs["probe_round_request"]
    assert outcome.probe_mismatch_logged is False
    assert outcome.decode_step_graph is actions.read_decode_step_graph.return_value
    assert outcome.cumulative_decode_iterations == 8
    assert outcome.cumulative_decode_boundaries == 2
    assert outcome.cumulative_boundary_ms == 12.5
    assert outcome.cumulative_forward_ms == 40.5


@pytest.mark.parametrize("reuse", [False, True])
def test_step_counters_begin_once_and_return_created_or_reused_object(obs_inputs, actions, reuse):
    if reuse:
        obs_inputs["step_counters"] = actions.existing_step_counters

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

    actions.sync_decode_moe_rank_counts.assert_called_once_with([], reason="decode_entry")
    assert actions.mock_calls[:3] == [
        call.host_capacity_due_all_ranks([]),
        call.sync_decode_moe_rank_counts([], reason="decode_entry"),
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


@pytest.mark.parametrize(
    "existing_counters, expected_counters",
    [
        (
            {
                "_cumulative_decode_iterations": 0,
                "_cumulative_decode_boundaries": 0,
                "_cumulative_boundary_ms": 0.0,
                "_cumulative_forward_ms": 0.0,
            },
            (0, 0, 0.0, 0.0),
        ),
        (
            {
                "_cumulative_decode_iterations": 8,
                "_cumulative_decode_boundaries": 2,
                "_cumulative_boundary_ms": 12.5,
                "_cumulative_forward_ms": None,
            },
            (8, 2, 12.5, None),
        ),
    ],
)
def test_caller_binds_worker_state_at_round_entry(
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
    worker = SimpleNamespace(
        gpu_paged_kv_cache_manager=object(),
        core_engine=SimpleNamespace(),
        _local_to_uuid_map={},
        _sequences_with_gpu_kv=UnexpectedResidencyAccess(),
        _graph=SimpleNamespace(cuda_graph_adapter=None),
        _async_dma=async_dma,
        _ensure_async_dma=lambda: async_dma,
        _decode_tokens_unread=True,
        rank=1,
        max_step_tokens=1,
        global_batch=batch,
        torch_device="cuda:0",
        model=SimpleNamespace(parameters=actions.model_parameters),
        _bind_decode_entry_model_state=actions.bind_decode_entry_model_state,
        _read_decode_step_graph=actions.read_decode_step_graph,
        _host_capacity_due_all_ranks=actions.host_capacity_due_all_ranks,
        _sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts,
        enable_decode_watchdog=actions.enable_decode_watchdog,
        **existing_counters,
    )

    def sync_counts(batch, *, reason):
        assert worker._decode_tokens_unread is True
        assert (
            worker._cumulative_decode_iterations,
            worker._cumulative_decode_boundaries,
            worker._cumulative_boundary_ms,
            worker._cumulative_forward_ms,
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

    def record_outcome(**kwargs):
        outcome = initialize_decode_round_observability(**kwargs)
        assert worker._decode_tokens_unread is True
        assert not hasattr(worker, "_step_counters")
        outcomes.append(outcome)
        return outcome

    run_fn = _compile_run_decoupled_gpu_decode(
        initialize_decode_round_observability=record_outcome,
    )

    with pytest.raises(StopAtWatchdog):
        run_fn(
            worker, ["active"], batch, object(), profile_capture=object(),
        )

    actions.sync_decode_moe_rank_counts.assert_called_once_with(batch, reason="decode_entry")
    actions.is_available.assert_called_once_with()
    assert actions.mock_calls.index(call.is_available()) < (
        actions.mock_calls.index(call.perf_counter())
    ) < actions.mock_calls.index(
        call.new_step_counters(logging.getLogger(decode_engine.__name__), 100.0)
    )
    actions.mem_get_info.assert_not_called()
    outcome, = outcomes
    assert worker._decode_tokens_unread is False
    assert worker._step_counters is outcome.step_counters
    assert (
        outcome.cumulative_decode_iterations,
        outcome.cumulative_decode_boundaries,
        outcome.cumulative_boundary_ms,
        outcome.cumulative_forward_ms,
    ) == expected_counters
    outcome.device_memory_query()
    actions.mem_get_info.assert_called_once_with("cuda:0")


@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_readback_allocates_count_buffers_only_for_variable_width(obs_inputs, actions, width):
    outcome = initialize_decode_round_observability(**obs_inputs, max_step_tokens=width)
    counts = [c for c in actions.empty.call_args_list if c.kwargs.get("dtype") == decode_engine.torch.int32]
    tokens = [c for c in actions.empty.call_args_list if c.kwargs.get("dtype") == decode_engine.torch.int64]
    assert len(tokens) == outcome.readback_ring.SLOTS
    assert len(counts) == (0 if width == 1 else outcome.readback_ring.SLOTS)
    assert all(c.args == (3, width) and c.kwargs["pin_memory"] for c in tokens)
    assert (outcome.readback_ring._count_buffer_factory is None) == (width == 1)
