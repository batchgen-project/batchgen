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


_ENGINE_SOURCE = Path(decode_engine.__file__).resolve()


def _run_decoupled_gpu_decode_ast():
    tree = ast.parse(_ENGINE_SOURCE.read_text(), filename=str(_ENGINE_SOURCE))
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
    )


def _worker_method_ast(name):
    tree = ast.parse(_WORKER_SOURCE.read_text(), filename=str(_WORKER_SOURCE))
    worker_cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    return next(
        node for node in worker_cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _compile_run_decoupled_gpu_decode(**overrides):
    fn_ast = _run_decoupled_gpu_decode_ast()
    mod = ast.Module(body=[fn_ast], type_ignores=[])
    ast.fix_missing_locations(mod)
    ns = {
        "functools": functools,
        "torch": decode_engine.torch,
        "Any": object,
        "List": list,
        "DecoupledDecodeContext": decode_engine.DecoupledDecodeContext,
        "DecoupledDecodeCallbacks": decode_engine.DecoupledDecodeCallbacks,
        "DecoupledDecodeOutcome": decode_engine.DecoupledDecodeOutcome,
        "prepare_decode_round": decode_engine.prepare_decode_round,
        "initialize_decode_round_observability": decode_engine.initialize_decode_round_observability,
    }
    ns.update(overrides)
    exec(compile(mod, str(_ENGINE_SOURCE), "exec"), ns)
    raw = ns["run_decoupled_gpu_decode"]

    class _LazyCtx:
        def __init__(self, worker):
            self._w = worker
            self._req = dict(decode_engine.DecoupledDecodeContext._REQUIRED_ATTRS)
            self._opt = {f: (a, d) for f, a, d in decode_engine.DecoupledDecodeContext._OPTIONAL_ATTRS}

        def __getattr__(self, name):
            if name in self._req:
                return getattr(self._w, self._req[name])
            if name in self._opt:
                attr, default = self._opt[name]
                return getattr(self._w, attr, default)
            raise AttributeError(name)

    class _LazyCbs:
        def __init__(self, worker):
            self._w = worker
            self._methods = dict(decode_engine.DecoupledDecodeCallbacks._METHOD_ATTRS)

        def on_round_obs_ready(self, sc):
            self._w._decode_tokens_unread = False
            self._w._step_counters = sc

        def __getattr__(self, name):
            if name in self._methods:
                return getattr(self._w, self._methods[name])
            raise AttributeError(name)

    def _adapter(worker, decode_uuids, batch, new_tokens, past_key_states=None, past_value_states=None, scale_dict=None, *, profile_capture):
        return raw(
            _LazyCtx(worker), _LazyCbs(worker), decode_uuids, batch, new_tokens,
            past_key_states=past_key_states, past_value_states=past_value_states,
            scale_dict=scale_dict, profile_capture=profile_capture,
        )

    return _adapter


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
    )
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY and parameter.default is Parameter.empty
        for parameter in parameters.values()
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
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cbs.on_round_obs_ready"
    ] == ["cbs.on_round_obs_ready(_obs_out.step_counters)"]
    publish_src = ast.unparse(_worker_method_ast("_publish_decode_round_obs"))
    assert "self._decode_tokens_unread = False" in publish_src
    assert "self._step_counters = step_counters" in publish_src

    outcome = initialize_decode_round_observability(**obs_inputs)
    assert isinstance(outcome, DecodeRoundObservabilityOutcome)
    with pytest.raises(FrozenInstanceError):
        outcome.local_iteration = 1

    assert (outcome.local_iteration, outcome.last_boundary, outcome.global_batch_size) == (0, 0, 4)
    assert outcome.force_host_boundary is True
    assert outcome.max_batch_size == 3
    assert outcome.page_table_verified_this_batch is True
    assert outcome.new_tokens_pinned is actions.empty.return_value
    assert outcome.new_tokens_ready is actions.event.return_value
    assert outcome.deferred_readback is True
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
