from __future__ import annotations

import ast
import gc
import json
import logging
import weakref
from dataclasses import replace
from functools import partial
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from batchgen.sequence import SequenceStatus
from batchgen.worker import (
    bounded_collective,
    decode_engine,
    kv_capacity_engine,
)
from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.bounded_collective import BoundedCollectiveShutdown
from batchgen.worker.decode_engine import (
    finalize_decode_wave_interval,
    finish_decode_round,
)
from batchgen.worker.deferred_readback import DeferredTokenReadbackError
from tests.worker.test_decode_round_deps import make_deps

_real_wait = decode_engine.wait_pending_kv_append_tasks


@pytest.fixture
def wave_inputs(monkeypatch):
    actions = Mock()
    actions.global_batch.has_queueing.return_value = True
    actions.global_batch.get_sequence.return_value.status = SequenceStatus.IN_DECODE
    actions.check_host_kv_watermark_trigger.return_value = True
    actions.poll_admissions.return_value = False
    monkeypatch.setattr(decode_engine.dist, "barrier", actions.barrier)
    return dict(
        rank=1, decode_uuids=["live"], decode_group_idx=0,
        global_batch=actions.global_batch, admission_queue=object(),
        enable_host_kv_eviction=False, multi_batch_diag=False,
        finish_decode_interval=actions.finish_decode_interval,
        poll_admissions=actions.poll_admissions,
        check_host_kv_watermark_trigger=actions.check_host_kv_watermark_trigger,
        kv_engine=actions, decode_ctx=object(), sync_sequence_metadata=actions.sync_sequence_metadata,
        disable_decode_watchdog=actions.disable_decode_watchdog,
    ), actions


def test_wave_finalizer_preserves_legacy_calls(wave_inputs):
    inputs, actions = wave_inputs
    outcome = finalize_decode_wave_interval(**inputs)
    assert outcome == decode_engine.DecodeWaveExitOutcome(break_for_prefill=True)
    actions.finish_decode_interval.assert_called_once_with()
    actions.barrier.assert_called_once_with()
    actions.poll_admissions.assert_called_once_with()
    actions.check_host_kv_watermark_trigger.assert_called_once_with()
    actions._put_sequences_on_hold.assert_called_once_with(
        inputs["decode_ctx"], ["live"], _sync_sequence_metadata=actions.sync_sequence_metadata,
    )
    assert actions.mock_calls[-1] == call.disable_decode_watchdog()


@pytest.mark.parametrize("hooks", ["deadline", "shutdown", "both"])
@pytest.mark.parametrize("device", [None, "cuda:3"])
def test_wave_finalizer_forwards_wait_hooks(wave_inputs, monkeypatch, hooks, device):
    inputs, actions = wave_inputs
    deadline = Mock() if hooks != "shutdown" else None
    shutdown = Mock(return_value=False) if hooks != "deadline" else None
    barrier = Mock(return_value=True)
    monkeypatch.setattr(decode_engine, "bounded_barrier", barrier)
    outcome = finalize_decode_wave_interval(
        **inputs, torch_device=device, deadline_check=deadline, shutdown_probe=shutdown,
    )
    assert outcome.break_for_prefill
    actions.barrier.assert_not_called()
    assert barrier.call_args.kwargs["device"] == (device or "cpu")
    assert barrier.call_args.kwargs["probe"]() is False
    actions.finish_decode_interval.assert_called_once_with(deadline_check=deadline, shutdown_probe=shutdown)
    actions.poll_admissions.assert_called_once_with(deadline_check=deadline, shutdown_probe=shutdown)
    actions.check_host_kv_watermark_trigger.assert_called_once_with(
        deadline_check=deadline, shutdown_probe=shutdown,
    )
    actions._put_sequences_on_hold.assert_called_once_with(
        inputs["decode_ctx"], ["live"], _sync_sequence_metadata=actions.sync_sequence_metadata,
        deadline_check=deadline, shutdown_probe=shutdown,
    )
    actions.disable_decode_watchdog.assert_called_once_with()


def test_wave_shutdown_during_finish_never_enters_barrier(wave_inputs, monkeypatch):
    inputs, actions = wave_inputs
    shutdown = Mock(return_value=False)
    actions.finish_decode_interval.side_effect = lambda **kw: setattr(shutdown, "return_value", True)
    bounded_barrier = Mock()
    monkeypatch.setattr(decode_engine, "bounded_barrier", bounded_barrier)
    deadline = Mock()
    with pytest.raises(BoundedCollectiveShutdown, match="cohort shutdown after finish_decode_interval"):
        finalize_decode_wave_interval(**inputs, deadline_check=deadline, shutdown_probe=shutdown)
    actions.barrier.assert_not_called()
    bounded_barrier.assert_not_called()
    actions.poll_admissions.assert_not_called()
    actions._put_sequences_on_hold.assert_not_called()
    deadline.assert_called_once_with("finalize decode wave interval")
    actions.disable_decode_watchdog.assert_called_once_with()


@pytest.mark.parametrize("shutdown", [False, True])
def test_wave_final_barrier_stalled_peer_is_bounded(wave_inputs, monkeypatch, shutdown):
    from batchgen.worker import bounded_collective as bounded

    inputs, actions = wave_inputs
    work = SimpleNamespace(is_completed=Mock(return_value=False), wait=Mock())
    actions.barrier.return_value = work
    monkeypatch.setattr(bounded.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(bounded.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(bounded.dist, "get_backend", lambda group: "gloo")

    def deadline(phase):
        assert phase == "finalize decode wave interval"
        if actions.barrier.called:
            raise TimeoutError("final barrier deadline")

    with pytest.raises(BoundedCollectiveShutdown if shutdown else TimeoutError,
                       match="decode wave finalize barrier" if shutdown else "final barrier deadline"):
        finalize_decode_wave_interval(
            **inputs, deadline_check=deadline,
            shutdown_probe=lambda: shutdown and actions.barrier.called,
        )
    actions.barrier.assert_called_once_with(group=None, async_op=True)
    work.wait.assert_not_called()
    actions.poll_admissions.assert_not_called()
    actions._put_sequences_on_hold.assert_not_called()
    actions.disable_decode_watchdog.assert_called_once_with()


@pytest.mark.parametrize("stage", [
    "finish_decode_interval", "poll_admissions", "check_host_kv_watermark_trigger", "_put_sequences_on_hold",
])
@pytest.mark.parametrize("error", [RuntimeError, BoundedCollectiveShutdown])
def test_wave_finalizer_disables_watchdog_on_callback_failure(wave_inputs, monkeypatch, stage, error):
    inputs, actions = wave_inputs
    monkeypatch.setattr(decode_engine, "bounded_barrier", Mock(return_value=True))
    getattr(actions, stage).side_effect = error("callback failure")
    with pytest.raises(error, match="callback failure"):
        finalize_decode_wave_interval(**inputs, deadline_check=Mock(), shutdown_probe=lambda: False)
    assert actions.mock_calls[-1] == call.disable_decode_watchdog()
    actions.disable_decode_watchdog.assert_called_once_with()


@pytest.fixture
def actions(monkeypatch):
    actions = Mock()
    actions.perf_counter.return_value = 100.0
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=actions.perf_counter)
    )
    monkeypatch.setattr(decode_engine.torch.cuda, "synchronize", actions.synchronize)
    monkeypatch.setattr(decode_engine, "wait_pending_kv_append_tasks", actions.wait_pending_kv_append_tasks)
    monkeypatch.setattr(decode_engine, "teardown_decode_model_state", actions.teardown_decode_model_state)
    return actions


@pytest.fixture
def finish_inputs(actions):
    actions.fwd_ring.harvest.return_value = []
    actions.fwd_ring.take_summary.return_value = ""
    return dict(
        deps=make_deps(
            async_dma=SimpleNamespace(clear_async_load_tensors=actions.on_async_load_complete),
            lifecycle=SimpleNamespace(disable_decode_watchdog=actions.disable_decode_watchdog),
            decode_state=SimpleNamespace(
                cumulative_decode_boundaries=2,
                cumulative_decode_iterations=8,
                cumulative_forward_ms=40.0,
                cumulative_boundary_ms=12.0,
            ),
            cb_debug=True,
        ),
        pending_step=None,
        pending_async_task=actions.pending_async_task,
        step_counters=actions.step_counters,
        step_counters_interval_s=17.0,
        step_split=[0],
        fwd_ring=actions.fwd_ring,
        profile_capture=actions.profile_capture,
        probe=None, deadline_check=None, shutdown_probe=None,
    )


def test_decode_round_finish_direct_params_contract(finish_inputs):
    assert tuple(signature(finish_decode_round).parameters) == tuple(finish_inputs)
    assert finish_decode_round(**finish_inputs) is None


def test_pending_step_raises_before_waiting_for_kv_append(finish_inputs, actions):
    finish_inputs["pending_step"] = SimpleNamespace(local_iteration=7)

    with pytest.raises(DeferredTokenReadbackError) as exc_info:
        finish_decode_round(**finish_inputs)

    assert str(exc_info.value) == (
        "Rank 1: decode loop exited with the sampled tokens of local step 7 still unread"
    )
    assert actions.mock_calls == []


def test_normal_round_finish_call_order_on_nonzero_rank(finish_inputs, actions, caplog):
    with caplog.at_level(logging.DEBUG):
        finish_decode_round(**finish_inputs)

    assert actions.mock_calls == [
        call.wait_pending_kv_append_tasks(finish_inputs["deps"], sync_distributed_errors=True),
        call.pending_async_task.wait(),
        call.on_async_load_complete(),
        call.perf_counter(),
        call.step_counters.end_round(100.0),
        call.step_counters.maybe_emit(100.0, 17.0),
        call.teardown_decode_model_state(finish_inputs["deps"]),
        call.disable_decode_watchdog(),
    ]
    assert caplog.messages == []


def test_round_finish_harvests_and_logs_probe_on_rank_zero(finish_inputs, actions, caplog):
    actions.fwd_ring.harvest.return_value = [("first", 1.25), ("last", 2.5)]
    actions.probe.report.return_value = "decode probe report"
    finish_inputs.update(
        deps=replace(finish_inputs["deps"], rank_ctx=SimpleNamespace(rank=0), cb_debug=False),
        pending_async_task=None, probe=actions.probe,
    )

    with caplog.at_level(logging.INFO):
        finish_decode_round(**finish_inputs)

    assert actions.mock_calls == [
        call.wait_pending_kv_append_tasks(finish_inputs["deps"], sync_distributed_errors=True),
        call.on_async_load_complete(),
        call.perf_counter(),
        call.step_counters.end_round(100.0),
        call.step_counters.maybe_emit(100.0, 17.0),
        call.fwd_ring.harvest(),
        call.probe.record("first", 1.25),
        call.probe.record("last", 2.5),
        call.probe.report(),
        call.teardown_decode_model_state(finish_inputs["deps"]),
        call.disable_decode_watchdog(),
    ]
    assert caplog.messages == ["decode probe report"]


def test_round_finish_clears_pointer_only_load(finish_inputs, actions):
    channel = DecodeRoundAsyncChannel()
    channel.register_async_load(None, object())
    finish_inputs.update(
        pending_async_task=channel.pending_async_load_task,
        deps=replace(finish_inputs["deps"], async_dma=channel),
    )
    finish_decode_round(**finish_inputs)
    assert not channel.has_pending_async_load()
    actions.synchronize.assert_not_called()


def test_round_finish_retains_load_when_wait_fails(finish_inputs, actions):
    channel = DecodeRoundAsyncChannel()
    channel.register_async_load(actions.pending_async_task, "pointers")
    finish_inputs["deps"] = replace(finish_inputs["deps"], async_dma=channel)
    actions.pending_async_task.wait.side_effect = RuntimeError("load failed")
    with pytest.raises(RuntimeError, match="load failed"):
        finish_decode_round(**finish_inputs)
    assert channel.has_pending_async_load()
    assert channel.async_load_tensors == ("pointers",)
    actions.teardown_decode_model_state.assert_not_called()


@pytest.mark.parametrize("phase", ["append", "load"])
@pytest.mark.parametrize("shutdown", [False, True])
def test_finish_round_bounds_waits_and_preserves_state(finish_inputs, actions, phase, shutdown):
    deadline = Mock(side_effect=TimeoutError("deadline"))
    probe = Mock(return_value=shutdown)
    finish_inputs.update(deadline_check=deadline, shutdown_probe=probe)
    actions.pending_async_task.done.return_value = False

    def append_wait(deps, **kw):
        assert deps is finish_inputs["deps"]
        assert kw == dict(sync_distributed_errors=True, defer_errors=True,
                          deadline_check=deadline, cohort_shutdown_probe=probe)
        if phase == "append":
            if kw["cohort_shutdown_probe"]():
                return WaitOutcome(0, aborted_for_shutdown=True)
            kw["deadline_check"]("append")
        return WaitOutcome(0)

    actions.wait_pending_kv_append_tasks.side_effect = append_wait
    if shutdown:
        finish_decode_round(**finish_inputs)
        deadline.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="deadline"):
            finish_decode_round(**finish_inputs)
    actions.pending_async_task.wait.assert_not_called()
    actions.on_async_load_complete.assert_not_called()
    actions.teardown_decode_model_state.assert_not_called()
    actions.disable_decode_watchdog.assert_not_called()


def test_finish_round_requires_nonblocking_load_probe(finish_inputs, actions):
    actions.wait_pending_kv_append_tasks.return_value = WaitOutcome(0)
    load = SimpleNamespace(wait=Mock())
    finish_inputs.update(pending_async_task=load, deadline_check=Mock())
    with pytest.raises(ValueError, match=r"requires task.done\(\)"):
        finish_decode_round(**finish_inputs)
    load.wait.assert_not_called()


def test_finish_round_ready_tasks_keep_normal_cleanup(finish_inputs, actions):
    actions.wait_pending_kv_append_tasks.return_value = WaitOutcome(2)
    actions.pending_async_task.done.return_value = True
    deadline, probe = Mock(), Mock(return_value=False)
    finish_inputs.update(deadline_check=deadline, shutdown_probe=probe)
    finish_decode_round(**finish_inputs)
    actions.pending_async_task.wait.assert_called_once_with()
    actions.on_async_load_complete.assert_called_once_with()
    actions.teardown_decode_model_state.assert_called_once_with(finish_inputs["deps"])
    actions.disable_decode_watchdog.assert_called_once_with()
    deadline.assert_not_called()


@pytest.fixture
def real_kv_wait(monkeypatch):
    # Import the CPU-safe production KV engine directly.
    # Only CUDA events and the distributed transport are replaced; tensors,
    # the DMA channel, the decode engine delegator and finish_decode_round are real.
    channel = DecodeRoundAsyncChannel()
    ctx = SimpleNamespace(facts=SimpleNamespace(rank=0, world_size=2, device="cuda:3"))
    event = SimpleNamespace(record=Mock(), query=Mock(return_value=True))
    cuda = SimpleNamespace(
        Event=Mock(return_value=event), current_stream=Mock(return_value=object()),
        synchronize=Mock(), is_available=lambda: False,
    )
    dist = SimpleNamespace(
        is_initialized=Mock(return_value=True), get_backend=Mock(return_value="gloo"),
        all_gather=Mock(side_effect=AssertionError("unexpected tensor gather")),
        all_gather_object=Mock(side_effect=AssertionError("unexpected object gather")),
    )
    tensor_api = SimpleNamespace(
        cuda=cuda, tensor=torch.tensor, empty=torch.empty, zeros=torch.zeros, empty_like=torch.empty_like,
        int64=torch.int64, uint8=torch.uint8,
    )
    sleep = Mock()
    from batchgen.worker import bounded_collective as bounded
    monkeypatch.setattr(bounded, "torch", tensor_api)
    monkeypatch.setattr(bounded, "dist", dist)
    monkeypatch.setattr(bounded, "time", SimpleNamespace(sleep=sleep))
    real_to = torch.Tensor.to
    transfers = []

    def to(tensor, device, **kwargs):
        transfers.append(str(device))
        return real_to(tensor, "cpu", **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", to)
    monkeypatch.setattr(kv_capacity_engine, "torch", tensor_api)
    monkeypatch.setattr(kv_capacity_engine, "dist", dist)
    monkeypatch.setattr(kv_capacity_engine, "time", SimpleNamespace(sleep=sleep))
    engine = kv_capacity_engine.KVCapacityEngine()
    engine_wait = engine._wait_pending_kv_append_tasks
    return SimpleNamespace(
        channel=channel, ctx=ctx, cuda=cuda, event=event, dist=dist, sleep=sleep,
        tensor_api=tensor_api, transfers=transfers, wait=partial(engine_wait, ctx, async_dma=channel),
        engine=engine,
    )


def _append_task(case, *, error=None):
    task = SimpleNamespace(done=Mock(return_value=True), wait=Mock(side_effect=error))
    case.channel.record_kv_append(task, "source")
    return task


@pytest.fixture
def interval_cleanup(real_kv_wait, wave_inputs, monkeypatch):
    """Run the real finalizer, worker cleanup methods, and KV wait bodies.

    Only native CUDA/distributed operations and unrelated release collaborators
    are doubles; neither cleanup method nor the stream drain is replaced.
    """
    case = real_kv_wait
    inputs, actions = wave_inputs
    case.cuda.is_available = lambda: True
    case.cuda.default_stream = Mock(return_value=SimpleNamespace(cuda_stream=2))
    case.cuda.current_stream.return_value = SimpleNamespace(cuda_stream=1)
    case.cuda.empty_cache = Mock()
    model = object()
    pm = SimpleNamespace(holds_instance=Mock(return_value=False), model=model,
                         release_class_level_buffers=Mock(), persistent_phase_instances=False)
    worker = SimpleNamespace(
        rank=0, torch_device="cuda:3", model=model, parallel_manager=pm,
        _persistent_phase_enabled=Mock(return_value=False), _unregister_fp8_weights=Mock(),
        _log_phase_memory_ledger=Mock(), _release_decode_graph_state=Mock(), _spec_runtime=None,
        _async_dma=case.channel, _kv_capacity_engine=case.engine,
        _decode_phase_context=lambda: case.ctx, _graph=Mock(),
        loaded_model_config=None, model_config=None,
        _phase_runtime=SimpleNamespace(phase_mem_switch_index=0, update_phase_state=Mock()),
        _prefill_engine=SimpleNamespace(bind_runtime=Mock()),
        _decode_readback_stream=SimpleNamespace(cuda_stream=3),
        _decode_state=SimpleNamespace(
            control_transport=SimpleNamespace(stream=SimpleNamespace(cuda_stream=4)),
            boundary_transport=SimpleNamespace(stream=SimpleNamespace(cuda_stream=5)),
        ),
        _step_control=SimpleNamespace(stream=SimpleNamespace(cuda_stream=4)),
    )
    worker._step_observability_engine = SimpleNamespace(_log_phase_memory_ledger=worker._log_phase_memory_ledger)
    source = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)
               and n.name in ("_finish_decode_wave_model_interval", "deep_free_model_memory")]
    namespace = dict(
        torch=case.tensor_api, PHASES=("prefill", "decode"), logging=logging,
        unregister_fp8_weights=worker._unregister_fp8_weights, release_decode_graph_state=worker._release_decode_graph_state,
        time=SimpleNamespace(perf_counter=lambda: 0.0), gc=SimpleNamespace(collect=Mock()),
    )
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), namespace)
    for node in methods:
        setattr(worker, node.name, namespace[node.name].__get__(worker))
    inputs.update(finish_decode_interval=worker._finish_decode_wave_model_interval, torch_device=worker.torch_device)
    barrier = Mock(return_value=True)
    monkeypatch.setattr(decode_engine, "bounded_barrier", barrier)
    return SimpleNamespace(case=case, inputs=inputs, actions=actions, worker=worker,
                           model=model, barrier=barrier)


@pytest.mark.parametrize("entry", ["finalizer", "interval", "deep_free"])
@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_real_interval_cleanup_checks_before_entry(interval_cleanup, entry, abort):
    test = interval_cleanup
    worker, case = test.worker, test.case
    deadline = Mock(side_effect=TimeoutError("entry deadline"))
    hooks = dict(deadline_check=deadline, shutdown_probe=lambda: abort == "shutdown")
    expected = {
        "finalizer": "cohort shutdown before decode wave interval cleanup",
        "interval": "cohort shutdown before decode interval cleanup",
        "deep_free": "cohort shutdown before deep_free_model_memory",
    }
    with pytest.raises(BoundedCollectiveShutdown if abort == "shutdown" else TimeoutError,
                       match=expected[entry] if abort == "shutdown" else "entry deadline"):
        if entry == "finalizer":
            finalize_decode_wave_interval(**test.inputs, **hooks)
        elif entry == "interval":
            worker._finish_decode_wave_model_interval(**hooks)
        else:
            worker.deep_free_model_memory(**hooks)
    assert worker.model is test.model
    assert worker.parallel_manager.model is test.model
    worker._unregister_fp8_weights.assert_not_called()
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    test.barrier.assert_not_called()
    if entry == "finalizer":
        # This marker is the first side effect inside deep_free_model_memory.
        worker._log_phase_memory_ledger.assert_not_called()
        test.actions.disable_decode_watchdog.assert_called_once_with()
    if abort == "shutdown":
        deadline.assert_not_called()


@pytest.mark.parametrize("stream_index", range(6))
@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_real_interval_cleanup_stream_abort_keeps_model(interval_cleanup, stream_index, abort):
    test = interval_cleanup
    worker, case = test.worker, test.case
    worker._step_control.stream = SimpleNamespace(cuda_stream=6)
    case.event.query.side_effect = lambda: case.event.record.call_count <= stream_index

    def stalled():
        return case.event.query.called and case.event.record.call_count == stream_index + 1

    def deadline(phase):
        if stalled() and abort == "deadline":
            assert phase == "deep_free_model_memory"
            raise TimeoutError("cleanup stream deadline")

    with pytest.raises(BoundedCollectiveShutdown if abort == "shutdown" else TimeoutError,
                       match="deep_free_model_memory stream drain" if abort == "shutdown"
                       else "cleanup stream deadline"):
        finalize_decode_wave_interval(**test.inputs, deadline_check=deadline,
                                      shutdown_probe=lambda: abort == "shutdown" and stalled())
    assert worker.model is test.model
    assert worker.parallel_manager.model is test.model
    assert case.event.record.call_count == stream_index + 1
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.cuda.empty_cache.assert_not_called()
    test.barrier.assert_not_called()
    test.actions.disable_decode_watchdog.assert_called_once_with()


@pytest.mark.parametrize("distinct_control", [False, True])
def test_real_interval_cleanup_drains_all_streams_before_free(interval_cleanup, distinct_control):
    test = interval_cleanup
    worker, case = test.worker, test.case
    if distinct_control:
        # No CUDA handle: deduplication must fall back to object identity.
        worker._step_control.stream = object()
    streams = [case.cuda.current_stream.return_value, case.cuda.default_stream.return_value,
               worker._decode_readback_stream, worker._decode_state.control_transport.stream,
               worker._decode_state.boundary_transport.stream]
    if distinct_control:
        streams.append(worker._step_control.stream)
    task = _append_task(case)
    task.wait.side_effect = lambda: case.cuda.Event.assert_not_called()
    phases = []

    def deadline(phase):
        phases.append(phase)
        assert worker.model is test.model or phase == "finalize decode wave interval"

    def query():
        assert worker.model is test.model
        assert not case.channel.has_pending_kv_appends()
        # Exercise the probe during every stream wait, not just at entry.
        return case.event.query.call_count % 2 == 0

    case.event.query.side_effect = query

    def release():
        assert case.event.record.call_args_list == [call(stream) for stream in streams]
        assert case.event.query.call_count == 2 * len(streams)

    worker.parallel_manager.release_class_level_buffers.side_effect = release
    finalize_decode_wave_interval(**test.inputs, deadline_check=deadline, shutdown_probe=lambda: False)
    task.done.assert_called_once_with()
    task.wait.assert_called_once_with()
    case.dist.all_gather.assert_not_called()
    assert phases.count("deep_free_model_memory") == 1 + 2 * len(streams)
    assert "decode interval cleanup" in phases
    assert "KV append drain" in phases
    assert worker.model is None and worker.parallel_manager.model is None
    worker._release_decode_graph_state.assert_called_once_with(graph=worker._graph)
    case.cuda.current_stream.assert_called_once_with(worker.torch_device)
    case.cuda.default_stream.assert_called_once_with(worker.torch_device)
    case.cuda.synchronize.assert_not_called()
    test.actions.disable_decode_watchdog.assert_called_once_with()


@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_deep_free_boundary_stream_abort_keeps_model(interval_cleanup, abort):
    test = interval_cleanup
    worker, case = test.worker, test.case
    boundary = worker._decode_state.boundary_transport.stream

    def query():
        assert worker.model is test.model
        return case.event.record.call_args != call(boundary)

    def stalled():
        return case.event.record.call_args == call(boundary) and case.event.query.called

    def deadline(phase):
        if stalled() and abort == "deadline":
            assert phase == "deep_free_model_memory"
            raise TimeoutError("boundary stream deadline")

    case.event.query.side_effect = query
    with pytest.raises(BoundedCollectiveShutdown if abort == "shutdown" else TimeoutError,
                       match="deep_free_model_memory stream drain" if abort == "shutdown"
                       else "boundary stream deadline"):
        worker.deep_free_model_memory(deadline_check=deadline,
                                      shutdown_probe=lambda: abort == "shutdown" and stalled())
    assert case.event.record.call_args == call(boundary)
    assert worker.model is test.model and worker.parallel_manager.model is test.model
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.cuda.empty_cache.assert_not_called()


@pytest.mark.parametrize("wait_source", ["errors", "outcome", "native"])
@pytest.mark.parametrize("hooks", ["deadline", "shutdown", "none"])
def test_deep_free_kv_errors_raise_before_model_release(interval_cleanup, wait_source, hooks):
    test = interval_cleanup
    worker, case = test.worker, test.case
    task = _append_task(case, error=RuntimeError("native copy failed"))
    kwargs = dict(deadline_check=Mock() if hooks == "deadline" else None,
                  shutdown_probe=(lambda: False) if hooks == "shutdown" else None)
    if wait_source != "native":
        # WaitOutcome names this field new_deferred_errors; also cover the
        # errors-bearing return shape specified by the teardown contract.
        outcome = (SimpleNamespace(num_tasks=1, errors=["RuntimeError: native copy failed"])
                   if wait_source == "errors" else
                   WaitOutcome(1, new_deferred_errors=("RuntimeError: native copy failed",)))
        worker._kv_capacity_engine._wait_pending_kv_append_tasks = Mock(return_value=outcome)
    with pytest.raises(RuntimeError, match="Rank 0: KV append/offload failed before deep_free_model_memory:") as exc:
        worker.deep_free_model_memory(**kwargs)
    assert "RuntimeError: native copy failed" in str(exc.value)
    if wait_source != "native":
        worker._kv_capacity_engine._wait_pending_kv_append_tasks.assert_called_once_with(
            case.ctx, async_dma=case.channel, sync_distributed_errors=False, defer_errors=True, device_sync=False,
            deadline_check=kwargs.get("deadline_check"), cohort_shutdown_probe=kwargs.get("shutdown_probe"),
        )
    else:
        task.wait.assert_called_once_with()
        assert case.channel._failed_offload_keepalives == ["source", task]
    assert worker.model is test.model and worker.parallel_manager.model is test.model
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.cuda.empty_cache.assert_not_called()
    case.dist.all_gather.assert_not_called()


@pytest.mark.parametrize("hooks", [False, True])
def test_deep_free_rejects_deferred_kv_error_after_queue_drained(interval_cleanup, hooks):
    test = interval_cleanup
    worker, case = test.worker, test.case
    task = _append_task(case, error=RuntimeError("previous copy failed"))
    # Exercise the real engine drain: the pending queue is cleared, while the
    # error and failed DMA keepalives remain owned by the async channel.
    outcome = case.wait(defer_errors=True, device_sync=False)
    assert outcome.new_deferred_errors == ("RuntimeError: previous copy failed",)
    assert case.channel.pending_kv_append_tasks == ()
    assert case.channel.deferred_kv_append_wait_errors == outcome.new_deferred_errors
    worker._kv_capacity_engine._wait_pending_kv_append_tasks = Mock(wraps=case.engine._wait_pending_kv_append_tasks)
    with pytest.raises(RuntimeError, match="KV append/offload failed before deep_free_model_memory") as exc:
        worker.deep_free_model_memory(
            deadline_check=Mock() if hooks else None,
            shutdown_probe=(lambda: False) if hooks else None,
        )
    assert "previous copy failed" in str(exc.value)
    worker._kv_capacity_engine._wait_pending_kv_append_tasks.assert_not_called()
    task.wait.assert_called_once_with()
    assert case.channel.failed_offload_keepalives == ("source", task)
    assert case.channel.deferred_kv_append_wait_errors == outcome.new_deferred_errors
    assert worker.model is test.model and worker.parallel_manager.model is test.model
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.cuda.empty_cache.assert_not_called()


@pytest.mark.parametrize("hooks", [False, True])
def test_deep_free_rejects_failed_offload_epochs_with_empty_queue(interval_cleanup, hooks):
    test = interval_cleanup
    worker, case = test.worker, test.case
    task = SimpleNamespace(done=lambda: True, exception=lambda timeout: RuntimeError("offload failed"))
    case.channel.record_offload_events(
        step_id=0, batch_key=(0, 1), row_epochs=(7, 2),
        primary_event=SimpleNamespace(query=lambda: True), tasks=(task,),
    )
    case.channel.poll_retired_offloads()
    assert case.channel.take_deferred_wait_errors()
    assert case.channel.failed_offload_epochs == frozenset((7, 2))
    assert case.channel.pending_kv_append_tasks == ()
    assert case.channel.deferred_kv_append_wait_errors == ()
    worker._kv_capacity_engine._wait_pending_kv_append_tasks = Mock(wraps=case.engine._wait_pending_kv_append_tasks)
    with pytest.raises(RuntimeError, match="offload failed before deep_free_model_memory") as exc:
        worker.deep_free_model_memory(
            deadline_check=Mock() if hooks else None,
            shutdown_probe=(lambda: False) if hooks else None,
        )
    assert str(exc.value) == (
        "Rank 0: offload failed before deep_free_model_memory (failed_epochs=[2, 7])"
    )
    worker._kv_capacity_engine._wait_pending_kv_append_tasks.assert_not_called()
    assert worker.model is test.model and worker.parallel_manager.model is test.model
    worker.parallel_manager.release_class_level_buffers.assert_not_called()
    worker._release_decode_graph_state.assert_not_called()
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.cuda.empty_cache.assert_not_called()


@pytest.mark.parametrize("abort", ["shutdown", "deadline"])
def test_real_interval_cleanup_pending_kv_abort_keeps_model(interval_cleanup, abort):
    test = interval_cleanup
    case = test.case
    task = _append_task(case)
    task.done.return_value = False

    def deadline(phase):
        if task.done.called and abort == "deadline":
            assert phase == "KV append drain"
            raise TimeoutError("KV cleanup deadline")

    with pytest.raises(BoundedCollectiveShutdown if abort == "shutdown" else TimeoutError,
                       match="deep_free_model_memory KV append drain" if abort == "shutdown"
                       else "KV cleanup deadline"):
        finalize_decode_wave_interval(**test.inputs, deadline_check=deadline,
                                      shutdown_probe=lambda: abort == "shutdown" and task.done.called)
    assert test.worker.model is test.model
    assert case.channel.pending_kv_append_tasks == (task,)
    assert case.channel.pending_kv_append_tensors == ("source",)
    task.wait.assert_not_called()
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    test.barrier.assert_not_called()
    test.actions.disable_decode_watchdog.assert_called_once_with()


def test_real_interval_cleanup_legacy_device_sync(interval_cleanup):
    test = interval_cleanup
    test.case.cuda.synchronize.side_effect = lambda device: (
        test.worker.model is test.model or pytest.fail("model freed before synchronize")
    )
    finalize_decode_wave_interval(**test.inputs, deadline_check=None, shutdown_probe=None)
    test.worker._unregister_fp8_weights.assert_called_once_with(
        model=test.model, loaded_model_config=None, model_config=None,
    )
    test.case.cuda.synchronize.assert_called_once_with(test.worker.torch_device)
    test.case.cuda.Event.assert_not_called()
    test.actions.barrier.assert_called_once_with()
    assert test.worker.model is None


@pytest.mark.parametrize("hooks", ["deadline", "shutdown"])
@pytest.mark.parametrize("cuda_available", [False, True])
def test_real_interval_cleanup_without_optional_streams(interval_cleanup, hooks, cuda_available):
    test = interval_cleanup
    worker, case = test.worker, test.case
    worker._decode_state.control_transport = None
    worker._decode_state.boundary_transport = None
    for attr in ("_async_dma", "_decode_readback_stream", "_step_control"):
        delattr(worker, attr)
    del case.cuda.default_stream
    case.cuda.is_available = lambda: cuda_available
    kwargs = dict(deadline_check=Mock()) if hooks == "deadline" else dict(shutdown_probe=lambda: False)
    finalize_decode_wave_interval(**test.inputs, **kwargs)
    assert worker.model is None
    if cuda_available:
        case.event.record.assert_called_once_with(case.cuda.current_stream.return_value)
    else:
        case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()


def test_real_interval_cleanup_deduplicates_current_default_and_side_streams(interval_cleanup):
    test = interval_cleanup
    worker, case = test.worker, test.case
    case.cuda.default_stream.return_value = SimpleNamespace(cuda_stream=1)
    worker._decode_readback_stream = worker._decode_state.control_transport.stream
    worker._decode_state.boundary_transport.stream = SimpleNamespace(cuda_stream=4)
    finalize_decode_wave_interval(**test.inputs, shutdown_probe=lambda: False)
    assert case.event.record.call_args_list == [call(case.cuda.current_stream.return_value),
                                               call(worker._decode_readback_stream)]
    assert worker.model is None
    case.cuda.synchronize.assert_not_called()


def test_real_interval_cleanup_shutdown_after_unregister_keeps_model(interval_cleanup):
    test = interval_cleanup
    shutdown = lambda: test.worker._unregister_fp8_weights.called
    with pytest.raises(BoundedCollectiveShutdown, match="cohort shutdown before deep_free_model_memory"):
        finalize_decode_wave_interval(**test.inputs, shutdown_probe=shutdown)
    assert test.worker.model is test.model
    test.case.cuda.Event.assert_not_called()
    test.case.cuda.synchronize.assert_not_called()
    test.worker.parallel_manager.release_class_level_buffers.assert_not_called()


@pytest.mark.parametrize("held", ["persistent", "decode"])
@pytest.mark.parametrize("with_hooks", [False, True])
def test_real_interval_cleanup_retains_held_model(interval_cleanup, held, with_hooks):
    test = interval_cleanup
    test.worker._persistent_phase_enabled.return_value = held == "persistent"
    test.worker.parallel_manager.holds_instance.return_value = held == "decode"
    hooks = dict(deadline_check=Mock(), shutdown_probe=lambda: False) if with_hooks else {}
    finalize_decode_wave_interval(**test.inputs, **hooks)
    assert test.worker.model is test.model
    test.worker._unregister_fp8_weights.assert_not_called()
    test.worker._log_phase_memory_ledger.assert_not_called()
    test.case.cuda.Event.assert_not_called()
    test.case.cuda.synchronize.assert_not_called()


def _error_exchange(case, payloads, *, stalled_phase=None, missing_phase=None, stream_ordered=False):
    """Publish on Work.wait (CPU) or the ordered CUDA event's completion."""
    encoded = [json.dumps(p).encode("utf-8") if p is not None else b"" for p in payloads]
    works = []

    def gather(out, local, *, async_op, group=None):
        assert async_op is True
        phase = len(works) + 1
        assert phase <= 2
        assert len(out) == len(payloads)
        expected_dtype = torch.int64 if phase == 1 else torch.uint8
        expected_size = 1 if phase == 1 else max(map(len, encoded))
        assert local.dtype == expected_dtype and local.shape == (expected_size,)
        assert all(t.dtype == expected_dtype and t.shape == local.shape for t in out)
        local_bytes = encoded[case.ctx.facts.rank]
        if phase == 1:
            assert local.tolist() == [len(local_bytes)]
        else:
            assert local.tolist() == list(local_bytes) + [0] * (expected_size - len(local_bytes))

        def complete():
            assert phase != stalled_phase, "wait on an unfinished collective"
            for result, data in zip(out, encoded):
                if phase == 1:
                    result.fill_(len(data))
                else:
                    result.zero_()
                    if data:
                        result[:len(data)].copy_(torch.tensor(list(data), dtype=torch.uint8))

        work = SimpleNamespace(
            is_completed=Mock(return_value=phase != stalled_phase),
            is_success=Mock(side_effect=NotImplementedError("WorkNCCL::isSuccess() is deprecated")),
            exception=Mock(side_effect=TypeError("Unable to convert std::exception_ptr")),
            wait=Mock(side_effect=complete),
        )
        if stream_ordered:
            work.block_current_stream = Mock()
            def wait_stream_ordered():
                assert phase != stalled_phase, "blocking NCCL wait"
                return True
            work.wait.side_effect = wait_stream_ordered

            def query():
                work.block_current_stream.assert_called_once_with()
                case.event.record.assert_called_with(case.cuda.current_stream.return_value)
                if phase == stalled_phase:
                    return False
                complete()
                return True

            case.event.query.side_effect = query
        works.append(work)
        return None if phase == missing_phase else work

    case.dist.all_gather.side_effect = gather
    return works


@pytest.mark.parametrize("done", ["missing", None, False])
@pytest.mark.parametrize("defer_errors", [False, True])
def test_real_kv_bounded_wait_requires_callable_done(real_kv_wait, done, defer_errors):
    case = real_kv_wait
    task = SimpleNamespace(wait=Mock(side_effect=AssertionError("unbounded task wait")))
    if done != "missing":
        task.done = done
    case.channel.record_kv_append(task, "source")
    case.channel.record_deferred_wait_errors(["prior failure"])
    with pytest.raises(ValueError, match=r"^bounded KV append wait requires task.done\(\)$"):
        case.wait(cohort_shutdown_probe=lambda: False, defer_errors=defer_errors)
    task.wait.assert_not_called()
    case.cuda.Event.assert_not_called()
    assert case.channel.pending_kv_append_tasks == (task,)
    assert case.channel.pending_kv_append_tensors == ("source",)
    assert case.channel.deferred_kv_append_wait_errors == ("prior failure",)


@pytest.fixture
def nccl_kv_wait(real_kv_wait, monkeypatch):
    case = real_kv_wait
    case.dist.get_backend.return_value = "nccl"
    monkeypatch.setenv("TORCH_NCCL_BLOCKING_WAIT", "1")

    return case


@pytest.mark.parametrize("with_errors", [False, True])
def test_nccl_kv_error_sync_orders_stream_without_work_wait(nccl_kv_wait, with_errors):
    case = nccl_kv_wait
    remote = {"rank": 1, "errors": ["DMA failed: 数据未写完"]} if with_errors else None
    works = _error_exchange(case, [None, remote], stream_ordered=True)
    probe = Mock(return_value=False)
    if with_errors:
        with pytest.raises(RuntimeError) as exc_info:
            case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe)
        assert str(exc_info.value) == f"KV append/offload failed on at least one rank: {[remote]}"
    else:
        assert case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe) == WaitOutcome(0)
    phases = 2 if with_errors else 1
    assert len(works) == phases
    assert case.event.query.call_count == 2 * phases
    assert case.event.record.call_count == 2 * phases
    assert case.cuda.current_stream.call_args_list == [call(case.ctx.facts.device)] * (2 * phases)
    for work in works:
        work.block_current_stream.assert_called_once_with()
        assert work.is_completed.called
        work.wait.assert_called_once_with()
        work.is_success.assert_not_called()
        work.exception.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.dist.all_gather_object.assert_not_called()
    assert case.channel.deferred_kv_append_wait_errors == ()


@pytest.mark.parametrize("phase", [1, 2])
@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("stream_ordered", [False, True])
def test_nccl_kv_stalled_error_sync_event_is_bounded(nccl_kv_wait, phase, shutdown, stream_ordered):
    case = nccl_kv_wait
    case.channel.record_deferred_wait_errors(["prior failure"])
    works = _error_exchange(
        case, [{"rank": 0, "errors": ["prior failure"]}, None],
        stream_ordered=stream_ordered, stalled_phase=phase if stream_ordered else None,
    )
    if not stream_ordered:
        case.event.query.side_effect = lambda: len(works) != phase
    deadline = Mock(side_effect=TimeoutError("NCCL event deadline"))

    def probe():
        if case.sleep.called:
            if shutdown:
                return True
            deadline()
        return False

    if shutdown:
        assert case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe) == WaitOutcome(
            0, ("prior failure",), aborted_for_shutdown=True,
        )
        deadline.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="NCCL event deadline"):
            case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe)
        deadline.assert_called_once_with()
    assert len(works) == phase
    # The abort fires after the first sleep, following the bounded spin.
    spins = signature(bounded_collective.poll_dist_work_bounded).parameters["spin_iters"].default
    assert case.event.query.call_count == 2 * phase + spins + 1
    for idx, work in enumerate(works, start=1):
        if stream_ordered:
            work.block_current_stream.assert_called_once_with()
            assert work.is_completed.called
            if idx == phase:
                work.wait.assert_not_called()
            else:
                work.wait.assert_called_once_with()
            work.is_success.assert_not_called()
            work.exception.assert_not_called()
        else:
            assert work.is_completed.called
            work.wait.assert_called_once_with()
    case.sleep.assert_called_once_with(0.0005)
    case.cuda.synchronize.assert_not_called()
    case.dist.all_gather_object.assert_not_called()
    assert case.channel.deferred_kv_append_wait_errors == ("prior failure",)


@pytest.mark.parametrize("phase", [1, 2])
def test_nccl_kv_error_sync_requires_work_handle(nccl_kv_wait, phase):
    case = nccl_kv_wait
    case.channel.record_deferred_wait_errors(["prior failure"])
    works = _error_exchange(
        case, [{"rank": 0, "errors": ["prior failure"]}, None],
        missing_phase=phase, stream_ordered=True,
    )
    with pytest.raises(RuntimeError, match="^async collective returned no Work handle$"):
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    assert len(works) == phase
    works[-1].block_current_stream.assert_not_called()
    works[-1].wait.assert_not_called()
    assert case.event.query.call_count == 2 * phase - 1
    assert case.channel.deferred_kv_append_wait_errors == ("prior failure",)


@pytest.mark.parametrize("defer_errors", [False, True])
@pytest.mark.parametrize("shutdown", [False, True])
def test_real_kv_device_poll_preserves_keepalives(real_kv_wait, defer_errors, shutdown):
    case = real_kv_wait
    task = _append_task(case)
    case.event.query.return_value = False
    deadline = Mock(side_effect=TimeoutError("device deadline"))

    def probe():
        if case.sleep.called:
            if shutdown:
                return True
            deadline()
        return False

    if shutdown:
        assert case.wait(defer_errors=defer_errors, cohort_shutdown_probe=probe) == WaitOutcome(
            1, aborted_for_shutdown=True,
        )
        deadline.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="device deadline"):
            case.wait(defer_errors=defer_errors, cohort_shutdown_probe=probe)
    task.wait.assert_called_once_with()
    case.cuda.current_stream.assert_called_once_with(case.ctx.facts.device)
    case.event.record.assert_called_once_with(case.cuda.current_stream.return_value)
    case.cuda.synchronize.assert_not_called()
    case.sleep.assert_called_once_with(0.0005)
    assert case.channel.pending_kv_append_tasks == (task,)
    assert case.channel.pending_kv_append_tensors == ("source",)
    assert case.channel.deferred_kv_append_wait_errors == ()


@pytest.mark.parametrize("defer_errors", [False, True])
@pytest.mark.parametrize("stage", ["task", "before_sync", "device"])
def test_real_kv_probe_exception_propagates(real_kv_wait, defer_errors, stage):
    case = real_kv_wait
    task = _append_task(case)
    task.done.return_value = stage != "task"
    case.event.query.return_value = False
    failure = ValueError("probe itself failed")

    def probe():
        if ((stage == "task" and task.done.called)
                or (stage == "before_sync" and task.wait.called)
                or (stage == "device" and case.event.query.called)):
            raise failure
        return False

    with pytest.raises(ValueError) as exc_info:
        case.wait(defer_errors=defer_errors, cohort_shutdown_probe=probe)
    assert exc_info.value is failure
    assert case.channel.pending_kv_append_tasks == (task,)
    assert case.channel.pending_kv_append_tensors == ("source",)
    assert case.channel.deferred_kv_append_wait_errors == ()
    case.cuda.synchronize.assert_not_called()


@pytest.mark.parametrize("defer_errors", [False, True])
@pytest.mark.parametrize("stage", ["task", "before_sync"])
def test_real_kv_shutdown_before_device_sync_preserves_channel(real_kv_wait, defer_errors, stage):
    case = real_kv_wait
    task = _append_task(case)
    task.done.return_value = stage != "task"

    def probe():
        return task.done.called if stage == "task" else task.wait.called

    assert case.wait(defer_errors=defer_errors, cohort_shutdown_probe=probe) == WaitOutcome(
        int(stage == "before_sync"), aborted_for_shutdown=True,
    )
    assert case.channel.pending_kv_append_tasks == (task,)
    assert case.channel.pending_kv_append_tensors == ("source",)
    case.cuda.Event.assert_not_called()
    case.cuda.synchronize.assert_not_called()


@pytest.mark.parametrize("defer_errors", [False, True])
@pytest.mark.parametrize("num_tasks", [0, 1])
@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("phase", [1, 2])
def test_real_kv_error_sync_is_bounded(real_kv_wait, defer_errors, num_tasks, shutdown, phase):
    case = real_kv_wait
    errors = ["prior failure"]
    case.channel.record_deferred_wait_errors(errors)
    if num_tasks:
        _append_task(case, error=RuntimeError("append failed"))
        errors.append("RuntimeError: append failed")
    works = _error_exchange(case, [{"rank": 0, "errors": errors}, None], stalled_phase=phase)
    deadline = Mock(side_effect=TimeoutError("error sync deadline"))

    def probe():
        if case.sleep.called:
            if shutdown:
                return True
            deadline()
        return False

    if shutdown:
        outcome = case.wait(sync_distributed_errors=True, defer_errors=defer_errors,
                            cohort_shutdown_probe=probe)
        assert outcome == WaitOutcome(num_tasks, tuple(errors), aborted_for_shutdown=True)
        deadline.assert_not_called()
    else:
        with pytest.raises(TimeoutError, match="error sync deadline"):
            case.wait(sync_distributed_errors=True, defer_errors=defer_errors,
                      cohort_shutdown_probe=probe)
    assert case.channel.deferred_kv_append_wait_errors == tuple(errors)
    assert len(works) == phase
    works[-1].wait.assert_not_called()
    case.dist.all_gather_object.assert_not_called()
    case.sleep.assert_called_once_with(0.0005)


@pytest.mark.parametrize("phase", [1, 2])
def test_real_kv_error_sync_requires_work_handle(real_kv_wait, phase):
    case = real_kv_wait
    case.channel.record_deferred_wait_errors(["append failed"])
    _error_exchange(case, [{"rank": 0, "errors": ["append failed"]}, None], missing_phase=phase)
    with pytest.raises(RuntimeError, match="^async collective returned no Work handle$"):
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    assert case.channel.deferred_kv_append_wait_errors == ("append failed",)


@pytest.mark.parametrize("num_tasks", [0, 1])
def test_real_kv_zero_errors_needs_only_length_gather(real_kv_wait, num_tasks):
    case = real_kv_wait
    if num_tasks:
        task = _append_task(case)
    works = _error_exchange(case, [None, None])
    assert case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False) == WaitOutcome(num_tasks)
    assert len(works) == 1
    works[0].wait.assert_called_once_with()
    case.dist.all_gather_object.assert_not_called()
    case.cuda.synchronize.assert_not_called()
    case.sleep.assert_not_called()
    assert not case.channel.has_pending_kv_appends()
    assert case.channel.deferred_kv_append_wait_errors == ()
    if num_tasks:
        task.wait.assert_called_once_with()


@pytest.mark.parametrize("local_failure", [False, True])
def test_real_kv_remote_error_uses_two_phase_json(real_kv_wait, local_failure):
    case = real_kv_wait
    local = None
    if local_failure:
        _append_task(case, error=ValueError("local failure"))
        local = {"rank": 0, "errors": ["ValueError: local failure"]}
    remote = {"rank": 1, "errors": ["RuntimeError: rank 1 DMA failed: 数据未写完"]}
    works = _error_exchange(case, [local, remote])
    with pytest.raises(RuntimeError) as exc_info:
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    expected = [local, remote] if local_failure else [remote]
    assert str(exc_info.value) == f"KV append/offload failed on at least one rank: {expected}"
    assert len(works) == 2
    for work in works:
        work.wait.assert_called_once_with()
    case.dist.all_gather_object.assert_not_called()
    assert case.channel.deferred_kv_append_wait_errors == ()


@pytest.mark.parametrize("initialized,backend,device", [
    (False, "nccl", "cpu"), (True, "gloo", "cpu"), (True, "nccl", "cuda:3"),
])
def test_real_kv_error_sync_uses_backend_device(real_kv_wait, initialized, backend, device):
    case = real_kv_wait
    case.dist.is_initialized.return_value = initialized
    case.dist.get_backend.return_value = backend
    case.channel.record_deferred_wait_errors(["local failure"])
    _error_exchange(case, [{"rank": 0, "errors": ["local failure"]}, None])
    with pytest.raises(RuntimeError, match="local failure"):
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    assert case.transfers and set(case.transfers) == {device}
    if not initialized:
        case.dist.get_backend.assert_not_called()


def test_real_kv_error_report_limits_failing_ranks(real_kv_wait):
    case = real_kv_wait
    case.ctx.facts.world_size = 10
    errors = [{"rank": rank, "errors": [f"failure {rank}"]} for rank in range(10)]
    case.channel.record_deferred_wait_errors(errors[0]["errors"])
    _error_exchange(case, errors)
    with pytest.raises(RuntimeError) as exc_info:
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    assert str(exc_info.value) == f"KV append/offload failed on at least one rank: {errors[:8]}"


@pytest.mark.parametrize("world_size", [0, 1])
@pytest.mark.parametrize("with_errors", [False, True])
def test_real_kv_single_rank_consumes_errors_without_collective(real_kv_wait, world_size, with_errors):
    case = real_kv_wait
    case.ctx.facts.world_size = world_size
    errors = tuple(f"failure {i}" for i in range(6))
    if with_errors:
        case.channel.record_deferred_wait_errors(errors)
        with pytest.raises(RuntimeError) as exc_info:
            case.wait(sync_distributed_errors=True, defer_errors=True, cohort_shutdown_probe=lambda: False)
        assert str(exc_info.value) == f"Rank 0: KV append/offload failed: {errors[:4]}"
    else:
        assert case.wait(sync_distributed_errors=True, defer_errors=True,
                         cohort_shutdown_probe=lambda: False) == WaitOutcome(0)
    case.dist.all_gather.assert_not_called()
    case.dist.all_gather_object.assert_not_called()
    assert case.channel.deferred_kv_append_wait_errors == ()


@pytest.mark.parametrize("operation", ["Event", "current_stream", "record", "query"])
@pytest.mark.parametrize("defer_errors", [False, True])
def test_real_kv_device_errors_keep_error_reporting(real_kv_wait, operation, defer_errors):
    case = real_kv_wait
    _append_task(case)
    target = getattr(case.cuda if operation in ("Event", "current_stream") else case.event, operation)
    target.side_effect = RuntimeError("CUDA failed")
    with pytest.raises(RuntimeError, match="^CUDA failed$"):
        case.wait(defer_errors=defer_errors, cohort_shutdown_probe=lambda: False)
    # Event failure is not evidence of completion: keep sources for quiesce.
    assert case.channel.has_pending_kv_appends()
    assert case.channel.pending_kv_append_tensors == ("source",)


def test_real_kv_unbounded_caller_preserves_blocking_sync(real_kv_wait):
    case = real_kv_wait
    task = _append_task(case)
    case.dist.all_gather_object.side_effect = lambda out, payload: None
    assert case.wait(sync_distributed_errors=True) == WaitOutcome(1)
    task.done.assert_not_called()
    task.wait.assert_called_once_with()
    case.cuda.synchronize.assert_called_once_with(case.ctx.facts.device)
    case.cuda.Event.assert_not_called()
    case.dist.all_gather_object.assert_called_once_with([None, None], None)
    case.dist.all_gather.assert_not_called()


@pytest.mark.parametrize("phase,num_tasks", [("task", 1), ("device", 1), ("gather", 0), ("gather", 1)])
@pytest.mark.parametrize("shutdown", [False, True])
def test_finish_round_reaches_real_bounded_kv_wait(
    real_kv_wait, finish_inputs, actions, phase, num_tasks, shutdown, monkeypatch,
):
    monkeypatch.setattr(decode_engine, "wait_pending_kv_append_tasks", _real_wait)
    case = real_kv_wait
    if num_tasks:
        task = _append_task(case)
        task.done.return_value = phase != "task"
    if phase == "device":
        case.event.query.return_value = False
    if phase == "gather":
        _error_exchange(case, [None, None], stalled_phase=1)

    def deadline(where):
        assert where == "KV append drain"
        if case.sleep.called:
            raise TimeoutError("finish deadline")

    finish_inputs.update(
        deps=replace(finish_inputs["deps"], kv_engine=case.engine, async_dma=case.channel, phase_ctx=case.ctx),
        deadline_check=deadline, shutdown_probe=lambda: shutdown and case.sleep.called,
    )
    if shutdown:
        assert finish_decode_round(**finish_inputs) is None
    else:
        with pytest.raises(TimeoutError, match="finish deadline"):
            finish_decode_round(**finish_inputs)
    actions.pending_async_task.wait.assert_not_called()
    actions.on_async_load_complete.assert_not_called()
    actions.teardown_decode_model_state.assert_not_called()
    actions.disable_decode_watchdog.assert_not_called()
    if phase != "gather":
        assert case.channel.pending_kv_append_tasks == (task,)
        assert case.channel.pending_kv_append_tensors == ("source",)


@pytest.mark.parametrize("shutdown", [False, True])
@pytest.mark.parametrize("local_failure", [False, True])
def test_nccl_stalled_stream_before_error_staging(nccl_kv_wait, shutdown, local_failure):
    case = nccl_kv_wait
    task = _append_task(case, error=RuntimeError("append failed")) if local_failure else None
    case.event.query.return_value = False
    def probe():
        if case.event.query.called:
            if shutdown:
                return True
            raise TimeoutError("pre-staging deadline")
        return False
    if shutdown:
        outcome = case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe)
        assert outcome.aborted_for_shutdown
    else:
        with pytest.raises(TimeoutError, match="pre-staging deadline"):
            case.wait(sync_distributed_errors=True, cohort_shutdown_probe=probe)
    case.dist.all_gather.assert_not_called()
    assert case.transfers == []
    if task is not None:
        assert case.channel.pending_kv_append_tasks == (task,)
        assert case.channel.pending_kv_append_tensors == ("source",)


@pytest.mark.parametrize("with_probe", [False, True])
@pytest.mark.parametrize("defer_errors", [False, True])
def test_failed_append_drains_stream_and_retains_keepalives(real_kv_wait, with_probe, defer_errors):
    case = real_kv_wait

    class Tensor:
        pass

    source = Tensor()
    ref = weakref.ref(source)
    task = SimpleNamespace(done=Mock(return_value=True), wait=Mock(side_effect=RuntimeError("append failed")))
    case.channel.record_kv_append(task, source)
    del source

    def ready():
        # Exercise lifetime at both ends of the wait without a full GC on
        # every poll in the busy-spin interval.
        if case.event.query.call_count <= 1 or case.sleep.called:
            gc.collect()
        assert ref() is not None
        assert case.channel.pending_kv_append_tasks == (task,)
        assert case.channel.pending_kv_append_tensors == (ref(),)
        return case.sleep.called

    case.event.query.side_effect = ready
    case.cuda.synchronize.side_effect = lambda device: ready()
    kwargs = dict(device_sync=True, defer_errors=defer_errors,
                  cohort_shutdown_probe=(lambda: False) if with_probe else None)
    if defer_errors:
        assert case.wait(**kwargs) == WaitOutcome(1, ("RuntimeError: append failed",))
    else:
        with pytest.raises(RuntimeError, match="append failed"):
            case.wait(**kwargs)
    task.wait.assert_called_once_with()
    if with_probe:
        spins = signature(bounded_collective.drain_cuda_stream_bounded).parameters["spin_iters"].default
        assert case.event.query.call_count == spins + 2
        case.event.record.assert_called_once_with(case.cuda.current_stream.return_value)
        case.cuda.current_stream.assert_called_once_with(case.ctx.facts.device)
        case.sleep.assert_called_once_with(0.0005)
        case.cuda.synchronize.assert_not_called()
    else:
        case.cuda.synchronize.assert_called_once_with(case.ctx.facts.device)
        case.cuda.Event.assert_not_called()
        task.done.assert_not_called()
    gc.collect()
    assert ref() is not None
    assert case.channel.failed_offload_keepalives == (ref(), task)
    assert not case.channel.has_pending_kv_appends()
    case.channel.take_deferred_wait_errors()
    assert case.channel.needs_shutdown_quiesce()
    with pytest.raises(RuntimeError, match="failed offload keepalives"):
        case.channel.reset_round()


def test_device_sync_error_retains_successful_append_sources(real_kv_wait):
    case = real_kv_wait

    class Tensor:
        pass

    source = Tensor()
    ref = weakref.ref(source)
    task = SimpleNamespace(wait=Mock())
    case.channel.record_kv_append(task, source)
    del source
    case.cuda.synchronize.side_effect = RuntimeError("stream drain failed")
    assert case.wait(defer_errors=True) == WaitOutcome(1, ("RuntimeError: stream drain failed",))
    case.cuda.synchronize.assert_called_once_with(case.ctx.facts.device)
    gc.collect()
    assert ref() is not None
    assert case.channel.failed_offload_keepalives == (ref(), task)
    assert not case.channel.has_pending_kv_appends()


@pytest.mark.parametrize("ready", [False, True])
def test_kv_nccl_work_exception_surfaces_during_event(nccl_kv_wait, ready):
    case = nccl_kv_wait
    work = SimpleNamespace(
        block_current_stream=Mock(),
        is_completed=Mock(return_value=True),
        is_success=Mock(side_effect=NotImplementedError("WorkNCCL::isSuccess() is deprecated")),
        exception=Mock(side_effect=TypeError("Unable to convert std::exception_ptr")),
        wait=Mock(side_effect=RuntimeError("NCCL failed")),
    )
    case.dist.all_gather.side_effect = lambda *args, **kwargs: work
    case.event.query.side_effect = lambda: ready if case.dist.all_gather.called else True
    with pytest.raises(RuntimeError, match="^NCCL failed$"):
        case.wait(sync_distributed_errors=True, cohort_shutdown_probe=lambda: False)
    work.wait.assert_called_once_with()
    work.is_success.assert_not_called()
    work.exception.assert_not_called()
    case.sleep.assert_not_called()
