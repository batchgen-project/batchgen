import logging
from inspect import Parameter, signature
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import finish_decode_round
from batchgen.worker.deferred_readback import DeferredTokenReadbackError


@pytest.fixture
def actions(monkeypatch):
    actions = Mock()
    actions.perf_counter.return_value = 100.0
    monkeypatch.setattr(
        decode_engine, "time", SimpleNamespace(perf_counter=actions.perf_counter)
    )
    monkeypatch.setattr(decode_engine.torch.cuda, "synchronize", actions.synchronize)
    return actions


@pytest.fixture
def finish_inputs(actions):
    actions.fwd_ring.harvest.return_value = []
    actions.fwd_ring.take_summary.return_value = ""
    return dict(
        rank=1,
        pending_step=None,
        wait_pending_kv_append_tasks=actions.wait_pending_kv_append_tasks,
        pending_async_task=actions.pending_async_task,
        on_async_load_complete=actions.on_async_load_complete,
        torch_device=object(),
        step_counters=actions.step_counters,
        step_counters_interval_s=17.0,
        step_split=[0],
        fwd_ring=actions.fwd_ring,
        profile_capture=actions.profile_capture,
        probe=None,
        teardown_decode_model_state=actions.teardown_decode_model_state,
        cumulative_decode_boundaries=2,
        cumulative_decode_iterations=8,
        cumulative_forward_ms=40.0,
        cumulative_boundary_ms=12.0,
        cb_debug=True,
        disable_decode_watchdog=actions.disable_decode_watchdog,
    )


def test_decode_round_finish_direct_params_contract(finish_inputs):
    parameters = signature(finish_decode_round).parameters
    assert tuple(parameters) == (
        "rank",
        "pending_step",
        "wait_pending_kv_append_tasks",
        "pending_async_task",
        "on_async_load_complete",
        "torch_device",
        "step_counters",
        "step_counters_interval_s",
        "step_split",
        "fwd_ring",
        "profile_capture",
        "probe",
        "teardown_decode_model_state",
        "cumulative_decode_boundaries",
        "cumulative_decode_iterations",
        "cumulative_forward_ms",
        "cumulative_boundary_ms",
        "cb_debug",
        "disable_decode_watchdog",
        "deadline_check",
        "shutdown_probe",
    )
    assert all(
        parameter.kind is Parameter.KEYWORD_ONLY
        and parameter.default is (None if name in ("deadline_check", "shutdown_probe") else Parameter.empty)
        for name, parameter in parameters.items()
    )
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
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.pending_async_task.wait(),
        call.on_async_load_complete(),
        call.perf_counter(),
        call.step_counters.end_round(100.0),
        call.step_counters.maybe_emit(100.0, 17.0),
        call.teardown_decode_model_state(),
        call.disable_decode_watchdog(),
    ]
    assert caplog.messages == []


def test_round_finish_harvests_and_logs_probe_on_rank_zero(finish_inputs, actions, caplog):
    actions.fwd_ring.harvest.return_value = [("first", 1.25), ("last", 2.5)]
    actions.probe.report.return_value = "decode probe report"
    finish_inputs.update(
        rank=0, pending_async_task=None, probe=actions.probe, cb_debug=False,
    )

    with caplog.at_level(logging.INFO):
        finish_decode_round(**finish_inputs)

    assert actions.mock_calls == [
        call.wait_pending_kv_append_tasks(sync_distributed_errors=True),
        call.on_async_load_complete(),
        call.perf_counter(),
        call.step_counters.end_round(100.0),
        call.step_counters.maybe_emit(100.0, 17.0),
        call.fwd_ring.harvest(),
        call.probe.record("first", 1.25),
        call.probe.record("last", 2.5),
        call.probe.report(),
        call.teardown_decode_model_state(),
        call.disable_decode_watchdog(),
    ]
    assert caplog.messages == ["decode probe report"]


def test_round_finish_clears_pointer_only_load(finish_inputs, actions):
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

    channel = DecodeRoundAsyncChannel()
    channel.register_async_load(None, object())
    finish_inputs.update(
        pending_async_task=channel.pending_async_load_task,
        on_async_load_complete=channel.clear_async_load,
    )
    finish_decode_round(**finish_inputs)
    assert not channel.has_pending_async_load()
    actions.synchronize.assert_not_called()


def test_round_finish_retains_load_when_wait_fails(finish_inputs, actions):
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

    channel = DecodeRoundAsyncChannel()
    channel.register_async_load(actions.pending_async_task, "pointers")
    finish_inputs["on_async_load_complete"] = channel.clear_async_load
    actions.pending_async_task.wait.side_effect = RuntimeError("load failed")
    with pytest.raises(RuntimeError, match="load failed"):
        finish_decode_round(**finish_inputs)
    assert channel.has_pending_async_load()
    assert channel.async_load_tensors == ("pointers",)
    actions.teardown_decode_model_state.assert_not_called()


@pytest.mark.parametrize("phase", ["append", "load"])
@pytest.mark.parametrize("shutdown", [False, True])
def test_finish_round_bounds_waits_and_preserves_state(finish_inputs, actions, phase, shutdown):
    from batchgen.worker.admission.context import WaitOutcome

    deadline = Mock(side_effect=TimeoutError("deadline"))
    probe = Mock(return_value=shutdown)
    finish_inputs.update(deadline_check=deadline, shutdown_probe=probe)
    actions.pending_async_task.done.return_value = False

    def append_wait(**kw):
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
    from batchgen.worker.admission.context import WaitOutcome

    actions.wait_pending_kv_append_tasks.return_value = WaitOutcome(0)
    load = SimpleNamespace(wait=Mock())
    finish_inputs.update(pending_async_task=load, deadline_check=Mock())
    with pytest.raises(ValueError, match=r"requires task.done\(\)"):
        finish_decode_round(**finish_inputs)
    load.wait.assert_not_called()


def test_finish_round_ready_tasks_keep_normal_cleanup(finish_inputs, actions):
    from batchgen.worker.admission.context import WaitOutcome

    actions.wait_pending_kv_append_tasks.return_value = WaitOutcome(2)
    actions.pending_async_task.done.return_value = True
    deadline, probe = Mock(), Mock(return_value=False)
    finish_inputs.update(deadline_check=deadline, shutdown_probe=probe)
    finish_decode_round(**finish_inputs)
    actions.pending_async_task.wait.assert_called_once_with()
    actions.on_async_load_complete.assert_called_once_with()
    actions.teardown_decode_model_state.assert_called_once_with()
    actions.disable_decode_watchdog.assert_called_once_with()
    deadline.assert_not_called()
