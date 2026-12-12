import logging
from dataclasses import replace
from inspect import signature
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import finish_decode_round
from batchgen.worker.deferred_readback import DeferredTokenReadbackError
from tests.worker.test_decode_round_deps import make_deps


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
            decision_interval=4,
        ),
        pending_step=None,
        pending_async_task=actions.pending_async_task,
        step_counters=actions.step_counters,
        step_counters_interval_s=17.0,
        step_split=[0],
        fwd_ring=actions.fwd_ring,
        profile_capture=actions.profile_capture,
        probe=None,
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
        call.synchronize(finish_inputs["deps"].torch_device),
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
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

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
    from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel

    channel = DecodeRoundAsyncChannel()
    channel.register_async_load(actions.pending_async_task, "pointers")
    finish_inputs["deps"] = replace(finish_inputs["deps"], async_dma=channel)
    actions.pending_async_task.wait.side_effect = RuntimeError("load failed")
    with pytest.raises(RuntimeError, match="load failed"):
        finish_decode_round(**finish_inputs)
    assert channel.has_pending_async_load()
    assert channel.async_load_tensors == ("pointers",)
    actions.teardown_decode_model_state.assert_not_called()
