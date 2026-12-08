"""Direct CPU tests for Stage 3 Wave 2 Slice 5 (round-owned DMA & quiesce).

Verifies:
1. K15 4-element MODULE_CONTRACT on async_dma_channel (state_lifetime == 'round').
2. RankSyncEngine has zero references to wait_pending_kv_append_tasks or
   KVCapacityEngine (RankSync <-> KV responsibility cycle eliminated).
3. DecodeRoundAsyncChannel owns pending DMA and exposes immutable snapshots.
4. quiesce_decode_for_cohort_shutdown drains appends + async load when all three
   non-blocking probes succeed, and requests self-exit without blocking when a
   probe misses the deadline.
"""

from __future__ import annotations

import ast
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker import async_dma_channel
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)
from batchgen.worker.rank_sync_engine import QuiesceContext
from tests.kv_capacity_source import method_node

ROOT = Path(__file__).resolve().parents[2]
ASYNC_DMA = ROOT / "batchgen" / "worker" / "async_dma_channel.py"
RANK_SYNC = ROOT / "batchgen" / "worker" / "rank_sync_engine.py"


def test_async_dma_channel_declares_k15_round_contract():
    contract = async_dma_channel.MODULE_CONTRACT
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] == "round"
    assert "DecodeRoundAsyncChannel._pending_kv_append_tasks" in contract["owned_mutable_state"]
    assert "DecodeRoundAsyncChannel._pending_async_load_task" in contract["owned_mutable_state"]
    assert "batchgen.worker.rank_sync_engine" in contract["allowed_collaborators"]


def test_rank_sync_engine_has_no_kv_drain_dependency():
    source = RANK_SYNC.read_text()
    assert "wait_pending_kv_append_tasks" not in source
    assert "KVCapacityEngine" not in source
    tree = ast.parse(source, filename=str(RANK_SYNC))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RankSyncEngine"
    )
    methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    assert "_quiesce_decode_for_cohort_shutdown" not in methods


def test_channel_retains_sources_and_exposes_read_only_snapshots():
    channel = DecodeRoundAsyncChannel()
    assert channel.record_kv_append("task", "source", None) == 1
    tasks = channel.pending_kv_append_tasks
    assert channel.record_kv_append(None, "scale") == 1
    assert channel.record_kv_append("next") == 2
    assert tasks == ("task",)
    assert channel.pending_kv_append_tasks == ("task", "next")
    assert channel.pending_kv_append_tensors == ("source", "scale")
    pointers = ["key", "value"]
    channel.hold_async_load_tensors(pointers)
    pointers.clear()
    assert channel.async_load_tensors == ("key", "value")
    channel.record_deferred_wait_errors(["first", "second"])
    for name in ("pending_kv_append_tasks", "pending_kv_append_tensors",
                 "async_load_tensors", "deferred_kv_append_wait_errors"):
        assert isinstance(getattr(channel, name), tuple)
        with pytest.raises(AttributeError):
            setattr(channel, name, ())
    channel.clear_pending_kv_appends()
    assert channel.pending_kv_append_tasks == channel.pending_kv_append_tensors == ()
    channel.reset_round()
    assert channel.async_load_tensors is None
    assert channel.take_deferred_wait_errors() == ("first", "second")
    assert channel.take_deferred_wait_errors() == ()
    channel.hold_async_load_tensors(object())
    channel.clear_async_load_tensors()
    assert channel.async_load_tensors is None


@pytest.mark.parametrize(("task", "tensors"), [("task", ()), (None, ("source",))])
def test_reset_refuses_undrained_work_without_mutating_the_channel(task, tensors):
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append(task, *tensors)
    channel.hold_async_load_tensors("load")
    channel.record_deferred_wait_errors(["error"])
    with pytest.raises(RuntimeError, match="undrained"):
        channel.reset_round()
    assert channel.pending_kv_append_tasks == ((task,) if task else ())
    assert channel.pending_kv_append_tensors == tensors
    assert channel.async_load_tensors == ("load",)
    assert channel.deferred_kv_append_wait_errors == ("error",)


@pytest.mark.parametrize("bundle", [None, ["key", "value"]])
def test_active_load_cannot_be_replaced_or_reset(bundle):
    channel = DecodeRoundAsyncChannel()
    task = object()
    channel.register_async_load(task, bundle)
    with pytest.raises(RuntimeError, match="previous async load is still active"):
        channel.register_async_load(object())
    with pytest.raises(RuntimeError, match="undrained async KV load"):
        channel.reset_round()
    if bundle is not None:
        with pytest.raises(RuntimeError, match="Cannot overwrite active async load tensors"):
            channel.hold_async_load_tensors([])
    assert channel.pending_async_load_task is task
    assert channel.async_load_tensors == (tuple(bundle) if bundle else None)
    channel.clear_async_load()
    assert not channel.has_pending_async_load()
    channel.reset_round()


def test_quiesce_requires_an_explicit_deferred_error_source():
    with pytest.raises(TypeError, match="take_deferred_wait_errors"):
        quiesce_decode_for_cohort_shutdown(
            None, None, wait_pending_kv_append_tasks=lambda **kw: None,
            disable_decode_watchdog=lambda: None,
        )


def test_quiesce_drains_on_ready_probes_and_self_exits_on_timeout():
    events = []

    class _FakeRankSync:
        def __init__(self, poll_results):
            self._results = list(poll_results)

        def record_quiesce_device_event(self, context):
            return SimpleNamespace(query=lambda: True)

        def pending_kv_appends_done(self, *, pending_tasks):
            return all(task.done() for task in pending_tasks)

        def poll_until(self, *, rank, ready, deadline):
            ready()
            return self._results.pop(0)

    append_task = SimpleNamespace(done=lambda: True)
    load_task = SimpleNamespace(
        done=lambda: True,
        wait=lambda: events.append("load_wait"),
    )
    ctx = QuiesceContext(
        rank=0,
        torch_device="cpu",
        pending_kv_append_tasks=[append_task],
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([True, True, True]),
        ctx,
        pending_async_task=load_task,
        wait_pending_kv_append_tasks=lambda **kw: events.append(("append_wait", kw)),
        disable_decode_watchdog=lambda: events.append("watchdog_off"),
        take_deferred_wait_errors=tuple,
    )
    assert outcome.self_exit_required is False
    assert events == [
        ("append_wait", {"defer_errors": True, "device_sync": False}),
        "load_wait",
        "watchdog_off",
    ]

    # When any probe times out, zero blocking waits run and self-exit is required.
    timeout_events = []
    outcome_timeout = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([False]),
        ctx,
        pending_async_task=SimpleNamespace(
            done=lambda: False,
            wait=lambda: timeout_events.append("must_not_wait"),
        ),
        wait_pending_kv_append_tasks=lambda **kw: timeout_events.append("must_not_wait"),
        disable_decode_watchdog=lambda: timeout_events.append("watchdog_off"),
        take_deferred_wait_errors=tuple,
    )
    assert outcome_timeout.self_exit_required is True
    assert timeout_events == ["watchdog_off"]


@pytest.mark.parametrize("failed_drain", ["append", "load"])
def test_quiesce_requests_self_exit_after_a_ready_drain_raises(failed_drain):
    events = []

    def drain(name):
        events.append(name)
        if name == failed_drain:
            raise KeyboardInterrupt(name)

    rank_sync = SimpleNamespace(
        record_quiesce_device_event=lambda ctx: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kwargs: True,
        poll_until=lambda **kwargs: kwargs["ready"](),
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        rank_sync, QuiesceContext(rank=0, torch_device="cpu", pending_kv_append_tasks=("task",)),
        pending_async_task=SimpleNamespace(done=lambda: True, wait=lambda: drain("load")),
        on_async_load_drained=lambda: events.append("load cleared"),
        wait_pending_kv_append_tasks=lambda **kwargs: drain("append"),
        disable_decode_watchdog=lambda: events.append("watchdog off"),
        take_deferred_wait_errors=tuple,
    )
    assert outcome.self_exit_required
    expected = ["append", "load"]
    if failed_drain == "append":
        expected.append("load cleared")
    assert events == [*expected, "watchdog off"]


def _engine_wait(channel, synchronize):
    # Exercise the production wait with a CPU stand-in for the CUDA device.
    node = method_node("_wait_pending_kv_append_tasks")
    ns = {"WaitOutcome": WaitOutcome,
          "torch": SimpleNamespace(cuda=SimpleNamespace(synchronize=synchronize))}
    exec(compile(ast.Module(body=[node], type_ignores=[]), node.name, "exec"), ns)
    ctx = SimpleNamespace(facts=SimpleNamespace(rank=0, device="cpu"))
    return lambda **kw: ns[node.name](None, ctx, async_dma=channel, **kw)


def test_engine_releases_append_sources_only_after_wait_and_device_sync():
    class Tensor:
        pass

    channel = DecodeRoundAsyncChannel()
    source = Tensor()
    ref = weakref.ref(source)
    events = []

    def observe(stage):
        assert ref() is not None
        events.append(stage)

    task = SimpleNamespace(wait=lambda: observe("wait"))
    channel.record_kv_append(task, source)
    del source
    wait = _engine_wait(channel, lambda device: observe("sync"))
    assert wait().num_tasks == 1
    assert events == ["wait", "sync"]
    assert ref() is None
    assert not channel.has_pending_kv_appends()


def test_shutdown_reports_an_error_deferred_by_the_real_append_drain(caplog):
    channel = DecodeRoundAsyncChannel()

    def fail():
        raise RuntimeError("DMA failed")

    task = SimpleNamespace(done=lambda: True, wait=fail)
    channel.record_kv_append(task, "source")
    rank_sync = SimpleNamespace(
        record_quiesce_device_event=lambda ctx: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kw: all(t.done() for t in kw["pending_tasks"]),
        poll_until=lambda **kw: kw["ready"](),
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        rank_sync, QuiesceContext(rank=0, torch_device="cpu",
                                  pending_kv_append_tasks=channel.pending_kv_append_tasks),
        wait_pending_kv_append_tasks=_engine_wait(channel, lambda _: pytest.fail("device sync")),
        disable_decode_watchdog=lambda: None,
        take_deferred_wait_errors=channel.take_deferred_wait_errors,
    )
    assert outcome.self_exit_required
    assert "DMA failed" in caplog.text
    assert channel.deferred_kv_append_wait_errors == ()
