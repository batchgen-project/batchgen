"""Direct CPU tests for round-owned DMA and quiesce.

Verifies:
1. Four-element MODULE_CONTRACT on async_dma_channel (state_lifetime == 'round').
2. RankSyncEngine has zero references to wait_pending_kv_append_tasks or
   KVCapacityEngine (RankSync <-> KV responsibility cycle eliminated).
3. DecodeRoundAsyncChannel owns pending DMA and exposes immutable snapshots.
4. quiesce_decode_for_cohort_shutdown drains appends + async load when all three
   non-blocking probes succeed, and requests self-exit without blocking when a
   probe misses the deadline.
"""

from __future__ import annotations

import ast
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker import async_dma_channel, kv_capacity_engine
from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)

ROOT = Path(__file__).resolve().parents[2]
ASYNC_DMA = ROOT / "batchgen" / "worker" / "async_dma_channel.py"
RANK_SYNC = ROOT / "batchgen" / "worker" / "rank_sync_engine.py"


def test_async_dma_channel_declares_round_contract():
    contract = async_dma_channel.MODULE_CONTRACT
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] == "round"
    assert "DecodeRoundAsyncChannel._pending_kv_append_tasks" in contract["owned_mutable_state"]
    assert "DecodeRoundAsyncChannel._pending_async_load_task" in contract["owned_mutable_state"]
    assert "batchgen.worker.quiesce_types" in contract["allowed_collaborators"]
    assert "batchgen.worker.rank_sync_engine" not in contract["allowed_collaborators"]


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
    with pytest.raises(RuntimeError, match="deferred KV append errors"):
        channel.reset_round()
    assert channel.take_deferred_wait_errors() == ("first", "second")
    channel.reset_round()
    assert channel.async_load_tensors is None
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
            None, rank=0, torch_device="cpu",
            wait_pending_kv_append_tasks=lambda **kw: None,
            disable_decode_watchdog=lambda: None,
        )


def test_quiesce_drains_on_ready_probes_and_self_exits_on_timeout():
    events = []

    class _FakeRankSync:
        def __init__(self, poll_results):
            self._results = list(poll_results)

        def record_quiesce_device_event(self, *, torch_device):
            return SimpleNamespace(query=lambda: True)

        def pending_kv_appends_done(self, *, pending_tasks):
            return all(task.done() for task in pending_tasks)

        def poll_until(self, *, rank, ready, deadline):
            ready()
            return self._results.pop(0)

    channel = DecodeRoundAsyncChannel()
    context = object()

    def wait(ctx, *, async_dma, **kw):
        assert ctx is context
        assert async_dma is channel
        events.append(("append_wait", kw))

    engine = SimpleNamespace(_wait_pending_kv_append_tasks=wait)
    append_task = SimpleNamespace(done=lambda: True)
    load_task = SimpleNamespace(
        done=lambda: True,
        wait=lambda: events.append("load_wait"),
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([True, True, True]),
        rank=0,
        torch_device="cpu",
        pending_kv_append_tasks=[append_task],
        pending_async_task=load_task,
        kv_engine=engine, decode_ctx=context, async_dma=channel,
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
    events.clear()
    timeout_events = []
    outcome_timeout = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([False]),
        rank=0,
        torch_device="cpu",
        pending_kv_append_tasks=[append_task],
        pending_async_task=SimpleNamespace(
            done=lambda: False,
            wait=lambda: timeout_events.append("must_not_wait"),
        ),
        kv_engine=engine, decode_ctx=context, async_dma=channel,
        disable_decode_watchdog=lambda: timeout_events.append("watchdog_off"),
        take_deferred_wait_errors=tuple,
    )
    assert events == []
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
        record_quiesce_device_event=lambda **kw: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kwargs: True,
        poll_until=lambda **kwargs: kwargs["ready"](),
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        rank_sync, rank=0, torch_device="cpu", pending_kv_append_tasks=("task",),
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


def _engine_wait(channel, synchronize, sleep=None, dist=None, world_size=1):
    # Exercise the production wait with a CPU stand-in for the CUDA device.
    ctx = SimpleNamespace(facts=SimpleNamespace(rank=0, device="cpu", world_size=world_size))
    engine = kv_capacity_engine.KVCapacityEngine()

    def wait(**kw):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(kv_capacity_engine, "drain_cuda_stream_bounded",
                          lambda device, *, probe: not probe() and synchronize(device) is None)
            patch.setattr(kv_capacity_engine, "torch", SimpleNamespace(
                cuda=SimpleNamespace(synchronize=synchronize),
            ))
            patch.setattr(kv_capacity_engine, "time", SimpleNamespace(
                sleep=sleep or (lambda _: pytest.fail("unexpected sleep")),
            ))
            if dist is not None:
                patch.setattr(kv_capacity_engine, "dist", dist)
            return engine._wait_pending_kv_append_tasks(ctx, async_dma=channel, **kw)

    return wait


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
        record_quiesce_device_event=lambda **kw: SimpleNamespace(query=lambda: True),
        pending_kv_appends_done=lambda **kw: all(t.done() for t in kw["pending_tasks"]),
        poll_until=lambda **kw: kw["ready"](),
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        rank_sync, rank=0, torch_device="cpu",
        pending_kv_append_tasks=channel.pending_kv_append_tasks,
        wait_pending_kv_append_tasks=_engine_wait(channel, lambda _: pytest.fail("device sync")),
        disable_decode_watchdog=lambda: None,
        take_deferred_wait_errors=channel.take_deferred_wait_errors,
    )
    assert outcome.self_exit_required
    assert any("DMA failed" in line for line in outcome.diagnostics)
    assert channel.deferred_kv_append_wait_errors == ()


def test_quiesce_predicate_includes_deferred_errors_without_pending_tasks():
    channel = DecodeRoundAsyncChannel()
    assert not channel.needs_shutdown_quiesce()
    channel.record_deferred_wait_errors(["failed append"])
    assert channel.has_deferred_kv_append_wait_errors()
    assert not channel.has_pending_kv_appends()
    assert channel.needs_shutdown_quiesce()
    channel.take_deferred_wait_errors()
    assert not channel.needs_shutdown_quiesce()


@pytest.mark.parametrize("task", [None, object()])
def test_upgrade_load_keeps_pointers_and_requires_registration(task):
    channel = DecodeRoundAsyncChannel()
    composite, bundle = object(), object()
    with pytest.raises(RuntimeError, match="before registering"):
        channel.update_async_load_task(composite)
    channel.register_async_load(task, bundle)
    channel.update_async_load_task(composite)
    assert channel.pending_async_load_task is composite
    assert channel.async_load_tensors == (bundle,)
    channel.clear_async_load()
    with pytest.raises(RuntimeError, match="before registering"):
        channel.update_async_load_task(composite)


@pytest.mark.parametrize("ready", [False, True])
def test_quiesce_pointer_only_load_clears_only_after_successful_probes(ready):
    channel = DecodeRoundAsyncChannel()
    bundle = object()
    channel.register_async_load(None, bundle)
    outcome = quiesce_decode_for_cohort_shutdown(
        SimpleNamespace(
            record_quiesce_device_event=lambda **kw: SimpleNamespace(query=lambda: ready),
            pending_kv_appends_done=lambda **kw: ready,
            poll_until=lambda **kw: kw["ready"](),
        ),
        rank=0, torch_device="cpu", pending_kv_append_tasks=(),
        pending_async_task=channel.pending_async_load_task,
        on_async_load_drained=channel.clear_async_load,
        wait_pending_kv_append_tasks=lambda **kw: pytest.fail("no append task"),
        disable_decode_watchdog=lambda: None,
        take_deferred_wait_errors=channel.take_deferred_wait_errors,
    )
    assert outcome.self_exit_required is not ready
    assert channel.has_pending_async_load() is not ready


def test_wait_outcome_preserves_positional_construction():
    assert WaitOutcome(1).aborted_for_shutdown is False
    outcome = WaitOutcome(2, ("error",))
    assert outcome.num_tasks == 2
    assert outcome.new_deferred_errors == ("error",)
    assert outcome.aborted_for_shutdown is False


@pytest.mark.parametrize("shutdown_at_entry", [True, False])
def test_shutdown_drain_retains_all_tasks_and_keepalives(shutdown_at_entry):
    channel = DecodeRoundAsyncChannel()
    source = SimpleNamespace()
    sleeps = []
    task = SimpleNamespace(done=lambda: False, wait=lambda: pytest.fail("unfinished wait"))
    channel.record_kv_append(task, source)
    wait = _engine_wait(channel, lambda _: pytest.fail("device sync"), sleep=sleeps.append)
    outcome = wait(
        defer_errors=True,
        cohort_shutdown_probe=lambda: shutdown_at_entry or bool(sleeps),
    )
    assert outcome == WaitOutcome(0, None, aborted_for_shutdown=True)
    assert sleeps == ([] if shutdown_at_entry else [0.0005])
    assert channel.pending_kv_append_tasks == (task,)
    assert channel.pending_kv_append_tensors == (source,)


def test_partial_drain_records_wait_errors_before_shutdown_aborts():
    channel = DecodeRoundAsyncChannel()
    channel.record_deferred_wait_errors(["prior error"])
    sleeps = []

    def fail():
        raise RuntimeError("first append failed")

    first = SimpleNamespace(done=lambda: True, wait=fail)
    second = SimpleNamespace(done=lambda: False, wait=lambda: pytest.fail("unfinished wait"))
    source = object()
    channel.record_kv_append(first, source)
    channel.record_kv_append(second)
    wait = _engine_wait(channel, lambda _: pytest.fail("device sync"), sleep=sleeps.append)
    outcome = wait(defer_errors=True, cohort_shutdown_probe=lambda: bool(sleeps))
    assert outcome == WaitOutcome(
        1, ("prior error", "RuntimeError: first append failed"), aborted_for_shutdown=True,
    )
    assert channel.deferred_kv_append_wait_errors == outcome.new_deferred_errors
    assert channel.pending_kv_append_tasks == (first, second)
    assert channel.pending_kv_append_tensors == (source,)


@pytest.mark.parametrize("with_probe", [False, True])
def test_ready_or_unprobed_append_drain_has_no_sleep(with_probe):
    channel = DecodeRoundAsyncChannel()
    events = []
    task = SimpleNamespace(wait=lambda: events.append("wait"))
    if with_probe:
        task.done = lambda: True
    else:
        task.done = lambda: pytest.fail("unprobed path must not poll")
    channel.record_kv_append(task, "source")
    wait = _engine_wait(channel, lambda _: events.append("sync"))
    outcome = wait(defer_errors=True, cohort_shutdown_probe=(lambda: False) if with_probe else None)
    assert outcome == WaitOutcome(1)
    assert events == ["wait", "sync"]
    assert not channel.has_pending_kv_appends()


def test_shutdown_drain_polls_until_completion_then_waits():
    channel = DecodeRoundAsyncChannel()
    events = []
    task = SimpleNamespace(
        done=lambda: bool(events), wait=lambda: events.append("wait"),
    )
    channel.record_kv_append(task, "source")
    wait = _engine_wait(channel, lambda _: events.append("sync"), sleep=events.append)
    assert wait(defer_errors=True, cohort_shutdown_probe=lambda: False) == WaitOutcome(1)
    assert events == [0.0005, "wait", "sync"]
    assert not channel.has_pending_kv_appends()


def test_shutdown_after_last_wait_skips_device_sync_and_preserves_channel():
    channel = DecodeRoundAsyncChannel()
    events = []
    task = SimpleNamespace(done=lambda: True, wait=lambda: events.append("wait"))
    channel.record_kv_append(task, "source")
    wait = _engine_wait(channel, lambda _: pytest.fail("device sync"))
    outcome = wait(defer_errors=True, cohort_shutdown_probe=lambda: bool(events))
    assert outcome == WaitOutcome(1, None, aborted_for_shutdown=True)
    assert channel.pending_kv_append_tasks == (task,)
    assert channel.pending_kv_append_tensors == ("source",)


def test_engine_wait_sync_distributed_errors_gathers_and_raises_peer_failures():
    """Every call shape returns a ``WaitOutcome`` at the engine seam.

    The retired worker shell converted the outcome to a legacy count; callers
    now read ``WaitOutcome.num_tasks`` directly, and the distributed-error
    sync (previously reachable only through the shell) gathers each rank's
    deferred errors, consumes the local latch, and raises on any peer failure.
    """

    class _GatherDist:
        def __init__(self, peers):
            self._peers = peers
            self.gathered = []

        def all_gather_object(self, out, payload):
            self.gathered.append(payload)
            for slot, row in enumerate([payload, *self._peers]):
                out[slot] = row

    # Clean drain: the outcome carries the legacy count, the local payload is
    # None (no deferred errors), and the latch stays empty.
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append(SimpleNamespace(wait=lambda: None), "source")
    dist = _GatherDist([None])
    wait = _engine_wait(channel, lambda _: None, dist=dist, world_size=2)
    outcome = wait(sync_distributed_errors=True)
    assert outcome == WaitOutcome(1)
    assert outcome.num_tasks == 1
    assert dist.gathered == [None]
    assert not channel.has_pending_kv_appends()
    assert channel.deferred_kv_append_wait_errors == ()

    # A peer-reported failure raises on this rank after the gather, and the
    # local deferred-error latch is consumed rather than left behind.
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append(SimpleNamespace(wait=lambda: None), "source")
    wait = _engine_wait(
        channel, lambda _: None,
        dist=_GatherDist([{"rank": 1, "errors": ("RuntimeError: peer DMA failed",)}]),
        world_size=2,
    )
    with pytest.raises(RuntimeError, match="at least one rank"):
        wait(sync_distributed_errors=True)
    assert channel.deferred_kv_append_wait_errors == ()


@pytest.mark.parametrize("failure", [None, "task", "sync"])
def test_engine_append_drain_preserves_failed_tasks_and_native_resources(failure):
    class Resource:
        pass

    class NativeTask:
        def __init__(self):
            self.native_resource = Resource()

        def wait(self):
            if failure == "task":
                raise RuntimeError("native append failed")

    channel = DecodeRoundAsyncChannel()
    source = Resource()
    task = NativeTask()
    source_ref = weakref.ref(source)
    task_ref = weakref.ref(task)
    native_ref = weakref.ref(task.native_resource)
    channel.record_kv_append(task, source, None)
    del task, source

    def synchronize(_device):
        assert all(ref() is not None for ref in (source_ref, task_ref, native_ref))
        if failure == "sync":
            raise RuntimeError("device drain failed")

    outcome = _engine_wait(channel, synchronize)(defer_errors=True)
    assert outcome.num_tasks == 1
    assert not channel.has_pending_kv_appends()
    gc.collect()
    if failure is None:
        assert all(ref() is None for ref in (source_ref, task_ref, native_ref))
        assert channel.failed_offload_keepalives == ()
        channel.reset_round()
    else:
        assert all(ref() is not None for ref in (source_ref, task_ref, native_ref))
        assert len(channel.failed_offload_keepalives) == 2
        assert channel.failed_offload_keepalives[0] is source_ref()
        assert channel.failed_offload_keepalives[1] is task_ref()
        assert task_ref().native_resource is native_ref()
        assert channel.take_deferred_wait_errors() == outcome.new_deferred_errors
        with pytest.raises(RuntimeError, match="failed offload keepalives"):
            channel.reset_round()
        gc.collect()
        assert all(ref() is not None for ref in (source_ref, task_ref, native_ref))


@pytest.mark.parametrize("ready", [False, True])
def test_offload_only_channel_requires_quiesce_until_both_pool_events_retire(ready):
    channel = DecodeRoundAsyncChannel()
    channel.record_offload_events(
        step_id=0, batch_key=(0,), row_epochs=(0,),
        primary_event=SimpleNamespace(query=lambda: True),
        aux_event=SimpleNamespace(query=lambda: ready),
        keepalive_tensors=("source",),
    )
    assert not channel.has_pending_kv_appends()
    assert not channel.has_pending_async_load()
    assert channel.needs_shutdown_quiesce()
    outcome = quiesce_decode_for_cohort_shutdown(
        SimpleNamespace(
            record_quiesce_device_event=lambda **kw: SimpleNamespace(query=lambda: True),
            pending_kv_appends_done=lambda **kw: all(task.done() for task in kw["pending_tasks"]),
            poll_until=lambda **kw: kw["ready"](),
        ),
        rank=0, torch_device="cpu", pending_kv_append_tasks=channel.pending_offload_tasks, pending_async_task=None,
        wait_pending_kv_append_tasks=lambda **kw: None,
        disable_decode_watchdog=lambda: None,
        take_deferred_wait_errors=channel.take_deferred_wait_errors,
        poll_retired_offloads=channel.poll_retired_offloads,
    )
    assert outcome.self_exit_required is not ready
    assert channel.has_pending_offload_slots() is not ready
    assert channel.needs_shutdown_quiesce() is not ready
