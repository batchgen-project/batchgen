"""Decode readback ordering and shutdown through per-round state owners."""

import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.worker import decode_engine
from batchgen.worker.admission.context import WaitOutcome
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.decode_engine import (
    _DECODE_WAIT_ABANDONED,
    _DECODE_WAIT_COMPLETED,
    _READBACK_COMPLETED,
    _READBACK_SHUTDOWN,
    DecodeStepReadbackOutcome,
    complete_decode_step_readback,
)
from batchgen.worker.step_timing import new_decode_step_split
from tests.worker.test_decode_round_deps import make_deps


class _FakeSeq:
    def __init__(self, uid: str, completed: bool = False):
        self.uid = uid
        self.completed = completed
        self.advanced = 0

    def advance_one_token(self):
        self.advanced += 1


@pytest.fixture
def deps(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    return make_deps(
        torch_device=torch.device("cpu"),
        async_dma=DecodeRoundAsyncChannel(),
        rank_sync=SimpleNamespace(
            _cohort_shutdown_probe_value=None,
            _cohort_shutdown_requested=lambda: False,
        ),
        kv_engine=Mock(),
        traj_store=Mock(),
        decode_state=SimpleNamespace(batch_logprobs=None),
    )


def _base_kwargs(**overrides):
    defaults = dict(
        deferred_readback=False,
        new_tokens=torch.tensor([[11], [22]], dtype=torch.long),
        batch=[0, 1],
        batch_sequences=[_FakeSeq("s0"), _FakeSeq("s1")],
        local_iteration=5,
        forward_start=1.0,
        split_t0=1.01,
        split_t1=1.02,
        readback_ring=SimpleNamespace(launch=lambda toks, bs, stream: 0),
        pending_step=None,
        new_tokens_pinned=torch.zeros(4, 1, dtype=torch.long),
        new_tokens_ready=Mock(),
        step_split=new_decode_step_split(),
        fwd_ring=SimpleNamespace(harvest=lambda: []),
        probe=None,
    )
    defaults.update(overrides)
    return defaults


def test_complete_decode_step_readback_signature_takes_no_worker():
    sig = inspect.signature(complete_decode_step_readback)
    assert "worker" not in sig.parameters
    assert "self" not in sig.parameters
    deps, *data = sig.parameters.values()
    assert deps.name == "deps" and deps.annotation == "DecodeRoundDeps"
    for param in data:
        assert "Callable" not in str(param.annotation)
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty


def test_immediate_readback_skips_completed_rows_and_drains_kv(monkeypatch, deps):
    events = []
    s0 = _FakeSeq("s0", completed=False)
    s1 = _FakeSeq("s1", completed=True)

    def _flush(channel, **kwargs):
        assert channel is deps.async_dma
        events.append("flush")
        channel.record_kv_append("kv_task")

    def _drain(ctx, **kwargs):
        assert ctx is deps.phase_ctx and kwargs["async_dma"] is deps.async_dma
        events.append(("drain_kv", kwargs["defer_errors"]))
        return WaitOutcome(1)

    deps.kv_engine._flush_deferred_kv_to_host.side_effect = _flush
    deps.kv_engine._wait_pending_kv_append_tasks.side_effect = _drain
    deps.traj_store.append_tokens_for_batch.side_effect = lambda seqs, toks, **kw: events.append(
        ("append_traj", [s.uid for s in seqs], list(toks))
    )
    monkeypatch.setattr(
        decode_engine.CompletionHandler, "is_sequence_completed", lambda ctx, seq: seq.completed,
    )
    monkeypatch.setattr(
        decode_engine, "apply_decode_row_token",
        lambda _deps, seq, tok, idx, it: events.append(("apply", seq.uid, tok, idx, it)),
    )
    ready = Mock()
    ready.synchronize.side_effect = lambda: events.append("wait_tokens")
    out = complete_decode_step_readback(
        deps,
        **_base_kwargs(
            batch_sequences=[s0, s1],
            new_tokens_ready=ready,
            fwd_ring=SimpleNamespace(harvest=lambda: [("lvl0", 1.5)]),
            probe=SimpleNamespace(record=lambda tag, ms: events.append(("probe", tag, ms))),
        )
    )
    assert isinstance(out, DecodeStepReadbackOutcome)
    assert out.control == _READBACK_COMPLETED
    assert out.forward_ms_delta > 0.0
    assert s0.advanced == 1 and s1.advanced == 0
    assert events == [
        "flush",
        "wait_tokens",
        ("drain_kv", True),
        ("append_traj", ["s0"], [11]),
        ("apply", "s0", 11, 0, 5),
        ("probe", "lvl0", 1.5),
    ]


def test_immediate_readback_returns_shutdown_on_abandoned_wait_before_kv_drain(deps):
    deps.async_dma.record_kv_append("kv")
    deps.rank_sync._cohort_shutdown_probe_value = lambda: True
    ready = Mock()
    ready.query.return_value = False
    out = complete_decode_step_readback(deps, **_base_kwargs(new_tokens_ready=ready))
    assert out.control == _READBACK_SHUTDOWN
    assert out.forward_ms_delta == 0.0
    deps.kv_engine._wait_pending_kv_append_tasks.assert_not_called()


def test_ready_event_with_shutdown_leaves_immediate_appends_for_quiesce(deps):
    deps.async_dma.record_kv_append("kv")
    deps.rank_sync._cohort_shutdown_requested = lambda: True
    deps.rank_sync._cohort_shutdown_probe_value = deps.rank_sync._cohort_shutdown_requested
    kwargs = _base_kwargs(
        new_tokens_ready=SimpleNamespace(record=lambda stream: None, query=lambda: True),
    )
    out = complete_decode_step_readback(deps, **kwargs)
    assert out.control == _READBACK_SHUTDOWN
    assert out.new_tokens_pinned is kwargs["new_tokens_pinned"]
    assert out.forward_ms_delta == 0.0
    assert deps.async_dma.pending_kv_append_tasks == ("kv",)
    deps.kv_engine._wait_pending_kv_append_tasks.assert_not_called()


def test_immediate_readback_drains_kv_before_post_drain_shutdown(deps):
    deps.async_dma.record_kv_append("kv")
    drain = deps.kv_engine._wait_pending_kv_append_tasks
    drain.return_value = WaitOutcome(1)

    def shutdown_probe():
        return drain.called

    deps.rank_sync._cohort_shutdown_requested = shutdown_probe
    out = complete_decode_step_readback(deps, **_base_kwargs())
    assert out.control == _READBACK_SHUTDOWN
    drain.assert_called_once()
    assert drain.call_args.kwargs["defer_errors"] is True
    assert drain.call_args.kwargs["cohort_shutdown_probe"] is shutdown_probe
    deps.traj_store.append_tokens_for_batch.assert_not_called()


def test_immediate_readback_shutdown_during_append_poll_never_consumes_tokens(deps):
    from tests.worker.test_wave2_dma_quiesce import _engine_wait

    channel = deps.async_dma
    sleeps = []
    task = SimpleNamespace(done=lambda: False, wait=lambda: pytest.fail("unfinished wait"))
    channel.record_kv_append(task, "source")
    wait = _engine_wait(channel, lambda _: pytest.fail("device sync"), sleep=sleeps.append)

    def _drain(ctx, *, async_dma, **kwargs):
        assert async_dma is channel
        return wait(**kwargs)

    deps.kv_engine._wait_pending_kv_append_tasks.side_effect = _drain
    deps.rank_sync._cohort_shutdown_requested = lambda: bool(sleeps)
    kwargs = _base_kwargs()
    out = complete_decode_step_readback(deps, **kwargs)
    assert out.control == _READBACK_SHUTDOWN
    assert out.forward_ms_delta == 0.0
    assert channel.pending_kv_append_tasks == (task,)
    assert channel.pending_kv_append_tensors == ("source",)
    deps.traj_store.append_tokens_for_batch.assert_not_called()
    assert all(seq.advanced == 0 for seq in kwargs["batch_sequences"])


def test_immediate_readback_honors_drain_abort_without_reprobing(deps):
    deps.async_dma.record_kv_append("kv")
    deps.kv_engine._wait_pending_kv_append_tasks.return_value = WaitOutcome(0, aborted_for_shutdown=True)
    deps.rank_sync._cohort_shutdown_requested = Mock(return_value=False)
    out = complete_decode_step_readback(deps, **_base_kwargs())
    assert out.control == _READBACK_SHUTDOWN
    deps.rank_sync._cohort_shutdown_requested.assert_called_once_with()
    deps.traj_store.append_tokens_for_batch.assert_not_called()


def test_deferred_readback_overlaps_and_propagates_shutdown(monkeypatch, deps):
    events = []

    def _finish(_deps, pending, ring, *, overlapped, marks):
        events.append(("finish", pending, overlapped))
        marks.extend([2.0, 2.1, 2.2])
        return _DECODE_WAIT_COMPLETED

    def _begin(_deps, batch, seqs, slot, bs, it):
        events.append(("begin", slot, bs, it))
        return "next_step"

    monkeypatch.setattr(decode_engine, "finish_deferred_decode_step", _finish)
    monkeypatch.setattr(decode_engine, "begin_deferred_decode_step", _begin)
    deps.kv_engine._flush_deferred_kv_to_host.side_effect = lambda *a, **kw: events.append("flush")
    out = complete_decode_step_readback(
        deps,
        **_base_kwargs(
            deferred_readback=True,
            pending_step="prev_step",
            readback_ring=SimpleNamespace(
                launch=lambda toks, bs, stream: (events.append(("launch", bs)) or 3)
            ),
        )
    )
    assert out.control == _READBACK_COMPLETED
    assert out.pending_step == "next_step"
    assert events == [
        ("launch", 2),
        ("finish", "prev_step", True),
        "flush",
        ("begin", 3, 2, 5),
    ]

    monkeypatch.setattr(
        decode_engine, "finish_deferred_decode_step", Mock(return_value=_DECODE_WAIT_ABANDONED),
    )
    out_sd = complete_decode_step_readback(
        deps, **_base_kwargs(deferred_readback=True, pending_step="prev_step"),
    )
    assert out_sd.control == _READBACK_SHUTDOWN
    assert out_sd.pending_step is None
    deps.kv_engine._flush_deferred_kv_to_host.assert_called_once()
