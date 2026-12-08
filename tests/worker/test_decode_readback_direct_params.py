"""Direct-parameter unit tests for D8 Slot 12 decode readback and writeback."""

import inspect
from types import SimpleNamespace

import pytest
import torch

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker import decode_engine
from batchgen.worker.decode_engine import (
    _DECODE_WAIT_ABANDONED,
    _DECODE_WAIT_COMPLETED,
    _READBACK_COMPLETED,
    _READBACK_SHUTDOWN,
    DecodeStepReadbackOutcome,
    complete_decode_step_readback,
)
from batchgen.worker.step_timing import new_decode_step_split


class _FakeSeq:
    def __init__(self, uid: str, completed: bool = False):
        self.uid = uid
        self.completed = completed
        self.advanced = 0

    def advance_one_token(self):
        self.advanced += 1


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
        torch_device=torch.device("cpu"),
        readback_ring=SimpleNamespace(launch=lambda toks, bs, stream: 0),
        pending_step=None,
        new_tokens_pinned=torch.zeros(4, 1, dtype=torch.long),
        new_tokens_ready=SimpleNamespace(record=lambda stream: None),
        has_pending_kv_appends=lambda: False,
        step_split=new_decode_step_split(),
        fwd_ring=SimpleNamespace(harvest=lambda: []),
        probe=None,
        finish_deferred_decode_step=lambda *a, **kw: _DECODE_WAIT_COMPLETED,
        begin_deferred_decode_step=lambda *a, **kw: ("pending", a),
        flush_deferred_kv_to_host=lambda: None,
        wait_decode_tokens=lambda ev: _DECODE_WAIT_COMPLETED,
        wait_pending_kv_append_tasks=lambda **kw: 0,
        cohort_shutdown_requested=lambda: False,
        is_sequence_completed=lambda seq: seq.completed,
        append_trajectory_tokens=lambda seqs, toks: None,
        apply_decode_row_token=lambda seq, tok, idx, it: None,
    )
    defaults.update(overrides)
    return defaults


def test_complete_decode_step_readback_signature_takes_no_worker():
    sig = inspect.signature(complete_decode_step_readback)
    assert "worker" not in sig.parameters
    assert "self" not in sig.parameters
    for param in sig.parameters.values():
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert param.default is inspect.Parameter.empty


def test_immediate_readback_skips_completed_rows_and_drains_kv(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    events = []
    channel = DecodeRoundAsyncChannel()
    s0 = _FakeSeq("s0", completed=False)
    s1 = _FakeSeq("s1", completed=True)

    def _flush():
        events.append("flush")
        channel.record_kv_append("kv_task")

    out = complete_decode_step_readback(
        **_base_kwargs(
            batch_sequences=[s0, s1],
            has_pending_kv_appends=channel.has_pending_kv_appends,
            flush_deferred_kv_to_host=_flush,
            wait_decode_tokens=lambda _ev: (
                events.append("wait_tokens") or _DECODE_WAIT_COMPLETED
            ),
            wait_pending_kv_append_tasks=lambda defer_errors=False, cohort_shutdown_probe=None: events.append(
                ("drain_kv", defer_errors)
            ),
            append_trajectory_tokens=lambda seqs, toks: events.append(
                ("append_traj", [s.uid for s in seqs], list(toks))
            ),
            apply_decode_row_token=lambda seq, tok, idx, it: events.append(
                ("apply", seq.uid, tok, idx, it)
            ),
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


def test_immediate_readback_returns_shutdown_on_abandoned_wait_before_kv_drain(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    drained = []
    out = complete_decode_step_readback(
        **_base_kwargs(
            has_pending_kv_appends=lambda: True,
            wait_decode_tokens=lambda _ev: _DECODE_WAIT_ABANDONED,
            wait_pending_kv_append_tasks=lambda **kw: drained.append(kw),
        )
    )
    assert out.control == _READBACK_SHUTDOWN
    assert out.forward_ms_delta == 0.0
    assert drained == []


def test_ready_event_with_shutdown_leaves_immediate_appends_for_quiesce(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append("kv")
    kwargs = _base_kwargs(
        new_tokens_ready=SimpleNamespace(record=lambda stream: None, query=lambda: True),
        wait_decode_tokens=lambda ev: _DECODE_WAIT_COMPLETED if ev.query() else _DECODE_WAIT_ABANDONED,
        has_pending_kv_appends=channel.has_pending_kv_appends,
        wait_pending_kv_append_tasks=lambda **kw: channel.clear_pending_kv_appends(),
        cohort_shutdown_requested=lambda: True,
    )
    out = complete_decode_step_readback(**kwargs)
    assert out.control == _READBACK_SHUTDOWN
    assert out.new_tokens_pinned is kwargs["new_tokens_pinned"]
    assert out.forward_ms_delta == 0.0
    assert channel.pending_kv_append_tasks == ("kv",)


def test_immediate_readback_drains_kv_before_post_drain_shutdown(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    events = []
    shutdown_probe = lambda: bool(events)
    out = complete_decode_step_readback(
        **_base_kwargs(
            has_pending_kv_appends=lambda: True,
            wait_pending_kv_append_tasks=lambda **kw: events.append(("drain", kw)),
            cohort_shutdown_requested=shutdown_probe,
            append_trajectory_tokens=lambda *a: events.append("should_not_append"),
        )
    )
    assert out.control == _READBACK_SHUTDOWN
    assert events == [("drain", {
        "defer_errors": True, "cohort_shutdown_probe": shutdown_probe,
    })]


def test_immediate_readback_shutdown_during_append_poll_never_consumes_tokens(monkeypatch):
    from tests.worker.test_wave2_dma_quiesce import _engine_wait

    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    channel = DecodeRoundAsyncChannel()
    sleeps = []
    task = SimpleNamespace(done=lambda: False, wait=lambda: pytest.fail("unfinished wait"))
    channel.record_kv_append(task, "source")
    kwargs = _base_kwargs(
        has_pending_kv_appends=channel.has_pending_kv_appends,
        wait_pending_kv_append_tasks=_engine_wait(
            channel, lambda _: pytest.fail("device sync"), sleep=sleeps.append,
        ),
        cohort_shutdown_requested=lambda: bool(sleeps),
        append_trajectory_tokens=lambda *a: pytest.fail("consumed tokens during shutdown"),
        apply_decode_row_token=lambda *a: pytest.fail("advanced row during shutdown"),
    )
    out = complete_decode_step_readback(**kwargs)
    assert out.control == _READBACK_SHUTDOWN
    assert out.forward_ms_delta == 0.0
    assert channel.pending_kv_append_tasks == (task,)
    assert channel.pending_kv_append_tensors == ("source",)


def test_immediate_readback_honors_drain_abort_without_reprobing(monkeypatch):
    from batchgen.worker.admission.context import WaitOutcome

    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    out = complete_decode_step_readback(**_base_kwargs(
        has_pending_kv_appends=lambda: True,
        wait_pending_kv_append_tasks=lambda **kw: WaitOutcome(0, aborted_for_shutdown=True),
        cohort_shutdown_requested=lambda: False,
        append_trajectory_tokens=lambda *a: pytest.fail("ignored drain abort"),
    ))
    assert out.control == _READBACK_SHUTDOWN


def test_deferred_readback_overlaps_and_propagates_shutdown(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    events = []

    def _finish(pending, ring, *, overlapped, marks):
        events.append(("finish", pending, overlapped))
        marks.extend([2.0, 2.1, 2.2])
        return _DECODE_WAIT_COMPLETED

    out = complete_decode_step_readback(
        **_base_kwargs(
            deferred_readback=True,
            pending_step="prev_step",
            readback_ring=SimpleNamespace(
                launch=lambda toks, bs, stream: (events.append(("launch", bs)) or 3)
            ),
            finish_deferred_decode_step=_finish,
            flush_deferred_kv_to_host=lambda: events.append("flush"),
            begin_deferred_decode_step=lambda b, seqs, slot, bs, it: (
                events.append(("begin", slot, bs, it)) or "next_step"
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

    out_sd = complete_decode_step_readback(
        **_base_kwargs(
            deferred_readback=True,
            pending_step="prev_step",
            finish_deferred_decode_step=lambda *a, **kw: _DECODE_WAIT_ABANDONED,
        )
    )
    assert out_sd.control == _READBACK_SHUTDOWN
    assert out_sd.pending_step is None
