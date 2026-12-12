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


def _base_kwargs(monkeypatch, **overrides):
    defaults = dict(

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
        step_split=new_decode_step_split(),
        fwd_ring=SimpleNamespace(harvest=lambda: []),
        probe=None,
        finish_deferred_decode_step=lambda *a, **kw: _DECODE_WAIT_COMPLETED,
        begin_deferred_decode_step=lambda *a, **kw: ("pending", a),
        flush_deferred_kv_to_host=lambda: None,
        poll_retired_offloads=lambda **kw: 0,
    )
    defaults.update(overrides)
    finish = defaults.pop("finish_deferred_decode_step")
    begin = defaults.pop("begin_deferred_decode_step")
    flush = defaults.pop("flush_deferred_kv_to_host")
    monkeypatch.setattr(decode_engine, "finish_deferred_decode_step",
                        lambda deps, *a, **kw: finish(*a, **kw))
    monkeypatch.setattr(decode_engine, "begin_deferred_decode_step",
                        lambda deps, *a: begin(*a))
    defaults["deps"] = SimpleNamespace(
        torch_device=defaults.pop("torch_device"),
        kv_engine=SimpleNamespace(_flush_deferred_kv_to_host=lambda *a, **kw: flush()),
        async_dma=SimpleNamespace(poll_retired_offloads=defaults.pop("poll_retired_offloads")),
    )
    return defaults


def test_complete_decode_step_readback_signature_takes_no_worker():
    sig = inspect.signature(complete_decode_step_readback)
    assert "worker" not in sig.parameters
    assert "self" not in sig.parameters
    for param in sig.parameters.values():
        if param.name == "deps":
            assert param.annotation in ("DecodeRoundDeps", decode_engine.DecodeRoundDeps)
            continue
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        if param.name not in {"new_token_counts", "record_decode_launch", "seal_decode_offloads", "deadline_check"}:
            assert param.default is inspect.Parameter.empty


@pytest.mark.parametrize("rows", [0, 1, 3])
def test_worker_readback_rejects_missing_or_extra_rows(rows):
    consume = decode_engine.consume_deferred_decode_tokens
    step = SimpleNamespace(bs=2, batch_sequences=[object(), object()])
    with pytest.raises(RuntimeError, match="readback rows do not match"):
        consume(SimpleNamespace(), step, [[11]] * rows, [1] * rows)


def test_count_readback_stays_pending_after_flush(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    events = []
    counts = torch.tensor([1, 0], dtype=torch.int32)
    ring = SimpleNamespace(launch=lambda toks, bs, stream, **kw: (
        events.append(("launch", kw["counts"].tolist())) or 0))

    def finish(step, readback, *, overlapped):
        assert readback is ring
        events.append(("finish", step, overlapped))
        return _DECODE_WAIT_COMPLETED

    out = complete_decode_step_readback(**_base_kwargs(monkeypatch,
        readback_ring=ring, new_token_counts=counts,
        begin_deferred_decode_step=lambda *a: "current",
        finish_deferred_decode_step=finish,
        flush_deferred_kv_to_host=lambda: events.append("flush"),
        seal_decode_offloads=lambda step: events.append(("seal", step)),
        poll_retired_offloads=lambda: events.append("poll"),
    ))
    assert isinstance(out, DecodeStepReadbackOutcome)
    assert out.control == _READBACK_COMPLETED and out.pending_step == "current"
    assert events == [("launch", [1, 0]), "flush", ("seal", 5), "poll"]


def test_abandoned_readback_preserves_offloads(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append("pending")
    out = complete_decode_step_readback(**_base_kwargs(monkeypatch,
        pending_step="previous",
        finish_deferred_decode_step=lambda *a, **kw: _DECODE_WAIT_ABANDONED,
    ))
    assert out.control == _READBACK_SHUTDOWN and out.pending_step is None
    assert out.forward_ms_delta == 0.0
    assert channel.pending_kv_append_tasks == ("pending",)


def test_deferred_readback_overlaps_and_propagates_shutdown(monkeypatch):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    events = []

    def _finish(pending, ring, *, overlapped, marks):
        events.append(("finish", pending, overlapped))
        marks.extend([2.0, 2.1, 2.2])
        return _DECODE_WAIT_COMPLETED

    out = complete_decode_step_readback(
        **_base_kwargs(monkeypatch,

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
        **_base_kwargs(monkeypatch,

            pending_step="prev_step",
            finish_deferred_decode_step=lambda *a, **kw: _DECODE_WAIT_ABANDONED,
        )
    )
    assert out_sd.control == _READBACK_SHUTDOWN
    assert out_sd.pending_step is None


@pytest.mark.parametrize("status", [_DECODE_WAIT_ABANDONED, "shutdown"])
def test_shared_consumer_shutdown_is_not_retried_or_followed_by_retirement(monkeypatch, status):
    monkeypatch.setattr(decode_engine.torch.cuda, "current_stream", lambda _d: "s")
    channel = DecodeRoundAsyncChannel()
    channel.record_offload_events(
        step_id=0, batch_key=(0,), row_epochs=(0,),
        primary_event=SimpleNamespace(query=lambda: False),
        keepalive_tensors=("source",),
    )
    events = []

    def finish(*args, **kwargs):
        events.append("finish")
        return status

    out = complete_decode_step_readback(**_base_kwargs(monkeypatch,

        pending_step="previous",
        finish_deferred_decode_step=finish,
        flush_deferred_kv_to_host=lambda: events.append("flush"),
        poll_retired_offloads=lambda: events.append("poll"),
    ))
    assert out.control == _READBACK_SHUTDOWN
    assert out.pending_step is None
    assert out.forward_ms_delta == 0.0
    assert events == ["finish"]
    assert channel.has_pending_offload_slots()
    assert channel.needs_shutdown_quiesce()
