"""Deferred sampled-token readback (depth-1 decode pipeline).

The real decode engine runs against a lazy fake stream: queued work
runs only when an event is waited on, so a host read that runs ahead of its
copy, a reused pinned buffer, or a stale metadata value shows up as a wrong
token instead of passing by luck of timing.

The two step shapes are driven by ``_drive``, a model of the
``decoding_continuous`` skeleton (boundary every K steps, setup, forward,
step tail). The deferred tail calls the real engine functions in the order the
real loop calls them -- the static tests at the bottom pin that order in the
shipping loop -- and the undeferred tail reproduces the inline step the
existing decode-loop tests pin.
"""

from __future__ import annotations

import ast
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceEntry
from batchgen.worker.completion import CompletionContext, CompletionHandler
from batchgen.worker.deferred_readback import (
    DeferredTokenReadbackError,
    TokenReadbackRing,
    deferred_decode_step_marks,
)
from batchgen.worker.step_timing import (
    DECODE_STEP_SPLIT_SEGMENTS,
    accumulate_decode_step_split,
    new_decode_step_split,
)
from batchgen.worker import decode_engine as engine
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.deferred_readback import DECODE_STEP_SHUTDOWN
from batchgen.worker.trajectory_store import TrajectoryStore
from tests.worker.test_decode_round_deps import make_deps

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "batchgen" / "worker" / "decode_engine.py"
ENGINE_TREE = ast.parse(ENGINE.read_text())


def _engine_function(name):
    return next(
        n for n in ENGINE_TREE.body if isinstance(n, ast.FunctionDef) and n.name == name
    )


@pytest.fixture(autouse=True)
def _enable_repetition(monkeypatch):
    monkeypatch.setattr(engine, "REP_DETECTION", True)
    monkeypatch.setattr(engine.lifespan, "dump_lifespan", lambda *a, **kw: None)


# --------------------------------------------------------------- lazy device

class FakeStream:
    """In-order device queue that runs work only when something waits on it."""

    def __init__(self):
        self.queue = []
        self.executed = []

    def enqueue(self, name, fn):
        self.queue.append((name, fn))

    def run_until(self, done):
        while not done():
            if not self.queue:
                raise AssertionError("waited on device work that was never queued")
            name, fn = self.queue.pop(0)
            fn()
            self.executed.append(name)

    def has_queued(self, prefix):
        return any(name.startswith(prefix) for name, _ in self.queue)


class FakeEvent:
    def __init__(self, stream):
        self._stream = stream
        self._recorded = 0
        self._completed = 0

    def record(self, stream=None):
        stream = stream or self._stream
        self._recorded += 1
        gen = self._recorded
        stream.enqueue(f"event{gen}", lambda: setattr(self, "_completed", max(self._completed, gen)))

    def query(self):
        return self._completed >= self._recorded

    def synchronize(self):
        self._stream.run_until(self.query)


class DevTensor:
    """A device tensor whose values exist only after its producer ran."""

    def __init__(self, n, vals=None):
        self.n = n
        self.vals = vals

    @property
    def shape(self):
        return (self.n, 1)

    def __getitem__(self, s):
        assert isinstance(s, slice) and s.start is None
        return _DevView(self, s.stop)


class _DevView:
    def __init__(self, base, n):
        self.base, self.n = base, n


class HostBuf:
    """Pinned host buffer: a non-blocking copy into it lands when it runs."""

    def __init__(self, stream, n):
        self.stream = stream
        self.vals = [None] * n
        self.shape = (n, 1)

    def __getitem__(self, s):
        return _HostView(self, s.stop)


class _HostView:
    def __init__(self, buf, n):
        self.buf, self.n = buf, n

    def copy_(self, src, non_blocking=False):
        assert non_blocking
        buf, n = self.buf, self.n

        def run():
            assert src.base.vals is not None, "copy ran before its producer"
            buf.vals[:n] = list(src.base.vals[:n])

        buf.stream.enqueue("token_copy", run)

    def reshape(self, *_):
        return self

    def tolist(self):
        return list(self.buf.vals[: self.n])


# ----------------------------------------------------------- host-side fakes

class Seq:
    def __init__(self, gid, prompt, max_decode, ignore_eos=False):
        self.uuid = f"u{gid}"
        self.global_idx = gid
        self.original_prompt_length = prompt
        self.prompt_length = prompt
        self.decoded_length = 1  # the prefill token
        self.current_context_length = prompt + 1
        self.max_decode_length = max_decode
        self.ignore_eos = ignore_eos
        self.eos_reached = False
        self._rep_detected = False
        self._rep_last_token = None
        self._rep_count = 0
        self._lifespan_log = []
        # The real owner advance (never re-implemented in tests): the lifted
        # step tails advance live rows through the entry.
        self.advance_one_token = types.MethodType(
            SequenceEntry.advance_one_token, self
        )

    def log_event(self, *a, **k):
        pass

    def state(self):
        return (self.decoded_length, self.current_context_length, self.eos_reached,
                self._rep_detected)


class Book:
    def __init__(self, seqs, first_token):
        self.tokens = {s.uuid: [first_token(s)] for s in seqs}
        self._slots = {s.uuid: s.uuid for s in seqs}

    def slot_for(self, uuid):
        return self._slots[uuid]

    def append_tokens(self, slots, ids):
        for slot, tok in zip(slots, ids):
            self.tokens[slot].append(int(tok))

    def generated_tokens(self, slot):
        return torch.tensor(self.tokens[slot], dtype=torch.long)

    def last_generated_token(self, slot):
        return torch.tensor(self.tokens[slot][-1], dtype=torch.long)


EOS = 2
VOCAB = 50


def _make_deps(seqs, log, probe=None):
    store = TrajectoryStore()
    store.trajectory_book = Book(seqs, first_token=lambda s: 3 + s.global_idx)
    by_uuid = {s.uuid: s for s in seqs}
    kv_waits = []

    def wait_kv(ctx, *, async_dma, sync_distributed_errors, **kwargs):
        assert not sync_distributed_errors
        kv_waits.append(kwargs)
        log.append(("kv_drain", len(async_dma.pending_kv_append_tasks)))
        async_dma.clear_pending_kv_appends()
        return SimpleNamespace(num_tasks=0, aborted_for_shutdown=False)

    return make_deps(
        rank_ctx=SimpleNamespace(rank=0),
        rank_sync=SimpleNamespace(
            _cohort_shutdown_probe_value=probe,
            _cohort_shutdown_requested=probe or (lambda: False),
        ),
        completion_ctx=CompletionContext(frozenset([EOS]), 10_000, 0),
        torch_device="cpu",
        seq_table=SimpleNamespace(local_to_uuid={i: s.uuid for i, s in enumerate(seqs)}),
        global_batch=SimpleNamespace(get_sequence=by_uuid.get),
        decode_state=DecodeRuntimeState(),
        async_dma=DecodeRoundAsyncChannel(),
        kv_engine=SimpleNamespace(_wait_pending_kv_append_tasks=wait_kv, kv_waits=kv_waits),
        traj_store=store,
    )


def _model_token(seq, ctx, inp, stop_at):
    """Deterministic 'model': depends on row, context length and input id."""
    if seq.global_idx == 5:
        return 9  # degenerate row: trips the 32x repetition breaker
    if stop_at.get(seq.global_idx) == ctx - seq.original_prompt_length:
        return EOS
    tok = (seq.global_idx * 31 + ctx * 7 + inp * 3) % VOCAB
    return 11 if tok == EOS else tok


def _drive(mode, *, interval=4):
    with pytest.MonkeyPatch.context() as patch:
        return _run_steps(mode, interval, patch)


def _run_steps(mode, interval, patch):
    """Run one decode round to completion; return everything observable."""
    stream = FakeStream()
    log = []
    seqs = [
        Seq(0, 10, 40),                    # length-limited
        Seq(1, 7, 40),                     # EOS at decoded step 2
        Seq(2, 12, 40),                    # EOS on a boundary step
        Seq(3, 5, 40),                     # EOS right after a boundary
        Seq(4, 9, 40, ignore_eos=True),    # EOS token ignored, runs to length
        Seq(5, 6, 60),                     # repetition breaker
        Seq(6, 8, 13),                     # short length limit
        Seq(7, 4, 40),                     # EOS at decoded step 7
    ]
    # the model emits EOS as the token of the step whose input context is
    # prompt + stop_at, i.e. the row ends at decoded_length == stop_at + 1
    stop_at = {1: 2, 2: 7, 3: 9, 4: 6, 7: 6}
    deps = _make_deps(seqs, log)
    real_consume = engine.consume_deferred_decode_tokens

    def consume(bundle, step, token_ids):
        log.append(("consume", step.local_iteration, stream.has_queued("forward")))
        real_consume(bundle, step, token_ids)

    patch.setattr(engine, "consume_deferred_decode_tokens", consume)
    forward_inputs = []
    completed_at = {}

    batch = list(range(len(seqs)))
    rebuilt = engine.rebuild_input_tokens(deps, batch)
    new_tokens = DevTensor(len(batch), rebuilt.reshape(-1).tolist())
    ring = None
    if mode == "deferred":
        ring = TokenReadbackRing(
            len(batch), lambda n: HostBuf(stream, n), lambda: FakeEvent(stream)
        )
    pinned = HostBuf(stream, len(batch))
    ready = FakeEvent(stream)
    pending = None
    local_iteration = 0
    last_boundary = 0
    while batch:
        local_iteration += 1
        assert local_iteration <= 200, "decode round did not terminate"
        if local_iteration - last_boundary >= interval:
            if pending is not None:
                status = engine.finish_deferred_decode_step(deps, pending, ring, overlapped=False)
                pending = None
                assert status == engine._DECODE_WAIT_COMPLETED
            last_boundary = local_iteration
            # what _page_boundary_fast does first, then the completion pass
            engine.require_decode_tokens_read(deps, "_page_boundary_fast")
            log.append(("boundary", local_iteration))
            keep = []
            for row in batch:
                seq = seqs[row]
                if CompletionHandler.is_sequence_completed(deps.completion_ctx, seq):
                    completed_at[seq.uuid] = local_iteration
                else:
                    keep.append(row)
            batch = keep
            if not batch:
                break
            rebuilt = engine.rebuild_input_tokens(deps, batch)
            new_tokens = DevTensor(len(batch), rebuilt.reshape(-1).tolist())

        batch_sequences = [seqs[row] for row in batch]
        # setup: host metadata is read NOW and handed to the device
        for seq in batch_sequences:
            assert seq.current_context_length == seq.original_prompt_length + seq.decoded_length
        ctx = [seq.current_context_length for seq in batch_sequences]
        inp = new_tokens
        out = DevTensor(len(batch))

        def forward(step=local_iteration, rows=list(batch_sequences), ctx=ctx, inp=inp, out=out):
            assert inp.vals is not None
            vals = []
            for seq, c, i in zip(rows, ctx, inp.vals):
                forward_inputs.append((step, seq.global_idx, c, i))
                vals.append(_model_token(seq, c, i, stop_at))
            out.vals = vals

        stream.enqueue(f"forward{local_iteration}", forward)
        log.append(("launch", local_iteration))
        new_tokens = out
        bs = out.n

        if mode == "deferred":
            slot = ring.launch(new_tokens, bs, stream)
            if pending is not None:
                status = engine.finish_deferred_decode_step(deps, pending, ring, overlapped=True)
                pending = None
                assert status == engine._DECODE_WAIT_COMPLETED
            deps.async_dma.record_kv_append(("kv", local_iteration))
            pending = engine.begin_deferred_decode_step(
                deps,
                batch, batch_sequences, slot, bs, local_iteration
            )
            continue

        # undeferred step, as the inline loop tail does it
        pinned[:bs].copy_(new_tokens[:bs], non_blocking=True)
        ready.record(stream)
        deps.async_dma.record_kv_append(("kv", local_iteration))
        assert engine.wait_decode_tokens(deps, ready) == engine._DECODE_WAIT_COMPLETED
        if deps.async_dma.pending_kv_append_tasks:
            engine.wait_pending_kv_append_tasks(deps, defer_errors=True)
        new_token_ids = pinned[:bs].reshape(-1).tolist()
        log.append(("consume", local_iteration, stream.has_queued("forward")))
        _row_active = [not CompletionHandler.is_sequence_completed(deps.completion_ctx, seq) for seq in batch_sequences]
        engine.append_decode_trajectory_tokens(
            deps,
            [seq for seq, live in zip(batch_sequences, _row_active) if live],
            [tok for tok, live in zip(new_token_ids, _row_active) if live],
        )
        for i, seq in enumerate(batch_sequences):
            if not _row_active[i]:
                continue
            seq.advance_one_token()
            engine.apply_decode_row_token(deps, seq, new_token_ids[i], i, local_iteration)

    assert pending is None, "loop left with a deferred step unread"
    return SimpleNamespace(
        seqs=seqs,
        tokens=deps.traj_store.trajectory_book.tokens,
        states={s.uuid: s.state() for s in seqs},
        completed_at=completed_at,
        forward_inputs=forward_inputs,
        log=log,
        deps=deps,
        ring=ring,
        steps=local_iteration,
    )


# ------------------------------------------------------- (a) token identity

@pytest.mark.parametrize("interval", [1, 2, 3, 4, 7, 128])
def test_deferred_readback_is_token_identical_to_the_undeferred_step(interval):
    off = _drive("undeferred", interval=interval)
    on = _drive("deferred", interval=interval)
    assert on.tokens == off.tokens
    assert on.states == off.states
    assert on.completed_at == off.completed_at
    # the device saw the same inputs at every step: same context lengths and
    # same input ids, fed device-side from the previous step's sample
    assert on.forward_inputs == off.forward_inputs
    assert on.steps == off.steps


def test_emitted_token_counts_and_stop_reasons_are_exact():
    on = _drive("deferred", interval=4)
    s = {seq.uuid: seq for seq in on.seqs}
    # emitted = prefill token + one per live decode step; never one extra
    for uuid, seq in s.items():
        assert len(on.tokens[uuid]) == seq.decoded_length
    # EOS stops exactly at the configured step and the EOS token is the last
    assert s["u1"].decoded_length == 3 and on.tokens["u1"][-1] == EOS
    assert s["u2"].decoded_length == 8 and on.tokens["u2"][-1] == EOS
    assert s["u3"].decoded_length == 10 and on.tokens["u3"][-1] == EOS
    assert s["u7"].decoded_length == 7 and on.tokens["u7"][-1] == EOS
    # ignore_eos runs through its EOS token to the length limit
    assert EOS in on.tokens["u4"] and s["u4"].decoded_length == 40
    assert not s["u4"].eos_reached or s["u4"].decoded_length == s["u4"].max_decode_length
    assert s["u0"].decoded_length == 40 and s["u6"].decoded_length == 13
    # repetition breaker: the 32nd identical token retires the row
    # (32 identical decode tokens after the prefill token)
    assert s["u5"]._rep_detected and s["u5"].decoded_length == 33


def test_finished_rows_keep_computing_until_the_boundary_without_emitting():
    """The one-step stop lag is absorbed by the existing design: a finished
    row stays in the batch until the next boundary in BOTH step shapes and is
    skipped by the completed-row mask, so the lag never emits a token."""
    on = _drive("deferred", interval=4)
    off = _drive("undeferred", interval=4)
    row1_steps_on = [step for step, gid, _, _ in on.forward_inputs if gid == 1]
    row1_steps_off = [step for step, gid, _, _ in off.forward_inputs if gid == 1]
    assert row1_steps_on == row1_steps_off == [1, 2, 3]
    assert len(on.tokens["u1"]) == 3  # prefill + 2 decoded, EOS last
    assert on.tokens["u1"][-1] == EOS


# ------------------------------------------------ (b) enqueue-before-wait

def test_next_step_is_enqueued_before_the_host_consumes_the_previous_tokens():
    on = _drive("deferred", interval=4)
    boundary_steps = {step for kind, step, *_ in on.log if kind == "boundary"}
    consumes = [entry for entry in on.log if entry[0] == "consume"]
    assert consumes
    for kind, step, forward_queued in consumes:
        launched_next = ("launch", step + 1) in on.log
        if step + 1 in boundary_steps or not launched_next:
            # drained at the boundary (or the round's last step): nothing
            # may be queued behind it, the planner needs its tokens
            assert on.log.index(("consume", step, forward_queued)) < (
                on.log.index(("boundary", step + 1))
            )
            assert not forward_queued
        else:
            assert on.log.index(("launch", step + 1)) < on.log.index(
                ("consume", step, forward_queued)
            )
            # ...and the GPU still has that forward queued while the host
            # does the previous step's bookkeeping: the overlap itself.
            assert forward_queued


def test_undeferred_step_never_overlaps():
    off = _drive("undeferred", interval=4)
    assert all(not queued for kind, _, queued in
               (e for e in off.log if e[0] == "consume"))


def test_overlapped_kv_drain_skips_only_the_device_wide_sync():
    on = _drive("deferred", interval=4)
    flags = [kw for kw in on.deps.kv_engine.kv_waits]
    assert flags and all(kw["defer_errors"] is True for kw in flags)
    overlapped = [kw for kw in flags if kw["device_sync"] is False]
    drained = [kw for kw in flags if kw["device_sync"] is True]
    assert overlapped and drained
    # at most one step's host-KV appends are ever in flight
    assert all(n <= 1 for kind, n in (e for e in on.log if e[0] == "kv_drain"))


# --------------------------------------------------------- (c) last drain

def test_round_end_leaves_nothing_in_flight():
    on = _drive("deferred", interval=4)
    assert on.ring.in_flight() == 0
    assert on.deps.decode_state.decode_tokens_unread == 0
    assert on.completed_at  # every row retired at a boundary
    assert set(on.completed_at) == {s.uuid for s in on.seqs}


def test_host_token_consumers_fail_loud_while_a_step_is_deferred():
    deps = _make_deps([Seq(0, 4, 8)], [])
    deps.decode_state.update_batch_sizing(tokens_unread=1)
    with pytest.raises(DeferredTokenReadbackError, match="_page_boundary_fast"):
        engine.require_decode_tokens_read(deps, "_page_boundary_fast")
    with pytest.raises(DeferredTokenReadbackError, match="rebuild_input_tokens"):
        engine.rebuild_input_tokens(deps, [0])


def _one_pending(stream, probe=None):
    seq = Seq(0, 4, 8)
    deps = _make_deps([seq], [], probe)
    ring = TokenReadbackRing(1, lambda n: HostBuf(stream, n), lambda: FakeEvent(stream))
    out = DevTensor(1)
    stream.enqueue("forward1", lambda: setattr(out, "vals", [7]))
    slot = ring.launch(out, 1, stream)
    step = engine.begin_deferred_decode_step(deps, [0], [seq], slot, 1, 1)
    return deps, ring, step, seq


def test_shutdown_after_the_drain_reads_no_token():
    stream = FakeStream()
    deps, ring, step, seq = _one_pending(stream)
    deps.async_dma.record_kv_append("kv")
    deps.rank_sync._cohort_shutdown_requested = lambda: bool(deps.kv_engine.kv_waits)
    status = engine.finish_deferred_decode_step(deps, step, ring, overlapped=True)
    assert status == DECODE_STEP_SHUTDOWN
    assert deps.kv_engine.kv_waits == [{
        "defer_errors": True, "device_sync": False,
        "cohort_shutdown_probe": deps.rank_sync._cohort_shutdown_requested,
    }]
    assert deps.traj_store.trajectory_book.tokens["u0"] == [3]  # nothing appended
    assert ring.in_flight() == 0
    assert deps.decode_state.decode_tokens_unread == 1


def test_ready_event_with_shutdown_leaves_deferred_appends_for_quiesce():
    stream = FakeStream()
    deps, ring, step, _ = _one_pending(stream, probe=lambda: True)
    ring.event(step.slot).synchronize()
    assert ring.event(step.slot).query()
    channel = deps.async_dma
    channel.record_kv_append("kv")

    assert engine.finish_deferred_decode_step(deps, step, ring, overlapped=True) == DECODE_STEP_SHUTDOWN
    assert deps.kv_engine.kv_waits == []
    assert channel.pending_kv_append_tasks == ("kv",)
    assert ring.in_flight() == 0
    assert deps.decode_state.decode_tokens_unread


def test_abandoned_wait_neither_drains_nor_reads():
    stream = FakeStream()
    deps, ring, step, seq = _one_pending(stream, probe=lambda: True)
    deps.async_dma.record_kv_append("kv")
    status = engine.finish_deferred_decode_step(deps, step, ring, overlapped=True)
    assert status == engine._DECODE_WAIT_ABANDONED
    assert deps.kv_engine.kv_waits == []
    assert deps.traj_store.trajectory_book.tokens["u0"] == [3]
    assert ring.in_flight() == 0


@pytest.mark.parametrize("overlapped", [False, True])
def test_shutdown_during_deferred_append_poll_abandons_ring_without_reading(overlapped):
    from tests.worker.test_wave2_dma_quiesce import _engine_wait

    stream = FakeStream()
    sleeps = []
    deps, ring, step, _ = _one_pending(stream, probe=lambda: bool(sleeps))
    ring.event(step.slot).synchronize()
    channel = deps.async_dma
    task = SimpleNamespace(done=lambda: False, wait=lambda: pytest.fail("unfinished wait"))
    channel.record_kv_append(task, "source")
    wait = _engine_wait(
        channel, lambda _: pytest.fail("device sync"), sleep=sleeps.append,
    )
    deps.kv_engine._wait_pending_kv_append_tasks = lambda ctx, async_dma, **kw: wait(**kw)

    assert engine.finish_deferred_decode_step(deps, step, ring, overlapped=overlapped) == DECODE_STEP_SHUTDOWN
    assert channel.pending_kv_append_tasks == (task,)
    assert channel.pending_kv_append_tensors == ("source",)
    assert deps.traj_store.trajectory_book.tokens["u0"] == [3]
    assert ring.in_flight() == 0
    assert deps.decode_state.decode_tokens_unread


def test_deferred_readback_honors_drain_abort_without_reprobing():
    from batchgen.worker.admission.context import WaitOutcome

    stream = FakeStream()
    deps, ring, step, _ = _one_pending(stream)
    deps.async_dma.record_kv_append("task", "source")
    deps.kv_engine._wait_pending_kv_append_tasks = lambda ctx, **kw: WaitOutcome(0, aborted_for_shutdown=True)

    assert engine.finish_deferred_decode_step(deps, step, ring, overlapped=True) == DECODE_STEP_SHUTDOWN
    assert deps.traj_store.trajectory_book.tokens["u0"] == [3]
    assert ring.in_flight() == 0
    assert deps.decode_state.decode_tokens_unread


def test_finish_reports_marks_and_completes():
    stream = FakeStream()
    deps, ring, step, seq = _one_pending(stream)
    marks = []
    status = engine.finish_deferred_decode_step(deps, step, ring, overlapped=False, marks=marks)
    assert status == engine._DECODE_WAIT_COMPLETED
    assert len(marks) == 3 and marks == sorted(marks)
    assert deps.traj_store.trajectory_book.tokens["u0"] == [3, 7]
    assert deps.decode_state.decode_tokens_unread == 0


# ---------------------------------------------------------------- the ring

def test_ring_alternates_slots_and_refuses_a_second_step_in_flight():
    stream = FakeStream()
    ring = TokenReadbackRing(2, lambda n: HostBuf(stream, n), lambda: FakeEvent(stream))
    a, b, c = DevTensor(2, [1, 2]), DevTensor(2, [3, 4]), DevTensor(2, [5, 6])
    s0 = ring.launch(a, 2, stream)
    s1 = ring.launch(b, 2, stream)
    assert (s0, s1) == (0, 1)
    with pytest.raises(DeferredTokenReadbackError, match="more than one deferred step"):
        ring.launch(c, 2, stream)
    with pytest.raises(DeferredTokenReadbackError, match="before its copy completed"):
        ring.read(s0, 2)
    ring.event(s0).synchronize()
    assert ring.read(s0, 2) == [1, 2]
    with pytest.raises(DeferredTokenReadbackError, match="no launched step"):
        ring.read(s0, 2)
    assert ring.launch(c, 2, stream) == 0
    ring.event(0).synchronize()
    assert ring.read(1, 2) == [3, 4] and ring.read(0, 2) == [5, 6]


def test_ring_regrows_only_the_free_slot():
    stream = FakeStream()
    made = []

    def factory(n):
        made.append(n)
        return HostBuf(stream, n)

    ring = TokenReadbackRing(1, factory, lambda: FakeEvent(stream))
    ring.launch(DevTensor(1, [9]), 1, stream)
    ring.launch(DevTensor(3, [1, 2, 3]), 3, stream)
    assert made == [1, 1, 3]
    ring.event(1).synchronize()
    assert ring.read(0, 1) == [9] and ring.read(1, 3) == [1, 2, 3]


def test_split_marks_keep_segment_meaning_and_total():
    fs, t0, t1, t2, t3, t4, tc, tk, te = 0.0, 1.0, 3.0, 3.5, 10.0, 11.0, 12.0, 13.5, 14.0
    marks = deferred_decode_step_marks(fs, t0, t1, t2, t3, t4, tc, tk, te)
    split = new_decode_step_split()
    accumulate_decode_step_split(split, marks)
    seg = dict(zip(DECODE_STEP_SPLIT_SEGMENTS, split[2:]))
    ms = 1000.0
    assert split[1] == pytest.approx((te - fs) * ms)
    assert seg["setup"] == pytest.approx(1.0 * ms)
    assert seg["fwd_launch"] == pytest.approx(2.0 * ms)
    assert seg["kv_launch"] == pytest.approx((0.5 + 1.5) * ms)
    assert seg["readback"] == pytest.approx(6.5 * ms)
    assert seg["kv_drain"] == pytest.approx(1.0 * ms)
    assert seg["bookkeeping"] == pytest.approx((1.0 + 0.5) * ms)


# ------------------------------------------- metadata staging rewrite guard

def _bind_metadata(deferred):
    events = []

    class Ev:
        def __init__(self):
            events.append(self)
            self.calls = []

        def synchronize(self):
            self.calls.append("sync")

        def record(self, stream):
            self.calls.append("record")

    fake_cuda = SimpleNamespace(Event=Ev, current_stream=lambda d: "stream")
    fake_torch = SimpleNamespace(cuda=fake_cuda, int64=torch.int64)
    state = DecodeRuntimeState()
    state.decode_cache_seqlens_i32 = torch.zeros(4, dtype=torch.int32)
    state.decode_position_ids_i64 = torch.zeros(4, 1, dtype=torch.int64)
    state.decode_cache_seqlens_cpu_staging = torch.zeros(4, dtype=torch.int32)
    deps = make_deps(decode_state=state, torch_device="cpu")
    rows = [SimpleNamespace(global_idx=g) for g in (1, 2)]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine, "torch", fake_torch)
        patch.setattr(engine, "DECODE_DEFERRED_TOKEN_READBACK", deferred)
        engine.bind_decode_attention_metadata_for_round(deps, rows, [5, 6])
        engine.bind_decode_attention_metadata_for_round(deps, rows, [6, 7])
        engine.bind_decode_attention_metadata_for_round(deps, rows, [6, 8])
    return state, events


def test_deferred_mode_waits_the_previous_staging_copy_before_rewriting():
    state, events = _bind_metadata(True)
    assert len(events) == 1
    assert events[0].calls == ["record", "sync", "record"]
    assert state.decode_cache_seqlens_i32[:2].tolist() == [6, 8]


def test_undeferred_mode_never_touches_a_staging_event():
    state, events = _bind_metadata(False)
    assert events == []
    assert state.decode_metadata_staging_event is None
    assert state.decode_cache_seqlens_i32[:2].tolist() == [6, 8]


# ------------------------------------------- (d) shipping-loop structure

def _loop():
    # Slice 3 moved the decoupled GPU decode loop into decode_engine.run_decoupled_gpu_decode.
    fn = next(
        n for n in ENGINE_TREE.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_decoupled_gpu_decode"
    )
    return fn, next(
        n for n in fn.body if isinstance(n, ast.While) and ast.unparse(n.test) == "decode_uuids"
    )


def _readback_helper():
    return next(
        n for n in ENGINE_TREE.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "complete_decode_step_readback"
    )


def _deferred_block(rb_fn):
    (block,) = [
        n for n in rb_fn.body
        if isinstance(n, ast.If) and ast.unparse(n.test) == "deferred_readback"
    ]
    return block


def _call_index(body, func_src):
    hits = [i for i, stmt in enumerate(body)
            if any(isinstance(c, ast.Call) and ast.unparse(c.func) == func_src
                   for c in ast.walk(stmt))]
    assert len(hits) == 1, (func_src, hits)
    return hits[0]


def test_switch_is_a_module_constant_read_once_per_round():
    assert engine.DECODE_DEFERRED_TOKEN_READBACK is True
    fn = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "initialize_decode_round_observability"
    )
    reads = [n for n in ast.walk(fn)
             if isinstance(n, ast.Name) and n.id == "DECODE_DEFERRED_TOKEN_READBACK"]
    assert len(reads) == 1
    assign = [n for n in fn.body if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "_deferred_readback"]
    assert len(assign) == 1
    for name in ("_begin_deferred_decode_step", "_finish_deferred_decode_step",
                 "_consume_deferred_decode_tokens", "_require_decode_tokens_read",
                 "_apply_decode_row_token"):
        body = ast.unparse(_engine_function(name.removeprefix("_")))
        assert "os.environ" not in body and "getenv" not in body, name


def test_deferred_tail_enqueues_the_forward_before_waiting_the_previous_step():
    _, loop = _loop()
    rb = _readback_helper()
    block = _deferred_block(rb)
    forward = next(i for i, s in enumerate(loop.body)
                   if isinstance(s, ast.With)
                   and ast.unparse(s.items[0].context_expr) == "torch.inference_mode()")
    end = next(i for i, s in enumerate(loop.body)
               if "_fwd_ring.end" in ast.unparse(s) and isinstance(s, ast.Expr))
    rb_call = _call_index(loop.body, "complete_decode_step_readback")
    assert forward < end < rb_call
    body = block.body
    launch = _call_index(body, "readback_ring.launch")
    finish = _call_index(body, "finish_deferred_decode_step")
    flush = _call_index(body, "flush_deferred_kv_to_host")
    begin = _call_index(body, "begin_deferred_decode_step")
    assert launch < finish < flush < begin
    assert isinstance(body[-1], ast.Return)
    call = next(c for c in ast.walk(body[finish]) if isinstance(c, ast.Call)
                and ast.unparse(c.func) == "finish_deferred_decode_step")
    assert [(k.arg, ast.unparse(k.value)) for k in call.keywords][0] == ("overlapped", "True")


def test_boundary_drains_the_deferred_step_before_the_planner():
    _, loop = _loop()
    boundary = next(n for n in loop.body if isinstance(n, ast.If)
                    and "deps.decision_interval" in ast.unparse(n.test))
    first = boundary.body[0]
    assert ast.unparse(first.test) == "_pending_step is not None"
    call = next(c for c in ast.walk(first) if isinstance(c, ast.Call)
                and ast.unparse(c.func) == "finish_deferred_decode_step")
    assert [(k.arg, ast.unparse(k.value)) for k in call.keywords] == [("overlapped", "False")]
    planner = _call_index(boundary.body, "deps.boundary_executor.page_boundary_fast")
    assert planner > 0


def test_every_deferred_teardown_exit_is_the_ordered_three_statement_exit():
    _, loop = _loop()
    exits = [
        n for n in ast.walk(loop) if isinstance(n, ast.If)
        and ast.unparse(n.test) in (
            "_finish != _DECODE_WAIT_COMPLETED",
            "_rb_control == _READBACK_SHUTDOWN",
        )
    ]
    assert len(exits) == 2
    for check in exits:
        assert ast.unparse(check.body[0]) == (
            "handle_decode_cohort_shutdown(deps, pending_async_task)"
        )
        assert isinstance(check.body[1], ast.Return)
        assert ast.unparse(check.body[1].value) == "(decode_uuids, batch)"
    shutdown_handler = next(
        n for n in ENGINE_TREE.body
        if isinstance(n, ast.FunctionDef) and n.name == "handle_decode_cohort_shutdown"
    )
    shutdown_src = ast.unparse(shutdown_handler)
    assert "deps.rank_sync.mark_cohort_shutdown_observed()" in shutdown_src
    assert "deps.quiesce_decode(" in shutdown_src


def test_loop_exit_with_a_step_still_deferred_raises():
    # The guard moved verbatim into finish_decode_round; the loop's tail must
    # hand it the live _pending_step so every exit still trips the raise.
    fn, loop = _loop()
    tail = [n for n in fn.body if n.lineno > loop.end_lineno]
    (finish_call,) = [
        n.value for n in tail
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
        and ast.unparse(n.value.func) == "finish_decode_round"
    ]
    wired = {kw.arg: ast.unparse(kw.value) for kw in finish_call.keywords}
    assert wired["pending_step"] == "_pending_step"
    finish = next(
        n for n in ast.walk(ENGINE_TREE)
        if isinstance(n, ast.FunctionDef) and n.name == "finish_decode_round"
    )
    guard = finish.body[0]
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "pending_step is not None"
    assert isinstance(guard.body[-1], ast.Raise)
    assert "DeferredTokenReadbackError" in ast.unparse(guard.body[-1])


def test_planner_and_input_rebuild_guard_on_unread_tokens():
    (dispatch,) = [
        n for n in ENGINE_TREE.body
        if isinstance(n, ast.FunctionDef) and n.name == "dispatch_page_boundary"
    ]
    assert ast.unparse(dispatch.body[1 if ast.get_docstring(dispatch) else 0]) == "require_decode_tokens_read('_page_boundary_fast')"
    (dispatch_call,) = [
        n for n in ast.walk(_engine_function("run_decoupled_gpu_decode"))
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "deps.boundary_executor.page_boundary_fast"
    ]
    assert [ast.unparse(kw.value) for kw in dispatch_call.keywords
            if kw.arg == "require_decode_tokens_read"] == ["lambda where: require_decode_tokens_read(deps, where)"]

    fn = _engine_function("rebuild_input_tokens")
    stmts = [s for s in fn.body if not (isinstance(s, ast.Expr)
                                        and isinstance(s.value, ast.Constant))]
    assert ast.unparse(stmts[0]) == "require_decode_tokens_read(deps, 'rebuild_input_tokens')"


def test_both_step_shapes_share_one_stop_implementation():
    fn, _ = _loop()
    rb = _readback_helper()
    off_loop = next(n for n in rb.body if isinstance(n, ast.For)
                    and ast.unparse(n.iter) == "enumerate(zip(batch, batch_sequences))")
    assert "apply_decode_row_token(deps, seq, token_id, i, local_iteration)" in ast.unparse(off_loop)
    consume = ast.unparse(_engine_function("consume_deferred_decode_tokens"))
    assert "apply_decode_row_token(deps," in consume
    # the stop checks live only in the shared helper now
    for scope in (fn, rb):
        assert not [c for c in ast.walk(scope) if isinstance(c, ast.Call)
                    and ast.unparse(c.func) == "CompletionHandler.should_stop_at_eos"]


def test_overlapped_drain_is_the_only_caller_without_device_sync():
    deferred_path = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "deferred_readback.py"
    deferred_tree = ast.parse(deferred_path.read_text())
    calls = [
        c for c in ast.walk(ENGINE_TREE) if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "wait_pending_kv_append_tasks"
        and any(k.arg == "device_sync" for k in c.keywords)
    ] + [
        c for c in ast.walk(deferred_tree) if isinstance(c, ast.Call)
        and ast.unparse(c.func) == "wait_pending_kv_append_tasks"
        and any(k.arg == "device_sync" for k in c.keywords)
    ]
    assert len(calls) == 1
    (kw,) = [k for k in calls[0].keywords if k.arg == "device_sync"]
    assert ast.unparse(kw.value) == "not overlapped"
    sig = _engine_function("wait_pending_kv_append_tasks").args
    defaults = dict(zip([a.arg for a in sig.kwonlyargs],
                        [ast.unparse(d) for d in sig.kw_defaults]))
    assert defaults["device_sync"] == "True"
