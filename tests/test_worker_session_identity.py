"""Agent-session identity reaches the worker's SequenceEntry and its completion.

A /v1/turns request carries traj_id / session_id / parent_session_id in its
admit entry. The worker stores them next to batch_id, logs them on the owning
rank at admission and at completion, and its completion item reports the
prompt tokens the last prefill took from cache (gathered from the owning rank,
since rank 0 publishes every completion) and the wall-clock admit/complete
stamps the server uses for per-turn overhead.

The tests drive the real admission and completion modules directly —
``batchgen.worker.admission.intake.IntakePolicy`` and
``batchgen.worker.completion.CompletionOutlet`` — with direct single-writer
state owners (CPU-importable, no BatchGenWorker involved).
"""

import logging
import queue
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from batchgen.worker.state.query_slots import release_query_book_slot
from batchgen.sequence import SequenceBatch, SequenceStatus
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.admission.plan import StatusEdge, Transition, TransitionPlan, apply_or_raise
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore

# What the other rank contributes to the next all_gather_object.
_PEER = {"payload": {}}
_DIST_OVERRIDE = {"fn": None}


def _all_gather_object(output, local):
    if _DIST_OVERRIDE["fn"] is not None:
        return _DIST_OVERRIDE["fn"](output, local)
    output[0] = local
    output[1] = _PEER["payload"]


def _ids(length):
    return np.zeros(length, dtype=np.int32)


class _StubTokenizer:
    def decode(self, token_ids, *, skip_special_tokens=True):
        return "answer"


class _StubTrajectoryBook:
    def has_sequence(self, uuid):
        return False

    def slot_for(self, uuid):
        return 0

    def generated_tokens(self, slot):
        return torch.tensor([1, 2, 3], dtype=torch.int32)


class _Worker:
    world_size = 2
    max_input_length = 1 << 20
    max_decoding_length = 64

    def __init__(self, rank, owner_rank=0, attn_tp_size=1):
        self.rank = rank
        self.owner_rank = owner_rank
        self.parallel_manager = SimpleNamespace(attn_tp_size=attn_tp_size)
        self.global_batch = SequenceBatch()
        self.decode_state = DecodeRuntimeState()
        self.rank_ctx = RankContext(
            rank=rank,
            world_size=self.world_size,
            local_rank=rank % self.world_size,
            local_world_size=self.world_size,
            decode_group_size=attn_tp_size,
        )
        self.seq_table = SequenceTable()
        self._traj = TrajectoryStore()
        self._traj.trajectory_book = _StubTrajectoryBook()
        self._prefix = PrefixReuseState(rank=rank, world_size=self.world_size)
        self.query_book = {}
        self._response_queue = queue.Queue() if rank == 0 else None
        self.tokenizer = _StubTokenizer()
        self.eos_token_ids = frozenset()
        self.pad_token_id = 0
        self.detokenization_include_special_tokens = False
        self.model_context_length = 4096

    def _admit_sequences_from_message(self, msg: dict) -> None:
        IntakePolicy.admit_sequences_from_message(
            None,
            msg,
            rank_ctx=self.rank_ctx,
            pool=self.global_batch,
            seq_table=self.seq_table,
            traj_store=self._traj,
            prefix_reuse=self._prefix,
            decode_state=self.decode_state,
            model_context_length=self.model_context_length,
            bind_prompts=self._bind_admitted_prompts,
            build_local_query_book=self._build_local_query_book_for_admitted,
        )

    def _outlet(self) -> CompletionOutlet:
        decode_ctx = SimpleNamespace(
            facts=SimpleNamespace(
                rank=self.rank,
                world_size=self.world_size,
                rank_ctx=self.rank_ctx,
            ),
            sched=SimpleNamespace(
                pool=self.global_batch,
                seq_table=self.seq_table,
                trajectories=self._traj,
                prefix=self._prefix,
            ),
        )
        return CompletionOutlet(
            decode_ctx=decode_ctx,
            completion_ctx=CompletionContext(
                eos_token_ids=self.eos_token_ids,
                model_context_length=self.model_context_length,
                rank=self.rank,
            ),
            query_book=self.query_book,
            tokenizer=self.tokenizer,
            pad_token_id=self.pad_token_id,
            detokenization_include_special_tokens=self.detokenization_include_special_tokens,
            response_queue=self._response_queue,
            kv_capacity_engine=SimpleNamespace(
                _release_completed_trajectory_slot=lambda ctx, slot: (
                    ctx.sched.trajectories.trajectory_book.release(slot)
                    if slot is not None
                    else None
                ),
                _release_completed_slot_index=lambda ctx, seq, uuid, query_book: (
                    seq.release_buffer_slot(),
                    release_query_book_slot(uuid, query_book=query_book, table=ctx.sched.seq_table),
                ),
            ),
            step_observability_engine=SimpleNamespace(
                _maybe_emit_prefix_drain_metric=lambda _ctx: None
            ),
        )

    def _gather_completed_tokens(self, completed_uuids):
        orig = torch.distributed.all_gather_object
        torch.distributed.all_gather_object = _all_gather_object
        try:
            return self._outlet().gather_completed_tokens(completed_uuids)
        finally:
            torch.distributed.all_gather_object = orig

    def _report_completion(self, uuid, gathered_text=None):
        orig_pub = self._traj.publish_pool_capacity
        self._traj.publish_pool_capacity = lambda **_: None
        try:
            self._outlet().report_completion(uuid, gathered_text=gathered_text)
        finally:
            self._traj.publish_pool_capacity = orig_pub

    def _bind_admitted_prompts(self, uuids, prompt_ids):
        for uuid, token_ids in zip(uuids, prompt_ids):
            seq = self.global_batch.get_sequence(uuid)
            seq.prompt_length = int(token_ids.numel())
            seq.original_prompt_length = seq.prompt_length
            seq.assigned_rank = self.owner_rank

    def _update_config_after_tokenization(self):
        pass

    def _build_local_query_book_for_admitted(self, uuids):
        pass

    def _publish_trajectory_pool_capacity(self):
        pass

    def _maybe_emit_prefix_drain_metric(self):
        pass

    def _get_finish_reason(self, seq):
        return "stop"

    def _trajectory_decoded_tokens(self, seq):
        return [1, 2, 3]

    def _decode_tokens_to_string(self, tokens):
        return "answer"


_TURN_ENTRY = {
    "request_id": "turn_abc",
    "input_ids": _ids(40),
    "batch_id": "turn_abc",
    "max_tokens": 16,
    "traj_id": "traj-1",
    "session_id": "sess-sub",
    "parent_session_id": "sess-main",
}


_EDGE_FOR = {
    SequenceStatus.IN_PREFILL: StatusEdge.PREFILL,
    SequenceStatus.PREFILLED: StatusEdge.PREFILL,
    SequenceStatus.IN_DECODE: StatusEdge.DECODE_ENTRY,
    SequenceStatus.ON_HOLD: StatusEdge.BOUNDARY,
    SequenceStatus.EVICTED: StatusEdge.BOUNDARY,
    SequenceStatus.COMPLETED: StatusEdge.COMPLETION,
}


def _move(batch, uuid, status):
    """Move one sequence through ``SequenceBatch.apply``; a rejection raises."""
    apply_or_raise(batch, TransitionPlan(_EDGE_FOR[status], (Transition(uuid, status),)))


def _complete(worker, uuid):
    for status in (SequenceStatus.IN_PREFILL, SequenceStatus.PREFILLED,
                   SequenceStatus.COMPLETED):
        _move(worker.global_batch, uuid, status)


def test_admit_stores_the_identity_next_to_batch_id(caplog):
    worker = _Worker(rank=0)
    before = time.time()
    with caplog.at_level(logging.INFO):
        worker._admit_sequences_from_message({"entries": [
            _TURN_ENTRY,
            {"request_id": "r@batch_1", "input_ids": _ids(12), "batch_id": "batch_1",
             "max_tokens": 64},
        ]})
    turn = worker.global_batch.get_sequence("turn_abc")
    assert (turn.batch_id, turn.traj_id, turn.session_id, turn.parent_session_id) == (
        "turn_abc", "traj-1", "sess-sub", "sess-main")
    assert before <= turn.admitted_at <= time.time()
    batch = worker.global_batch.get_sequence("r@batch_1")
    assert (batch.traj_id, batch.session_id, batch.parent_session_id) == (None, None, None)
    admits = [r.getMessage() for r in caplog.records if "[SESSION] admit" in r.getMessage()]
    assert admits == [
        "[SESSION] admit request=turn_abc traj=traj-1 session=sess-sub "
        "parent=sess-main prompt_tokens=40 rank=0"
    ]


def test_only_the_owning_rank_logs_the_identity(caplog):
    worker = _Worker(rank=1, owner_rank=0)
    with caplog.at_level(logging.INFO):
        worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
    assert worker.global_batch.get_sequence("turn_abc").session_id == "sess-sub"
    assert not [r for r in caplog.records if "[SESSION]" in r.getMessage()]


def test_gather_brings_the_owners_cached_tokens_to_rank_zero():
    """Rank 0 does not own the sequence; the owner (rank 1) reports 24 cached."""
    worker = _Worker(rank=0, owner_rank=1)
    worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
    _PEER["payload"] = {"turn_abc": ("from owner", 24)}
    try:
        texts = worker._gather_completed_tokens(["turn_abc"])
    finally:
        _PEER["payload"] = {}
    assert texts == {"turn_abc": "from owner"}
    assert worker.global_batch.get_sequence("turn_abc").prefix_cached_tokens == 24


def test_owner_reads_cached_tokens_from_its_prefix_state():
    worker = _Worker(rank=0, owner_rank=0)
    worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
    seq = worker.global_batch.get_sequence("turn_abc")
    worker.seq_table.bind("turn_abc", 0)
    worker.query_book[0] = object()
    worker._prefix.prefix_sequence_states[seq.global_idx] = SimpleNamespace(
        compute_cached_tokens=32
    )
    assert worker._gather_completed_tokens(["turn_abc"]) == {"turn_abc": "answer"}
    assert seq.prefix_cached_tokens == 32


def test_completion_reports_cached_computed_and_stamps(caplog):
    worker = _Worker(rank=0)
    worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
    seq = worker.global_batch.get_sequence("turn_abc")
    seq.prefix_cached_tokens = 32
    seq.decoded_length = 5
    _complete(worker, "turn_abc")
    with caplog.at_level(logging.INFO):
        worker._report_completion("turn_abc", gathered_text="answer")
    item = worker._response_queue.get_nowait()
    assert item["request_id"] == "turn_abc"
    assert (item["cached_tokens"], item["computed_tokens"]) == (32, 8)
    assert item["admitted_at"] == seq.admitted_at
    assert item["admitted_at"] <= item["completed_at"] <= time.time()
    done = [r.getMessage() for r in caplog.records if "[SESSION] complete" in r.getMessage()]
    assert done == [
        "[SESSION] complete request=turn_abc traj=traj-1 session=sess-sub "
        "parent=sess-main prompt_tokens=40 cached_tokens=32 computed_tokens=8 "
        "decoded_tokens=5 rank=0"
    ]


def test_batch_completion_without_prefix_cache_reports_zero_cached():
    worker = _Worker(rank=0)
    worker._admit_sequences_from_message({"entries": [
        {"request_id": "r@batch_1", "input_ids": _ids(12), "batch_id": "batch_1",
             "max_tokens": 64},
    ]})
    _complete(worker, "r@batch_1")
    worker._report_completion("r@batch_1", gathered_text="answer")
    item = worker._response_queue.get_nowait()
    assert (item["cached_tokens"], item["computed_tokens"]) == (0, 12)


def _bind_locally(worker, uuid, cached=None):
    """Hold ``uuid`` in this rank's local maps; ``cached`` is its prefix state."""
    seq = worker.global_batch.get_sequence(uuid)
    worker.seq_table.bind(uuid, 0)
    worker.query_book[0] = object()
    if cached is not None:
        worker._prefix.prefix_sequence_states[seq.global_idx] = SimpleNamespace(
            compute_cached_tokens=cached)
    return seq


def _g2_group():
    """World 2, G=2: both ranks serve group 0; rank 0 is its host-KV leader.

    The follower holds the sequence too, but its prefix state was never
    populated (the leader drives prefix lookups), so it would report 0.
    """
    workers = []
    for rank in (0, 1):
        worker = _Worker(rank=rank, owner_rank=0, attn_tp_size=2)
        worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
        seq = _bind_locally(worker, "turn_abc", cached=24 if rank == 0 else None)
        seq.decode_dp_group = 0
        workers.append(worker)
    return workers


def _gather_on_all_ranks(workers, uuids):
    """Run the collective on every rank: each sees all ranks' payloads in order."""
    payloads = {}

    def capture(rank):
        def gather(output, local):
            payloads[rank] = local
        return gather

    original = _DIST_OVERRIDE["fn"]
    try:
        for worker in workers:
            _DIST_OVERRIDE["fn"] = capture(worker.rank)
            worker._gather_completed_tokens(uuids)
        results = []
        for worker in workers:
            def replay(output, local):
                for rank in range(len(output)):
                    output[rank] = payloads[rank]
            _DIST_OVERRIDE["fn"] = replay
            results.append(worker._gather_completed_tokens(uuids))
        return results
    finally:
        _DIST_OVERRIDE["fn"] = original


def test_g2_follower_does_not_overwrite_the_leaders_cached_tokens():
    workers = _g2_group()
    texts = _gather_on_all_ranks(workers, ["turn_abc"])
    assert texts == [{"turn_abc": "answer"}] * 2
    assert [w.global_batch.get_sequence("turn_abc").prefix_cached_tokens
            for w in workers] == [24, 24]


def test_g2_only_the_host_kv_leader_contributes_a_cached_count():
    leader, follower = _g2_group()
    seen = {}
    original = _DIST_OVERRIDE["fn"]

    def record(output, local):
        seen["local"] = local
        output[0] = output[1] = {}

    _DIST_OVERRIDE["fn"] = record
    try:
        follower._gather_completed_tokens(["turn_abc"])
    finally:
        _DIST_OVERRIDE["fn"] = original
    assert seen["local"] == {"turn_abc": ("answer", None)}


def test_disagreeing_owner_counts_for_one_uuid_raise():
    worker = _Worker(rank=0, owner_rank=0)
    worker._admit_sequences_from_message({"entries": [_TURN_ENTRY]})
    _bind_locally(worker, "turn_abc", cached=24)
    _PEER["payload"] = {"turn_abc": ("answer", 30)}
    try:
        with pytest.raises(RuntimeError, match="disagree between host-KV owners"):
            worker._gather_completed_tokens(["turn_abc"])
    finally:
        _PEER["payload"] = {}
