"""Direct CPU tests for completion usage accounting through CompletionOutlet."""

from queue import SimpleQueue
from types import SimpleNamespace

import torch

from batchgen.worker.state.query_slots import release_query_book_slot
from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore


class _CPUSlotReleaser:
    @staticmethod
    def _release_completed_trajectory_slot(ctx, trajectory_slot):
        if trajectory_slot is not None:
            ctx.sched.trajectories.trajectory_book.release(trajectory_slot)

    @staticmethod
    def _release_completed_slot_index(ctx, seq, uuid, query_book):
        seq.release_buffer_slot()
        release_query_book_slot(uuid, query_book=query_book, table=ctx.sched.seq_table)


class _TrajectoryBook:
    """Completion-path view of the unified trajectory book."""

    def __init__(self, generated=None):
        self._generated = dict(generated or {})
        self._slots = {uuid: slot for slot, uuid in enumerate(self._generated)}
        self.released = []

    def has_sequence(self, uuid):
        return uuid in self._slots

    def slot_for(self, uuid):
        return self._slots[uuid]

    def generated_tokens(self, slot):
        uuid = next(u for u, s in self._slots.items() if s == slot)
        return torch.tensor(self._generated[uuid], dtype=torch.int32)

    def release(self, slot):
        self.released.append(slot)

    def reservation_total_capacity(self, _ctx_len):
        return 16

    def reservation_free_count(self, _ctx_len):
        return 16

    free_page_count = 16
    active_count = 0
    largest_free_extent_pages = 16


def _make_outlet(
    seq,
    *,
    generated=None,
    bound=None,
    query_book=None,
    tokenizer=None,
    eos_token_ids=frozenset(),
    pad_token_id=0,
    response_queue=None,
    prefix_states=None,
):
    seq_table = SequenceTable()
    for uuid, local_idx in (bound or {}).items():
        seq_table.bind(uuid, local_idx)
    traj = TrajectoryStore()
    traj.trajectory_book = _TrajectoryBook(generated)
    rank_ctx = RankContext(
        rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
    )
    decode_ctx = SimpleNamespace(
        facts=SimpleNamespace(rank=0, world_size=1, rank_ctx=rank_ctx),
        sched=SimpleNamespace(
            pool=SimpleNamespace(get_sequence=lambda uuid: seq if uuid == seq.uuid else None),
            seq_table=seq_table,
            trajectories=traj,
            prefix=SimpleNamespace(prefix_sequence_states=dict(prefix_states or {})),
        ),
    )
    obs = SimpleNamespace(_maybe_emit_prefix_drain_metric=lambda _ctx: None)
    outlet = CompletionOutlet(
        decode_ctx=decode_ctx,
        completion_ctx=CompletionContext(
            eos_token_ids=frozenset(eos_token_ids),
            model_context_length=4096,
            rank=0,
        ),
        query_book=query_book if query_book is not None else {},
        tokenizer=tokenizer,
        pad_token_id=pad_token_id,
        detokenization_include_special_tokens=False,
        response_queue=response_queue,
        kv_capacity_engine=_CPUSlotReleaser(),
        step_observability_engine=obs,
    )
    return outlet, traj


def test_report_completion_keeps_original_prompt_length_after_reentry():
    seq = SequenceEntry(
        "reentered",
        global_idx=7,
        prompt_length=100,
        max_decode_length=512,
    )
    seq.prompt_length = 228
    seq.decoded_length = 128
    seq.eos_reached = True
    seq.status = SequenceStatus.COMPLETED

    response_queue = SimpleQueue()
    outlet, _ = _make_outlet(seq, response_queue=response_queue)

    outlet.report_completion(seq.uuid, gathered_text="answer")
    items = []
    while not response_queue.empty():
        items.append(response_queue.get())
    result = next(item for item in items if item["type"] == "completion")

    assert result["prompt_length"] == 100
    assert result["decoded_length"] == 128
    assert result["finish_reason"] == "stop"


def test_gather_completed_tokens_decodes_through_the_stop_token(monkeypatch):
    """The stop token goes to decode with the completion; the tokenizer's
    skip_special_tokens=True drops it (GLM's <|user|> is special)."""
    seq = SequenceEntry(
        "stopped",
        global_idx=9,
        prompt_length=10,
        max_decode_length=32,
    )
    seq.decoded_length = 2
    seq.assigned_rank = 0

    class Tokenizer:
        def decode(self, token_ids, *, skip_special_tokens):
            assert token_ids == [42, 154827]
            assert skip_special_tokens is True
            return "answer"

    outlet, _ = _make_outlet(
        seq,
        generated={seq.uuid: [42, 154827]},
        bound={seq.uuid: 0},
        query_book={0: SimpleNamespace()},
        tokenizer=Tokenizer(),
        eos_token_ids={154820, 154827, 154829},
        pad_token_id=154820,
    )

    def gather(output, local):
        output[0] = local

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)

    assert outlet.gather_completed_tokens([seq.uuid]) == {seq.uuid: "answer"}


def test_report_completion_fallback_decodes_through_the_stop_token():
    seq = SequenceEntry(
        "local-fallback",
        global_idx=11,
        prompt_length=10,
        max_decode_length=32,
    )
    seq.decoded_length = 2
    seq.eos_reached = True
    seq.status = SequenceStatus.COMPLETED

    class Tokenizer:
        def decode(self, token_ids, *, skip_special_tokens):
            assert token_ids == [42, 154827]
            assert skip_special_tokens is True
            return "answer"

    response_queue = SimpleQueue()
    outlet, traj = _make_outlet(
        seq,
        generated={seq.uuid: [42, 154827]},
        tokenizer=Tokenizer(),
        eos_token_ids={154820, 154827, 154829},
        pad_token_id=154820,
        response_queue=response_queue,
    )

    outlet.report_completion(seq.uuid)

    items = []
    while not response_queue.empty():
        items.append(response_queue.get())
    completion = next(item for item in items if item["type"] == "completion")
    assert completion["text"] == "answer"
    # Completion is the single release point of the trajectory reservation.
    assert traj.trajectory_book.released == [0]
