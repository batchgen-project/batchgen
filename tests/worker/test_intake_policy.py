"""Context-built CPU unit tests for ``IntakePolicy`` (zero stand-in worker)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from batchgen.sequence import SequenceBatch, SequenceStatus
from batchgen.worker.admission.intake import (
    IntakeContext,
    IntakePolicy,
    admitted_prompt_ids,
)


class _FakeTrajectoryBook:
    def __init__(self, *, fail_on_write_slot=None):
        self._records = {}
        self.written = {}
        self.released = []
        self._next_slot = 0
        self._fail_on_write_slot = fail_on_write_slot

    def bind_batch(self, sequence_ids, reserved_tokens):
        slots = []
        for uuid, tokens in zip(sequence_ids, reserved_tokens):
            slot = self._next_slot
            self._next_slot += 1
            self._records[slot] = (uuid, tokens)
            slots.append(slot)
        return slots

    def write_prompt(self, slot, token_ids):
        if self._fail_on_write_slot is not None and slot == self._fail_on_write_slot:
            raise RuntimeError("simulated book write failure")
        self.written[slot] = token_ids.clone()

    def release(self, slot):
        self.released.append(slot)
        self._records.pop(slot, None)


def _ctx(pool, *, rank: int = 0, world_size: int = 1, model_context_length: int = 16, book=None):
    rearmed = []
    return IntakeContext(
        rank=rank,
        world_size=world_size,
        device="cpu",
        pool=pool,
        seq_table=SimpleNamespace(),
        traj=SimpleNamespace(trajectory_book=book),
        prefix=SimpleNamespace(rearm_drain_metric=lambda: rearmed.append(1), _rearmed=rearmed),
        model_context_length=model_context_length,
    )


def test_admit_sequences_from_message_validates_max_tokens_fail_fast():
    pool = SequenceBatch()
    ctx = _ctx(pool)
    msg = {
        "entries": [
            {"request_id": "r1", "input_ids": np.array([1, 2], dtype=np.int32), "max_tokens": 4},
            {"request_id": "r2", "input_ids": np.array([3, 4], dtype=np.int32)},
        ]
    }
    with pytest.raises(ValueError, match="r2"):
        IntakePolicy.admit_sequences_from_message(
            ctx,
            msg,
            bind_prompts=lambda _u, _p: None,
            update_group_uuids=lambda _u: None,
            update_max_input_length=lambda _m: None,
            build_local_query_book=lambda _u: None,
        )
    assert len(pool) == 0


def test_plan_and_bind_admitted_prompts_rejects_over_context_and_binds_valid():
    pool = SequenceBatch()
    book = _FakeTrajectoryBook()
    ctx = _ctx(pool, rank=0, model_context_length=8, book=book)

    msg = {
        "entries": [
            {"request_id": "ok-1", "input_ids": np.array([1, 2, 3], dtype=np.int32), "max_tokens": 10},
            {"request_id": "too-long", "input_ids": np.arange(8, dtype=np.int32), "max_tokens": 4},
            {"request_id": "ok-2", "input_ids": np.array([4, 5], dtype=np.int32), "max_tokens": 4},
        ]
    }
    queue_msgs = []
    publishes = []
    stamped = []
    ranked = []
    grouped = []
    group_uuids = []
    max_inputs = []
    built_local = []

    def _bind(uuids, prompt_ids):
        IntakePolicy.bind_admitted_prompts(
            ctx,
            uuids,
            prompt_ids,
            response_queue=SimpleNamespace(put=queue_msgs.append),
            publish_capacity=lambda: publishes.append(1),
            prefill_prefix_pool_enabled=lambda: True,
            stamp_prefix_prefill_order=stamped.extend,
            assign_ranks=ranked.extend,
            assign_decode_dp_groups=grouped.extend,
        )

    outcome = IntakePolicy.admit_sequences_from_message(
        ctx,
        msg,
        bind_prompts=_bind,
        update_group_uuids=group_uuids.extend,
        update_max_input_length=max_inputs.append,
        build_local_query_book=built_local.extend,
    )
    assert outcome is not None
    assert outcome.new_uuids == ("ok-1", "too-long", "ok-2")
    assert outcome.max_prompt_length == 3
    assert pool.get_sequence("too-long") is None
    assert len(queue_msgs) == 1
    assert queue_msgs[0]["request_id"] == "too-long"
    assert queue_msgs[0]["error"]["code"] == "context_length_exceeded"

    seq1 = pool.get_sequence("ok-1")
    seq2 = pool.get_sequence("ok-2")
    assert seq1 is not None and seq1.prompt_length == 3 and seq1.max_decode_length == 5
    assert seq2 is not None and seq2.prompt_length == 2 and seq2.max_decode_length == 4
    assert seq1.input_ids is None and seq1.decoded_tokens is None
    assert stamped == ["ok-1", "ok-2"]
    assert ranked == ["ok-1", "ok-2"]
    assert grouped == ["ok-1", "ok-2"]
    assert len(publishes) == 1
    assert max_inputs == [3]
    assert built_local == ["ok-1", "too-long", "ok-2"]


def test_bind_admitted_prompts_rolls_back_reserved_slots_on_write_failure():
    pool = SequenceBatch()
    book = _FakeTrajectoryBook(fail_on_write_slot=1)
    ctx = _ctx(pool, rank=0, model_context_length=16, book=book)

    entries = [
        {"request_id": "a", "input_ids": np.array([1, 2], dtype=np.int32), "max_tokens": 4},
        {"request_id": "b", "input_ids": np.array([3, 4], dtype=np.int32), "max_tokens": 4},
    ]
    with pytest.raises(RuntimeError, match="simulated book write failure"):
        IntakePolicy.admit_sequences_from_message(
            ctx,
            {"entries": entries},
            bind_prompts=lambda uuids, pids: IntakePolicy.bind_admitted_prompts(
                ctx,
                uuids,
                pids,
                response_queue=None,
                publish_capacity=lambda: None,
                prefill_prefix_pool_enabled=lambda: False,
                stamp_prefix_prefill_order=lambda _u: None,
                assign_ranks=None,
                assign_decode_dp_groups=None,
            ),
            update_group_uuids=lambda _u: None,
            update_max_input_length=lambda _m: None,
            build_local_query_book=lambda _u: None,
        )
    assert book.released == [0, 1]
    assert book._records == {}


def test_bind_admitted_prompts_neither_tokenizes_nor_runs_a_collective():
    intake_src = Path(__file__).parents[2] / "batchgen" / "worker" / "admission" / "intake.py"
    tree = ast.parse(intake_src.read_text(), filename=str(intake_src))
    (method,) = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "bind_admitted_prompts"
    ]
    names = {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(method)
        if isinstance(node, (ast.Attribute, ast.Name))
    }
    assert not names & {"tokenizer", "dist", "all_gather_object", "broadcast_object_list"}


def test_pack_decode_dp_groups_refuses_ownerless_evicted_reentry():
    pool = SequenceBatch()
    ctx = _ctx(pool, rank=0, world_size=2)
    evicted = SimpleNamespace(
        uuid="ev-1",
        status=SequenceStatus.EVICTED,
        evicted_from_dp_group=None,
        evicted_token_ids=None,
        prompt_length=16,
    )
    with pytest.raises(RuntimeError, match="has no recorded serve group"):
        IntakePolicy.pack_decode_dp_groups_for_sharing(
            ctx,
            [evicted],
            num_dp=2,
            profile=None,
            page_tokens=16,
            chunk_tokens=64,
            trajectory_tokens=lambda seq, length=None: torch.zeros(length, dtype=torch.int32),
        )


def test_admitted_prompt_ids_shares_memory_and_rejects_wrong_dtype():
    arr = np.array([10, 20, 30], dtype=np.int32)
    tensor = admitted_prompt_ids({"request_id": "r1", "input_ids": arr})
    assert tensor.dtype == torch.int32
    assert tensor.data_ptr() == arr.ctypes.data

    with pytest.raises(TypeError, match="1-D int32 numpy array"):
        admitted_prompt_ids({"request_id": "r2", "input_ids": np.array([1, 2], dtype=np.int64)})


def test_admit_sequences_from_message_direct_owners_without_callbacks():
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.prefix_reuse_state import PrefixReuseState
    from batchgen.worker.rank_context import RankContext
    from batchgen.worker.state.sequence_table import SequenceTable
    from batchgen.worker.state.trajectory_store import TrajectoryStore

    pool = SequenceBatch()
    book = _FakeTrajectoryBook()
    book.reservation_total_capacity = lambda _m: 8
    book.reservation_free_count = lambda _m: 6
    book.free_page_count = 6
    book.active_count = 2
    book.largest_free_extent_pages = 6

    traj = TrajectoryStore()
    traj.trajectory_book = book
    prefix = PrefixReuseState()
    prefix.mark_drain_metric_emitted()
    decode_state = DecodeRuntimeState()
    seq_table = SequenceTable()
    query_book = {}
    rank_ctx = RankContext(
        rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
    )
    queue_msgs = []
    max_inputs = []

    msg = {
        "entries": [
            {
                "request_id": "d1",
                "input_ids": np.array([1, 2, 3], dtype=np.int32),
                "max_tokens": 5,
                "sampling_params": {"logprobs_k": 2},
            },
            {
                "request_id": "d2",
                "input_ids": np.array([4, 5], dtype=np.int32),
                "max_tokens": 4,
            },
        ]
    }
    outcome = IntakePolicy.admit_sequences_from_message(
        None,
        msg,
        rank_ctx=rank_ctx,
        pool=pool,
        seq_table=seq_table,
        traj_store=traj,
        prefix_reuse=prefix,
        decode_state=decode_state,
        query_book=query_book,
        response_queue=SimpleNamespace(put=queue_msgs.append),
        model_context_length=16,
        assign_ranks=lambda uuids: [pool.assign_rank(u, 0) for u in uuids],
        on_max_input_length=max_inputs.append,
    )
    assert outcome is not None
    assert outcome.new_uuids == ("d1", "d2")
    assert outcome.max_prompt_length == 3
    assert prefix.prefix_drain_metric_emitted is False
    assert decode_state.group_uuids == {"d1", "d2"}
    assert decode_state.batch_logprobs is not None and "d1" in decode_state.batch_logprobs
    assert "d2" not in decode_state.batch_logprobs
    assert set(seq_table.uuid_to_local) == {"d1", "d2"}
    assert len(query_book) == 2
    assert max_inputs == [3]
    assert any(m["type"] == "trajectory_pool_capacity" for m in queue_msgs)
