"""CPU checks for AS3.2b async-load finalize outcomes on KVCapacityEngine."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceStatus, Transition
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable


class _FakeSeq:
    def __init__(self, uuid: str, global_idx: int, *, assigned_rank: int = 0):
        self.uuid = uuid
        self.global_idx = global_idx
        self.assigned_rank = assigned_rank
        self.decode_dp_group = None
        self.status = SequenceStatus.PREFILLED
        self.gpu_pages_allocated = 0
        self.gpu_lookahead_pages = 0
        self.host_pages_allocated = 2
        self.current_context_length = 64
        self.prompt_length = 64
        self.decoded_length = 0
        self.kv_token_budget = 1024
        self.max_decode_length = 64
        self.eos_reached = False
        self.events = []
        self.input_ids = torch.tensor([1, 2, 3], dtype=torch.int64)
        self.decoded_tokens = torch.tensor([], dtype=torch.int64)

    def get_gpu_pages_for_initial_load(self, *, max_step_tokens, crossing_reserve_pages) -> int:
        assert (max_step_tokens, crossing_reserve_pages) == (1, 0)
        return 2

    def grant_gpu_pages(self, pages: int, *, initial: bool = False) -> None:
        self.gpu_pages_allocated = int(pages)

    def validate_metadata(self, context: str) -> None:
        return None

    def log_event(self, event, rank: int, detail: str = "") -> None:
        self.events.append((event, rank, detail))

    def transition_to(self, new_status, *, edge=None, rank=None) -> None:
        self.status = new_status


class _FakePool:
    def __init__(self, seqs):
        self._seqs = {seq.uuid: seq for seq in seqs}

    def get_sequence(self, uuid: str):
        return self._seqs.get(uuid)

    def plan_transitions(self, uuids, to):
        transitions, missing = [], []
        for uuid in uuids:
            seq = self._seqs.get(uuid)
            if seq is None:
                missing.append(uuid)
            elif seq.status != to and seq.status != SequenceStatus.COMPLETED:
                transitions.append(Transition(uuid, to))
        return tuple(transitions), tuple(missing)

    def apply(self, plan):
        for transition in plan.transitions:
            self._seqs[transition.uuid].transition_to(transition.to)
        return ()


def _make_ctx(pool: _FakePool, seq_table: SequenceTable) -> DecodePhaseContext:
    rank_ctx = RankContext(
        rank=0, world_size=1, local_rank=0, local_world_size=1, decode_group_size=1
    )
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0,
            world_size=1,
            local_rank=0,
            local_world_size=1,
            rank_ctx=rank_ctx,
            attn_tp_size=1,
            device=torch.device("cpu"),
            page_size=64,
            enable_prefix_cache=False,
            enable_host_kv_eviction=False,
            host_kv_chunk_size=64,
        ),
        sched=SchedulingState(pool=pool, seq_table=seq_table, trajectories=None),
        gpu_kv=None,
        host_view=None,
        core_engine=None,
        gpu_resident=GpuResidencySet(),
        prefix_coordinator=None,
        prefix_runtime=None,
        chunk_sizer=None,
        parallel_manager=None,
    )


def test_finalize_async_load_clears_channel_and_stamps_row_epoch():
    seq_a = _FakeSeq("a", 10)
    pool = _FakePool([seq_a])
    seq_table = SequenceTable()
    seq_table.bind("a", 7)
    channel = DecodeRoundAsyncChannel()
    channel.hold_async_load_tensors("tensors")
    ctx = _make_ctx(pool, seq_table)
    query_book = {7: SimpleNamespace(sequence_id=10)}

    def on_complete() -> None:
        channel.clear_async_load_tensors()

    engine = KVCapacityEngine(seq_table=seq_table, async_dma=channel)
    uuids, batch = engine._finalize_async_load_minimal(
        ctx,
        object(),
        ["a"],
        [7],
        [10],
        [],
        [],
        object(),
        query_book,
        on_complete,
    )
    seq_table.bump_row_epoch()

    assert (uuids, batch) == (["a"], [7])
    assert seq_table.row_epoch == 1
    assert channel.async_load_tensors is None
    assert seq_a.status == SequenceStatus.IN_DECODE
    assert seq_a.gpu_pages_allocated == 2
    assert "a" in ctx.gpu_resident
    entry = query_book[7]
    assert entry.encoded["input_ids"] is seq_a.input_ids
    assert entry.decoded_tokens is seq_a.decoded_tokens
    assert entry.kv_token_budget == seq_a.kv_token_budget


def test_finalize_async_load_failure_before_clear_keeps_tensors():
    pool = _FakePool([])
    seq_table = SequenceTable()
    channel = DecodeRoundAsyncChannel()
    tensors = object()
    channel.hold_async_load_tensors(tensors)
    ctx = _make_ctx(pool, seq_table)

    engine = KVCapacityEngine(seq_table=seq_table, async_dma=channel)
    with pytest.raises(RuntimeError, match="invalid async-load pending UUIDs"):
        engine._finalize_async_load_minimal(
            ctx,
            object(),
            ["missing"],
            [],
            [],
            [],
            [],
            object(),
            {},
            channel.clear_async_load_tensors,
        )

    assert channel.async_load_tensors == (tensors,)
    assert seq_table.row_epoch == 0


def test_finalize_async_load_failure_after_clear_keeps_the_clear():
    seq_a = _FakeSeq("a", 10)
    pool = _FakePool([seq_a])
    seq_table = SequenceTable()
    seq_table.bind("a", 0)
    channel = DecodeRoundAsyncChannel()
    channel.hold_async_load_tensors(object())
    ctx = _make_ctx(pool, seq_table)

    engine = KVCapacityEngine(seq_table=seq_table, async_dma=channel)
    # Validation + on_async_load_complete succeed for "a", then sorting fails
    # because "dangling" in current_decode_uuids is absent from the pool.
    with pytest.raises(AttributeError):
        engine._finalize_async_load_minimal(
            ctx,
            object(),
            ["a"],
            [0],
            [10],
            ["dangling"],
            [],
            object(),
            {},
            channel.clear_async_load_tensors,
        )

    assert channel.async_load_tensors is None
    assert seq_table.row_epoch == 0


def test_finalize_async_load_with_empty_channel():
    pool = _FakePool([])
    seq_table = SequenceTable()
    channel = DecodeRoundAsyncChannel()
    ctx = _make_ctx(pool, seq_table)

    engine = KVCapacityEngine(seq_table=seq_table, async_dma=channel)
    uuids, batch = engine._finalize_async_load_minimal(
        ctx,
        object(),
        [],
        [],
        [],
        [],
        [],
        object(),
        {},
        channel.clear_async_load_tensors,
    )

    assert (uuids, batch) == ([], [])
    assert channel.async_load_tensors is None
