"""Direct CPU tests for ``TrajectoryStore`` frontier hook and direct-owner helpers."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from batchgen.worker.state.query_book import QueryBook
from batchgen.sequence import SequenceBatch, SequenceEntry
from batchgen.worker import kda_lifecycle
from batchgen.worker.rank_context import RankContext
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore


def test_trajectory_store_frontier_eviction_hook_returns_committer_hook():
    store = TrajectoryStore()
    assert store.trajectory_frontier_eviction_hook() is None

    hook = object()
    store.trajectory_frontier_committer = SimpleNamespace(
        on_prefix_pages_released=hook
    )
    assert store.trajectory_frontier_eviction_hook() is hook


def test_trajectory_store_tokens_append_and_sync_seq_metadata():
    traj = TrajectoryStore()
    book = QueryBook(capacity_bytes=64 * 4, page_tokens=16)
    traj.trajectory_book = book
    pool = SequenceBatch()
    table = SequenceTable()
    seq = SequenceEntry(uuid="u0", global_idx=0, prompt_length=3, max_decode_length=8)
    pool.add_sequence(seq)
    local_idx = table.bind("u0")
    (slot,) = book.bind_batch(["u0"], [16])
    book.write_prompt(slot, torch.tensor([10, 20, 30], dtype=torch.int32))

    assert traj.slot_for_sequence(seq) == slot
    assert traj.tokens(seq, length=3).tolist() == [10, 20, 30]
    assert traj.tokens(seq, length=3, dtype=torch.int64).dtype == torch.int64

    traj.append_token_for_seq(seq, 40)
    traj.append_tokens_for_batch(
        [local_idx],
        torch.tensor([50], dtype=torch.int32),
        seq_table=table,
        global_batch=pool,
    )
    assert traj.tokens(seq).tolist() == [10, 20, 30, 40, 50]

    traj.sync_seq_metadata(
        seq,
        {
            "prompt_length": 3,
            "decoded_length": 2,
            "trajectory_token_length": 5,
            "trajectory_decoded_length": 2,
        },
    )
    assert book.metadata(slot).token_length == 5
    assert book.metadata(slot).decoded_length == 2


def test_kda_lifecycle_direct_owner_offload_and_restore():
    written = []
    freed = []
    restored = []

    class _FakeRecordStore:
        record_pages = 2

        def write_rank_units(self, sequence_id, *, token_count):
            written.append((sequence_id, token_count))

        def state_writer_has_slot(self, sequence_id):
            return False

        def restore_rank_units(self, sequence_id, *, group_size, group_rank):
            restored.append((sequence_id, group_size, group_rank))

    traj = TrajectoryStore(
        recurrent_state_owner=lambda: SimpleNamespace(
            state_manager=object(),
            slot_manager=object(),
            free_sequences=freed.extend,
        )
    )
    traj.kda_record_store = _FakeRecordStore()
    pool = SequenceBatch()
    seq = SequenceEntry(uuid="k0", global_idx=7, prompt_length=12, max_decode_length=4)
    pool.add_sequence(seq)
    table = SequenceTable()
    local_idx = table.bind("k0")
    rank_ctx = RankContext(
        rank=1, world_size=2, local_rank=1, local_world_size=2, decode_group_size=2
    )

    offloaded = kda_lifecycle.offload_wave_prefill_states(
        traj, table, pool, [local_idx], rank_ctx=rank_ctx
    )
    assert offloaded == (7,)
    assert written == [(7, 12)]
    assert freed == [7]

    restored_ids = kda_lifecycle.restore_wave_decode_states(
        traj, table, pool, ["k0"], rank_ctx=rank_ctx
    )
    assert restored_ids == (7,)
    assert restored == [(7, 2, 1)]
