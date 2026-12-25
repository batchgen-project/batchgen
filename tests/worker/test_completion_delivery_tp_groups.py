"""Regression tests for CompletionOutlet delivery across TP-G decode groups."""

from __future__ import annotations

import logging
from queue import SimpleQueue
from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceEntry
from batchgen.worker.completion import CompletionContext, CompletionOutlet
from batchgen.worker.completion_delivery import CompletionDeliveryChannel
from batchgen.worker.rank_context import RankContext


def _make_sequence(
    *,
    uuid: str,
    global_idx: int,
    assigned_rank: int,
    decode_dp_group: int | None,
    batch_id: str = "batch_tp_groups",
    session_id: str | None = None,
) -> SequenceEntry:
    seq = SequenceEntry(
        uuid=uuid,
        global_idx=global_idx,
        prompt_length=16,
        max_decode_length=4,
    )
    seq.batch_id = batch_id
    seq.session_id = session_id
    seq.assigned_rank = assigned_rank
    seq.decode_dp_group = decode_dp_group
    seq.decoded_length = 4
    seq.current_context_length = 20
    seq.eos_reached = True
    return seq


def _make_outlet(
    *,
    rank: int,
    world_size: int,
    decode_group_size: int,
    response_queue,
    seq: SequenceEntry,
    tokens_by_uuid: dict[str, list[int]],
    local_world_size: int = 8,
) -> CompletionOutlet:
    rank_ctx = RankContext(
        rank=rank,
        world_size=world_size,
        local_rank=rank % local_world_size,
        local_world_size=local_world_size,
        decode_group_size=decode_group_size,
    )
    traj_store = SimpleNamespace(
        trajectory_book=None,
        decoded_tokens_for_sequence=lambda u: torch.tensor(tokens_by_uuid[u], dtype=torch.long),
        publish_pool_capacity=lambda **kw: None,
    )
    pool = SimpleNamespace(get_sequence=lambda u: seq if u == seq.uuid else None)
    decode_ctx = SimpleNamespace(
        facts=SimpleNamespace(rank_ctx=rank_ctx, rank=rank, world_size=world_size),
        sched=SimpleNamespace(
            pool=pool,
            trajectories=traj_store,
            prefix=SimpleNamespace(prefix_sequence_states={}),
        ),
    )
    kv_cap = SimpleNamespace(
        _release_completed_trajectory_slot=lambda *a, **kw: None,
        _release_completed_slot_index=lambda *a, **kw: None,
    )
    obs = SimpleNamespace(_maybe_emit_prefix_drain_metric=lambda *a, **kw: None)
    return CompletionOutlet(
        decode_ctx=decode_ctx,
        completion_ctx=CompletionContext(frozenset({2}), 4096, rank),
        query_book={},
        tokenizer=SimpleNamespace(decode=lambda ids, **kw: f"tok:{ids}"),
        pad_token_id=0,
        detokenization_include_special_tokens=False,
        response_queue=response_queue,
        kv_capacity_engine=kv_cap,
        step_observability_engine=obs,
    )


def test_tp8_multinode_deliver_completion_emits_all_dp_groups_to_rank0():
    """With G=8 across 32 ranks (4 DP groups), groups 0..3 all deliver to rank 0."""
    world_size = 32
    group_size = 8
    num_groups = world_size // group_size
    rank0_response_queue = SimpleQueue()

    # Build 4 sequences, one per DP group (assigned_rank == dp_group == 0..3).
    group_seqs = [
        _make_sequence(
            uuid=f"req-g{g}",
            global_idx=g,
            assigned_rank=g,
            decode_dp_group=g,
        )
        for g in range(num_groups)
    ]
    tokens_by_uuid = {f"req-g{g}": [100 + g, 200 + g] for g in range(num_groups)}

    # Each rank keeps its own per-rank sequence mirror and staging list.
    per_rank_frames: list[tuple[list[dict], dict]] = [([], {}) for _ in range(world_size)]
    per_rank_seq_mirrors: dict[int, SequenceEntry] = {}

    for g in range(num_groups):
        group_ranks = range(g * group_size, (g + 1) * group_size)
        for rank in group_ranks:
            seq_mirror = _make_sequence(
                uuid=group_seqs[g].uuid,
                global_idx=group_seqs[g].global_idx,
                assigned_rank=group_seqs[g].assigned_rank,
                decode_dp_group=group_seqs[g].decode_dp_group,
            )
            per_rank_seq_mirrors[rank] = seq_mirror
            staging = SimpleNamespace(put=lambda msg, r=rank: per_rank_frames[r][0].append(msg))
            outlet = _make_outlet(
                rank=rank,
                world_size=world_size,
                decode_group_size=group_size,
                response_queue=staging,
                seq=seq_mirror,
                tokens_by_uuid=tokens_by_uuid,
            )
            outlet.deliver_completion(seq_mirror)
            # Every replica in the group marks delivery together.
            assert seq_mirror.completion_delivered is True

    # Only the 4 group leaders (ranks 0, 8, 16, 24) enqueued a completion message.
    enqueuing_ranks = [r for r, (msgs, _) in enumerate(per_rank_frames) if msgs]
    assert enqueuing_ranks == [0, 8, 16, 24]

    # Fan-in all 32 ranks' frames through CompletionDeliveryChannel on rank 0.
    channel = CompletionDeliveryChannel(
        rank=0,
        world_size=1,
        response_queue=rank0_response_queue,
        exchange=lambda _frame: per_rank_frames,
    )
    channel._publish(per_rank_frames)

    delivered = []
    while not rank0_response_queue.empty():
        delivered.append(rank0_response_queue.get_nowait())

    assert [m["request_id"] for m in delivered] == [f"req-g{g}" for g in range(num_groups)]
    assert [m["text"] for m in delivered] == [f"tok:[{100 + g}, {200 + g}]" for g in range(num_groups)]

    # Subsequent report_completion on rank 0 after completion_delivered=True sync
    # must not double-emit any group's completion.
    for g in range(num_groups):
        seq_rank0 = _make_sequence(
            uuid=group_seqs[g].uuid,
            global_idx=group_seqs[g].global_idx,
            assigned_rank=group_seqs[g].assigned_rank,
            decode_dp_group=group_seqs[g].decode_dp_group,
        )
        seq_rank0.completion_delivered = True
        outlet_r0 = _make_outlet(
            rank=0,
            world_size=world_size,
            decode_group_size=group_size,
            response_queue=rank0_response_queue,
            seq=seq_rank0,
            tokens_by_uuid=tokens_by_uuid,
        )
        outlet_r0.report_completion(seq_rank0.uuid, gathered_text="should-not-duplicate")
    assert rank0_response_queue.empty()


def test_tp8_session_complete_log_fires_on_group_leader(caplog):
    """[SESSION] complete logs on group leader rank 8 (not rank 1) for group 1."""
    seq = _make_sequence(
        uuid="req-sess-g1",
        global_idx=1,
        assigned_rank=1,
        decode_dp_group=1,
        session_id="sess-1",
    )
    seq.completion_delivered = True
    tokens = {seq.uuid: [10]}

    with caplog.at_level(logging.INFO):
        # Non-leader rank 9 in group 1 must not emit [SESSION] complete.
        outlet_r9 = _make_outlet(
            rank=9, world_size=32, decode_group_size=8,
            response_queue=SimpleQueue(), seq=seq, tokens_by_uuid=tokens,
        )
        outlet_r9.report_completion(seq.uuid)
        assert not any("[SESSION] complete" in r.message for r in caplog.records)

        # Group leader rank 8 in group 1 must emit [SESSION] complete.
        outlet_r8 = _make_outlet(
            rank=8, world_size=32, decode_group_size=8,
            response_queue=SimpleQueue(), seq=seq, tokens_by_uuid=tokens,
        )
        outlet_r8.report_completion(seq.uuid)
        assert any("[SESSION] complete" in r.message and "rank=8" in r.message for r in caplog.records)


def test_dp1_deliver_completion_uses_assigned_rank():
    """Pure DP (G=1) still delivers on seq.assigned_rank == rank."""
    seq = _make_sequence(
        uuid="req-dp1",
        global_idx=3,
        assigned_rank=3,
        decode_dp_group=None,
    )
    q = SimpleQueue()
    outlet_r3 = _make_outlet(
        rank=3, world_size=8, decode_group_size=1,
        response_queue=q, seq=seq, tokens_by_uuid={seq.uuid: [42]},
    )
    outlet_r3.deliver_completion(seq)
    assert seq.completion_delivered is True
    assert q.get_nowait()["request_id"] == "req-dp1"
    assert q.empty()


def test_tp8_missing_decode_dp_group_fails_fast_without_marking_delivered():
    """Unstamped decode_dp_group under G>1 raises ValueError instead of dropping."""
    seq = _make_sequence(
        uuid="req-bad",
        global_idx=1,
        assigned_rank=1,
        decode_dp_group=None,
    )
    q = SimpleQueue()
    outlet = _make_outlet(
        rank=8, world_size=32, decode_group_size=8,
        response_queue=q, seq=seq, tokens_by_uuid={seq.uuid: [1]},
    )
    with pytest.raises(ValueError, match="decode_dp_group"):
        outlet.deliver_completion(seq)
    assert seq.completion_delivered is False
    assert q.empty()
