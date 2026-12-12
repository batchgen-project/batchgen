"""CPU checks for AS3.2 seam outcome state on KVCapacityEngine and RankSyncEngine."""

from __future__ import annotations

import pytest
import torch

import batchgen.worker.rank_sync_engine as rse
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
    WaitOutcome,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.rank_sync_engine import RankSyncEngine


def _make_ctx(*, rank: int = 0, world_size: int = 2) -> DecodePhaseContext:
    return DecodePhaseContext(
        facts=RankFacts(
            rank=rank,
            world_size=world_size,
            local_rank=rank,
            local_world_size=world_size,
            rank_ctx=None,
            attn_tp_size=1,
            device=torch.device("cpu"),
            page_size=1,
            decision_interval=1,
            enable_prefix_cache=False,
            enable_host_kv_eviction=False,
            host_kv_chunk_size=1,
        ),
        sched=SchedulingState(pool=None, seq_table=None, trajectories=None),
        gpu_kv=None,
        host_view=None,
        core_engine=None,
        gpu_resident=None,
        prefix_coordinator=None,
        prefix_runtime=None,
        chunk_sizer=None,
        parallel_manager=None,
    )


class _OkTask:
    def wait(self) -> None:
        return None


class _FailingTask:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    def wait(self) -> None:
        raise self._exc


def test_wait_outcome_uses_single_owner_async_dma_deferred_error_list():
    channel = DecodeRoundAsyncChannel()
    channel.record_kv_append(_OkTask(), "t0")
    channel.record_kv_append(_FailingTask(ValueError("failed")), "t1")
    channel.record_kv_append(_OkTask(), "t2")

    engine = KVCapacityEngine(async_dma=channel)
    ctx = _make_ctx(rank=0, world_size=1)

    outcome = engine._wait_pending_kv_append_tasks(
        ctx,
        defer_errors=True,
        device_sync=False,
        async_dma=channel,
    )

    assert outcome == WaitOutcome(3, ("ValueError: failed",))
    assert channel.deferred_kv_append_wait_errors == ("ValueError: failed",)
    assert channel.pending_kv_append_tasks == ()
    assert channel.pending_kv_append_tensors == ()

    # Subsequent non-deferred drain raises and consumes the deferred errors.
    with pytest.raises(RuntimeError, match="ValueError: failed"):
        engine._wait_pending_kv_append_tasks(
            ctx,
            defer_errors=False,
            device_sync=False,
            async_dma=channel,
        )
    assert channel.deferred_kv_append_wait_errors == ()


def test_sync_decode_moe_rank_counts_updates_single_owner_decode_state_single_rank(
    monkeypatch,
):
    def fake_all_gather(out, local):
        out.copy_(local.expand_as(out))

    monkeypatch.setattr(rse.dist, "all_gather_into_tensor", fake_all_gather)
    state = DecodeRuntimeState()
    ctx = _make_ctx(rank=0, world_size=1)
    engine = RankSyncEngine()

    max_bs = engine.sync_decode_moe_rank_counts(
        ctx, [1, 2, 3, 4], reason="test", decode_state=state
    )

    assert max_bs == 4
    assert state.current_decode_local_batch_size == 4
    assert state.current_decode_max_rank_batch_size == 4


def test_rank_sync_mutates_decode_runtime_state_directly(monkeypatch):
    def fake_all_gather(out, local):
        out.copy_(torch.tensor([int(local.item()), 7], dtype=torch.int64))

    monkeypatch.setattr(rse.dist, "all_gather_into_tensor", fake_all_gather)
    state = DecodeRuntimeState()
    assert state.decode_all_rank_counts is None
    ctx = _make_ctx(rank=0, world_size=2)
    engine = RankSyncEngine()

    max_bs = engine.sync_decode_moe_rank_counts(
        ctx, [1, 2, 3, 4], reason="decode_entry", decode_state=state
    )

    assert max_bs == 7
    assert isinstance(state.decode_local_count_tensor, torch.Tensor)
    assert isinstance(state.decode_all_rank_counts, torch.Tensor)
    assert state.current_decode_local_batch_size == 4
    assert state.current_decode_max_rank_batch_size == 7
    assert state.current_decode_rank_token_counts is state.decode_all_rank_counts
