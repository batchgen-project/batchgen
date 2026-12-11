"""CPU checks for AS3.2 seam outcome copy-back and failure state."""

from __future__ import annotations

from types import SimpleNamespace

from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.admission.context import MoeCountsOutcome, WaitOutcome
from tests.worker_method_source import load_worker_methods


_METHODS = load_worker_methods(
    [
        "_ensure_async_dma",
        "_wait_pending_kv_append_tasks",
        "_sync_decode_moe_rank_counts",
    ],
    {},
)


class _Worker(SimpleNamespace):
    def _decode_phase_context(self):
        return "context"

    def _ensure_async_dma(self):
        return _METHODS["_ensure_async_dma"](self)


def test_wait_outcome_uses_single_owner_async_dma_deferred_error_list():
    outcome = WaitOutcome(3, ("ValueError: failed",))
    channel = DecodeRoundAsyncChannel()

    class Engine:
        def _wait_pending_kv_append_tasks(self, ctx, **kwargs):
            assert ctx == "context"
            assert kwargs["async_dma"] is channel
            channel.record_deferred_wait_errors(["ValueError: failed"])
            return outcome

    worker = _Worker(_kv_capacity_engine=Engine(), _async_dma=channel)
    method = _METHODS["_wait_pending_kv_append_tasks"]

    assert method(worker, defer_errors=True) == 3
    assert channel.deferred_kv_append_wait_errors == ("ValueError: failed",)
    assert not hasattr(worker, "_deferred_kv_append_wait_errors")


def test_moe_counts_outcome_copies_all_five_rebound_values():
    local_tensor = object()
    all_counts = object()
    outcome = MoeCountsOutcome(local_tensor, all_counts, 4, 7, all_counts)

    class Engine:
        def _sync_decode_moe_rank_counts(self, ctx, batch, **kwargs):
            assert ctx == "context"
            assert batch == [1, 2, 3, 4]
            assert kwargs["decode_local_count_tensor"] is None
            assert kwargs["decode_all_rank_counts"] is None
            assert kwargs["previous_max"] == 0
            return outcome

    worker = _Worker(
        _rank_sync_engine=Engine(),
        _decode_local_count_tensor=None,
        _decode_all_rank_counts=None,
    )
    assert _METHODS["_sync_decode_moe_rank_counts"](worker, [1, 2, 3, 4], reason="test") == 7
    assert worker._decode_local_count_tensor is local_tensor
    assert worker._decode_all_rank_counts is all_counts
    assert worker._current_decode_local_batch_size == 4
    assert worker._current_decode_max_rank_batch_size == 7
    assert worker._current_decode_rank_token_counts is all_counts


def test_rank_sync_mutates_decode_runtime_state_directly(monkeypatch):
    import torch
    import batchgen.worker.rank_sync_engine as rse
    from batchgen.worker.admission.context import (
        DecodePhaseContext,
        RankFacts,
        SchedulingState,
    )
    from batchgen.worker.decode_state import DecodeRuntimeState
    from batchgen.worker.rank_sync_engine import RankSyncEngine

    def fake_all_gather(out, local):
        out.copy_(torch.tensor([int(local.item()), 7], dtype=torch.int64))

    monkeypatch.setattr(rse.dist, "all_gather_into_tensor", fake_all_gather)
    state = DecodeRuntimeState()
    assert state.decode_all_rank_counts == []
    ctx = DecodePhaseContext(
        facts=RankFacts(
            rank=0,
            world_size=2,
            local_rank=0,
            local_world_size=2,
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
