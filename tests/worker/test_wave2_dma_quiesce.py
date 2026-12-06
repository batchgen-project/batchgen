"""Direct CPU tests for Stage 3 Wave 2 Slice 5 (round-owned DMA & quiesce).

Verifies:
1. K15 4-element MODULE_CONTRACT on async_dma_channel (state_lifetime == 'round').
2. RankSyncEngine has zero references to wait_pending_kv_append_tasks or
   KVCapacityEngine (RankSync <-> KV responsibility cycle eliminated).
3. DecodeRoundAsyncChannel owns single in-place round lists and tensor keepalive.
4. quiesce_decode_for_cohort_shutdown drains appends + async load when all three
   non-blocking probes succeed, and requests self-exit without blocking when a
   probe misses the deadline.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from batchgen.worker import async_dma_channel
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)
from batchgen.worker.rank_sync_engine import QuiesceContext

ROOT = Path(__file__).resolve().parents[2]
ASYNC_DMA = ROOT / "batchgen" / "worker" / "async_dma_channel.py"
RANK_SYNC = ROOT / "batchgen" / "worker" / "rank_sync_engine.py"


def test_async_dma_channel_declares_k15_round_contract():
    contract = async_dma_channel.MODULE_CONTRACT
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] == "round"
    assert "DecodeRoundAsyncChannel.pending_kv_append_tasks" in contract["owned_mutable_state"]
    assert "batchgen.worker.rank_sync_engine" in contract["allowed_collaborators"]


def test_rank_sync_engine_has_no_kv_drain_dependency():
    source = RANK_SYNC.read_text()
    assert "wait_pending_kv_append_tasks" not in source
    assert "KVCapacityEngine" not in source
    tree = ast.parse(source, filename=str(RANK_SYNC))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "RankSyncEngine"
    )
    methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    assert "_quiesce_decode_for_cohort_shutdown" not in methods


def test_decode_round_async_channel_resets_in_place_and_holds_bundle():
    channel = DecodeRoundAsyncChannel()
    tasks_ref = channel.pending_kv_append_tasks
    tensors_ref = channel.pending_kv_append_tensors
    tasks_ref.append("task-1")
    tensors_ref.append("tensor-1")
    bundle = object()
    channel.hold_async_load_tensors(bundle)
    assert channel.async_load_tensors is bundle

    channel.reset_round()
    assert channel.pending_kv_append_tasks is tasks_ref
    assert channel.pending_kv_append_tensors is tensors_ref
    assert channel.pending_kv_append_tasks == []
    assert channel.pending_kv_append_tensors == []
    assert channel.async_load_tensors is None


def test_quiesce_drains_on_ready_probes_and_self_exits_on_timeout():
    events = []

    class _FakeRankSync:
        def __init__(self, poll_results):
            self._results = list(poll_results)

        def _record_quiesce_device_event(self, context):
            return SimpleNamespace(query=lambda: True)

        def _pending_kv_appends_done(self, *, pending_tasks):
            return all(task.done() for task in pending_tasks)

        def _poll_until(self, *, rank, ready, deadline):
            ready()
            return self._results.pop(0)

    append_task = SimpleNamespace(done=lambda: True)
    load_task = SimpleNamespace(
        done=lambda: True,
        wait=lambda: events.append("load_wait"),
    )
    ctx = QuiesceContext(
        rank=0,
        torch_device="cpu",
        pending_kv_append_tasks=[append_task],
    )
    outcome = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([True, True, True]),
        ctx,
        pending_async_task=load_task,
        wait_pending_kv_append_tasks=lambda **kw: events.append(("append_wait", kw)),
        disable_decode_watchdog=lambda: events.append("watchdog_off"),
    )
    assert outcome.self_exit_required is False
    assert events == [
        ("append_wait", {"defer_errors": True}),
        "load_wait",
        "watchdog_off",
    ]

    # When any probe times out, zero blocking waits run and self-exit is required.
    timeout_events = []
    outcome_timeout = quiesce_decode_for_cohort_shutdown(
        _FakeRankSync([False]),
        ctx,
        pending_async_task=SimpleNamespace(
            done=lambda: False,
            wait=lambda: timeout_events.append("must_not_wait"),
        ),
        wait_pending_kv_append_tasks=lambda **kw: timeout_events.append("must_not_wait"),
        disable_decode_watchdog=lambda: timeout_events.append("watchdog_off"),
    )
    assert outcome_timeout.self_exit_required is True
    assert timeout_events == ["watchdog_off"]
