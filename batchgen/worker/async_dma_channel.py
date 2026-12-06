"""Round-owned async DMA channel and bounded cohort-shutdown quiesce orchestrator.

``DecodeRoundAsyncChannel`` is the single owner of one decode round's in-flight
host-KV append tasks, tensor keepalives, deferred append-wait errors, and
async host-to-GPU load pointer bundles. Keeping a single channel identity per
round ensures producers and drains always operate on the same live lists.

``quiesce_decode_for_cohort_shutdown`` coordinates non-blocking readiness
probes (through ``RankSyncEngine``) with local KV append and async load drains
on cohort-shutdown decode exits, breaking the ``RankSync <-> KV``
responsibility cycle.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own one decode round's async DMA task/tensor keepalive channel and "
        "orchestrate bounded local cohort-shutdown quiesce across RankSync "
        "probes and KV append/load drains."
    ),
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DecodeRoundAsyncChannel.pending_kv_append_tasks",
        "DecodeRoundAsyncChannel.pending_kv_append_tensors",
        "DecodeRoundAsyncChannel.deferred_kv_append_wait_errors",
        "DecodeRoundAsyncChannel.async_load_tensors",
    ),
    "allowed_collaborators": (
        "batchgen.worker.rank_sync_engine",
    ),
}

import logging
import time
from typing import Any, Callable, List

from batchgen.worker.rank_sync_engine import (
    COHORT_QUIESCE_DEADLINE_S,
    QuiesceContext,
    QuiesceOutcome,
    QuiesceProbeProtocol,
)


class DecodeRoundAsyncChannel:
    """Single round-scoped owner of pending KV append DMA and load keepalives."""

    __slots__ = (
        "pending_kv_append_tasks",
        "pending_kv_append_tensors",
        "deferred_kv_append_wait_errors",
        "async_load_tensors",
    )

    def __init__(self) -> None:
        self.pending_kv_append_tasks: List[Any] = []
        self.pending_kv_append_tensors: List[Any] = []
        self.deferred_kv_append_wait_errors: List[Any] = []
        self.async_load_tensors: Any = None

    def reset_round(self) -> None:
        """Clear pending append lists and load keepalive at decode round entry.

        Clears lists in place so any reference held by the current round
        observes the same backing container.
        """
        self.pending_kv_append_tasks.clear()
        self.pending_kv_append_tensors.clear()
        self.async_load_tensors = None

    def hold_async_load_tensors(self, pointer_bundle: Any) -> None:
        """Keep a launched async host-to-GPU load's pointer bundle alive."""
        self.async_load_tensors = pointer_bundle

    def clear_async_load_tensors(self) -> None:
        """Release the async host-to-GPU load pointer bundle after wait."""
        self.async_load_tensors = None


def quiesce_decode_for_cohort_shutdown(
    rank_sync: QuiesceProbeProtocol,
    context: QuiesceContext,
    *,
    pending_async_task: Any = None,
    wait_pending_kv_append_tasks: Callable[..., Any],
    disable_decode_watchdog: Callable[[], None],
) -> QuiesceOutcome:
    """Let LOCAL in-flight decode work finish before ordered teardown.

    Establishes readiness with three non-blocking probes (pending host-KV
    append futures, pending async load future, and a device event query) under
    one shared ``COHORT_QUIESCE_DEADLINE_S`` budget before running any
    blocking wait. If any probe expires, skips all blocking waits and returns
    ``QuiesceOutcome(self_exit_required=True)``.
    """
    deadline = time.perf_counter() + COHORT_QUIESCE_DEADLINE_S
    device_event = rank_sync.record_quiesce_device_event(context)

    quiesced = rank_sync.poll_until(
        rank=context.rank,
        ready=lambda: rank_sync.pending_kv_appends_done(
            pending_tasks=context.pending_kv_append_tasks
        ),
        deadline=deadline,
    )
    if quiesced and pending_async_task is not None:
        quiesced = rank_sync.poll_until(
            rank=context.rank,
            ready=lambda: pending_async_task.done(),
            deadline=deadline,
        )
    if quiesced:
        quiesced = device_event is not None and rank_sync.poll_until(
            rank=context.rank,
            ready=device_event.query,
            deadline=deadline,
        )

    if quiesced:
        try:
            if context.pending_kv_append_tasks:
                wait_pending_kv_append_tasks(defer_errors=True)
        except BaseException:
            logging.warning(
                "Rank %s: draining host-KV appends at the decode teardown "
                "boundary failed; continuing the ordered teardown",
                context.rank,
                exc_info=True,
            )
        try:
            if pending_async_task is not None:
                pending_async_task.wait()
        except BaseException:
            logging.warning(
                "Rank %s: draining the pending async KV load at the decode "
                "teardown boundary failed; continuing the ordered teardown",
                context.rank,
                exc_info=True,
            )

    disable_decode_watchdog()
    return QuiesceOutcome(self_exit_required=not quiesced)
