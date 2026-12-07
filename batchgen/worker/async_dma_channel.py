"""Round-owned async DMA channel and bounded cohort-shutdown quiesce orchestrator.

``DecodeRoundAsyncChannel`` is the single owner of one decode round's in-flight
host-KV append tasks, tensor keepalives, deferred append-wait errors, and
async host-to-GPU load pointer bundles. Keeping a single channel identity per
round lets the channel retain buffers until the corresponding drain finishes.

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
        "DecodeRoundAsyncChannel._pending_kv_append_tasks",
        "DecodeRoundAsyncChannel._pending_kv_append_tensors",
        "DecodeRoundAsyncChannel._deferred_kv_append_wait_errors",
        "DecodeRoundAsyncChannel._async_load_tensors",
    ),
    "allowed_collaborators": (
        "batchgen.worker.rank_sync_engine",
    ),
}

import logging
import time
from typing import Any, Callable, Sequence

from batchgen.worker.rank_sync_engine import (
    COHORT_QUIESCE_DEADLINE_S,
    QuiesceContext,
    QuiesceOutcome,
    QuiesceProbeProtocol,
)


class DecodeRoundAsyncChannel:
    """Single round-scoped owner of pending KV append DMA and load keepalives."""

    __slots__ = (
        "_pending_kv_append_tasks",
        "_pending_kv_append_tensors",
        "_deferred_kv_append_wait_errors",
        "_async_load_tensors",
    )

    def __init__(self) -> None:
        self._pending_kv_append_tasks: list[Any] = []
        self._pending_kv_append_tensors: list[Any] = []
        self._deferred_kv_append_wait_errors: list[str] = []
        self._async_load_tensors: tuple[Any, ...] | None = None

    @property
    def pending_kv_append_tasks(self) -> tuple[Any, ...]:
        return tuple(self._pending_kv_append_tasks)

    @property
    def pending_kv_append_tensors(self) -> tuple[Any, ...]:
        return tuple(self._pending_kv_append_tensors)

    @property
    def deferred_kv_append_wait_errors(self) -> tuple[str, ...]:
        return tuple(self._deferred_kv_append_wait_errors)

    @property
    def async_load_tensors(self) -> tuple[Any, ...] | None:
        return self._async_load_tensors

    def has_pending_kv_appends(self) -> bool:
        return bool(self._pending_kv_append_tasks or self._pending_kv_append_tensors)

    def record_kv_append(self, task: Any, *tensors: Any) -> int:
        self._pending_kv_append_tensors.extend(t for t in tensors if t is not None)
        if task is not None:
            self._pending_kv_append_tasks.append(task)
        return len(self._pending_kv_append_tasks)

    def clear_pending_kv_appends(self) -> None:
        self._pending_kv_append_tasks.clear()
        self._pending_kv_append_tensors.clear()

    def record_deferred_wait_errors(self, errors: Sequence[str]) -> None:
        self._deferred_kv_append_wait_errors.extend(errors)

    def take_deferred_wait_errors(self) -> tuple[str, ...]:
        errors = self.deferred_kv_append_wait_errors
        self._deferred_kv_append_wait_errors.clear()
        return errors

    def reset_round(self) -> None:
        """Require the previous append drain; deferred errors await reporting."""
        if self.has_pending_kv_appends():
            raise RuntimeError("Cannot start a decode round with undrained KV appends")
        self.clear_async_load_tensors()

    def hold_async_load_tensors(self, pointer_bundle: Any) -> None:
        """Retain the pointers used by a launched async host-to-GPU load."""
        if isinstance(pointer_bundle, dict):
            self._async_load_tensors = tuple(pointer_bundle.values())
        elif isinstance(pointer_bundle, (list, tuple)):
            self._async_load_tensors = tuple(pointer_bundle)
        else:
            self._async_load_tensors = (pointer_bundle,)

    def clear_async_load_tensors(self) -> None:
        self._async_load_tensors = None


def quiesce_decode_for_cohort_shutdown(
    rank_sync: QuiesceProbeProtocol,
    context: QuiesceContext,
    *,
    pending_async_task: Any = None,
    wait_pending_kv_append_tasks: Callable[..., Any],
    disable_decode_watchdog: Callable[[], None],
    take_deferred_wait_errors: Callable[[], Sequence[str]] = tuple,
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
                wait_pending_kv_append_tasks(defer_errors=True, device_sync=False)
        except BaseException:
            quiesced = False
            logging.warning(
                "Rank %s: draining host-KV appends at the decode teardown "
                "boundary failed; worker self-exit required",
                context.rank,
                exc_info=True,
            )
        try:
            if pending_async_task is not None:
                pending_async_task.wait()
        except BaseException:
            quiesced = False
            logging.warning(
                "Rank %s: draining the pending async KV load at the decode "
                "teardown boundary failed; worker self-exit required",
                context.rank,
                exc_info=True,
            )

        # The normal append drain defers task.wait() errors for a collective.
        # Shutdown has no later collective, so report them here before exiting.
        errors = take_deferred_wait_errors()
        if errors:
            quiesced = False
            logging.warning("Rank %s: host-KV append drain failed: %s", context.rank, errors)

    disable_decode_watchdog()
    return QuiesceOutcome(self_exit_required=not quiesced)
