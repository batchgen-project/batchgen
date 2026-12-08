"""Round-owned async DMA channel and bounded cohort-shutdown quiesce orchestrator.

``DecodeRoundAsyncChannel`` is the single owner of one decode round's in-flight
host-KV append tasks, tensor keepalives, deferred append-wait errors, and
the async host-to-GPU load task and its pointer bundle. The channel retains
buffers until the corresponding drain finishes.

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
        "DecodeRoundAsyncChannel._pending_async_load_task",
        "DecodeRoundAsyncChannel._async_load_tensors",
    ),
    "allowed_collaborators": (
        "batchgen.worker.rank_sync_engine",
    ),
}

import time
from typing import Any, Callable, List, Sequence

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
        "_pending_async_load_task",
        "_async_load_tensors",
    )

    def __init__(self) -> None:
        self._pending_kv_append_tasks: list[Any] = []
        self._pending_kv_append_tensors: list[Any] = []
        self._deferred_kv_append_wait_errors: list[str] = []
        self._pending_async_load_task: Any = None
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

    @property
    def pending_async_load_task(self) -> Any:
        return self._pending_async_load_task

    def has_pending_async_load(self) -> bool:
        return self._pending_async_load_task is not None or self._async_load_tensors is not None

    def has_pending_kv_appends(self) -> bool:
        return bool(self._pending_kv_append_tasks or self._pending_kv_append_tensors)

    def has_deferred_kv_append_wait_errors(self) -> bool:
        return bool(self._deferred_kv_append_wait_errors)

    def needs_shutdown_quiesce(self) -> bool:
        return (
            self.has_pending_kv_appends()
            or self.has_pending_async_load()
            or self.has_deferred_kv_append_wait_errors()
        )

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
        """Refuse a new round until its predecessor has drained its tasks."""
        if self.has_pending_kv_appends():
            raise RuntimeError("Cannot start a decode round with undrained KV appends")
        if self._pending_async_load_task is not None:
            raise RuntimeError("Cannot start a decode round with an undrained async KV load")
        self.clear_async_load_tensors()

    def require_no_pending_async_load(self) -> None:
        if self.has_pending_async_load():
            raise RuntimeError("Cannot start a new async KV load while a previous async load is still active")

    def register_async_load(self, task: Any, pointer_bundle: Any = None) -> None:
        self.require_no_pending_async_load()
        self._pending_async_load_task = task
        if pointer_bundle is not None:
            self._set_async_load_tensors(pointer_bundle)

    def update_async_load_task(self, task: Any) -> None:
        """Upgrade a registered partial load without releasing its pointers."""
        if not self.has_pending_async_load():
            raise RuntimeError("Cannot update an async KV load before registering it")
        self._pending_async_load_task = task

    def hold_async_load_tensors(self, pointer_bundle: Any) -> None:
        """Retain the pointers used by a launched async host-to-GPU load."""
        if self._async_load_tensors is not None:
            raise RuntimeError("Cannot overwrite active async load tensors before clearing the previous load")
        self._set_async_load_tensors(pointer_bundle)

    def _set_async_load_tensors(self, pointer_bundle: Any) -> None:
        if isinstance(pointer_bundle, dict):
            self._async_load_tensors = tuple(pointer_bundle.values())
        elif isinstance(pointer_bundle, (list, tuple)):
            self._async_load_tensors = tuple(pointer_bundle)
        else:
            self._async_load_tensors = (pointer_bundle,)

    def clear_async_load_tensors(self) -> None:
        self._pending_async_load_task = None
        self._async_load_tensors = None

    clear_async_load = clear_async_load_tensors


def quiesce_decode_for_cohort_shutdown(
    rank_sync: QuiesceProbeProtocol,
    context: QuiesceContext,
    *,
    pending_async_task: Any = None,
    wait_pending_kv_append_tasks: Callable[..., Any],
    disable_decode_watchdog: Callable[[], None],
    take_deferred_wait_errors: Callable[[], Sequence[str]],
    on_async_load_drained: Callable[[], None] | None = None,
) -> QuiesceOutcome:
    """Let LOCAL in-flight decode work finish before ordered teardown.

    Establishes readiness with three non-blocking probes (pending host-KV
    append futures, pending async load future, and a device event query) under
    one shared ``COHORT_QUIESCE_DEADLINE_S`` budget before running any
    blocking wait. If any probe expires, skips all blocking waits and returns
    ``QuiesceOutcome(self_exit_required=True)``.
    """
    diagnostics: List[str] = []
    deadline = time.perf_counter() + COHORT_QUIESCE_DEADLINE_S
    device_event = rank_sync.record_quiesce_device_event(context)
    if device_event is None:
        diagnostics.append(
            f"Rank {context.rank}: recording the decode teardown quiesce device "
            "probe failed; treating it as not quiesced"
        )

    quiesced = rank_sync.poll_until(
        rank=context.rank,
        ready=lambda: rank_sync.pending_kv_appends_done(
            pending_tasks=context.pending_kv_append_tasks
        ),
        deadline=deadline,
    )
    if not quiesced:
        diagnostics.append(
            f"Rank {context.rank}: decode teardown host-KV append probe did not "
            "complete before deadline; worker self-exit required"
        )
    if quiesced and pending_async_task is not None:
        quiesced = rank_sync.poll_until(
            rank=context.rank,
            ready=lambda: pending_async_task.done(),
            deadline=deadline,
        )
        if not quiesced:
            diagnostics.append(
                f"Rank {context.rank}: decode teardown async KV load probe did not "
                "complete before deadline; worker self-exit required"
            )
    if quiesced:
        quiesced = device_event is not None and rank_sync.poll_until(
            rank=context.rank,
            ready=device_event.query,
            deadline=deadline,
        )
        if not quiesced and device_event is not None:
            diagnostics.append(
                f"Rank {context.rank}: decode teardown device event probe did not "
                "complete before deadline; worker self-exit required"
            )

    if quiesced:
        try:
            if context.pending_kv_append_tasks:
                wait_pending_kv_append_tasks(defer_errors=True, device_sync=False)
            # The normal append drain defers task.wait() errors for a collective.
            # Shutdown has no later collective, so report them here before exiting.
            errors = take_deferred_wait_errors()
            if errors:
                quiesced = False
                diagnostics.append(
                    f"Rank {context.rank}: host-KV append drain failed: {errors}"
                )
        except BaseException as exc:
            quiesced = False
            diagnostics.append(
                f"Rank {context.rank}: draining host-KV appends at the decode "
                f"teardown boundary failed ({type(exc).__name__}: {exc}); "
                "worker self-exit required"
            )
        try:
            if pending_async_task is not None:
                pending_async_task.wait()
            if on_async_load_drained is not None:
                on_async_load_drained()
        except BaseException as exc:
            quiesced = False
            diagnostics.append(
                f"Rank {context.rank}: draining the pending async KV load at the "
                f"decode teardown boundary failed ({type(exc).__name__}: {exc}); "
                "worker self-exit required"
            )

    try:
        disable_decode_watchdog()
    except BaseException as exc:
        quiesced = False
        diagnostics.append(
            f"Rank {context.rank}: disabling decode watchdog at teardown failed "
            f"({type(exc).__name__}: {exc}); worker self-exit required"
        )
    return QuiesceOutcome(self_exit_required=not quiesced, diagnostics=tuple(diagnostics))
