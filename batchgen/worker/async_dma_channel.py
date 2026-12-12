"""Round-scoped asynchronous KV transfers.

Responsibility:
    Retain transfer buffers until the drain finishes and bound local shutdown waits.
Owns:
    Pending append, offload and load tasks, tensor references and deferred append errors.
    Failed offload sources stay pinned after error reporting.
Depends on:
    KV append and readiness protocols, shared shutdown deadline and result type.
Out of scope:
    Implementing rank synchronization probes or exiting the process.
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
        "DecodeRoundAsyncChannel._offload_slots",
        "DecodeRoundAsyncChannel._last_offload_step",
        "DecodeRoundAsyncChannel._retired_offload_watermarks",
        "DecodeRoundAsyncChannel._failed_offload_epochs",
        "DecodeRoundAsyncChannel._failed_offload_keepalives",
    ),
    "allowed_collaborators": (
        "batchgen.worker.protocols",
        "batchgen.worker.quiesce_types",
    ),
}

import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, List, Sequence

from batchgen.worker.protocols import KVAppendWaiter
from batchgen.worker.quiesce_types import (
    COHORT_QUIESCE_DEADLINE_S,
    QuiesceOutcome,
    QuiesceProbeProtocol,
)


@dataclass(frozen=True)
class OffloadEventSlot:
    step_id: int
    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    primary_event: Any
    aux_event: Any
    tasks: tuple[Any, ...]
    keepalive_tensors: tuple[Any, ...]


@dataclass(frozen=True)
class RetiredOffload:
    step_id: int
    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    task_count: int


class NativeTaskResult:
    """Expose native shared_future results only after its event-backed done()."""

    def __init__(self, task):
        if not callable(getattr(task, "done", None)) or not callable(getattr(task, "result", None)):
            raise TypeError("native offload task requires done() and result()")
        self.task = task

    def done(self):
        return self.task.done()

    def exception(self, timeout=0):
        if timeout != 0 or not self.done():
            raise RuntimeError("native result is only readable after completion")
        try:
            self.task.result()
        except Exception as exc:
            return exc
        return None


class TaskCompletionEvent:
    """Native done() becomes true after its copy-stream event has completed."""

    def __init__(self, tasks):
        self.tasks = tuple(tasks)

    def query(self):
        return all(task.done() for task in self.tasks)


class OffloadCompletionProbe:
    """Shutdown must observe both pool fences as well as native task results."""

    def __init__(self, slot):
        self.slot = slot

    def done(self):
        slot = self.slot
        return (slot.primary_event.query()
                and (slot.aux_event is None or slot.aux_event.query())
                and all(task.done() for task in slot.tasks))


class DecodeRoundAsyncChannel:
    """Single round-scoped owner of pending KV append DMA and load keepalives."""

    __slots__ = (
        "_pending_kv_append_tasks",
        "_pending_kv_append_tensors",
        "_deferred_kv_append_wait_errors",
        "_pending_async_load_task",
        "_async_load_tensors",
        "_offload_slots",
        "_last_offload_step",
        "_retired_offload_watermarks",
        "_failed_offload_epochs",
        "_failed_offload_keepalives",
    )

    def __init__(self) -> None:
        self._pending_kv_append_tasks: list[Any] = []
        self._pending_kv_append_tensors: list[Any] = []
        self._deferred_kv_append_wait_errors: list[str] = []
        self._pending_async_load_task: Any = None
        self._async_load_tensors: tuple[Any, ...] | None = None
        self._offload_slots: deque[OffloadEventSlot] = deque()
        self._last_offload_step = -1
        self._retired_offload_watermarks: dict[int, int] = {}
        self._failed_offload_epochs: set[int] = set()
        self._failed_offload_keepalives: list[Any] = []

    @property
    def failed_offload_keepalives(self) -> tuple[Any, ...]:
        """Failed DMA sources cannot be released or reused in a later round."""
        return tuple(self._failed_offload_keepalives)

    @property
    def failed_offload_epochs(self) -> frozenset[int]:
        """Sticky failures remain visible even after deferred messages are taken."""
        return frozenset(self._failed_offload_epochs)

    @property
    def retired_offload_watermarks(self) -> tuple[tuple[int, int], ...]:
        """Successful (step_id, row_epoch) watermarks, one per epoch."""
        return tuple((step, epoch) for epoch, step in self._retired_offload_watermarks.items())

    def record_offload_events(
        self, *, step_id: int, batch_key: tuple[int, ...],
        row_epochs: tuple[int, ...], primary_event: Any,
        aux_event: Any = None, tasks: Sequence[Any] = (),
        keepalive_tensors: Sequence[Any] = (),
    ) -> int:
        """Retain DMA sources until both pools and their task results retire.

        Tasks use the Future done()/exception(timeout=0) protocol. Native
        wait-only tasks require an explicit non-blocking result adapter;
        accepting one here would silently lose its asynchronous failures.
        """
        if type(step_id) is not int or step_id < 0 or step_id <= self._last_offload_step:
            raise ValueError("offload step_id must increase monotonically")
        if (not isinstance(batch_key, tuple) or not isinstance(row_epochs, tuple)
                or len(batch_key) != len(row_epochs)
                or len(set(batch_key)) != len(batch_key)
                or any(type(v) is not int or v < 0 for v in batch_key + row_epochs)):
            raise ValueError("offload rows require matching immutable identities and epochs")
        if primary_event is None or not callable(getattr(primary_event, "query", None)):
            raise ValueError("primary_event must provide a non-blocking query")
        if aux_event is not None and not callable(getattr(aux_event, "query", None)):
            raise ValueError("aux_event must provide a non-blocking query")
        tasks = tuple(tasks)
        if any(not callable(getattr(t, "done", None))
               or not callable(getattr(t, "exception", None)) for t in tasks):
            raise TypeError("offload tasks must expose done() and exception(timeout=0)")
        self._offload_slots.append(OffloadEventSlot(
            step_id, batch_key, row_epochs, primary_event, aux_event,
            tasks, tuple(keepalive_tensors),
        ))
        self._last_offload_step = step_id
        return len(self._offload_slots)

    def poll_retired_offloads(self) -> tuple[RetiredOffload, ...]:
        """Retire in submission order using queries and zero-timeout results only."""
        retired = []
        while self._offload_slots:
            slot = self._offload_slots[0]
            if not slot.primary_event.query():
                break
            if slot.aux_event is not None and not slot.aux_event.query():
                break
            if not all(task.done() for task in slot.tasks):
                break
            errors = []
            for task in slot.tasks:
                try:
                    error = task.exception(timeout=0)
                except Exception as exc:
                    error = exc
                if error is not None:
                    errors.append(f"offload step {slot.step_id}: {error}")
            if errors:
                self._failed_offload_keepalives.extend(
                    tensor for tensor in slot.keepalive_tensors if tensor is not None
                )
                self._failed_offload_keepalives.extend(
                    task for task in slot.tasks if task is not None
                )
                self.record_deferred_wait_errors(errors)
                self._failed_offload_epochs.update(slot.row_epochs)
            else:
                for epoch in slot.row_epochs:
                    if epoch not in self._failed_offload_epochs:
                        self._retired_offload_watermarks[epoch] = slot.step_id
            retired.append(RetiredOffload(
                slot.step_id, slot.batch_key, slot.row_epochs, len(slot.tasks),
            ))
            self._offload_slots.popleft()
        return tuple(retired)

    def is_row_epoch_reclaimable(self, row_epoch: int, *, forward_event: Any = None) -> bool:
        if type(row_epoch) is not int or row_epoch < 0:
            raise ValueError("row_epoch must be a non-negative integer")
        if row_epoch in self._failed_offload_epochs:
            return False
        if any(row_epoch in slot.row_epochs for slot in self._offload_slots):
            return False
        return forward_event is None or forward_event.query()

    def has_pending_offload_slots(self) -> bool:
        return bool(self._offload_slots)

    @property
    def pending_offload_tasks(self):
        return tuple(OffloadCompletionProbe(slot) for slot in self._offload_slots)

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
            or self.has_pending_offload_slots()
            or self.has_pending_async_load()
            or self.has_deferred_kv_append_wait_errors()
            or bool(self._failed_offload_keepalives)
        )

    def record_kv_append(self, task: Any, *tensors: Any) -> int:
        self._pending_kv_append_tensors.extend(t for t in tensors if t is not None)
        if task is not None:
            self._pending_kv_append_tasks.append(task)
        return len(self._pending_kv_append_tasks)

    def retain_failed_kv_append_keepalives(self) -> int:
        """Pin failed append sources and tasks; return the source tensor count."""
        tensors = [tensor for tensor in self._pending_kv_append_tensors if tensor is not None]
        self._failed_offload_keepalives.extend(tensors)
        self._failed_offload_keepalives.extend(
            task for task in self._pending_kv_append_tasks if task is not None
        )
        return len(tensors)

    def clear_pending_kv_appends(self) -> None:
        self._pending_kv_append_tasks.clear()
        self._pending_kv_append_tensors.clear()

    def require_retired_offloads(self, **_kwargs) -> int:
        """A coordinated mutation may only use already-retired DMA sources."""
        retired = self.poll_retired_offloads()
        if self.has_pending_offload_slots() or self.has_pending_kv_appends():
            raise RuntimeError("coordinated mutation reached unretired KV offloads")
        if self.deferred_kv_append_wait_errors or self.failed_offload_epochs:
            raise RuntimeError(f"KV offload failed: {self.deferred_kv_append_wait_errors}")
        return sum(item.task_count for item in retired)

    def record_deferred_wait_errors(self, errors: Sequence[str]) -> None:
        self._deferred_kv_append_wait_errors.extend(errors)

    def take_deferred_wait_errors(self) -> tuple[str, ...]:
        errors = self.deferred_kv_append_wait_errors
        self._deferred_kv_append_wait_errors.clear()
        return errors

    def reset_round(self) -> None:
        """Refuse a new round until its predecessor has drained its tasks."""
        if self.has_pending_offload_slots():
            raise RuntimeError("Cannot start a decode round with undrained offload slots")
        if self._failed_offload_epochs:
            raise RuntimeError("Cannot start a decode round after an offload failure")
        if self.has_pending_kv_appends():
            raise RuntimeError("Cannot start a decode round with undrained KV appends")
        if self._pending_async_load_task is not None:
            raise RuntimeError("Cannot start a decode round with an undrained async KV load")
        if self._deferred_kv_append_wait_errors:
            raise RuntimeError("Cannot start a decode round with deferred KV append errors")
        if self._failed_offload_keepalives:
            raise RuntimeError("Cannot start a decode round with failed offload keepalives")
        self.clear_async_load_tensors()
        self._last_offload_step = -1
        self._retired_offload_watermarks.clear()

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
    *,
    rank: int,
    torch_device: Any,
    pending_kv_append_tasks: Any = (),
    pending_async_task: Any = None,
    kv_engine: KVAppendWaiter | None = None,
    decode_ctx: Any = None,
    async_dma: DecodeRoundAsyncChannel | None = None,
    wait_pending_kv_append_tasks: Callable[..., Any] | None = None,
    disable_decode_watchdog: Callable[[], None],
    take_deferred_wait_errors: Callable[[], Sequence[str]],
    on_async_load_drained: Callable[[], None] | None = None,
    poll_retired_offloads: Callable[[], Any] | None = None,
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
    device_event = rank_sync.record_quiesce_device_event(torch_device=torch_device)
    if device_event is None:
        diagnostics.append(
            f"Rank {rank}: recording the decode teardown quiesce device "
            "probe failed; treating it as not quiesced"
        )

    quiesced = rank_sync.poll_until(
        rank=rank,
        ready=lambda: rank_sync.pending_kv_appends_done(
            pending_tasks=pending_kv_append_tasks
        ),
        deadline=deadline,
    )
    if not quiesced:
        diagnostics.append(
            f"Rank {rank}: decode teardown host-KV append probe did not "
            "complete before deadline; worker self-exit required"
        )
    if quiesced and pending_async_task is not None:
        quiesced = rank_sync.poll_until(
            rank=rank,
            ready=lambda: pending_async_task.done(),
            deadline=deadline,
        )
        if not quiesced:
            diagnostics.append(
                f"Rank {rank}: decode teardown async KV load probe did not "
                "complete before deadline; worker self-exit required"
            )
    if quiesced:
        quiesced = device_event is not None and rank_sync.poll_until(
            rank=rank,
            ready=device_event.query,
            deadline=deadline,
        )
        if not quiesced and device_event is not None:
            diagnostics.append(
                f"Rank {rank}: decode teardown device event probe did not "
                "complete before deadline; worker self-exit required"
            )

    if quiesced:
        try:
            if poll_retired_offloads is not None:
                poll_retired_offloads()
            if pending_kv_append_tasks:
                if kv_engine is not None and async_dma is not None and decode_ctx is not None:
                    kv_engine._wait_pending_kv_append_tasks(
                        decode_ctx, async_dma=async_dma, defer_errors=True, device_sync=False,
                    )
                elif wait_pending_kv_append_tasks is not None:
                    # Decode rounds supply an already bound append drain.
                    wait_pending_kv_append_tasks(defer_errors=True, device_sync=False)
                else:
                    raise RuntimeError("Missing KV append drain for pending tasks")
            # The normal append drain defers task.wait() errors for a collective.
            # Shutdown has no later collective, so report them here before exiting.
            errors = take_deferred_wait_errors()
            if errors:
                quiesced = False
                diagnostics.append(
                    f"Rank {rank}: host-KV append drain failed: {errors}"
                )
        except BaseException as exc:
            quiesced = False
            diagnostics.append(
                f"Rank {rank}: draining host-KV appends at the decode "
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
                f"Rank {rank}: draining the pending async KV load at the "
                f"decode teardown boundary failed ({type(exc).__name__}: {exc}); "
                "worker self-exit required"
            )

    try:
        disable_decode_watchdog()
    except BaseException as exc:
        quiesced = False
        diagnostics.append(
            f"Rank {rank}: disabling decode watchdog at teardown failed "
            f"({type(exc).__name__}: {exc}); worker self-exit required"
        )
    return QuiesceOutcome(self_exit_required=not quiesced, diagnostics=tuple(diagnostics))
