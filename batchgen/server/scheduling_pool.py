"""SchedulingPool: fixed-size pool of tokenized sequences with lifecycle management.

Manages QueryBook slots. Every sequence here is tokenized and has status
metadata. The SchedulingPool is where prefill/decode scheduling decisions
are made. When sequences complete, slots are freed and refilled from the
IntakePool at decision boundaries.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Fixed-capacity pool of tokenized sequences and active batch trackers awaiting worker admission.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        "SchedulingPool._free_slots",
        "SchedulingPool._active_slots",
        "SchedulingPool._commitments",
        "SchedulingPool._committed_slots",
        "SchedulingPool._committed_tokens",
        "SchedulingPool._batch_trackers",
        "SchedulingPool._completed_requests",
        "SchedulingPool._lock",
    ),
    "allowed_collaborators": ('batchgen.server.intake_pool',),
}

import logging
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from batchgen.server.intake_pool import (
    IntakeEntry,
    IntakePool,
    Priority,
    _require_non_empty_str,
    _require_non_negative_int,
    _require_type,
    _wire_list,
    _wire_object,
)

logger = logging.getLogger(__name__)


@dataclass
class BatchTracker:
    """Tracks completion state for a batch across the scheduling pool."""
    batch_id: str
    total_requests: int
    completed_requests: int = 0
    failed_requests: int = 0
    output_path: Optional[str] = None
    priority: Priority = Priority.NORMAL
    created_at: float = field(default_factory=time.time)
    error: Optional[str] = None  # Set on fatal failure (worker crash, timeout)

    @property
    def is_complete(self) -> bool:
        return (self.completed_requests + self.failed_requests) >= self.total_requests

    @property
    def is_failed(self) -> bool:
        return self.error is not None

    @property
    def pending_requests(self) -> int:
        return self.total_requests - self.completed_requests - self.failed_requests


@dataclass(frozen=True, slots=True)
class BatchTrackerSnapshot:
    """Immutable pure-data snapshot of one batch's SchedulingPool tracker."""

    batch_id: str
    priority: Priority
    total_requests: int
    completed_requests: int
    failed_requests: int
    pending_requests: int
    is_complete: bool
    is_failed: bool
    error: Optional[str] = None

    def __post_init__(self) -> None:
        _require_non_empty_str("batch_id", self.batch_id)
        _require_type("priority", self.priority, Priority)
        _require_non_negative_int("total_requests", self.total_requests)
        _require_non_negative_int("completed_requests", self.completed_requests)
        _require_non_negative_int("failed_requests", self.failed_requests)
        _require_non_negative_int("pending_requests", self.pending_requests)
        _require_type("is_complete", self.is_complete, bool)
        _require_type("is_failed", self.is_failed, bool)
        if self.error is not None:
            _require_type("error", self.error, str)
        counted = self.completed_requests + self.failed_requests + self.pending_requests
        if counted != self.total_requests:
            raise ValueError(
                f"completed ({self.completed_requests}) + failed ({self.failed_requests}) + "
                f"pending ({self.pending_requests}) != total_requests ({self.total_requests})"
            )
        expected_complete = self.pending_requests == 0
        if self.is_complete != expected_complete:
            raise ValueError(
                f"is_complete ({self.is_complete}) disagrees with "
                f"pending_requests ({self.pending_requests})"
            )
        expected_failed = self.error is not None
        if self.is_failed != expected_failed:
            raise ValueError(
                f"is_failed ({self.is_failed}) disagrees with error ({self.error!r})"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "priority": self.priority.value,
            "total_requests": self.total_requests,
            "completed_requests": self.completed_requests,
            "failed_requests": self.failed_requests,
            "pending_requests": self.pending_requests,
            "is_complete": self.is_complete,
            "is_failed": self.is_failed,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BatchTrackerSnapshot:
        v = _wire_object(cls, data)
        raw_priority = v["priority"]
        _require_type("priority", raw_priority, int)
        return cls(
            batch_id=v["batch_id"],
            priority=Priority(raw_priority),
            total_requests=v["total_requests"],
            completed_requests=v["completed_requests"],
            failed_requests=v["failed_requests"],
            pending_requests=v["pending_requests"],
            is_complete=v["is_complete"],
            is_failed=v["is_failed"],
            error=v["error"],
        )


@dataclass(frozen=True, slots=True)
class SchedulingPoolSnapshot:
    """Immutable pure-data snapshot of SchedulingPool slots and batch trackers."""

    max_slots: int
    free_slot_ids: Tuple[int, ...]
    active_slot_ids: Tuple[int, ...]
    active_request_ids: Tuple[str, ...]
    batches: Tuple[BatchTrackerSnapshot, ...]

    def __post_init__(self) -> None:
        _require_non_negative_int("max_slots", self.max_slots)
        _require_type("free_slot_ids", self.free_slot_ids, tuple)
        _require_type("active_slot_ids", self.active_slot_ids, tuple)
        _require_type("active_request_ids", self.active_request_ids, tuple)
        _require_type("batches", self.batches, tuple)

        if len(self.active_slot_ids) != len(self.active_request_ids):
            raise ValueError(
                f"active_slot_ids ({len(self.active_slot_ids)}) and "
                f"active_request_ids ({len(self.active_request_ids)}) must align"
            )

        seen_slots: set[int] = set()
        for slot_group_name, slots in (
            ("free_slot_ids", self.free_slot_ids),
            ("active_slot_ids", self.active_slot_ids),
        ):
            for slot_id in slots:
                _require_non_negative_int(slot_group_name, slot_id)
                if slot_id >= self.max_slots:
                    raise ValueError(
                        f"slot_id {slot_id} in {slot_group_name} out of range(0, {self.max_slots})"
                    )
                if slot_id in seen_slots:
                    raise ValueError(
                        f"duplicate or overlapping slot_id across free/active slots: {slot_id}"
                    )
                seen_slots.add(slot_id)

        if len(seen_slots) != self.max_slots:
            missing = sorted(set(range(self.max_slots)) - seen_slots)
            raise ValueError(
                f"free_slot_ids and active_slot_ids must partition range({self.max_slots}); "
                f"missing {missing}"
            )

        seen_requests: set[str] = set()
        for req_id in self.active_request_ids:
            _require_non_empty_str("active_request_ids", req_id)
            if req_id in seen_requests:
                raise ValueError(f"duplicate active request_id: {req_id!r}")
            seen_requests.add(req_id)

        seen_batches: set[str] = set()
        for batch in self.batches:
            _require_type("batches item", batch, BatchTrackerSnapshot)
            if batch.batch_id in seen_batches:
                raise ValueError(f"duplicate batch_id in scheduling snapshot: {batch.batch_id!r}")
            seen_batches.add(batch.batch_id)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_slots": self.max_slots,
            "free_slot_ids": list(self.free_slot_ids),
            "active_slot_ids": list(self.active_slot_ids),
            "active_request_ids": list(self.active_request_ids),
            "batches": [batch.to_dict() for batch in self.batches],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SchedulingPoolSnapshot:
        v = _wire_object(cls, data)
        free_slots = _wire_list("free_slot_ids", v["free_slot_ids"])
        active_slots = _wire_list("active_slot_ids", v["active_slot_ids"])
        active_reqs = _wire_list("active_request_ids", v["active_request_ids"])
        raw_batches = _wire_list("batches", v["batches"])
        return cls(
            max_slots=v["max_slots"],
            free_slot_ids=tuple(free_slots),
            active_slot_ids=tuple(active_slots),
            active_request_ids=tuple(active_reqs),
            batches=tuple(BatchTrackerSnapshot.from_dict(item) for item in raw_batches),
        )


class SchedulingPool:
    """Fixed-size pool of tokenized sequences with lifecycle management.

    Pre-allocated to *capacity* QueryBook slots at init. Sequences flow
    in from the IntakePool, go through prefill/decode, and on completion
    their slot is freed for reuse.

    Thread-safety: external callers (server thread) and the worker process
    communicate via the mp.Queue; this class is used single-threaded within
    the worker process. The _lock is provided for the server-side
    BatchTracker updates which may be called from the async scheduler.
    """

    def __init__(self, capacity: int) -> None:
        self._capacity = capacity
        # Free slot indices (QueryBook slot IDs available for new sequences)
        self._free_slots: List[int] = list(range(capacity))
        # Active sequences: request_id → slot_index
        self._active_slots: Dict[str, int] = {}
        self._island_capacity = (capacity,)
        self._commitments: Dict[str, Tuple[int, int]] = {}
        self._committed_slots = [0]
        self._committed_tokens = [0]
        # Batch tracking
        self._batch_trackers: Dict[str, BatchTracker] = {}
        # Idempotency: track completed request IDs to prevent double-counting
        self._completed_requests: Set[str] = set()
        self._lock = threading.Lock()

    # -------------------- Capacity --------------------

    @property
    def capacity(self) -> int:
        return self._capacity

    def num_free_slots(self) -> int:
        with self._lock:
            return len(self._free_slots)

    def num_active_slots(self) -> int:
        with self._lock:
            return len(self._active_slots)

    def has_free_slots(self) -> bool:
        with self._lock:
            return len(self._free_slots) > 0

    def set_capacity(self, capacity: int) -> None:
        """Set the token-pool-derived capacity before admissions begin."""
        self.set_island_capacities((capacity,))

    def set_island_capacities(self, capacities: Tuple[int, ...]) -> None:
        """Size the server slot ledger from the new generation's first snapshots."""
        if not capacities or any(n < 0 for n in capacities):
            raise ValueError(f"invalid island capacities: {capacities}")
        with self._lock:
            if self._active_slots:
                raise RuntimeError("cannot change scheduling capacity with active slots")
            self._island_capacity = tuple(capacities)
            self._committed_slots = [0] * len(capacities)
            self._committed_tokens = [0] * len(capacities)
            self._capacity = sum(capacities)
            self._free_slots = list(range(self._capacity))

    def island_loads(self) -> Tuple[List[int], List[int]]:
        """Return available slots and committed prompt tokens in island order."""
        with self._lock:
            return [
                capacity - used for capacity, used in
                zip(self._island_capacity, self._committed_slots)
            ], self._committed_tokens.copy()

    # -------------------- Slot Management --------------------

    def allocate_slot(
        self, request_id: str, *, island_id: int = 0, prompt_tokens: int = 0
    ) -> int:
        """Allocate a free slot for a new sequence.

        Returns:
            The slot index (for QueryBook buffer mapping).

        Raises:
            ValueError: If request_id is already allocated.
            RuntimeError: If no free slots are available.
        """
        with self._lock:
            if request_id in self._active_slots:
                raise ValueError(
                    f"SchedulingPool: request_id '{request_id}' already allocated "
                    f"(slot {self._active_slots[request_id]})"
                )
            if not self._free_slots:
                raise RuntimeError(
                    f"SchedulingPool: no free slots (capacity={self._capacity}, "
                    f"active={len(self._active_slots)})"
                )
            if not 0 <= island_id < len(self._island_capacity) or prompt_tokens < 0:
                raise ValueError("invalid island_id or prompt token count")
            if self._committed_slots[island_id] >= self._island_capacity[island_id]:
                raise RuntimeError(f"island {island_id} has no free slots")
            self._commitments[request_id] = (island_id, prompt_tokens)
            self._committed_slots[island_id] += 1
            self._committed_tokens[island_id] += prompt_tokens
            slot = self._free_slots.pop()
            self._active_slots[request_id] = slot
            logger.debug(
                f"[SCHED] Allocated slot {slot} for {request_id} "
                f"({len(self._free_slots)} free)"
            )
            return slot

    def free_slot(self, request_id: str, *, island_id: Optional[int] = None) -> int:
        """Free a slot previously allocated to *request_id*.

        Returns:
            The freed slot index.

        Raises:
            KeyError: If request_id has no allocated slot.
        """
        with self._lock:
            owner, tokens = self._commitments[request_id]
            if island_id is not None and island_id != owner:
                raise ValueError(f"request {request_id} belongs to island {owner}")
            del self._commitments[request_id]
            self._committed_slots[owner] -= 1
            self._committed_tokens[owner] -= tokens
            slot = self._active_slots.pop(request_id)
            self._free_slots.append(slot)
            logger.debug(
                f"[SCHED] Freed slot {slot} for {request_id} "
                f"({len(self._free_slots)} free)"
            )
            return slot

    def get_slot(self, request_id: str) -> Optional[int]:
        """Get the slot index for a request, or None."""
        with self._lock:
            return self._active_slots.get(request_id)

    # -------------------- Batch Tracking --------------------

    def register_batch(
        self,
        batch_id: str,
        total_requests: int,
        priority: Priority = Priority.NORMAL,
        output_path: Optional[str] = None,
    ) -> None:
        """Register a new batch for completion tracking."""
        with self._lock:
            self._batch_trackers[batch_id] = BatchTracker(
                batch_id=batch_id,
                total_requests=total_requests,
                priority=priority,
                output_path=output_path,
            )

    def record_request_result(
        self, request_id: str, batch_id: str, *, failed: bool
    ) -> Optional[bool]:
        """Count one request's result, a success or a failure, on its batch.

        Each (batch_id, request_id) pair is counted at most once, so a
        request is never in both ``completed_requests`` and
        ``failed_requests`` and the two never sum past ``total_requests``.
        The dedup key is scoped per-batch so that identical request_ids
        across different batches are counted separately.

        Returns:
            None if nothing was counted (the batch is not tracked, or this
            request was already counted); otherwise whether this was the last
            request of the batch.
        """
        with self._lock:
            tracker = self._batch_trackers.get(batch_id)
            if tracker is None:
                logger.warning(
                    f"[SCHED] Result of {request_id} for unknown batch {batch_id}, ignoring"
                )
                return None
            dedup_key = (batch_id, request_id)
            if dedup_key in self._completed_requests:
                logger.warning(
                    f"[SCHED] Duplicate result for {request_id} in batch {batch_id}, ignoring"
                )
                return None
            self._completed_requests.add(dedup_key)
            if failed:
                tracker.failed_requests += 1
            else:
                tracker.completed_requests += 1
            is_done = tracker.is_complete
            if is_done:
                logger.info(
                    f"[SCHED] Batch {batch_id}: ALL {tracker.total_requests} requests complete "
                    f"({tracker.failed_requests} failed)"
                )
            else:
                logger.info(
                    f"[SCHED] Batch {batch_id}: "
                    f"{tracker.completed_requests + tracker.failed_requests}/"
                    f"{tracker.total_requests} complete ({tracker.failed_requests} failed)"
                )
            return is_done

    def get_batch_tracker(self, batch_id: str) -> Optional[BatchTracker]:
        with self._lock:
            return self._batch_trackers.get(batch_id)

    def set_batch_error(self, batch_id: str, error: Optional[str]) -> bool:
        """Record or clear a fatal error on a tracked batch under the pool lock."""
        if error is not None:
            _require_type("error", error, str)
        with self._lock:
            tracker = self._batch_trackers.get(batch_id)
            if tracker is None:
                return False
            tracker.error = error
            return True

    def remove_batch_tracker(self, batch_id: str) -> Optional[BatchTracker]:
        """Remove and return a batch tracker (e.g., after batch completes).

        Also cleans up completed request IDs for this batch to prevent
        unbounded growth of the dedup set.
        """
        with self._lock:
            tracker = self._batch_trackers.pop(batch_id, None)
            # Clean up dedup entries scoped to this batch
            self._completed_requests = {
                k for k in self._completed_requests
                if k[0] != batch_id
            }
            return tracker

    def clear_active_slots(self) -> int:
        """Return every worker-owned slot to the free pool after a fatal stop."""
        with self._lock:
            count = len(self._active_slots)
            self._free_slots.extend(self._active_slots.values())
            self._active_slots.clear()
            self._commitments.clear()
            self._committed_slots = [0] * len(self._island_capacity)
            self._committed_tokens = [0] * len(self._island_capacity)
            return count

    # -------------------- Intake Selection --------------------

    def select_from_intake(
        self,
        intake: IntakePool,
        max_n: Optional[int] = None,
    ) -> List[IntakeEntry]:
        """Select entries from the IntakePool to fill free slots.

        Intake owns priority and prefix grouping at receipt.

        Args:
            intake: The IntakePool to drain from.
            max_n: Maximum entries to select (defaults to number of free slots).

        Returns:
            List of IntakeEntry to admit into the scheduling pool.
        """
        if max_n is None:
            max_n = self.num_free_slots()
        else:
            max_n = min(max_n, self.num_free_slots())

        if max_n <= 0:
            return []

        return intake.drain(max_n)

    # -------------------- Diagnostics --------------------

    def export_snapshot(self) -> SchedulingPoolSnapshot:
        """Return an immutable, invariant-checked pure-data snapshot of pool state."""
        with self._lock:
            free_slot_ids = tuple(sorted(self._free_slots))
            active_pairs = sorted(
                (slot_id, request_id)
                for request_id, slot_id in self._active_slots.items()
            )
            active_slot_ids = tuple(slot_id for slot_id, _ in active_pairs)
            active_request_ids = tuple(request_id for _, request_id in active_pairs)
            batch_snaps: List[BatchTrackerSnapshot] = []
            for _, tracker in sorted(self._batch_trackers.items()):
                # Read each primitive field once and derive pending/is_complete/is_failed
                # from those locals so concurrent unlocked tracker mutations (e.g. setting
                # tracker.error) can never cause torn-read invariant violations.
                total = tracker.total_requests
                completed = tracker.completed_requests
                failed = tracker.failed_requests
                error = tracker.error
                pending = total - completed - failed
                batch_snaps.append(
                    BatchTrackerSnapshot(
                        batch_id=tracker.batch_id,
                        priority=tracker.priority,
                        total_requests=total,
                        completed_requests=completed,
                        failed_requests=failed,
                        pending_requests=pending,
                        is_complete=pending == 0,
                        is_failed=error is not None,
                        error=error,
                    )
                )
            return SchedulingPoolSnapshot(
                max_slots=self._capacity,
                free_slot_ids=free_slot_ids,
                active_slot_ids=active_slot_ids,
                active_request_ids=active_request_ids,
                batches=tuple(batch_snaps),
            )

    def __repr__(self) -> str:
        with self._lock:
            return (
                f"SchedulingPool(capacity={self._capacity}, "
                f"active={len(self._active_slots)}, "
                f"free={len(self._free_slots)}, "
                f"batches={len(self._batch_trackers)})"
            )
