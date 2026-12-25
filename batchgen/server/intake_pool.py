"""IntakePool: capacity-limited pool of raw requests, partitioned by priority.

Accepts raw (unparsed, untokenized) requests from submit_batch() calls.
Requests are drained into the SchedulingPool at decision boundaries,
highest priority first.

Capacity limit prevents OOM under high load. Rejection is all-or-nothing
per batch: if accepting the next batch would overflow, the entire batch
is rejected.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Capacity-limited priority-partitioned pool of raw incoming batch requests.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        'IntakePool._high',
        'IntakePool._normal',
        'IntakePool._batch_info',
        'IntakePool._lock',
    ),
    "allowed_collaborators": (),
}

import logging
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from enum import IntEnum
from typing import Any, Deque, Dict, List, Optional, Tuple, cast

logger = logging.getLogger(__name__)


class Priority(IntEnum):
    """Request priority levels. Higher value = higher priority."""
    NORMAL = 0
    HIGH = 1


@dataclass
class IntakeEntry:
    """A single raw request waiting to enter the SchedulingPool."""
    request_id: str
    batch_id: str
    raw_request: Dict[str, Any]   # Worker inputs: input_ids (int32 prompt token ids), max_tokens, etc.
    priority: Priority
    created_at: float = field(default_factory=time.time)
    prefix_block_hash: int | None = field(default=None, init=False, compare=False)


class _PrefixQueue:
    """One priority tier. Keep first-seen prefix order and FIFO within each group."""

    def __init__(self) -> None:
        self.groups: OrderedDict[int | None, Deque[IntakeEntry]] = OrderedDict()
        self.count = 0

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[IntakeEntry]:
        for group in self.groups.values():
            yield from group

    def append(self, entry: IntakeEntry, *, front: bool = False) -> None:
        key = entry.prefix_block_hash
        if key not in self.groups:
            self.groups[key] = deque()
        if front:
            self.groups.move_to_end(key, last=False)
            self.groups[key].appendleft(entry)
        else:
            self.groups[key].append(entry)
        self.count += 1

    def appendleft(self, entry: IntakeEntry) -> None:
        self.append(entry, front=True)

    def popleft(self) -> IntakeEntry:
        key = next(iter(self.groups))
        group = self.groups[key]
        entry = group.popleft()
        if not group:
            del self.groups[key]
        self.count -= 1
        return entry


@dataclass
class IntakeBatchInfo:
    """Tracks per-batch state in the IntakePool."""
    batch_id: str
    total_requests: int
    remaining_in_intake: int      # How many are still in the intake pool
    priority: Priority


def _require_type(name: str, value: Any, expected: type) -> None:
    if type(value) is not expected:
        raise TypeError(
            f"{name} must be {expected.__name__}, got {type(value).__name__}"
        )


def _require_non_negative_int(name: str, value: Any) -> None:
    _require_type(name, value, int)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _require_non_empty_str(name: str, value: Any) -> None:
    _require_type(name, value, str)
    if not value:
        raise ValueError(f"{name} must be a non-empty string")


def _wire_object(cls: type, data: Any) -> Dict[str, Any]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{cls.__name__} requires a mapping")
    raw = cast(Mapping[Any, Any], data)
    values: Dict[Any, Any] = dict(raw)
    expected = {f.name for f in fields(cls)}
    if values.keys() != expected:
        raise ValueError(
            f"{cls.__name__}: missing {sorted(expected - values.keys())}, "
            f"unexpected {sorted(str(k) for k in (values.keys() - expected))}"
        )
    return cast(Dict[str, Any], values)


def _wire_list(name: str, value: Any) -> list[Any]:
    _require_type(name, value, list)
    return value


@dataclass(frozen=True, slots=True)
class IntakeBatchSnapshot:
    """Immutable pure-data snapshot of one batch's IntakePool counters."""

    batch_id: str
    priority: Priority
    total_requests: int
    remaining_in_intake: int

    def __post_init__(self) -> None:
        _require_non_empty_str("batch_id", self.batch_id)
        _require_type("priority", self.priority, Priority)
        _require_non_negative_int("total_requests", self.total_requests)
        _require_non_negative_int("remaining_in_intake", self.remaining_in_intake)
        if self.remaining_in_intake > self.total_requests:
            raise ValueError(
                f"remaining_in_intake ({self.remaining_in_intake}) cannot exceed "
                f"total_requests ({self.total_requests})"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "priority": self.priority.value,
            "total_requests": self.total_requests,
            "remaining_in_intake": self.remaining_in_intake,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IntakeBatchSnapshot:
        v = _wire_object(cls, data)
        raw_priority = v["priority"]
        _require_type("priority", raw_priority, int)
        return cls(
            batch_id=v["batch_id"],
            priority=Priority(raw_priority),
            total_requests=v["total_requests"],
            remaining_in_intake=v["remaining_in_intake"],
        )


@dataclass(frozen=True, slots=True)
class IntakePoolSnapshot:
    """Immutable pure-data snapshot of IntakePool queues and batch counters.

    ``max_capacity == 0`` matches ``IntakePool``'s unlimited mode; positive
    values record the ``submit_batch()`` admission limit, which live queued
    requests may temporarily exceed when drained entries are requeued during
    quiesce.
    """

    max_capacity: int
    high_queue_request_ids: Tuple[str, ...]
    normal_queue_request_ids: Tuple[str, ...]
    batches: Tuple[IntakeBatchSnapshot, ...]

    def __post_init__(self) -> None:
        _require_non_negative_int("max_capacity", self.max_capacity)
        _require_type("high_queue_request_ids", self.high_queue_request_ids, tuple)
        _require_type("normal_queue_request_ids", self.normal_queue_request_ids, tuple)
        _require_type("batches", self.batches, tuple)

        seen_requests: set[str] = set()
        for queue_name, queue in (
            ("high_queue_request_ids", self.high_queue_request_ids),
            ("normal_queue_request_ids", self.normal_queue_request_ids),
        ):
            for req_id in queue:
                _require_non_empty_str(queue_name, req_id)
                if req_id in seen_requests:
                    raise ValueError(f"duplicate request_id in intake queues: {req_id!r}")
                seen_requests.add(req_id)

        seen_batches: set[str] = set()
        total_remaining = 0
        for batch in self.batches:
            _require_type("batches item", batch, IntakeBatchSnapshot)
            if batch.batch_id in seen_batches:
                raise ValueError(f"duplicate batch_id in intake snapshot: {batch.batch_id!r}")
            seen_batches.add(batch.batch_id)
            total_remaining += batch.remaining_in_intake

        total_queued = len(self.high_queue_request_ids) + len(self.normal_queue_request_ids)
        if total_remaining != total_queued:
            raise ValueError(
                f"sum(remaining_in_intake) ({total_remaining}) != queued requests ({total_queued})"
            )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "max_capacity": self.max_capacity,
            "high_queue_request_ids": list(self.high_queue_request_ids),
            "normal_queue_request_ids": list(self.normal_queue_request_ids),
            "batches": [batch.to_dict() for batch in self.batches],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IntakePoolSnapshot:
        v = _wire_object(cls, data)
        high_ids = _wire_list("high_queue_request_ids", v["high_queue_request_ids"])
        normal_ids = _wire_list("normal_queue_request_ids", v["normal_queue_request_ids"])
        raw_batches = _wire_list("batches", v["batches"])
        return cls(
            max_capacity=v["max_capacity"],
            high_queue_request_ids=tuple(high_ids),
            normal_queue_request_ids=tuple(normal_ids),
            batches=tuple(IntakeBatchSnapshot.from_dict(item) for item in raw_batches),
        )


class IntakePool:
    """Capacity-limited pool of raw requests, partitioned by priority.

    Thread-safe. Multiple batches can coexist. Higher-priority batch
    entries are drained first.

    Args:
        max_capacity: Maximum total entries across all priorities.
            Default 1,000,000. Set to 0 for unlimited (not recommended).
        prefix_block_size: Leading token count used for grouping. Zero keeps FIFO.
    """

    def __init__(self, max_capacity: int = 1_000_000, *, prefix_block_size: int = 0) -> None:
        _require_non_negative_int("prefix_block_size", prefix_block_size)
        self._prefix_block_size = prefix_block_size
        self._high = self._new_queue()
        self._normal = self._new_queue()
        self._lock = threading.Lock()
        self._batch_info: Dict[str, IntakeBatchInfo] = {}
        self._max_capacity = max_capacity

    def _new_queue(self) -> _PrefixQueue | Deque[IntakeEntry]:
        return _PrefixQueue() if self._prefix_block_size else deque()

    @property
    def max_capacity(self) -> int:
        return self._max_capacity

    # -------------------- Public API --------------------

    def submit_batch(
        self,
        batch_id: str,
        entries: List[IntakeEntry],
        priority: Priority = Priority.NORMAL,
    ) -> bool:
        """Add a batch of entries to the pool.

        All-or-nothing: if accepting would overflow capacity, the entire
        batch is rejected and False is returned.

        Args:
            batch_id: Unique batch identifier.
            entries: Pre-constructed IntakeEntry objects.
            priority: Batch-level priority (for tracking).

        Returns:
            True if accepted, False if rejected (capacity exceeded).
        """
        with self._lock:
            current = len(self._high) + len(self._normal)
            if self._max_capacity > 0 and current + len(entries) > self._max_capacity:
                logger.warning(
                    f"[INTAKE] Batch {batch_id} REJECTED: {len(entries)} entries "
                    f"would exceed capacity ({current}/{self._max_capacity})"
                )
                return False

            if self._prefix_block_size:
                # Only an affinity hint. Prompts shorter than one full grouping
                # block stay ungrouped (prefix_block_hash=None) for strict LPT.
                for entry in entries:
                    ids = entry.raw_request["input_ids"]
                    if len(ids) >= self._prefix_block_size:
                        block = ids[:self._prefix_block_size]
                        entry.prefix_block_hash = hash(tuple(map(int, block)))
                    else:
                        entry.prefix_block_hash = None

            self._batch_info[batch_id] = IntakeBatchInfo(
                batch_id=batch_id,
                total_requests=len(entries),
                remaining_in_intake=len(entries),
                priority=priority,
            )
            for entry in entries:
                if entry.priority == Priority.HIGH:
                    self._high.append(entry)
                else:
                    self._normal.append(entry)

            logger.info(
                f"[INTAKE] Batch {batch_id}: {len(entries)} entries accepted "
                f"(pool: {current + len(entries)}/{self._max_capacity})"
            )
            return True

    def drain(self, max_n: int) -> List[IntakeEntry]:
        """Drain up to *max_n* entries, highest priority first.

        Returns a list of IntakeEntry (may be shorter than max_n if pool
        doesn't have enough entries).
        """
        result: List[IntakeEntry] = []
        with self._lock:
            # Drain HIGH first
            while len(result) < max_n and self._high:
                entry = self._high.popleft()
                result.append(entry)
                self._decrement_batch_remaining(entry.batch_id)

            # Then NORMAL
            while len(result) < max_n and self._normal:
                entry = self._normal.popleft()
                result.append(entry)
                self._decrement_batch_remaining(entry.batch_id)

        if result:
            remaining = self.size()
            logger.info(f"[INTAKE] Drained {len(result)} entries (remaining: {remaining}/{self._max_capacity})")
        return result

    def requeue(self, entry: IntakeEntry) -> bool:
        """Put one selected entry back when quiesce wins the send race.

        Returns True if the entry was requeued, or False if its batch has
        already been removed from the intake pool (dropping the stale entry
        instead of reinserting an orphan).
        """
        with self._lock:
            info = self._batch_info.get(entry.batch_id)
            if info is None:
                logger.debug(
                    "[INTAKE] Dropping stale requeue of %s: batch %s no longer tracked",
                    entry.request_id,
                    entry.batch_id,
                )
                return False
            info.remaining_in_intake += 1
            if entry.priority == Priority.HIGH:
                self._high.appendleft(entry)
            else:
                self._normal.appendleft(entry)
            return True

    def is_empty(self) -> bool:
        with self._lock:
            return len(self._high) == 0 and len(self._normal) == 0

    def size(self) -> int:
        with self._lock:
            return len(self._high) + len(self._normal)

    def batch_remaining(self, batch_id: str) -> int:
        """Return how many entries of *batch_id* are still in the intake pool."""
        with self._lock:
            info = self._batch_info.get(batch_id)
            return info.remaining_in_intake if info else 0

    def get_batch_info(self, batch_id: str) -> Optional[IntakeBatchInfo]:
        with self._lock:
            return self._batch_info.get(batch_id)

    def remove_batch_info(self, batch_id: str) -> None:
        """Clean up batch tracking info (and any still-queued entries) after finalization."""
        with self._lock:
            info = self._batch_info.pop(batch_id, None)
            if info is not None and info.remaining_in_intake > 0:
                self._purge_batch_entries_locked(batch_id)

    def remove_batch_entries(self, batch_id: str) -> int:
        """Drop every queued entry of *batch_id*; return how many were dropped.

        A batch that has been persisted as failed must never send another
        request to a worker, so its still-queued entries are discarded rather
        than left for the drain to admit to a later worker generation.
        """
        with self._lock:
            removed = self._purge_batch_entries_locked(batch_id)
            info = self._batch_info.get(batch_id)
            if info is not None:
                info.remaining_in_intake = 0
            return removed

    def export_snapshot(self) -> IntakePoolSnapshot:
        """Return an immutable, invariant-checked pure-data snapshot of pool state."""
        with self._lock:
            high_ids = tuple(entry.request_id for entry in self._high)
            normal_ids = tuple(entry.request_id for entry in self._normal)
            batches = tuple(
                IntakeBatchSnapshot(
                    batch_id=info.batch_id,
                    priority=info.priority,
                    total_requests=info.total_requests,
                    remaining_in_intake=info.remaining_in_intake,
                )
                for _, info in sorted(self._batch_info.items())
            )
            return IntakePoolSnapshot(
                max_capacity=self._max_capacity,
                high_queue_request_ids=high_ids,
                normal_queue_request_ids=normal_ids,
                batches=batches,
            )

    # -------------------- Internal --------------------

    def _purge_batch_entries_locked(self, batch_id: str) -> int:
        """Drop every queued entry of *batch_id*. Caller must hold _lock."""
        removed = 0
        for name in ("_high", "_normal"):
            entries = getattr(self, name)
            kept = self._new_queue()
            for entry in entries:
                if entry.batch_id != batch_id:
                    kept.append(entry)
            removed += len(entries) - len(kept)
            setattr(self, name, kept)
        return removed

    def _decrement_batch_remaining(self, batch_id: str) -> None:
        """Decrement remaining count for a batch. Caller must hold _lock."""
        info = self._batch_info.get(batch_id)
        if info is not None:
            info.remaining_in_intake = max(0, info.remaining_in_intake - 1)
