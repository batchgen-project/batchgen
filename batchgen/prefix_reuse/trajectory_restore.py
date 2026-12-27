"""Look up a committed trajectory frontier, pin it, and restore its KDA slot.

Slice 2 of the trajectory-scoped cross-wave reuse mechanism. Slice 1a owns the
record and the binary hit predicate (``trajectory_frontier``); Slice 1b owns the
commit transaction and where the snapshot bytes physically live
(``trajectory_commit``). This module owns the OTHER direction:

1. **Lookup** -- resolve an incoming prompt against the frontier registry. The
   predicate is Slice 1a's ``is_frontier_hit``: hit iff the committed frontier
   is a prefix of the new prompt. A partial LCP is a FULL miss, never a partial
   hit (note section 3: without KDA state at the LCP the MLA pages below it are
   equally unusable).
2. **Attach** -- take a reference on the record so it cannot be evicted between
   admission and the end of the restore. The MLA pages are pinned by the
   coordinator attachment the prefix lookup already took; this reference pins
   the OTHER half, the snapshot, and the registry entry that binds the two.
3. **Restore** -- read the snapshot arena back out of its Host KV pages and
   write it into the sequence's KDA state slot, before its suffix prefill runs.
4. **Release** -- an attachment is consumed exactly once, on success or on any
   fallback, so the live-attachment counter returns to zero when the batch
   drains.

Every refusal releases the attachment and reports a named reason. Nothing here
blocks a wave or waits for a slot.

WHETHER a row restores is the wave planner's decision, not this module's: the
planner materializes the frontier and raises the row's compute start to
exactly the snapshot boundary, and every attachment it does not plan is
declined at plan time (``not_planned``) and recomputes from its own start.
The restore therefore only checks that hand-off -- token identity and start
== boundary -- and treats a failure of either as a broken invariant, raised
after the attachment is consumed. And because the wave is already built
around a planned row's start, ANY refusal of a row whose compute starts at
the boundary (capacity, I/O, unit split or group) is raised as
``TrajectoryPlannedRestoreFailed`` after it is counted: that row cannot fall
back to a recompute inside a fixed wave, and running it would compute its
suffix on a state that does not hold its prefix.

The H2D ordering contract
-------------------------
``KDAStateSnapshotWriter.write_slot`` copies from a PAGEABLE host buffer into
the live state pool tensors with ``Tensor.copy_``, issued on the worker's
CURRENT stream. Two independent facts make the restored bytes visible to the
suffix prefill:

* a copy from pageable host memory is synchronizing -- it has completed on the
  device before ``copy_`` returns, because the driver may not retain the host
  source buffer;
* the copy is issued on the same stream the prefill forward is later launched
  on, so even a staged copy is stream-ordered BEFORE every kernel of that
  forward.

The call site adds the third: the restore runs in the worker's host-side
sequence strictly before the prefill forward is launched for that wave, so no
suffix-prefill kernel can be enqueued ahead of the copy.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Callable, Mapping, NoReturn, Sequence

# Slice 2 shares Slice 1b's debug-state key: ONE flag governs the whole
# trajectory path, so an operator cannot turn commits on and lookups off and
# get a half-wired mechanism. Re-exported so the worker has one import site.
from batchgen.prefix_reuse import trajectory_commit as _trajectory_commit
from batchgen.prefix_reuse.trajectory_commit import (  # noqa: E402
    DEBUG_FLAG,
    SNAPSHOT_CHUNK_NAMES,
    SnapshotArena,
    SnapshotArenaCorrupt,
    SnapshotLayout,
    TrajectorySnapshotShapeMismatch,
    TrajectoryStateUnavailable,
    _build_direct_host_page_target,
    _copy_snapshot_pages,
    _cpu_transfer,
    _direct_page_io,
    _run_page_tasks,
    _snapshot_dma_pools,
    _snapshot_pool_views,
    _wire_copy,
    merge_unit_chunks,
    rank_unit_window,
)
from batchgen.prefix_reuse.trajectory_commit import (
    PREFIX as COMMIT_LOG_PREFIX,
)
from batchgen.prefix_reuse.trajectory_commit import (
    trajectory_commit_enabled as trajectory_reuse_enabled,
)
from batchgen.prefix_reuse.trajectory_frontier import (
    TrajectoryFrontierRecord,
)

PREFIX = "TRAJECTORY_RESTORE"

# The ONE capacity KDA failure: ``KDAStateGPUManager._ensure_state_item``
# refuses with this message when the free list is empty. Slot exhaustion is a
# capacity outcome, not a bug, and is named as such without waiting; for a
# planned row it is then raised, since the planned wave cannot recompute it.
_SLOT_PRESSURE_MARKERS = ("Insufficient free KDA state items",)


# ---------------------------------------------------------------------------
# Errors and declared reasons -- every refusal is named.
# ---------------------------------------------------------------------------


class TrajectoryRestoreError(RuntimeError):
    """Base class for every trajectory-restore refusal."""


class KDAStateSlotsExhausted(TrajectoryRestoreError):
    """No free KDA state slot to restore a snapshot into.

    Named, never waited on: the attachment is released and the refusal is
    counted as ``slots_exhausted``. A planned row then fails loud as
    ``TrajectoryPlannedRestoreFailed``.
    """


class TrajectoryAttachmentInvalid(TrajectoryRestoreError):
    """An attachment was used in a state the mechanism does not allow."""


class TrajectoryRestorePlanDrift(TrajectoryRestoreError):
    """A planned restore reached the apply step at the wrong suffix start.

    The wave planner is what makes a restore exact: it raises a row's compute
    start to exactly the snapshot boundary, and only such a row is handed to
    the restore. A start that differs therefore means the planner and the
    restore disagree about the row, which no fallback can repair -- the row
    has no state for the tokens it was told it does not have to compute.
    """


class TrajectoryPlannedRestoreFailed(TrajectoryRestoreError):
    """A row the wave plan committed to restore could not be given its state.

    The plan set the row's compute start to exactly the snapshot boundary,
    and the wave was built around that start before the restore runs: the
    row's chunk items begin at the boundary, its prefix is a materialized
    segment no row computes, and the wave's Host pages and state-slot budget
    were sized for that shape. A refusal at apply time therefore has no
    recovery -- recomputing the row from 0 would need chunk items the plan
    does not contain -- and running the wave anyway computes the suffix on
    a KDA state that does not hold the prefix. So every refusal of a planned
    row is raised, after it is counted under its decline reason and the
    attachment (if any) is consumed.

    ``reason`` is the decline name the refusal is counted under (one of
    ``DECLINE_REASONS``), or ``FAIL_NO_RESTORE_SOURCE`` when the restore
    seam found a planned row with nothing to restore it from.
    ``state_slot`` is the KDA slot the row was bound to when the refusal
    happened, ``None`` when it was bound to none.
    """

    def __init__(
        self,
        *,
        reason: str,
        detail: str,
        rank: int,
        sequence_id: int,
        session_key: str,
        boundary_tokens: int,
        state_slot: int | None = None,
    ) -> None:
        self.reason = str(reason)
        self.detail = str(detail)
        self.rank = int(rank)
        self.sequence_id = int(sequence_id)
        self.session_key = str(session_key)
        self.boundary_tokens = int(boundary_tokens)
        self.state_slot = None if state_slot is None else int(state_slot)
        super().__init__(
            f"rank {self.rank}: sequence {self.sequence_id} (session "
            f"{self.session_key}) is planned to resume at token "
            f"{self.boundary_tokens} on a restored KDA state, but the restore "
            f"failed ({self.reason}: {self.detail}; state_slot="
            f"{self.state_slot}); the wave cannot run this row"
        )


class _RestoreDeclined(Exception):
    """Internal: a named reason the restore core could not finish.

    Never escapes the module. It exists so the attachment path and the
    mirrored follower path share ONE implementation of read-slot-write and
    still report the same named reasons: two copies of that sequence would be
    two places for the fallback accounting to drift.

    ``state_slot`` is the slot the sequence was bound to when the core gave
    up, or ``None`` -- it is what a planned row's failure reports.
    """

    def __init__(self, reason: str, detail: str, state_slot: int | None = None):
        super().__init__(f"{reason}: {detail}")
        self.reason = str(reason)
        self.detail = str(detail)
        self.state_slot = None if state_slot is None else int(state_slot)


# Reasons a hit does NOT end in a restore. Strings, not booleans, because the
# fallback log line and the metrics row both have to say WHICH one happened.
#
# ``record_units_indivisible`` (formerly ``head_sharded_group``): the record
# splits into a fixed number of equal head units, and a group of g ranks reads
# it iff g divides that unit count -- rank r then owns units
# [r*U/g, (r+1)*U/g). A record whose unit count this rank's group size does
# not divide has no whole-unit split for this group; reading a partial unit
# would bind plausible-looking wrong state, so it is refused by name.
DECLINE_RECORD_UNITS_INDIVISIBLE = "record_units_indivisible"
DECLINE_GROUP_MISMATCH = "group_mismatch"
# Since the wave planner decides restores, this one is an INVARIANT: it names
# planner/restore drift and the restore raises after counting it.
DECLINE_SUFFIX_OFFSET = "suffix_offset_mismatch"
DECLINE_ARENA_MISSING = "arena_missing"
DECLINE_ARENA_READ_FAILED = "arena_read_failed"
DECLINE_SLOTS_EXHAUSTED = "slots_exhausted"
DECLINE_SLOT_WRITE_FAILED = "slot_write_failed"
# The wave plan did not materialize this row's frontier, so its compute start
# is not the snapshot boundary and there is no restore to apply. Declined at
# PLAN time, with the planner's own drop reason as the detail.
DECLINE_NOT_PLANNED = "not_planned"

DECLINE_REASONS = (
    DECLINE_RECORD_UNITS_INDIVISIBLE,
    DECLINE_GROUP_MISMATCH,
    DECLINE_SUFFIX_OFFSET,
    DECLINE_ARENA_MISSING,
    DECLINE_ARENA_READ_FAILED,
    DECLINE_SLOTS_EXHAUSTED,
    DECLINE_SLOT_WRITE_FAILED,
    DECLINE_NOT_PLANNED,
)

# Not a decline: the restore seam found a row its wave plan committed to
# restore with neither a live attachment nor a mirrored leader decision to
# restore it from. Only ever the reason of a ``TrajectoryPlannedRestoreFailed``.
FAIL_NO_RESTORE_SOURCE = "no_restore_source"


# ---------------------------------------------------------------------------
# The attachment
# ---------------------------------------------------------------------------


class TrajectoryAttachment:
    """One live reference to a committed frontier record.

    Created by ``TrajectoryRestorer.lookup`` on a hit and consumed exactly once
    by ``restore`` or ``release``. ``consumed`` is what the post-drain counter
    is built on: an attachment that is neither restored nor released is a leak,
    and the registry would refuse to evict its record forever.
    """

    __slots__ = ("_record", "_sequence_id", "_lcp_tokens", "_consumed")

    def __init__(
        self,
        *,
        record: TrajectoryFrontierRecord,
        sequence_id: int,
        lcp_tokens: int,
    ) -> None:
        self._record = record
        self._sequence_id = int(sequence_id)
        self._lcp_tokens = int(lcp_tokens)
        self._consumed = False

    @property
    def record(self) -> TrajectoryFrontierRecord:
        return self._record

    @property
    def session_key(self) -> str:
        return self._record.session_key

    @property
    def sequence_id(self) -> int:
        return self._sequence_id

    @property
    def lcp_tokens(self) -> int:
        return self._lcp_tokens

    @property
    def boundary_tokens(self) -> int:
        return self._record.frontier_boundary_tokens

    @property
    def owning_group_id(self) -> int:
        return self._record.owning_group_id

    @property
    def storage_handle(self) -> int:
        return int(self._record.snapshot.storage_handle)

    @property
    def consumed(self) -> bool:
        return self._consumed

    def _consume(self) -> None:
        if self._consumed:
            raise TrajectoryAttachmentInvalid(
                f"trajectory attachment for session {self.session_key} "
                f"(sequence {self._sequence_id}) was already consumed; a "
                "second release would drop a reference it does not hold"
            )
        self._consumed = True


@dataclass(frozen=True)
class TrajectoryRestoreOutcome:
    """What one successful restore did."""

    session_key: str
    sequence_id: int
    state_slot: int
    boundary_tokens: int
    owning_group_id: int
    restored_bytes: int
    allocated_slot: bool


# ---------------------------------------------------------------------------
# The arena read boundary (tests monkeypatch this)
# ---------------------------------------------------------------------------


class HostKVSnapshotArenaReader:
    """Read a snapshot blob back out of its Host KV pages.

    The exact reverse of ``HostKVSnapshotArenaAllocator._write_blob``, and it
    reads the arena the same way that method wrote it: in ASCENDING group
    order, each group's whole page-table byte window concatenated, the blob
    starting at offset 0 and allowed to straddle a group boundary. Groups past
    the end of the blob are reserved capacity and are not read, exactly as they
    were not written.

    The pages are prefix-resident -- the pseudo sequence that allocated them is
    long gone -- so a row has to exist to resolve them. A fresh NEGATIVE pseudo
    sid is registered, the arena's pages are attached to it as SHARED prefix
    pages (``attach_shared_prefix_pages`` never transfers ownership, so the
    backend still owns them), the window is read, and the row is unregistered.
    ``unregister_sequences`` drops only the page-table entry: the arena keeps
    its pages. ``release_sequence_pages`` is deliberately NOT used here -- the
    arena's pages are not this row's to free.
    """

    def __init__(
        self,
        *,
        host_views_provider: Callable[[], Mapping[int, object]],
        next_pseudo_sid: Callable[[], int],
        torch_module=None,
    ) -> None:
        self._host_views_provider = host_views_provider
        self._next_pseudo_sid = next_pseudo_sid
        self._torch = torch_module

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def direct_page_target(
        self,
        arenas_by_sid: Mapping[int, SnapshotArena],
        unit_indices: Sequence[int],
    ):
        return _build_direct_host_page_target(
            self._host_views_provider, arenas_by_sid, unit_indices
        )

    def read(
        self,
        arena: SnapshotArena,
        *,
        layout: SnapshotLayout,
        unit_index: int = 0,
    ) -> tuple[object, ...]:
        """One unit blob's chunks in ``SNAPSHOT_CHUNK_NAMES`` order, as uint8.

        ``unit_index`` selects WHICH head unit is read and ``layout`` is the
        byte layout of ONE unit. The window is taken from
        ``SnapshotArena.unit_window``, the same method the commit side wrote
        through, so the read and the write cannot derive it differently -- a
        restore that computed the window itself could read a neighbouring
        unit's bytes and bind state that looks entirely plausible.
        ``unit_index=0`` of a one-unit arena is the whole arena, so the
        pre-unit read is unchanged.
        """

        torch = self._torch_module()
        views = dict(self._host_views_provider())
        if not views:
            raise SnapshotArenaCorrupt(
                "no Host KV worker views to read a snapshot arena from"
            )
        needed = int(layout.total_bytes)
        if _direct_page_io(views):
            blob = torch.empty(needed, device="cpu", dtype=torch.uint8)
            _copy_snapshot_pages(views, arena.unit_window(unit_index), (blob,), write=False)
            return blob.split(layout.chunk_bytes)
        pseudo_sid = int(self._next_pseudo_sid())
        if pseudo_sid >= 0:
            raise SnapshotArenaCorrupt(
                "a snapshot arena must be read under a NEGATIVE pseudo "
                f"sequence id so it cannot collide with a real sequence, got "
                f"{pseudo_sid}"
            )
        window_by_group = arena.unit_window(int(unit_index))
        windows: list[object] = []
        collected = 0
        registered: list[int] = []
        try:
            for group_id, page_ids in sorted(window_by_group.items()):
                view = views.get(int(group_id))
                if view is None:
                    raise SnapshotArenaCorrupt(
                        "missing Host KV worker view for snapshot arena group "
                        f"{group_id}"
                    )
                view.register_sequences([pseudo_sid])
                registered.append(int(group_id))
                view.attach_shared_prefix_pages(
                    pseudo_sid, [int(page) for page in page_ids]
                )
                window = view.read_sequence_kv_to_cpu(pseudo_sid)[0]
                flat = window.reshape(-1).view(torch.uint8)
                windows.append(flat)
                collected += int(flat.numel())
                if collected >= needed:
                    break
        finally:
            self._unregister(views, registered, pseudo_sid)
        if collected < needed:
            raise SnapshotArenaCorrupt(
                f"snapshot arena handed back {collected} B of Host pages but "
                f"the blob is {needed} B; the arena no longer matches its "
                "profile"
            )
        blob = windows[0] if len(windows) == 1 else torch.cat(windows)
        chunks = tuple(
            blob[offset : offset + size]
            for offset, size in zip(layout.chunk_offsets, layout.chunk_bytes)
        )
        if len(chunks) != len(SNAPSHOT_CHUNK_NAMES):
            raise TrajectorySnapshotShapeMismatch(
                f"a KDA snapshot is {len(SNAPSHOT_CHUNK_NAMES)} chunks "
                f"({', '.join(SNAPSHOT_CHUNK_NAMES)}), the layout gave "
                f"{len(chunks)}"
            )
        return chunks

    def read_into(
        self,
        arena: SnapshotArena,
        *,
        layout: SnapshotLayout,
        unit_index: int = 0,
        destination,
    ) -> int:
        """Read one unit blob verbatim into a preallocated 1D CPU uint8 buffer.

        Uses ``view.read_sequence_kv_into_buffer`` when available (zero extra
        allocations and no ``torch.cat`` across KV groups), or copies out of
        ``read_sequence_kv_to_cpu`` for views without that method. Returns
        exact bytes written (equal to ``layout.total_bytes``).
        """

        torch = self._torch_module()
        if len(layout.chunk_bytes) != len(SNAPSHOT_CHUNK_NAMES):
            raise TrajectorySnapshotShapeMismatch(
                f"a KDA snapshot is {len(SNAPSHOT_CHUNK_NAMES)} chunks "
                f"({', '.join(SNAPSHOT_CHUNK_NAMES)}), the layout gave "
                f"{len(layout.chunk_bytes)}"
            )
        needed = int(layout.total_bytes)
        if (
            destination.dim() != 1
            or destination.dtype != torch.uint8
            or destination.device.type != "cpu"
            or not destination.is_contiguous()
        ):
            raise TrajectorySnapshotShapeMismatch(
                "snapshot arena read_into requires a 1D contiguous CPU uint8 "
                "destination buffer"
            )
        if int(destination.numel()) < needed:
            raise TrajectorySnapshotShapeMismatch(
                f"snapshot arena destination holds {int(destination.numel())} B "
                f"but the blob needs {needed} B"
            )
        views = dict(self._host_views_provider())
        if not views:
            raise SnapshotArenaCorrupt(
                "no Host KV worker views to read a snapshot arena from"
            )
        if _direct_page_io(views):
            _copy_snapshot_pages(
                views, arena.unit_window(unit_index), (destination[:needed],), write=False
            )
            return needed
        pseudo_sid = int(self._next_pseudo_sid())
        if pseudo_sid >= 0:
            raise SnapshotArenaCorrupt(
                "a snapshot arena must be read under a NEGATIVE pseudo "
                f"sequence id so it cannot collide with a real sequence, got "
                f"{pseudo_sid}"
            )
        window_by_group = arena.unit_window(int(unit_index))
        collected = 0
        registered: list[int] = []
        try:
            for group_id, page_ids in sorted(window_by_group.items()):
                view = views.get(int(group_id))
                if view is None:
                    raise SnapshotArenaCorrupt(
                        "missing Host KV worker view for snapshot arena group "
                        f"{group_id}"
                    )
                view.register_sequences([pseudo_sid])
                registered.append(int(group_id))
                view.attach_shared_prefix_pages(
                    pseudo_sid, [int(page) for page in page_ids]
                )
                remaining = needed - collected
                target_slice = destination.narrow(0, collected, remaining)
                if hasattr(view, "read_sequence_kv_into_buffer"):
                    written = int(
                        view.read_sequence_kv_into_buffer(
                            pseudo_sid, target_slice
                        )
                    )
                    if written < 0 or written > remaining:
                        raise SnapshotArenaCorrupt(
                            f"snapshot arena group {group_id} reported "
                            f"{written} B written into a {remaining} B slice"
                        )
                    collected += written
                else:
                    window = view.read_sequence_kv_to_cpu(pseudo_sid)[0]
                    flat = window.reshape(-1).view(torch.uint8)
                    take = min(int(flat.numel()), remaining)
                    if take > 0:
                        target_slice[:take].copy_(flat[:take])
                    collected += take
                if collected >= needed:
                    break
        finally:
            self._unregister(views, registered, pseudo_sid)
        if collected < needed:
            raise SnapshotArenaCorrupt(
                f"snapshot arena handed back {collected} B of Host pages but "
                f"the blob is {needed} B; the arena no longer matches its "
                "profile"
            )
        return collected

    def _unregister(
        self,
        views: Mapping[int, object],
        registered: Sequence[int],
        pseudo_sid: int,
    ) -> None:
        """Drop the read row from every group it was registered in.

        Page-table only: the arena's pages stay resident. Best effort, because
        this runs from a ``finally`` -- a failure here must not mask the read
        error that sent us into it, and it is reported by name.
        """

        for group_id in sorted({int(value) for value in registered}):
            view = views.get(int(group_id))
            if view is None:
                continue
            try:
                view.unregister_sequences([pseudo_sid])
            except Exception:  # noqa: BLE001 - cleanup is best effort
                logging.warning(
                    "[%s] rank-local unregister of snapshot read row "
                    "pseudo_sid=%s group=%s failed; the arena pages are "
                    "untouched",
                    PREFIX,
                    pseudo_sid,
                    group_id,
                )


# ---------------------------------------------------------------------------
# The H2D / slot boundary (tests monkeypatch this)
# ---------------------------------------------------------------------------


class KDAStateSnapshotWriter:
    """Write a snapshot blob into one sequence's KDA state slot.

    The reverse of ``KDAStateSnapshotReader``: the four chunks go back into
    ``recurrent[:, slot]`` and the three ``conv[:, slot]`` views, in the fixed
    ``SNAPSHOT_CHUNK_NAMES`` order the blob was written in.

    ``allocate_slot`` is the BIND: ``KDAStateGPUManager.allocate_state_item``
    records ``sequence_id -> slot``, which is the same mapping the prefill and
    decode paths resolve through, so no second binding mechanism exists. It is
    idempotent, so ``had_slot`` is captured first: a slot the sequence already
    owned must not be freed by a failed restore.
    """

    supports_direct_page_dma = True

    def __init__(
        self,
        *,
        state_manager_provider: Callable[[], object],
        profile,
        torch_module=None,
    ) -> None:
        self._state_manager_provider = state_manager_provider
        self._profile = profile
        self._torch = torch_module
        self._restore_transfer: _KDADecodeRestoreTransfer | None = None
        self._restore_transfer_key = None

    @property
    def profile(self):
        return self._profile

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _manager(self):
        manager = self._state_manager_provider()
        if manager is None:
            raise TrajectoryStateUnavailable(
                "this model keeps no KDA state pool, so a trajectory snapshot "
                "has nowhere to be restored into"
            )
        return manager

    def has_slot(self, sequence_id: int) -> bool:
        return bool(self._manager().has_sequence_state_item(int(sequence_id)))

    def allocate_slot(
        self, sequence_id: int, *, zero_state: bool = True
    ) -> int:
        """Bind a free slot to the sequence, or report exhaustion by name."""

        manager = self._manager()
        try:
            if zero_state:
                return int(manager.allocate_state_item(int(sequence_id)))
            return int(
                manager.allocate_state_item(int(sequence_id), zero_state=False)
            )
        except Exception as exc:
            if not any(
                marker in str(exc) for marker in _SLOT_PRESSURE_MARKERS
            ):
                # Only slot exhaustion is a capacity outcome. Anything else is
                # a bug and must NOT be downgraded into it.
                raise
            raise KDAStateSlotsExhausted(
                f"no free KDA state slot for sequence {sequence_id}: {exc}"
            ) from exc

    def allocate_slots_without_zero(
        self, sequence_ids: Sequence[int]
    ) -> list[int]:
        """Bind free slots for a full-slot decode restore without zeroing pools."""

        sids = [int(seq_id) for seq_id in sequence_ids]
        if not sids:
            return []
        manager = self._manager()
        batch_fn = getattr(manager, "allocate_slots_without_zero", None)
        if callable(batch_fn):
            try:
                allocated_map = batch_fn(sids)
                return [int(allocated_map[sid]) for sid in sids]
            except Exception as exc:
                if not any(
                    marker in str(exc) for marker in _SLOT_PRESSURE_MARKERS
                ):
                    raise
                raise KDAStateSlotsExhausted(
                    f"no free KDA state slots for {len(sids)} sequence(s): {exc}"
                ) from exc
        allocated: list[int] = []
        slots: list[int] = []
        try:
            for sid in sids:
                slots.append(self.allocate_slot(sid))
                allocated.append(sid)
            return slots
        except BaseException:
            for sid in allocated:
                try:
                    self.release_slot(sid)
                except Exception:
                    pass
            raise

    def release_slot(self, sequence_id: int) -> None:
        self._manager().release_sequence_states([int(sequence_id)])

    def slot_digest(self, sequence_id: int) -> str:
        """Digest of the slot's CURRENT device bytes, commit-comparable.

        Reads the slot back D2H through the SAME flatten-to-uint8 the commit
        reader uses, then digests with the shared helper, so a value equal to
        the commit log's ``digest=`` is a live proof the restored slot holds
        exactly the committed state.
        """

        from batchgen.prefix_reuse.trajectory_commit import (
            snapshot_chunks_digest,
        )

        torch = self._torch_module()
        manager = self._manager()
        slot = int(manager.get_sequence_state_item(int(sequence_id)))
        targets = tuple(t[:, slot] for t in _snapshot_pool_views(manager))
        return snapshot_chunks_digest([
            tensor.contiguous().reshape(-1).to("cpu").view(torch.uint8)
            for tensor in targets
        ])

    def write_slot(
        self, sequence_id: int, chunks: Sequence[object]
    ) -> tuple[int, int]:
        """Copy the blob into the sequence's slot; returns (slot, bytes)."""

        manager = self._manager()
        if not manager.has_sequence_state_item(int(sequence_id)):
            raise TrajectoryStateUnavailable(
                f"sequence {sequence_id} holds no KDA state slot to restore "
                "into; allocate_slot must run first"
            )
        slot = int(manager.get_sequence_state_item(int(sequence_id)))
        targets = tuple(t[:, slot] for t in _snapshot_pool_views(manager))
        if len(chunks) != len(targets):
            raise TrajectorySnapshotShapeMismatch(
                f"a KDA snapshot is {len(targets)} chunks "
                f"({', '.join(SNAPSHOT_CHUNK_NAMES)}), got {len(chunks)}"
            )
        written = 0
        for name, target, chunk in zip(SNAPSHOT_CHUNK_NAMES, targets, chunks):
            written += self._write_tensor(name, target, chunk)
        return slot, written

    def _write_tensor(self, name: str, target, chunk) -> int:
        """One chunk into one strided slot view, bytes checked first."""

        expected = int(target.numel()) * int(target.element_size())
        actual = int(chunk.numel())
        if actual != expected:
            raise TrajectorySnapshotShapeMismatch(
                f"KDA snapshot chunk {name!r} carries {actual} B but the slot "
                f"view holds {expected} B"
            )
        # ``[:, slot]`` is strided over the layer dim, so the DESTINATION is
        # not contiguous; ``copy_`` handles that. The SOURCE has to be
        # contiguous before it can be reinterpreted as the slot's dtype.
        source = chunk.contiguous()
        element = int(target.element_size())
        if element > 1 and int(source.storage_offset()) % element:
            # ``Tensor.view(dtype)`` needs the storage offset divisible by the
            # element-size ratio. Chunks after the first start at their byte
            # offset inside the blob, which is only mis-aligned when a later
            # chunk's dtype is WIDER than the bytes before it (a conv dtype
            # wider than the recurrent one). Copying that chunk is the one
            # case where the restore pays an extra host copy, and it is taken
            # only when the layout forces it -- never on every chunk.
            source = source.clone()
        source = source.view(target.dtype).reshape(target.shape)
        target.copy_(source)
        return expected

    def begin_restore_sequences(
        self,
        sequence_ids: Sequence[int],
        *,
        unit_profile,
        unit_indices: Sequence[int],
        read_unit_into: Callable,
        direct_target=None,
    ) -> PendingRestoreHandle:
        """Start restoring this rank's decode wave from host records without blocking.

        On CUDA devices, submits H2D + unpack to the dedicated background
        transfer/unpack streams and returns a ``PendingRestoreHandle`` whose
        ``done_event`` is awaited on the compute stream by
        ``finish_restore_sequences`` (zero CPU synchronize). On CPU-only
        pools, copies inline and returns an already-completed handle.
        """
        sids = tuple(int(sid) for sid in sequence_ids)
        if not sids:
            return PendingRestoreHandle(
                sequence_ids=(),
                slots=(),
                bytes_per_sequence=0,
                completed=True,
            )
        manager = self._manager()
        slots = tuple(self._slot_for(manager, sid) for sid in sids)
        torch = self._torch_module()
        units = tuple(int(unit) for unit in unit_indices)
        layout = getattr(manager, "recurrent_layout", "kv")
        pools = _snapshot_dma_pools(manager, layout)
        if _cpu_transfer(torch, pools):
            shard = replace(
                unit_profile, num_heads=unit_profile.num_heads * len(units),
                conv_dim=unit_profile.conv_dim * len(units),
            )
            snap_layout = SnapshotLayout(shard)
            unit_bytes = snap_layout.total_bytes // len(units)
            wire = torch.empty((1, len(units), unit_bytes),
                               device="cpu", dtype=torch.uint8)
            native_cpu = direct_target is not None
            for sid, slot in zip(sids, slots, strict=True):
                copied = False
                if native_cpu:
                    copied = _trajectory_commit._copy_kda_snapshot_pages_cpu(
                        wire.reshape(-1, unit_bytes),
                        direct_target.group_layer_bases,
                        direct_target.group_page_bytes,
                        direct_target.group_page_counts,
                        direct_target.unit_page_ids_for((sid,)),
                        unit_bytes,
                        to_host=False,
                    )
                    if not copied:
                        native_cpu = False
                if not copied:
                    _run_page_tasks(read_unit_into, (
                        (sid, unit, wire[0, pos]) for pos, unit in enumerate(units)
                    ))
                _wire_copy(pools, (slot,), wire, snap_layout, pack=False)
            outcomes = tuple((slot, snap_layout.total_bytes) for slot in slots)
            return PendingRestoreHandle(
                sequence_ids=sids,
                slots=slots,
                bytes_per_sequence=snap_layout.total_bytes,
                completed=True,
                outcomes=outcomes,
            )
        key = (pools[0].device, unit_profile, len(units), layout)
        if self._restore_transfer is None or self._restore_transfer_key != key:
            if self._restore_transfer is not None:
                self._restore_transfer.close()
            self._restore_transfer = _KDADecodeRestoreTransfer(
                torch, pools[0].device, unit_profile, len(units)
            )
            self._restore_transfer_key = key
        return self._restore_transfer.begin(
            pools,
            sids,
            slots,
            units,
            read_unit_into,
            direct_target=direct_target,
        )

    def finish_restore_sequences(
        self, handle: PendingRestoreHandle | None
    ) -> int:
        """Order ``compute_stream`` after an in-flight restore without CPU sync.

        Returns the number of sequences restored (0 when ``handle`` is ``None``
        or empty). Populates ``handle.outcomes`` with ``((slot, bytes), ...)``
        in ``handle.sequence_ids`` order.
        """
        if handle is None or not handle.sequence_ids:
            if handle is not None:
                handle.finished = True
            return 0
        if handle.finished:
            raise TrajectoryRestoreError(
                "pending KDA decode restore handle was already finished"
            )
        handle.finished = True
        if not handle.completed:
            assert handle._transfer is not None
            bytes_per_sequence = handle._transfer.finish(handle)
            handle.outcomes = tuple(
                (slot, bytes_per_sequence) for slot in handle.slots
            )
            handle.completed = True
        return len(handle.sequence_ids)

    def abort_restore_sequences(
        self, handle: PendingRestoreHandle | None
    ) -> None:
        """Drain an in-flight async restore so its slots can be safely released."""
        if handle is None or handle.finished:
            return
        handle.finished = True
        if not handle.completed and handle._transfer is not None:
            handle._transfer.abort(handle)
            handle.completed = True

    def restore_sequences(
        self,
        sequence_ids: Sequence[int],
        *,
        unit_profile,
        unit_indices: Sequence[int],
        read_unit_into: Callable,
        direct_target=None,
    ) -> int:
        """Synchronously enqueue and stream-order a decode KDA restore wave."""
        handle = self.begin_restore_sequences(
            sequence_ids,
            unit_profile=unit_profile,
            unit_indices=unit_indices,
            read_unit_into=read_unit_into,
            direct_target=direct_target,
        )
        return self.finish_restore_sequences(handle)

    def write_restore_wave(
        self,
        sequence_ids: Sequence[int],
        *,
        unit_profile,
        unit_indices: Sequence[int],
        read_unit_into: Callable,
        direct_target=None,
    ) -> tuple[tuple[int, int], ...]:
        """Restore this rank's decode wave from host records via direct or pinned H2D.

        Returns ``((slot, bytes_written), ...)`` in ``sequence_ids`` order.
        """
        if not sequence_ids:
            return ()
        handle = self.begin_restore_sequences(
            sequence_ids,
            unit_profile=unit_profile,
            unit_indices=unit_indices,
            read_unit_into=read_unit_into,
            direct_target=direct_target,
        )
        self.finish_restore_sequences(handle)
        return handle.outcomes

    @staticmethod
    def _slot_for(manager, sequence_id: int) -> int:
        if not manager.has_sequence_state_item(int(sequence_id)):
            raise TrajectoryStateUnavailable(
                f"sequence {sequence_id} holds no KDA state slot to restore "
                "into; allocate_slot must run first"
            )
        return int(manager.get_sequence_state_item(int(sequence_id)))


@dataclass
class PendingRestoreHandle:
    """In-flight async KDA decode restore returned by ``begin_restore_sequences``."""

    sequence_ids: tuple[int, ...]
    slots: tuple[int, ...]
    bytes_per_sequence: int
    done_event: object | None = None
    future: object | None = None
    device: object | None = None
    completed: bool = False
    finished: bool = False
    outcomes: tuple[tuple[int, int], ...] = ()
    _torch: object | None = None
    _transfer: object | None = None


_RESTORE_STAGING_TARGET_BYTES = 512 * 1024**2  # per wave buffer/slab, or one oversized slot


def _copy_kda_rows_from_host(source, destination) -> None:
    from batchgen.runtime.native_loader import core_engine

    core_engine.copy_kda_snapshot_rows_from_host(source, destination)


class _KDADecodeRestoreTransfer:
    """DMA directly from Host KV or fill two pinned slabs, then unpack after H2D.

    Double-buffered on the device: two cached wave buffers
    (``self._wave_device``, pre-sized to ``self._capacity`` once at init and
    reused across restore waves with zero dynamic growth or unpack-stream sync)
    alternate over the chunks. Chunk i+1's H2D (direct Host-page DMA or pinned
    slab copy) runs on the copy stream while chunk i unpacks into the state
    slots on the unpack stream; ``h2d_done[b]`` hands buffer b to the unpack
    and ``unpack_done[b]`` hands it back to the next H2D, kept across waves
    because the compute stream, not the host, waits for a wave's unpacks.
    A pinned slab is reusable as soon as its H2D completes (``copy_done``).
    """

    def __init__(self, torch, device, unit_profile, unit_count: int):
        self._torch = torch
        self._device = device
        self._unit_count = int(unit_count)
        if self._unit_count <= 0:
            raise TrajectorySnapshotShapeMismatch(
                "decode KDA restore needs at least one head unit, got "
                f"{unit_count}"
            )
        shard_profile = replace(
            unit_profile,
            num_heads=int(unit_profile.num_heads) * self._unit_count,
            conv_dim=int(unit_profile.conv_dim) * self._unit_count,
        )
        self._shard_layout = SnapshotLayout(profile=shard_profile)
        self._capacity = max(
            1, _RESTORE_STAGING_TARGET_BYTES // self._shard_layout.total_bytes
        )
        self._staging: tuple | None = None
        self._stream = torch.cuda.Stream(device=device)
        self._compute_ready = torch.cuda.Event()
        self._copy_done = tuple(torch.cuda.Event() for _ in range(2))
        self._restore_done = torch.cuda.Event()
        self._slab_in_flight = [False, False]
        # Pre-size the two device wave buffers to full capacity once at init so
        # no mid-wave reallocation or _unpack_stream.synchronize() ever occurs.
        self._wave_device: tuple | None = None
        self._buffer_in_flight = [False, False]
        self._allocate_wave_device()
        self._unpack_stream = None
        self._h2d_done: tuple | None = None
        self._unpack_done: tuple | None = None
        # Cached 2-slot pinned int64 ring + device vector for async H2D of
        # fragmented slot indices on CUDA (zero pageable H2D sync).
        self._slot_idx_host: list | None = None
        self._slot_idx_dev = None
        self._slot_idx_done: tuple | None = None
        self._slot_idx_in_flight = [False, False]
        self._slot_idx_ring = 0
        # A fresh thread's current CUDA device is 0, not this rank's; bind
        # the pool's device once at thread start so no CUDA call in this
        # executor runs under (and retains) a foreign device-0 context.
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kda-restore",
            initializer=torch.cuda.set_device,
            initargs=(device,),
        )

    def _allocate_wave_device(self):
        torch = self._torch
        unit_bytes = self._shard_layout.total_bytes // self._unit_count
        with torch.inference_mode(False):
            self._wave_device = tuple(
                torch.empty(
                    (self._capacity, self._unit_count, unit_bytes),
                    dtype=torch.uint8,
                    device=self._device,
                )
                for _ in range(2)
            )
        self._buffer_in_flight = [False, False]
        return self._wave_device

    def _make_slab(self, layout: SnapshotLayout):
        slab = self._torch.empty(
            self._capacity * layout.total_bytes,
            dtype=self._torch.uint8,
            device="cpu",
            pin_memory=True,
        )
        return slab.view(self._capacity, self._unit_count, -1)

    def _ensure_staging(self):
        if self._staging is None:
            with self._torch.inference_mode(False):
                self._staging = tuple(
                    self._make_slab(self._shard_layout) for _ in range(2)
                )
        return self._staging

    def _ensure_unpack_pipeline(self):
        if self._unpack_stream is None:
            torch = self._torch
            self._unpack_stream = torch.cuda.Stream(device=self._device)
            self._h2d_done = tuple(torch.cuda.Event() for _ in range(2))
            self._unpack_done = tuple(torch.cuda.Event() for _ in range(2))
        return self._unpack_stream, self._h2d_done, self._unpack_done

    def _ensure_wave_device(self):
        """Return the two pre-sized device wave buffers (full capacity)."""
        if self._wave_device is None:
            return self._allocate_wave_device()
        return self._wave_device

    def _stage_wave_slot_indices(self, ordered_slots: Sequence[int], unpack_stream):
        """Stage a wave's slot indices onto the device via cached pinned async H2D.

        Returns a 1D ``torch.long`` tensor on ``self._device`` (or ``None``
        when every chunk is trivially contiguous), uploaded once per wave on
        ``unpack_stream`` so fragmented ``_wire_copy`` launches pay zero
        pageable H2D synchronization.
        """
        count = len(ordered_slots)
        if count <= 1 or ordered_slots[-1] - ordered_slots[0] == count - 1:
            return None
        import torch as real_torch

        if getattr(self._device, "type", None) != "cuda":
            return real_torch.tensor(
                ordered_slots, dtype=real_torch.long, device=self._device
            )
        ring = self._slot_idx_ring
        self._slot_idx_ring = 1 - ring
        if self._slot_idx_done is None:
            self._slot_idx_done = tuple(real_torch.cuda.Event() for _ in range(2))
            self._slot_idx_host = [None, None]
        if self._slot_idx_in_flight[ring]:
            self._slot_idx_done[ring].synchronize()
            self._slot_idx_in_flight[ring] = False
        host = self._slot_idx_host[ring]
        if host is None or int(host.numel()) < count:
            alloc = max(count, self._capacity, 64)
            with real_torch.inference_mode(False):
                host = real_torch.empty(
                    alloc, dtype=real_torch.long, device="cpu", pin_memory=True
                )
            self._slot_idx_host[ring] = host
        if self._slot_idx_dev is None or int(self._slot_idx_dev.numel()) < count:
            alloc = max(count, self._capacity, 64)
            with real_torch.inference_mode(False):
                self._slot_idx_dev = real_torch.empty(
                    alloc, dtype=real_torch.long, device=self._device
                )
        host_slice = host[:count]
        host_slice.copy_(real_torch.tensor(ordered_slots, dtype=real_torch.long))
        dev_slice = self._slot_idx_dev[:count]
        with real_torch.cuda.stream(unpack_stream):
            dev_slice.copy_(host_slice, non_blocking=True)
            self._slot_idx_done[ring].record(unpack_stream)
        self._slot_idx_in_flight[ring] = True
        return dev_slice

    def close(self) -> None:
        if any(self._slab_in_flight):
            self._stream.synchronize()
            self._slab_in_flight = [False] * len(self._slab_in_flight)
        if self._unpack_stream is not None and any(self._buffer_in_flight):
            self._unpack_stream.synchronize()
        self._buffer_in_flight = [False, False]
        self._wave_device = None
        self._staging = None
        self._slot_idx_host = None
        self._slot_idx_dev = None
        self._slot_idx_done = None
        self._slot_idx_in_flight = [False, False]
        self._executor.shutdown(wait=True)

    def begin(
        self,
        pools,
        sequence_ids,
        slots,
        unit_indices,
        read_unit_into,
        *,
        direct_target=None,
    ) -> PendingRestoreHandle:
        sids = tuple(int(sid) for sid in sequence_ids)
        slot_tuple = tuple(int(slot) for slot in slots)
        if not sids:
            return PendingRestoreHandle(
                sequence_ids=(),
                slots=(),
                bytes_per_sequence=0,
                completed=True,
                _torch=self._torch,
                _transfer=self,
            )
        torch = self._torch
        if len(sids) != len(slot_tuple):
            raise TrajectorySnapshotShapeMismatch(
                "decode KDA restore sequence_ids and slots length mismatch"
            )
        if len(unit_indices) != self._unit_count:
            raise TrajectorySnapshotShapeMismatch(
                f"decode KDA restore expected {self._unit_count} unit(s), "
                f"got {len(unit_indices)}"
            )
        if len(set(slot_tuple)) != len(slot_tuple):
            raise TrajectorySnapshotShapeMismatch(
                "decode KDA rows share a state slot"
            )
        destinations = pools
        compute_stream = torch.cuda.current_stream(device=self._device)
        # Order allocate_slot's reset_state_items zero-fills (and any prior
        # compute-stream work on recycled slots) strictly before H2D writes.
        self._compute_ready.record(compute_stream)
        future = self._executor.submit(
            self._drain,
            destinations,
            sids,
            slot_tuple,
            tuple(unit_indices),
            read_unit_into,
            direct_target,
        )
        return PendingRestoreHandle(
            sequence_ids=sids,
            slots=slot_tuple,
            bytes_per_sequence=self._shard_layout.total_bytes,
            done_event=self._restore_done,
            future=future,
            device=self._device,
            completed=False,
            _torch=torch,
            _transfer=self,
        )

    def finish(self, handle: PendingRestoreHandle) -> int:
        if handle.future is not None:
            handle.future.result()
        # GPU-GPU ordering: decode kernels on the compute stream wait for the
        # final unpack without an extra host-side synchronize.
        compute_stream = self._torch.cuda.current_stream(device=self._device)
        compute_stream.wait_event(handle.done_event)
        return int(handle.bytes_per_sequence)

    def abort(self, handle: PendingRestoreHandle) -> None:
        if handle.future is not None:
            try:
                handle.future.result()
            except BaseException:
                pass
        if any(self._slab_in_flight):
            self._stream.synchronize()
            self._slab_in_flight = [False] * len(self._slab_in_flight)
        if self._unpack_stream is not None and any(self._buffer_in_flight):
            self._unpack_stream.synchronize()
            self._buffer_in_flight = [False, False]

    def run(
        self,
        pools,
        sequence_ids,
        slots,
        unit_indices,
        read_unit_into,
        *,
        direct_target=None,
    ) -> int:
        if not sequence_ids:
            return 0
        handle = self.begin(
            pools,
            sequence_ids,
            slots,
            unit_indices,
            read_unit_into,
            direct_target=direct_target,
        )
        return self.finish(handle)

    def _drain(
        self,
        destinations,
        sequence_ids,
        slots,
        unit_indices,
        read_unit_into,
        direct_target=None,
    ) -> None:
        torch = self._torch
        order = sorted(range(len(slots)), key=slots.__getitem__)
        ordered_sids = [sequence_ids[index] for index in order]
        ordered_slots = [slots[index] for index in order]
        unit_bytes = self._shard_layout.total_bytes // self._unit_count
        direct_active = direct_target is not None
        direct_read_any = False
        unpack_stream, h2d_done, unpack_done = self._ensure_unpack_pipeline()
        wave_slot_indices = self._stage_wave_slot_indices(
            ordered_slots, unpack_stream
        )

        def unpack(buf_idx, chunk_slots, device_slice, chunk_slot_indices):
            # Buffer b's H2D is queued: unpack it on the unpack stream while
            # the copy stream moves on to the next chunk's H2D.
            h2d_done[buf_idx].record(self._stream)
            with torch.cuda.stream(unpack_stream):
                unpack_stream.wait_event(h2d_done[buf_idx])
                _wire_copy(
                    destinations,
                    chunk_slots,
                    device_slice,
                    self._shard_layout,
                    pack=False,
                    slot_indices=chunk_slot_indices,
                )
                unpack_done[buf_idx].record(unpack_stream)
            self._buffer_in_flight[buf_idx] = True

        with torch.inference_mode(), torch.cuda.stream(self._stream):
            self._stream.wait_event(self._compute_ready)
            try:
                wave_device = self._ensure_wave_device()
                for chunk_no, start in enumerate(
                    range(0, len(ordered_slots), self._capacity)
                ):
                    stop = start + self._capacity
                    chunk_sids = ordered_sids[start:stop]
                    chunk_slots = ordered_slots[start:stop]
                    chunk_slot_indices = (
                        None
                        if wave_slot_indices is None
                        else wave_slot_indices[start:stop]
                    )
                    buf_idx = chunk_no % len(wave_device)
                    device_slice = wave_device[buf_idx][:len(chunk_slots)]
                    if self._buffer_in_flight[buf_idx]:
                        # Buffer b's previous unpack (this wave or the last)
                        # must read it out before the H2D overwrites it.
                        self._stream.wait_event(unpack_done[buf_idx])

                    if direct_active:
                        unit_page_ids = direct_target.unit_page_ids_for(chunk_sids)
                        ok = _trajectory_commit._dma_kda_snapshot_pages_batch(
                            device_slice.reshape(-1, unit_bytes),
                            direct_target.group_layer_bases,
                            direct_target.group_page_bytes,
                            direct_target.group_page_counts,
                            unit_page_ids,
                            unit_bytes,
                            to_host=False,
                        )
                        if ok:
                            unpack(
                                buf_idx,
                                chunk_slots,
                                device_slice,
                                chunk_slot_indices,
                            )
                            direct_read_any = True
                            continue
                        if direct_read_any:
                            raise SnapshotArenaCorrupt(
                                "direct KDA GPU DMA became unavailable mid-wave"
                            )
                        direct_active = False

                    staging = self._ensure_staging()
                    ring_index = chunk_no % len(staging)
                    if self._slab_in_flight[ring_index]:
                        self._copy_done[ring_index].synchronize()
                        self._slab_in_flight[ring_index] = False
                    self._fill_chunk(
                        ring_index,
                        chunk_sids,
                        unit_indices,
                        read_unit_into,
                        direct_target,
                    )
                    host = staging[ring_index][:len(chunk_slots)]
                    _copy_kda_rows_from_host(
                        host.flatten(1), device_slice.flatten(1)
                    )
                    # The slab is free once its H2D lands, not after unpack.
                    self._copy_done[ring_index].record(self._stream)
                    self._slab_in_flight[ring_index] = True
                    unpack(
                        buf_idx,
                        chunk_slots,
                        device_slice,
                        chunk_slot_indices,
                    )
                # The unpack stream runs the chunks in order: its last unpack
                # covers every H2D and unpack of the wave.
                self._restore_done.record(unpack_stream)
            except BaseException:
                # A host read or enqueue may fail while an earlier slab's DMA
                # or a buffer's unpack is still running; drain both before
                # rollback frees the slots.
                self._stream.synchronize()
                if unpack_stream is not self._stream:
                    unpack_stream.synchronize()
                self._slab_in_flight = [False] * len(self._slab_in_flight)
                self._buffer_in_flight = [False] * len(self._buffer_in_flight)
                raise
            finally:
                wave_device = None

    def _fill_chunk(
        self,
        ring_index: int,
        sequence_ids,
        unit_indices,
        read_unit_into,
        direct_target=None,
    ) -> None:
        slab = self._staging[ring_index]
        if direct_target is not None:
            unit_bytes = self._shard_layout.total_bytes // self._unit_count
            host_rows = slab[:len(sequence_ids)]
            if _trajectory_commit._copy_kda_snapshot_pages_cpu(
                host_rows.reshape(-1, unit_bytes),
                direct_target.group_layer_bases,
                direct_target.group_page_bytes,
                direct_target.group_page_counts,
                direct_target.unit_page_ids_for(sequence_ids),
                unit_bytes,
                to_host=False,
            ):
                return
        _run_page_tasks(
            read_unit_into,
            ((sid, unit, slab[column, pos])
             for column, sid in enumerate(sequence_ids)
             for pos, unit in enumerate(unit_indices)),
        )


# ---------------------------------------------------------------------------
# The restorer
# ---------------------------------------------------------------------------


class TrajectoryRestorer:
    """Lookup, attach, restore and release, for one worker rank.

    Reads the committer's registry and its handle->arena table; owns no record
    lifetime of its own. The committer stays the single owner of what a
    frontier IS, so a restore cannot invent a record the commit path would not
    recognise.
    """

    def __init__(
        self,
        *,
        rank: int,
        committer,
        arena_reader,
        state_writer,
        attention_group_size: int = 1,
        group_rank: int = 0,
        logger=None,
    ) -> None:
        self._rank = int(rank)
        self._committer = committer
        self._arena_reader = arena_reader
        self._state_writer = state_writer
        self._attention_group_size = int(attention_group_size)
        if self._attention_group_size <= 0:
            raise TrajectoryRestoreError(
                "attention_group_size must be positive, got "
                f"{attention_group_size}"
            )
        if not 0 <= int(group_rank) < self._attention_group_size:
            raise TrajectoryRestoreError(
                f"group_rank {group_rank} is outside a "
                f"{self._attention_group_size}-rank owning group"
            )
        # WHICH head slice this rank restores: its own position inside the
        # owning group. WHICH record units that is depends on each record's
        # own unit count, so the unit span is derived per restore from the
        # arena's stamp (``rank_unit_window``), never assumed from the group.
        self._group_rank = int(group_rank)
        self._logger = logger if logger is not None else logging
        self._live_attachments = 0
        self._lookups = 0
        self._hits = 0
        self._restores = 0
        self._declines: dict[str, int] = {}

    # -- read ---------------------------------------------------------------

    @property
    def committer(self):
        return self._committer

    @property
    def live_attachments(self) -> int:
        """Attachments taken and not yet consumed. Zero at drain."""

        return self._live_attachments

    def counters(self) -> dict[str, int]:
        """The drain-counter surface: flat ints for the metrics row."""

        fields = {
            "trajectory_lookups": int(self._lookups),
            "trajectory_hits": int(self._hits),
            "trajectory_restores": int(self._restores),
            "trajectory_live_attachments": int(self._live_attachments),
            "trajectory_declines": int(sum(self._declines.values())),
        }
        for reason in DECLINE_REASONS:
            fields[f"trajectory_decline_{reason}"] = int(
                self._declines.get(reason, 0)
            )
        return fields

    # -- lookup + attach ----------------------------------------------------

    def lookup(
        self,
        *,
        namespace_digest: Sequence[int],
        prompt_token_ids: Sequence[int],
        sequence_id: int,
    ) -> TrajectoryAttachment | None:
        """Resolve a prompt against the frontier registry and pin a hit.

        ``None`` is a miss, including a partial LCP: the predicate is binary,
        so the pages below a divergence point are never half-used. A hit takes
        a reference BEFORE returning, so the record cannot be evicted between
        here and the restore -- ``TrajectoryFrontierRegistry.evict`` refuses a
        referenced record by name, which is Slice 1a's semantics and the reason
        the reference is taken at admission rather than at materialization.
        """

        self._lookups += 1
        resolution = self._committer.registry.resolve(
            namespace_digest=namespace_digest,
            prompt_token_ids=prompt_token_ids,
        )
        if not resolution.hit:
            self._logger.info(
                "[%s] rank=%s seq=%s MISS: longest frontier agreement is %s "
                "token(s), which reaches no committed frontier boundary; the "
                "prompt is prefilled in full",
                PREFIX,
                self._rank,
                int(sequence_id),
                int(resolution.lcp_tokens),
            )
            return None
        record = resolution.record
        record.acquire()
        self._live_attachments += 1
        self._hits += 1
        attachment = TrajectoryAttachment(
            record=record,
            sequence_id=int(sequence_id),
            lcp_tokens=int(resolution.lcp_tokens),
        )
        self._logger.info(
            "[%s] rank=%s seq=%s HIT session=%s boundary=%s lcp=%s "
            "group=%s refcount=%s",
            PREFIX,
            self._rank,
            int(sequence_id),
            attachment.session_key,
            attachment.boundary_tokens,
            attachment.lcp_tokens,
            attachment.owning_group_id,
            record.refcount,
        )
        return attachment

    # -- release ------------------------------------------------------------

    def release(self, attachment: TrajectoryAttachment) -> None:
        """Consume an attachment, dropping its reference on the record.

        The registry keeps its OWN reference, so this never evicts a frontier;
        it only lets a later eviction succeed.
        """

        attachment._consume()
        self._live_attachments -= 1
        attachment.record.release()

    def decline(
        self,
        attachment: TrajectoryAttachment,
        *,
        reason: str,
        detail: str = "",
    ) -> None:
        """Release an attachment and say by name why no restore happened.

        For a row that recomputes from its own start: the plan-time
        ``not_planned`` decline, and a unit-split or group refusal of a row whose
        compute does not start at the boundary. A row whose compute DOES
        start there is never declined -- it fails loud, see
        ``TrajectoryPlannedRestoreFailed``.
        """

        self._count_decline(reason)
        self._logger.warning(
            "[%s] rank=%s seq=%s session=%s FALLBACK reason=%s boundary=%s "
            "%s; trajectory reuse degrades to full recompute",
            PREFIX,
            self._rank,
            attachment.sequence_id,
            attachment.session_key,
            reason,
            attachment.boundary_tokens,
            _attributed_detail(reason, detail),
        )
        self.release(attachment)

    def _count_decline(self, reason: str) -> None:
        """Count one refusal under its name; an unknown name is refused."""

        if reason not in DECLINE_REASONS:
            raise TrajectoryAttachmentInvalid(
                f"unknown trajectory decline reason {reason!r}; known reasons "
                "are " + ", ".join(DECLINE_REASONS)
            )
        self._declines[reason] = self._declines.get(reason, 0) + 1

    def _fail_planned(
        self,
        *,
        reason: str,
        detail: str,
        sequence_id: int,
        session_key: str,
        boundary_tokens: int,
        state_slot: int | None = None,
        attachment: TrajectoryAttachment | None = None,
    ) -> NoReturn:
        """Count, log and raise the refusal of a row planned at the boundary.

        Both restore paths end a planned row's refusal here, so the counter,
        the log line and the raised error cannot differ between the leader
        and a follower. The attachment, when there is one, is consumed first,
        so the raise leaks no reference.
        """

        self._count_decline(reason)
        self._logger.error(
            "[%s] rank=%s seq=%s session=%s PLANNED_RESTORE_FAILED reason=%s "
            "boundary=%s state_slot=%s %s; the row is planned to resume at "
            "the boundary and cannot run without the restored state",
            PREFIX,
            self._rank,
            int(sequence_id),
            session_key,
            reason,
            int(boundary_tokens),
            state_slot,
            _attributed_detail(reason, detail),
        )
        if attachment is not None:
            self.release(attachment)
        raise TrajectoryPlannedRestoreFailed(
            reason=reason,
            detail=detail,
            rank=self._rank,
            sequence_id=int(sequence_id),
            session_key=str(session_key),
            boundary_tokens=int(boundary_tokens),
            state_slot=state_slot,
        )

    def _refuse(
        self,
        attachment: TrajectoryAttachment,
        *,
        planned: bool,
        reason: str,
        detail: str,
    ) -> None:
        """A unit-split or group refusal on the attachment path.

        Raised iff the row is planned. ``planned`` is the plan handshake
        itself (compute start == boundary): exactly the rows whose suffix
        would otherwise run on a state that does not hold the prefix. Any
        other row recomputes from its own start and is declined.
        """

        if planned:
            self._fail_planned(
                reason=reason,
                detail=detail,
                sequence_id=attachment.sequence_id,
                session_key=attachment.session_key,
                boundary_tokens=attachment.boundary_tokens,
                attachment=attachment,
            )
        self.decline(attachment, reason=reason, detail=detail)

    # -- restore ------------------------------------------------------------

    def restore(
        self,
        attachment: TrajectoryAttachment,
        *,
        serving_group_id: int,
        compute_cached_tokens: int,
    ) -> TrajectoryRestoreOutcome | None:
        """Write the pinned snapshot into a KDA slot, before suffix prefill.

        ``None`` means the sequence recomputes from its own start: the
        attachment is released and the reason logged. Only a row whose
        compute does NOT start at the boundary can get it (a unit-split or
        group refusal); such a row does not depend on the snapshot. Every
        refusal of a row whose compute starts at the boundary -- unit split,
        group, arena,
        slot capacity or slot write -- is counted under its name and raised
        as ``TrajectoryPlannedRestoreFailed``, after the attachment is
        consumed: the wave is already built around that start.

        Only a row the wave planner materialized reaches this call, and the
        planner set its compute start to exactly the boundary. Two checks
        guard that hand-off:

        * token identity -- the prompt's first ``boundary_tokens`` tokens are
          the frontier's (``lcp_tokens >= boundary_tokens``, which the
          registry lookup established). A divergence below the boundary is a
          lookup MISS and never yields an attachment, so an attachment that
          fails this is invalid and is refused by raising;
        * the plan handshake -- ``compute_cached_tokens`` is the position the
          suffix prefill will start at, and the restored state is the state
          after exactly ``boundary_tokens`` tokens, so the two must be EQUAL.
          That is an identity, not a tolerance: a suffix that starts one token
          early would re-apply that token on top of a state that already
          contains it, and one that starts late would skip one. Since the
          planner makes it true, a mismatch is planner/restore drift: it is
          counted under ``suffix_offset_mismatch`` and then raised.
        """

        if attachment.consumed:
            raise TrajectoryAttachmentInvalid(
                f"trajectory attachment for session {attachment.session_key} "
                "was already consumed; it cannot be restored"
            )
        if int(attachment.lcp_tokens) < attachment.boundary_tokens:
            # Consumed first, so the refusal leaks no reference.
            self.release(attachment)
            raise TrajectoryAttachmentInvalid(
                f"trajectory attachment for session {attachment.session_key} "
                f"(sequence {attachment.sequence_id}) agrees with the frontier "
                f"on {int(attachment.lcp_tokens)} token(s), fewer than its "
                f"{attachment.boundary_tokens}-token boundary; a lookup never "
                "hands out such an attachment"
            )
        # The plan handshake: a row whose compute starts at the boundary is
        # the plan's to restore, and the wave around it is already fixed.
        planned = int(compute_cached_tokens) == attachment.boundary_tokens
        record_units = int(attachment.record.unit_count)
        if record_units % self._attention_group_size:
            # The record splits into ``record_units`` equal head units, and a
            # group of g ranks reads it iff g divides that count (rank r owns
            # units [r*U/g, (r+1)*U/g)) -- the record does NOT have to be
            # written by a group of this size. A unit count this group size
            # does not divide has no whole-unit split for this rank; reading
            # a partial unit would bind plausible-looking wrong state, so it
            # is refused by name rather than reinterpreted.
            self._refuse(
                attachment,
                planned=planned,
                reason=DECLINE_RECORD_UNITS_INDIVISIBLE,
                detail=(
                    f"the record splits into {record_units} head unit(s), "
                    "which this rank's "
                    f"{self._attention_group_size}-rank group does not divide"
                ),
            )
            return None
        if int(serving_group_id) != attachment.owning_group_id:
            self._refuse(
                attachment,
                planned=planned,
                reason=DECLINE_GROUP_MISMATCH,
                detail=(
                    f"serving_group={int(serving_group_id)} but the snapshot "
                    f"is head-sharded for group {attachment.owning_group_id}"
                ),
            )
            return None
        if not planned:
            detail = (
                f"suffix prefill starts at token {int(compute_cached_tokens)} "
                "but the snapshot is the state after "
                f"{attachment.boundary_tokens} tokens"
            )
            self.decline(
                attachment, reason=DECLINE_SUFFIX_OFFSET, detail=detail
            )
            raise TrajectoryRestorePlanDrift(
                f"sequence {attachment.sequence_id} (session "
                f"{attachment.session_key}) reached the restore planned, but "
                f"its {detail}; the wave plan and the restore disagree"
            )

        # From here on the row is planned, so every refusal is raised.
        sequence_id = attachment.sequence_id
        arena = self._committer.arena_for(attachment.storage_handle)
        if arena is None:
            self._fail_planned(
                reason=DECLINE_ARENA_MISSING,
                detail=(
                    f"storage handle {attachment.storage_handle} has no "
                    "snapshot arena"
                ),
                sequence_id=sequence_id,
                session_key=attachment.session_key,
                boundary_tokens=attachment.boundary_tokens,
                attachment=attachment,
            )

        try:
            slot, written, had_slot, slot_digest = self._read_window_and_bind_slot(
                arena=arena,
                layout=self._committer.unit_layout,
                sequence_id=sequence_id,
            )
        except _RestoreDeclined as declined:
            self._fail_planned(
                reason=declined.reason,
                detail=declined.detail,
                sequence_id=sequence_id,
                session_key=attachment.session_key,
                boundary_tokens=attachment.boundary_tokens,
                state_slot=declined.state_slot,
                attachment=attachment,
            )

        # The restore is complete: the slot holds the committed state and the
        # sequence is bound to it. The attachment has done its job, so it is
        # consumed here -- the frontier advances only at the NEXT commit, so a
        # successful restore advances nothing.
        self.release(attachment)
        self._restores += 1
        self._logger.info(
            "[%s] rank=%s seq=%s session=%s RESTORED boundary=%s slot=%s "
            "bytes=%s digest=%s group=%s allocated_slot=%s; suffix prefill "
            "resumes at token %s",
            PREFIX,
            self._rank,
            sequence_id,
            attachment.session_key,
            attachment.boundary_tokens,
            slot,
            written,
            slot_digest,
            attachment.owning_group_id,
            not had_slot,
            int(compute_cached_tokens),
        )
        return TrajectoryRestoreOutcome(
            session_key=attachment.session_key,
            sequence_id=sequence_id,
            state_slot=int(slot),
            boundary_tokens=attachment.boundary_tokens,
            owning_group_id=attachment.owning_group_id,
            restored_bytes=int(written),
            allocated_slot=not had_slot,
        )

    # -- the shared core ----------------------------------------------------

    def _read_window_and_bind_slot(
        self, *, arena, layout, sequence_id: int
    ) -> tuple[int, int, bool, str]:
        """Read THIS rank's unit windows and write them into the slot.

        ``layout`` is the byte layout of ONE record unit. The rank's unit
        span comes from the ARENA's own unit count through
        ``rank_unit_window`` -- the same owner the commit side derives its
        windows from -- so the read never assumes the record was written by a
        group of this rank's size. The units are read in unit order and
        reassembled along the head/channel dimension into this rank's slice.

        Returns ``(slot, bytes_written, had_slot, slot_digest)``. Every
        failure leaves the pool exactly as it found it and is raised as
        ``_RestoreDeclined`` with the name the caller reports, and the slot
        the sequence was bound to when it failed -- the attachment path and
        the mirrored follower path therefore produce identical reasons and
        identical cleanup.
        """

        try:
            unit_indices = rank_unit_window(
                unit_count=int(arena.unit_count),
                group_size=self._attention_group_size,
                group_rank=self._group_rank,
            )
            unit_chunks = [
                self._arena_reader.read(arena, layout=layout, unit_index=unit)
                for unit in unit_indices
            ]
            chunks = merge_unit_chunks(unit_chunks, unit_profile=layout.profile)
        except Exception as exc:  # noqa: BLE001 - fail-safe by contract
            self._logger.exception(
                "[%s] rank=%s seq=%s reading the snapshot arena failed",
                PREFIX,
                self._rank,
                int(sequence_id),
            )
            raise _RestoreDeclined(
                DECLINE_ARENA_READ_FAILED, f"{type(exc).__name__}: {exc}"
            ) from exc

        # Captured BEFORE the allocation, because allocate_state_item is
        # idempotent: a slot the sequence already owned must survive a failed
        # restore, and only a slot THIS restore took may be handed back.
        try:
            had_slot = self._state_writer.has_slot(int(sequence_id))
        except Exception as exc:  # noqa: BLE001 - fail-safe by contract
            raise _RestoreDeclined(
                DECLINE_SLOT_WRITE_FAILED, f"{type(exc).__name__}: {exc}"
            ) from exc
        try:
            bound_slot = int(self._state_writer.allocate_slot(int(sequence_id)))
        except KDAStateSlotsExhausted as exc:
            raise _RestoreDeclined(DECLINE_SLOTS_EXHAUSTED, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - fail-safe by contract
            self._logger.exception(
                "[%s] rank=%s seq=%s binding a KDA slot failed",
                PREFIX,
                self._rank,
                int(sequence_id),
            )
            raise _RestoreDeclined(
                DECLINE_SLOT_WRITE_FAILED, f"{type(exc).__name__}: {exc}"
            ) from exc

        try:
            slot, written = self._state_writer.write_slot(
                int(sequence_id), chunks
            )
        except Exception as exc:  # noqa: BLE001 - fail-safe by contract
            self._logger.exception(
                "[%s] rank=%s seq=%s writing the snapshot into its KDA slot "
                "failed",
                PREFIX,
                self._rank,
                int(sequence_id),
            )
            if not had_slot:
                # The slot was taken by THIS restore and holds a half-written
                # state; hand it back so the pool does not leak it and no
                # later sequence inherits the partial bytes.
                try:
                    self._state_writer.release_slot(int(sequence_id))
                except Exception:  # noqa: BLE001 - cleanup is best effort
                    self._logger.exception(
                        "[%s] rank=%s seq=%s could not release the KDA slot a "
                        "failed restore had taken",
                        PREFIX,
                        self._rank,
                        int(sequence_id),
                    )
            raise _RestoreDeclined(
                DECLINE_SLOT_WRITE_FAILED,
                f"{type(exc).__name__}: {exc}",
                state_slot=bound_slot,
            ) from exc
        try:
            # D2H readback of the slot just written, digested with the SAME
            # helper the commit side logs with: equal values are the live
            # bit-exactness proof. Best effort -- a digest failure must not
            # decline a restore that already succeeded.
            slot_digest = self._state_writer.slot_digest(int(sequence_id))
        except Exception:  # noqa: BLE001 - diagnostics only
            slot_digest = "unavailable"
        return int(slot), int(written), bool(had_slot), slot_digest

    # -- the mirrored (follower) restore ------------------------------------

    def restore_mirrored_units(
        self,
        *,
        sequence_id: int,
        arena,
        layout,
        session_key: str,
        boundary_tokens: int,
        lcp_tokens: int,
        owning_group_id: int,
        serving_group_id: int,
        compute_cached_tokens: int,
    ) -> TrajectoryRestoreOutcome | None:
        """Restore this rank's head slice from the LEADER's mirrored decision.

        Why a follower has no record of its own: a frontier record's lifetime
        is allocator state -- the arena's pages are retained and released by
        exactly one rank. If every rank of the group kept its own record, a
        leader-side eviction would free the arena while G-1 stale records still
        named it, and those ranks would restore freed pages. So the group keeps
        ONE registry, on the leader, and the followers take the leader's
        decision for the pass through the host-KV mirror. Hit/miss and
        commit/skip therefore cannot differ across the group: there is only one
        decision to begin with.

        The leader's own attachment pins the arena for the whole pass, which is
        what makes it safe for this rank to read pages it holds no reference
        to.

        ``None`` means this rank recomputes, with the reason named -- the same
        reasons, the same counters and the same outcomes as the attachment
        path: ``lcp_tokens`` is the LEADER's lookup agreement and must reach
        the boundary, a suffix start other than the boundary is
        planner/restore drift, counted and then raised, and every refusal of
        a row whose compute starts at the boundary is counted and raised as
        ``TrajectoryPlannedRestoreFailed``.
        """

        if int(lcp_tokens) < int(boundary_tokens):
            raise TrajectoryAttachmentInvalid(
                f"the mirrored restore of sequence {int(sequence_id)} (session "
                f"{session_key}) agrees with the frontier on {int(lcp_tokens)} "
                f"token(s), fewer than its {int(boundary_tokens)}-token "
                "boundary; the leader's lookup never hits such a prompt"
            )
        self._lookups += 1
        self._hits += 1
        planned = int(compute_cached_tokens) == int(boundary_tokens)
        record_units = int(getattr(arena, "unit_count", 1))
        if record_units % self._attention_group_size:
            self._refuse_mirrored(
                planned=planned,
                sequence_id=sequence_id,
                session_key=session_key,
                boundary_tokens=boundary_tokens,
                reason=DECLINE_RECORD_UNITS_INDIVISIBLE,
                detail=(
                    f"the mirrored arena holds {record_units} head unit(s), "
                    "which this rank's "
                    f"{self._attention_group_size}-rank group does not divide"
                ),
            )
            return None
        if int(serving_group_id) != int(owning_group_id):
            self._refuse_mirrored(
                planned=planned,
                sequence_id=sequence_id,
                session_key=session_key,
                boundary_tokens=boundary_tokens,
                reason=DECLINE_GROUP_MISMATCH,
                detail=(
                    f"serving_group={int(serving_group_id)} but the snapshot "
                    f"is head-sharded for group {int(owning_group_id)}"
                ),
            )
            return None
        if not planned:
            detail = (
                f"suffix prefill starts at token {int(compute_cached_tokens)} "
                f"but the snapshot is the state after {int(boundary_tokens)} "
                "tokens"
            )
            self._decline_mirrored(
                sequence_id=sequence_id,
                session_key=session_key,
                boundary_tokens=boundary_tokens,
                reason=DECLINE_SUFFIX_OFFSET,
                detail=detail,
            )
            raise TrajectoryRestorePlanDrift(
                f"sequence {int(sequence_id)} (session {session_key}) reached "
                f"the mirrored restore planned, but its {detail}; the wave "
                "plan and the restore disagree"
            )
        try:
            slot, written, had_slot, slot_digest = self._read_window_and_bind_slot(
                arena=arena, layout=layout, sequence_id=int(sequence_id)
            )
        except _RestoreDeclined as declined:
            # The row is planned here, so the refusal is raised.
            self._fail_planned(
                reason=declined.reason,
                detail=declined.detail,
                sequence_id=sequence_id,
                session_key=session_key,
                boundary_tokens=boundary_tokens,
                state_slot=declined.state_slot,
            )
        self._restores += 1
        self._logger.info(
            "[%s] rank=%s seq=%s session=%s RESTORED group_rank=%s/%s "
            "units=%s boundary=%s slot=%s bytes=%s digest=%s group=%s "
            "allocated_slot=%s; suffix prefill resumes at token %s",
            PREFIX,
            self._rank,
            int(sequence_id),
            session_key,
            self._group_rank,
            self._attention_group_size,
            int(getattr(arena, "unit_count", 1)),
            int(boundary_tokens),
            slot,
            written,
            slot_digest,
            int(owning_group_id),
            not had_slot,
            int(compute_cached_tokens),
        )
        return TrajectoryRestoreOutcome(
            session_key=str(session_key),
            sequence_id=int(sequence_id),
            state_slot=int(slot),
            boundary_tokens=int(boundary_tokens),
            owning_group_id=int(owning_group_id),
            restored_bytes=int(written),
            allocated_slot=not had_slot,
        )

    def _decline_mirrored(
        self,
        *,
        sequence_id: int,
        session_key: str,
        boundary_tokens: int,
        reason: str,
        detail: str,
    ) -> None:
        """Name a mirrored restore's fallback. No attachment to consume."""

        self._count_decline(reason)
        self._logger.warning(
            "[%s] rank=%s seq=%s session=%s FALLBACK reason=%s boundary=%s "
            "%s; trajectory reuse degrades to full recompute",
            PREFIX,
            self._rank,
            int(sequence_id),
            session_key,
            reason,
            int(boundary_tokens),
            _attributed_detail(reason, detail),
        )

    def _refuse_mirrored(
        self,
        *,
        planned: bool,
        sequence_id: int,
        session_key: str,
        boundary_tokens: int,
        reason: str,
        detail: str,
    ) -> None:
        """A mirrored unit-split or group refusal: raised iff the row is planned.

        The mirrored twin of ``_refuse``, with the same outcome rule.
        """

        if planned:
            self._fail_planned(
                reason=reason,
                detail=detail,
                sequence_id=sequence_id,
                session_key=session_key,
                boundary_tokens=boundary_tokens,
            )
        self._decline_mirrored(
            sequence_id=sequence_id,
            session_key=session_key,
            boundary_tokens=boundary_tokens,
            reason=reason,
            detail=detail,
        )


def _attributed_detail(reason: str, detail: str) -> str:
    """A refusal's log detail; a group mismatch is attributed as off-group."""

    if reason == DECLINE_GROUP_MISMATCH:
        return "planned_offgroup=true " + detail
    return detail


__all__ = [
    "COMMIT_LOG_PREFIX",
    "DEBUG_FLAG",
    "DECLINE_ARENA_MISSING",
    "DECLINE_ARENA_READ_FAILED",
    "DECLINE_GROUP_MISMATCH",
    "DECLINE_RECORD_UNITS_INDIVISIBLE",
    "DECLINE_NOT_PLANNED",
    "DECLINE_REASONS",
    "DECLINE_SLOTS_EXHAUSTED",
    "DECLINE_SLOT_WRITE_FAILED",
    "DECLINE_SUFFIX_OFFSET",
    "FAIL_NO_RESTORE_SOURCE",
    "HostKVSnapshotArenaReader",
    "KDAStateSlotsExhausted",
    "KDAStateSnapshotWriter",
    "PREFIX",
    "PendingRestoreHandle",
    "TrajectoryAttachment",
    "TrajectoryAttachmentInvalid",
    "TrajectoryPlannedRestoreFailed",
    "TrajectoryRestoreError",
    "TrajectoryRestoreOutcome",
    "TrajectoryRestorePlanDrift",
    "TrajectoryRestorer",
    "trajectory_reuse_enabled",
]
