"""Per-sequence KDA state record store -- the default host lifecycle.

One record per LIVE sequence, keyed by the GLOBAL sequence id.  The record
holds the sequence's whole recurrent (KDA) state in Host KV pages, split into
``unit_count`` equal head units (the model's largest implemented attention
group size), so a record written under one attention group size is readable
under every other implemented one.

This store is NOT the trajectory frontier store.  The frontier store serves
the optional cross-request prefix-reuse channel and is session-keyed by token
content, dedup-installed, publish-boundary aligned, debug-key gated and
capacity-skippable.  This store is the mandatory lifecycle carrier approved as
方案甲 (POIS 2026-11-25): keyed by sequence identity, one record per sequence
with no dedup, written at the sequence's REAL prefill end with no alignment
requirement, and its pages are RESERVED at prefill admission in the same Host
page pool as KV -- so a committed write can never hit out-of-space, and there
is deliberately no skip path.  The two stores coexist and never share records.

Lifecycle of one record:

* ``reserve``      -- prefill admission, host-KV owner rank only.  Takes the
                      arena's pages out of the Host free pool (the planner has
                      already charged them, exactly).
* ``adopt``        -- G>1 followers install the owner's arena page ids from
                      the host-KV mirror payload; they own no pages.
* ``write_rank_units`` -- the sequence's real prefill end, EVERY rank of the
                      prefill group: split this rank's live shard into its
                      unit span and copy each unit into its own page window.
* ``mark_external_written`` -- after the prefill barrier, propagate the write
                      boundary to other members of the decode group, including
                      the arena owner if it did not run this sequence.
* ``retain``       -- post-barrier, owner only: the pages become resident and
                      the pseudo sequence row is dropped.
* ``restore_rank_units`` -- decode admission, every rank of the serving
                      group: read this rank's unit span (under the DECODE
                      layout's group size, which may differ from the writing
                      one) and bind it into a freshly allocated state slot.
* ``release``      -- growth eviction or completion, owner only: the pages go
                      back to the Host pool.  ``drop_mirror`` is the
                      followers' rank-local counterpart.

Exact arithmetic: the per-sequence page count is
``FrontierCharge.arena_host_pages`` at ``page_count=0`` -- U units, each
rounded up to whole Host pages independently -- a model constant at fixed U.
The state's byte size does not depend on the token count, so the count is the
same for every sequence of the model; the token count still stamps the record
so a restore can assert what boundary the state describes.

Restart survival: the owner's sequence-id -> pages map is persisted in the
node's shared region (``kda_record_map.KDARecordSharedMap``, a server-owned
memfd) in the same step as every owner-side lifecycle transition, so a
worker-pool restart cannot orphan record pages: the recovery sweep
(``kda_lifecycle.release_restart_orphans``) releases the records of
sequences that no longer exist server-side, and a store built by the new
cohort rehydrates the survivors' records from the map.

This module never imports model-family code.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from threading import Lock
from typing import Iterable, Mapping, Sequence

from batchgen.prefix_reuse.kda_record_map import KDARecordSharedMap
from batchgen.prefix_reuse.trajectory_commit import (
    SnapshotArena,
    SnapshotArenaUnavailable,
    SnapshotLayout,
    _run_page_tasks,
    merge_unit_chunks,
    rank_unit_window,
)
from batchgen.prefix_reuse.trajectory_frontier import (
    FrontierCharge,
    KDASnapshotProfile,
    unit_profile,
)

PREFIX = "KDA_RECORD"
# The durable KDARMAP1 v1 header identifies this unchanged unit wire format.
# Keep the same tag on live host records and across rank mirrors.
KDA_FORMAT_TAG = "kda-kv-v1"


def _is_debug_enabled(logger) -> bool:
    """Return True iff DEBUG logging is enabled on a Logger or logging module."""
    is_enabled = getattr(logger, "isEnabledFor", None)
    if callable(is_enabled):
        return bool(is_enabled(logging.DEBUG))
    return logging.getLogger().isEnabledFor(logging.DEBUG)


@dataclass
class PendingKDARecordRestore:
    """In-flight async decode KDA restore on a ``KDARecordStore``."""

    sequence_ids: tuple[int, ...]
    group_size: int
    group_rank: int
    unit_indices: tuple[int, ...]
    records: Mapping[int, KDASequenceRecord]
    allocated: tuple[int, ...]
    writer_handle: object | None = None
    sync_outcomes: tuple[tuple[int, int], ...] | None = None
    finished: bool = False


def record_page_count(
    *,
    rank_profile: KDASnapshotProfile,
    group_size: int,
    unit_count: int,
    host_page_bytes_all_layers: int,
) -> int:
    """Host pages ONE sequence's record costs -- a model constant at U.

    ``FrontierCharge`` stays the one owner of "state bytes -> whole Host
    pages": U units, each rounded up to whole pages independently, with no
    prefix pages in the charge (``page_count=0``).  Module-level so the
    durable map region can be sized to exactly this figure before a store
    exists; ``KDARecordStore.record_pages`` delegates here.
    """

    layout = SnapshotLayout(
        profile=unit_profile(
            rank_profile,
            group_size=int(group_size),
            unit_count=int(unit_count),
        )
    )
    return int(
        FrontierCharge(
            page_count=0,
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            snapshot_bytes=layout.total_bytes,
            unit_count=int(unit_count),
        ).arena_host_pages
    )


class KDARecordStoreError(RuntimeError):
    """Base error of the per-sequence KDA record store."""


class KDARecordReservationUnavailable(KDARecordStoreError):
    """Admission refusal: the Host pool cannot hold the sequence's record.

    Raised BY NAME at prefill admission, before any state exists on GPU, so
    the sequence stays queueing.  It is the only capacity outcome this store
    has: after a successful reservation every later step is a hard error.
    """


class KDARecordMissing(KDARecordStoreError):
    """A lifecycle step named a sequence this store holds no record for."""


class KDARecordStateInvalid(KDARecordStoreError):
    """A record was used out of lifecycle order (double reserve/write/...)."""


@dataclass
class KDASequenceRecord:
    """One sequence's host state record, as this rank sees it."""

    sequence_id: int
    arena: SnapshotArena
    # True on a rank that adopted the owner's page ids through the mirror:
    # it reads and writes windows of the owner's arena but never mutates
    # allocator state (allocate/retain/release stay with the owner).
    mirrored: bool
    # Pages made prefix-resident (pseudo row dropped); release then goes
    # through release_resident_pages.  Before retain the pages are still
    # chain-owned by the arena's pseudo sequence and leave via rollback.
    retained: bool = False
    # The sequence's TRUE token count at the prefill end that wrote the
    # record; 0 until written.  No alignment is required of it.
    token_count: int = 0
    # Bytes THIS rank wrote into its own unit windows (diagnostic).
    written_bytes: int = 0
    written: bool = False
    format_tag: str = KDA_FORMAT_TAG


@dataclass(frozen=True)
class KDARecordSnapshotReader:
    """Read a decode shard for a frontier commit from the completed host record.

    The prefill slot may have existed only on another rank. The frontier still
    owns its own arena and registry, independently of this sequence's lifetime.
    """

    store: KDARecordStore
    profile: KDASnapshotProfile
    unit_indices: tuple[int, ...]

    def read_slot(self, sequence_id: int) -> tuple[object, ...]:
        self.store.require_prefill_records_written((sequence_id,))
        record = self.store.record_for(sequence_id)
        layout = self.store.unit_layout
        chunks = [
            self.store._arena_reader.read(record.arena, layout=layout, unit_index=i)
            for i in self.unit_indices
        ]
        return merge_unit_chunks(chunks, unit_profile=layout.profile)


class KDARecordStore:
    """Per-rank store of per-sequence KDA state records.

    The construction-time ``group_size``/``group_rank`` describe the layout
    the PREFILL side writes under.  The restore side passes its own group
    geometry per call, because the decode layout may shard heads differently;
    the unit record is what makes both reads well-defined.
    """

    def __init__(
        self,
        *,
        rank: int,
        group_size: int,
        group_rank: int,
        unit_count: int,
        rank_profile: KDASnapshotProfile,
        host_page_bytes_all_layers: int,
        arena_allocator,
        arena_reader,
        snapshot_reader,
        state_writer,
        shared_map: KDARecordSharedMap,
        logger=logging,
    ) -> None:
        if int(host_page_bytes_all_layers) <= 0:
            raise KDARecordStateInvalid(
                "host_page_bytes_all_layers must be positive, got "
                f"{host_page_bytes_all_layers}"
            )
        self._rank = int(rank)
        self._group_size = int(group_size)
        self._group_rank = int(group_rank)
        self._unit_count = int(unit_count)
        self._rank_profile = rank_profile
        # Geometry of ONE record head unit; owns every divisibility rule.
        self._record_unit_profile = unit_profile(
            rank_profile,
            group_size=self._group_size,
            unit_count=self._unit_count,
        )
        self._unit_layout = SnapshotLayout(profile=self._record_unit_profile)
        self._host_page_bytes_all_layers = int(host_page_bytes_all_layers)
        self._arena_allocator = arena_allocator
        self._arena_reader = arena_reader
        self._snapshot_reader = snapshot_reader
        self._state_writer = state_writer
        self._logger = logger
        self._records: dict[int, KDASequenceRecord] = {}
        self._prefill_write_lock = Lock()
        self._decode_restore_lock = Lock()
        # This rank's unit span under the WRITING layout, fixed at build.
        self._write_unit_indices = rank_unit_window(
            unit_count=self._unit_count,
            group_size=self._group_size,
            group_rank=self._group_rank,
        )
        # The DURABLE sequence-id -> pages map in the node's shared region.
        # ``_records`` stays this process's working view; the shared map is
        # what a respawned pool reads back, so the records of failed
        # sequences can be released instead of orphaning their pages.
        if shared_map is None:
            raise KDARecordStateInvalid(
                "KDARecordStore needs the node's durable record map; a model "
                "without recurrent state keeps store=None instead"
            )
        if int(shared_map.pages_per_group) != self.record_pages:
            raise KDARecordStateInvalid(
                f"durable record map holds {shared_map.pages_per_group} "
                f"page(s) per group, this store's records cost exactly "
                f"{self.record_pages}"
            )
        if int(shared_map.unit_count) != self._unit_count:
            raise KDARecordStateInvalid(
                f"durable record map records {shared_map.unit_count} "
                f"unit(s), this store splits into {self._unit_count}"
            )
        if (
            int(shared_map.host_page_bytes_all_layers)
            != self._host_page_bytes_all_layers
        ):
            raise KDARecordStateInvalid(
                f"durable record map pages are "
                f"{shared_map.host_page_bytes_all_layers} B, this store's "
                f"are {self._host_page_bytes_all_layers} B"
            )
        self._shared_map = shared_map
        self._released_after_restore: set[int] = set()
        self._last_restore_done_event: object | None = None
        self._async_prefill_sids: set[int] = set()
        self._async_prefill_futures: list[tuple[tuple[int, ...], object]] = []
        self._async_prefill_token_counts: dict[int, int] = {}
        self._rehydrate_from_shared_map()

    def _rehydrate_from_shared_map(self) -> None:
        """Install the entries that survived a worker-pool restart.

        Entries whose generation differs from the map's current one were
        written by a PREVIOUS cohort and survived the recovery sweep (the
        sweep released every dead sequence's record and bumped the
        generation before any store of this cohort was built).  They are
        re-owned by the rank that owned them before the restart and
        mirrored everywhere else, so the records stay readable and their
        pages stay named exactly once.  Entries AT the current generation
        were written by live ranks of THIS cohort: they are skipped here,
        because their mirrors arrive through ``adopt`` as always.
        """

        current = int(self._shared_map.generation)
        restored = 0
        for sid, entry in sorted(self._shared_map.entries().items()):
            if int(entry.generation) == current:
                continue
            self._records[int(sid)] = KDASequenceRecord(
                sequence_id=int(sid),
                arena=entry.to_arena(),
                mirrored=int(entry.owner_rank) != self._rank,
                retained=bool(entry.retained),
                token_count=int(entry.token_count),
                written=bool(entry.written),
            )
            restored += 1
        if restored:
            self._logger.info(
                "[%s] rank=%s rehydrated %s surviving sequence record(s) "
                "from the durable map (generation %s)",
                PREFIX,
                self._rank,
                restored,
                current,
            )

    # ------------------------------------------------------------- geometry

    @property
    def unit_count(self) -> int:
        return self._unit_count

    @property
    def unit_layout(self) -> SnapshotLayout:
        return self._unit_layout

    @property
    def prefill_shard(self) -> tuple[int, int, KDASnapshotProfile]:
        """The shard a subsequent suffix prefill must restore from a frontier."""
        return self._group_size, self._group_rank, self._rank_profile

    @property
    def record_pages(self) -> int:
        """Host pages ONE sequence's record costs -- a model constant at U.

        Delegates to module-level ``record_page_count`` -- the same figure
        the durable map region is sized from -- so the two cannot drift.
        """

        return record_page_count(
            rank_profile=self._rank_profile,
            group_size=self._group_size,
            unit_count=self._unit_count,
            host_page_bytes_all_layers=self._host_page_bytes_all_layers,
        )

    @property
    def shared_map(self) -> KDARecordSharedMap:
        """The node's durable sequence-id -> pages map this store writes."""

        return self._shared_map

    @property
    def last_restore_done_event(self) -> object | None:
        """CUDA completion event of the most recently finished decode restore."""

        return self._last_restore_done_event

    def clear_last_restore_done_event(self) -> None:
        """Clear the cached decode-restore completion event after synchronizing it."""

        self._last_restore_done_event = None

    # -------------------------------------------------------------- lookups

    def has_record(self, sequence_id: int) -> bool:
        return int(sequence_id) in self._records

    def is_record_owner(self, sequence_id: int) -> bool:
        """Whether this rank owns the Host KV arena of ``sequence_id``'s record."""

        record = self._records.get(int(sequence_id))
        return bool(record is not None and not record.mirrored)

    def was_released_after_restore(self, sequence_id: int) -> bool:
        """Whether ``sequence_id``'s Host KDA record was released upon decode restore."""

        return int(sequence_id) in self._released_after_restore

    def is_written(self, sequence_id: int) -> bool:
        record = self._records.get(int(sequence_id))
        return bool(record is not None and record.written)

    def record_for(self, sequence_id: int) -> KDASequenceRecord:
        record = self._records.get(int(sequence_id))
        if record is None:
            raise KDARecordMissing(
                f"sequence {int(sequence_id)} holds no KDA state record on "
                f"rank {self._rank}"
            )
        return record

    def sequence_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._records))

    def state_writer_has_slot(self, sequence_id: int) -> bool:
        """Whether the sequence holds a LIVE GPU state slot on this rank."""

        return bool(self._state_writer.has_slot(int(sequence_id)))

    # ---------------------------------------------------------- reservation

    def reserve(self, sequence_id: int) -> KDASequenceRecord:
        """Owner only: take the record's pages out of the Host free pool.

        Runs at prefill admission.  A refusal is the NAMED admission outcome
        ``KDARecordReservationUnavailable``; any other allocator failure is a
        bug and propagates as itself.
        """

        sid = int(sequence_id)
        if sid in self._records:
            raise KDARecordStateInvalid(
                f"sequence {sid} already holds a KDA state record; a second "
                "reservation would leak the first arena"
            )
        try:
            arena = self._arena_allocator.allocate(
                page_count=self.record_pages,
                unit_count=self._unit_count,
            )
        except SnapshotArenaUnavailable as exc:
            raise KDARecordReservationUnavailable(
                f"Host KV pool cannot reserve {self.record_pages} page(s) for "
                f"the KDA state record of sequence {sid}: {exc}"
            ) from exc
        record = KDASequenceRecord(
            sequence_id=sid, arena=arena, mirrored=False
        )
        try:
            # The durable map names the pages from the moment they leave the
            # free pool; a map that cannot take the entry is a capacity bug
            # (it is sized for every sequence the node holds at once), and
            # the reservation is handed back so no page goes nameless.
            self._shared_map.put(
                sequence_id=sid,
                arena=arena,
                owner_rank=self._rank,
                written=False,
                retained=False,
                token_count=0,
            )
        except Exception:
            self._arena_allocator.rollback(arena)
            raise
        self._records[sid] = record
        self._released_after_restore.discard(sid)
        return record

    def mirror_payload(self, sequence_ids: Sequence[int]) -> dict:
        """The owner's arenas for the host-KV mirror, keyed by sequence id."""

        payload = {}
        for sequence_id in sequence_ids:
            record = self._records.get(int(sequence_id))
            if record is None or record.mirrored:
                continue
            arena = record.arena
            payload[int(sequence_id)] = {
                "format_tag": record.format_tag,
                "pseudo_sid": int(arena.pseudo_sid),
                "unit_count": int(arena.unit_count),
                "pages_per_group": int(arena.pages_per_group),
                "capacity_bytes": int(arena.capacity_bytes),
                "pages": {
                    int(group_id): [int(page) for page in pages]
                    for group_id, pages in arena.page_ids_by_group.items()
                },
                # Lifecycle position travels with the arena: a mirror taken
                # at admission says "not written yet" (the adopter writes its
                # own units at the prefill end); one taken after the write
                # says what boundary the record describes.
                "written": bool(record.written),
                "token_count": int(record.token_count),
            }
        return payload

    def adopt(self, payload: Mapping[int, Mapping]) -> None:
        """Follower side: install the owner's arenas from the mirror payload.

        Idempotent per sequence: re-adoption of an id this rank already holds
        is refused, because a record's identity may not silently change.
        """

        for sequence_id, entry in (payload or {}).items():
            sid = int(sequence_id)
            if sid in self._records:
                raise KDARecordStateInvalid(
                    f"sequence {sid} already holds a KDA state record on rank "
                    f"{self._rank}; the mirror may not replace it"
                )
            if entry.get("format_tag") != KDA_FORMAT_TAG:
                raise KDARecordStateInvalid(f"sequence {sid} has an incompatible KDA format")
            arena = SnapshotArena(
                storage_handle=0,
                pseudo_sid=int(entry["pseudo_sid"]),
                page_ids_by_group={
                    int(group_id): tuple(int(page) for page in pages)
                    for group_id, pages in entry["pages"].items()
                },
                pages_per_group=int(entry["pages_per_group"]),
                capacity_bytes=int(entry["capacity_bytes"]),
                payload_bytes=0,
                unit_count=int(entry["unit_count"]),
            )
            self._records[sid] = KDASequenceRecord(
                sequence_id=sid,
                arena=arena,
                mirrored=True,
                written=bool(entry.get("written", False)),
                token_count=int(entry.get("token_count", 0)),
            )
            self._released_after_restore.discard(sid)

    # -------------------------------------------------------------- writing

    def write_rank_units(
        self, sequence_id: int, *, token_count: int
    ) -> int:
        """Write a one-row prefill wave through the same staged transfer."""
        self.write_rank_units_batch(((sequence_id, token_count),))
        return self.record_for(sequence_id).written_bytes

    def write_rank_units_batch(
        self, sequences: Sequence[tuple[int, int]]
    ) -> tuple[int, ...]:
        """Write every local row's owned unit windows at the real prefill end."""
        if not sequences:
            return ()
        if not self._prefill_write_lock.acquire(blocking=False):
            raise KDARecordStateInvalid(
                "a prefill KDA record write is already in progress"
            )
        try:
            token_counts: dict[int, int] = {}
            for sequence_id, token_count in sequences:
                sid = int(sequence_id)
                self._validate_prefill_write(sid, int(token_count))
                if sid in token_counts:
                    raise KDARecordStateInvalid(
                        f"duplicate KDA record write for sequence {sid}"
                    )
                token_counts[sid] = int(token_count)
            written = tuple(token_counts)
            direct_target = None
            if getattr(self._snapshot_reader, "supports_direct_page_dma", False):
                direct_target = self._direct_page_target_for(
                    self._arena_allocator,
                    {sid: self.record_for(sid).arena for sid in written},
                    self._write_unit_indices,
                )
            if direct_target is not None:
                marking = False

                def mark_direct(sids: Sequence[int]) -> None:
                    nonlocal marking
                    marking = True
                    try:
                        self._mark_direct_written(sids, token_counts)
                    finally:
                        marking = False

                try:
                    self._snapshot_reader.write_prefill_wave(
                        written,
                        unit_count=len(self._write_unit_indices),
                        write_units=lambda sid, units: self._write_staged_units(
                            sid, token_counts[sid], units
                        ),
                        direct_target=direct_target,
                        on_direct_written=mark_direct,
                    )
                except BaseException:
                    if not marking and self._group_size == 1:
                        unwritten = tuple(
                            sid
                            for sid in written
                            if self.has_record(sid) and not self.is_written(sid)
                        )
                        if unwritten:
                            self.abort_prefill_wave(unwritten)
                    raise
            else:
                self._snapshot_reader.write_prefill_wave(
                    written,
                    unit_count=len(self._write_unit_indices),
                    write_units=lambda sid, units: self._write_staged_units(
                        sid, token_counts[sid], units
                    ),
                )
            return written
        finally:
            self._prefill_write_lock.release()
            self._release_prefill_buffers()

    def _release_prefill_buffers(self) -> None:
        """Free the reader's cached prefill device buffers at a wave end."""
        release = getattr(self._snapshot_reader, "release_prefill_buffers", None)
        if not callable(release):
            return
        try:
            release()
        except Exception:  # noqa: BLE001 - cleanup must not mask the wave outcome
            self._logger.exception(
                "[%s] rank=%s could not release the KDA prefill transfer buffers",
                PREFIX,
                self._rank,
            )

    def begin_prefill_offload_batch(
        self, sequences: Sequence[tuple[int, int]]
    ) -> tuple[int, ...]:
        """Enqueue an async GPU D2H offload for a completed prefill micro-batch.

        Returns the sequence ids submitted asynchronously, or ``()`` when the
        underlying reader does not support async GPU submission (e.g. CPU
        transfers or test fakes), in which case ``finish_prefill_offload_batch``
        performs the synchronous wave write at prefill end.
        """
        if not sequences:
            return ()
        submit_fn = getattr(self._snapshot_reader, "submit_prefill_wave", None)
        if not callable(submit_fn):
            return ()
        if self._prefill_write_lock.locked():
            raise KDARecordStateInvalid(
                "a synchronous prefill KDA record write is already in progress"
            )
        token_counts: dict[int, int] = {}
        for sequence_id, token_count in sequences:
            sid = int(sequence_id)
            self._validate_prefill_write(sid, int(token_count))
            if sid in token_counts or sid in self._async_prefill_sids:
                raise KDARecordStateInvalid(
                    f"duplicate KDA record write for sequence {sid}"
                )
            token_counts[sid] = int(token_count)
        written = tuple(token_counts)
        direct_target = None
        if getattr(self._snapshot_reader, "supports_direct_page_dma", False):
            direct_target = self._direct_page_target_for(
                self._arena_allocator,
                {sid: self.record_for(sid).arena for sid in written},
                self._write_unit_indices,
            )
        if direct_target is not None:
            future = submit_fn(
                written,
                unit_count=len(self._write_unit_indices),
                write_units=lambda sid, units, _tc=token_counts: (
                    self._write_staged_units(sid, _tc[sid], units)
                ),
                direct_target=direct_target,
                on_direct_written=lambda sids, _tc=token_counts: (
                    self._mark_direct_written(sids, _tc)
                ),
            )
        else:
            future = submit_fn(
                written,
                unit_count=len(self._write_unit_indices),
                write_units=lambda sid, units, _tc=token_counts: (
                    self._write_staged_units(sid, _tc[sid], units)
                ),
            )
        if future is None:
            return ()
        self._async_prefill_sids.update(written)
        self._async_prefill_token_counts.update(token_counts)
        self._async_prefill_futures.append((written, future))
        return written

    def finish_prefill_offload_batch(
        self, sequences: Sequence[tuple[int, int]]
    ) -> tuple[int, ...]:
        """Offload any un-enqueued sequences and wait for all async prefill D2H."""
        if not self._async_prefill_futures:
            return self.write_rank_units_batch(sequences)
        ordered_sids = tuple(int(sid) for sid, _ in sequences)
        remaining = [
            (int(sid), int(tok))
            for sid, tok in sequences
            if int(sid) not in self._async_prefill_sids
        ]
        remaining_sync: list[tuple[int, int]] = []
        if remaining:
            submitted = self.begin_prefill_offload_batch(remaining)
            if not submitted:
                remaining_sync = remaining
        pending_futures = list(self._async_prefill_futures)
        first_exc: BaseException | None = None
        try:
            for _batch_sids, future in pending_futures:
                try:
                    future.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
        finally:
            self._async_prefill_futures.clear()
            self._async_prefill_sids.clear()
            self._async_prefill_token_counts.clear()
            self._release_prefill_buffers()
        if first_exc is not None:
            if self._group_size == 1:
                unwritten = tuple(
                    sid
                    for sid in ordered_sids
                    if self.has_record(sid) and not self.is_written(sid)
                )
                if unwritten:
                    self.abort_prefill_wave(unwritten)
            raise first_exc
        if remaining_sync:
            self.write_rank_units_batch(remaining_sync)
        self.require_prefill_records_written(ordered_sids)
        return ordered_sids

    def drain_async_prefill_offloads(self) -> None:
        """Wait for any in-flight async KDA offloads during exception teardown."""
        pending = list(self._async_prefill_futures)
        try:
            for _batch_sids, future in pending:
                try:
                    future.result()
                except Exception:
                    self._logger.exception(
                        "[%s] rank=%s async KDA prefill offload failed during drain",
                        PREFIX,
                        self._rank,
                    )
        finally:
            self._async_prefill_futures.clear()
            self._async_prefill_sids.clear()
            self._async_prefill_token_counts.clear()
            self._release_prefill_buffers()

    def require_prefill_records_written(self, sequence_ids: Sequence[int]) -> None:
        """Refuse prefill slot release before the wave's durable host writes."""
        if self._prefill_write_lock.locked() or self._async_prefill_futures:
            raise KDARecordStateInvalid("prefill KDA record writes are still in progress")
        for sid in sequence_ids:
            record = self.record_for(sid)
            if not record.written:
                raise KDARecordStateInvalid(
                    f"sequence {sid} cannot free its KDA slot before its "
                    "prefill record is written"
                )

    def _validate_prefill_write(self, sid: int, token_count: int) -> None:
        record = self.record_for(sid)
        if record.written:
            raise KDARecordStateInvalid(
                f"sequence {sid} already wrote its KDA state record at token "
                f"count {record.token_count}; a second prefill end for the "
                "same record is a lifecycle bug"
            )
        if token_count <= 0:
            raise KDARecordStateInvalid(
                f"sequence {sid} reports a non-positive token count "
                f"{token_count} at its prefill end"
            )

    def mark_external_written(self, sid: int, token_count: int) -> None:
        """Adopt a prefill group's completed write after the write barrier.

        The gather includes the writers themselves. Replaying the same
        boundary preserves each writer's byte count, while a conflicting
        boundary must never overwrite a local write.
        """
        if type(sid) is not int or sid < 0:
            raise KDARecordStateInvalid(f"invalid KDA sequence id {sid!r}")
        if type(token_count) is not int or token_count <= 0:
            raise KDARecordStateInvalid(f"invalid KDA token count {token_count!r}")
        record = self.record_for(sid)
        if record.written:
            if record.token_count != token_count:
                raise KDARecordStateInvalid(
                    f"sequence {sid} has conflicting KDA write boundaries "
                    f"{record.token_count} and {token_count}"
                )
            return
        self._mark_written(record, token_count, written_bytes=0)

    @staticmethod
    def _direct_page_target_for(
        carrier,
        arenas_by_sid: Mapping[int, SnapshotArena],
        unit_indices: Sequence[int],
    ):
        builder = getattr(carrier, "direct_page_target", None)
        if not callable(builder):
            return None
        return builder(arenas_by_sid, unit_indices)

    def _mark_direct_written(
        self, sids: Sequence[int], token_counts: Mapping[int, int]
    ) -> None:
        written_bytes = (
            len(self._write_unit_indices) * self._unit_layout.total_bytes
        )
        debug_enabled = _is_debug_enabled(self._logger)
        write_unit_list = list(self._write_unit_indices) if debug_enabled else None
        for sid in sids:
            record = self.record_for(sid)
            token_count = token_counts[sid]
            self._mark_written(record, token_count, written_bytes=written_bytes)
            if debug_enabled:
                self._logger.debug(
                    "[%s] rank=%s seq=%s wrote units=%s/%s bytes=%s tokens=%s into "
                    "its per-sequence record (pseudo_sid=%s)",
                    PREFIX,
                    self._rank,
                    sid,
                    write_unit_list,
                    self._unit_count,
                    written_bytes,
                    token_count,
                    record.arena.pseudo_sid,
                )
        if sids:
            self._logger.info(
                "[%s] rank=%s wrote %d sequence(s) units=%s/%s bytes_per_seq=%s "
                "into per-sequence records",
                PREFIX,
                self._rank,
                len(sids),
                list(self._write_unit_indices),
                self._unit_count,
                written_bytes,
            )

    def _write_staged_units(self, sid: int, token_count: int, unit_chunks) -> None:
        record = self.record_for(sid)

        def write(unit, chunks):
            count = self._arena_allocator.write_unit(record.arena, unit_index=unit, chunks=chunks)
            if count != self._unit_layout.total_bytes:
                raise KDARecordStateInvalid(f"sequence {sid} unit {unit} short write: {count}")
            return count

        try:
            written = sum(_run_page_tasks(
                write, zip(self._write_unit_indices, unit_chunks, strict=True)
            ))
        except BaseException:
            # With multiple writers the worker must first join the peer
            # ranks. Releasing a page while a peer is writing is unsafe.
            if self._group_size == 1:
                self.abort_prefill_wave((sid,))
            raise
        self._mark_written(record, token_count, written_bytes=written)
        if _is_debug_enabled(self._logger):
            self._logger.debug(
                "[%s] rank=%s seq=%s wrote units=%s/%s bytes=%s tokens=%s into "
                "its per-sequence record (pseudo_sid=%s)",
                PREFIX,
                self._rank,
                sid,
                list(self._write_unit_indices),
                self._unit_count,
                written,
                token_count,
                record.arena.pseudo_sid,
            )

    def abort_prefill_wave(self, sequence_ids: Sequence[int]) -> None:
        """Drop an unretained wave after all writers have stopped using its pages."""
        for sid in sequence_ids:
            record = self._records.get(sid)
            if record is None:
                continue
            if record.retained:
                raise KDARecordStateInvalid(f"cannot abort retained KDA record {sid}")
            if record.mirrored:
                self.drop_mirror(sid)
            else:
                self.release(sid)

    def _mark_written(
        self, record: KDASequenceRecord, token_count: int, *, written_bytes: int
    ) -> None:
        # Only the arena owner updates the durable map, even if a follower
        # wrote the entire state under a smaller prefill group.
        # For TP, local completion covers only a fraction of the units.
        # Publish to shared memory in retain_written after the group barrier.
        if not record.mirrored and self._group_size == 1:
            self._shared_map.put(
                sequence_id=record.sequence_id,
                arena=record.arena,
                owner_rank=self._rank,
                written=True,
                retained=record.retained,
                token_count=token_count,
            )
        record.token_count = token_count
        record.written_bytes = written_bytes
        record.written = True

    def retain_written(self) -> tuple[int, ...]:
        """Owner, post-barrier: make every written arena's pages resident.

        Every rank of the group has returned from its own unit writes before
        the caller's barrier, so a retained record binds a COMPLETE U-unit
        state.  Mirrored records are the owner's to retain, never this
        rank's.
        """

        retained: list[int] = []
        for sid in sorted(self._records):
            record = self._records[sid]
            if record.mirrored or record.retained or not record.written:
                continue
            self._arena_allocator.retain(record.arena)
            record.retained = True
            # Retained is the state the restart recovery keys on: resident
            # pages are named by this map alone once the pseudo row is gone.
            self._shared_map.put(
                sequence_id=sid,
                arena=record.arena,
                owner_rank=self._rank,
                written=True,
                retained=True,
                token_count=int(record.token_count),
            )
            retained.append(sid)
        return tuple(retained)

    # ------------------------------------------------------------ restoring

    def restore_rank_units(
        self,
        sequence_id: int,
        *,
        group_size: int,
        group_rank: int,
    ) -> tuple[int, int]:
        """Read this rank's unit span and bind it into a fresh state slot.

        Delegates to ``restore_rank_units_batch`` so single-row and batched
        decode admission share one general path.  Returns
        ``(slot, bytes_written)``.
        """

        return self.restore_rank_units_batch(
            (sequence_id,), group_size=group_size, group_rank=group_rank
        )[0]

    def _rollback_allocated_slots(self, allocated: Sequence[int]) -> None:
        for sid in allocated:
            try:
                self._state_writer.release_slot(sid)
            except Exception:  # noqa: BLE001 - cleanup is best effort
                self._logger.exception(
                    "[%s] rank=%s seq=%s could not release the KDA "
                    "slot a failed lifecycle restore had taken",
                    PREFIX,
                    self._rank,
                    sid,
                )

    def begin_restore_rank_units_batch(
        self,
        sequence_ids: Sequence[int],
        *,
        group_size: int,
        group_rank: int,
    ) -> PendingKDARecordRestore | None:
        """Validate, bind slots, and launch async H2D + unpack for a decode wave.

        Holds ``_decode_restore_lock`` until ``finish_restore_rank_units_batch``
        or ``abort_restore_rank_units_batch`` completes. If validation, slot
        allocation, or launch fails, every slot taken by this batch is released
        and the lock is freed before re-raising.
        """
        if not sequence_ids:
            return None
        if not self._decode_restore_lock.acquire(blocking=False):
            raise KDARecordStateInvalid(
                "a decode KDA record restore is already in progress"
            )
        allocated: list[int] = []
        try:
            g_size = int(group_size)
            g_rank = int(group_rank)
            sids: list[int] = []
            seen: set[int] = set()
            records: dict[int, KDASequenceRecord] = {}
            expected_unit_indices: tuple[int, ...] | None = None
            for sequence_id in sequence_ids:
                sid = int(sequence_id)
                if sid in seen:
                    raise KDARecordStateInvalid(
                        f"duplicate KDA record restore for sequence {sid}"
                    )
                seen.add(sid)
                record = self.record_for(sid)
                if record.format_tag != KDA_FORMAT_TAG:
                    raise KDARecordStateInvalid(
                        f"sequence {sid} has an incompatible KDA format"
                    )
                if not record.written:
                    raise KDARecordStateInvalid(
                        f"sequence {sid} reached decode admission with a KDA "
                        "state record that was never written at a prefill end"
                    )
                if self._state_writer.has_slot(sid):
                    raise KDARecordStateInvalid(
                        f"sequence {sid} still holds a live KDA state slot at "
                        "decode admission; restoring over it would clobber "
                        "newer state"
                    )
                unit_indices = rank_unit_window(
                    unit_count=int(record.arena.unit_count),
                    group_size=g_size,
                    group_rank=g_rank,
                )
                if expected_unit_indices is None:
                    expected_unit_indices = unit_indices
                elif unit_indices != expected_unit_indices:
                    raise KDARecordStateInvalid(
                        f"sequence {sid} has KDA record unit window "
                        f"{list(unit_indices)}, expected "
                        f"{list(expected_unit_indices)} for this restore wave"
                    )
                sids.append(sid)
                records[sid] = record

            assert expected_unit_indices is not None
            alloc_no_zero = getattr(
                self._state_writer, "allocate_slots_without_zero", None
            )
            if callable(alloc_no_zero):
                # Decode restore immediately overwrites 100% of every
                # allocated slot via write_restore_wave; skip redundant
                # pool zeroing on allocation.
                alloc_no_zero(sids)
                allocated.extend(sids)
            else:
                for sid in sids:
                    self._state_writer.allocate_slot(sid)
                    allocated.append(sid)
            direct_target = None
            if getattr(self._state_writer, "supports_direct_page_dma", False):
                direct_target = self._direct_page_target_for(
                    self._arena_reader,
                    {sid: records[sid].arena for sid in sids},
                    expected_unit_indices,
                )
            restore_kwargs = dict(
                unit_profile=self._record_unit_profile,
                unit_indices=expected_unit_indices,
                read_unit_into=lambda sid, unit_index, dst: (
                    self._arena_reader.read_into(
                        records[sid].arena,
                        layout=self._unit_layout,
                        unit_index=unit_index,
                        destination=dst,
                    )
                ),
            )
            if direct_target is not None:
                restore_kwargs["direct_target"] = direct_target

            begin_fn = getattr(
                self._state_writer, "begin_restore_sequences", None
            )
            if callable(begin_fn):
                writer_handle = begin_fn(tuple(sids), **restore_kwargs)
                return PendingKDARecordRestore(
                    sequence_ids=tuple(sids),
                    group_size=g_size,
                    group_rank=g_rank,
                    unit_indices=expected_unit_indices,
                    records=records,
                    allocated=tuple(allocated),
                    writer_handle=writer_handle,
                )
            sync_outcomes = tuple(
                (int(slot), int(written))
                for slot, written in self._state_writer.write_restore_wave(
                    tuple(sids),
                    **restore_kwargs,
                )
            )
            return PendingKDARecordRestore(
                sequence_ids=tuple(sids),
                group_size=g_size,
                group_rank=g_rank,
                unit_indices=expected_unit_indices,
                records=records,
                allocated=tuple(allocated),
                sync_outcomes=sync_outcomes,
            )
        except BaseException:
            self._rollback_allocated_slots(allocated)
            self._decode_restore_lock.release()
            raise

    def finish_restore_rank_units_batch(
        self, pending: PendingKDARecordRestore | None
    ) -> tuple[tuple[int, int], ...]:
        """Complete an in-flight decode KDA restore and order ``compute_stream``."""
        if pending is None:
            return ()
        if pending.finished:
            raise KDARecordStateInvalid(
                "pending KDA decode restore was already finished"
            )
        pending.finished = True
        try:
            if pending.writer_handle is not None:
                self._state_writer.finish_restore_sequences(
                    pending.writer_handle
                )
                self._last_restore_done_event = getattr(
                    pending.writer_handle, "done_event", None
                )
                outcomes = tuple(
                    (int(slot), int(written))
                    for slot, written in pending.writer_handle.outcomes
                )
            else:
                self._last_restore_done_event = None
                outcomes = pending.sync_outcomes or ()
        except BaseException:
            self._last_restore_done_event = None
            self._rollback_allocated_slots(pending.allocated)
            raise
        finally:
            self._decode_restore_lock.release()

        if _is_debug_enabled(self._logger):
            unit_list = list(pending.unit_indices)
            for sid, (slot, written) in zip(
                pending.sequence_ids, outcomes, strict=True
            ):
                self._logger.debug(
                    "[%s] rank=%s seq=%s RESTORED group_rank=%s/%s units=%s "
                    "slot=%s bytes=%s tokens=%s",
                    PREFIX,
                    self._rank,
                    sid,
                    pending.group_rank,
                    pending.group_size,
                    unit_list,
                    slot,
                    written,
                    pending.records[sid].token_count,
                )
        return outcomes

    def abort_restore_rank_units_batch(
        self, pending: PendingKDARecordRestore | None
    ) -> None:
        """Drain and roll back an in-flight decode KDA restore."""
        if pending is None or pending.finished:
            return
        pending.finished = True
        try:
            if pending.writer_handle is not None:
                abort_fn = getattr(
                    self._state_writer, "abort_restore_sequences", None
                )
                if callable(abort_fn):
                    abort_fn(pending.writer_handle)
        finally:
            self._last_restore_done_event = None
            self._rollback_allocated_slots(pending.allocated)
            self._decode_restore_lock.release()

    def restore_rank_units_batch(
        self,
        sequence_ids: Sequence[int],
        *,
        group_size: int,
        group_rank: int,
    ) -> tuple[tuple[int, int], ...]:
        """Read this rank's unit spans for a decode wave and bind fresh slots.

        Runs at decode admission, on every rank of the SERVING group, whose
        ``group_size`` may differ from the writing one -- the unit record
        handles it, and a group size that does not divide the unit count is
        refused by name inside ``rank_unit_window``.  Validates every row
        before allocating any slot; if allocation or transfer fails, every
        slot taken by this batch is released before re-raising.  Returns
        ``((slot, bytes_written), ...)`` in ``sequence_ids`` order.
        """
        pending = self.begin_restore_rank_units_batch(
            sequence_ids, group_size=group_size, group_rank=group_rank
        )
        return self.finish_restore_rank_units_batch(pending)

    # ------------------------------------------------------------- release

    def release(self, sequence_id: int) -> int:
        """Owner only: give the record's pages back; returns the page count.

        A retained record releases resident pages; one still under its pseudo
        row (reserved, written-but-not-retained) rolls the allocation back.
        Raises ``KDARecordMissing`` for an id this rank holds no record for
        and refuses a mirrored record by name -- the owner path on a follower
        is a bug, not a no-op.
        """

        sid = int(sequence_id)
        record = self.record_for(sid)
        if record.mirrored:
            raise KDARecordStateInvalid(
                f"sequence {sid}'s KDA record on rank {self._rank} is a "
                "mirror of the owner's; followers drop mirrors, never "
                "release pages"
            )
        if record.retained:
            self._arena_allocator.release(record.arena)
        else:
            self._arena_allocator.rollback(record.arena)
        del self._records[sid]
        self._shared_map.remove(sid)
        return int(record.arena.pages_per_group)

    def release_batch(self, sequence_ids: Iterable[int]) -> int:
        """Owner only: ``release`` for several records, batched.

        Every id is validated (held, owned, not repeated) before anything is
        mutated, so a bad id refuses the whole batch by name. Retained arenas
        then go back in ONE allocator release (one ``release_resident_pages``
        per group), unretained ones in one rollback, and the shared-map
        entries in one locked removal. Returns the pages released per group,
        summed over the batch (the unit ``release`` reports).
        """

        sids = [int(sequence_id) for sequence_id in sequence_ids]
        if not sids:
            return 0
        if len(set(sids)) != len(sids):
            raise KDARecordStateInvalid(
                f"duplicate sequence id(s) in a KDA record batch release on "
                f"rank {self._rank}: "
                f"{sorted(sid for sid in set(sids) if sids.count(sid) > 1)}"
            )
        records = [self.record_for(sid) for sid in sids]
        mirrored = [record.sequence_id for record in records if record.mirrored]
        if mirrored:
            raise KDARecordStateInvalid(
                f"KDA records of sequence(s) {mirrored} on rank {self._rank} are "
                "mirrors of the owner's; followers drop mirrors, never "
                "release pages"
            )
        retained = [record.arena for record in records if record.retained]
        unretained = [record.arena for record in records if not record.retained]
        allocator = self._arena_allocator
        release_many = getattr(allocator, "release_many", None)
        if callable(release_many):
            release_many(retained)
        else:
            for arena in retained:
                allocator.release(arena)
        rollback_many = getattr(allocator, "rollback_many", None)
        if callable(rollback_many):
            rollback_many(unretained)
        else:
            for arena in unretained:
                allocator.rollback(arena)
        for sid in sids:
            del self._records[sid]
        remove_many = getattr(self._shared_map, "remove_many", None)
        if callable(remove_many):
            remove_many(sids)
        else:
            for sid in sids:
                self._shared_map.remove(sid)
        return sum(int(record.arena.pages_per_group) for record in records)

    def release_records(
        self,
        sequence_ids: Iterable[int],
        *,
        mark_released_after_restore: bool = False,
    ) -> int:
        """Idempotently release owned Host KDA records and drop follower mirrors.

        Safe to call when some or all ids have already been released (returning
        0 pages for absent ids). Owned records return their Host KV pages in
        one batched allocator + shared-map transaction via ``release_batch``;
        follower mirrors drop only rank-local bookkeeping without touching
        shared Host pages.

        When ``mark_released_after_restore`` is True, every released sequence id
        is marked so the later completion/eviction ``kda_lifecycle.release_records``
        call consumes the marker cleanly (0 pages) while still failing loudly
        on genuine double-release bugs.
        """

        unique_sids: list[int] = []
        seen: set[int] = set()
        for sequence_id in sequence_ids:
            sid = int(sequence_id)
            if sid not in seen:
                seen.add(sid)
                unique_sids.append(sid)
        if not unique_sids:
            return 0
        owned_sids: list[int] = []
        mirrored_sids: list[int] = []
        for sid in unique_sids:
            record = self._records.get(sid)
            if record is None:
                continue
            if record.mirrored:
                mirrored_sids.append(sid)
            else:
                owned_sids.append(sid)
        released_pages = self.release_batch(owned_sids) if owned_sids else 0
        for sid in mirrored_sids:
            self.drop_mirror(sid)
        if mark_released_after_restore:
            self._released_after_restore.update(owned_sids)
            self._released_after_restore.update(mirrored_sids)
        return released_pages

    def consume_released_after_restore(
        self, sequence_ids: Iterable[int]
    ) -> list[int]:
        """Return ids still needing release, consuming post-restore markers.

        Sequences whose Host KDA records were already freed upon decode GPU
        restore (and not re-reserved by a later prefill) have their marker
        consumed and are omitted from the returned list, keeping eviction and
        completion release exact without masking genuine double-release bugs.
        """

        remaining: list[int] = []
        for sequence_id in sequence_ids:
            sid = int(sequence_id)
            if sid not in self._records and sid in self._released_after_restore:
                self._released_after_restore.discard(sid)
                continue
            remaining.append(sid)
        return remaining

    def drop_mirror(self, sequence_id: int) -> bool:
        """Follower side: forget an adopted record.  Pages stay the owner's.

        Tolerant of absence: a follower only holds mirrors for sequences the
        mirror delivered, and the release seams name every row they touch.
        """

        record = self._records.get(int(sequence_id))
        if record is None:
            return False
        if not record.mirrored:
            raise KDARecordStateInvalid(
                f"sequence {int(sequence_id)}'s KDA record on rank "
                f"{self._rank} owns its pages; dropping it as a mirror would "
                "leak them"
            )
        del self._records[int(sequence_id)]
        return True

    def rollback_reserved(self, sequence_ids: Sequence[int]) -> tuple[int, ...]:
        """Owner only: give back reservations of a wave that failed admission.

        Tolerant of ids with no record (the wave may have failed before this
        rank reserved anything); every record it does find must be fresh
        (never written), because this path exists only between reservation
        and the wave's prefill.
        """

        rolled_back: list[int] = []
        for sequence_id in sequence_ids:
            record = self._records.get(int(sequence_id))
            if record is None:
                continue
            if record.mirrored or record.written or record.retained:
                raise KDARecordStateInvalid(
                    f"sequence {int(sequence_id)}'s KDA record is past "
                    "reservation (mirrored/written/retained); the admission "
                    "rollback may not touch it"
                )
            self._arena_allocator.rollback(record.arena)
            del self._records[int(sequence_id)]
            self._shared_map.remove(int(sequence_id))
            rolled_back.append(int(sequence_id))
        return tuple(rolled_back)
