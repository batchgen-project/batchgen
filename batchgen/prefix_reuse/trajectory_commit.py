"""Commit a trajectory frontier: KDA snapshot bytes into Host KV pages.

Slice 1b of the trajectory-scoped cross-wave reuse mechanism. Slice 1a owns the
record, the session key and the charge math (``trajectory_frontier``); this
module owns the *transaction*: where the snapshot bytes physically live, how
they get there, and how a record leaves when its prefix pages are evicted.

Storage contract (R1, adjudicated 2026-10-17)
---------------------------------------------
Snapshot bytes live in Host KV PAGES taken from the SAME allocator the prefix
cache uses, through the existing pool-segment mechanism: a negative pseudo
sequence id, a host-view page allocation, then ``retain_sequence_pages`` so the
pages leave the pseudo sequence's chain and become prefix-resident. Consequences
that are load-bearing, not incidental:

* ``num_free_pages`` drops at allocation, so the boundary planner cannot
  double-promise the bytes. No new budget field, no new invariant.
* ``SequenceEntry.host_owned_pages`` is a RELEASE PROMISE and is NEVER touched
  by a snapshot. The retention deduction at the commit boundary stays exactly as
  it was; nothing is ever credited back to it when a snapshot is freed, because
  nothing was ever promised.
* The pages are a byte ARENA. They carry no KV token semantics -- the pseudo-sid
  namespace is what marks them -- and the record splits into equal HEAD UNITS,
  each one page-disjoint window holding one blob in the fixed order derived
  from ``KDASnapshotProfile``. The unit count is a property of the model (the
  largest attention group size among its implemented layouts), so a record
  written by an attention group of one size is readable by a group of another:
  rank ``r`` of a ``g``-rank group owns units ``[r*U/g, (r+1)*U/g)``.

The optional frontier transaction is gated by
``debug_state.prefix_trajectory_commit``. The default KDA record lifecycle
shares the snapshot layout, arena allocator and reader.
"""

from __future__ import annotations

import ctypes
import logging
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from functools import cache
from itertools import groupby
from threading import local
from typing import Callable, Mapping, Sequence

from batchgen.prefix_reuse.trajectory_frontier import (
    FrontierCharge,
    FrontierReleaseOutcome,
    KDASnapshotDescriptor,
    KDASnapshotProfile,
    TrajectoryFrontierError,
    TrajectoryFrontierRecord,
    TrajectoryFrontierRegistry,
    dtype_element_bytes,
    frontier_index_key,
    session_key_for_baseline,
    unit_profile,
)

# The debug-state key and the log prefix every line here carries.
DEBUG_FLAG = "prefix_trajectory_commit"
PREFIX = "TRAJECTORY_FRONTIER"

# The ONE recoverable Host-page failure: the allocator's aggregate free-page
# check (``AcquirePagesForSequences``) refuses the whole request with this
# message before taking a page. Any other failure is a bug and is re-raised.
_POOL_PRESSURE_MARKERS = ("Insufficient free pages",)

# The fixed blob order. ``KDAStateGPUManager`` keeps one recurrent pool and
# three short-conv pools (q, k, v); every snapshot blob -- one head unit of
# the record -- is those four slot slices concatenated in this order, and a
# restore reads them back in it.
SNAPSHOT_CHUNK_NAMES = ("recurrent", "conv_q", "conv_k", "conv_v")


def snapshot_chunks_digest(chunks: Sequence[object]) -> str:
    """Order-sensitive blake2b over a snapshot's chunk bytes (hex, 16 chars).

    The SAME function digests the commit-side D2H chunks and the restore-side
    arena window, so equal values are a live end-to-end proof that the bytes a
    restore writes into the KDA slot are the bytes the commit snapshotted off
    the freshly computed state.
    """

    import hashlib

    digest = hashlib.blake2b(digest_size=8)
    try:
        for chunk in chunks:
            tensor = (
                chunk.contiguous() if hasattr(chunk, "contiguous") else chunk
            )
            digest.update(memoryview(tensor.numpy()).cast("B"))
    except Exception:  # noqa: BLE001 - diagnostics only, never fail a commit
        return "unavailable"
    return digest.hexdigest()

# Why a commit step did NOT install a frontier. Strings, not booleans, because
# a skip must be countable and nameable in the log: every one of these looks
# exactly like a clean run from the outside.
SKIP_BOUNDARY_MISALIGNED = "boundary_misaligned"
SKIP_ALREADY_COMMITTED = "already_committed"
SKIP_SESSION_IN_FLIGHT = "session_in_flight"
SKIP_ARENA_UNAVAILABLE = "arena_unavailable"
SKIP_ARENA_MISSING = "arena_missing"
SKIP_FRONTIER_DRIFT = "frontier_drift"
SKIP_BOUNDARY_REGRESSION = "boundary_regression"
SKIP_FRONTIER_DIVERGED = "frontier_diverged"

SKIP_REASONS = (
    SKIP_BOUNDARY_MISALIGNED,
    SKIP_ALREADY_COMMITTED,
    SKIP_SESSION_IN_FLIGHT,
    SKIP_ARENA_UNAVAILABLE,
    SKIP_ARENA_MISSING,
    SKIP_FRONTIER_DRIFT,
    SKIP_BOUNDARY_REGRESSION,
    SKIP_FRONTIER_DIVERGED,
)

# A DEDUPE is a correct no-op: the frontier the operator asked for is already
# committed (or is being committed this very pass by a sibling sequence over
# the same baseline), so there is nothing to install and nothing is lost. It is
# counted -- ``trajectory_commit_dedup`` is the sum over these -- and logged at
# INFO, because unlike every other skip it is not a frontier that went missing.
DEDUP_SKIP_REASONS = (
    SKIP_ALREADY_COMMITTED,
    SKIP_SESSION_IN_FLIGHT,
)

# A REFUSAL is the session saying "this is not a frontier I can hold": the
# stored record is ahead of the boundary being committed, or its identity does
# not line up with the one derived here. Those are the cases that must never
# reach the registry, where they would surface as an unhandled error after the
# arena and the D2H had already been paid for.
REFUSAL_SKIP_REASONS = (
    SKIP_FRONTIER_DRIFT,
    SKIP_BOUNDARY_REGRESSION,
    SKIP_FRONTIER_DIVERGED,
)


# ---------------------------------------------------------------------------
# Errors -- every refusal is named; nothing degrades silently.
# ---------------------------------------------------------------------------


class TrajectoryCommitError(RuntimeError):
    """Base class for every trajectory-commit refusal."""


class TrajectoryCommitFlagInvalid(ValueError):
    """``prefix_trajectory_commit`` was set to something other than on/off."""


class SnapshotArenaUnavailable(TrajectoryCommitError):
    """Host KV pages for the snapshot arena could not be allocated.

    The ONE recoverable outcome: the commit step is skipped for that sequence
    and trajectory reuse degrades to recompute. It never blocks the retention
    transaction, and it is always logged by name -- a silent skip would read
    exactly like a clean commit.
    """


class SnapshotArenaCorrupt(TrajectoryCommitError):
    """An arena was asked for in a state the mechanism does not allow."""


class TrajectorySnapshotShapeMismatch(TrajectoryCommitError):
    """The copied slot bytes do not match the profile's geometry."""


class TrajectoryStateUnavailable(TrajectoryCommitError):
    """The sequence has no KDA state slot to snapshot."""


# ---------------------------------------------------------------------------
# The debug-state key
# ---------------------------------------------------------------------------


def parse_trajectory_commit_flag(value) -> bool:
    """``True`` only for ``"on"``; absent means off; anything else is refused.

    Deliberately stricter than the other prefix-reuse debug flags: this one
    gates a transaction that allocates Host pages, so a mistyped value must not
    read as "off". A silent no-op looks exactly like a clean run.
    """

    if value is None:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "on":
            return True
        if text == "off":
            return False
    raise TrajectoryCommitFlagInvalid(
        f"{DEBUG_FLAG} must be the string \"on\" or \"off\", got {value!r}"
    )


def trajectory_commit_enabled(debug: Mapping | None) -> bool:
    """THE guard. One place decides whether Slice 1b runs for a batch.

    With it ``False`` nothing in this module is constructed or called, so the
    commit boundary behaves exactly as it did before Slice 1b.
    """

    if not debug:
        return False
    return parse_trajectory_commit_flag(debug.get(DEBUG_FLAG))


def profile_from_kda_state_config(config: object) -> KDASnapshotProfile:
    """Snapshot geometry read off the LIVE ``KDAStateGPUConfig``.

    The slice-1a builder derives the profile from the model config plus the
    attention group size; here the pool already exists, so its own config is
    the more faithful source: the heads and ``conv_dim`` it reports ARE this
    rank's shard, and the two dtypes are the ones the tensors were allocated
    with. A geometry that disagrees with the real tensors would mis-size the
    arena, so this never re-derives anything it can read.
    """

    try:
        num_kda_layers = int(config.num_kda_layers)
        num_heads = int(config.num_heads)
        head_dim = int(config.head_dim)
        conv_dim = int(config.resolved_conv_dim())
        conv_width = int(config.conv_width)
        recurrent_dtype = config.recurrent_dtype
        conv_dtype = config.conv_dtype
    except AttributeError as exc:
        raise TrajectoryStateUnavailable(
            "the KDA state pool config does not expose the geometry a "
            f"trajectory snapshot needs: {exc}"
        ) from exc
    return KDASnapshotProfile(
        num_kda_layers=num_kda_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        conv_dim=conv_dim,
        conv_width=conv_width,
        recurrent_element_bytes=dtype_element_bytes(str(recurrent_dtype)),
        conv_element_bytes=dtype_element_bytes(str(conv_dtype)),
    )


# ---------------------------------------------------------------------------
# Arena geometry -- pure math, derived from the profile and the page size
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SnapshotLayout:
    """Byte layout of ONE snapshot blob (one head slice, chunks in order).

    Offsets come from ``KDASnapshotProfile`` alone, so changing the model or
    the record's unit split moves them automatically. The three conv pools are
    equal-sized by construction (same per-layer view shape), which is asserted
    rather than assumed. On the record side the profile is ONE head unit's;
    on the D2H side it is one rank's live shard.
    """

    profile: KDASnapshotProfile

    @property
    def chunk_bytes(self) -> tuple[int, ...]:
        conv_total = int(self.profile.conv_bytes)
        pools = int(self.profile.num_conv_pools)
        if pools <= 0 or conv_total % pools:
            raise TrajectorySnapshotShapeMismatch(
                f"{conv_total} conv bytes do not divide into {pools} equal "
                "conv pools; the snapshot blob order would be ambiguous"
            )
        per_pool = conv_total // pools
        return (int(self.profile.recurrent_bytes),) + (per_pool,) * pools

    @property
    def chunk_offsets(self) -> tuple[int, ...]:
        offsets: list[int] = []
        cursor = 0
        for size in self.chunk_bytes:
            offsets.append(cursor)
            cursor += size
        return tuple(offsets)

    @property
    def total_bytes(self) -> int:
        return int(self.profile.total_bytes)

    def unit_page_count(
        self, *, host_page_bytes_all_layers: int, prefix_page_count: int
    ) -> int:
        """Host pages ONE blob of this layout needs.

        Routed through ``FrontierCharge`` rather than recomputed: the charge is
        the one owner of "snapshot bytes -> whole Host pages", and R1 repurposes
        that page figure as the number of pages to ALLOCATE for the snapshot
        (it is no longer a ``host_owned_pages`` counter delta).
        """

        charge = FrontierCharge(
            page_count=int(prefix_page_count),
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            snapshot_bytes=self.total_bytes,
        )
        return int(charge.snapshot_host_pages)

    def arena_page_count(
        self,
        *,
        host_page_bytes_all_layers: int,
        prefix_page_count: int,
        unit_count: int = 1,
    ) -> int:
        """Host pages the WHOLE snapshot needs: U x one unit's pages.

        Each unit is rounded up to whole pages independently, so a unit's
        window is a whole number of pages and two units can never share one.
        ``unit_count=1`` is the one-unit arena and is byte-identical to the
        pre-unit figure.
        """

        charge = FrontierCharge(
            page_count=int(prefix_page_count),
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            snapshot_bytes=self.total_bytes,
            unit_count=int(unit_count),
        )
        return int(charge.arena_host_pages)


def rank_unit_window(
    *, unit_count: int, group_size: int, group_rank: int
) -> tuple[int, ...]:
    """The record units rank ``group_rank`` of a ``group_size`` group owns.

    THE one owner of the unit-ownership rule: rank ``r`` of a group of ``g``
    ranks owns units ``[r * U/g, (r+1) * U/g)`` -- a contiguous span, so its
    pages form one contiguous window. The write side and the read side both
    derive their windows here, so they cannot drift, and a group size that
    does not divide the unit count is refused by name: such a group has no
    whole-unit split of the record to own.
    """

    units = int(unit_count)
    group = int(group_size)
    rank = int(group_rank)
    if units <= 0:
        raise SnapshotArenaCorrupt(
            f"a snapshot record holds at least one head unit, got {unit_count}"
        )
    if group <= 0:
        raise SnapshotArenaCorrupt(
            f"an attention group has at least one rank, got {group_size}"
        )
    if not 0 <= rank < group:
        raise SnapshotArenaCorrupt(
            f"group rank {group_rank} is outside a {group}-rank group"
        )
    if units % group:
        raise SnapshotArenaCorrupt(
            f"the record's {units} head unit(s) are not divisible by the "
            f"attention group size {group}, so no rank owns a whole number "
            "of units"
        )
    units_per_rank = units // group
    start = rank * units_per_rank
    return tuple(range(start, start + units_per_rank))


def _chunk_rows(profile) -> int:
    """Rows a snapshot chunk splits into: one per (layer, state slot).

    The head/channel dimension is INSIDE a row, after the layer dimension, so
    splitting a chunk along heads means splitting every row at the same
    offsets -- which is why the unit split below reshapes to (rows, units,
    bytes-per-unit-row) instead of slicing the flat blob.
    """

    return int(profile.num_kda_layers) * int(profile.num_state_slots)


def split_chunks_into_units(
    chunks: Sequence[object], *, profile, unit_count: int
) -> tuple[tuple[object, ...], ...]:
    """Split one blob's chunks along heads/channels into equal unit blobs.

    ``chunks`` are the four flat uint8 chunks of ONE head slice (a rank's D2H
    copy) whose geometry is ``profile``; the result is ``unit_count`` chunk
    tuples, where tuple ``u`` holds heads ``[u*H/U, (u+1)*H/U)`` (and the
    matching conv channels) of EVERY KDA layer, in the same fixed chunk order.
    ``unit_profile`` owns the divisibility rules, so an impossible split is
    refused by name before any byte moves.

    ``unit_count == 1`` is the identity split: the chunks pass through
    untouched (the allocator boundary's chunk contract -- any object with
    ``numel()`` -- is preserved, and the bytes written are exactly the
    pre-unit bytes).
    """

    units = int(unit_count)
    # The divisibility rules have ONE owner; group_size=1 says ``profile``
    # covers the whole blob being split.
    sub_profile = unit_profile(profile, group_size=1, unit_count=units)
    if units == 1:
        return (tuple(chunks),)
    import torch

    rows = _chunk_rows(profile)
    whole_sizes = SnapshotLayout(profile=profile).chunk_bytes
    unit_sizes = SnapshotLayout(profile=sub_profile).chunk_bytes
    unit_chunks: list[list[object]] = [[] for _ in range(units)]
    for name, chunk, whole_size, unit_size in zip(
        SNAPSHOT_CHUNK_NAMES, chunks, whole_sizes, unit_sizes
    ):
        flat = chunk.reshape(-1).view(torch.uint8)
        if int(flat.numel()) != int(whole_size):
            raise TrajectorySnapshotShapeMismatch(
                f"KDA snapshot chunk {name!r} holds {int(flat.numel())} B but "
                f"its profile says {int(whole_size)} B"
            )
        table = flat.view(rows, units, int(unit_size) // rows)
        for unit in range(units):
            unit_chunks[unit].append(
                table[:, unit, :].contiguous().view(-1)
            )
    return tuple(tuple(per_unit) for per_unit in unit_chunks)


def merge_unit_chunks(
    unit_chunks: Sequence[Sequence[object]], *, unit_profile
) -> tuple[object, ...]:
    """Reassemble consecutive unit blobs into one head slice's chunks.

    The exact inverse of ``split_chunks_into_units``: ``unit_chunks`` holds
    one chunk tuple per CONSECUTIVE head unit (a rank's own span, in unit
    order) and ``unit_profile`` is the geometry of one unit. A single unit is
    the identity merge, so a one-unit-per-rank read returns the reader's
    chunks untouched.
    """

    units = len(unit_chunks)
    if units == 0:
        raise TrajectorySnapshotShapeMismatch(
            "a KDA snapshot merge needs at least one head unit"
        )
    for per_unit in unit_chunks:
        if len(per_unit) != len(SNAPSHOT_CHUNK_NAMES):
            raise TrajectorySnapshotShapeMismatch(
                f"a KDA snapshot unit is {len(SNAPSHOT_CHUNK_NAMES)} chunks "
                f"({', '.join(SNAPSHOT_CHUNK_NAMES)}), got {len(per_unit)}"
            )
    if units == 1:
        return tuple(unit_chunks[0])
    import torch

    rows = _chunk_rows(unit_profile)
    unit_sizes = SnapshotLayout(profile=unit_profile).chunk_bytes
    merged: list[object] = []
    for index, (name, unit_size) in enumerate(
        zip(SNAPSHOT_CHUNK_NAMES, unit_sizes)
    ):
        unit_cols = int(unit_size) // rows
        out = torch.empty(rows * units * unit_cols, dtype=torch.uint8)
        table = out.view(rows, units, unit_cols)
        for unit in range(units):
            chunk = unit_chunks[unit][index]
            flat = chunk.reshape(-1).view(torch.uint8)
            if int(flat.numel()) != int(unit_size):
                raise TrajectorySnapshotShapeMismatch(
                    f"KDA snapshot unit chunk {name!r} holds "
                    f"{int(flat.numel())} B but one unit is {int(unit_size)} B"
                )
            table[:, unit, :] = flat.view(rows, unit_cols)
        merged.append(out)
    return tuple(merged)


@dataclass(frozen=True)
class SnapshotArena:
    """Host KV pages holding one snapshot blob.

    ``pseudo_sid`` is the negative Host sequence id the pages were allocated
    under. After ``retain``, the pages are prefix-resident and the pseudo
    sequence is unregistered, so the arena is identified by its page ids alone
    and is released with ``release_resident_pages``.

    UNIT LAYOUT (the record contract): the arena holds ``unit_count`` equal
    page-disjoint windows, one per head unit of the record. Window ``u`` is
    pages ``[u * pages_per_unit : (u + 1) * pages_per_unit]`` of EVERY group's
    page list, and rank ``r`` of a ``g``-rank owning group owns the contiguous
    unit span ``rank_unit_window`` derives -- which is what lets g ranks write
    the same arena concurrently with no coordination beyond knowing the page
    list, and what lets a DIFFERENT group size read it back, unit by unit.
    ``unit_count == 1`` is the one-unit arena: one window, the whole page
    list, byte-identical to the pre-unit layout.
    """

    storage_handle: int
    pseudo_sid: int
    page_ids_by_group: Mapping[int, tuple[int, ...]]
    pages_per_group: int
    capacity_bytes: int
    payload_bytes: int
    unit_count: int = 1

    def __post_init__(self) -> None:
        if int(self.pseudo_sid) >= 0:
            raise SnapshotArenaCorrupt(
                "a snapshot arena must live under a NEGATIVE pseudo sequence "
                f"id so it cannot collide with a real sequence, got "
                f"{self.pseudo_sid}"
            )
        if not self.page_ids_by_group:
            raise SnapshotArenaCorrupt("a snapshot arena needs pages")
        if int(self.unit_count) <= 0:
            raise SnapshotArenaCorrupt(
                "a snapshot arena holds at least one unit window, got "
                f"unit_count={self.unit_count}"
            )
        if int(self.pages_per_group) % int(self.unit_count):
            raise SnapshotArenaCorrupt(
                f"{self.pages_per_group} arena page(s) per group do not divide "
                f"into {self.unit_count} equal unit windows; a unit's window "
                "would have to share a Host page with its neighbour"
            )
        for group_id, page_ids in self.page_ids_by_group.items():
            if len(set(page_ids)) != len(page_ids):
                raise SnapshotArenaCorrupt(f"duplicate snapshot pages in group {group_id}")
            if len(tuple(page_ids)) != int(self.pages_per_group):
                raise SnapshotArenaCorrupt(
                    f"snapshot arena group {group_id} lists "
                    f"{len(tuple(page_ids))} page(s) but the arena is "
                    f"{self.pages_per_group} page(s) per group"
                )
        if int(self.payload_bytes) > int(self.capacity_bytes):
            raise SnapshotArenaCorrupt(
                f"snapshot payload {self.payload_bytes} B exceeds the arena's "
                f"{self.capacity_bytes} B of Host pages"
            )

    @property
    def pages_per_unit(self) -> int:
        """Host pages ONE unit window holds, in every group."""

        return int(self.pages_per_group) // int(self.unit_count)

    def unit_window(self, unit_index: int) -> dict[int, tuple[int, ...]]:
        """The page ids head unit ``unit_index`` occupies, per KV group.

        The ONE place the window is derived, so the write side and the read
        side cannot drift: a restore that computed the window differently from
        the commit would read another unit's bytes and bind plausible-looking
        wrong state.
        """

        index = int(unit_index)
        if index < 0 or index >= int(self.unit_count):
            raise SnapshotArenaCorrupt(
                f"unit index {index} is outside the arena's "
                f"{self.unit_count} unit window(s)"
            )
        span = self.pages_per_unit
        start = index * span
        return {
            int(group_id): tuple(page_ids)[start : start + span]
            for group_id, page_ids in self.page_ids_by_group.items()
        }


# ---------------------------------------------------------------------------
# The real Host-KV arena allocator (the allocator boundary tests monkeypatch)
# ---------------------------------------------------------------------------


_page_worker = local()


def _init_page_worker():
    _page_worker.direct_only = True


_PAGE_IO = ThreadPoolExecutor(
    max_workers=4, thread_name_prefix="kda-pages", initializer=_init_page_worker
)


def _direct_page_io(views):
    """The serial frontier API may narrow local rows; page workers never may."""
    direct = all(isinstance(view, _SnapshotHostView) for view in views.values())
    if not direct and getattr(_page_worker, "direct_only", False):
        raise SnapshotArenaCorrupt("concurrent KDA transfers require direct Host page views")
    return direct


def _run_page_tasks(function, tasks):
    """Drain even on submission or task failure before releasing a slab or pages."""
    futures = []
    try:
        for task in tasks:
            futures.append(_PAGE_IO.submit(function, *task))
    finally:
        wait(futures)
    return tuple(future.result() for future in futures)


@dataclass(frozen=True)
class _SnapshotHostView:
    """Expose physical layer order alongside the native allocator operations."""

    view: object
    layers: tuple[int, ...]
    page_bytes: int
    page_count: int
    layer_base_ptrs: tuple[int, ...] = ()
    linear_stride: bool = False

    def __post_init__(self) -> None:
        if self.layer_base_ptrs or self.linear_stride:
            return
        if self.page_count <= 0 or not self.layers:
            return
        k_page_ptr = getattr(self.view, "k_page_ptr", None)
        if not callable(k_page_ptr):
            return
        bases: list[int] = []
        linear = True
        for layer in self.layers:
            base = int(k_page_ptr(layer, 0))
            if base == 0:
                linear = False
                bases.append(0)
                continue
            bases.append(base)
            if self.page_count > 1:
                next_ptr = int(k_page_ptr(layer, 1))
                if next_ptr - base != self.page_bytes:
                    linear = False
        object.__setattr__(self, "layer_base_ptrs", tuple(bases))
        object.__setattr__(self, "linear_stride", linear)

    def __getattr__(self, name):
        return getattr(self.view, name)


@dataclass(frozen=True)
class _DirectHostPageTarget:
    """Host KV page geometry + arena windows for batched native DMA/CPU copy."""

    group_ids: tuple[int, ...]
    group_layer_bases: tuple[tuple[int, ...], ...]
    group_page_bytes: tuple[int, ...]
    group_page_counts: tuple[int, ...]
    arenas_by_sid: Mapping[int, SnapshotArena]
    unit_indices: tuple[int, ...]

    def unit_page_ids_for(self, sequence_ids: Sequence[int]) -> list[list[list[int]]]:
        """Build [num_units][num_groups][pages] in (sequence, unit) row order."""
        unit_pages: list[list[list[int]]] = []
        for sid in sequence_ids:
            arena = self.arenas_by_sid[int(sid)]
            for unit_index in self.unit_indices:
                window = arena.unit_window(unit_index)
                missing = sorted(set(window) - set(self.group_ids))
                if missing:
                    raise SnapshotArenaCorrupt(
                        "missing Host KV worker view for snapshot arena group(s) "
                        f"{missing}"
                    )
                unit_pages.append(
                    [list(window.get(gid, ())) for gid in self.group_ids]
                )
        return unit_pages


def _build_direct_host_page_target(
    host_views_provider: Callable[[], Mapping[int, object]] | None,
    arenas_by_sid: Mapping[int, SnapshotArena],
    unit_indices: Sequence[int],
) -> _DirectHostPageTarget | None:
    if host_views_provider is None:
        return None
    views = dict(host_views_provider())
    if not views:
        return None
    if not all(
        isinstance(view, _SnapshotHostView)
        and view.linear_stride
        and view.layer_base_ptrs
        for view in views.values()
    ):
        return None
    group_ids = tuple(sorted(int(gid) for gid in views))
    return _DirectHostPageTarget(
        group_ids=group_ids,
        group_layer_bases=tuple(
            tuple(int(ptr) for ptr in views[gid].layer_base_ptrs)
            for gid in group_ids
        ),
        group_page_bytes=tuple(int(views[gid].page_bytes) for gid in group_ids),
        group_page_counts=tuple(int(views[gid].page_count) for gid in group_ids),
        arenas_by_sid=dict(arenas_by_sid),
        unit_indices=tuple(int(unit) for unit in unit_indices),
    )


def _dma_kda_snapshot_pages_batch(
    device_buf,
    group_layer_bases,
    group_page_bytes,
    group_page_counts,
    unit_page_ids,
    unit_byte_len: int,
    *,
    to_host: bool,
) -> bool:
    if not getattr(device_buf, "is_cuda", False):
        return False
    try:
        from batchgen.runtime.native_loader import core_engine
    except Exception:  # noqa: BLE001 - pure CPU / non-native environment
        return False
    fn = getattr(core_engine, "dma_kda_snapshot_pages_batch", None)
    if fn is None:
        return False
    try:
        return bool(
            fn(
                device_buf,
                [list(bases) for bases in group_layer_bases],
                list(group_page_bytes),
                list(group_page_counts),
                unit_page_ids,
                int(unit_byte_len),
                bool(to_host),
            )
        )
    except ValueError as exc:
        raise SnapshotArenaCorrupt(str(exc)) from exc


def _copy_kda_snapshot_pages_cpu(
    host_buf,
    group_layer_bases,
    group_page_bytes,
    group_page_counts,
    unit_page_ids,
    unit_byte_len: int,
    *,
    to_host: bool,
) -> bool:
    try:
        from batchgen.runtime.native_loader import core_engine
    except Exception:  # noqa: BLE001 - pure CPU / non-native environment
        return False
    fn = getattr(core_engine, "copy_kda_snapshot_pages_cpu", None)
    if fn is None:
        return False
    try:
        fn(
            host_buf,
            [list(bases) for bases in group_layer_bases],
            list(group_page_bytes),
            list(group_page_counts),
            unit_page_ids,
            int(unit_byte_len),
            bool(to_host),
        )
    except ValueError as exc:
        raise SnapshotArenaCorrupt(str(exc)) from exc
    return True


def snapshot_host_views(provider, configs):
    """Bind native page geometry once, before any concurrent page access."""
    @cache
    def resolve():
        from batchgen.runtime.native_loader import core_engine

        result = {}
        for group, view in provider().items():
            config = configs[group]
            geometry = core_engine.describe_host_kv_page_geometry(config)
            # Page-split FP8 K-only regions (e.g. auxiliary DSA index-key KV)
            # share the same contiguous k_page_bytes layout per page as AoS
            # K-only regions; only V-cache regions lack a single K-only slab.
            if geometry["has_v_cache"]:
                raise SnapshotArenaCorrupt("KDA records require K-only Host pages")
            layers = tuple(range(config.num_layers))
            if view.uses_logical_layer_mapping:
                mapping = tuple(config.logical_to_physical_layer)
                layers = tuple(mapping.index(physical) for physical in layers)
            result[group] = _SnapshotHostView(
                view, layers, int(geometry["k_page_bytes"]), int(config.num_pages)
            )
        return result

    return resolve


def _copy_snapshot_pages(views, window, chunks, *, write):
    """Stream contiguous bytes in physical layer/page order, bypassing local rows."""
    spans = []
    for chunk in chunks:
        if chunk.device.type != "cpu" or not chunk.is_contiguous() or chunk.element_size() != 1:
            raise TrajectorySnapshotShapeMismatch("expected contiguous host bytes")
        spans.append((chunk.data_ptr(), chunk.numel()))
    spans.reverse()
    for group, pages in sorted(window.items()):
        view = views[group]
        if any(page < 0 or page >= view.page_count for page in pages):
            raise SnapshotArenaCorrupt("snapshot page outside Host KV region")
        # HostPagedKVLayout stores consecutive K pages at page-byte stride.
        # Merge runs within a layer, never across its alignment padding.
        runs = []
        for _, run in groupby(enumerate(pages), key=lambda pair: pair[1] - pair[0]):
            run_items = list(run)
            runs.append((run_items[0][1], len(run_items)))
        for layer in view.layers:
            for page, count in runs:
                address = view.k_page_ptr(layer, page)
                if not address:
                    raise SnapshotArenaCorrupt("null Host KV page")
                room = count * view.page_bytes
                while room and spans:
                    ptr, length = spans.pop()
                    size = min(room, length)
                    if write:
                        ctypes.memmove(address, ptr, size)
                    else:
                        ctypes.memmove(ptr, address, size)
                    if size < length:
                        spans.append((ptr + size, length - size))
                    room -= size
                    address += size
                if not spans:
                    return
    raise SnapshotArenaCorrupt("snapshot exceeds Host KV page window")


class HostKVSnapshotArenaAllocator:
    """Allocate, fill and release snapshot arenas in Host KV pages.

    The pool-segment lane, reused verbatim: register a negative pseudo sid in
    every KV group, allocate its pages, write the blob through the worker view's
    CPU path, retain the pages so they survive the pseudo sequence, then
    unregister it. An allocation that fails part way is rolled back here, so a
    caller never sees a half-built arena.
    """

    def __init__(
        self,
        *,
        host_views_provider: Callable[[], Mapping[int, object]],
        page_tokens: int,
        host_page_bytes_all_layers: int,
        next_pseudo_sid: Callable[[], int],
        torch_module=None,
    ) -> None:
        if int(page_tokens) <= 0:
            raise SnapshotArenaCorrupt(
                f"page_tokens must be positive, got {page_tokens}"
            )
        if int(host_page_bytes_all_layers) <= 0:
            raise SnapshotArenaCorrupt(
                "host_page_bytes_all_layers must be positive, got "
                f"{host_page_bytes_all_layers}"
            )
        self._host_views_provider = host_views_provider
        self._page_tokens = int(page_tokens)
        self._host_page_bytes_all_layers = int(host_page_bytes_all_layers)
        self._next_pseudo_sid = next_pseudo_sid
        self._torch = torch_module
        # One CPU staging window per group, sized by the C++ worker view.
        # Track the written extent so padding stays zero across reuse.
        self._staging_windows: dict[int, tuple[int, object, int]] = {}

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def direct_page_target(
        self,
        arenas_by_sid: Mapping[int, SnapshotArena],
        unit_indices: Sequence[int],
    ) -> _DirectHostPageTarget | None:
        return _build_direct_host_page_target(
            self._host_views_provider, arenas_by_sid, unit_indices
        )

    def allocate(
        self, *, page_count: int, unit_count: int = 1
    ) -> SnapshotArena:
        """Take ``page_count`` Host pages per group; write and retain nothing.

        PHASE 1 of the G>1 transaction, and the only phase that mutates
        allocator state, so it runs on the host-KV LEADER alone. The pages leave
        the free pool here -- which is the whole point of R1: the boundary
        planner sees them gone and cannot double-promise the bytes -- while the
        pseudo sequence stays REGISTERED and the pages stay chain-owned, so
        ``retain`` can still find them in a later phase of the same pass.

        The returned arena is not yet usable as a record: it has no bytes in
        it. A caller that abandons it MUST hand it to ``rollback``.
        """

        pages = int(page_count)
        units = int(unit_count)
        if pages <= 0:
            raise SnapshotArenaCorrupt(
                f"a snapshot arena needs at least one Host page, got {pages}"
            )
        if units <= 0:
            raise SnapshotArenaCorrupt(
                f"a snapshot arena needs at least one head unit, got {units}"
            )
        if pages % units:
            raise SnapshotArenaCorrupt(
                f"{pages} arena page(s) do not divide into {units} equal "
                "unit windows"
            )
        views = dict(self._host_views_provider())
        if not views:
            raise SnapshotArenaCorrupt(
                "no Host KV worker views to allocate a snapshot arena in"
            )
        pseudo_sid = int(self._next_pseudo_sid())
        tokens = pages * self._page_tokens
        registered: list[int] = []
        page_ids_by_group: dict[int, tuple[int, ...]] = {}
        try:
            for group_id, view in sorted(views.items()):
                view.register_sequences([pseudo_sid])
                registered.append(int(group_id))
                view.allocate_pages_for_sequences([(pseudo_sid, tokens)])
                table = view.build_page_table([pseudo_sid])[0]
                # Sort ascending so consecutive host pages coalesce into
                # contiguous DMA runs (HostPagedKVBackend pops descending, and
                # sorting also re-coalesces post-eviction fragments before
                # unit_window slices into per-unit blocks). KDA arenas are
                # pure byte arenas and RetainPages is order-independent.
                page_ids = tuple(sorted(int(page) for page in table))
                if len(page_ids) != pages:
                    raise SnapshotArenaCorrupt(
                        f"snapshot arena got {len(page_ids)} Host pages in "
                        f"group {group_id}, planned {pages}"
                    )
                page_ids_by_group[int(group_id)] = page_ids
        except SnapshotArenaCorrupt:
            self._rollback(views, registered, pseudo_sid)
            raise
        except Exception as exc:
            self._rollback(views, registered, pseudo_sid)
            if not any(
                marker in str(exc) for marker in _POOL_PRESSURE_MARKERS
            ):
                # Only page exhaustion is recoverable. Anything else is a bug
                # and must NOT be downgraded into the fail-safe skip path.
                raise
            # The Host allocator checks the aggregate free count before taking
            # a page, so a refused group allocated nothing.
            raise SnapshotArenaUnavailable(
                f"Host KV pool could not supply {pages} page(s) per group for "
                f"a trajectory snapshot arena: {exc}"
            ) from exc
        return SnapshotArena(
            # The caller stamps the record-facing handle; the arena identity
            # inside the allocator is its pseudo sid.
            storage_handle=0,
            pseudo_sid=pseudo_sid,
            page_ids_by_group=page_ids_by_group,
            pages_per_group=pages,
            capacity_bytes=pages * self._host_page_bytes_all_layers,
            payload_bytes=0,
            unit_count=units,
        )

    def write_unit(
        self,
        arena: SnapshotArena,
        *,
        unit_index: int,
        chunks: Sequence[object],
    ) -> int:
        """Write ONE head unit's blob into its own window. Mutates no allocator.

        Record stores supply direct page views. Only the serial frontier
        path temporarily narrows and then restores the local pseudo row.
        """

        views = dict(self._host_views_provider())
        if not views:
            raise SnapshotArenaCorrupt(
                "no Host KV worker views to write a snapshot unit into"
            )
        window = arena.unit_window(unit_index)
        missing = sorted(set(window) - set(int(key) for key in views))
        if missing:
            raise SnapshotArenaCorrupt(
                "missing Host KV worker view for snapshot arena group(s) "
                f"{missing}"
            )
        capacity = arena.pages_per_unit * self._host_page_bytes_all_layers
        payload = sum(int(chunk.numel()) for chunk in chunks)
        if payload > capacity:
            raise TrajectorySnapshotShapeMismatch(
                f"snapshot payload {payload} B does not fit unit window "
                f"{int(unit_index)}'s {capacity} B "
                f"({arena.pages_per_unit} page(s) x "
                f"{self._host_page_bytes_all_layers} B)"
            )
        if _direct_page_io(views):
            _copy_snapshot_pages(views, window, chunks, write=True)
            return payload
        # The separate frontier allocator uses the serial sequence API.
        pseudo_sid = int(arena.pseudo_sid)
        try:
            for group_id, page_ids in sorted(window.items()):
                views[int(group_id)].set_sequence_pages(
                    pseudo_sid, [int(page) for page in page_ids]
                )
            self._write_blob(
                {int(key): views[int(key)] for key in window},
                pseudo_sid,
                arena.pages_per_unit,
                chunks,
            )
        finally:
            # Restore the row to the WHOLE arena, whatever happened: a row left
            # describing one window would make a later retain silently retain a
            # slice.
            for group_id, page_ids in sorted(arena.page_ids_by_group.items()):
                view = views.get(int(group_id))
                if view is None:
                    continue
                view.set_sequence_pages(
                    pseudo_sid, [int(page) for page in page_ids]
                )
        return payload

    def retain(self, arena: SnapshotArena) -> SnapshotArena:
        """Make the arena's pages prefix-resident and drop the pseudo row.

        PHASE 3, leader-only. After this the pages survive the pseudo sequence
        and the arena is identified by its page ids alone, exactly as the
        single-shot path leaves it.
        """

        views = dict(self._host_views_provider())
        if not views:
            raise SnapshotArenaCorrupt(
                "no Host KV worker views to retain a snapshot arena in"
            )
        pseudo_sid = int(arena.pseudo_sid)
        try:
            for group_id, page_ids in sorted(arena.page_ids_by_group.items()):
                view = views.get(int(group_id))
                if view is None:
                    raise SnapshotArenaCorrupt(
                        "missing Host KV worker view for snapshot arena group "
                        f"{group_id}"
                    )
                view.set_sequence_pages(
                    pseudo_sid, [int(page) for page in page_ids]
                )
                retained = [
                    int(page)
                    for page in view.retain_sequence_pages(
                        pseudo_sid, [int(page) for page in page_ids]
                    )
                ]
                if retained != [int(page) for page in page_ids]:
                    raise SnapshotArenaCorrupt(
                        "Host KV retained different pages for the snapshot "
                        f"arena of group {group_id}"
                    )
        except Exception:
            # Retain may have succeeded for earlier groups; release what is
            # resident and let the chain release handle the rest.
            self._release_pages(views, arena.page_ids_by_group, best_effort=True)
            self._rollback(views, sorted(views), pseudo_sid)
            raise
        # The pages are prefix-resident now; the pseudo sequence has an empty
        # chain and its sequence-table slot can go back.
        for _group_id, view in sorted(views.items()):
            view.unregister_sequences([pseudo_sid])
        return arena

    def rollback(self, arena: SnapshotArena) -> None:
        """Hand an allocated-but-never-retained arena's pages back.

        Leader-only: it is the inverse of ``allocate``, so it mutates the same
        allocator state. Used for every path that pre-allocated an arena and
        then did not commit a record into it -- a misaligned boundary, a
        coordinator that no longer holds the prefix, an already-committed
        frontier. Without it those pages would stay out of the free pool with
        no record naming them.
        """

        views = dict(self._host_views_provider())
        self._rollback(views, sorted(int(key) for key in views), arena.pseudo_sid)

    def store(
        self, *, page_count: int, unit_chunks: Sequence[Sequence[object]]
    ) -> SnapshotArena:
        """Allocate ``page_count`` Host pages per group and write every unit.

        The single-shot pure-DP (G==1) transaction: one rank owns the whole
        arena, so all three phases run back to back with no cross-rank ordering
        to respect. ``unit_chunks`` is one chunk tuple per head unit, in unit
        order. Composed from the phases rather than duplicating them, so the
        one-shot and barrier paths cannot drift.
        """

        units = len(unit_chunks)
        arena = self.allocate(page_count=int(page_count), unit_count=units)
        payload = 0
        try:
            for unit_index, chunks in enumerate(unit_chunks):
                payload += self.write_unit(
                    arena, unit_index=unit_index, chunks=chunks
                )
        except Exception:
            self.rollback(arena)
            raise
        # ``retain`` owns its own cleanup, so a failure in it must NOT be
        # rolled back a second time here: the pseudo row is already gone.
        return self.retain(replace(arena, payload_bytes=payload))

    def release(self, arena: SnapshotArena) -> dict[int, int]:
        """Free an arena's Host pages. Only the arena's own pages, ever."""

        views = dict(self._host_views_provider())
        return self._release_pages(views, arena.page_ids_by_group)

    def release_many(self, arenas: Sequence[SnapshotArena]) -> dict[int, int]:
        """Free several retained arenas' Host pages in one call per group.

        Same contract as ``release`` per arena, batched: the host views are
        resolved once and each group gets ONE ``release_resident_pages`` over
        the concatenated page ids, instead of one per arena per group.
        """

        if not arenas:
            return {}
        merged: dict[int, list[int]] = {}
        for arena in arenas:
            for group_id, page_ids in arena.page_ids_by_group.items():
                merged.setdefault(int(group_id), []).extend(
                    int(page) for page in page_ids
                )
        views = dict(self._host_views_provider())
        return self._release_pages(views, merged)

    def rollback_many(self, arenas: Sequence[SnapshotArena]) -> None:
        """``rollback`` for several never-retained arenas, batched per group."""

        if not arenas:
            return
        views = dict(self._host_views_provider())
        pseudo_sids = [int(arena.pseudo_sid) for arena in arenas]
        for group_id in sorted(int(key) for key in views):
            view = views[group_id]
            try:
                view.release_sequence_pages(pseudo_sids)
                view.unregister_sequences(pseudo_sids)
            except Exception:  # noqa: BLE001 - rollback is best effort
                logging.warning(
                    "[%s] rank-local rollback of %s snapshot arena pseudo "
                    "sid(s) group=%s failed",
                    PREFIX,
                    len(pseudo_sids),
                    group_id,
                    exc_info=True,
                )

    # -- internals ---------------------------------------------------------

    def _write_blob(
        self,
        views: Mapping[int, object],
        pseudo_sid: int,
        pages: int,
        chunks: Sequence[object],
    ) -> None:
        """Copy the blob into the arena's pages, group by group.

        The staging tensor's shape and dtype come from the worker view itself
        (``read_sequence_kv_to_cpu`` on the freshly allocated pseudo sequence),
        so the C++ page layout stays the single owner of that geometry; the
        bytes it returns are discarded.

        ARENA LAYOUT (the restore contract): the arena is the concatenation, in
        ascending group order, of each group's whole page-table byte window.
        The blob is written into it from offset 0 in ``SNAPSHOT_CHUNK_NAMES``
        order and may straddle a group boundary; groups past the end of the
        blob keep their pages as reserved capacity and are not written. That
        matches the arena size, which is ``pages x
        host_page_bytes_all_layers`` -- a figure summed across groups.
        """

        torch = self._torch_module()
        flat_chunks = [chunk.reshape(-1).view(torch.uint8) for chunk in chunks]
        cursor = 0
        remaining = sum(int(chunk.numel()) for chunk in flat_chunks)
        for group_id, view in sorted(views.items()):
            staging, window = self._staging_buffer(
                view, int(group_id), pseudo_sid, pages, remaining
            )
            room = int(window.numel())
            written = 0
            while written < room and cursor < len(flat_chunks):
                chunk = flat_chunks[cursor]
                take = min(int(chunk.numel()), room - written)
                window[written : written + take] = chunk[:take]
                written += take
                if take == int(chunk.numel()):
                    cursor += 1
                else:
                    flat_chunks[cursor] = chunk[take:]
            remaining -= written
            view.write_sequence_kv_from_cpu(pseudo_sid, staging, None)
            if remaining <= 0:
                break
        if remaining > 0:
            raise TrajectorySnapshotShapeMismatch(
                f"{remaining} snapshot byte(s) did not fit the arena"
            )

    def _staging_buffer(
        self, view: object, group_id: int, pseudo_sid: int, pages: int, remaining: int
    ):
        """Reuse the view's CPU window and keep its unwritten suffix zero."""
        cached = self._staging_windows.get(group_id)
        if cached is None or cached[0] != pages:
            staging = view.read_sequence_kv_to_cpu(pseudo_sid)[0]
            previous = None
        else:
            _, staging, previous = cached
        window = staging.reshape(-1).view(self._torch_module().uint8)
        if previous is None:
            previous = int(window.numel())
        written = min(remaining, int(window.numel()))
        if written < previous:
            window[written:previous].zero_()
        self._staging_windows[group_id] = (pages, staging, written)
        return staging, window

    def _release_pages(
        self,
        views: Mapping[int, object],
        page_ids_by_group: Mapping[int, Sequence[int]],
        *,
        best_effort: bool = False,
    ) -> dict[int, int]:
        released: dict[int, int] = {}
        for group_id, page_ids in sorted(page_ids_by_group.items()):
            view = views.get(int(group_id))
            if view is None:
                raise SnapshotArenaCorrupt(
                    "missing Host KV worker view for snapshot arena group "
                    f"{group_id}"
                )
            ids = [int(page) for page in page_ids]
            if not ids:
                released[int(group_id)] = 0
                continue
            try:
                view.release_resident_pages(ids)
            except Exception:
                if not best_effort:
                    raise
                released[int(group_id)] = 0
                continue
            released[int(group_id)] = len(ids)
        return released

    def _rollback(
        self,
        views: Mapping[int, object],
        registered: Sequence[int],
        pseudo_sid: int,
    ) -> None:
        for group_id in sorted({int(value) for value in registered}):
            view = views.get(int(group_id))
            if view is None:
                continue
            try:
                view.release_sequence_pages([pseudo_sid])
                view.unregister_sequences([pseudo_sid])
            except Exception:  # noqa: BLE001 - rollback is best effort
                logging.warning(
                    "[%s] rank-local rollback of snapshot arena pseudo_sid=%s "
                    "group=%s failed",
                    PREFIX,
                    pseudo_sid,
                    group_id,
                )


# ---------------------------------------------------------------------------
# The D2H copy (the other boundary tests monkeypatch)
# ---------------------------------------------------------------------------


class KDAStateSnapshotReader:
    """Copy KDA state off the device in snapshot profile order.

    Prefill-end records use a bounded pinned pipeline. The optional prefix
    frontier reads individual snapshots at its own commit boundary.
    """

    supports_direct_page_dma = True

    def __init__(
        self,
        *,
        state_manager_provider: Callable[[], object],
        profile: KDASnapshotProfile,
        torch_module=None,
    ) -> None:
        self._state_manager_provider = state_manager_provider
        self._profile = profile
        self._torch = torch_module
        self._prefill_transfer: _KDAPrefillTransfer | None = None

    @property
    def profile(self) -> KDASnapshotProfile:
        return self._profile

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def read_slot(self, sequence_id: int) -> tuple[object, ...]:
        manager = self._state_manager()
        slot = self._slot_for(manager, sequence_id)
        return tuple(
            self._to_host_bytes(tensor[:, slot])
            for tensor in _snapshot_pool_views(manager)
        )

    def submit_prefill_wave(
        self,
        sequence_ids: Sequence[int],
        *,
        unit_count: int,
        write_units: Callable,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
    ):
        """Enqueue a non-blocking GPU D2H offload batch; returns Future or None on CPU."""
        manager = self._state_manager()
        slots = tuple(self._slot_for(manager, sid) for sid in sequence_ids)
        layout = getattr(manager, "recurrent_layout", "kv")
        pools = _snapshot_dma_pools(manager, layout)
        torch = self._torch_module()
        if _cpu_transfer(torch, pools):
            return None
        if self._prefill_transfer is None:
            self._prefill_transfer = _KDAPrefillTransfer(
                torch, pools[0].device, self._profile, unit_count
            )
        return self._prefill_transfer.submit(
            pools,
            sequence_ids,
            slots,
            write_units,
            direct_target=direct_target,
            on_direct_written=on_direct_written,
        )

    def write_prefill_wave(
        self,
        sequence_ids: Sequence[int],
        *,
        unit_count: int,
        write_units: Callable,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
    ) -> bool:
        """Drain this rank's D2H and host writes behind one wave wait."""
        manager = self._state_manager()
        slots = tuple(self._slot_for(manager, sid) for sid in sequence_ids)
        layout = getattr(manager, "recurrent_layout", "kv")
        pools = _snapshot_dma_pools(manager, layout)
        torch = self._torch_module()
        if _cpu_transfer(torch, pools):
            snap_layout = SnapshotLayout(self._profile)
            unit_bytes = snap_layout.total_bytes // unit_count
            wire = torch.empty((1, unit_count, unit_bytes),
                               device="cpu", dtype=torch.uint8)
            sizes = [size // unit_count for size in snap_layout.chunk_bytes]
            native_cpu = direct_target is not None
            for sid, slot in zip(sequence_ids, slots, strict=True):
                _wire_copy(pools, (slot,), wire, snap_layout, pack=True)
                if native_cpu:
                    if _copy_kda_snapshot_pages_cpu(
                        wire.reshape(-1, unit_bytes),
                        direct_target.group_layer_bases,
                        direct_target.group_page_bytes,
                        direct_target.group_page_counts,
                        direct_target.unit_page_ids_for((sid,)),
                        unit_bytes,
                        to_host=True,
                    ):
                        if on_direct_written is not None:
                            on_direct_written((sid,))
                        continue
                    native_cpu = False
                write_units(sid, tuple(unit.split(sizes) for unit in wire[0]))
            return native_cpu
        if self._prefill_transfer is None:
            self._prefill_transfer = _KDAPrefillTransfer(
                torch, pools[0].device, self._profile, unit_count
            )
        transfer = self._prefill_transfer
        return transfer.run(
            pools,
            sequence_ids,
            slots,
            write_units,
            direct_target=direct_target,
            on_direct_written=on_direct_written,
        )

    def _state_manager(self):
        manager = self._state_manager_provider()
        if manager is None:
            raise TrajectoryStateUnavailable(
                "this model keeps no KDA state pool, so a trajectory snapshot "
                "has nothing to copy"
            )
        return manager

    def release_prefill_buffers(self) -> None:
        """Free the prefill transfer's cached device wave buffers.

        The record store calls this once a prefill wave's records are
        durable, so the double-buffered staging lives across the wave's
        micro-batch offloads but never into decode.
        """
        if self._prefill_transfer is not None:
            self._prefill_transfer.release_buffers()

    def close(self) -> None:
        """Drain and release the underlying prefill transfer, if created."""
        if self._prefill_transfer is not None:
            self._prefill_transfer.close()
            self._prefill_transfer = None

    @staticmethod
    def _slot_for(manager, sequence_id: int) -> int:
        if not manager.has_sequence_state_item(int(sequence_id)):
            raise TrajectoryStateUnavailable(
                f"sequence {sequence_id} holds no KDA state slot at the commit "
                "boundary"
            )
        return int(manager.get_sequence_state_item(int(sequence_id)))

    def _to_host_bytes(self, tensor):
        torch = self._torch_module()
        # ``[:, slot]`` is strided over the layer dim: make it dense on the
        # device (current stream, after the prefill writes), then copy once.
        return (
            tensor.contiguous()
            .reshape(-1)
            .to("cpu")
            .view(torch.uint8)
        )


def _snapshot_pool_views(manager):
    """Expose the established [K, V] record format for per-slot copies."""
    recurrent = manager.get_recurrent_tensors()
    if getattr(manager, "recurrent_layout", "kv") == "vk":
        recurrent = recurrent.transpose(-1, -2)
    return (recurrent, *manager.get_conv_tensors())


def _snapshot_dma_pools(manager, recurrent_layout):
    # Logical conv views already expose [channel, history] in both layouts.
    recurrent = manager.get_recurrent_tensors()
    if recurrent_layout == "vk":
        recurrent = recurrent.movedim(-1, -2)
    return (recurrent, *manager.get_conv_tensors())


def _cpu_transfer(runtime, pools):
    import torch

    return pools[0].device.type == "cpu" and runtime is torch


def _wire_copy(pools, slots, wire, layout, *, pack, slot_indices=None):
    """Map [slot, unit, chunk, layer, ...] to logical pool axes on device.

    Uses a single contiguous slice when ``slots`` is one contiguous run (zero
    index tensor overhead), and batched ``index_copy_`` / ``index_select``
    otherwise so fragmented slots execute in one kernel per pool instead of
    one kernel per isolated slot run.
    """
    count = len(slots)
    if count == 0:
        return
    units = wire.size(1)
    regions = wire.split([size // units for size in layout.chunk_bytes], dim=2)
    is_contiguous = count == 1 or all(
        slots[i] == slots[0] + i for i in range(1, count)
    )
    idx = None
    if not is_contiguous:
        if slot_indices is not None:
            idx = slot_indices
        else:
            import torch

            idx = torch.tensor(slots, dtype=torch.long, device=wire.device)

    for pool, region in zip(pools, regions, strict=True):
        if pool.device != wire.device or pool.size(1) <= 0:
            raise TrajectorySnapshotShapeMismatch("KDA pool and unit geometry disagree")
        per_slot_bytes = (pool.numel() // pool.size(1)) * pool.element_size()
        if per_slot_bytes != region.size(2) * units:
            raise TrajectorySnapshotShapeMismatch("KDA pool and unit geometry disagree")
        # Reinterpret on device only. No reordering of host DMA bytes.
        part = region.narrow(0, 0, count).view(pool.dtype)
        part = part.view(count, units, pool.size(0), -1, *pool.shape[3:])
        if is_contiguous:
            live = pool.narrow(1, slots[0], count)
            target = live.unflatten(2, (units, -1)).movedim(0, 2)
            source, destination = (target, part) if pack else (part, target)
            if source.is_cuda:
                destination.copy_(source)
            else:
                # CPU-only engines operate directly on the compute tensors.
                # Use an indexed gather/scatter, never transpose a host slab.
                import torch

                indices = torch.arange(count, device="cpu")
                destination.index_copy_(0, indices, source)
        else:
            pool_view = pool.unflatten(2, (units, -1))
            part_for_pool = part.movedim(2, 0)
            if pack:
                part_for_pool.copy_(pool_view.index_select(1, idx))
            else:
                pool_view.index_copy_(1, idx, part_for_pool)


_PREFILL_STAGING_TARGET_BYTES = 256 * 1024**2  # per slab, or one oversized slot


def _copy_kda_slot_run(source, destination, copy_rows):
    """Copy [layers, adjacent slots, bytes] with pitched 2-D transfers."""
    layers, slots, width = source.shape
    if slots == 1 or source.stride(1) == destination.stride(1) == width:
        copy_rows(source.view(layers, -1), destination.view(layers, -1))
        return
    # An interleaved convolution has another channel group between slots.
    # Each slice along either outer axis is still a rectangular 2-D copy.
    axis = 0 if layers <= slots else 1
    for src, dst in zip(source.unbind(axis), destination.unbind(axis), strict=True):
        copy_rows(src, dst)


def _copy_kda_rows_to_host(source, destination) -> None:
    from batchgen.runtime.native_loader import core_engine

    core_engine.copy_kda_snapshot_rows_to_host(source, destination)


class _KDAPrefillTransfer:
    """Double-buffered pack on a pack stream overlapped with DMA on a copy stream.

    Two device wave buffers are cached on the transfer (grow-only, at most
    ``capacity`` rows each) and alternate across the chunks of every wave on
    BOTH the direct Host-page DMA path and the pinned-staging path: chunk
    i+1 packs into one buffer on the pack stream while chunk i's D2H drains
    the other on the copy stream. Buffer b is repacked only after its
    previous D2H (``dma_done[b]``, kept across waves). ``release_buffers``
    drops the device buffers once the prefill wave's records are durable.
    """

    def __init__(self, torch, device, profile: KDASnapshotProfile, unit_count: int):
        self._torch = torch
        self._device = device
        layout = SnapshotLayout(profile=profile)
        self._capacity = max(1, _PREFILL_STAGING_TARGET_BYTES // layout.total_bytes)
        self._layout = layout
        self._unit_count = unit_count
        self._buffers: tuple | None = None
        self._staging: tuple | None = None
        self._stream = torch.cuda.Stream(device=device)
        self._compute_ready = torch.cuda.Event()
        self._copy_done = tuple(torch.cuda.Event() for _ in range(2))
        self._pack_stream = None
        self._pack_done: tuple | None = None
        self._dma_done: tuple | None = None
        # Cached device wave buffers and whether each has a D2H recorded in
        # dma_done that a later pack into it must wait for.
        self._wave_device: tuple | None = None
        self._buffer_in_flight = [False, False]
        self._closed = False
        # A fresh thread's current CUDA device is 0, not this rank's; bind
        # the pool's device once at thread start so no CUDA call in this
        # executor runs under (and retains) a foreign device-0 context.
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="kda-offload",
            initializer=torch.cuda.set_device,
            initargs=(device,),
        )

    def _ensure_pack_pipeline(self):
        if self._pack_stream is None:
            torch = self._torch
            self._pack_stream = torch.cuda.Stream(device=self._device)
            self._pack_done = tuple(torch.cuda.Event() for _ in range(2))
            self._dma_done = tuple(torch.cuda.Event() for _ in range(2))
        return self._pack_stream, self._pack_done, self._dma_done

    def _ensure_wave_device(self, rows: int):
        """The two cached device wave buffers, grown to ``rows`` rows.

        Called at a wave start on the executor thread. Every earlier wave
        ended with its GPU work complete (the direct path's stream sync, the
        staging path's per-chunk event syncs, or the failure path's stream
        syncs), so a grown buffer replaces one no stream still reads.
        """
        if self._wave_device is None or int(self._wave_device[0].shape[0]) < rows:
            torch = self._torch
            unit_bytes = self._layout.total_bytes // self._unit_count
            self._wave_device = None
            with torch.inference_mode(False):
                self._wave_device = tuple(
                    torch.empty(
                        (rows, self._unit_count, unit_bytes),
                        dtype=torch.uint8,
                        device=self._device,
                    )
                    for _ in range(2)
                )
            self._buffer_in_flight = [False, False]
        return self._wave_device

    def release_buffers(self) -> None:
        """Drop the cached device wave buffers (prefill end).

        Runs on the executor so it orders after every submitted wave, each
        of which leaves its GPU work complete before returning.
        """
        if self._closed:
            self._wave_device = None
            self._buffer_in_flight = [False, False]
            return

        def drop():
            self._wave_device = None
            self._buffer_in_flight = [False, False]

        self._executor.submit(drop).result()

    def close(self) -> None:
        """Drain queued work, drop device/host staging buffers, and stop the executor."""
        if self._closed:
            return
        try:
            self.release_buffers()
        finally:
            self._closed = True
            self._wave_device = None
            self._buffer_in_flight = [False, False]
            self._buffers = None
            self._staging = None
            self._executor.shutdown(wait=True)

    def _ensure_staging(self):
        if self._staging is None:
            torch = self._torch
            with torch.inference_mode(False):
                self._buffers = tuple(
                    torch.empty(
                        self._capacity * self._layout.total_bytes,
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                    for _ in range(2)
                )
                self._staging = tuple(
                    buffer.view(self._capacity, self._unit_count, -1)
                    for buffer in self._buffers
                )
        return self._staging

    def submit(
        self,
        pools,
        sequence_ids,
        slots,
        write_units,
        *,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
    ):
        """Record a per-batch compute-ready event and submit async D2H."""
        torch = self._torch
        if len(set(slots)) != len(slots):
            raise TrajectorySnapshotShapeMismatch("prefill KDA rows share a state slot")
        ready_event = torch.cuda.Event()
        ready_event.record(torch.cuda.current_stream(device=self._device))
        return self._executor.submit(
            self._drain,
            pools,
            tuple(sequence_ids),
            tuple(slots),
            write_units,
            direct_target,
            on_direct_written,
            ready_event,
        )

    def run(
        self,
        pools,
        sequence_ids,
        slots,
        write_units,
        *,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
    ) -> bool:
        torch = self._torch
        if len(set(slots)) != len(slots):
            raise TrajectorySnapshotShapeMismatch("prefill KDA rows share a state slot")
        self._compute_ready.record(torch.cuda.current_stream(device=self._device))
        return self._executor.submit(
            self._drain,
            pools,
            tuple(sequence_ids),
            tuple(slots),
            write_units,
            direct_target,
            on_direct_written,
            self._compute_ready,
        ).result()

    def _drain(
        self,
        sources,
        sequence_ids,
        slots,
        write_units,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
        compute_ready=None,
    ) -> bool:
        torch = self._torch
        if not slots:
            return False
        ready_event = compute_ready if compute_ready is not None else self._compute_ready
        unit_bytes = self._layout.total_bytes // self._unit_count
        wave_rows = min(len(slots), self._capacity)
        direct_active = direct_target is not None
        pack_stream, pack_done, dma_done = self._ensure_pack_pipeline()
        in_flight = self._buffer_in_flight
        direct_written_any = False
        with torch.inference_mode():
            pending = deque()
            try:
                wave_buffers = self._ensure_wave_device(wave_rows)
                in_flight = self._buffer_in_flight
                with torch.cuda.stream(pack_stream):
                    pack_stream.wait_event(ready_event)
                for chunk_no, start in enumerate(range(0, len(slots), self._capacity)):
                    if not direct_active:
                        staging = self._ensure_staging()
                        if len(pending) == len(staging):
                            self._write_chunk(
                                *pending.popleft(),
                                write_units,
                                direct_target,
                                on_direct_written,
                            )
                    stop = start + self._capacity
                    chunk_sids = sequence_ids[start:stop]
                    chunk_slots = slots[start:stop]
                    buf_idx = chunk_no % len(wave_buffers)
                    device_slice = wave_buffers[buf_idx][:len(chunk_slots)]
                    order = sorted(range(len(chunk_slots)), key=chunk_slots.__getitem__)
                    ordered_slots = [chunk_slots[i] for i in order]
                    ordered_sids = [chunk_sids[i] for i in order]

                    # Pack chunk i into buffer b while chunk i-1's D2H drains
                    # the other buffer; b's previous D2H must finish first.
                    with torch.cuda.stream(pack_stream):
                        if in_flight[buf_idx]:
                            pack_stream.wait_event(dma_done[buf_idx])
                        _wire_copy(sources, ordered_slots, device_slice, self._layout, pack=True)
                        pack_done[buf_idx].record(pack_stream)
                    with torch.cuda.stream(self._stream):
                        self._stream.wait_event(pack_done[buf_idx])
                        if direct_active:
                            unit_page_ids = direct_target.unit_page_ids_for(ordered_sids)
                            ok = _dma_kda_snapshot_pages_batch(
                                device_slice.reshape(-1, unit_bytes),
                                direct_target.group_layer_bases,
                                direct_target.group_page_bytes,
                                direct_target.group_page_counts,
                                unit_page_ids,
                                unit_bytes,
                                to_host=True,
                            )
                            if ok:
                                direct_written_any = True
                                dma_done[buf_idx].record(self._stream)
                                in_flight[buf_idx] = True
                                continue
                            if direct_written_any:
                                raise SnapshotArenaCorrupt(
                                    "direct KDA GPU DMA became unavailable mid-wave"
                                )
                            direct_active = False

                        staging = self._ensure_staging()
                        ring_index = chunk_no % len(staging)
                        host = staging[ring_index][:len(chunk_slots)]
                        _copy_kda_rows_to_host(device_slice.flatten(1), host.flatten(1))
                        self._copy_done[ring_index].record(self._stream)
                        dma_done[buf_idx].record(self._stream)
                        in_flight[buf_idx] = True
                    columns = [0] * len(chunk_slots)
                    for column, index in enumerate(order):
                        columns[index] = column
                    pending.append((ring_index, chunk_sids, ordered_sids, columns))

                if direct_written_any:
                    self._stream.synchronize()
                    in_flight[:] = [False] * len(in_flight)
                    if on_direct_written is not None:
                        on_direct_written(sequence_ids)
                    return True
                while pending:
                    self._write_chunk(
                        *pending.popleft(),
                        write_units,
                        direct_target,
                        on_direct_written,
                    )
                in_flight[:] = [False] * len(in_flight)
                return False
            except BaseException:
                # An enqueue or a CPU write may fail with pack/DMA still using a slab.
                if pack_stream is not self._stream:
                    pack_stream.synchronize()
                self._stream.synchronize()
                in_flight[:] = [False] * len(in_flight)
                raise
            finally:
                wave_buffers = None

    def _write_chunk(
        self,
        ring_index,
        sequence_ids,
        ordered_sids,
        columns,
        write_units,
        direct_target: _DirectHostPageTarget | None = None,
        on_direct_written: Callable[[Sequence[int]], None] | None = None,
    ):
        self._copy_done[ring_index].synchronize()
        staging = self._staging[ring_index]
        if direct_target is not None:
            unit_bytes = self._layout.total_bytes // self._unit_count
            host_rows = staging[:len(ordered_sids)]
            if _copy_kda_snapshot_pages_cpu(
                host_rows.reshape(-1, unit_bytes),
                direct_target.group_layer_bases,
                direct_target.group_page_bytes,
                direct_target.group_page_counts,
                direct_target.unit_page_ids_for(ordered_sids),
                unit_bytes,
                to_host=True,
            ):
                if on_direct_written is not None:
                    on_direct_written(sequence_ids)
                return
        sizes = [size // self._unit_count for size in self._layout.chunk_bytes]
        for sid, column in zip(sequence_ids, columns, strict=True):
            write_units(sid, tuple(unit.split(sizes) for unit in staging[column]))


# ---------------------------------------------------------------------------
# The commit transaction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TrajectoryCommitOutcome:
    """What one flag-on commit step did.

    ``installed`` separates the pure-DP transaction from the G>1 one. At G==1
    one rank owns the whole arena, so the record is installed inside
    ``commit``. At G>1 the record binds unit windows written by G different
    ranks, so ``commit`` only writes THIS rank's units and the record is
    installed by ``finalize`` once every rank has passed the all-ranks
    barrier.
    """

    session_key: str
    record: TrajectoryFrontierRecord | None
    arena: SnapshotArena
    advanced: bool
    previous_release: FrontierReleaseOutcome | None
    installed: bool = True
    group_rank: int = 0
    rank_bytes: int = 0


@dataclass(frozen=True)
class _PendingFrontier:
    """A rank's units written, waiting for the barrier before its record
    installs.

    Deliberately carries NO install decision: the decision is re-taken at
    finalize from the registry as it stands after the barrier, because a
    sibling sequence of the same pass may have installed this very session in
    between. A decision cached here would be exactly the stale answer that made
    a replayed baseline blow up inside ``registry.begin``.
    """

    sequence_id: int
    namespace_digest: tuple[int, ...]
    frontier_token_ids: tuple[int, ...]
    page_ids_by_group: Mapping[int, tuple[int, ...]]
    snapshot: KDASnapshotDescriptor
    arena: SnapshotArena


@dataclass(frozen=True)
class TrajectoryFinalizeOutcome:
    """What the post-barrier finalize step installed and what it gave back.

    ``rolled_back_sequence_ids`` is every arena whose pages went home WITHOUT a
    record: a reservation no commit consumed, and a pending write the decision
    table turned down at the barrier. ``deduped_sequence_ids`` is the subset of
    those the table named a dedupe or a refusal for, so a no-op is countable
    separately from a sequence that simply never committed.
    """

    installed: tuple[TrajectoryCommitOutcome, ...]
    rolled_back_sequence_ids: tuple[int, ...]
    failed_sequence_ids: tuple[int, ...]
    deduped_sequence_ids: tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# The install decision table
# ---------------------------------------------------------------------------

# What a commit step is allowed to do to the session a frontier belongs to.
INSTALL_BEGIN = "begin"
INSTALL_ADVANCE = "advance"
INSTALL_DEDUP = "dedup"
INSTALL_REFUSE = "refuse"

INSTALL_ACTIONS = (
    INSTALL_BEGIN,
    INSTALL_ADVANCE,
    INSTALL_DEDUP,
    INSTALL_REFUSE,
)


@dataclass(frozen=True)
class FrontierInstallDecision:
    """THE answer to "what does this commit do to its session?".

    Produced by ``TrajectoryFrontierCommitter.decide_install`` and by nothing
    else, so the single-phase (G==1) commit, the three-phase (G>1) reservation
    and the post-barrier finalize cannot disagree about what a session already
    holds. ``session_key`` is always the session the decision is ABOUT, even for
    a dedupe or a refusal, so the log line names it.
    """

    action: str
    session_key: str
    boundary_tokens: int
    previous_session_key: str | None = None
    skip_reason: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if self.action not in INSTALL_ACTIONS:
            raise SnapshotArenaCorrupt(
                f"unknown frontier install action {self.action!r}; known "
                "actions are " + ", ".join(INSTALL_ACTIONS)
            )
        if self.action == INSTALL_ADVANCE and not self.previous_session_key:
            raise SnapshotArenaCorrupt(
                "an advance decision must name the session it advances"
            )
        if self.installs:
            if self.skip_reason:
                raise SnapshotArenaCorrupt(
                    f"a {self.action!r} decision installs a record, so it "
                    f"cannot also carry skip reason {self.skip_reason!r}"
                )
        elif self.skip_reason not in SKIP_REASONS:
            raise SnapshotArenaCorrupt(
                f"a {self.action!r} decision must carry a known skip reason, "
                f"got {self.skip_reason!r}"
            )

    @property
    def installs(self) -> bool:
        """Does this decision put a record in the registry?"""

        return self.action in (INSTALL_BEGIN, INSTALL_ADVANCE)

    @property
    def is_dedup(self) -> bool:
        return self.action == INSTALL_DEDUP


class TrajectoryFrontierCommitter:
    """Owns the frontier registry, the snapshot arenas and the reverse index.

    One instance per worker rank. The registry decides record lifetime; this
    class decides where the bytes live and which session a Host page belongs to,
    so an eviction of prefix pages can find and retire the record atomically.
    """

    def __init__(
        self,
        *,
        rank: int,
        page_tokens: int,
        host_page_bytes_all_layers: int,
        arena_allocator,
        snapshot_reader,
        group_size: int = 1,
        group_rank: int = 0,
        unit_count: int = 1,
        owns_registry: bool = True,
        logger=None,
    ) -> None:
        self._rank = int(rank)
        if int(group_size) == 1 and not owns_registry:
            raise SnapshotArenaCorrupt(
                "a pure-DP (group_size=1) committer is the only rank of its "
                "group, so it must own its registry"
            )
        # ``rank_unit_window`` owns the ownership rule, including the named
        # refusals of a non-positive group, an out-of-range rank and a group
        # size that does not divide the record's unit count.
        self._unit_indices = rank_unit_window(
            unit_count=unit_count, group_size=group_size, group_rank=group_rank
        )
        self._group_size = int(group_size)
        self._group_rank = int(group_rank)
        self._unit_count = int(unit_count)
        self._owns_registry = bool(owns_registry)
        self._host_page_bytes_all_layers = int(host_page_bytes_all_layers)
        self._arena_allocator = arena_allocator
        self._snapshot_reader = snapshot_reader
        self._logger = logger if logger is not None else logging
        # The D2H blob this rank copies (one live shard) and the record's own
        # quantum (one head unit). ``unit_profile`` refuses, by name, a unit
        # count that does not divide the model's head or conv-channel count.
        self._rank_layout = SnapshotLayout(profile=snapshot_reader.profile)
        self._unit_layout = SnapshotLayout(
            profile=unit_profile(
                snapshot_reader.profile,
                group_size=self._group_size,
                unit_count=self._unit_count,
            )
        )
        self._registry = TrajectoryFrontierRegistry(
            page_tokens=int(page_tokens),
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            release_record=self._release_record,
        )
        self._arenas_by_handle: dict[int, SnapshotArena] = {}
        # A resident prefix page can back MORE than one frontier: the
        # coordinator dedups shared prefixes, so two trajectories over the same
        # system prefix legitimately list the same page. Evicting that page
        # retires every frontier standing on it.
        self._page_sessions: dict[tuple[int, int], set[str]] = {}
        self._pages_by_session: dict[str, set[tuple[int, int]]] = {}
        self._next_storage_handle = 0
        # G>1 only: arenas the LEADER pre-allocated for this pass (sequence id
        # -> arena), and the unit writes already made into them awaiting the
        # post-barrier install.
        self._reserved: dict[int, SnapshotArena] = {}
        self._pending: dict[int, _PendingFrontier] = {}
        self._skips: dict[str, int] = {}
        # G>1 only: the install decision taken for each sequence THIS pass.
        # Two jobs, both of which the single-phase path gets from the registry
        # for free because it installs inside the commit step:
        #   * a sequence's decision claims its session key, so a sibling
        #     sequence over the same baseline in the same batch dedupes instead
        #     of racing it to a second record;
        #   * the reserve step, the commit boundary and the finalize all ask the
        #     same question, so a named skip is logged and counted ONCE.
        # Cleared by ``finalize``, which is this path's pass boundary.
        self._decisions: dict[int, FrontierInstallDecision] = {}

    # -- read ---------------------------------------------------------------

    @property
    def registry(self) -> TrajectoryFrontierRegistry:
        return self._registry

    @property
    def unit_layout(self) -> SnapshotLayout:
        """Byte layout of ONE record head unit (the arena window layout)."""

        return self._unit_layout

    @property
    def rank_profile(self):
        """Geometry of the live shard THIS rank copies and restores."""

        return self._rank_layout.profile

    @property
    def group_size(self) -> int:
        return self._group_size

    @property
    def group_rank(self) -> int:
        return self._group_rank

    @property
    def unit_count(self) -> int:
        return self._unit_count

    @property
    def unit_indices(self) -> tuple[int, ...]:
        """The record units this rank owns, in unit order."""

        return self._unit_indices

    @property
    def owns_registry(self) -> bool:
        return self._owns_registry

    def skips(self) -> dict[str, int]:
        """Named skip counters. A skip looks like a clean run; this is how it
        becomes visible."""

        return {reason: int(self._skips.get(reason, 0)) for reason in SKIP_REASONS}

    def dedup_skips(self) -> int:
        """``trajectory_commit_dedup``: commits the decision table no-oped.

        A re-commit of an already-committed frontier is the common case in a
        replay, and before the decision table existed it cost a G-wide arena,
        a full D2H and a rollback each time. One counter makes "this run
        deduped N commits" a number instead of a guess.
        """

        return sum(int(self._skips.get(reason, 0)) for reason in DEDUP_SKIP_REASONS)

    def refused_skips(self) -> int:
        """Commits the decision table refused by name (never a traceback)."""

        return sum(
            int(self._skips.get(reason, 0)) for reason in REFUSAL_SKIP_REASONS
        )

    def reserved_sequence_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._reserved))

    def pending_sequence_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._pending))

    def _skip(self, reason: str, message: str, *args) -> None:
        if reason not in SKIP_REASONS:
            raise SnapshotArenaCorrupt(
                f"unknown trajectory commit skip reason {reason!r}; known "
                "reasons are " + ", ".join(SKIP_REASONS)
            )
        self._skips[reason] = self._skips.get(reason, 0) + 1
        if reason in DEDUP_SKIP_REASONS:
            # The ONE skip that is not a loss: the frontier is committed, this
            # commit simply had nothing to add. At WARNING a replay of a
            # committed batch would log one alarming line per sequence for a
            # mechanism working exactly as designed.
            self._logger.info(message, *args)
            return
        # WARNING, not INFO: every other one of these is a frontier the
        # operator asked for and did not get, and it is indistinguishable from
        # a clean run in the rest of the log.
        self._logger.warning(message, *args)

    def arena_for(self, storage_handle: int) -> SnapshotArena | None:
        return self._arenas_by_handle.get(int(storage_handle))

    def reverse_index(self) -> dict[tuple[int, int], frozenset[str]]:
        """(group_id, page_id) -> session keys, for tests and invariants."""

        return {
            key: frozenset(values)
            for key, values in self._page_sessions.items()
        }

    # -- the boundary identity ---------------------------------------------

    def boundary_is_aligned(
        self, *, prompt_token_count: int, commit_tokens: int
    ) -> bool:
        """Does the live KDA slot hold exactly the state the boundary claims?

        THE Slice 1c gate. The D2H reads the LIVE slot, which at the commit
        boundary holds the state after every token the prefill just ran --
        ``prompt_token_count`` of them. The record, meanwhile, is stamped with
        the page-aligned ``commit_tokens``. The two are the same state ONLY
        when they are the same number: a snapshot taken after more tokens than
        its boundary claims is AHEAD of its own restore point, and a restore
        would re-apply the tail tokens onto state that already contains them.
        That is silent wrong state, so a mismatch is refused rather than
        stored. (Capturing mid-prefill at the aligned boundary is the future
        lift; it is not this slice.)
        """

        return int(prompt_token_count) == int(commit_tokens)

    def plan_arena_pages(self, *, prefix_page_count: int) -> int:
        """Host pages one snapshot arena needs: U x one unit's pages."""

        return self._unit_layout.arena_page_count(
            host_page_bytes_all_layers=self._host_page_bytes_all_layers,
            prefix_page_count=int(prefix_page_count),
            unit_count=self._unit_count,
        )

    # -- the install decision table ----------------------------------------

    def decide_install(
        self,
        *,
        namespace_digest: Sequence[int],
        frontier_token_ids: Sequence[int],
        sequence_id: int,
    ) -> FrontierInstallDecision:
        """What this commit does to its session. THE table, one owner.

        Every path that ends in a registry write consults this and nothing
        else: the single-phase commit, the G>1 reservation (where turning a
        commit down costs nothing at all) and the post-barrier finalize. The
        split that the three-phase path used to have -- a boundary-equality
        test in ``commit`` and a bare ``registry.begin`` in the install -- is
        what let a replayed baseline reach ``begin`` with a session key the
        registry already held, after the arena and the D2H had been paid for.

        The table, for a session that may already hold a record:

        * SAME boundary and SAME frontier index key -> ``INSTALL_DEDUP``. The
          record already describes this exact state; there is nothing to store.
        * GREATER boundary whose stored frontier is a PREFIX of these tokens ->
          ``INSTALL_ADVANCE``, the existing path.
        * a sibling sequence of THIS pass already claims the session ->
          ``INSTALL_DEDUP``: two sequences over one baseline are one session,
          and the first to be decided owns it.
        * nothing known about the session -> ``INSTALL_BEGIN``.
        * anything else -- the stored boundary is AHEAD of this one, the stored
          frontier DIVERGES from these tokens, or the identity derived two ways
          disagrees -> ``INSTALL_REFUSE``, named, so the caller gives the arena
          back and logs one line instead of raising through the install.

        Identity is resolved two ways on purpose, because the registry keys two
        ways: ``resolve`` finds a session by its CURRENT frontier tokens, while
        a session's key is derived from the tokens it was BORN at and never
        moves. A re-commit of a baseline whose session has since advanced is a
        ``resolve`` miss AND a session-key hit -- exactly the case the live
        failure walked into.
        """

        tokens = tuple(int(token_id) for token_id in frontier_token_ids)
        boundary = len(tokens)
        resolution = self._registry.resolve(
            namespace_digest=namespace_digest, prompt_token_ids=tokens
        )
        if resolution.hit:
            record = resolution.record
            stored = int(record.frontier_boundary_tokens)
            if stored == boundary:
                # A hit at this boundary means the LCP covers every token of
                # both chains, so the stored frontier IS these tokens and the
                # two index keys are equal by construction.
                return FrontierInstallDecision(
                    action=INSTALL_DEDUP,
                    session_key=record.session_key,
                    boundary_tokens=boundary,
                    skip_reason=SKIP_ALREADY_COMMITTED,
                    detail=(
                        f"session {record.session_key} already holds this exact "
                        f"frontier at boundary={boundary}; nothing to advance"
                    ),
                )
            if stored < boundary:
                return FrontierInstallDecision(
                    action=INSTALL_ADVANCE,
                    session_key=record.session_key,
                    boundary_tokens=boundary,
                    previous_session_key=record.session_key,
                )
            # Unreachable through ``resolve``, which only probes boundaries at
            # or below the prompt length. Named rather than trusted.
            return FrontierInstallDecision(
                action=INSTALL_REFUSE,
                session_key=record.session_key,
                boundary_tokens=boundary,
                skip_reason=SKIP_BOUNDARY_REGRESSION,
                detail=(
                    f"session {record.session_key} resolved at stored "
                    f"boundary={stored} for a {boundary}-token frontier"
                ),
            )

        # A ``resolve`` miss says no committed frontier CONTINUES into these
        # tokens. It does not say the session is unknown: the key is derived
        # from the baseline, and these tokens are a baseline candidate.
        session_key = session_key_for_baseline(
            namespace_digest=namespace_digest, baseline_token_ids=tokens
        )
        existing = self._registry.get(session_key)
        if existing is not None:
            stored = int(existing.frontier_boundary_tokens)
            if stored == boundary:
                index_key = frontier_index_key(
                    namespace_digest=namespace_digest, frontier_token_ids=tokens
                )
                stored_index_key = frontier_index_key(
                    namespace_digest=existing.namespace_digest,
                    frontier_token_ids=existing.frontier_token_ids,
                )
                if index_key == stored_index_key:
                    # Same session, same boundary, same frontier content, yet
                    # ``resolve`` did not find it: the frontier index is out of
                    # step with the record table. The commit is still a no-op,
                    # which is what matters here.
                    return FrontierInstallDecision(
                        action=INSTALL_DEDUP,
                        session_key=session_key,
                        boundary_tokens=boundary,
                        skip_reason=SKIP_ALREADY_COMMITTED,
                        detail=(
                            f"session {session_key} already holds this frontier "
                            f"at boundary={boundary}"
                        ),
                    )
                return FrontierInstallDecision(
                    action=INSTALL_REFUSE,
                    session_key=session_key,
                    boundary_tokens=boundary,
                    skip_reason=SKIP_FRONTIER_DRIFT,
                    detail=(
                        f"session {session_key} holds a different "
                        f"{boundary}-token frontier than the one derived here; "
                        "the namespace digest or the token hashing drifted"
                    ),
                )
            if stored > boundary:
                return FrontierInstallDecision(
                    action=INSTALL_REFUSE,
                    session_key=session_key,
                    boundary_tokens=boundary,
                    skip_reason=SKIP_BOUNDARY_REGRESSION,
                    detail=(
                        f"session {session_key} has already advanced to "
                        f"boundary={stored}, so committing its {boundary}-token "
                        "baseline again would move the frontier backwards"
                    ),
                )
            return FrontierInstallDecision(
                action=INSTALL_REFUSE,
                session_key=session_key,
                boundary_tokens=boundary,
                skip_reason=SKIP_FRONTIER_DIVERGED,
                detail=(
                    f"session {session_key} holds a {stored}-token frontier "
                    f"that is not a prefix of this {boundary}-token one, so "
                    "the two are different trajectories under one key"
                ),
            )

        holder = self._session_claim_holder(
            session_key, sequence_id=int(sequence_id)
        )
        if holder is not None:
            return FrontierInstallDecision(
                action=INSTALL_DEDUP,
                session_key=session_key,
                boundary_tokens=boundary,
                skip_reason=SKIP_SESSION_IN_FLIGHT,
                detail=(
                    f"sequence {holder} of this pass is already committing "
                    f"session {session_key} at boundary={boundary}; one "
                    "baseline is one session"
                ),
            )
        return FrontierInstallDecision(
            action=INSTALL_BEGIN,
            session_key=session_key,
            boundary_tokens=boundary,
        )

    def _session_claim_holder(
        self, session_key: str, *, sequence_id: int
    ) -> int | None:
        """Which OTHER sequence of this pass is committing that session."""

        for other_id, decision in sorted(self._decisions.items()):
            if int(other_id) == int(sequence_id):
                continue
            if decision.installs and decision.session_key == str(session_key):
                return int(other_id)
        return None

    def _decide_for_pass(
        self,
        *,
        namespace_digest: Sequence[int],
        frontier_token_ids: Sequence[int],
        sequence_id: int,
    ) -> FrontierInstallDecision:
        """``decide_install`` plus the pass bookkeeping a skip needs.

        The G>1 path asks the same question up to three times for one sequence
        (reserve, commit boundary, finalize), so the named skip is logged and
        counted only when the answer CHANGES -- otherwise one deduped commit
        would read as three in the counters.
        """

        key = int(sequence_id)
        decision = self.decide_install(
            namespace_digest=namespace_digest,
            frontier_token_ids=frontier_token_ids,
            sequence_id=key,
        )
        previous = self._decisions.get(key)
        if self._group_size > 1:
            self._decisions[key] = decision
        if not decision.installs and (
            previous is None or previous.skip_reason != decision.skip_reason
        ):
            self._skip(
                decision.skip_reason,
                "[%s] rank=%s seq=%s NO frontier installed (%s): %s",
                PREFIX,
                self._rank,
                key,
                decision.skip_reason,
                decision.detail,
            )
        return decision

    # -- G>1 arena reservation ---------------------------------------------

    def reserve_arena(
        self,
        *,
        sequence_id: int,
        prefix_page_count: int,
        namespace_digest: Sequence[int],
        frontier_token_ids: Sequence[int],
    ) -> SnapshotArena | None:
        """Pre-allocate the U-unit arena for a sequence. Leader-only.

        PHASE 1 of the G>1 transaction, run in prefill config so the arena's
        page ids can ride the host-KV mirror that already runs there -- which
        is what lets every rank of the group find its own window with no new
        collective. The pages leave the free pool here, so the R1 invariant
        holds exactly as before: the boundary planner cannot double-promise
        bytes a snapshot is already holding.

        ``None`` means no arena, so no rank writes its units and the
        sequence's frontier is simply not committed this pass. Two reasons, both named and
        counted: pool pressure, the one recoverable allocation outcome, and a
        decision table that says there is nothing to install. Every arena handed
        out here is either consumed by a ``commit`` or rolled back by
        ``finalize`` -- never leaked.

        THIS is the earliest sound point for the install decision, which is why
        the reservation needs the frontier identity: the session key and the
        boundary are already known here, a full prefill config BEFORE the D2H
        and the unit writes, and the registry cannot install a record between
        here and the barrier. A dedupe therefore costs no Host pages, no device
        copy and no page-table write at all.
        """

        if not self._owns_registry:
            raise SnapshotArenaCorrupt(
                f"rank {self._rank} does not own its group's frontier "
                "registry, so it must not allocate a snapshot arena; it adopts "
                "the leader's arena instead"
            )
        key = int(sequence_id)
        if key in self._reserved:
            raise SnapshotArenaCorrupt(
                f"sequence {key} already has a reserved snapshot arena; a "
                "second reservation would leak the first one's Host pages"
            )
        decision = self._decide_for_pass(
            namespace_digest=namespace_digest,
            frontier_token_ids=frontier_token_ids,
            sequence_id=key,
        )
        if not decision.installs:
            return None
        arena_pages = self.plan_arena_pages(prefix_page_count=prefix_page_count)
        try:
            arena = self._arena_allocator.allocate(
                page_count=arena_pages, unit_count=self._unit_count
            )
        except SnapshotArenaUnavailable as exc:
            self._skip(
                SKIP_ARENA_UNAVAILABLE,
                "[%s] rank=%s seq=%s SKIPPED frontier commit: no Host KV "
                "pages for a %s-page (%s x %s) snapshot arena (%s); trajectory "
                "reuse degrades to recompute",
                PREFIX,
                self._rank,
                key,
                arena_pages,
                self._unit_count,
                arena_pages // self._unit_count,
                exc,
            )
            # The claim goes with the arena: this sequence will not commit the
            # session this pass, so a sibling over the same baseline must be
            # free to try rather than dedupe against a commit that never comes.
            self._decisions.pop(key, None)
            return None
        self._reserved[key] = arena
        return arena

    def rollback_reservation(self, *, sequence_id: int) -> bool:
        """Give one reserved-but-unused arena's pages back, out of band.

        ``finalize`` is the normal path. This exists for the teardown seam: a
        pass that dies between the reservation and the barrier never reaches
        finalize, and its arena would otherwise keep Host pages with no record
        naming them AND block the next reservation for that sequence. Returns
        whether there was anything to give back.
        """

        arena = self._reserved.pop(int(sequence_id), None)
        # The sequence is giving up its reservation, so it gives up its claim on
        # the session too: a sibling over the same baseline may still commit it.
        self._decisions.pop(int(sequence_id), None)
        if arena is None:
            return False
        if not self._owns_registry:
            # A follower never owned those pages; dropping the object is all
            # it may do.
            return True
        self._arena_allocator.rollback(arena)
        self._logger.info(
            "[%s] rank=%s seq=%s gave back an unused snapshot arena "
            "(pseudo_sid=%s) outside the finalize step",
            PREFIX,
            self._rank,
            int(sequence_id),
            arena.pseudo_sid,
        )
        return True

    def adopt_arena(self, *, sequence_id: int, arena: SnapshotArena) -> None:
        """Take the leader's arena for a sequence this rank only writes into.

        The follower side of the mirror: the arena object is rebuilt from the
        page ids the leader published, and this rank will write exactly its own
        window into it. It never allocates, retains or releases those pages --
        the leader owns their lifetime.
        """

        if self._owns_registry:
            raise SnapshotArenaCorrupt(
                f"rank {self._rank} owns its group's frontier registry, so it "
                "allocates its arenas rather than adopting one"
            )
        if int(arena.unit_count) != self._unit_count:
            raise SnapshotArenaCorrupt(
                f"the mirrored arena holds {arena.unit_count} unit "
                f"window(s) but this rank's record unit count is "
                f"{self._unit_count}"
            )
        self._reserved[int(sequence_id)] = arena

    # -- the commit step ----------------------------------------------------

    def commit(
        self,
        *,
        namespace_digest: Sequence[int],
        frontier_token_ids: Sequence[int],
        page_ids_by_group: Mapping[int, Sequence[int]],
        owning_group_id: int,
        sequence_id: int,
        prompt_token_count: int,
    ) -> TrajectoryCommitOutcome | None:
        """Snapshot this rank's KDA state and install/advance the frontier.

        Returns ``None`` when the step is deliberately skipped, by name: the
        prompt does not end on the committed boundary, the frontier is already
        committed at this exact boundary, or the Host pool could not supply
        arena pages. Every other failure is raised by name.

        At G==1 the record is installed here. At G>1 only THIS rank's unit
        windows are written and the record is left pending for ``finalize``,
        which runs after the all-ranks barrier -- by then every rank of the
        group has written its own windows, so the record binds a complete
        snapshot.
        """

        tokens = tuple(int(token_id) for token_id in frontier_token_ids)
        if not self.boundary_is_aligned(
            prompt_token_count=prompt_token_count, commit_tokens=len(tokens)
        ):
            self._skip(
                SKIP_BOUNDARY_MISALIGNED,
                "[%s] rank=%s seq=%s SKIPPED frontier commit: the prefill ran "
                "%s token(s) but the page-aligned boundary is %s, so the live "
                "KDA slot is AHEAD of the boundary a record would claim; "
                "committing it would let a restore re-apply %s token(s)",
                PREFIX,
                self._rank,
                int(sequence_id),
                int(prompt_token_count),
                len(tokens),
                int(prompt_token_count) - len(tokens),
            )
            return None
        if not self._owns_registry:
            raise SnapshotArenaCorrupt(
                f"rank {self._rank} does not own its group's frontier "
                "registry; it writes its units with write_units and installs "
                "nothing"
            )
        # 1. The decision table, BEFORE the D2H: a commit with nothing to
        #    install must not pay for a device copy it will throw away.
        decision = self._decide_for_pass(
            namespace_digest=namespace_digest,
            frontier_token_ids=tokens,
            sequence_id=int(sequence_id),
        )
        if not decision.installs:
            return None

        # 2. At G>1 the arena was reserved in prefill config. No arena means no
        #    frontier for this sequence this pass, and that is known BEFORE the
        #    copy, so a missing reservation costs no D2H either.
        reserved_arena = None
        if self._group_size > 1:
            reserved_arena = self._reserved.pop(int(sequence_id), None)
            if reserved_arena is None:
                self._skip(
                    SKIP_ARENA_MISSING,
                    "[%s] rank=%s seq=%s SKIPPED frontier commit at "
                    "boundary=%s: no snapshot arena was reserved for it this "
                    "pass",
                    PREFIX,
                    self._rank,
                    int(sequence_id),
                    len(tokens),
                )
                # Nothing will be committed for this sequence, so it must not
                # keep a sibling from committing the same session.
                self._decisions.pop(int(sequence_id), None)
                return None

        # 3. D2H copy of THIS rank's slot shard, in the fixed profile order,
        #    then the record-layout split: the rank's blob becomes its own
        #    units' blobs, one per unit window it owns.
        chunks = self._snapshot_reader.read_slot(int(sequence_id))
        self._validate_chunks(chunks)
        unit_chunks = split_chunks_into_units(
            chunks,
            profile=self._rank_layout.profile,
            unit_count=len(self._unit_indices),
        )

        if self._group_size > 1:
            return self._commit_units(
                namespace_digest=namespace_digest,
                tokens=tokens,
                page_ids_by_group=page_ids_by_group,
                owning_group_id=int(owning_group_id),
                sequence_id=int(sequence_id),
                decision=decision,
                arena=reserved_arena,
                unit_chunks=unit_chunks,
                chunks=chunks,
            )

        # 2. Pure DP: one rank owns the whole arena, so allocate, write and
        #    retain it in one step. Pool pressure is the one recoverable
        #    outcome: skip the frontier commit, never block the retention
        #    transaction that already completed above us.
        prefix_pages = sum(len(pages) for pages in page_ids_by_group.values())
        arena_pages = self.plan_arena_pages(prefix_page_count=prefix_pages)
        try:
            arena = self._arena_allocator.store(
                page_count=arena_pages, unit_chunks=unit_chunks
            )
        except SnapshotArenaUnavailable as exc:
            self._skip(
                SKIP_ARENA_UNAVAILABLE,
                "[%s] rank=%s seq=%s SKIPPED frontier commit at boundary=%s: "
                "no Host KV pages for a %s-page snapshot arena (%s); "
                "trajectory reuse degrades to recompute",
                PREFIX,
                self._rank,
                int(sequence_id),
                len(tokens),
                arena_pages,
                exc,
            )
            return None

        handle = self._allocate_storage_handle()
        arena = replace(arena, storage_handle=handle)
        self._arenas_by_handle[handle] = arena
        snapshot = KDASnapshotDescriptor(
            storage_handle=handle,
            owning_group_id=int(owning_group_id),
            profile=self._unit_layout.profile,
            boundary_tokens=len(tokens),
            unit_count=self._unit_count,
        )

        # 3. Install. ``advance`` references the new record BEFORE releasing the
        #    old one, so the old snapshot pages are freed only after the swap.
        #    A failure anywhere in here leaves the old record and its pages
        #    intact; the NEW arena is the only thing rolled back.
        try:
            outcome = self._install(
                decision=decision,
                namespace_digest=namespace_digest,
                tokens=tokens,
                page_ids_by_group=page_ids_by_group,
                snapshot=snapshot,
                arena=arena,
                sequence_id=int(sequence_id),
            )
        except Exception:
            self._arenas_by_handle.pop(handle, None)
            self._arena_allocator.release(arena)
            raise
        return outcome

    def _commit_units(
        self,
        *,
        namespace_digest: Sequence[int],
        tokens: tuple[int, ...],
        page_ids_by_group: Mapping[int, Sequence[int]],
        owning_group_id: int,
        sequence_id: int,
        decision: FrontierInstallDecision,
        arena: SnapshotArena,
        unit_chunks: Sequence[Sequence[object]],
        chunks: Sequence[object],
    ) -> TrajectoryCommitOutcome:
        """G>1: write this rank's unit windows and leave the record pending.

        The arena is the one ``commit`` took out of this pass's reservations,
        and the decision is the table's answer for this sequence; both are
        settled before the D2H, so everything here is the write itself.
        """

        written = self._write_rank_units(arena, unit_chunks)
        arena = replace(arena, payload_bytes=written)
        handle = self._allocate_storage_handle()
        arena = replace(arena, storage_handle=handle)
        snapshot = KDASnapshotDescriptor(
            storage_handle=handle,
            owning_group_id=int(owning_group_id),
            profile=self._unit_layout.profile,
            boundary_tokens=len(tokens),
            unit_count=self._unit_count,
        )
        self._pending[int(sequence_id)] = _PendingFrontier(
            sequence_id=int(sequence_id),
            namespace_digest=tuple(int(value) for value in namespace_digest),
            frontier_token_ids=tokens,
            page_ids_by_group={
                int(group_id): tuple(int(page) for page in pages)
                for group_id, pages in page_ids_by_group.items()
            },
            snapshot=snapshot,
            arena=arena,
        )
        self._logger.info(
            "[%s] rank=%s seq=%s units=%s/%s written boundary=%s "
            "arena_pages=%s unit_pages=%s bytes=%s digest=%s; record pending "
            "until the all-ranks barrier",
            PREFIX,
            self._rank,
            int(sequence_id),
            list(self._unit_indices),
            self._unit_count,
            len(tokens),
            arena.pages_per_group,
            arena.pages_per_unit,
            written,
            # The digest is over the rank's own slot chunks, the same bytes
            # the restore-side slot digest reads back, so the two stay
            # comparable whatever the unit split is.
            snapshot_chunks_digest(chunks),
        )
        return TrajectoryCommitOutcome(
            session_key="",
            record=None,
            arena=arena,
            # Provisional, like the record itself: the install the barrier
            # eventually runs re-decides against the registry as it stands then.
            advanced=decision.action == INSTALL_ADVANCE,
            previous_release=None,
            installed=False,
            group_rank=self._group_rank,
            rank_bytes=int(written),
        )

    def _write_rank_units(
        self, arena: SnapshotArena, unit_chunks: Sequence[Sequence[object]]
    ) -> int:
        """Write this rank's unit blobs into their own windows; total bytes.

        ONE write loop for the leader and the followers, over the unit span
        ``rank_unit_window`` gave this rank at construction, so the two sides
        cannot place a unit differently.
        """

        if len(unit_chunks) != len(self._unit_indices):
            raise TrajectorySnapshotShapeMismatch(
                f"rank {self._rank} owns {len(self._unit_indices)} record "
                f"unit(s) but the split produced {len(unit_chunks)} blob(s)"
            )
        written = 0
        for unit_index, chunks in zip(self._unit_indices, unit_chunks):
            written += self._arena_allocator.write_unit(
                arena, unit_index=unit_index, chunks=chunks
            )
        return written

    def write_units(
        self,
        *,
        sequence_id: int,
        frontier_token_ids: Sequence[int],
        prompt_token_count: int,
    ) -> int | None:
        """Write this rank's units into the leader's arena. Follower-only.

        No registry write, no allocator mutation, no record: the leader owns
        what a frontier IS and this rank owns only its own head shard of the
        state. The hit/miss and commit/skip decisions are therefore the
        leader's, carried to this rank as the presence of an adopted arena --
        so the ranks of a group cannot disagree about which sequences have a
        committed frontier.
        """

        if self._owns_registry:
            raise SnapshotArenaCorrupt(
                f"rank {self._rank} owns its group's frontier registry; it "
                "commits records with commit, not write_units"
            )
        tokens = tuple(int(token_id) for token_id in frontier_token_ids)
        if not self.boundary_is_aligned(
            prompt_token_count=prompt_token_count, commit_tokens=len(tokens)
        ):
            self._skip(
                SKIP_BOUNDARY_MISALIGNED,
                "[%s] rank=%s seq=%s SKIPPED unit write: the prefill ran %s "
                "token(s) but the boundary is %s",
                PREFIX,
                self._rank,
                int(sequence_id),
                int(prompt_token_count),
                len(tokens),
            )
            return None
        arena = self._reserved.pop(int(sequence_id), None)
        if arena is None:
            self._skip(
                SKIP_ARENA_MISSING,
                "[%s] rank=%s seq=%s SKIPPED unit write: its serve-group "
                "leader reserved no snapshot arena this pass",
                PREFIX,
                self._rank,
                int(sequence_id),
            )
            return None
        chunks = self._read_chunks(int(sequence_id))
        unit_chunks = split_chunks_into_units(
            chunks,
            profile=self._rank_layout.profile,
            unit_count=len(self._unit_indices),
        )
        written = self._write_rank_units(arena, unit_chunks)
        self._logger.info(
            "[%s] rank=%s seq=%s units=%s/%s written boundary=%s bytes=%s "
            "digest=%s into the leader's arena (pseudo_sid=%s)",
            PREFIX,
            self._rank,
            int(sequence_id),
            list(self._unit_indices),
            self._unit_count,
            len(tokens),
            written,
            snapshot_chunks_digest(chunks),
            arena.pseudo_sid,
        )
        return int(written)

    def _read_chunks(self, sequence_id: int) -> tuple[object, ...]:
        chunks = self._snapshot_reader.read_slot(int(sequence_id))
        self._validate_chunks(chunks)
        return chunks

    # -- the post-barrier finalize -----------------------------------------

    def finalize(self) -> TrajectoryFinalizeOutcome:
        """Install every pending record; give back every unused arena.

        Runs after the all-ranks barrier, so every rank of every owning group
        has already written its own unit windows: a record installed here binds
        a COMPLETE snapshot. Before that barrier no record exists, so a crash,
        a rejected wave or any skip leaves the previously committed frontier
        exactly as it was.

        Atomic per sequence: ``retain`` makes one arena's pages prefix-resident
        and the record is installed immediately after. A failure in either
        gives that arena's pages back and leaves the old record installed,
        referenced and unreleased; the other sequences are unaffected.

        The install decision is re-taken HERE, per sequence, against the
        registry as it stands after the barrier -- never cached from the commit
        boundary. Installs in this very loop change the answer: two sequences
        over one baseline are one session, so the first installs and the second
        is told, by name, that there is nothing left to do.
        """

        if not self._owns_registry:
            # A follower installs nothing and owns no arena pages: dropping its
            # adopted arena objects is the whole of its finalize.
            self._reserved.clear()
            self._pending.clear()
            self._decisions.clear()
            return TrajectoryFinalizeOutcome(
                installed=(), rolled_back_sequence_ids=(), failed_sequence_ids=()
            )
        installed: list[TrajectoryCommitOutcome] = []
        failed: list[int] = []
        rolled_back: list[int] = []
        deduped: list[int] = []
        for sequence_id in sorted(self._pending):
            pending = self._pending.pop(sequence_id)
            arena = pending.arena
            decision = self._decide_for_pass(
                namespace_digest=pending.namespace_digest,
                frontier_token_ids=pending.frontier_token_ids,
                sequence_id=int(sequence_id),
            )
            if not decision.installs:
                # A decision, not a failure: the written bytes are simply not
                # needed, so the arena goes back through the same rollback path
                # a never-committed reservation takes -- before ``retain``, so
                # the pages were never made prefix-resident in the first place.
                # ``_decide_for_pass`` already named and counted it.
                self._give_back_reservation(arena, sequence_id=int(sequence_id))
                rolled_back.append(int(sequence_id))
                deduped.append(int(sequence_id))
                continue
            try:
                self._arena_allocator.retain(arena)
            except Exception as exc:  # noqa: BLE001 - fail-safe by contract
                # ``retain`` hands its own pages back; nothing was installed, so
                # the previously committed frontier is untouched.
                self._log_commit_failure(
                    exc,
                    sequence_id=int(sequence_id),
                    what=(
                        "retaining the snapshot arena failed; its frontier is "
                        "NOT committed and the previous record stands"
                    ),
                )
                failed.append(int(sequence_id))
                continue
            self._arenas_by_handle[int(arena.storage_handle)] = arena
            try:
                installed.append(
                    self._install(
                        decision=decision,
                        namespace_digest=pending.namespace_digest,
                        tokens=pending.frontier_token_ids,
                        page_ids_by_group=pending.page_ids_by_group,
                        snapshot=pending.snapshot,
                        arena=arena,
                        sequence_id=int(sequence_id),
                    )
                )
            except Exception as exc:  # noqa: BLE001 - fail-safe by contract
                self._log_commit_failure(
                    exc,
                    sequence_id=int(sequence_id),
                    what=(
                        "installing the frontier record failed; the arena's "
                        "pages go back and the previous record stands"
                    ),
                )
                self._arenas_by_handle.pop(int(arena.storage_handle), None)
                self._arena_allocator.release(arena)
                failed.append(int(sequence_id))
        for sequence_id in sorted(self._reserved):
            arena = self._reserved.pop(sequence_id)
            self._give_back_reservation(arena, sequence_id=int(sequence_id))
            rolled_back.append(int(sequence_id))
        rolled_back.sort()
        # The pass is over: no sequence holds a claim on a session any more.
        self._decisions.clear()
        if rolled_back:
            self._logger.info(
                "[%s] rank=%s gave back %s unused snapshot arena(s) for "
                "sequence(s) %s",
                PREFIX,
                self._rank,
                len(rolled_back),
                rolled_back,
            )
        return TrajectoryFinalizeOutcome(
            installed=tuple(installed),
            rolled_back_sequence_ids=tuple(rolled_back),
            failed_sequence_ids=tuple(failed),
            deduped_sequence_ids=tuple(deduped),
        )

    def _give_back_reservation(
        self, arena: SnapshotArena, *, sequence_id: int
    ) -> None:
        """Roll one never-retained arena back. Best effort, always named."""

        try:
            self._arena_allocator.rollback(arena)
        except Exception as exc:  # noqa: BLE001 - rollback is best effort
            self._log_commit_failure(
                exc,
                sequence_id=int(sequence_id),
                what=(
                    "could not give back the pages of an unused snapshot "
                    f"arena (pseudo_sid={arena.pseudo_sid})"
                ),
            )

    def _log_commit_failure(self, exc: BaseException, *, sequence_id, what) -> None:
        """ONE line for a named refusal; a stack trace only for a surprise.

        A named error carries its own reason, and at the commit boundary there
        is one per sequence: sixteen stack traces for sixteen sequences hitting
        the same named condition bury the one line that says what happened.
        Anything NOT named by this mechanism is a bug, and a bug keeps its
        traceback.
        """

        if isinstance(exc, (TrajectoryCommitError, TrajectoryFrontierError)):
            self._logger.error(
                "[%s] rank=%s seq=%s %s: %s",
                PREFIX,
                self._rank,
                sequence_id,
                what,
                exc,
            )
            return
        self._logger.exception(
            "[%s] rank=%s seq=%s %s",
            PREFIX,
            self._rank,
            sequence_id,
            what,
        )

    def _install(
        self,
        *,
        decision: FrontierInstallDecision,
        namespace_digest: Sequence[int],
        tokens: tuple[int, ...],
        page_ids_by_group: Mapping[int, Sequence[int]],
        snapshot: KDASnapshotDescriptor,
        arena: SnapshotArena,
        sequence_id: int,
    ) -> TrajectoryCommitOutcome:
        """Begin or advance the session's record and index its prefix pages.

        The decision is an argument, never re-derived here: this is the ONE
        place a record enters the registry, and it acts on the table's answer
        rather than inferring one from whatever it happens to know. A decision
        that does not install cannot reach this method at all.
        """

        if decision.action == INSTALL_BEGIN:
            record = self._registry.begin(
                namespace_digest=namespace_digest,
                frontier_token_ids=tokens,
                page_ids_by_group=page_ids_by_group,
                snapshot=snapshot,
            )
            advance = None
        elif decision.action == INSTALL_ADVANCE:
            advance = self._registry.advance(
                session_key=decision.previous_session_key,
                namespace_digest=namespace_digest,
                frontier_token_ids=tokens,
                page_ids_by_group=page_ids_by_group,
                snapshot=snapshot,
            )
            record = advance.record
        else:
            raise SnapshotArenaCorrupt(
                f"a {decision.action!r} decision for session "
                f"{decision.session_key} must never reach the frontier "
                f"install: {decision.detail}"
            )
        self._index_pages(record)
        self._logger.info(
            "[%s] rank=%s seq=%s session=%s %s boundary=%s prefix_pages=%s "
            "arena_pages=%s units=%s snapshot_bytes=%s",
            PREFIX,
            self._rank,
            int(sequence_id),
            record.session_key,
            "advanced" if advance is not None else "began",
            record.frontier_boundary_tokens,
            record.page_count,
            arena.pages_per_group,
            arena.unit_count,
            arena.payload_bytes,
        )
        return TrajectoryCommitOutcome(
            session_key=record.session_key,
            record=record,
            arena=arena,
            advanced=advance is not None,
            previous_release=(
                advance.previous_release if advance is not None else None
            ),
            installed=True,
            group_rank=self._group_rank,
            rank_bytes=int(arena.payload_bytes),
        )

    # -- the eviction hook --------------------------------------------------

    def on_prefix_pages_released(
        self, released_page_ids_by_group: Mapping[int, Sequence[int]]
    ) -> tuple[FrontierReleaseOutcome, ...]:
        """Retire every frontier whose prefix pages just left the pool.

        A frontier is all-or-nothing: ONE evicted page makes the record a miss
        by construction, so the whole record goes. What leaves with it is the
        snapshot arena and the registry entry -- never the prefix pages, which
        the caller has already released and which the prefix node owns.
        """

        sessions: list[str] = []
        seen: set[str] = set()
        for group_id, page_ids in sorted(released_page_ids_by_group.items()):
            for page_id in page_ids:
                owners = self._page_sessions.get((int(group_id), int(page_id)))
                for session_key in sorted(owners or ()):
                    if session_key not in seen:
                        seen.add(session_key)
                        sessions.append(session_key)
        outcomes: list[FrontierReleaseOutcome] = []
        for session_key in sessions:
            if self._registry.get(session_key) is None:
                # Reachable only after a physical release failed and left the
                # record retryable. Named, never skipped: a stale index entry
                # means a snapshot arena is still holding Host pages.
                raise SnapshotArenaCorrupt(
                    f"the page->session index names session {session_key}, "
                    "which the registry no longer holds; a previous frontier "
                    "release failed and was never retried"
                )
            outcome = self._registry.evict(session_key)
            outcomes.append(outcome)
            self._logger.info(
                "[%s] rank=%s session=%s evicted with its prefix pages: "
                "boundary=%s arena_handle=%s",
                PREFIX,
                self._rank,
                session_key,
                outcome.charge.page_count,
                outcome.released_snapshot_handle,
            )
        return tuple(outcomes)

    # -- internals ----------------------------------------------------------

    def _release_record(self, record: TrajectoryFrontierRecord) -> None:
        """Free the record's SNAPSHOT pages and its reverse-index entries.

        Deliberately asymmetric: ``record.page_ids_by_group`` (the retained
        prefix pages) is never passed to the allocator. Those pages belong to
        the prefix node and are released by the prefix-cache eviction path --
        freeing them here would be a double free.
        """

        handle = int(record.snapshot.storage_handle)
        arena = self._arenas_by_handle.pop(handle, None)
        if arena is None:
            raise SnapshotArenaCorrupt(
                f"frontier record for session {record.session_key} references "
                f"snapshot storage handle {handle}, which has no arena"
            )
        self._arena_allocator.release(arena)
        self._drop_indexed_pages(record.session_key)

    def _allocate_storage_handle(self) -> int:
        # Strictly positive: KDASnapshotDescriptor refuses a zero handle, so a
        # record can never carry an unfilled snapshot.
        self._next_storage_handle += 1
        return self._next_storage_handle

    def _validate_chunks(self, chunks: Sequence[object]) -> None:
        expected = self._rank_layout.chunk_bytes
        if len(chunks) != len(expected):
            raise TrajectorySnapshotShapeMismatch(
                f"a KDA snapshot is {len(expected)} chunks "
                f"({', '.join(SNAPSHOT_CHUNK_NAMES)}), got {len(chunks)}"
            )
        for name, chunk, size in zip(SNAPSHOT_CHUNK_NAMES, chunks, expected):
            actual = int(chunk.numel())
            if actual != int(size):
                raise TrajectorySnapshotShapeMismatch(
                    f"KDA snapshot chunk {name!r} copied {actual} B but the "
                    f"profile says {size} B"
                )

    def _index_pages(self, record: TrajectoryFrontierRecord) -> None:
        keys = {
            (int(group_id), int(page_id))
            for group_id, page_ids in record.page_ids_by_group.items()
            for page_id in page_ids
        }
        for key in keys:
            self._page_sessions.setdefault(key, set()).add(record.session_key)
        self._pages_by_session[record.session_key] = keys

    def _drop_indexed_pages(self, session_key: str) -> None:
        key_name = str(session_key)
        for key in self._pages_by_session.pop(key_name, ()):
            owners = self._page_sessions.get(key)
            if owners is None:
                continue
            owners.discard(key_name)
            if not owners:
                del self._page_sessions[key]
