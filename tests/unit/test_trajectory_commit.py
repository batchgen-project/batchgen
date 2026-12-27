"""Contract tests for the trajectory-frontier commit transaction (M3 1b).

Pure Python, no GPU. Only the two injected boundaries are faked -- the D2H slot
copy and the Host-KV arena allocator -- so the registry, the record, the
snapshot profile and the charge math under test are the real objects.

What these tests are defending:
* the single batch-level guard, including the named refusal of a mistyped flag;
* the arena page count coming from ``FrontierCharge``, not a second formula;
* replace-on-advance ordering (new referenced before old released) and the
  rollback when the transaction fails between the copy and the swap;
* eviction releasing the SNAPSHOT pages plus the registry entry, and never the
  prefix node's own pages;
* the fail-safe skip when the Host pool cannot supply arena pages.
"""

import inspect
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest

from batchgen.prefix_reuse.commit import release_evicted_prefix_pages
from batchgen.prefix_reuse.trajectory_commit import (
    DEBUG_FLAG,
    INSTALL_ADVANCE,
    INSTALL_BEGIN,
    INSTALL_DEDUP,
    INSTALL_REFUSE,
    SKIP_ALREADY_COMMITTED,
    SKIP_BOUNDARY_REGRESSION,
    SKIP_FRONTIER_DIVERGED,
    SKIP_FRONTIER_DRIFT,
    SKIP_SESSION_IN_FLIGHT,
    SNAPSHOT_CHUNK_NAMES,
    FrontierInstallDecision,
    HostKVSnapshotArenaAllocator,
    SnapshotArena,
    SnapshotArenaCorrupt,
    SnapshotArenaUnavailable,
    SnapshotLayout,
    TrajectoryCommitFlagInvalid,
    TrajectoryFrontierCommitter,
    TrajectorySnapshotShapeMismatch,
    TrajectoryStateUnavailable,
    parse_trajectory_commit_flag,
    profile_from_kda_state_config,
    trajectory_commit_enabled,
)
from batchgen.prefix_reuse.trajectory_frontier import (
    FrontierCharge,
    FrontierRecordInvalid,
    FrontierReleaseFailed,
    KDASnapshotDescriptor,
    KDASnapshotProfile,
    KDASnapshotProfileInvalid,
    session_key_for_baseline,
)


PAGE_TOKENS = 4
# One Host page across all layers; the real value is
# PrefixCacheRuntimeConfig.host_page_bytes_all_layers.
HOST_PAGE_BYTES = 2048
NAMESPACE = (11, 22, 33, 44)


def _profile() -> KDASnapshotProfile:
    """A small but structurally real profile: 3 arena pages at 2 KiB/page."""

    return KDASnapshotProfile(
        num_kda_layers=2,
        num_heads=2,
        head_dim=16,
        conv_dim=32,
        conv_width=4,
        recurrent_element_bytes=4,
        conv_element_bytes=2,
    )


class _Chunk:
    """A copied slot slice, reduced to the one thing the commit checks."""

    def __init__(self, nbytes: int):
        self._nbytes = int(nbytes)

    def numel(self) -> int:
        return self._nbytes


class _SnapshotReader:
    """The D2H boundary: hands back chunks in the fixed profile order."""

    def __init__(self, profile, *, fail=None, chunk_bytes=None):
        self.profile = profile
        self.calls = []
        self._fail = fail
        self._chunk_bytes = chunk_bytes

    def read_slot(self, sequence_id):
        self.calls.append(int(sequence_id))
        if self._fail is not None:
            raise self._fail
        sizes = self._chunk_bytes or SnapshotLayout(
            profile=self.profile
        ).chunk_bytes
        return tuple(_Chunk(size) for size in sizes)


class _ArenaAllocator:
    """The allocator boundary: hands out page ids, records every release."""

    def __init__(self, *, first_page=900, fail_times=0, pages_per_group=None):
        self.stores = []
        self.releases = []
        # The G>1 phases, recorded separately so a test can assert that a
        # follower never allocated and that an arena was retained exactly once.
        self.allocations = []
        self.unit_writes = []
        self.retains = []
        self.rollbacks = []
        self._next_page = int(first_page)
        self._next_sid = -1
        self._fail_times = int(fail_times)
        self._groups = pages_per_group or (0,)
        self.unit_write_error = None

    @staticmethod
    def identity(arena):
        """Arena identity that survives the caller stamping its handle."""

        return (
            int(arena.pseudo_sid),
            tuple(
                (int(group_id), tuple(int(page) for page in pages))
                for group_id, pages in sorted(arena.page_ids_by_group.items())
            ),
        )

    def store(self, *, page_count, unit_chunks):
        if self._fail_times > 0:
            self._fail_times -= 1
            raise SnapshotArenaUnavailable("pool is out of Host pages")
        pages_by_group = {}
        for group_id in self._groups:
            pages = tuple(
                self._next_page + offset for offset in range(int(page_count))
            )
            self._next_page += int(page_count)
            pages_by_group[int(group_id)] = pages
        sid = self._next_sid
        self._next_sid -= 1
        arena = SnapshotArena(
            storage_handle=0,
            pseudo_sid=sid,
            page_ids_by_group=pages_by_group,
            pages_per_group=int(page_count),
            capacity_bytes=int(page_count) * HOST_PAGE_BYTES,
            payload_bytes=sum(
                int(chunk.numel())
                for chunks in unit_chunks
                for chunk in chunks
            ),
            unit_count=len(unit_chunks),
        )
        self.stores.append(self.identity(arena))
        return arena

    # -- the G>1 phases ----------------------------------------------------

    def allocate(self, *, page_count, unit_count=1):
        if self._fail_times > 0:
            self._fail_times -= 1
            raise SnapshotArenaUnavailable("pool is out of Host pages")
        pages_by_group = {}
        for group_id in self._groups:
            pages = tuple(
                self._next_page + offset for offset in range(int(page_count))
            )
            self._next_page += int(page_count)
            pages_by_group[int(group_id)] = pages
        sid = self._next_sid
        self._next_sid -= 1
        arena = SnapshotArena(
            storage_handle=0,
            pseudo_sid=sid,
            page_ids_by_group=pages_by_group,
            pages_per_group=int(page_count),
            capacity_bytes=int(page_count) * HOST_PAGE_BYTES,
            payload_bytes=0,
            unit_count=int(unit_count),
        )
        self.allocations.append(self.identity(arena))
        return arena

    def write_unit(self, arena, *, unit_index, chunks):
        if self.unit_write_error is not None:
            raise self.unit_write_error
        window = arena.unit_window(int(unit_index))
        payload = sum(int(chunk.numel()) for chunk in chunks)
        self.unit_writes.append(
            (
                int(arena.pseudo_sid),
                int(unit_index),
                tuple(
                    (int(group_id), tuple(pages))
                    for group_id, pages in sorted(window.items())
                ),
                payload,
            )
        )
        return payload

    def retain(self, arena):
        self.retains.append(self.identity(arena))
        return arena

    def rollback(self, arena):
        self.rollbacks.append(int(arena.pseudo_sid))

    def release(self, arena):
        self.releases.append(self.identity(arena))
        return {
            int(group_id): len(pages)
            for group_id, pages in arena.page_ids_by_group.items()
        }

    # -- assertions helpers ------------------------------------------------

    def released_page_ids(self):
        ids = set()
        for _pseudo_sid, groups in self.releases:
            for _group_id, pages in groups:
                ids.update(int(page) for page in pages)
        return ids


def _committer(**kwargs):
    profile = kwargs.pop("profile", None) or _profile()
    reader = kwargs.pop("reader", None) or _SnapshotReader(profile)
    allocator = kwargs.pop("allocator", None) or _ArenaAllocator()
    committer = TrajectoryFrontierCommitter(
        rank=0,
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        arena_allocator=allocator,
        snapshot_reader=reader,
        **kwargs,
    )
    return committer, allocator, reader


def _commit(
    committer,
    *,
    tokens,
    pages,
    sequence_id=7,
    group_id=0,
    prompt_token_count=None,
):
    """Commit a frontier. ``prompt_token_count`` defaults to the ALIGNED case
    (the prefill ran exactly the committed boundary), which is the only case
    Slice 1c stores a snapshot for."""

    return committer.commit(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tokens,
        page_ids_by_group=pages,
        owning_group_id=group_id,
        sequence_id=sequence_id,
        prompt_token_count=(
            len(tokens) if prompt_token_count is None else prompt_token_count
        ),
    )


# ---------------------------------------------------------------------------
# The guard
# ---------------------------------------------------------------------------


def test_absent_flag_is_off_and_touches_nothing():
    assert trajectory_commit_enabled(None) is False
    assert trajectory_commit_enabled({}) is False
    assert trajectory_commit_enabled({"other_flag": "on"}) is False


def test_flag_accepts_only_on_and_off():
    assert parse_trajectory_commit_flag("on") is True
    assert parse_trajectory_commit_flag(" ON ") is True
    assert parse_trajectory_commit_flag("off") is False
    assert parse_trajectory_commit_flag("Off") is False
    assert parse_trajectory_commit_flag(None) is False
    assert trajectory_commit_enabled({DEBUG_FLAG: "on"}) is True
    assert trajectory_commit_enabled({DEBUG_FLAG: "off"}) is False


@pytest.mark.parametrize(
    "value", [True, False, 1, 0, "1", "0", "true", "yes", "enabled", "", "no"]
)
def test_mistyped_flag_is_refused_by_name(value):
    with pytest.raises(TrajectoryCommitFlagInvalid) as excinfo:
        parse_trajectory_commit_flag(value)
    assert DEBUG_FLAG in str(excinfo.value)
    assert '"on"' in str(excinfo.value)


def test_mistyped_flag_is_refused_through_the_guard():
    with pytest.raises(TrajectoryCommitFlagInvalid):
        trajectory_commit_enabled({DEBUG_FLAG: "1"})


def test_flag_off_leaves_the_registry_empty():
    committer, allocator, reader = _committer()
    enabled = trajectory_commit_enabled({DEBUG_FLAG: "off"})
    if enabled:  # pragma: no cover - the guard under test says it is off
        _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert enabled is False
    assert len(committer.registry) == 0
    assert committer.reverse_index() == {}
    assert allocator.stores == []
    assert reader.calls == []


def test_commit_cannot_touch_host_owned_pages():
    """R1: ``host_owned_pages`` is never moved by a snapshot.

    Structural, not incidental: the commit step is handed tokens, page ids, a
    group id and a sequence id -- never a sequence object -- so the release
    promise is not reachable from here and the 11222 retention deduction stays
    the only move at that boundary.
    """

    parameters = inspect.signature(TrajectoryFrontierCommitter.commit).parameters
    assert set(parameters) == {
        "self",
        "namespace_digest",
        "frontier_token_ids",
        "page_ids_by_group",
        "owning_group_id",
        "sequence_id",
        # Slice 1c: a token COUNT, not a sequence -- the boundary identity the
        # snapshot has to satisfy, with no path to the release promise.
        "prompt_token_count",
    }


# ---------------------------------------------------------------------------
# Arena geometry
# ---------------------------------------------------------------------------


def test_layout_chunk_sizes_and_offsets_follow_the_profile():
    profile = _profile()
    layout = SnapshotLayout(profile=profile)
    per_pool = profile.conv_bytes // profile.num_conv_pools
    assert layout.chunk_bytes == (profile.recurrent_bytes,) + (per_pool,) * 3
    assert len(SNAPSHOT_CHUNK_NAMES) == len(layout.chunk_bytes)
    assert layout.chunk_offsets == (
        0,
        profile.recurrent_bytes,
        profile.recurrent_bytes + per_pool,
        profile.recurrent_bytes + 2 * per_pool,
    )
    assert layout.total_bytes == profile.total_bytes
    assert sum(layout.chunk_bytes) == profile.total_bytes


def test_arena_page_count_comes_from_the_frontier_charge():
    layout = SnapshotLayout(profile=_profile())
    for prefix_pages in (1, 2, 17):
        expected = FrontierCharge(
            page_count=prefix_pages,
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            snapshot_bytes=layout.total_bytes,
        ).snapshot_host_pages
        assert (
            layout.arena_page_count(
                host_page_bytes_all_layers=HOST_PAGE_BYTES,
                prefix_page_count=prefix_pages,
            )
            == expected
        )


def test_arena_page_count_rounds_up_and_ignores_prefix_pages():
    layout = SnapshotLayout(profile=_profile())
    counts = {
        layout.arena_page_count(
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            prefix_page_count=prefix_pages,
        )
        for prefix_pages in (1, 5, 40)
    }
    assert counts == {-(-layout.total_bytes // HOST_PAGE_BYTES)}
    assert layout.total_bytes > 2 * HOST_PAGE_BYTES  # a multi-page snapshot


def test_arena_requires_a_negative_pseudo_sid():
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        SnapshotArena(
            storage_handle=1,
            pseudo_sid=5,
            page_ids_by_group={0: (1,)},
            pages_per_group=1,
            capacity_bytes=HOST_PAGE_BYTES,
            payload_bytes=8,
        )
    assert "NEGATIVE" in str(excinfo.value)


def test_arena_refuses_a_payload_larger_than_its_pages():
    with pytest.raises(SnapshotArenaCorrupt):
        SnapshotArena(
            storage_handle=1,
            pseudo_sid=-5,
            page_ids_by_group={0: (1,)},
            pages_per_group=1,
            capacity_bytes=HOST_PAGE_BYTES,
            payload_bytes=HOST_PAGE_BYTES + 1,
        )


def test_profile_from_state_pool_config_matches_the_live_tensors():
    config = SimpleNamespace(
        num_kda_layers=2,
        num_heads=2,
        head_dim=16,
        conv_width=4,
        recurrent_dtype="torch.float32",
        conv_dtype="torch.bfloat16",
        resolved_conv_dim=lambda: 32,
    )
    assert profile_from_kda_state_config(config) == _profile()


def test_profile_from_state_pool_config_refuses_missing_geometry():
    with pytest.raises(TrajectoryStateUnavailable):
        profile_from_kda_state_config(SimpleNamespace(num_kda_layers=2))


# ---------------------------------------------------------------------------
# The commit transaction
# ---------------------------------------------------------------------------


def test_first_commit_begins_the_session_and_records_its_arena():
    committer, allocator, reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})

    assert outcome is not None
    assert outcome.advanced is False
    assert outcome.previous_release is None
    assert outcome.session_key == session_key_for_baseline(
        namespace_digest=NAMESPACE, baseline_token_ids=list(range(8))
    )
    assert len(committer.registry) == 1
    committer.registry.check_invariants()
    assert reader.calls == [7]

    arena = committer.arena_for(outcome.record.snapshot.storage_handle)
    assert arena is outcome.arena
    assert arena.pages_per_group == 3  # ceil(5248 / 2048)
    assert arena.payload_bytes == committer.unit_layout.total_bytes
    assert set(arena.page_ids_by_group[0]).isdisjoint({1, 2})
    assert allocator.releases == []


def test_commit_records_every_prefix_page_in_the_reverse_index():
    committer, _allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert committer.reverse_index() == {
        (0, 1): frozenset({outcome.session_key}),
        (0, 2): frozenset({outcome.session_key}),
    }


def test_commit_at_an_already_committed_boundary_is_a_no_op():
    committer, allocator, reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    again = _commit(committer, tokens=range(8), pages={0: [1, 2]})

    assert again is None
    assert len(allocator.stores) == 1
    assert allocator.releases == []
    assert reader.calls == [7]
    assert committer.registry.require(first.session_key) is first.record


def test_advance_references_the_new_record_before_releasing_the_old():
    committer, allocator, _reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    old_arena = first.arena
    second = _commit(
        committer, tokens=range(12), pages={0: [1, 2, 3]}, sequence_id=9
    )

    assert second is not None and second.advanced is True
    assert second.session_key == first.session_key
    assert second.record is not first.record
    # The old arena is released, and only AFTER the new one exists.
    assert allocator.stores == [
        _ArenaAllocator.identity(old_arena),
        _ArenaAllocator.identity(second.arena),
    ]
    # The old arena is released exactly once, and its store came FIRST: the
    # new snapshot existed before the old one was freed.
    assert allocator.releases == [_ArenaAllocator.identity(old_arena)]
    assert committer.arena_for(old_arena.storage_handle) is None
    assert committer.arena_for(second.arena.storage_handle) is second.arena
    assert second.previous_release is not None
    assert (
        second.previous_release.released_snapshot_handle
        == old_arena.storage_handle
    )
    assert len(committer.registry) == 1
    committer.registry.check_invariants()


def test_advance_rebuilds_the_reverse_index_for_the_session():
    committer, _allocator, _reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    _commit(committer, tokens=range(12), pages={0: [5, 6, 7]})
    assert committer.reverse_index() == {
        (0, 5): frozenset({first.session_key}),
        (0, 6): frozenset({first.session_key}),
        (0, 7): frozenset({first.session_key}),
    }


def test_failure_between_the_copy_and_the_swap_leaves_the_old_frontier():
    committer, allocator, _reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    old_arena = first.arena

    # A new frontier whose page count does not match its token count: the
    # record refuses to build, which is exactly the window between the D2H
    # copy (done) and the registry swap (not yet attempted).
    with pytest.raises(FrontierRecordInvalid):
        _commit(committer, tokens=range(12), pages={0: [1, 2]})

    # Old record and old pages survive untouched.
    assert committer.registry.require(first.session_key) is first.record
    assert first.record.is_released is False
    assert first.record.refcount == 1
    assert committer.arena_for(old_arena.storage_handle) is old_arena
    assert _ArenaAllocator.identity(old_arena) not in allocator.releases
    # The NEW arena is the only thing rolled back.
    assert len(allocator.stores) == 2
    assert allocator.releases == [allocator.stores[1]]
    assert allocator.stores[1] != allocator.stores[0]
    committer.registry.check_invariants()
    assert committer.reverse_index() == {
        (0, 1): frozenset({first.session_key}),
        (0, 2): frozenset({first.session_key}),
    }


def test_a_failing_d2h_copy_allocates_no_arena_at_all():
    reader = _SnapshotReader(_profile(), fail=RuntimeError("device fault"))
    committer, allocator, _reader = _committer(reader=reader)
    with pytest.raises(RuntimeError, match="device fault"):
        _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert allocator.stores == []
    assert allocator.releases == []
    assert len(committer.registry) == 0


def test_short_snapshot_chunks_are_refused_by_name():
    layout = SnapshotLayout(profile=_profile())
    sizes = list(layout.chunk_bytes)
    sizes[2] -= 1
    reader = _SnapshotReader(_profile(), chunk_bytes=tuple(sizes))
    committer, allocator, _reader = _committer(reader=reader)
    with pytest.raises(TrajectorySnapshotShapeMismatch) as excinfo:
        _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert "conv_k" in str(excinfo.value)
    assert allocator.stores == []
    assert len(committer.registry) == 0


def test_wrong_chunk_count_is_refused_by_name():
    reader = _SnapshotReader(_profile(), chunk_bytes=(16, 16))
    committer, _allocator, _reader = _committer(reader=reader)
    with pytest.raises(TrajectorySnapshotShapeMismatch) as excinfo:
        _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert "4 chunks" in str(excinfo.value)


# ---------------------------------------------------------------------------
# The allocation-failure fail-safe
# ---------------------------------------------------------------------------


def test_pool_pressure_skips_the_commit_with_a_named_log(caplog):
    allocator = _ArenaAllocator(fail_times=1)
    committer, _allocator, reader = _committer(allocator=allocator)
    with caplog.at_level(logging.WARNING):
        outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})

    assert outcome is None
    assert len(committer.registry) == 0
    assert committer.reverse_index() == {}
    assert allocator.releases == []
    assert reader.calls == [7]  # the copy happened; only the arena failed
    messages = [record.getMessage() for record in caplog.records]
    assert any(
        "TRAJECTORY_FRONTIER" in message
        and "SKIPPED frontier commit" in message
        and "degrades to recompute" in message
        for message in messages
    ), messages


def test_pool_pressure_does_not_disturb_an_existing_frontier(caplog):
    allocator = _ArenaAllocator()
    committer, _allocator, _reader = _committer(allocator=allocator)
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    allocator._fail_times = 1
    with caplog.at_level(logging.WARNING):
        assert _commit(committer, tokens=range(12), pages={0: [1, 2, 3]}) is None

    assert committer.registry.require(first.session_key) is first.record
    assert committer.arena_for(first.arena.storage_handle) is first.arena
    assert allocator.releases == []
    committer.registry.check_invariants()


def test_a_later_commit_succeeds_after_pool_pressure_clears():
    allocator = _ArenaAllocator(fail_times=1)
    committer, _allocator, _reader = _committer(allocator=allocator)
    assert _commit(committer, tokens=range(8), pages={0: [1, 2]}) is None
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert outcome is not None
    assert len(committer.registry) == 1


# ---------------------------------------------------------------------------
# Eviction
# ---------------------------------------------------------------------------


def test_eviction_frees_the_snapshot_pages_and_the_entry_only():
    committer, allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    prefix_pages = {1, 2}

    released = committer.on_prefix_pages_released({0: [1]})

    assert len(released) == 1
    assert released[0].session_key == outcome.session_key
    assert (
        released[0].released_snapshot_handle == outcome.arena.storage_handle
    )
    # Registry entry gone, arena gone, reverse index gone.
    assert len(committer.registry) == 0
    assert committer.registry.get(outcome.session_key) is None
    assert committer.arena_for(outcome.arena.storage_handle) is None
    assert committer.reverse_index() == {}
    # The ONLY pages handed to the allocator are the arena's. The prefix pages
    # belong to the prefix node and were already released by the caller.
    assert allocator.releases == [_ArenaAllocator.identity(outcome.arena)]
    assert allocator.released_page_ids() == set(
        outcome.arena.page_ids_by_group[0]
    )
    assert allocator.released_page_ids().isdisjoint(prefix_pages)


def test_eviction_is_all_or_nothing_for_a_multi_page_frontier():
    committer, allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(12), pages={0: [4, 5, 6]})
    # ONE evicted page retires the whole record: a partial frontier is a miss.
    committer.on_prefix_pages_released({0: [6]})
    assert len(committer.registry) == 0
    assert allocator.releases == [_ArenaAllocator.identity(outcome.arena)]


def test_eviction_of_a_shared_page_retires_every_frontier_on_it():
    committer, allocator, _reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    second = _commit(
        committer,
        tokens=[0, 1, 2, 3, 90, 91, 92, 93],
        pages={0: [1, 9]},
        sequence_id=8,
    )
    assert second is not None and second.session_key != first.session_key
    assert committer.reverse_index()[(0, 1)] == frozenset(
        {first.session_key, second.session_key}
    )

    released = committer.on_prefix_pages_released({0: [1]})

    assert {outcome.session_key for outcome in released} == {
        first.session_key,
        second.session_key,
    }
    assert len(committer.registry) == 0
    assert sorted(allocator.releases) == sorted(
        [
            _ArenaAllocator.identity(first.arena),
            _ArenaAllocator.identity(second.arena),
        ]
    )


def test_evicting_pages_no_frontier_owns_changes_nothing():
    committer, allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    assert committer.on_prefix_pages_released({0: [77, 78]}) == ()
    assert len(committer.registry) == 1
    assert allocator.releases == []
    assert committer.arena_for(outcome.arena.storage_handle) is outcome.arena


def test_a_record_whose_arena_vanished_is_refused_by_name():
    committer, _allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    committer._arenas_by_handle.pop(outcome.arena.storage_handle)
    with pytest.raises(FrontierReleaseFailed) as excinfo:
        committer.on_prefix_pages_released({0: [1]})
    assert "has no arena" in str(excinfo.value)
    assert isinstance(excinfo.value.__cause__, SnapshotArenaCorrupt)
    # The release stays retryable: the record is handed back, not stranded.
    assert excinfo.value.record is outcome.record


# ---------------------------------------------------------------------------
# The prefix-eviction seam in commit.py
# ---------------------------------------------------------------------------


class _EvictionWorkerView:
    def __init__(self):
        self.released = []

    def release_resident_pages(self, page_ids):
        self.released.append(list(page_ids))


def _eviction_result(pages_by_group):
    return SimpleNamespace(
        evicted_group_pages=[
            SimpleNamespace(
                group_id=group_id,
                pages=[SimpleNamespace(page_id=page) for page in pages],
            )
            for group_id, pages in pages_by_group.items()
        ]
    )


def test_release_evicted_prefix_pages_is_unchanged_without_a_hook():
    view = _EvictionWorkerView()
    released = release_evicted_prefix_pages(
        eviction_result=_eviction_result({0: [3, 4]}),
        worker_views_by_group={0: view},
    )
    assert released == {0: 2}
    assert view.released == [[3, 4]]


def test_release_evicted_prefix_pages_passes_every_group_to_the_hook():
    views = {0: _EvictionWorkerView(), 1: _EvictionWorkerView()}
    seen = []
    released = release_evicted_prefix_pages(
        eviction_result=_eviction_result({0: [3, 4], 1: [8]}),
        worker_views_by_group=views,
        frontier_hook=seen.append,
    )
    assert released == {0: 2, 1: 1}
    assert seen == [{0: [3, 4], 1: [8]}]
    assert views[0].released == [[3, 4]]
    assert views[1].released == [[8]]


def test_the_hook_retires_the_frontier_standing_on_evicted_prefix_pages():
    committer, allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    view = _EvictionWorkerView()

    release_evicted_prefix_pages(
        eviction_result=_eviction_result({0: [1, 2]}),
        worker_views_by_group={0: view},
        frontier_hook=committer.on_prefix_pages_released,
    )

    # The prefix pages were released exactly once, by the prefix path.
    assert view.released == [[1, 2]]
    # The snapshot arena was released exactly once, by the frontier path.
    assert allocator.releases == [_ArenaAllocator.identity(outcome.arena)]
    assert len(committer.registry) == 0


# ---------------------------------------------------------------------------
# The real Host-KV arena allocator's refusals (no torch needed for these)
# ---------------------------------------------------------------------------


def test_host_arena_allocator_validates_its_geometry():
    with pytest.raises(SnapshotArenaCorrupt):
        HostKVSnapshotArenaAllocator(
            host_views_provider=dict,
            page_tokens=0,
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            next_pseudo_sid=lambda: -1,
        )
    with pytest.raises(SnapshotArenaCorrupt):
        HostKVSnapshotArenaAllocator(
            host_views_provider=dict,
            page_tokens=PAGE_TOKENS,
            host_page_bytes_all_layers=0,
            next_pseudo_sid=lambda: -1,
        )


def test_host_arena_allocator_refuses_a_zero_page_arena():
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=dict,
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: -1,
    )
    with pytest.raises(SnapshotArenaCorrupt):
        allocator.store(page_count=0, unit_chunks=((),))


def test_host_arena_allocator_refuses_an_empty_view_set():
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=dict,
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: -1,
    )
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        allocator.store(page_count=1, unit_chunks=((),))
    assert "no Host KV worker views" in str(excinfo.value)


def test_host_arena_allocator_reports_pool_pressure_as_unavailable():
    class _View:
        def register_sequences(self, sids):
            return None

        def allocate_pages_for_sequences(self, requests):
            raise RuntimeError(
                "Insufficient free pages available for prefill batch"
            )

        def release_sequence_pages(self, sids):
            return None

        def unregister_sequences(self, sids):
            return None

    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: {0: _View()},
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: -11,
    )
    with pytest.raises(SnapshotArenaUnavailable) as excinfo:
        allocator.store(page_count=3, unit_chunks=((),))
    assert "Insufficient free pages" in str(excinfo.value)


def test_host_arena_allocator_uses_a_negative_pseudo_sid_and_retains():
    """The pool-segment lane, end to end, with the view faked.

    register -> allocate -> write -> retain -> unregister, and the pages leave
    through ``release_resident_pages`` because retain made them resident.
    """

    class _View:
        def __init__(self):
            self.calls = []

        def register_sequences(self, sids):
            self.calls.append(("register", list(sids)))

        def allocate_pages_for_sequences(self, requests):
            self.calls.append(("allocate", list(requests)))

        def build_page_table(self, sids):
            return [[21, 22]]

        def set_sequence_pages(self, sid, page_ids):
            # Rank-local page-table write: no allocator state moves.
            self.calls.append(("set_row", int(sid), list(page_ids)))

        def read_sequence_kv_to_cpu(self, sid):
            return (_FakeTensor(2 * HOST_PAGE_BYTES), None)

        def write_sequence_kv_from_cpu(self, sid, k, v):
            self.calls.append(("write", int(sid)))

        def retain_sequence_pages(self, sid, page_ids):
            self.calls.append(("retain", int(sid), list(page_ids)))
            return list(page_ids)

        def unregister_sequences(self, sids):
            self.calls.append(("unregister", list(sids)))

        def release_resident_pages(self, page_ids):
            self.calls.append(("release_resident", list(page_ids)))

    view = _View()
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: {0: view},
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: -13,
        torch_module=_FakeTorch(),
    )
    arena = allocator.store(page_count=2, unit_chunks=((_FakeTensor(64),),))

    assert arena.pseudo_sid == -13
    assert arena.page_ids_by_group == {0: (21, 22)}
    assert ("retain", -13, [21, 22]) in view.calls
    assert view.calls.index(("retain", -13, [21, 22])) > view.calls.index(
        ("write", -13)
    )
    assert view.calls[-1] == ("unregister", [-13])

    allocator.release(arena)
    assert view.calls[-1] == ("release_resident", [21, 22])


class _FakeTorch:
    uint8 = "uint8"

class _FakeTensor:
    """The slice of tensor behavior ``_write_blob`` actually uses."""

    dtype = "uint8"

    def __init__(self, nbytes, offset=0):
        self._nbytes = int(nbytes)
        self._offset = int(offset)

    @property
    def shape(self):
        return (self._nbytes,)

    def numel(self):
        return self._nbytes

    def reshape(self, _shape):
        return self

    def view(self, _dtype):
        return self

    def zero_(self):
        return self

    def __getitem__(self, key):
        if isinstance(key, slice):
            start = key.start or 0
            stop = key.stop if key.stop is not None else self._nbytes
            return _FakeTensor(max(0, stop - start), self._offset + start)
        raise TypeError(key)

    def __setitem__(self, key, value):
        return None


def test_a_stale_reverse_index_entry_is_refused_by_name():
    """After a failed release the record is retryable, not silently dropped."""

    committer, _allocator, _reader = _committer()
    outcome = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    committer._arenas_by_handle.pop(outcome.arena.storage_handle)
    with pytest.raises(FrontierReleaseFailed):
        committer.on_prefix_pages_released({0: [1]})
    # The index still names the session, and a second pass says so by name
    # rather than quietly retiring nothing.
    assert committer.reverse_index()[(0, 1)] == frozenset(
        {outcome.session_key}
    )
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        committer.on_prefix_pages_released({0: [2]})
    assert "no longer holds" in str(excinfo.value)


def test_host_arena_allocator_does_not_downgrade_a_real_bug():
    """Only page exhaustion is recoverable; anything else must propagate."""

    class _View:
        def register_sequences(self, sids):
            return None

        def allocate_pages_for_sequences(self, requests):
            raise AttributeError("worker view has no page table")

        def release_sequence_pages(self, sids):
            return None

        def unregister_sequences(self, sids):
            return None

    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: {0: _View()},
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: -11,
    )
    with pytest.raises(AttributeError, match="no page table"):
        allocator.store(page_count=3, unit_chunks=((),))


def test_host_arena_allocator_reuses_the_staging_window_with_zero_padding():
    torch = pytest.importorskip("torch")

    """The arena is read back once per geometry, not on every commit."""

    class _View:
        def __init__(self):
            self.read_backs = 0
            self.writes = []
            self.staging = None

        def register_sequences(self, sids):
            return None

        def allocate_pages_for_sequences(self, requests):
            return None

        def build_page_table(self, sids):
            return [[21, 22]]

        def set_sequence_pages(self, sid, page_ids):
            return None

        def read_sequence_kv_to_cpu(self, sid):
            self.read_backs += 1
            self.staging = torch.full((2 * HOST_PAGE_BYTES,), 255, dtype=torch.uint8)
            return self.staging, None

        def write_sequence_kv_from_cpu(self, sid, k, v):
            assert k is self.staging
            self.writes.append(bytes(k.tolist()))

        def retain_sequence_pages(self, sid, page_ids):
            return list(page_ids)

        def unregister_sequences(self, sids):
            return None

    view = _View()
    sids = iter([-21, -22, -23])
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: {0: view},
        page_tokens=PAGE_TOKENS,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        next_pseudo_sid=lambda: next(sids),
    )
    for value, size in enumerate((64, 32, 64), start=1):
        chunk = torch.full((size,), value, dtype=torch.uint8)
        allocator.store(page_count=2, unit_chunks=((chunk,),))

    assert view.read_backs == 1
    assert view.writes == [
        bytes([value]) * size + bytes(2 * HOST_PAGE_BYTES - size)
        for value, size in enumerate((64, 32, 64), start=1)
    ]


# ---------------------------------------------------------------------------
# Slice 1c: the boundary identity -- a snapshot describes EXACTLY its boundary
# ---------------------------------------------------------------------------


def test_an_aligned_prompt_commits_a_record():
    """The prefill ran exactly the committed boundary: the slot IS that state."""

    committer, allocator, reader = _committer()
    outcome = _commit(
        committer, tokens=range(8), pages={0: [1, 2]}, prompt_token_count=8
    )

    assert outcome is not None
    assert outcome.installed is True
    assert outcome.record.frontier_boundary_tokens == 8
    assert len(committer.registry) == 1
    assert committer.skips()["boundary_misaligned"] == 0
    assert reader.calls == [7]
    assert len(allocator.stores) == 1


def test_a_misaligned_prompt_is_skipped_by_name(caplog):
    """The defect Slice 1c closes.

    The D2H reads the LIVE slot, which holds the state after all 11 tokens the
    prefill ran, while the record would be stamped with the page-aligned 8. A
    restore would then resume the suffix at token 8 on top of state that
    already contains tokens 8..10. No record is stored, and the skip says so.
    """

    committer, allocator, reader = _committer()
    with caplog.at_level(logging.WARNING):
        outcome = _commit(
            committer, tokens=range(8), pages={0: [1, 2]}, prompt_token_count=11
        )

    assert outcome is None
    assert len(committer.registry) == 0
    assert committer.reverse_index() == {}
    assert committer.skips()["boundary_misaligned"] == 1
    message = "\n".join(record.getMessage() for record in caplog.records)
    assert "SKIPPED frontier commit" in message
    assert "boundary" in message and "re-apply 3 token(s)" in message
    # The gate sits BEFORE the D2H and before the allocator: a misaligned
    # boundary costs neither a copy nor a Host page.
    assert reader.calls == []
    assert allocator.stores == []
    assert allocator.allocations == []


def test_the_boundary_identity_is_exact_not_a_tolerance():
    committer, _allocator, _reader = _committer()
    assert committer.boundary_is_aligned(prompt_token_count=8, commit_tokens=8)
    assert not committer.boundary_is_aligned(
        prompt_token_count=9, commit_tokens=8
    )
    # A boundary BEYOND the prompt is just as wrong as one behind it.
    assert not committer.boundary_is_aligned(
        prompt_token_count=7, commit_tokens=8
    )


def test_a_misaligned_prompt_leaves_an_existing_frontier_intact():
    committer, allocator, _reader = _committer()
    first = _commit(
        committer, tokens=range(8), pages={0: [1, 2]}, prompt_token_count=8
    )
    assert first is not None

    second = _commit(
        committer,
        tokens=range(12),
        pages={0: [1, 2, 3]},
        prompt_token_count=15,
    )

    assert second is None
    assert len(committer.registry) == 1
    record = committer.registry.require(first.session_key)
    assert record is first.record
    assert record.frontier_boundary_tokens == 8
    assert allocator.releases == []
    assert committer.skips()["boundary_misaligned"] == 1


# ---------------------------------------------------------------------------
# Slice 1c: the G-wide arena and its page-disjoint shard windows
# ---------------------------------------------------------------------------


def test_the_arena_is_u_times_one_units_pages():
    layout = SnapshotLayout(profile=_profile())
    one = layout.unit_page_count(
        host_page_bytes_all_layers=HOST_PAGE_BYTES, prefix_page_count=2
    )
    for shards in (1, 2, 4, 8):
        assert layout.arena_page_count(
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            prefix_page_count=2,
            unit_count=shards,
        ) == shards * one
    # Each shard rounds up on its own: summing bytes first and rounding once
    # would hand two ranks a shared page.
    assert one * 4 >= -(-(4 * layout.total_bytes) // HOST_PAGE_BYTES)


def test_the_unit_windows_are_page_disjoint_and_cover_the_arena():
    arena = SnapshotArena(
        storage_handle=1,
        pseudo_sid=-5,
        page_ids_by_group={0: (10, 11, 12, 13), 1: (20, 21, 22, 23)},
        pages_per_group=4,
        capacity_bytes=4 * HOST_PAGE_BYTES,
        payload_bytes=0,
        unit_count=4,
    )
    assert arena.pages_per_unit == 1
    windows = [arena.unit_window(index) for index in range(4)]
    assert windows[0] == {0: (10,), 1: (20,)}
    assert windows[3] == {0: (13,), 1: (23,)}
    seen = set()
    for window in windows:
        for pages in window.values():
            assert not seen & set(pages)
            seen |= set(pages)
    assert seen == {10, 11, 12, 13, 20, 21, 22, 23}


def test_a_two_unit_window_is_a_contiguous_page_run():
    arena = SnapshotArena(
        storage_handle=1,
        pseudo_sid=-5,
        page_ids_by_group={0: (10, 11, 12, 13)},
        pages_per_group=4,
        capacity_bytes=4 * HOST_PAGE_BYTES,
        payload_bytes=0,
        unit_count=2,
    )
    assert arena.unit_window(0) == {0: (10, 11)}
    assert arena.unit_window(1) == {0: (12, 13)}


def test_an_out_of_range_unit_index_is_refused_by_name():
    arena = SnapshotArena(
        storage_handle=1,
        pseudo_sid=-5,
        page_ids_by_group={0: (10, 11)},
        pages_per_group=2,
        capacity_bytes=2 * HOST_PAGE_BYTES,
        payload_bytes=0,
        unit_count=2,
    )
    for index in (-1, 2, 99):
        with pytest.raises(SnapshotArenaCorrupt) as excinfo:
            arena.unit_window(index)
        assert "outside the arena's 2 unit window(s)" in str(excinfo.value)


def test_an_arena_that_does_not_divide_into_units_is_refused():
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        SnapshotArena(
            storage_handle=1,
            pseudo_sid=-5,
            page_ids_by_group={0: (10, 11, 12)},
            pages_per_group=3,
            capacity_bytes=3 * HOST_PAGE_BYTES,
            payload_bytes=0,
            unit_count=2,
        )
    assert "share a Host page with its neighbour" in str(excinfo.value)


# ---------------------------------------------------------------------------
# Slice 1c: the G>1 transaction -- reserve, per-rank shard write, finalize
# ---------------------------------------------------------------------------


def _group(group_size=4, *, allocator=None, profile=None, unit_count=None):
    """One leader plus G-1 followers over ONE shared arena allocator.

    The shared allocator stands in for the node-shared Host KV region: every
    rank of a serve group maps the same pages, which is the whole reason a
    follower can write its own window without allocating anything. The record
    unit count defaults to the group size (one unit per rank), which is the
    byte-identical pre-unit layout.
    """

    profile = profile or _profile()
    allocator = allocator or _ArenaAllocator()
    units = int(group_size) if unit_count is None else int(unit_count)
    ranks = []
    for group_rank in range(int(group_size)):
        ranks.append(
            TrajectoryFrontierCommitter(
                rank=group_rank,
                page_tokens=PAGE_TOKENS,
                host_page_bytes_all_layers=HOST_PAGE_BYTES,
                arena_allocator=allocator,
                snapshot_reader=_SnapshotReader(profile),
                group_size=int(group_size),
                group_rank=group_rank,
                unit_count=units,
                owns_registry=(group_rank == 0),
            )
        )
    return ranks, allocator


def _group_commit(
    ranks,
    allocator,
    *,
    tokens=tuple(range(8)),
    sequence_id=7,
    pages=None,
):
    """The real pass order: reserve in config, every rank writes, finalize."""

    leader = ranks[0]
    # The record checks its own page count against its token count, so the
    # prefix pages follow the boundary unless a caller says otherwise.
    pages = pages or {0: list(range(1, len(tokens) // PAGE_TOKENS + 1))}
    arena = leader.reserve_arena(
        sequence_id=sequence_id,
        prefix_page_count=len(pages[0]),
        namespace_digest=NAMESPACE,
        frontier_token_ids=tokens,
    )
    assert arena is not None
    # The arena page ids ride the host-KV mirror; every follower adopts them.
    for follower in ranks[1:]:
        follower.adopt_arena(sequence_id=sequence_id, arena=arena)
    outcomes = [
        leader.commit(
            namespace_digest=NAMESPACE,
            frontier_token_ids=tokens,
            page_ids_by_group=pages,
            owning_group_id=0,
            sequence_id=sequence_id,
            prompt_token_count=len(tokens),
        )
    ]
    for follower in ranks[1:]:
        outcomes.append(
            follower.write_units(
                sequence_id=sequence_id,
                frontier_token_ids=tokens,
                prompt_token_count=len(tokens),
            )
        )
    return arena, outcomes


def test_the_leader_allocates_one_u_unit_arena():
    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    one_unit = leader.unit_layout.unit_page_count(
        host_page_bytes_all_layers=HOST_PAGE_BYTES, prefix_page_count=2
    )
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )

    assert arena is not None
    assert arena.unit_count == 4
    assert arena.pages_per_group == 4 * one_unit
    assert arena.pages_per_unit == one_unit
    assert len(allocator.allocations) == 1
    # Allocated, not yet retained: the pages left the free pool (the R1
    # invariant) but the pseudo row still owns them so retain can find them.
    assert allocator.retains == []
    assert leader.reserved_sequence_ids() == (7,)


def test_a_g_group_commit_leaves_the_record_pending_until_finalize():
    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    arena, outcomes = _group_commit(ranks, allocator)

    assert outcomes[0] is not None
    assert outcomes[0].installed is False
    assert outcomes[0].record is None
    # Nothing is installed and nothing is retained before the barrier.
    assert len(leader.registry) == 0
    assert allocator.retains == []
    assert leader.pending_sequence_ids() == (7,)

    finalized = leader.finalize()

    assert len(finalized.installed) == 1
    assert finalized.failed_sequence_ids == ()
    assert finalized.rolled_back_sequence_ids == ()
    assert len(leader.registry) == 1
    assert len(allocator.retains) == 1
    record = finalized.installed[0].record
    assert record.unit_count == 4
    assert record.frontier_boundary_tokens == 8


def test_every_rank_writes_only_its_own_window():
    ranks, allocator = _group(group_size=4)
    arena, _outcomes = _group_commit(ranks, allocator)

    assert len(allocator.unit_writes) == 4
    indices = [write[1] for write in allocator.unit_writes]
    assert sorted(indices) == [0, 1, 2, 3]
    written_pages = set()
    for _sid, unit_index, groups, _payload in allocator.unit_writes:
        expected = arena.unit_window(unit_index)
        assert dict(groups) == {
            int(group_id): tuple(pages)
            for group_id, pages in expected.items()
        }
        for _group_id, pages in groups:
            assert not written_pages & set(pages)
            written_pages |= set(pages)
    # Together the four windows cover the arena exactly once.
    assert written_pages == set(arena.page_ids_by_group[0])


def test_only_the_leader_allocates_and_retains():
    ranks, allocator = _group(group_size=4)
    _arena, _outcomes = _group_commit(ranks, allocator)
    ranks[0].finalize()
    for follower in ranks[1:]:
        follower.finalize()

    # One allocation and one retain for the whole group, both the leader's.
    assert len(allocator.allocations) == 1
    assert len(allocator.retains) == 1
    assert allocator.rollbacks == []
    # Followers keep no registry at all, so no record of theirs can go stale
    # when the leader later evicts the arena.
    for follower in ranks[1:]:
        assert len(follower.registry) == 0


def test_a_follower_may_not_allocate_and_a_leader_may_not_adopt():
    ranks, allocator = _group(group_size=2)
    leader, follower = ranks
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        follower.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    assert "does not own its group's frontier registry" in str(excinfo.value)

    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        leader.adopt_arena(sequence_id=7, arena=arena)
    assert "allocates its arenas rather than adopting one" in str(excinfo.value)


def test_a_follower_cannot_install_a_record_and_a_leader_cannot_write_only():
    ranks, allocator = _group(group_size=2)
    leader, follower = ranks
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    follower.adopt_arena(sequence_id=7, arena=arena)

    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        follower.commit(
            namespace_digest=NAMESPACE,
            frontier_token_ids=range(8),
            page_ids_by_group={0: [1, 2]},
            owning_group_id=0,
            sequence_id=7,
            prompt_token_count=8,
        )
    assert "installs nothing" in str(excinfo.value)

    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        leader.write_units(
            sequence_id=7, frontier_token_ids=range(8), prompt_token_count=8
        )
    assert "not write_units" in str(excinfo.value)


def test_a_unit_write_failure_installs_no_record_and_gives_the_arena_back():
    """One rank's write fails -> no record, arena rolled back, old one intact."""

    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    # An already committed frontier that must survive the failed pass.
    first_allocator = allocator
    older = leader.commit(
        namespace_digest=NAMESPACE,
        frontier_token_ids=range(4),
        page_ids_by_group={0: [1]},
        owning_group_id=0,
        sequence_id=7,
        prompt_token_count=4,
    )
    assert older is None  # G>1 needs a reserved arena; none was reserved
    assert leader.skips()["arena_missing"] == 1

    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    for follower in ranks[1:]:
        follower.adopt_arena(sequence_id=7, arena=arena)
    allocator.unit_write_error = RuntimeError("shard write exploded")
    with pytest.raises(RuntimeError, match="shard write exploded"):
        leader.commit(
            namespace_digest=NAMESPACE,
            frontier_token_ids=range(8),
            page_ids_by_group={0: [1, 2]},
            owning_group_id=0,
            sequence_id=7,
            prompt_token_count=8,
        )

    # Nothing pending, nothing installed, nothing retained.
    assert leader.pending_sequence_ids() == ()
    assert len(leader.registry) == 0
    assert allocator.retains == []
    # The arena was consumed out of the reservation by the failed commit, so
    # the committer can no longer give it back: that is why the WORKER keeps
    # the arena it published and rolls it back on any raise. Asserted here so
    # the contract stays visible.
    assert leader.reserved_sequence_ids() == ()


def test_finalize_gives_back_an_arena_no_commit_consumed():
    """A reserved arena whose commit never happened must not keep its pages.

    The misaligned skip, the coordinator no longer holding the prefix, an
    already-committed boundary: every one of them leaves a pre-allocated arena
    behind, and finalize is where those pages go home.
    """

    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    assert arena is not None
    # No commit for it this pass at all.
    finalized = leader.finalize()

    assert finalized.installed == ()
    assert finalized.rolled_back_sequence_ids == (7,)
    assert allocator.rollbacks == [arena.pseudo_sid]
    assert allocator.retains == []
    assert len(leader.registry) == 0
    assert leader.reserved_sequence_ids() == ()


def test_a_misaligned_boundary_at_g_gt_1_rolls_its_arena_back():
    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    outcome = leader.commit(
        namespace_digest=NAMESPACE,
        frontier_token_ids=range(8),
        page_ids_by_group={0: [1, 2]},
        owning_group_id=0,
        sequence_id=7,
        prompt_token_count=11,
    )

    assert outcome is None
    assert leader.skips()["boundary_misaligned"] == 1
    finalized = leader.finalize()
    assert finalized.rolled_back_sequence_ids == (7,)
    assert allocator.rollbacks == [arena.pseudo_sid]
    assert len(leader.registry) == 0


def test_a_failed_finalize_leaves_the_previous_record_installed():
    ranks, allocator = _group(group_size=2)
    leader = ranks[0]
    arena_one, _ = _group_commit(ranks, allocator, tokens=tuple(range(8)))
    first = leader.finalize().installed[0]
    assert len(leader.registry) == 1

    # A second pass whose retain explodes.
    arena_two, _ = _group_commit(ranks, allocator, tokens=tuple(range(12)))

    def _boom(arena):
        raise RuntimeError("retain exploded")

    allocator.retain = _boom
    finalized = leader.finalize()

    assert finalized.installed == ()
    assert finalized.failed_sequence_ids == (7,)
    # The old frontier is still installed, still referenced, still unreleased.
    assert len(leader.registry) == 1
    record = leader.registry.require(first.session_key)
    assert record is first.record
    assert record.frontier_boundary_tokens == 8
    assert record.is_released is False
    assert allocator.releases == []


def test_the_charge_counts_every_unit_of_the_snapshot():
    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    _group_commit(ranks, allocator)
    record = leader.finalize().installed[0].record

    charge = record.charge()
    one_unit = charge.snapshot_host_pages
    assert charge.unit_count == 4
    assert charge.arena_host_pages == 4 * one_unit
    assert charge.owned_host_pages == charge.page_count + 4 * one_unit
    assert charge.snapshot_total_bytes == 4 * charge.snapshot_bytes
    # The arena the leader actually allocated matches the charge exactly: the
    # planner cannot double-promise bytes the snapshot is holding.
    assert leader.plan_arena_pages(prefix_page_count=charge.page_count) == (
        charge.arena_host_pages
    )


def test_a_committer_refuses_an_impossible_group_identity():
    for bad in ({"group_size": 0}, {"group_rank": 4, "group_size": 4}):
        with pytest.raises(SnapshotArenaCorrupt):
            _committer(**bad)
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        _committer(group_size=1, owns_registry=False)
    assert "must own its registry" in str(excinfo.value)


def test_a_reservation_can_be_given_back_outside_finalize():
    """A pass that dies before the barrier must not keep its arena's pages.

    The teardown seam: without this the pages stay out of the free pool with no
    record naming them, AND the next pass's reservation for that sequence is
    refused as a double reservation.
    """

    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )

    assert leader.rollback_reservation(sequence_id=7) is True
    assert allocator.rollbacks == [arena.pseudo_sid]
    assert leader.reserved_sequence_ids() == ()
    # Idempotent: a second call has nothing to give back and says so.
    assert leader.rollback_reservation(sequence_id=7) is False
    assert allocator.rollbacks == [arena.pseudo_sid]
    # And the sequence can be reserved again.
    assert leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    ) is not None


def test_a_follower_giving_back_an_adopted_arena_frees_nothing():
    """The leader owns the pages; a follower may only drop its own view."""

    ranks, allocator = _group(group_size=2)
    leader, follower = ranks
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    follower.adopt_arena(sequence_id=7, arena=arena)

    assert follower.rollback_reservation(sequence_id=7) is True
    assert allocator.rollbacks == []
    assert follower.reserved_sequence_ids() == ()
    # The leader's reservation is untouched.
    assert leader.reserved_sequence_ids() == (7,)


def test_a_double_reservation_is_refused_by_name():
    ranks, _allocator = _group(group_size=2)
    leader = ranks[0]
    leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    assert "would leak the first one's Host pages" in str(excinfo.value)


def test_pool_pressure_at_reservation_time_is_named_and_reserves_nothing():
    allocator = _ArenaAllocator(fail_times=1)
    ranks, allocator = _group(group_size=4, allocator=allocator)
    leader = ranks[0]
    assert leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    ) is None
    assert leader.skips()["arena_unavailable"] == 1
    assert leader.reserved_sequence_ids() == ()
    assert allocator.rollbacks == []
    # Finalize has nothing to install and nothing to give back.
    finalized = leader.finalize()
    assert finalized.installed == ()
    assert finalized.rolled_back_sequence_ids == ()


def test_a_follower_adopting_a_foreign_unit_count_is_refused():
    ranks, _allocator = _group(group_size=4)
    leader, follower = ranks[0], ranks[1]
    arena = leader.reserve_arena(
        sequence_id=7,
        prefix_page_count=2,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
    )
    two_unit = replace(arena, unit_count=2)
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        follower.adopt_arena(sequence_id=7, arena=two_unit)
    assert "2 unit window(s) but this rank's record unit count is 4" in str(
        excinfo.value
    )


# ---------------------------------------------------------------------------
# The install decision table (the re-commit defect)
# ---------------------------------------------------------------------------


def _readers(ranks):
    """Each rank's injected D2H boundary, for "nothing was copied" asserts.

    Reaches for the committer's own reader deliberately: the whole point of
    deciding before the copy is that the D2H never happens, and the only
    witness to a copy that did NOT happen is the boundary that would have
    served it.
    """

    return [rank._snapshot_reader for rank in ranks]


def _reserve(leader, *, sequence_id=7, tokens=tuple(range(8)), prefix_pages=2):
    return leader.reserve_arena(
        sequence_id=sequence_id,
        prefix_page_count=prefix_pages,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tokens,
    )


def test_the_decision_table_names_every_outcome_for_one_session():
    """The table itself, read straight: begin, dedupe, advance, refuse."""

    committer, _allocator, _reader = _committer()
    begin = committer.decide_install(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
        sequence_id=7,
    )
    assert begin.action == INSTALL_BEGIN
    assert begin.installs is True
    assert begin.session_key == session_key_for_baseline(
        namespace_digest=NAMESPACE, baseline_token_ids=list(range(8))
    )

    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})

    dedup = committer.decide_install(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
        sequence_id=7,
    )
    assert dedup.action == INSTALL_DEDUP
    assert dedup.installs is False
    assert dedup.is_dedup is True
    assert dedup.skip_reason == SKIP_ALREADY_COMMITTED
    assert dedup.session_key == first.session_key

    advance = committer.decide_install(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(12)),
        sequence_id=7,
    )
    assert advance.action == INSTALL_ADVANCE
    assert advance.previous_session_key == first.session_key


def test_replaying_a_committed_baseline_dedupes_before_the_copy():
    """G==1: the same prompt again costs no arena and no D2H."""

    committer, allocator, reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})

    again = _commit(committer, tokens=range(8), pages={0: [1, 2]}, sequence_id=9)

    assert again is None
    assert committer.skips()[SKIP_ALREADY_COMMITTED] == 1
    assert committer.dedup_skips() == 1
    assert committer.refused_skips() == 0
    # Nothing allocated, nothing copied, nothing released, record untouched.
    assert len(allocator.stores) == 1
    assert allocator.releases == []
    assert allocator.rollbacks == []
    assert reader.calls == [7]
    assert committer.registry.require(first.session_key) is first.record
    assert len(committer.registry) == 1
    committer.registry.check_invariants()


def test_a_deduped_commit_is_logged_at_info_not_as_a_warning(caplog):
    """A dedupe is the mechanism working; it must not read as a loss."""

    committer, _allocator, _reader = _committer()
    _commit(committer, tokens=range(8), pages={0: [1, 2]})
    with caplog.at_level(logging.INFO):
        assert _commit(committer, tokens=range(8), pages={0: [1, 2]}) is None

    deduped = [
        record
        for record in caplog.records
        if SKIP_ALREADY_COMMITTED in record.getMessage()
    ]
    assert len(deduped) == 1, [r.getMessage() for r in caplog.records]
    assert deduped[0].levelno == logging.INFO
    assert deduped[0].exc_info is None
    assert "NO frontier installed" in deduped[0].getMessage()


def test_replaying_a_committed_baseline_at_g_gt_1_reserves_nothing():
    """THE live defect: the three-phase path deduping as early as it can.

    Before the decision table the reservation was unconditional, so a replayed
    baseline paid a G-wide arena, a full D2H and a shard write per rank, and
    then raised out of ``registry.begin`` inside finalize.
    """

    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    readers = _readers(ranks)
    tokens = tuple(range(8))
    _group_commit(ranks, allocator, tokens=tokens)
    record = leader.finalize().installed[0].record
    copies_after_first_pass = [list(reader.calls) for reader in readers]
    assert len(allocator.allocations) == 1

    # Pass two: the same prompt batch, after its session was committed.
    assert _reserve(leader, tokens=tokens) is None

    assert leader.skips()[SKIP_ALREADY_COMMITTED] == 1
    assert leader.dedup_skips() == 1
    # No arena left the free pool and no shard window was written.
    assert len(allocator.allocations) == 1
    assert allocator.rollbacks == []
    assert len(allocator.unit_writes) == 4
    assert leader.reserved_sequence_ids() == ()

    # The commit boundary still runs: the prefix IS resident, so the worker
    # calls commit. It must not copy anything and must not count twice.
    assert (
        leader.commit(
            namespace_digest=NAMESPACE,
            frontier_token_ids=tokens,
            page_ids_by_group={0: [1, 2]},
            owning_group_id=0,
            sequence_id=7,
            prompt_token_count=len(tokens),
        )
        is None
    )
    assert leader.dedup_skips() == 1
    assert [list(reader.calls) for reader in readers] == copies_after_first_pass

    # And the barrier step is a no-op that raises nothing.
    finalized = leader.finalize()
    assert finalized.installed == ()
    assert finalized.failed_sequence_ids == ()
    assert finalized.rolled_back_sequence_ids == ()
    assert leader.registry.require(record.session_key) is record
    assert len(leader.registry) == 1
    leader.registry.check_invariants()


def test_two_sequences_over_one_baseline_commit_one_session():
    """Same-pass duplicates: the first installs, the second dedupes by name."""

    ranks, allocator = _group(group_size=2)
    leader = ranks[0]
    tokens = tuple(range(8))

    first = _reserve(leader, sequence_id=7, tokens=tokens)
    assert first is not None
    # The sibling asks for the very same baseline in the same batch.
    assert _reserve(leader, sequence_id=9, tokens=tokens) is None
    assert leader.skips()[SKIP_SESSION_IN_FLIGHT] == 1
    assert leader.dedup_skips() == 1
    assert len(allocator.allocations) == 1
    assert leader.reserved_sequence_ids() == (7,)

    for follower in ranks[1:]:
        follower.adopt_arena(sequence_id=7, arena=first)
    for rank, sequence_id in ((leader, 7),):
        assert (
            rank.commit(
                namespace_digest=NAMESPACE,
                frontier_token_ids=tokens,
                page_ids_by_group={0: [1, 2]},
                owning_group_id=0,
                sequence_id=sequence_id,
                prompt_token_count=len(tokens),
            )
            is not None
        )
    for follower in ranks[1:]:
        assert (
            follower.write_units(
                sequence_id=7,
                frontier_token_ids=tokens,
                prompt_token_count=len(tokens),
            )
            is not None
        )

    finalized = leader.finalize()
    assert len(finalized.installed) == 1
    assert finalized.installed[0].record.frontier_boundary_tokens == 8
    assert finalized.failed_sequence_ids == ()
    assert len(leader.registry) == 1
    leader.registry.check_invariants()


def test_a_pending_shard_dedupes_at_finalize_if_its_session_appeared():
    """The late gate: the table is re-asked AFTER the barrier, not cached.

    A decision taken at the commit boundary can be stale by the time finalize
    runs -- another install may have landed in between -- so the arena goes
    back through the rollback path instead of raising out of the install.
    """

    ranks, allocator = _group(group_size=2)
    leader = ranks[0]
    tokens = tuple(range(8))
    arena, _outcomes = _group_commit(ranks, allocator, tokens=tokens)
    assert leader.pending_sequence_ids() == (7,)

    # The session shows up between the shard write and the barrier.
    leader.registry.begin(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tokens,
        page_ids_by_group={0: [1, 2]},
        snapshot=KDASnapshotDescriptor(
            storage_handle=4242,
            owning_group_id=0,
            profile=leader.unit_layout.profile,
            boundary_tokens=len(tokens),
            unit_count=2,
        ),
    )

    finalized = leader.finalize()

    assert finalized.installed == ()
    assert finalized.failed_sequence_ids == ()
    assert finalized.deduped_sequence_ids == (7,)
    assert finalized.rolled_back_sequence_ids == (7,)
    # Rolled back, never retained, and never released as if it had been.
    assert allocator.rollbacks == [arena.pseudo_sid]
    assert allocator.retains == []
    assert allocator.releases == []
    assert leader.dedup_skips() == 1
    assert len(leader.registry) == 1


def test_recommitting_a_baseline_a_session_advanced_past_is_refused():
    """The asymmetry that broke: resolve is frontier-keyed, identity is not.

    A session that has advanced is invisible to ``resolve`` when the prompt is
    its ORIGINAL baseline -- the stored boundary is longer than the prompt --
    but its key still derives from exactly those tokens, which is how the old
    code reached ``registry.begin`` with a key the registry already held.
    """

    committer, allocator, reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    second = _commit(
        committer, tokens=range(12), pages={0: [1, 2, 3]}, sequence_id=9
    )
    assert second is not None and second.advanced is True

    again = _commit(committer, tokens=range(8), pages={0: [1, 2]}, sequence_id=11)

    assert again is None
    assert committer.skips()[SKIP_BOUNDARY_REGRESSION] == 1
    assert committer.refused_skips() == 1
    assert committer.dedup_skips() == 0
    # No third arena, no third copy, and the advanced record still stands.
    assert len(allocator.stores) == 2
    assert reader.calls == [7, 9]
    assert committer.registry.require(first.session_key) is second.record
    assert second.record.frontier_boundary_tokens == 12
    committer.registry.check_invariants()


def test_a_backwards_recommit_at_g_gt_1_refuses_without_a_traceback(caplog):
    """The 16-traceback case: one named WARNING line, arena rolled back."""

    ranks, allocator = _group(group_size=4)
    leader = ranks[0]
    _group_commit(ranks, allocator, tokens=tuple(range(8)))
    leader.finalize()
    _group_commit(ranks, allocator, tokens=tuple(range(12)), sequence_id=9)
    advanced = leader.finalize().installed[0]
    assert advanced.record.frontier_boundary_tokens == 12
    allocations_before = len(allocator.allocations)

    with caplog.at_level(logging.INFO):
        assert _reserve(leader, sequence_id=11, tokens=tuple(range(8))) is None

    refusals = [
        record
        for record in caplog.records
        if SKIP_BOUNDARY_REGRESSION in record.getMessage()
    ]
    assert len(refusals) == 1, [r.getMessage() for r in caplog.records]
    assert refusals[0].levelno == logging.WARNING
    # A named refusal, not a crash: no stack trace is attached to it.
    assert refusals[0].exc_info is None
    assert "advanced backwards" not in refusals[0].getMessage()
    assert "move the frontier backwards" in refusals[0].getMessage()

    # Nothing was allocated for it and the advanced record is untouched.
    assert len(allocator.allocations) == allocations_before
    finalized = leader.finalize()
    assert finalized.failed_sequence_ids == ()
    assert leader.registry.require(advanced.session_key) is advanced.record


def test_a_drifted_session_identity_is_refused_by_name(caplog):
    """Same boundary, different frontier under one session key.

    Reachable when the namespace digest or the token hashing drifts, so the two
    derivations of a session's identity stop agreeing. It must be a named
    refusal rather than a second record or an unhandled registry error.
    """

    committer, allocator, reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    # Advance the session to a DIFFERENT frontier of the SAME length: the key
    # still derives from the original baseline, but the frontier index does not
    # hold those tokens any more.
    committer.registry.advance(
        session_key=first.session_key,
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(100, 108)),
        page_ids_by_group={0: [1, 2]},
        snapshot=replace(first.record.snapshot, storage_handle=777),
    )

    with caplog.at_level(logging.INFO):
        again = _commit(
            committer, tokens=range(8), pages={0: [1, 2]}, sequence_id=9
        )

    assert again is None
    assert committer.skips()[SKIP_FRONTIER_DRIFT] == 1
    assert committer.refused_skips() == 1
    assert len(allocator.stores) == 1  # no arena for the refused commit
    assert reader.calls == [7]  # and no second D2H
    drift = [
        record
        for record in caplog.records
        if SKIP_FRONTIER_DRIFT in record.getMessage()
    ]
    assert len(drift) == 1
    assert drift[0].levelno == logging.WARNING
    assert drift[0].exc_info is None


def test_a_diverged_frontier_under_one_session_key_is_refused():
    """One session key, a stored frontier that is NOT a prefix of the commit.

    Unreachable through the registry's own API -- a session is born at the
    tokens its key derives from, and advancing backwards is refused -- so the
    state is installed directly here. The branch exists because the only
    alternative to naming this case is ``begin`` raising inside the install,
    which is the failure mode being fixed.
    """

    committer, allocator, reader = _committer()
    tokens = tuple(range(8))
    registry = committer.registry
    registry._install(
        registry._build_record(
            session_key=session_key_for_baseline(
                namespace_digest=NAMESPACE, baseline_token_ids=tokens
            ),
            namespace_digest=NAMESPACE,
            frontier_token_ids=(500, 501, 502, 503),
            page_ids_by_group={0: [1]},
            snapshot=KDASnapshotDescriptor(
                storage_handle=4321,
                owning_group_id=0,
                profile=committer.unit_layout.profile,
                boundary_tokens=4,
                unit_count=1,
            ),
        )
    )

    decision = committer.decide_install(
        namespace_digest=NAMESPACE, frontier_token_ids=tokens, sequence_id=7
    )
    assert decision.action == INSTALL_REFUSE
    assert decision.skip_reason == SKIP_FRONTIER_DIVERGED

    assert _commit(committer, tokens=tokens, pages={0: [1, 2]}) is None
    assert committer.skips()[SKIP_FRONTIER_DIVERGED] == 1
    assert allocator.stores == []
    assert reader.calls == []


def test_a_decision_that_does_not_install_cannot_reach_the_install():
    """The structural half of the fix: one gate, and the install obeys it."""

    committer, _allocator, _reader = _committer()
    first = _commit(committer, tokens=range(8), pages={0: [1, 2]})
    dedup = committer.decide_install(
        namespace_digest=NAMESPACE,
        frontier_token_ids=tuple(range(8)),
        sequence_id=7,
    )
    assert dedup.installs is False

    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        committer._install(
            decision=dedup,
            namespace_digest=NAMESPACE,
            tokens=tuple(range(8)),
            page_ids_by_group={0: [1, 2]},
            snapshot=first.record.snapshot,
            arena=first.arena,
            sequence_id=7,
        )
    assert "must never reach the frontier install" in str(excinfo.value)


def test_an_install_decision_cannot_carry_a_skip_reason():
    with pytest.raises(SnapshotArenaCorrupt):
        FrontierInstallDecision(
            action=INSTALL_BEGIN,
            session_key="k",
            boundary_tokens=8,
            skip_reason=SKIP_ALREADY_COMMITTED,
        )
    with pytest.raises(SnapshotArenaCorrupt):
        FrontierInstallDecision(
            action=INSTALL_DEDUP, session_key="k", boundary_tokens=8
        )
    with pytest.raises(SnapshotArenaCorrupt):
        FrontierInstallDecision(
            action=INSTALL_ADVANCE, session_key="k", boundary_tokens=8
        )


# ---------------------------------------------------------------------------
# The record's head-unit identity at construction
# ---------------------------------------------------------------------------


def test_a_committer_refuses_a_group_that_does_not_divide_the_unit_count():
    with pytest.raises(SnapshotArenaCorrupt) as excinfo:
        _committer(group_size=3, group_rank=0, unit_count=8, owns_registry=True)
    assert "not divisible by the attention group size 3" in str(excinfo.value)


def test_a_committer_refuses_a_unit_count_that_does_not_divide_the_heads():
    # The test profile is a 2-head shard of a 1-rank group: 5 units cannot
    # split 2 heads equally, and the refusal names the head count.
    with pytest.raises(KDASnapshotProfileInvalid) as excinfo:
        _committer(group_size=1, group_rank=0, unit_count=5)
    assert "does not divide the model's KDA head count" in str(excinfo.value)


def test_a_rank_owns_a_contiguous_span_of_units():
    from batchgen.prefix_reuse.trajectory_commit import rank_unit_window

    assert rank_unit_window(unit_count=8, group_size=2, group_rank=1) == (
        4, 5, 6, 7,
    )
    assert rank_unit_window(unit_count=8, group_size=8, group_rank=3) == (3,)
    assert rank_unit_window(unit_count=4, group_size=1, group_rank=0) == (
        0, 1, 2, 3,
    )
    with pytest.raises(SnapshotArenaCorrupt):
        rank_unit_window(unit_count=4, group_size=8, group_rank=0)


def test_a_committer_at_more_units_than_ranks_writes_its_whole_span():
    """g < U: one rank writes U/g unit windows, each its own page window.

    The split is a real tensor operation, so this test's reader hands back
    real uint8 tensors of the profile's chunk sizes.
    """

    import torch

    class _TensorReader:
        def __init__(self, profile):
            self.profile = profile

        def read_slot(self, sequence_id):
            return tuple(
                torch.arange(size, dtype=torch.int64).to(torch.uint8)
                for size in SnapshotLayout(profile=self.profile).chunk_bytes
            )

    profile = _profile()
    allocator = _ArenaAllocator()
    ranks = [
        TrajectoryFrontierCommitter(
            rank=group_rank,
            page_tokens=PAGE_TOKENS,
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            arena_allocator=allocator,
            snapshot_reader=_TensorReader(profile),
            group_size=2,
            group_rank=group_rank,
            unit_count=4,
            owns_registry=(group_rank == 0),
        )
        for group_rank in range(2)
    ]
    leader = ranks[0]
    assert leader.unit_indices == (0, 1)
    assert ranks[1].unit_indices == (2, 3)
    arena, _outcomes = _group_commit(ranks, allocator)
    assert arena.unit_count == 4
    # Every unit window was written exactly once, across the two ranks.
    written = sorted(write[1] for write in allocator.unit_writes)
    assert written == [0, 1, 2, 3]
    finalized = leader.finalize()
    assert len(finalized.installed) == 1
    assert finalized.installed[0].record.unit_count == 4
