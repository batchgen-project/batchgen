"""Unit tests for Runtime Feature (S11-H1): Post-restore Host KDA record release.

Verifies:
1. Idempotent ``KDARecordStore.release_records(...)`` for owned records,
   follower mirrors, duplicates, absent ids, and mixed batches.
2. Post-restore marker lifecycle:
   - ``PREFILLED -> restore -> release_restored_decode_records -> COMPLETED``
     frees Host KDA pages immediately at decode admission, zeroes
     ``seq.kda_record_pages``, makes completion ``kda_lifecycle.release_records``
     a 0-page no-op, and STILL raises ``KDARecordMissing`` on a genuine second
     completion release.
   - ``PREFILLED -> restore -> release -> EVICTED -> re-prefill -> restore #2``
     re-reserves cleanly and keeps eviction-benefit arithmetic (``BoundaryHandler``)
     exact with ``kda_record_pages == 0``.
   - ``PREFILLED -> COMPLETED`` (e.g. ``max_tokens=1``) still releases its Host
     KDA record pages at completion; mixed decoded + prefilled-only batches work.
   - ``ON_HOLD`` and ``d2p -> p2d`` preserve live GPU decode KDA slots so resume
     never touches the already-released Host KDA record.
   - Pool restart recovery (``release_restart_orphans``) never double-frees
     already-released decode records while still reclaiming orphaned prefill ones.
3. Multi-rank TP8 DMA race prevention:
   - 8 concurrent threads sharing one Host KV arena (rank 0 owner, ranks 1..7
     mirrors) where rank 5's async H2D DMA is delayed; rank 0 synchronizes its
     transfer event (never device-wide sync), blocks at the decode-group barrier
     until all 8 ranks' DMAs finish, and ONLY THEN frees the Host KV pages
     (which are poisoned immediately upon free to prove zero race).
   - CPU Gloo control-group wiring (``get_cpu_control_group``), fallback to
     default ``dist.barrier``, and clean non-distributed fallback.
   - DP>1 asymmetric group deadlock-freedom (Group 0 restores rows while Group 1
     restores empty ``()``; all ranks cross the world barrier and zero scalars).
4. Mid-decode async pipeline (``begin_restore_decode_states`` ->
   ``finish_restore_decode_states`` -> ``release_restored_decode_records``)
   plus abort safety.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import pytest
import torch

from batchgen.prefix_reuse import trajectory_commit, trajectory_restore
from batchgen.prefix_reuse.kda_record_map import (
    KDARecordMapGeometry,
    KDARecordSharedMap,
)
from batchgen.prefix_reuse.kda_record_store import (
    KDARecordMissing,
    KDARecordStore,
)
from batchgen.prefix_reuse.trajectory_commit import SnapshotLayout
from batchgen.worker import kda_lifecycle
from batchgen.worker.boundary import (
    BoundaryDecisionRequest,
    BoundaryHandler,
    BoundarySeqMeta,
)
from tests.unit import test_kda_record_store as kda
from tests.unit import test_kda_snapshot_direct_dma as dma_test
from tests.unit.test_kda_async_pipeline import (
    _DualStreamFakeCUDA,
    _make_dual_stream_torch,
)


def _make_seq_stub(uuid: str, gid: int, kda_record_pages: int = 414):
    return SimpleNamespace(
        uuid=uuid,
        global_idx=gid,
        kda_record_pages=kda_record_pages,
    )


# ---------------------------------------------------------------------------
# 1. KDARecordStore.release_records idempotency & batching
# ---------------------------------------------------------------------------


def test_store_release_records_is_idempotent_for_owner_mirror_duplicates_and_missing():
    arena = kda._PageArena(free_pages=1000)
    region = kda._region(capacity=32)
    owner_map = kda._shared_map(region, capacity=32)
    owner = kda._store(
        arena=arena,
        group_size=2,
        group_rank=0,
        full_chunks=kda._full_chunks(seed=11),
        shared_map=owner_map,
        rank=0,
    )
    follower = kda._store(
        arena=arena,
        group_size=2,
        group_rank=1,
        full_chunks=kda._full_chunks(seed=11),
        shared_map=KDARecordSharedMap(region, geometry=kda._map_geometry(32)),
        rank=1,
    )

    pages_per_seq = owner.record_pages
    before = arena.free_pages
    for sid in (10, 11):
        owner.reserve(sid)
        follower.adopt(owner.mirror_payload([sid]))
        owner.write_rank_units(sid, token_count=128)
        follower.write_rank_units(sid, token_count=128)
    owner.retain_written()
    assert arena.free_pages == before - 2 * pages_per_seq
    assert owner.is_record_owner(10) and not follower.is_record_owner(10)

    # Follower drops mirrors idempotently without touching Host KV pages or shared_map.
    assert follower.release_records([10, 10, 11, 999]) == 0
    assert follower.release_records([10, 11]) == 0
    assert not follower.has_record(10) and not follower.has_record(11)
    assert arena.free_pages == before - 2 * pages_per_seq
    assert set(owner_map.entries()) == {10, 11}

    # Owner releases once (deduplicating duplicates & ignoring absent 999).
    freed = owner.release_records([10, 10, 11, 999])
    assert freed == 2 * pages_per_seq
    assert arena.free_pages == before
    assert owner_map.entries() == {}
    assert not owner.has_record(10) and not owner.has_record(11)

    # Second release_records call is a 100% idempotent 0-page no-op.
    assert owner.release_records([10, 11]) == 0
    assert arena.free_pages == before


# ---------------------------------------------------------------------------
# 2. Full lifecycle transitions: decode release -> completion / eviction / re-prefill / ON_HOLD / restart
# ---------------------------------------------------------------------------


def test_decode_release_then_completion_is_noop_while_double_completion_still_raises():
    arena = kda._PageArena(free_pages=1000)
    full = kda._full_chunks(seed=21)
    writer = kda._StateWriter()
    store = kda._store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=writer,
    )
    pages_each = store.record_pages
    before = arena.free_pages

    # sid 1 enters decode; sid 2 completes at prefill end (never enters decode).
    for sid in (1, 2):
        store.reserve(sid)
        store.write_rank_units(sid, token_count=64)
    store.retain_written()
    assert arena.free_pages == before - 2 * pages_each

    seq1 = _make_seq_stub("u1", 1, kda_record_pages=pages_each)
    seq2 = _make_seq_stub("u2", 2, kda_record_pages=pages_each)

    restored = kda_lifecycle.restore_decode_states(
        store, [1], group_size=1, group_rank=0, rank=0
    )
    assert restored == (1,)
    freed_at_decode = kda_lifecycle.release_restored_decode_records(
        store,
        restored,
        group_size=1,
        world_size=1,
        rank=0,
        sequences=[seq1],
    )
    assert freed_at_decode == pages_each
    assert arena.free_pages == before - pages_each
    assert not store.has_record(1)
    assert store.was_released_after_restore(1)
    assert store.shared_map.get(1) is None
    assert seq1.kda_record_pages == 0
    assert seq2.kda_record_pages == pages_each

    # Mixed completion release: sid 1 was already released at decode entry (0 pages),
    # sid 2 was never restored (frees its full record_pages).
    freed_at_completion = kda_lifecycle.release_records(
        store, [1, 2], rank=0, where="completion host release"
    )
    assert freed_at_completion == pages_each
    assert arena.free_pages == before
    assert not store.was_released_after_restore(1)

    # A genuine second completion release bug STILL raises KDARecordMissing!
    with pytest.raises(KDARecordMissing):
        kda_lifecycle.release_records(
            store, [1], rank=0, where="completion host release"
        )
    with pytest.raises(KDARecordMissing):
        kda_lifecycle.release_records(
            store, [2], rank=0, where="completion host release"
        )


def test_eviction_after_decode_release_and_reprefill_roundtrip_plus_eviction_math():
    """EVICTED consumes post-restore marker (0 KDA pages), planner does not
    over-count kda_record_pages, and re-prefill reserves/restores/releases fresh."""
    arena = kda._PageArena(free_pages=1000)
    full1 = kda._full_chunks(seed=31)
    full2 = kda._full_chunks(seed=32)
    writer = kda._StateWriter()
    store = kda._store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full1,
        state_writer=writer,
    )
    pages_each = store.record_pages
    before = arena.free_pages

    # Cycle 1: prefill -> decode restore -> immediate Host KDA release.
    store.reserve(42)
    store.write_rank_units(42, token_count=100)
    store.retain_written()
    seq = _make_seq_stub("u42", 42, kda_record_pages=pages_each)

    restored = kda_lifecycle.restore_decode_states(
        store, [42], group_size=1, group_rank=0, rank=0
    )
    assert restored == (42,)
    assert (
        kda_lifecycle.release_restored_decode_records(
            store, restored, group_size=1, world_size=1, rank=0, sequences=[seq]
        )
        == pages_each
    )
    assert arena.free_pages == before
    assert seq.kda_record_pages == 0

    # Verify BoundaryHandler eviction-benefit math sees kda_record_pages == 0
    # (never over-counts the already-freed Host KDA pages!).
    req = BoundaryDecisionRequest(
        decode_uuids=("u42", "u_grow"),
        global_seq_state={
            "u42": {
                "decoded_length": 10,
                "current_context_length": 110,
                "gpu_pages_allocated": 2,
                "exclusive_gpu_pages": 2,
                "eos_reached": False,
                "rep_detected": False,
                "completed": False,
                "additional_pages_needed": 0,
                "assigned_rank": 0,
                "decode_dp_group": 0,
                "needs_host_growth": False,
                "host_growth_pages": 0,
                "host_pages_allocated": 4,
                "host_owned_pages": 4,
                "kda_record_pages": seq.kda_record_pages,  # 0!
                "host_token_capacity": 256,
                "kv_token_budget": 1024,
                "prompt_length": 100,
                "reentry_decoded_baseline": 0,
                "max_decode_length": 1024,
                "original_max_decode_length": 1024,
                "total_decoded_before_eviction": 0,
            },
            "u_grow": {
                "decoded_length": 10,
                "current_context_length": 110,
                "gpu_pages_allocated": 2,
                "exclusive_gpu_pages": 2,
                "eos_reached": False,
                "rep_detected": False,
                "completed": False,
                "additional_pages_needed": 0,
                "assigned_rank": 0,
                "decode_dp_group": 0,
                "needs_host_growth": True,
                "host_growth_pages": 6,  # Needs 6 pages; free=0, u42 only has 4 owned (NOT 4+414)!
                "host_pages_allocated": 4,
                "host_owned_pages": 4,
                "kda_record_pages": 0,
                "host_token_capacity": 256,
                "kv_token_budget": 1024,
                "prompt_length": 100,
                "reentry_decoded_baseline": 0,
                "max_decode_length": 1024,
                "original_max_decode_length": 1024,
                "total_decoded_before_eviction": 0,
            },
        },
        global_candidate_info={},
        per_rank_free=(100,),
        per_rank_total=(200,),
        chunk_size=128,
        per_node_host_stats=({"node_id": 0, "num_free_pages": 0, "num_total_pages": 100},),
        seq_meta={
            "u42": BoundarySeqMeta(42, 0, 110, 256, 4),
            "u_grow": BoundarySeqMeta(43, 0, 110, 256, 4),
        },
        world_size=1,
        num_gpus_per_node=1,
        enable_host_kv_eviction=True,
    )
    decisions = BoundaryHandler.compute_decisions(req)
    # With kda_record_pages == 0 (truthful after post-restore release), u42's
    # eviction benefit is only 4/110 while u_grow's is (4+6)/110 = 10/110, so
    # the planner evicts u_grow directly instead of falsely thinking evicting
    # u42 alone would free 4 + pages_each pages!
    assert decisions.host_evicted_uuids == ["u_grow"]
    assert decisions.host_planned_free_pages == {0: 4}

    # Host growth eviction releases 0 KDA pages and frees live GPU KDA slot.
    assert (
        kda_lifecycle.release_records(
            store, [42], rank=0, where="host growth eviction"
        )
        == 0
    )
    writer.release_slot(42)
    assert not writer.has_slot(42)

    # Cycle 2: re-prefill evicted sid 42 with new state -> restore -> release -> complete.
    store._snapshot_reader = kda._SnapshotReader(full2, kda._full_profile())
    store.reserve(42)
    seq.kda_record_pages = pages_each
    store.write_rank_units(42, token_count=150)
    store.retain_written()
    assert arena.free_pages == before - pages_each

    restored2 = kda_lifecycle.restore_decode_states(
        store, [42], group_size=1, group_rank=0, rank=0
    )
    assert restored2 == (42,)
    assert writer.written[42] == kda._chunk_bytes(full2)
    assert (
        kda_lifecycle.release_restored_decode_records(
            store, restored2, group_size=1, world_size=1, rank=0, sequences=[seq]
        )
        == pages_each
    )
    assert arena.free_pages == before
    assert seq.kda_record_pages == 0
    assert (
        kda_lifecycle.release_records(
            store, [42], rank=0, where="completion host release"
        )
        == 0
    )


def test_onhold_and_d2p_p2d_keep_live_gpu_slot_and_never_reread_released_host_record():
    """ON_HOLD and d2p->p2d retain the GPU decode KDA slot, so resuming decode
    skips Host KDA restore completely even though the Host KDA record is gone."""
    arena = kda._PageArena(free_pages=1000)
    full = kda._full_chunks(seed=41)
    writer = kda._StateWriter()
    store = kda._store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=writer,
    )
    store.reserve(77)
    store.write_rank_units(77, token_count=96)
    store.retain_written()
    seq = _make_seq_stub("u77", 77, kda_record_pages=store.record_pages)

    # First decode entry restores & frees Host KDA record.
    restored = kda_lifecycle.restore_decode_states(
        store, [77], group_size=1, group_rank=0, rank=0
    )
    assert restored == (77,)
    kda_lifecycle.release_restored_decode_records(
        store, restored, group_size=1, world_size=1, rank=0, sequences=[seq]
    )
    assert not store.has_record(77)
    assert writer.has_slot(77)
    assert seq.kda_record_pages == 0

    # Simulate decode advancing live GPU state, then ON_HOLD and d2p->p2d
    # (GPU slot stays alive, Host KDA record remains absent).
    writer.written[77] = b"evolved-live-decode-state"

    # Resume from ON_HOLD / p2d: begin_restore_decode_states & restore_decode_states
    # MUST skip sid 77 cleanly without touching Host KDA record!
    assert (
        kda_lifecycle.begin_restore_decode_states(
            store, [77], group_size=1, group_rank=0, rank=0
        )
        is None
    )
    resumed = kda_lifecycle.restore_decode_states(
        store, [77], group_size=1, group_rank=0, rank=0
    )
    assert resumed == ()
    assert (
        kda_lifecycle.release_restored_decode_records(
            store, resumed, group_size=1, world_size=1, rank=0, sequences=[seq]
        )
        == 0
    )
    assert writer.written[77] == b"evolved-live-decode-state"

    # Also verify kda_state_pool_decision preserves live decode pools across rebuilds
    # and refuses any config change while live_sequences > 0.
    from batchgen.models.moonshotai.kimi_linear.wrappers import (
        kda_state_pool_decision,
    )

    cfg = SimpleNamespace(num_slots=512, num_heads=12)
    assert (
        kda_state_pool_decision(
            existing_config=cfg,
            existing_device=torch.device("cpu"),
            live_sequences=1,
            wanted_config=cfg,
            wanted_device=torch.device("cpu"),
        )
        == "reuse"
    )
    with pytest.raises(RuntimeError, match="still hold state"):
        kda_state_pool_decision(
            existing_config=cfg,
            existing_device=torch.device("cpu"),
            live_sequences=1,
            wanted_config=SimpleNamespace(num_slots=512, num_heads=96),
            wanted_device=torch.device("cpu"),
        )


def test_restart_orphan_sweep_never_double_frees_post_restore_released_records():
    region = kda._region(capacity=16)
    arena = kda._PageArena(free_pages=1000)
    before = arena.free_pages
    store = kda._store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=kda._full_chunks(seed=51),
        shared_map=kda._shared_map(region, capacity=16),
    )
    pages_each = store.record_pages

    # sid 10: restored to decode & Host KDA record released.
    # sid 11: still PREFILLED (Host KDA record still retained in shared_map).
    for sid in (10, 11):
        store.reserve(sid)
        store.write_rank_units(sid, token_count=64)
    store.retain_written()
    restored = kda_lifecycle.restore_decode_states(
        store, [10], group_size=1, group_rank=0, rank=0
    )
    kda_lifecycle.release_restored_decode_records(
        store, restored, group_size=1, world_size=1, rank=0
    )
    assert arena.free_pages == before - pages_each

    # Simulated pool crash + restart recovery sweep.
    recovery_map = KDARecordSharedMap(region, geometry=kda._map_geometry(16))
    reclaimed = kda_lifecycle.release_restart_orphans(
        recovery_map, arena, live_sequence_ids=(), rank=0
    )
    assert reclaimed == pages_each  # ONLY sid 11!
    assert arena.free_pages == before
    assert recovery_map.entries() == {}


# ---------------------------------------------------------------------------
# 3. Multi-rank TP8 DMA race prevention + CPU Gloo barrier + DP>1 safety
# ---------------------------------------------------------------------------


def test_tp8_concurrent_restore_blocks_owner_free_until_all_8_ranks_finish_dma(
    monkeypatch,
):
    """Real 8-thread TP8 race test: rank 5's H2D DMA event is delayed while
    rank 0 finishes immediately. Host pages are poisoned immediately on free.
    Rank 0 MUST wait for rank 5's event + 8-rank barrier before freeing, and
    all 8 ranks must restore 100% bit-exact shards with zero device-wide sync."""
    monkeypatch.setitem(kda.__dict__, "UNIT_COUNT", 8)
    full = replace(kda._full_profile(), num_heads=96, conv_dim=96 * 4)
    full_layout = SnapshotLayout(profile=full)
    full_chunks = tuple(
        torch.randint(0, 256, (sz,), dtype=torch.uint8)
        for sz in full_layout.chunk_bytes
    )
    expected_units = trajectory_commit.split_chunks_into_units(
        full_chunks, profile=full, unit_count=8
    )

    page_bytes = 4096
    record_pages = kda.record_page_count(
        rank_profile=full,
        group_size=1,
        unit_count=8,
        host_page_bytes_all_layers=page_bytes,
    )
    # Build a thread-safe byte-backed shared Host KV arena that POISONS freed
    # pages immediately upon release — any rank reading after free gets 0xEE!
    arena_lock = Lock()

    class _PoisonOnFreeArena:
        def __init__(self, num_pages: int):
            self.pages = {p: bytearray(page_bytes) for p in range(num_pages)}
            self.free_list = list(range(num_pages))
            self.free_pages = num_pages
            self._next_sid = -1
            self.released_count = 0

        def allocate(self, *, page_count: int, unit_count: int = 1):
            from batchgen.prefix_reuse.trajectory_commit import SnapshotArena

            with arena_lock:
                pids = tuple(self.free_list.pop(0) for _ in range(page_count))
                self.free_pages -= page_count
                sid = self._next_sid
                self._next_sid -= 1
            return SnapshotArena(
                storage_handle=0,
                pseudo_sid=sid,
                page_ids_by_group={0: pids},
                pages_per_group=page_count,
                capacity_bytes=page_count * page_bytes,
                payload_bytes=0,
                unit_count=unit_count,
            )

        def write_unit(self, arena_obj, *, unit_index: int, chunks) -> int:
            window = arena_obj.unit_window(unit_index)[0]
            data = kda._chunk_bytes(chunks)
            for idx, p in enumerate(window):
                seg = data[idx * page_bytes : (idx + 1) * page_bytes]
                if not seg:
                    break
                self.pages[p][: len(seg)] = seg
            return len(data)

        def retain(self, arena_obj):
            return arena_obj

        def release(self, arena_obj):
            with arena_lock:
                for p in arena_obj.page_ids_by_group[0]:
                    # Immediately poison every byte of every freed page!
                    self.pages[p][:] = bytes([0xEE]) * page_bytes
                    self.free_list.append(p)
                self.free_pages += arena_obj.pages_per_group
                self.released_count += 1
            return {0: arena_obj.pages_per_group}

        def rollback(self, arena_obj):
            return self.release(arena_obj)

        def read_into(self, arena_obj, *, layout, unit_index: int = 0, destination):
            window = arena_obj.unit_window(unit_index)[0]
            blob = b"".join(bytes(self.pages[p]) for p in window)
            needed = int(layout.total_bytes)
            destination[:needed].copy_(
                torch.frombuffer(bytearray(blob[:needed]), dtype=torch.uint8)
            )
            return needed

    arena = _PoisonOnFreeArena(num_pages=record_pages * 4)
    geom = KDARecordMapGeometry(
        capacity=8,
        group_ids=(0,),
        pages_per_group=record_pages,
        unit_count=8,
        host_page_bytes_all_layers=page_bytes,
    )
    region = bytearray(KDARecordSharedMap.required_bytes(geom))

    # Build 8 per-rank stores with deferred H2D copy on rank 5's done_event.
    rank0_at_barrier = Event()
    release_rank5_dma = Event()
    rank5_dma_done = Event()
    device_sync_called = []

    class _DeferredDMAWriter:
        """Simulates async GPU copy-stream DMA that reads Host pages only when
        done_event.synchronize() completes (so premature free poisons the read!)."""

        def __init__(self, rank: int, delay: bool):
            self.rank = rank
            self.delay = delay
            self.slots: dict[int, int] = {}
            self.restored_bytes: dict[int, bytes] = {}
            self.ev_sync_calls = 0

        def has_slot(self, sid: int) -> bool:
            return int(sid) in self.slots

        def allocate_slot(self, sid: int) -> int:
            self.slots[int(sid)] = 0
            return 0

        def release_slot(self, sid: int) -> None:
            self.slots.pop(int(sid), None)

        def begin_restore_sequences(
            self, sids, *, unit_profile, unit_indices, read_unit_into, direct_target=None
        ):
            layout = SnapshotLayout(profile=unit_profile)
            writer = self

            class _CopyEvent:
                def synchronize(self_ev):
                    writer.ev_sync_calls += 1
                    if writer.delay:
                        # Prove rank 0 is already waiting at the barrier while
                        # rank 5's DMA is still reading the Host KV pages!
                        assert rank0_at_barrier.wait(5), "rank 0 did not reach barrier"
                        assert arena.released_count == 0, (
                            "DATA RACE: rank 0 freed Host KDA pages while rank 5 DMA was in flight!"
                        )
                        assert release_rank5_dma.wait(5)
                    # Perform the actual Host-page DMA read right here before completion!
                    scratch = torch.empty(layout.total_bytes, dtype=torch.uint8)
                    for sid in sids:
                        parts = []
                        for u in unit_indices:
                            read_unit_into(sid, u, scratch)
                            parts.append(bytes(scratch.numpy().tobytes()))
                        writer.restored_bytes[int(sid)] = b"".join(parts)
                    if writer.delay:
                        rank5_dma_done.set()

            return SimpleNamespace(
                sequence_ids=tuple(sids),
                done_event=_CopyEvent(),
                outcomes=tuple((0, layout.total_bytes * len(unit_indices)) for _ in sids),
            )

        def finish_restore_sequences(self, handle):
            # GPU-GPU compute_stream.wait_event only; Host DMA still in flight!
            return len(handle.sequence_ids)

    stores: list[KDARecordStore] = []
    writers: list[_DeferredDMAWriter] = []
    seqs: list[SimpleNamespace] = []
    for r in range(8):
        w = _DeferredDMAWriter(rank=r, delay=(r == 5))
        writers.append(w)
        s = KDARecordStore(
            rank=r,
            group_size=1,
            group_rank=0,
            unit_count=8,
            rank_profile=full,
            host_page_bytes_all_layers=page_bytes,
            arena_allocator=arena,
            arena_reader=arena,
            snapshot_reader=kda._SnapshotReader(full_chunks, full),
            state_writer=w,
            shared_map=KDARecordSharedMap(region, geometry=geom),
        )
        stores.append(s)
        seqs.append(_make_seq_stub("u7", 7, kda_record_pages=record_pages))

    before = arena.free_pages
    stores[0].reserve(7)
    mirror = stores[0].mirror_payload([7])
    for r in range(1, 8):
        stores[r].adopt(mirror)
    stores[0].write_rank_units(7, token_count=128)
    for r in range(1, 8):
        stores[r].mark_external_written(7, 128)
    stores[0].retain_written()
    assert arena.free_pages == before - record_pages

    monkeypatch.setattr(
        torch.cuda,
        "synchronize",
        lambda *_a, **_kw: device_sync_called.append(True),
    )

    tp_barrier = Barrier(8, timeout=5)

    def run_rank(r: int):
        restored = kda_lifecycle.restore_decode_states(
            stores[r], [7], group_size=8, group_rank=r, rank=r
        )
        assert restored == (7,)

        def _rank_barrier():
            if r == 0:
                rank0_at_barrier.set()
                release_rank5_dma.set()
            tp_barrier.wait()

        return kda_lifecycle.release_restored_decode_records(
            stores[r],
            restored,
            group_size=8,
            world_size=8,
            rank=r,
            sequences=[seqs[r]],
            barrier_fn=_rank_barrier,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run_rank, range(8)))

    assert rank5_dma_done.is_set()
    # Zero full device syncs; every rank synced its own transfer event once.
    assert device_sync_called == []
    assert all(w.ev_sync_calls == 1 for w in writers)
    # Exactly rank 0 freed the record pages once; followers returned 0.
    assert results == [record_pages] + [0] * 7
    assert arena.released_count == 1
    assert arena.free_pages == before
    assert all(not s.has_record(7) for s in stores)
    assert all(seq.kda_record_pages == 0 for seq in seqs)
    # Every rank restored its exact non-poisoned head unit shard!
    for r in range(8):
        assert writers[r].restored_bytes[7] == kda._chunk_bytes(expected_units[r])


def test_release_restored_decode_records_uses_cpu_gloo_barrier_and_dp_asymmetric_safe():
    """Verify CPU Gloo control group is used for TP>1 barriers, fallback works
    when not distributed, and DP>1 ranks with empty local restored_sids still
    enter the world-wide barrier and zero seq.kda_record_pages without deadlock."""
    fake_gloo = object()
    barrier_calls = []

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        new_group=lambda ranks, backend: (
            fake_gloo if backend == "gloo" and len(ranks) == 16 else None
        ),
        barrier=lambda group=None: barrier_calls.append(group),
    )

    arena = kda._PageArena(free_pages=1000)
    store = kda._store(
        arena=arena, group_size=1, group_rank=0, full_chunks=kda._full_chunks(seed=61)
    )
    seq_remote = _make_seq_stub("u_remote", 500, kda_record_pages=store.record_pages)

    # DP group 1 rank has EMPTY restored_sids=() while world_size=16, group_size=8:
    # MUST still enter the CPU Gloo barrier and zero seq_remote.kda_record_pages!
    freed = kda_lifecycle.release_restored_decode_records(
        store,
        (),
        group_size=8,
        world_size=16,
        rank=8,
        sequences=[seq_remote],
        dist_mod=fake_dist,
    )
    assert freed == 0
    assert barrier_calls == [fake_gloo]
    assert seq_remote.kda_record_pages == 0

    # Fallback when dist is initialized but new_group is absent -> default barrier().
    default_barriers = []
    fake_dist_no_gloo = SimpleNamespace(
        is_initialized=lambda: True,
        barrier=lambda group=None: default_barriers.append(group),
    )
    kda_lifecycle.release_restored_decode_records(
        store,
        (),
        group_size=8,
        world_size=8,
        rank=0,
        dist_mod=fake_dist_no_gloo,
    )
    assert default_barriers == [None]

    # Clean fallback when not distributed -> zero barrier calls, still releases!
    uninit_dist = SimpleNamespace(
        is_initialized=lambda: False,
        barrier=lambda *a, **kw: pytest.fail("must not call barrier when uninitialized"),
    )
    store.reserve(90)
    store.write_rank_units(90, token_count=32)
    store.retain_written()
    seq90 = _make_seq_stub("u90", 90, kda_record_pages=store.record_pages)
    assert (
        kda_lifecycle.release_restored_decode_records(
            store,
            (90,),
            group_size=8,
            world_size=8,
            rank=0,
            sequences=[seq90],
            dist_mod=uninit_dist,
        )
        == store.record_pages
    )
    assert seq90.kda_record_pages == 0


# ---------------------------------------------------------------------------
# 4. Mid-decode async pipeline (begin -> finish -> release) & abort safety
# ---------------------------------------------------------------------------


def test_mid_decode_async_restore_captures_done_event_and_releases_without_stream_sync(
    monkeypatch,
):
    monkeypatch.setattr(
        trajectory_commit,
        "_dma_kda_snapshot_pages_batch",
        lambda buf, bases, pbytes, pcounts, pids, ulen, *, to_host: (
            dma_test._reference_plan_and_copy(
                buf, bases, pbytes, pcounts, pids, ulen, to_host=to_host
            )
            or True
        ),
    )
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    src_mgr = kda._state_manager(profile, 8, "kv")
    dst_mgr = kda._state_manager(profile, 8, "kv")
    for sid in (10, 11):
        slot = src_mgr.allocate_state_item(sid)
        src_mgr.get_recurrent_tensors()[:, slot].fill_(float(sid))

    snap_reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: src_mgr, profile=profile, torch_module=torch
    )
    restore_cuda = _DualStreamFakeCUDA(aux_name="unpack")
    monkeypatch.setattr(
        trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_restore, "_copy_kda_rows_from_host", lambda src, dst: dst.copy_(src)
    )
    writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_mgr,
        profile=profile,
        torch_module=_make_dual_stream_torch(restore_cuda),
    )
    store, arena_pages, *_ = dma_test._build_dual_group_host_store(
        profile=profile,
        unit_count=4,
        snapshot_reader=snap_reader,
        state_writer=writer,
    )
    for sid in (10, 11):
        store.reserve(sid)
    store.write_rank_units_batch([(10, 64), (11, 64)])
    store.retain_written()
    pages_each = store.record_pages

    # Launch async restore at boundary t-1 (`ll`), then abort -> record MUST stay intact!
    aborted = kda_lifecycle.begin_restore_decode_states(
        store, [10], group_size=1, group_rank=0, rank=0
    )
    assert aborted is not None
    kda_lifecycle.abort_restore_decode_states(aborted)
    assert store.has_record(10)
    assert store.last_restore_done_event is None

    # Now launch real async restore at `ll`, finish at `fin`, and release Host KDA records.
    restore_cuda.trace.clear()
    pending = kda_lifecycle.begin_restore_decode_states(
        store, [10, 11], group_size=1, group_rank=0, rank=0
    )
    assert pending is not None
    assert (
        kda_lifecycle.finish_restore_decode_states(
            SimpleNamespace(facts=SimpleNamespace(rank=0)), pending
        )
        == 2
    )
    assert pending.done_event is not None
    assert store.last_restore_done_event is pending.done_event
    # finish_restore_decode_states itself keeps zero CPU sync.
    assert not any(op[0] in ("sync", "ev_sync") for op in restore_cuda.trace)

    seqs = [
        _make_seq_stub("u10", 10, kda_record_pages=pages_each),
        _make_seq_stub("u11", 11, kda_record_pages=pages_each),
    ]
    freed = kda_lifecycle.release_restored_decode_records(
        store,
        pending.sequence_ids,
        group_size=1,
        world_size=1,
        rank=0,
        done_event=pending.done_event,
        sequences=seqs,
    )
    assert freed == 2 * pages_each
    assert not store.has_record(10) and not store.has_record(11)
    assert store.last_restore_done_event is None
    assert all(s.kda_record_pages == 0 for s in seqs)
    # Exactly ONE event sync on restore_done, ZERO stream/device syncs!
    assert sum(1 for op in restore_cuda.trace if op[0] == "ev_sync") == 1
    assert not any(op[0] == "sync" for op in restore_cuda.trace)

    # Subsequent completion release is a 0-page no-op.
    assert (
        kda_lifecycle.release_records(
            store, [10, 11], rank=0, where="completion host release"
        )
        == 0
    )
    writer._restore_transfer.close()
