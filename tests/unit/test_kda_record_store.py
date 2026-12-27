"""Contract tests for the per-sequence KDA record store (host-record path).

Pure CPU. Only the two injected boundaries are faked -- the Host-page arena
(backed by real bytes, so round-trips are byte-accurate) and the GPU slot
reader/writer -- so the unit split/merge math, the page arithmetic
(``FrontierCharge``), the lifecycle ordering and every named refusal under
test are the real objects.

What these tests defend (the approved seam's four anti-properties):
* NO alignment requirement: a record written at an arbitrary ("unaligned")
  true token count is stored and readable -- where the frontier committer's
  ``commit_tokens`` would return 0 and skip;
* NO dedup: identity is the global sequence id, one record per sequence;
* NO gate: the store exists without any prefix-cache flag (nothing here
  touches one);
* NO capacity skip: the pages are reserved at admission; the only capacity
  outcome is the NAMED admission refusal, and a later write/restore failure
  is a hard error.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event, current_thread

import pytest
import torch

from batchgen.prefix_reuse import trajectory_commit, trajectory_restore
from batchgen.prefix_reuse.kda_record_map import (
    KDARecordMapFull,
    KDARecordMapGeometry,
    KDARecordMapLayoutMismatch,
    KDARecordSharedMap,
)
from batchgen.prefix_reuse.kda_record_store import (
    KDARecordMissing,
    KDARecordReservationUnavailable,
    KDARecordStateInvalid,
    KDARecordStore,
    record_page_count,
)
from batchgen.prefix_reuse.trajectory_commit import (
    SnapshotArenaUnavailable,
    SnapshotLayout,
    merge_unit_chunks,
    split_chunks_into_units,
)
from batchgen.prefix_reuse.trajectory_frontier import (
    FrontierCharge,
    KDASnapshotProfile,
    unit_profile,
)
from batchgen.worker import kda_lifecycle

HOST_PAGE_BYTES = 128
UNIT_COUNT = 4


def _full_profile() -> KDASnapshotProfile:
    """The WHOLE model's state geometry (the G==1 shard)."""

    return KDASnapshotProfile(
        num_kda_layers=2,
        num_heads=8,
        head_dim=4,
        conv_dim=32,
        conv_width=3,
        recurrent_element_bytes=4,
        conv_element_bytes=2,
    )


def _shard_profile(group_size: int) -> KDASnapshotProfile:
    from dataclasses import replace

    full = _full_profile()
    return replace(
        full,
        num_heads=full.num_heads // group_size,
        conv_dim=full.conv_dim // group_size,
    )


def _full_chunks(seed: int = 0) -> tuple:
    torch.manual_seed(seed)
    sizes = SnapshotLayout(profile=_full_profile()).chunk_bytes
    return tuple(
        torch.randint(0, 256, (size,), dtype=torch.uint8) for size in sizes
    )


def _shard_chunks(full_chunks, group_size: int, group_rank: int) -> tuple:
    """Rank ``group_rank``'s head shard of the full state, as flat uint8."""

    shards = split_chunks_into_units(
        full_chunks, profile=_full_profile(), unit_count=group_size
    )
    return shards[group_rank]


def _chunk_bytes(chunks) -> bytes:
    return b"".join(
        bytes(chunk.reshape(-1).view(torch.uint8).numpy().tobytes())
        for chunk in chunks
    )


class _PageArena:
    """Byte-backed Host-page arena shared by every rank's store.

    Implements the allocator and reader boundaries with the REAL byte
    semantics: a unit window is a whole number of pages, written from offset
    0 in chunk order, read back the same way (one KV group, like the Kimi
    deployment).
    """

    def __init__(self, *, free_pages: int = 10_000):
        self.pages: dict[int, bytearray] = {}
        self.free_pages = int(free_pages)
        self._next_page = 100
        self._next_sid = -1
        self.retained: list[int] = []
        self.released: list[int] = []
        self.rolled_back: list[int] = []

    # -- allocator boundary -------------------------------------------------

    def allocate(self, *, page_count: int, unit_count: int = 1):
        from batchgen.prefix_reuse.trajectory_commit import SnapshotArena

        if int(page_count) > self.free_pages:
            raise SnapshotArenaUnavailable(
                f"Host KV pool could not supply {page_count} page(s): "
                f"{self.free_pages} free"
            )
        self.free_pages -= int(page_count)
        page_ids = []
        for _ in range(int(page_count)):
            self.pages[self._next_page] = bytearray(HOST_PAGE_BYTES)
            page_ids.append(self._next_page)
            self._next_page += 1
        sid = self._next_sid
        self._next_sid -= 1
        return SnapshotArena(
            storage_handle=0,
            pseudo_sid=sid,
            page_ids_by_group={0: tuple(page_ids)},
            pages_per_group=int(page_count),
            capacity_bytes=int(page_count) * HOST_PAGE_BYTES,
            payload_bytes=0,
            unit_count=int(unit_count),
        )

    def write_unit(self, arena, *, unit_index: int, chunks) -> int:
        window = arena.unit_window(int(unit_index))[0]
        data = _chunk_bytes(chunks)
        capacity = arena.pages_per_unit * HOST_PAGE_BYTES
        assert len(data) <= capacity, "unit payload exceeds its window"
        for index, page in enumerate(window):
            segment = data[index * HOST_PAGE_BYTES:(index + 1) * HOST_PAGE_BYTES]
            if not segment:
                break
            self.pages[page][: len(segment)] = segment
        return len(data)

    def retain(self, arena):
        self.retained.append(int(arena.pseudo_sid))
        return arena

    def release(self, arena):
        self.released.append(int(arena.pseudo_sid))
        self.free_pages += int(arena.pages_per_group)
        return {0: int(arena.pages_per_group)}

    def rollback(self, arena):
        self.rolled_back.append(int(arena.pseudo_sid))
        self.free_pages += int(arena.pages_per_group)

    # -- reader boundary ----------------------------------------------------

    def read(self, arena, *, layout, unit_index: int = 0):
        window = arena.unit_window(int(unit_index))[0]
        blob = b"".join(bytes(self.pages[page]) for page in window)
        return tuple(
            torch.frombuffer(
                bytearray(blob[offset: offset + size]), dtype=torch.uint8
            )
            for offset, size in zip(layout.chunk_offsets, layout.chunk_bytes)
        )

    def read_into(self, arena, *, layout, unit_index: int = 0, destination):
        window = arena.unit_window(int(unit_index))[0]
        blob = b"".join(bytes(self.pages[page]) for page in window)
        needed = int(layout.total_bytes)
        assert int(destination.numel()) >= needed
        destination[:needed].copy_(
            torch.frombuffer(bytearray(blob[:needed]), dtype=torch.uint8)
        )
        return needed


class _SnapshotReader:
    """The D2H boundary: hands back this rank's live shard chunks."""

    def __init__(self, chunks, profile):
        self._chunks = chunks
        self._profile = profile

    def write_prefill_wave(self, sequence_ids, *, unit_count, write_units):
        units = split_chunks_into_units(
            self._chunks, profile=self._profile, unit_count=unit_count
        )
        for sid in sequence_ids:
            write_units(sid, units)


class _StateWriter:
    """The H2D / slot boundary: captures what a restore binds."""

    def __init__(self):
        self.slots: dict[int, int] = {}
        self.written: dict[int, bytes] = {}
        self._next_slot = 0
        self.released: list[int] = []

    def has_slot(self, sequence_id: int) -> bool:
        return int(sequence_id) in self.slots

    def allocate_slot(self, sequence_id: int) -> int:
        slot = self.slots.setdefault(int(sequence_id), self._next_slot)
        if slot == self._next_slot:
            self._next_slot += 1
        return slot

    def release_slot(self, sequence_id: int) -> None:
        self.released.append(int(sequence_id))
        self.slots.pop(int(sequence_id), None)

    def write_slot(self, sequence_id: int, chunks):
        data = _chunk_bytes(chunks)
        self.written[int(sequence_id)] = data
        return self.slots[int(sequence_id)], len(data)

    def write_restore_wave(
        self, sequence_ids, *, unit_profile, unit_indices, read_unit_into
    ):
        layout = SnapshotLayout(profile=unit_profile)
        scratch = torch.empty(layout.total_bytes, dtype=torch.uint8)
        outcomes = []
        for sid in sequence_ids:
            unit_chunks = []
            for unit_index in unit_indices:
                read_unit_into(sid, unit_index, scratch)
                unit_chunks.append(
                    tuple(
                        scratch[offset : offset + size].clone()
                        for offset, size in zip(
                            layout.chunk_offsets, layout.chunk_bytes
                        )
                    )
                )
            chunks = merge_unit_chunks(unit_chunks, unit_profile=unit_profile)
            outcomes.append(self.write_slot(sid, chunks))
        return tuple(outcomes)


def _record_pages() -> int:
    """The model constant every map geometry and store must agree on."""

    return record_page_count(
        rank_profile=_full_profile(),
        group_size=1,
        unit_count=UNIT_COUNT,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
    )


def _map_geometry(capacity: int = 32) -> KDARecordMapGeometry:
    return KDARecordMapGeometry(
        capacity=capacity,
        group_ids=(0,),
        pages_per_group=_record_pages(),
        unit_count=UNIT_COUNT,
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
    )


def _region(capacity: int = 32) -> bytearray:
    """A fresh 'shared region' for the durable map (what outlives stores)."""

    return bytearray(KDARecordSharedMap.required_bytes(_map_geometry(capacity)))


def _shared_map(region=None, *, capacity: int = 32) -> KDARecordSharedMap:
    region = _region(capacity) if region is None else region
    return KDARecordSharedMap(region, geometry=_map_geometry(capacity))


def _store(
    *,
    arena: _PageArena,
    group_size: int,
    group_rank: int,
    full_chunks=None,
    state_writer=None,
    snapshot_reader=None,
    shared_map=None,
    rank=None,
) -> KDARecordStore:
    chunks = (
        _shard_chunks(full_chunks, group_size, group_rank)
        if full_chunks is not None
        else ()
    )
    return KDARecordStore(
        rank=group_rank if rank is None else rank,
        group_size=group_size,
        group_rank=group_rank,
        unit_count=UNIT_COUNT,
        rank_profile=_shard_profile(group_size),
        host_page_bytes_all_layers=HOST_PAGE_BYTES,
        arena_allocator=arena,
        arena_reader=arena,
        snapshot_reader=snapshot_reader or _SnapshotReader(
            chunks, _shard_profile(group_size)
        ),
        state_writer=state_writer or _StateWriter(),
        shared_map=shared_map if shared_map is not None else _shared_map(),
    )


# ---------------------------------------------------------------------------
# Page arithmetic
# ---------------------------------------------------------------------------


def test_record_pages_is_the_frontier_charge_constant():
    arena = _PageArena()
    store = _store(arena=arena, group_size=2, group_rank=0)
    unit_bytes = SnapshotLayout(
        profile=store.unit_layout.profile
    ).total_bytes
    expected = UNIT_COUNT * (-(-unit_bytes // HOST_PAGE_BYTES))
    assert store.record_pages == expected
    assert (
        store.record_pages
        == FrontierCharge(
            page_count=0,
            host_page_bytes_all_layers=HOST_PAGE_BYTES,
            snapshot_bytes=unit_bytes,
            unit_count=UNIT_COUNT,
        ).arena_host_pages
    )


def test_reserve_takes_exactly_record_pages_and_rollback_returns_them():
    arena = _PageArena(free_pages=1000)
    store = _store(arena=arena, group_size=1, group_rank=0)
    before = arena.free_pages
    store.reserve(7)
    assert arena.free_pages == before - store.record_pages
    assert store.has_record(7) and not store.is_written(7)
    rolled = store.rollback_reserved([7, 8])
    assert rolled == (7,)
    assert arena.free_pages == before
    assert not store.has_record(7)


def test_admission_reservation_is_refused_by_name_when_pool_cannot_hold_it():
    arena = _PageArena(free_pages=0)
    store = _store(arena=arena, group_size=1, group_rank=0)
    with pytest.raises(KDARecordReservationUnavailable) as excinfo:
        store.reserve(42)
    assert "sequence 42" in str(excinfo.value)
    assert str(store.record_pages) in str(excinfo.value)
    assert not store.has_record(42)


def test_double_reservation_is_refused_by_name():
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0)
    store.reserve(7)
    with pytest.raises(KDARecordStateInvalid):
        store.reserve(7)


# ---------------------------------------------------------------------------
# Prefill end: write at an unaligned token count, slot freed
# ---------------------------------------------------------------------------


UNALIGNED_TOKENS = 997  # deliberately not a multiple of anything page-like


def test_prefill_end_write_frees_the_slot_and_record_is_readable():
    """The lifecycle step: write at a TRUE (unaligned) token count, then the
    GPU slot is freed, and the record restores byte-identically."""

    full = _full_chunks(seed=1)
    arena = _PageArena()
    store = _store(
        arena=arena, group_size=1, group_rank=0, full_chunks=full
    )
    store.reserve(11)

    freed: list[list[int]] = []
    written = kda_lifecycle.offload_prefill_states(store, [(11, UNALIGNED_TOKENS)])
    assert written == (11,)
    kda_lifecycle.free_prefill_states(
        store, lambda ids: freed.append(list(ids)), written, rank=0
    )
    assert freed == [[11]]  # the GPU slot release ran, after the write
    assert store.is_written(11)
    assert store.record_for(11).token_count == UNALIGNED_TOKENS

    store.retain_written()
    writer = store._state_writer
    slot, nbytes = store.restore_rank_units(11, group_size=1, group_rank=0)
    assert writer.written[11] == _chunk_bytes(full)
    assert nbytes == len(_chunk_bytes(full))


def test_write_without_reservation_raises_by_name():
    full = _full_chunks()
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0, full_chunks=full)
    with pytest.raises(KDARecordMissing):
        store.write_rank_units(5, token_count=UNALIGNED_TOKENS)


def test_second_write_for_the_same_record_raises_by_name():
    full = _full_chunks()
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0, full_chunks=full)
    store.reserve(5)
    store.write_rank_units(5, token_count=UNALIGNED_TOKENS)
    with pytest.raises(KDARecordStateInvalid):
        store.write_rank_units(5, token_count=UNALIGNED_TOKENS + 1)


@pytest.mark.parametrize("tokens", [0, -1])
def test_nonpositive_prefill_token_count_raises_before_any_write(tokens):
    store = _store(arena=_PageArena(), group_size=1, group_rank=0)
    store.reserve(5)
    with pytest.raises(KDARecordStateInvalid, match="non-positive token count"):
        store.write_rank_units(5, token_count=tokens)
    assert not store.is_written(5)


class _FakePrefillCUDA:
    """Execute each fake DMA only after its recorded copy event completes."""

    def __init__(self):
        self.trace = []
        self.pending = []
        self.copy_started = Event()
        self.allow_copy = Event()
        self.events = 0

    def set_device(self, device):
        # The executor binds the pool device at thread start; the binding
        # itself is asserted by its own test, not traced here.
        return None

    def Stream(self, *, device):
        return self

    def stream(self, stream):
        assert stream is self
        return nullcontext()

    def current_stream(self, *, device):
        return "compute"

    def Event(self):
        cuda = self
        index = self.events
        self.events += 1

        class CopyEvent:
            def __init__(self):
                self.event_index = index

            def record(self, stream):
                if index == 0:
                    assert stream == "compute"
                    cuda.trace.append("compute ready")
                elif index in (1, 2):
                    assert stream is cuda
                    self.copies = tuple(cuda.pending)
                    cuda.pending.clear()
                    cuda.trace.append(("queued", index, len(self.copies)))
                else:
                    # Double-buffer pack/dma handoff events (index >= 3).
                    assert stream is cuda

            def synchronize(self):
                cuda.copy_started.set()
                assert cuda.allow_copy.wait(5)
                for source, destination in self.copies:
                    destination.copy_(source)
                cuda.trace.append(("ready", index))

        return CopyEvent()

    def wait_event(self, event):
        if getattr(event, "event_index", 0) == 0:
            self.trace.append("copy stream waits for compute")

    def synchronize(self):
        self.trace.append("copy stream drained after failure")


def _state_manager(profile, num_slots, layout_order):
    from tests.triton_cpu_stub import install_triton_cpu_stub

    install_triton_cpu_stub()
    from batchgen.kv_cache.kda_state_gpu_manager import (
        KDAStateGPUConfig,
        KDAStateGPUManager,
    )

    manager = KDAStateGPUManager(config=KDAStateGPUConfig(
        num_kda_layers=profile.num_kda_layers, num_state_items=num_slots,
        num_heads=profile.num_heads, head_dim=profile.head_dim, conv_dim=profile.conv_dim,
        conv_width=profile.conv_width, recurrent_layout=layout_order,
    ), device="cpu")
    manager.initialize()
    return manager


@pytest.mark.parametrize("layout_order", ["kv", "vk"])
def test_prefill_staging_matches_old_bytes_and_waits_for_durable_wave(
    monkeypatch, caplog, layout_order
):
    profile = _full_profile()
    layout = SnapshotLayout(profile=profile)
    # Reverse a contiguous run, then use a fragmented run and a partial tail.
    slots = dict(zip(range(11, 16), (3, 2, 8, 5, 4)))
    manager = _state_manager(profile, 9, layout_order)
    slot_to_sid = {slot: sid for sid, slot in slots.items()}
    for slot in range(9):
        manager.allocate_state_item(slot_to_sid.get(slot, -1 - slot))
    pools = (manager.get_recurrent_tensors(), *manager.get_conv_tensors())
    generator = torch.Generator().manual_seed(7)
    canonical = tuple(
        torch.randint(0, 256, (*pool.shape, pool.element_size()), dtype=torch.uint8,
                      generator=generator).view(pool.dtype).squeeze(-1)
        for pool in pools
    )
    for pool, expected_pool in zip(pools, canonical, strict=True):
        if pool is pools[0] and layout_order == "vk":
            expected_pool = expected_pool.transpose(-1, -2)
        pool.copy_(expected_pool)

    cuda = _FakePrefillCUDA()
    pinned_sizes = []

    class CPUTorch:
        uint8 = torch.uint8
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(size, *, dtype, device, pin_memory=False):
            if pin_memory:
                pinned_sizes.append(size)
            return torch.empty(size, dtype=dtype, device=device)

    CPUTorch.cuda = cuda
    monkeypatch.setattr(
        trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_commit, "_copy_kda_rows_to_host",
        lambda source, destination: cuda.pending.append((source, destination)),
    )
    reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: manager, profile=profile, torch_module=CPUTorch
    )
    expected = {
        sid: tuple(
            _chunk_bytes(chunks)
            for chunks in split_chunks_into_units(
                reader.read_slot(sid), profile=profile, unit_count=UNIT_COUNT
            )
        )
        for sid in slots
    }
    for sid, slot in slots.items():
        assert _chunk_bytes(reader.read_slot(sid)) == _pool_slot_bytes(canonical, slot)
    arena = _PageArena()
    store = _store(
        arena=arena, group_size=1, group_rank=0, snapshot_reader=reader
    )
    for sid in slots:
        store.reserve(sid)

    shared_map = store._shared_map
    put_started, allow_put = Event(), Event()
    original_put = shared_map.put
    first_sid, last_sid = min(slots), max(slots)

    def put(**kwargs):
        if kwargs["sequence_id"] == last_sid:
            put_started.set()
            assert allow_put.wait(5)
        original_put(**kwargs)
        cuda.trace.append(("durable", kwargs["sequence_id"]))

    monkeypatch.setattr(shared_map, "put", put)
    freed = []

    def free(written):
        assert tuple(written) == tuple(slots)
        assert all(shared_map.get(sid).written for sid in written)
        freed.extend(written)
        cuda.trace.append("freed")

    def offload_and_free():
        written = kda_lifecycle.offload_prefill_states(
            store, [(sid, UNALIGNED_TOKENS) for sid in slots]
        )
        kda_lifecycle.free_prefill_states(store, free, written, rank=0)

    with caplog.at_level("INFO"), ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(offload_and_free)
        try:
            assert cuda.copy_started.wait(5)
            assert not freed and not store.is_written(first_sid)
            with pytest.raises(KDARecordStateInvalid, match="still in progress"):
                kda_lifecycle.free_prefill_states(store, free, (first_sid,), rank=0)
            cuda.allow_copy.set()
            assert put_started.wait(5)
            assert not freed and not store.is_written(last_sid)
            with pytest.raises(KDARecordStateInvalid, match="still in progress"):
                kda_lifecycle.free_prefill_states(store, free, (last_sid,), rank=0)
        finally:
            cuda.allow_copy.set()
            allow_put.set()
        future.result(timeout=5)

    # One packed transfer per chunk, regardless of slot fragmentation.
    assert cuda.trace[:5] == [
        "compute ready", "copy stream waits for compute",
        ("queued", 1, 1), ("queued", 2, 1), ("ready", 1),
    ]
    assert [entry for entry in cuda.trace if entry[0] == "queued"] == [
        ("queued", 1, 1), ("queued", 2, 1), ("queued", 1, 1),
    ]
    assert cuda.trace[-2:] == [("durable", last_sid), "freed"]
    assert pinned_sizes == [2 * layout.total_bytes] * 2
    assert pools[0].dtype == torch.float32
    assert all(pool.dtype == torch.bfloat16 for pool in pools[1:])
    for sid, unit_bytes in expected.items():
        record = store.record_for(sid)
        for unit, blob in enumerate(unit_bytes):
            assert _chunk_bytes(arena.read(
                record.arena, layout=store.unit_layout, unit_index=unit
            )) == blob

    wave_logs = [record for record in caplog.records if "GPU slots freed" in record.msg]
    assert len(wave_logs) == 1
    assert wave_logs[0].msg == (
        "[KDA_RECORD] rank=%s prefill end: %s sequence state(s) offloaded "
        "to host records; GPU slots freed"
    )
    assert wave_logs[0].args == (0, len(slots))

    next_wave = {}
    reader.write_prefill_wave(
        (first_sid,), unit_count=UNIT_COUNT,
        write_units=lambda sid, units: next_wave.update(
            {sid: tuple(_chunk_bytes(chunks) for chunks in units)}
        ),
    )
    assert next_wave == {first_sid: expected[first_sid]}
    assert pinned_sizes == [2 * layout.total_bytes] * 2


def test_prefill_offload_thread_binds_the_pool_device(monkeypatch):
    """A fresh thread's current CUDA device is 0, not this rank's, so every
    CUDA call in the kda-offload executor must run with the pool's device
    bound first -- an unbound thread retains a foreign device-0 context on
    non-zero ranks."""

    profile = _full_profile()
    layout = SnapshotLayout(profile=profile)
    cuda = _FakePrefillCUDA()
    cuda.allow_copy.set()
    bound = []
    cuda.set_device = lambda device: bound.append(
        (current_thread().name, device)
    )

    class CPUTorch:
        uint8 = torch.uint8
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(size, *, dtype, device, pin_memory=False):
            return torch.empty(size, dtype=dtype, device=device)

    CPUTorch.cuda = cuda
    monkeypatch.setattr(
        trajectory_commit, "_copy_kda_rows_to_host",
        lambda source, destination: cuda.pending.append((source, destination)),
    )
    pools = tuple(
        torch.zeros(
            (profile.num_kda_layers, 4, size // profile.num_kda_layers),
            dtype=torch.uint8,
        ).view(dtype)
        for size, dtype in zip(
            layout.chunk_bytes, (torch.float32,) + (torch.bfloat16,) * 3
        )
    )
    transfer = trajectory_commit._KDAPrefillTransfer(
        CPUTorch, pools[0].device, profile, UNIT_COUNT
    )
    transfer.run(pools, (11,), (3,), lambda sid, units: None)
    assert bound == [("kda-offload_0", pools[0].device)]


def test_prefill_slot_release_requires_a_written_record():
    store = _store(arena=_PageArena(), group_size=1, group_rank=0)
    store.reserve(5)
    freed = []
    with pytest.raises(KDARecordStateInvalid, match="cannot free its KDA slot"):
        kda_lifecycle.free_prefill_states(store, freed.extend, (5,), rank=0)
    assert not freed


def test_prefill_shared_map_failure_keeps_the_record_unwritten(monkeypatch):
    store = _store(
        arena=_PageArena(), group_size=1, group_rank=0, full_chunks=_full_chunks()
    )
    store.reserve(5)

    def fail_put(**kwargs):
        raise OSError("shared map failed")

    with monkeypatch.context() as patch:
        patch.setattr(store._shared_map, "put", fail_put)
        with pytest.raises(OSError, match="shared map failed"):
            store.write_rank_units(5, token_count=UNALIGNED_TOKENS)
    assert not store.is_written(5)
    assert not store._shared_map.get(5).written
    store.write_rank_units(5, token_count=UNALIGNED_TOKENS)
    assert store.is_written(5)


# ---------------------------------------------------------------------------
# Cross-group round trip: write under G=2, restore under G=4 and G=1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read_group_size", [1, 2, 4])
def test_restore_into_a_different_group_size_is_byte_identical(
    read_group_size,
):
    write_group = 2
    full = _full_chunks(seed=2)
    arena = _PageArena()

    # The owner (write group rank 0) reserves; rank 1 adopts the mirror.
    writers = []
    owner = _store(
        arena=arena,
        group_size=write_group,
        group_rank=0,
        full_chunks=full,
    )
    owner.reserve(21)
    writers.append(owner)
    follower = _store(
        arena=arena,
        group_size=write_group,
        group_rank=1,
        full_chunks=full,
    )
    follower.adopt(owner.mirror_payload([21]))
    writers.append(follower)

    # Every write rank writes its own unit span at the real prefill end.
    for writer_store in writers:
        writer_store.write_rank_units(21, token_count=UNALIGNED_TOKENS)
    owner.retain_written()

    # Every rank of the READ layout restores its own shard, byte-identical
    # to the directly sliced head shard of the full state.
    for read_rank in range(read_group_size):
        state_writer = _StateWriter()
        reader_store = _store(
            arena=arena,
            group_size=read_group_size,
            group_rank=read_rank,
            state_writer=state_writer,
        )
        reader_store.adopt(owner.mirror_payload([21]))
        reader_store.restore_rank_units(
            21, group_size=read_group_size, group_rank=read_rank
        )
        expected = _chunk_bytes(
            _shard_chunks(full, read_group_size, read_rank)
        )
        assert state_writer.written[21] == expected, (
            f"read rank {read_rank}/{read_group_size} restored different "
            "bytes than its head shard of the written state"
        )


def test_restore_refuses_a_group_size_that_does_not_divide_the_units():
    from batchgen.prefix_reuse.trajectory_commit import SnapshotArenaCorrupt

    full = _full_chunks()
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0, full_chunks=full)
    store.reserve(3)
    store.write_rank_units(3, token_count=UNALIGNED_TOKENS)
    with pytest.raises(SnapshotArenaCorrupt):
        store.restore_rank_units(3, group_size=3, group_rank=0)


# ---------------------------------------------------------------------------
# Restore refusals
# ---------------------------------------------------------------------------


def test_restore_without_a_record_is_state_loss_and_raises_by_name():
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0)
    with pytest.raises(KDARecordMissing):
        store.restore_rank_units(99, group_size=1, group_rank=0)


def test_restore_of_an_unwritten_record_raises_by_name():
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0)
    store.reserve(4)
    with pytest.raises(KDARecordStateInvalid):
        store.restore_rank_units(4, group_size=1, group_rank=0)


def test_restore_over_a_live_slot_raises_and_lifecycle_skips_it():
    full = _full_chunks()
    arena = _PageArena()
    state_writer = _StateWriter()
    store = _store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=state_writer,
    )
    store.reserve(6)
    store.write_rank_units(6, token_count=UNALIGNED_TOKENS)
    store.retain_written()
    state_writer.allocate_slot(6)  # an ON_HOLD re-entry's live slot
    with pytest.raises(KDARecordStateInvalid):
        store.restore_rank_units(6, group_size=1, group_rank=0)
    # The lifecycle helper leaves live-slot rows alone instead of raising.
    restored = kda_lifecycle.restore_decode_states(
        store, [6], group_size=1, group_rank=0, rank=0
    )
    assert restored == ()
    assert state_writer.written == {}


# ---------------------------------------------------------------------------
# Release: eviction and completion, owner and followers
# ---------------------------------------------------------------------------


def _written_store(sequence_id: int = 31, *, arena=None):
    full = _full_chunks(seed=3)
    arena = arena or _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0, full_chunks=full)
    store.reserve(sequence_id)
    store.write_rank_units(sequence_id, token_count=UNALIGNED_TOKENS)
    store.retain_written()
    return store, arena


def test_eviction_releases_record_pages_together_with_kv():
    """The release seam the eviction formula's benefit term relies on: the
    victim's record pages return to the pool, exactly ``record_pages``."""

    store, arena = _written_store(31)
    before = arena.free_pages
    pages = kda_lifecycle.release_records(
        store, [31], rank=0, where="host growth eviction"
    )
    assert pages == store.record_pages
    assert arena.free_pages == before + store.record_pages
    assert not store.has_record(31)
    # The formula's per-victim benefit term is this same constant.
    assert pages == store.record_pages


def test_completion_releases_the_record_and_double_release_raises():
    store, arena = _written_store(32)
    pages = kda_lifecycle.release_records(
        store, [32], rank=0, where="completion host release"
    )
    assert pages == store.record_pages
    with pytest.raises(KDARecordMissing):
        kda_lifecycle.release_records(
            store, [32], rank=0, where="completion host release"
        )


def test_follower_drops_its_mirror_and_never_touches_pages():
    arena = _PageArena()
    owner = _store(arena=arena, group_size=2, group_rank=0)
    owner.reserve(33)
    follower = _store(arena=arena, group_size=2, group_rank=1)
    follower.adopt(owner.mirror_payload([33]))
    before = arena.free_pages
    pages = kda_lifecycle.release_records(
        follower, [], [33], rank=1, where="completion mirror release"
    )
    assert pages == 0
    assert arena.free_pages == before  # pages are the owner's
    assert not follower.has_record(33)
    with pytest.raises(KDARecordStateInvalid):
        follower.adopt(owner.mirror_payload([33]))  # still owner-held
        follower.release(33)


def test_release_of_a_mirrored_record_is_refused_by_name():
    arena = _PageArena()
    owner = _store(arena=arena, group_size=2, group_rank=0)
    owner.reserve(34)
    follower = _store(arena=arena, group_size=2, group_rank=1)
    follower.adopt(owner.mirror_payload([34]))
    with pytest.raises(KDARecordStateInvalid):
        follower.release(34)


def test_release_before_retain_rolls_the_allocation_back():
    arena = _PageArena()
    store = _store(arena=arena, group_size=1, group_rank=0)
    store.reserve(35)
    before = arena.free_pages
    pages = store.release(35)
    assert pages == store.record_pages
    assert arena.rolled_back and not arena.released
    assert arena.free_pages == before + store.record_pages


# ---------------------------------------------------------------------------
# Durable map: the sequence-id -> pages map survives a pool respawn (host-record path
# orphan fix). "The shared region" is the bytearray the map objects share;
# a respawn is a NEW map/store object over the same bytes.
# ---------------------------------------------------------------------------


def test_map_entry_tracks_the_owner_lifecycle_and_clears_on_release():
    region = _region()
    smap = _shared_map(region)
    arena = _PageArena()
    full = _full_chunks(seed=4)
    store = _store(
        arena=arena, group_size=1, group_rank=0, full_chunks=full,
        shared_map=smap,
    )
    store.reserve(51)
    entry = smap.get(51)
    assert entry is not None and not entry.written and not entry.retained
    assert dict(entry.page_ids_by_group) == dict(
        store.record_for(51).arena.page_ids_by_group
    )
    store.write_rank_units(51, token_count=UNALIGNED_TOKENS)
    entry = smap.get(51)
    assert entry.written and entry.token_count == UNALIGNED_TOKENS
    assert not entry.retained
    store.retain_written()
    assert smap.get(51).retained
    store.release(51)
    assert smap.get(51) is None and len(smap) == 0


def test_admission_rollback_clears_the_map_entry():
    smap = _shared_map()
    arena = _PageArena()
    store = _store(
        arena=arena, group_size=1, group_rank=0, shared_map=smap
    )
    store.reserve(52)
    assert smap.get(52) is not None
    store.rollback_reserved([52])
    assert smap.get(52) is None and len(smap) == 0


def test_followers_never_write_the_map():
    region = _region()
    arena = _PageArena()
    full = _full_chunks(seed=6)
    owner = _store(
        arena=arena, group_size=2, group_rank=0, full_chunks=full,
        shared_map=_shared_map(region),
    )
    owner.reserve(53)
    follower = _store(
        arena=arena, group_size=2, group_rank=1, full_chunks=full,
        shared_map=KDARecordSharedMap(region, geometry=_map_geometry()),
        rank=1,
    )
    follower.adopt(owner.mirror_payload([53]))
    follower.write_rank_units(53, token_count=UNALIGNED_TOKENS)
    # The entry mirrors the OWNER's lifecycle alone: the follower's unit
    # write did not stamp it.
    entry = owner.shared_map.get(53)
    assert entry.owner_rank == 0 and not entry.written
    owner.write_rank_units(53, token_count=UNALIGNED_TOKENS)
    # The post-barrier retain confirms every peer completed its units.
    assert not owner.shared_map.get(53).written
    owner.retain_written()
    assert owner.shared_map.get(53).written


def test_current_cohort_entries_are_not_rehydrated_by_sibling_stores():
    """A store built while its node siblings already wrote entries must not
    install them: those mirrors arrive through ``adopt`` exactly as before."""

    region = _region()
    arena = _PageArena()
    owner = _store(
        arena=arena, group_size=2, group_rank=0,
        shared_map=_shared_map(region),
    )
    owner.reserve(54)
    follower = _store(
        arena=arena, group_size=2, group_rank=1,
        shared_map=KDARecordSharedMap(region, geometry=_map_geometry()),
        rank=1,
    )
    assert not follower.has_record(54)
    follower.adopt(owner.mirror_payload([54]))  # must not raise
    assert follower.record_for(54).mirrored


def test_pool_respawn_releases_dead_records_and_keeps_survivors():
    """The orphan fix end to end: a simulated pool respawn (new objects over
    the same shared region) releases the records of DEAD sequences exactly
    and keeps the SURVIVOR's record readable, with exact page accounting."""

    region = _region()
    arena = _PageArena(free_pages=1000)
    full = _full_chunks(seed=5)
    store = _store(
        arena=arena, group_size=1, group_rank=0, full_chunks=full,
        shared_map=_shared_map(region),
    )
    before = arena.free_pages
    pages = store.record_pages
    for sid in (41, 42):
        store.reserve(sid)
        store.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    store.retain_written()
    store.reserve(43)  # reserved, never written: still under its pseudo row
    assert arena.free_pages == before - 3 * pages
    unretained_arena = store.record_for(43).arena

    # The pool dies. The server's cohort reconcile (release_all_sequences)
    # returns every page still chain-owned by a pseudo row -- 43's -- and
    # cannot name the prefix-resident ones (41's and 42's).
    arena.rollback(unretained_arena)
    assert arena.free_pages == before - 2 * pages

    # Recovery sweep on the new cohort's node leader: 42 is still alive
    # server-side, 41 and 43 are not.
    recovery_map = KDARecordSharedMap(region, geometry=_map_geometry())
    released = kda_lifecycle.release_restart_orphans(
        recovery_map, arena, [42], rank=0
    )
    assert released == pages  # 41's resident pages, exactly once
    assert arena.free_pages == before - pages  # only 42's record remains
    assert sorted(recovery_map.entries()) == [42]

    # The new cohort's store over the same region sees the survivor...
    writer = _StateWriter()
    store2 = _store(
        arena=arena, group_size=1, group_rank=0, state_writer=writer,
        shared_map=KDARecordSharedMap(region, geometry=_map_geometry()),
    )
    assert store2.has_record(42) and store2.is_written(42)
    assert not store2.has_record(41) and not store2.has_record(43)
    assert not store2.record_for(42).mirrored
    assert store2.record_for(42).token_count == UNALIGNED_TOKENS

    # ...and its record restores byte-identically.
    store2.restore_rank_units(42, group_size=1, group_rank=0)
    assert writer.written[42] == _chunk_bytes(full)

    # Release accounts exactly, and a double release still raises by name.
    assert store2.release(42) == pages
    assert arena.free_pages == before
    with pytest.raises(KDARecordMissing):
        store2.release(42)
    assert len(recovery_map) == 0


def test_respawn_on_another_rank_rehydrates_the_survivor_as_a_mirror():
    region = _region()
    arena = _PageArena()
    full = _full_chunks(seed=7)
    store = _store(
        arena=arena, group_size=1, group_rank=0, full_chunks=full,
        shared_map=_shared_map(region),
    )
    store.reserve(45)
    store.write_rank_units(45, token_count=UNALIGNED_TOKENS)
    store.retain_written()
    kda_lifecycle.release_restart_orphans(
        KDARecordSharedMap(region, geometry=_map_geometry()),
        arena,
        [45],
        rank=0,
    )
    writer = _StateWriter()
    other_rank = _store(
        arena=arena, group_size=1, group_rank=0, state_writer=writer,
        shared_map=KDARecordSharedMap(region, geometry=_map_geometry()),
        rank=1,
    )
    record = other_rank.record_for(45)
    assert record.mirrored and record.written
    other_rank.restore_rank_units(45, group_size=1, group_rank=0)
    assert writer.written[45] == _chunk_bytes(full)
    with pytest.raises(KDARecordStateInvalid):
        other_rank.release(45)  # pages stay the owner's, exactly as before


def test_reserve_hands_the_pages_back_when_the_map_is_full():
    arena = _PageArena()
    store = _store(
        arena=arena, group_size=1, group_rank=0,
        shared_map=_shared_map(capacity=1),
    )
    store.reserve(61)
    before = arena.free_pages
    with pytest.raises(KDARecordMapFull):
        store.reserve(62)
    assert arena.free_pages == before  # the second arena went straight back
    assert not store.has_record(62)
    assert store.has_record(61)


def test_map_layout_mismatch_is_refused_by_name():
    from batchgen.prefix_reuse.kda_record_map import KDARecordMapCorrupt

    region = _region(capacity=32)
    _shared_map(region)  # initializes the header at capacity 32
    with pytest.raises(KDARecordMapLayoutMismatch):
        KDARecordSharedMap(region, geometry=_map_geometry(capacity=16))
    with pytest.raises(KDARecordMapCorrupt):
        KDARecordSharedMap.from_existing(bytearray(1024))


# ---------------------------------------------------------------------------
# A model without recurrent state: every lifecycle step is structurally empty
# ---------------------------------------------------------------------------


def test_stateless_model_has_no_store_and_every_step_is_empty():
    assert kda_lifecycle.offload_prefill_states(
        None, [(1, 2)]
    ) == ()
    assert kda_lifecycle.restore_decode_states(
        None, [1], group_size=1, group_rank=0, rank=0
    ) == ()
    assert kda_lifecycle.release_records(
        None, [1], rank=0, where="completion host release"
    ) == 0
    # Nothing persisted, nothing to recover: the startup sweep is the same
    # structural absence (a stateless model never sizes the map region).
    assert kda_lifecycle.release_restart_orphans(
        None, _PageArena(), (), rank=0
    ) == 0


# ---------------------------------------------------------------------------
# Batched async pinned double-buffered decode restore
# ---------------------------------------------------------------------------


class _FakeRestoreCUDA:
    """Fake CUDA runtime tracing compute/copy stream events and pitched H2D."""

    def __init__(self, *, allow_copy_immediately: bool = True):
        self.trace = []
        self.pending = []
        self.sync_started = Event()
        self.allow_copy = Event()
        if allow_copy_immediately:
            self.allow_copy.set()
        self.events = 0
        self.compute_stream = self._ComputeStream(self)

    def copy_rows(self, source, destination):
        # Unpack follows DMA on the same stream. Run both immediately, but
        # check that the host slab survives unchanged until its event.
        destination.copy_(source)
        self.pending.append((source.clone(), source))

    class _ComputeStream:
        def __init__(self, cuda):
            self._cuda = cuda

        def wait_event(self, event):
            self._cuda.trace.append(("compute waits for", event.name))

    def set_device(self, device):
        return None

    def Stream(self, *, device):
        return self

    def stream(self, stream):
        assert stream is self
        return nullcontext()

    def current_stream(self, *, device):
        return self.compute_stream

    def Event(self):
        cuda = self
        index = self.events
        self.events += 1
        # Event 0 = compute_ready, 1..2 = copy_done[0..1], 3 = restore_done.
        names = {
            0: "compute_ready",
            1: "copy_done_0",
            2: "copy_done_1",
            3: "restore_done",
        }
        name = names.get(index, f"event_{index}")

        class RestoreEvent:
            def __init__(self):
                self.name = name
                self.event_index = index
                self.copies = ()

            def record(self, stream):
                if index == 0:
                    assert stream is cuda.compute_stream
                    cuda.trace.append(("record", name))
                elif index == 3:
                    assert stream is cuda
                    cuda.trace.append(("record", name))
                elif index in (1, 2):
                    assert stream is cuda
                    self.copies = tuple(cuda.pending)
                    queued_count = len(cuda.pending)
                    cuda.pending.clear()
                    cuda.trace.append(("queued", name, queued_count))
                else:
                    # Double-buffer h2d/unpack handoff events (index >= 4).
                    assert stream is cuda

            def synchronize(self):
                cuda.sync_started.set()
                assert cuda.allow_copy.wait(5)
                for snapshot, slab in self.copies:
                    assert torch.equal(snapshot, slab)
                self.copies = ()
                cuda.trace.append(("sync", name))

        event = RestoreEvent()
        if not hasattr(self, "_created_events"):
            self._created_events = []
        self._created_events.append(event)
        return event

    def flush_all(self):
        """Simulate GPU finishing all enqueued copy-stream DMAs."""
        for event in getattr(self, "_created_events", ()):
            for snapshot, slab in event.copies:
                assert torch.equal(snapshot, slab)
            event.copies = ()

    def wait_event(self, event):
        if getattr(event, "event_index", 0) == 0:
            self.trace.append(("copy stream waits for", event.name))

    def synchronize(self):
        self.flush_all()
        self.trace.append("copy stream drained after failure")


def _make_fake_cuda_torch(cuda, pinned_sizes: list):
    class CPUTorch:
        uint8 = torch.uint8
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(size, *, dtype, device, pin_memory=False):
            if pin_memory:
                pinned_sizes.append(size)
            return torch.empty(size, dtype=dtype, device=device)

    CPUTorch.cuda = cuda
    return CPUTorch


def _make_pools(profile: KDASnapshotProfile, num_slots: int) -> tuple:
    layout = SnapshotLayout(profile=profile)
    return tuple(
        torch.zeros(
            (profile.num_kda_layers, num_slots, size // profile.num_kda_layers),
            dtype=torch.uint8,
        ).view(dtype)
        for size, dtype in zip(
            layout.chunk_bytes, (torch.float32,) + (torch.bfloat16,) * 3
        )
    )


def _pool_slot_bytes(pools, slot: int) -> bytes:
    return b"".join(
        bytes(pool[:, slot].contiguous().reshape(-1).view(torch.uint8).numpy())
        for pool in pools
    )


class _PoolBackedManager:
    """Minimal KDA state manager backed by real (layers, slots, ...) pools."""

    def __init__(self, pools, slot_order: list[int]):
        self._pools = pools
        self._free = list(slot_order)
        self.slots: dict[int, int] = {}
        self.released: list[int] = []

    def get_recurrent_tensors(self):
        return self._pools[0]

    def get_conv_tensors(self):
        return self._pools[1:]

    def has_sequence_state_item(self, sid: int) -> bool:
        return int(sid) in self.slots

    def get_sequence_state_item(self, sid: int) -> int:
        return self.slots[int(sid)]

    def allocate_state_item(self, sid: int) -> int:
        sid = int(sid)
        if sid in self.slots:
            return self.slots[sid]
        if not self._free:
            raise RuntimeError("Insufficient free KDA state items")
        slot = self._free.pop(0)
        self.slots[sid] = slot
        return slot

    def release_sequence_states(self, sids):
        for sid in sids:
            sid = int(sid)
            self.released.append(sid)
            slot = self.slots.pop(sid, None)
            if slot is not None:
                self._free.append(slot)


def test_batched_restore_coalesces_double_buffers_and_orders_compute_stream(
    monkeypatch, caplog
):
    """Real KDAStateSnapshotWriter.write_restore_wave + _KDADecodeRestoreTransfer:
    global slot sort coalesces adjacent slots, two pinned slabs overlap without
    trailing host sync, compute stream waits on restore_done, a second wave
    reuses the same pinned slabs and syncs in-flight slab 0 before overwriting,
    and restored GPU pool bytes are bit-exact across all 4 pools."""

    profile = _full_profile()
    layout = SnapshotLayout(profile=profile)
    # 5 sequences assigned shuffled physical slots:
    # sorted order is (2, 3), (4, 6), (9,) with slab capacity=2:
    #   chunk 0 -> slots (2, 3): 1 H2D copy (slab 0)
    #   chunk 1 -> slots (4, 6): 1 H2D copy (slab 1, overlaps slab 0)
    #   chunk 2 -> slot  (9,):   1 H2D copy (reuses slab 0 -> syncs slab 0)
    seq_slots = [(11, 3), (12, 2), (13, 9), (14, 6), (15, 4)]
    expected_by_sid = {sid: _full_chunks(seed=100 + sid) for sid, _ in seq_slots}

    arena = _PageArena()
    pools = _make_pools(profile, num_slots=12)
    manager = _PoolBackedManager(pools, [slot for _, slot in seq_slots] + [7])
    cuda = _FakeRestoreCUDA(allow_copy_immediately=True)
    pinned_sizes: list[int] = []
    cpu_torch = _make_fake_cuda_torch(cuda, pinned_sizes)

    monkeypatch.setattr(
        trajectory_restore,
        "_RESTORE_STAGING_TARGET_BYTES",
        2 * layout.total_bytes,
    )
    monkeypatch.setattr(
        trajectory_restore,
        "_copy_kda_rows_from_host",
        cuda.copy_rows,
    )

    state_writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: manager,
        profile=profile,
        torch_module=cpu_torch,
    )

    # Populate host records with distinct per-sequence state bytes.
    writer_store = _store(
        arena=arena,
        group_size=1,
        group_rank=0,
        state_writer=state_writer,
    )
    for sid, _ in seq_slots:
        writer_store.reserve(sid)
        writer_store._snapshot_reader = _SnapshotReader(
            expected_by_sid[sid], profile
        )
        writer_store.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    writer_store.retain_written()

    with caplog.at_level("INFO"):
        restored = kda_lifecycle.restore_decode_states(
            writer_store,
            [sid for sid, _ in seq_slots],
            group_size=1,
            group_rank=0,
            rank=0,
        )
    assert restored == tuple(sid for sid, _ in seq_slots)

    # Exact event ordering:
    # compute_ready -> copy stream waits -> chunk 0 queued (no sync!) ->
    # chunk 1 queued (no sync, overlaps chunk 0!) -> sync slab 0 before chunk 2 ->
    # chunk 2 queued -> restore_done recorded -> compute stream waits (no trailing host sync!).
    assert cuda.trace == [
        ("record", "compute_ready"),
        ("copy stream waits for", "compute_ready"),
        ("queued", "copy_done_0", 1),
        ("queued", "copy_done_1", 1),
        ("sync", "copy_done_0"),
        ("queued", "copy_done_0", 1),
        ("record", "restore_done"),
        ("compute waits for", "restore_done"),
    ]
    assert pinned_sizes == [2 * layout.total_bytes] * 2

    # Finish GPU DMAs (chunks 1 and 2 were still in flight without trailing host sync).
    cuda.flush_all()
    for sid, expected_slot in seq_slots:
        assert manager.get_sequence_state_item(sid) == expected_slot
        assert _pool_slot_bytes(pools, expected_slot) == _chunk_bytes(
            expected_by_sid[sid]
        )

    # Single summary INFO log from kda_lifecycle (no per-sequence INFO spam).
    info_msgs = [r.getMessage() for r in caplog.records if r.levelname == "INFO"]
    restore_infos = [m for m in info_msgs if "decode admission: restored" in m]
    assert restore_infos == [
        f"[KDA_RECORD] rank=0 decode admission: restored {len(seq_slots)} "
        "sequence state(s) from host records"
    ]
    assert not any("RESTORED" in m for m in info_msgs)

    # Wave 2: reuses the SAME two pinned slabs (no new pin_memory allocations)
    # and syncs slab 0 first because slab 0 was left in-flight at end of wave 1!
    sid2 = 99
    expected2 = _full_chunks(seed=999)
    writer_store.reserve(sid2)
    writer_store._snapshot_reader = _SnapshotReader(expected2, profile)
    writer_store.write_rank_units(sid2, token_count=UNALIGNED_TOKENS)
    writer_store.retain_written()
    cuda.trace.clear()

    outcomes2 = writer_store.restore_rank_units_batch(
        (sid2,), group_size=1, group_rank=0
    )
    assert outcomes2 == ((7, layout.total_bytes),)
    assert pinned_sizes == [2 * layout.total_bytes] * 2
    assert cuda.trace == [
        ("record", "compute_ready"),
        ("copy stream waits for", "compute_ready"),
        ("sync", "copy_done_0"),
        ("queued", "copy_done_0", 1),
        ("record", "restore_done"),
        ("compute waits for", "restore_done"),
    ]
    cuda.flush_all()
    assert _pool_slot_bytes(pools, 7) == _chunk_bytes(expected2)


@pytest.mark.parametrize("read_group_size", [1, 2, 4])
@pytest.mark.parametrize("layout_order", ["kv", "vk"])
def test_batched_restore_cross_group_byte_exact_through_transfer(
    monkeypatch, read_group_size, layout_order
):
    """Write under G=2 (UNIT_COUNT=4), then restore through the real
    _KDADecodeRestoreTransfer under G=1 (4 units/rank), G=2 (2 units/rank),
    and G=4 (1 unit/rank), even when KDAStateSnapshotWriter was built with the
    PREFILL (G=2) profile (verifies cross-phase DP->TP shard sizing)."""

    write_group = 2
    full_sids = {21: _full_chunks(seed=21), 22: _full_chunks(seed=22)}
    arena = _PageArena()

    owner = _store(arena=arena, group_size=write_group, group_rank=0)
    follower = _store(arena=arena, group_size=write_group, group_rank=1)
    for sid, full in full_sids.items():
        owner.reserve(sid)
        follower.adopt(owner.mirror_payload([sid]))
        owner._snapshot_reader = _SnapshotReader(
            _shard_chunks(full, write_group, 0), _shard_profile(write_group)
        )
        follower._snapshot_reader = _SnapshotReader(
            _shard_chunks(full, write_group, 1), _shard_profile(write_group)
        )
        owner.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
        follower.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    owner.retain_written()

    read_profile = _shard_profile(read_group_size)
    read_layout = SnapshotLayout(profile=read_profile)

    for read_rank in range(read_group_size):
        cuda = _FakeRestoreCUDA(allow_copy_immediately=True)
        pinned_sizes: list[int] = []
        cpu_torch = _make_fake_cuda_torch(cuda, pinned_sizes)
        monkeypatch.setattr(
            trajectory_restore,
            "_copy_kda_rows_from_host",
            cuda.copy_rows,
        )
        manager = _state_manager(read_profile, 4, layout_order)
        recurrent = manager.get_recurrent_tensors()
        pools = (recurrent, *manager.get_conv_tensors())
        # Deliberately pass the PREFILL profile (G=2) into KDAStateSnapshotWriter
        # to mirror real TrajectoryStore construction before a DP->TP phase switch!
        state_writer = trajectory_restore.KDAStateSnapshotWriter(
            state_manager_provider=lambda _m=manager: _m,
            profile=_shard_profile(write_group),
            torch_module=cpu_torch,
        )
        reader_store = _store(
            arena=arena,
            group_size=write_group,
            group_rank=0,
            state_writer=state_writer,
        )
        reader_store.adopt(owner.mirror_payload(list(full_sids)))
        outcomes = reader_store.restore_rank_units_batch(
            (21, 22), group_size=read_group_size, group_rank=read_rank
        )
        assert outcomes == (
            (0, read_layout.total_bytes),
            (1, read_layout.total_bytes),
        )
        cuda.flush_all()
        for sid, full in full_sids.items():
            slot = manager.get_sequence_state_item(sid)
            expected = _chunk_bytes(
                _shard_chunks(full, read_group_size, read_rank)
            )
            canonical = recurrent.transpose(-1, -2) if layout_order == "vk" else recurrent
            assert _pool_slot_bytes((canonical, *pools[1:]), slot) == expected, (
                f"read rank {read_rank}/{read_group_size} seq {sid} mismatch"
            )


@pytest.mark.parametrize("source_layout,target_layout", [("vk", "kv"), ("kv", "vk"), ("vk", "vk")])
def test_batched_snapshot_round_trip_matches_kv_wire(monkeypatch, source_layout, target_layout):
    from dataclasses import replace

    profile = replace(_full_profile(), conv_width=4)
    layout = SnapshotLayout(profile=profile)
    source = _state_manager(profile, 3, source_layout)
    target = _state_manager(profile, 3, target_layout)
    source.allocate_state_item(10)
    target.allocate_state_item(11)
    canonical = tuple(
        torch.arange(size).add_(index).to(torch.uint8)
        for index, size in enumerate(layout.chunk_bytes)
    )
    # Seed the live state independently of the production reader and writer.
    source_pools = (source.get_recurrent_tensors(), *source.get_conv_tensors())
    for i, (pool, chunk) in enumerate(zip(source_pools, canonical, strict=True)):
        row = pool[:, 0]
        if i == 0 and source_layout == "vk":
            row = row.transpose(-1, -2)
        row.copy_(chunk.view(pool.dtype).view_as(row))

    def copy_rows(source, destination):
        assert source.ndim == destination.ndim == 2
        assert source.stride(1) == destination.stride(1) == 1
        destination.copy_(source)

    monkeypatch.setattr(trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", layout.total_bytes)
    monkeypatch.setattr(trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", layout.total_bytes)
    monkeypatch.setattr(trajectory_commit, "_copy_kda_rows_to_host", copy_rows)
    monkeypatch.setattr(trajectory_restore, "_copy_kda_rows_from_host", copy_rows)
    prefill = _FakePrefillCUDA()
    prefill.allow_copy.set()
    reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: source, profile=profile,
        torch_module=_make_fake_cuda_torch(prefill, []),
    )
    writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: target, profile=profile,
        torch_module=_make_fake_cuda_torch(_FakeRestoreCUDA(), []),
    )
    wire_units = []

    def write_units(sid, units):
        wire_units.extend(torch.cat(chunks) for chunks in units)

    reader.write_prefill_wave((10,), unit_count=UNIT_COUNT, write_units=write_units)
    expected_units = split_chunks_into_units(canonical, profile=profile, unit_count=UNIT_COUNT)
    assert len(wire_units) == len(expected_units)
    for blob, expected in zip(wire_units, expected_units, strict=True):
        assert torch.equal(blob, torch.cat(expected))

    writer.write_restore_wave(
        (11,), unit_profile=unit_profile(profile, group_size=1, unit_count=UNIT_COUNT),
        unit_indices=range(UNIT_COUNT),
        read_unit_into=lambda sid, unit, dst: dst.copy_(wire_units[unit]),
    )
    recurrent = target.get_recurrent_tensors()
    if target_layout == "vk":
        recurrent = recurrent.transpose(-1, -2)
    assert _pool_slot_bytes((recurrent, *target.get_conv_tensors()), 0) == _chunk_bytes(canonical)


def test_decode_restore_thread_binds_the_pool_device(monkeypatch):
    """The kda-restore worker thread must bind the pool's CUDA device at thread
    start so no CUDA call creates a foreign device-0 context."""

    profile = _full_profile()
    unit_prof = _shard_profile(UNIT_COUNT)
    cuda = _FakeRestoreCUDA(allow_copy_immediately=True)
    bound = []
    cuda.set_device = lambda device: bound.append(
        (current_thread().name, device)
    )
    pinned_sizes: list[int] = []
    cpu_torch = _make_fake_cuda_torch(cuda, pinned_sizes)
    monkeypatch.setattr(
        trajectory_restore,
        "_copy_kda_rows_from_host",
        cuda.copy_rows,
    )
    pools = _make_pools(profile, num_slots=4)
    transfer = trajectory_restore._KDADecodeRestoreTransfer(
        cpu_torch, pools[0].device, unit_prof, UNIT_COUNT
    )
    try:
        transfer.run(
            pools,
            (11,),
            (3,),
            tuple(range(UNIT_COUNT)),
            lambda sid, unit_index, dst: dst.zero_(),
        )
    finally:
        transfer.close()
    assert bound == [("kda-restore_0", pools[0].device)]


def test_restore_batch_prevalidates_before_allocating_any_slot():
    """Fail-fast: if ANY sequence in a batch is invalid (missing, unwritten,
    live slot, duplicate, or indivisible group_size), ZERO slots are allocated."""

    full = _full_chunks(seed=5)
    arena = _PageArena()
    state_writer = _StateWriter()
    store = _store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=state_writer,
    )
    store.reserve(1)
    store.write_rank_units(1, token_count=UNALIGNED_TOKENS)
    store.reserve(2)  # unwritten
    store.reserve(3)
    store.write_rank_units(3, token_count=UNALIGNED_TOKENS)
    store.retain_written()
    state_writer.allocate_slot(3)  # live slot

    with pytest.raises(KDARecordMissing):
        store.restore_rank_units_batch((1, 999), group_size=1, group_rank=0)
    assert not state_writer.has_slot(1)

    with pytest.raises(KDARecordStateInvalid, match="never written"):
        store.restore_rank_units_batch((1, 2), group_size=1, group_rank=0)
    assert not state_writer.has_slot(1)

    with pytest.raises(KDARecordStateInvalid, match="live KDA state slot"):
        store.restore_rank_units_batch((1, 3), group_size=1, group_rank=0)
    assert not state_writer.has_slot(1)

    with pytest.raises(KDARecordStateInvalid, match="duplicate"):
        store.restore_rank_units_batch((1, 1), group_size=1, group_rank=0)
    assert not state_writer.has_slot(1)

    from batchgen.prefix_reuse.trajectory_commit import SnapshotArenaCorrupt

    with pytest.raises(SnapshotArenaCorrupt):
        store.restore_rank_units_batch((1,), group_size=3, group_rank=0)
    assert not state_writer.has_slot(1)


def test_restore_batch_rolls_back_all_slots_and_drains_stream_on_mid_batch_error(
    monkeypatch,
):
    """If allocation fails part way or _drain fails on chunk 1 after chunk 0
    enqueued H2D DMA, the copy stream is synchronized before re-raising and
    EVERY slot allocated by the batch is released."""

    profile = _full_profile()
    layout = SnapshotLayout(profile=profile)
    full = _full_chunks(seed=6)
    arena = _PageArena()

    # Case 1: slot exhaustion on the 2nd sequence rolls back the 1st sequence.
    pools_small = _make_pools(profile, num_slots=1)
    manager_small = _PoolBackedManager(pools_small, [0])
    writer_small = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: manager_small,
        profile=profile,
    )
    store_small = _store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=writer_small,
    )
    for sid in (1, 2):
        store_small.reserve(sid)
        store_small.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    store_small.retain_written()

    with pytest.raises(trajectory_restore.KDAStateSlotsExhausted):
        store_small.restore_rank_units_batch((1, 2), group_size=1, group_rank=0)
    assert manager_small.slots == {}
    assert manager_small.released == [1]

    # Case 2: mid-batch read failure in chunk 1 drains copy stream and rolls
    # back all 3 slots allocated for the batch.
    pools = _make_pools(profile, num_slots=4)
    manager = _PoolBackedManager(pools, [0, 1, 2])
    cuda = _FakeRestoreCUDA(allow_copy_immediately=True)
    pinned_sizes: list[int] = []
    cpu_torch = _make_fake_cuda_torch(cuda, pinned_sizes)
    monkeypatch.setattr(
        trajectory_restore,
        "_RESTORE_STAGING_TARGET_BYTES",
        layout.total_bytes,  # capacity = 1 sequence per chunk
    )
    monkeypatch.setattr(
        trajectory_restore,
        "_copy_kda_rows_from_host",
        cuda.copy_rows,
    )
    writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: manager,
        profile=profile,
        torch_module=cpu_torch,
    )
    store = _store(
        arena=arena,
        group_size=1,
        group_rank=0,
        full_chunks=full,
        state_writer=writer,
    )
    for sid in (10, 11, 12):
        store.reserve(sid)
        store.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    store.retain_written()

    orig_read_into = arena.read_into
    fail_on_arena = store.record_for(11).arena

    def flaky_read_into(target_arena, *, layout, unit_index=0, destination):
        if target_arena is fail_on_arena:
            raise OSError("simulated host KV read failure on chunk 1")
        return orig_read_into(
            target_arena,
            layout=layout,
            unit_index=unit_index,
            destination=destination,
        )

    monkeypatch.setattr(arena, "read_into", flaky_read_into)
    with pytest.raises(OSError, match="simulated host KV read failure"):
        store.restore_rank_units_batch((10, 11, 12), group_size=1, group_rank=0)

    # Copy stream synchronized before rollback, all 3 slots released, and
    # slab_in_flight reset so a subsequent retry succeeds cleanly.
    assert "copy stream drained after failure" in cuda.trace
    assert manager.slots == {}
    assert sorted(manager.released) == [10, 11, 12]
    assert writer._restore_transfer._slab_in_flight == [False, False]

    # Retry after fixing read_into succeeds and restores all 3 cleanly.
    monkeypatch.setattr(arena, "read_into", orig_read_into)
    outcomes = store.restore_rank_units_batch(
        (10, 11, 12), group_size=1, group_rank=0
    )
    assert len(outcomes) == 3
    cuda.flush_all()
    for sid in (10, 11, 12):
        slot = manager.get_sequence_state_item(sid)
        assert _pool_slot_bytes(pools, slot) == _chunk_bytes(full)


@pytest.mark.parametrize("layers,slots", [(3, 1), (3, 2), (2, 4)])
def test_snapshot_transfers_interleaved_conv_rows(layers, slots):
    width = 12
    backing = torch.arange(layers * (slots + 1) * 3 * width).to(torch.uint8).view(
        layers, slots + 1, 3 * width
    )
    expected = backing.clone()
    # Middle channel group, with the leading null row excluded.
    part = backing[:, 1:, width:2 * width]
    slab = torch.empty_like(part, memory_format=torch.contiguous_format)

    def copy_rows(source, destination):
        assert source.ndim == destination.ndim == 2
        assert source.stride(-1) == destination.stride(-1) == 1
        destination.copy_(source)

    trajectory_commit._copy_kda_slot_run(part, slab, copy_rows)
    part.zero_()
    trajectory_commit._copy_kda_slot_run(slab, part, copy_rows)
    assert torch.equal(backing, expected)


@pytest.mark.parametrize("write_group", [1, 8], ids=["dp8-to-tp8", "tp8-to-tp8"])
def test_eight_unit_wire_round_trip(monkeypatch, write_group):
    """Each rank restores only its own head, directly through the DMA slabs."""
    monkeypatch.setitem(globals(), "UNIT_COUNT", 8)
    monkeypatch.setattr(trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", 1)
    monkeypatch.setattr(trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 1)
    arena = _PageArena()
    full = _full_chunks(seed=172)
    sid = 19
    pinned = {}

    def storage(tensor):
        return tensor.untyped_storage().data_ptr()

    # CPU tensors stand in for both devices. Identify host memory by the
    # pin_memory request, so the compute side is free to reorder its tensors.
    def runtime(cuda):
        module = _make_fake_cuda_torch(cuda, [])
        allocate = module.empty

        def empty(*args, **kwargs):
            tensor = allocate(*args, **kwargs)
            if kwargs.get("pin_memory"):
                pinned[storage(tensor)] = tensor
            return tensor

        module.empty = staticmethod(empty)
        return module

    def guard(method):
        def checked(tensor, *args, **kwargs):
            assert storage(tensor) not in pinned
            return method(tensor, *args, **kwargs)
        return checked

    for name in ("permute", "transpose", "movedim"):
        monkeypatch.setattr(torch.Tensor, name, guard(getattr(torch.Tensor, name)))

    def dma(source, destination):
        assert source.is_contiguous() and destination.is_contiguous()
        assert (storage(source) in pinned) != (storage(destination) in pinned)
        destination.copy_(source)

    monkeypatch.setattr(trajectory_commit, "_copy_kda_rows_to_host", dma)
    monkeypatch.setattr(trajectory_restore, "_copy_kda_rows_from_host", dma)
    write, read = arena.write_unit, arena.read_into

    def check_write(record, *, unit_index, chunks):
        offset = chunks[0].data_ptr()
        for chunk in chunks:
            assert storage(chunk) in pinned and chunk.is_contiguous()
            assert chunk.data_ptr() == offset
            offset += chunk.numel()
        return write(record, unit_index=unit_index, chunks=chunks)

    def check_read(record, *, layout, unit_index, destination):
        assert storage(destination) in pinned and destination.is_contiguous()
        return read(record, layout=layout, unit_index=unit_index, destination=destination)

    monkeypatch.setattr(arena, "write_unit", check_write)
    monkeypatch.setattr(arena, "read_into", check_read)
    profile = _shard_profile(write_group)
    stores = []
    for rank in range(write_group):
        source = _state_manager(profile, 2, "vk")
        slot = source.allocate_state_item(sid)
        pools = (source.get_recurrent_tensors().transpose(-1, -2), *source.get_conv_tensors())
        for pool, chunk in zip(pools, _shard_chunks(full, write_group, rank), strict=True):
            row = pool[:, slot]
            row.copy_(chunk.view(row.dtype).view_as(row))
        cuda = _FakePrefillCUDA()
        cuda.allow_copy.set()
        reader = trajectory_commit.KDAStateSnapshotReader(
            state_manager_provider=lambda m=source: m, profile=profile, torch_module=runtime(cuda)
        )
        store = _store(arena=arena, group_size=write_group, group_rank=rank, snapshot_reader=reader)
        if rank == 0:
            owner = store
            owner.reserve(sid)
        else:
            store.adopt(owner.mirror_payload([sid]))
        stores.append(store)

    for store in stores:
        store.write_rank_units(sid, token_count=UNALIGNED_TOKENS)
    owner.retain_written()
    payload = owner.mirror_payload([sid])
    assert owner.record_for(sid).format_tag == payload[sid]["format_tag"] == "kda-kv-v1"
    for rank in range(8):
        target = _state_manager(_shard_profile(8), 2, "vk")
        writer = trajectory_restore.KDAStateSnapshotWriter(
            state_manager_provider=lambda m=target: m, profile=profile,
            torch_module=runtime(_FakeRestoreCUDA()),
        )
        store = _store(arena=arena, group_size=write_group, group_rank=0, state_writer=writer)
        store.adopt(payload)
        store.restore_rank_units(sid, group_size=8, group_rank=rank)
        pools = (target.get_recurrent_tensors().transpose(-1, -2), *target.get_conv_tensors())
        actual = _pool_slot_bytes(pools, target.get_sequence_state_item(sid))
        assert actual == _chunk_bytes(_shard_chunks(full, 8, rank))


def test_unit_failure_drains_workers_and_rolls_back_only_failed_record(monkeypatch):
    from threading import Barrier, Lock

    monkeypatch.setitem(globals(), "UNIT_COUNT", 8)
    arena = _PageArena()
    owner = _store(arena=arena, group_size=1, group_rank=0, full_chunks=_full_chunks(seed=31))
    other = _store(arena=arena, group_size=1, group_rank=0, full_chunks=_full_chunks(seed=59))
    other.reserve(13)
    other.write_rank_units(13, token_count=UNALIGNED_TOKENS)
    other.retain_written()
    unaffected = {page: bytes(data) for page, data in arena.pages.items()}
    before = arena.free_pages
    failed = owner.reserve(17).arena
    ready = Barrier(4, timeout=5)
    lock = Lock()
    active = set()
    writers = set()
    write, rollback = arena.write_unit, arena.rollback

    def inject(record, *, unit_index, chunks):
        with lock:
            assert record is failed
            assert not owner.is_written(17) and not owner.shared_map.get(17).written
            pages = record.unit_window(unit_index)[0]
            assert not active.intersection(pages)
            active.update(pages)
            writers.add(current_thread())
        try:
            if unit_index < 4:
                ready.wait()
            result = write(record, unit_index=unit_index, chunks=chunks)
            if unit_index == 2:
                raise OSError("partial write of unit 2")
            return result
        finally:
            with lock:
                active.difference_update(pages)

    def check_rollback(record):
        assert not active
        rollback(record)

    with monkeypatch.context() as patch:
        patch.setattr(arena, "write_unit", inject)
        patch.setattr(arena, "rollback", check_rollback)
        with pytest.raises(OSError, match="partial write of unit 2"):
            owner.write_rank_units(17, token_count=UNALIGNED_TOKENS)
    assert len(writers) == 4
    assert arena.free_pages == before
    assert arena.rolled_back == [failed.pseudo_sid]
    assert not owner.has_record(17) and owner.shared_map.get(17) is None
    owner.reserve(17)
    owner.write_rank_units(17, token_count=UNALIGNED_TOKENS)
    owner.retain_written()
    assert owner.is_written(17) and owner.shared_map.get(17).retained
    assert other.is_written(13) and other.shared_map.get(13).retained
    assert all(arena.pages[page] == data for page, data in unaffected.items())


def test_direct_page_io_isolated_across_groups_and_nonadjacent_unit_windows():
    """Each group maps its own layer order. No pseudo row operations exist."""
    from batchgen.prefix_reuse.trajectory_commit import (
        HostKVSnapshotArenaAllocator, SnapshotArena, _SnapshotHostView, _run_page_tasks,
    )
    from batchgen.prefix_reuse.trajectory_restore import HostKVSnapshotArenaReader

    class Pages:
        def __init__(self):
            self.data = torch.full((2, 17, 32), 0xAB, dtype=torch.uint8)

        def k_page_ptr(self, layer, page):
            return self.data[layer, page].data_ptr()

    views = {
        group: _SnapshotHostView(Pages(), layers=layers, page_bytes=32, page_count=17)
        for group, layers in enumerate(((1, 0), (0, 1)))
    }
    arena = SnapshotArena(
        storage_handle=0, pseudo_sid=-1,
        page_ids_by_group={
            0: tuple(range(0, 16, 2)) + tuple(range(1, 16, 2)),
            1: tuple(range(15, -1, -1)),
        },
        pages_per_group=16, capacity_bytes=16 * 128, payload_bytes=0, unit_count=8,
    )
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: views, page_tokens=1,
        host_page_bytes_all_layers=128, next_pseudo_sid=lambda: pytest.fail("pseudo write"),
    )
    reader = HostKVSnapshotArenaReader(
        host_views_provider=lambda: views, next_pseudo_sid=lambda: pytest.fail("pseudo read"),
    )
    layout = SnapshotLayout(profile=_shard_profile(8))
    units = split_chunks_into_units(_full_chunks(seed=13), profile=_full_profile(), unit_count=8)

    def write(unit):
        return allocator.write_unit(arena, unit_index=unit, chunks=units[unit])

    def read(unit):
        dst = torch.full((layout.total_bytes + 1,), 0xAB, dtype=torch.uint8)
        count = reader.read_into(arena, layout=layout, unit_index=unit, destination=dst)
        assert count == layout.total_bytes and dst[-1] == 0xAB
        assert torch.equal(dst[:-1], torch.cat(units[unit]))

    tasks = [(i,) for i in range(8)]
    assert _run_page_tasks(write, tasks) == (layout.total_bytes,) * 8
    for i in range(8):
        actual = torch.cat([
            views[group].data[layer, page]
            for group, pages in arena.unit_window(i).items()
            for layer in views[group].layers for page in pages
        ])
        assert torch.equal(actual[:layout.total_bytes], torch.cat(units[i]))
    _run_page_tasks(read, tasks)
    for view in views.values():
        assert torch.all(view.data[:, 16] == 0xAB)


def test_snapshot_host_views_accepts_page_split_k_only_and_rejects_v_cache(monkeypatch):
    """Dual-region K-only hosts include page-split FP8 aux groups alongside AoS K-only."""
    import sys
    from types import SimpleNamespace
    from batchgen.prefix_reuse.trajectory_commit import (
        SnapshotArenaCorrupt,
        snapshot_host_views,
    )

    class _FakeCoreEngine:
        @staticmethod
        def describe_host_kv_page_geometry(cfg):
            return {
                "has_v_cache": bool(cfg.has_v_cache),
                "is_page_split": bool(cfg.is_page_split),
                "k_page_bytes": int(cfg.k_page_bytes),
            }

    fake_loader = SimpleNamespace(core_engine=_FakeCoreEngine())
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", fake_loader)

    v0 = SimpleNamespace(uses_logical_layer_mapping=False)
    v1 = SimpleNamespace(uses_logical_layer_mapping=True)
    cfg0 = SimpleNamespace(
        num_layers=2, num_pages=10, has_v_cache=False, is_page_split=False, k_page_bytes=64
    )
    cfg1 = SimpleNamespace(
        num_layers=2,
        num_pages=10,
        has_v_cache=False,
        is_page_split=True,
        k_page_bytes=32,
        logical_to_physical_layer=[1, 0],
    )
    resolved = snapshot_host_views(lambda: {0: v0, 1: v1}, {0: cfg0, 1: cfg1})()
    assert resolved[0].layers == (0, 1) and resolved[0].page_bytes == 64
    assert resolved[1].layers == (1, 0) and resolved[1].page_bytes == 32

    cfg_v = SimpleNamespace(
        num_layers=1, num_pages=10, has_v_cache=True, is_page_split=False, k_page_bytes=64
    )
    with pytest.raises(SnapshotArenaCorrupt, match="K-only"):
        snapshot_host_views(lambda: {0: v0}, {0: cfg_v})()
