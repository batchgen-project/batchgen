"""Unit tests for Runtime Feature: KDA contiguous page sort and async decode restore pipeline.

Covers:
1. ``HostKVSnapshotArenaAllocator.allocate()`` ascending page-ID sorting for
   descending and fragmented post-eviction host pages (eliminating 46.2x DMA
   fragmentation before ``unit_window`` slicing).
2. ``_RESTORE_STAGING_TARGET_BYTES == 512 MiB`` sizing on K3.1-Pro TP8 shards
   and pre-sized ``_KDADecodeRestoreTransfer._wave_device`` (zero mid-wave
   reallocation and zero ``_unpack_stream.synchronize()``).
3. Vectorized ``_wire_copy`` numerical bit-exactness across ``kv`` and ``vk``
   layouts for contiguous, fragmented, shuffled, single-slot, and empty slot
   lists, plus O(1)-launch-per-pool verification and pinned async slot-index
   staging on CUDA.
4. Hot-path ``logging.debug`` guard on ``KDARecordStore`` (both Logger and
   stdlib ``logging`` module).
5. Non-blocking async restore primitives:
   - ``KDAStateSnapshotWriter.begin_restore_sequences`` /
     ``finish_restore_sequences`` / ``restore_sequences`` /
     ``abort_restore_sequences``
   - ``KDARecordStore.begin_restore_rank_units_batch`` /
     ``finish_restore_rank_units_batch`` / ``abort_restore_rank_units_batch``
   - ``kda_lifecycle.begin_restore_decode_states`` /
     ``finish_restore_decode_states`` / ``abort_restore_decode_states`` /
     ``restore_decode_states`` (K9 single path, true async overlap, zero CPU
     CUDA synchronize, rollback on failure/abort, safe ``None``/empty/resident
     handling, and minimal fake-store compatibility).
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from itertools import count, groupby
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from batchgen.prefix_reuse import trajectory_commit, trajectory_restore
from batchgen.prefix_reuse.kda_record_store import (
    KDARecordStateInvalid,
    _is_debug_enabled,
)
from batchgen.prefix_reuse.trajectory_commit import (
    HostKVSnapshotArenaAllocator,
    KDASnapshotProfile,
    KDAStateSnapshotReader,
    SnapshotLayout,
    _SnapshotHostView,
    _wire_copy,
)
from batchgen.prefix_reuse.trajectory_restore import (
    KDAStateSnapshotWriter,
    PendingRestoreHandle,
    TrajectoryRestoreError,
)
from batchgen.worker import kda_lifecycle
from tests.unit import test_kda_record_store as kda
from tests.unit import test_kda_snapshot_direct_dma as dma_test


class _DualStreamFakeCUDA:
    """Fake CUDA distinguishing copy_stream vs aux (pack/unpack) stream."""

    def __init__(self, *, aux_name: str = "pack"):
        self.aux_name = aux_name
        self.trace: list = []
        self.wave_buf_ptrs: list[int] = []
        self.pinned_sizes: list[int] = []
        self._streams: list = []
        self._event_id = 0
        self.compute_stream = self._Stream("compute", self)

    class _Stream:
        def __init__(self, name, cuda):
            self.name = name
            self._cuda = cuda

        def wait_event(self, event):
            self._cuda.trace.append(("wait", self.name, event.name))

        def synchronize(self):
            self._cuda.trace.append(("sync", self.name))

    def set_device(self, device):
        return None

    def Stream(self, *, device):
        name = "copy" if not self._streams else self.aux_name
        stream = self._Stream(name, self)
        self._streams.append(stream)
        return stream

    def stream(self, _stream):
        return nullcontext()

    def current_stream(self, *, device):
        return self.compute_stream

    def Event(self):
        cuda = self
        ev_name = f"ev_{self._event_id}"
        self._event_id += 1

        class _Ev:
            def __init__(self):
                self.name = ev_name

            def record(self, stream):
                cuda.trace.append(("record", stream.name, self.name))

            def synchronize(self):
                cuda.trace.append(("ev_sync", self.name))

        return _Ev()


def _make_dual_stream_torch(cuda: _DualStreamFakeCUDA):
    class _FakeTorch:
        uint8 = torch.uint8
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(size, *, dtype, device, pin_memory=False):
            t = torch.empty(size, dtype=dtype, device=device)
            if pin_memory:
                cuda.pinned_sizes.append(size)
            elif isinstance(size, tuple) and len(size) == 3:
                cuda.wave_buf_ptrs.append(int(t.data_ptr()))
            return t

    _FakeTorch.cuda = cuda
    return _FakeTorch

# ---------------------------------------------------------------------------
# 1. HostKVSnapshotArenaAllocator.allocate() ascending page sort
# ---------------------------------------------------------------------------


class _DescendingOrShuffledHostPages(dma_test._MultiGroupHostPages):
    """Host KV page backend with caller-specified pop order (e.g. descending)."""

    def __init__(self, *, free_order: list[int], num_layers: int = 2, page_bytes: int = 64):
        super().__init__(
            num_layers=num_layers,
            num_pages=len(free_order),
            page_bytes=page_bytes,
        )
        self._free = list(free_order)


def _count_ascending_runs(pages: tuple[int, ...]) -> int:
    return sum(1 for _ in groupby(enumerate(pages), key=lambda pair: pair[1] - pair[0]))


def test_allocator_sorts_descending_and_shuffled_pages_for_contiguous_dma():
    """Host backend pops strictly descending [375..0] (like HostPagedKVBackend)
    or shuffled post-eviction fragments; allocate() must sort ascending so
    unit_window slices into contiguous DMA runs and retain() succeeds."""
    n_pages = 376
    units = 8
    # Group 0 mimics HostPagedKVBackend's strictly descending pop [375, 374, ..., 0].
    g0 = _DescendingOrShuffledHostPages(free_order=list(range(n_pages - 1, -1, -1)))
    # Group 1 mimics fragmented post-eviction order (evens reversed + odds shuffled).
    evens = list(range(0, n_pages, 2))
    odds = list(range(1, n_pages, 2))
    g1 = _DescendingOrShuffledHostPages(free_order=list(reversed(evens)) + odds)

    views = {
        0: _SnapshotHostView(g0, layers=(0, 1), page_bytes=64, page_count=n_pages),
        1: _SnapshotHostView(g1, layers=(0, 1), page_bytes=64, page_count=n_pages),
    }
    pseudo = count(-1, -1)
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: views,
        page_tokens=1,
        host_page_bytes_all_layers=2 * 64 + 2 * 64,
        next_pseudo_sid=lambda: next(pseudo),
    )

    arena = allocator.allocate(page_count=n_pages, unit_count=units)
    expected_sorted = tuple(range(n_pages))
    assert arena.page_ids_by_group[0] == expected_sorted
    assert arena.page_ids_by_group[1] == expected_sorted

    # Every one of the 8 unit windows (47 pages each) collapses to 1 single run!
    for u in range(units):
        window = arena.unit_window(u)
        assert len(window[0]) == 47
        assert len(window[1]) == 47
        assert _count_ascending_runs(window[0]) == 1
        assert _count_ascending_runs(window[1]) == 1
        assert window[0] == tuple(range(u * 47, (u + 1) * 47))

    # Write + retain + read round-trip succeeds cleanly after sorting.
    payload = torch.arange(256, dtype=torch.uint8)
    for u in range(units):
        written = allocator.write_unit(arena, unit_index=u, chunks=(payload,))
        assert written == 256
    retained = allocator.retain(arena)
    assert retained.page_ids_by_group[0] == expected_sorted
    assert g0._resident == set(range(n_pages))
    assert g1._resident == set(range(n_pages))

    released = allocator.release(retained)
    assert released == {0: n_pages, 1: n_pages}


# ---------------------------------------------------------------------------
# 2. 512 MiB direct-DMA target sizing + pre-sized _wave_device (zero sync)
# ---------------------------------------------------------------------------


def test_restore_staging_target_512mib_k31_tp8_sizing():
    assert trajectory_restore._RESTORE_STAGING_TARGET_BYTES == 512 * 1024**2
    tp8_unit_profile = KDASnapshotProfile(
        num_kda_layers=69,
        num_heads=12,
        head_dim=128,
        conv_dim=12 * 128,
        conv_width=4,
        recurrent_element_bytes=4,
        conv_element_bytes=2,
    )
    shard_layout = SnapshotLayout(profile=tp8_unit_profile)
    assert shard_layout.total_bytes == 56_171_520
    cap = max(
        1, trajectory_restore._RESTORE_STAGING_TARGET_BYTES // shard_layout.total_bytes
    )
    assert cap == 9
    # 512 decode sequences take 57 chunks at cap=9 (vs 128 at cap=4).
    assert (512 + cap - 1) // cap == 57
    assert 2 * cap * shard_layout.total_bytes <= 1024**3


@pytest.mark.parametrize("use_direct_dma", [True, False])
def test_wave_device_presized_at_init_no_midwave_realloc_or_unpack_sync(
    monkeypatch, use_direct_dma
):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    src_mgr = kda._state_manager(profile, 8, "kv")
    dst_mgr = kda._state_manager(profile, 8, "kv")
    for sid in range(1, 6):
        slot = src_mgr.allocate_state_item(sid)
        src_mgr.get_recurrent_tensors()[:, slot].fill_(float(sid) * 1.5)
        src_mgr.get_conv_qkv_tensor()[:, slot].fill_(float(sid) * 0.25)

    snap_reader = KDAStateSnapshotReader(
        state_manager_provider=lambda: src_mgr,
        profile=profile,
        torch_module=torch,
    )
    restore_cuda = _DualStreamFakeCUDA(aux_name="unpack")

    def fake_dma(
        device_buf, group_layer_bases, group_page_bytes, group_page_counts,
        unit_page_ids, unit_byte_len, *, to_host
    ):
        if not to_host and not use_direct_dma:
            return False
        dma_test._reference_plan_and_copy(
            device_buf, group_layer_bases, group_page_bytes, group_page_counts,
            unit_page_ids, unit_byte_len, to_host=to_host,
        )
        return True

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", fake_dma)
    monkeypatch.setattr(
        trajectory_restore, "_copy_kda_rows_from_host", lambda src, dst: dst.copy_(src)
    )
    monkeypatch.setattr(
        trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 3 * layout.total_bytes
    )

    writer = KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_mgr,
        profile=profile,
        torch_module=_make_dual_stream_torch(restore_cuda),
    )
    store, *_ = dma_test._build_dual_group_host_store(
        profile=profile,
        unit_count=4,
        snapshot_reader=snap_reader,
        state_writer=writer,
    )
    for sid in range(1, 6):
        store.reserve(sid)
    store.write_rank_units_batch([(sid, 64) for sid in range(1, 6)])
    store.retain_written()

    # Wave 1: 1 sequence -> pre-sized 2 x capacity(=3) buffers created at init.
    store.restore_rank_units_batch([1], group_size=1, group_rank=0)
    transfer = writer._restore_transfer
    assert transfer is not None
    assert len(restore_cuda.wave_buf_ptrs) == 2
    assert transfer._wave_device[0].shape[0] == 3
    assert transfer._wave_device[1].shape[0] == 3
    init_ptrs = list(restore_cuda.wave_buf_ptrs)
    assert not any(op[0] == "sync" for op in restore_cuda.trace)

    # Wave 2: 4 sequences (exceeding wave 1's 1 row!) -> ZERO realloc, ZERO unpack sync!
    restore_cuda.trace.clear()
    store.restore_rank_units_batch([2, 3, 4, 5], group_size=1, group_rank=0)
    assert restore_cuda.wave_buf_ptrs == init_ptrs
    assert not any(op == ("sync", "unpack") for op in restore_cuda.trace)
    assert not any(op == ("sync", "copy") for op in restore_cuda.trace)

    for sid in range(1, 6):
        slot = dst_mgr.get_sequence_state_item(sid)
        assert torch.all(dst_mgr.get_recurrent_tensors()[:, slot] == float(sid) * 1.5)
        assert torch.all(dst_mgr.get_conv_qkv_tensor()[:, slot] == float(sid) * 0.25)

    transfer.close()


# ---------------------------------------------------------------------------
# 3. Vectorized _wire_copy parity & O(1) launch count per pool
# ---------------------------------------------------------------------------


def _reference_wire_copy(pools, slots, wire, layout, *, pack):
    """Original per-slot loop reference for numerical parity checks."""
    units = wire.size(1)
    regions = wire.split([size // units for size in layout.chunk_bytes], dim=2)
    for idx, slot in enumerate(slots):
        for pool, region in zip(pools, regions, strict=True):
            live = pool.narrow(1, slot, 1)
            part = region.narrow(0, idx, 1).view(pool.dtype)
            part = part.view(1, units, pool.size(0), -1, *pool.shape[3:])
            target = live.unflatten(2, (units, -1)).movedim(0, 2)
            if pack:
                part.copy_(target)
            else:
                target.copy_(part)


@pytest.mark.parametrize("layout_order", ["kv", "vk"])
@pytest.mark.parametrize(
    "slots",
    [
        (),
        (7,),
        (3, 4, 5, 6),
        (1, 4, 7, 9, 13),
        (12, 2, 10, 0, 6),
    ],
)
def test_vectorized_wire_copy_matches_reference_bit_exact(layout_order, slots):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    units = 4
    num_slots = 16

    mgr_vec = kda._state_manager(profile, num_slots, layout_order)
    mgr_ref = kda._state_manager(profile, num_slots, layout_order)
    pools_vec = trajectory_commit._snapshot_dma_pools(mgr_vec, layout_order)
    pools_ref = trajectory_commit._snapshot_dma_pools(mgr_ref, layout_order)

    # Seed pools with distinct sentinel bytes to detect any out-of-slot clobber.
    gen = torch.Generator().manual_seed(2026)
    for pv, pr in zip(pools_vec, pools_ref, strict=True):
        init = (
            torch.randint(
                1, 200, (*pv.shape, pv.element_size()), dtype=torch.uint8, generator=gen
            )
            .view(pv.dtype)
            .squeeze(-1)
        )
        pv.copy_(init)
        pr.copy_(init)

    unit_bytes = layout.total_bytes // units
    wire = torch.randint(
        0, 256, (len(slots), units, unit_bytes), dtype=torch.uint8, generator=gen
    )

    # Test unpack (pack=False)
    _reference_wire_copy(pools_ref, slots, wire, layout, pack=False)
    slot_idx = (
        torch.tensor(slots, dtype=torch.long) if len(slots) > 1 else None
    )
    _wire_copy(pools_vec, slots, wire, layout, pack=False, slot_indices=slot_idx)
    for pv, pr in zip(pools_vec, pools_ref, strict=True):
        assert torch.equal(
            pv.contiguous().view(torch.uint8), pr.contiguous().view(torch.uint8)
        )

    # Test pack (pack=True)
    wire_ref = torch.zeros_like(wire)
    wire_vec = torch.zeros_like(wire)
    _reference_wire_copy(pools_ref, slots, wire_ref, layout, pack=True)
    _wire_copy(pools_vec, slots, wire_vec, layout, pack=True, slot_indices=slot_idx)
    assert torch.equal(wire_vec, wire_ref)


def test_vectorized_wire_copy_uses_one_index_copy_per_pool_for_fragmented_slots(
    monkeypatch,
):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    units = 4
    mgr = kda._state_manager(profile, 16, "kv")
    pools = trajectory_commit._snapshot_dma_pools(mgr, "kv")
    unit_bytes = layout.total_bytes // units
    fragmented_slots = (0, 2, 4, 6, 8)
    wire = torch.randint(
        0, 256, (len(fragmented_slots), units, unit_bytes), dtype=torch.uint8
    )

    calls = 0
    orig_index_copy = torch.Tensor.index_copy_

    def spy_index_copy(self, dim, index, source):
        nonlocal calls
        calls += 1
        return orig_index_copy(self, dim, index, source)

    monkeypatch.setattr(torch.Tensor, "index_copy_", spy_index_copy)
    _wire_copy(pools, fragmented_slots, wire, layout, pack=False)
    # 4 pools (recurrent + conv_q/k/v) -> 4 batched launches, NOT 4 * 5 = 20!
    assert calls == 4


def test_stage_wave_slot_indices_uses_cached_pinned_async_h2d_on_cuda(monkeypatch):
    """Verify _stage_wave_slot_indices allocates pinned host staging once and
    copies with non_blocking=True on unpack_stream when targeting CUDA."""
    cuda = _DualStreamFakeCUDA(aux_name="unpack")
    transfer = trajectory_restore._KDADecodeRestoreTransfer(
        _make_dual_stream_torch(cuda),
        torch.device("cpu"),
        kda._shard_profile(4),
        4,
    )
    try:
        # Pretend target device is CUDA while keeping CPU-backed tensors.
        fake_dev = SimpleNamespace(type="cuda")
        transfer._device = fake_dev

        pinned_allocs = []
        non_blocking_copies = []
        orig_empty = torch.empty
        orig_copy = torch.Tensor.copy_

        def fake_empty(*size, dtype=None, device=None, pin_memory=False, **kw):
            if pin_memory:
                pinned_allocs.append(size)
            actual_dev = "cpu" if device is fake_dev else device
            return orig_empty(*size, dtype=dtype, device=actual_dev, **kw)

        def spy_copy(self, src, non_blocking=False):
            if non_blocking:
                non_blocking_copies.append((int(src.numel()), non_blocking))
            return orig_copy(self, src, non_blocking=False)

        class _FakeCudaEv:
            def __init__(self):
                self.records = 0
                self.syncs = 0

            def record(self, _stream):
                self.records += 1

            def synchronize(self):
                self.syncs += 1

        monkeypatch.setattr(torch, "empty", fake_empty)
        monkeypatch.setattr(torch.Tensor, "copy_", spy_copy)
        monkeypatch.setattr(torch.cuda, "Event", _FakeCudaEv)
        monkeypatch.setattr(torch.cuda, "stream", lambda _s: nullcontext())

        unpack_stream = object()
        # Contiguous slots -> returns None (no H2D needed!).
        assert transfer._stage_wave_slot_indices([2, 3, 4, 5], unpack_stream) is None
        assert pinned_allocs == []

        # Fragmented wave 1 -> allocates ring 0 pinned host + dev, async non_blocking H2D.
        idx1 = transfer._stage_wave_slot_indices([1, 4, 7, 11], unpack_stream)
        assert idx1.tolist() == [1, 4, 7, 11]
        assert len(pinned_allocs) == 1
        assert non_blocking_copies == [(4, True)]

        # Fragmented wave 2 -> uses ring 1.
        idx2 = transfer._stage_wave_slot_indices([0, 3, 9], unpack_stream)
        assert idx2.tolist() == [0, 3, 9]
        assert len(pinned_allocs) == 2

        # Fragmented wave 3 -> reuses ring 0 (no new pinned alloc!).
        idx3 = transfer._stage_wave_slot_indices([2, 8], unpack_stream)
        assert idx3.tolist() == [2, 8]
        assert len(pinned_allocs) == 2
        assert transfer._slot_idx_done[0].syncs == 1
    finally:
        transfer.close()


# ---------------------------------------------------------------------------
# 4. Hot-path logging.debug guard
# ---------------------------------------------------------------------------


def test_kda_record_store_guards_debug_logging_on_hot_paths():
    assert isinstance(_is_debug_enabled(logging), bool)

    class _SpyLogger:
        def __init__(self, debug_on: bool):
            self._debug_on = debug_on
            self.debug_calls = 0
            self.info_calls = 0

        def isEnabledFor(self, level: int) -> bool:
            return self._debug_on if level == logging.DEBUG else True

        def debug(self, *args, **kwargs):
            self.debug_calls += 1

        def info(self, *args, **kwargs):
            self.info_calls += 1

        def exception(self, *args, **kwargs):
            pass

    for debug_on in (False, True):
        spy = _SpyLogger(debug_on=debug_on)
        profile = kda._full_profile()
        src_mgr = kda._state_manager(profile, 4, "kv")
        dst_mgr = kda._state_manager(profile, 4, "kv")
        src_mgr.allocate_state_item(10)
        src_mgr.allocate_state_item(11)
        reader = KDAStateSnapshotReader(
            state_manager_provider=lambda _m=src_mgr: _m, profile=profile, torch_module=torch
        )
        writer = KDAStateSnapshotWriter(
            state_manager_provider=lambda _m=dst_mgr: _m, profile=profile, torch_module=torch
        )
        store, *_ = dma_test._build_dual_group_host_store(
            profile=profile,
            unit_count=4,
            snapshot_reader=reader,
            state_writer=writer,
        )
        store._logger = spy
        store.reserve(10)
        store.reserve(11)
        store.write_rank_units_batch([(10, 64), (11, 64)])
        store.retain_written()
        store.restore_rank_units_batch([10, 11], group_size=1, group_rank=0)
        if debug_on:
            assert spy.debug_calls >= 4
        else:
            assert spy.debug_calls == 0


# ---------------------------------------------------------------------------
# 5. Async decode restore pipeline (trajectory_restore + store + kda_lifecycle)
# ---------------------------------------------------------------------------


def _build_populated_cuda_store(monkeypatch, *, unit_count: int = 4, sids=(10, 11, 12, 13)):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    src_mgr = kda._state_manager(profile, 12, "kv")
    dst_mgr = kda._state_manager(profile, 12, "kv")
    gen = torch.Generator().manual_seed(777)
    for sid in sids:
        slot = src_mgr.allocate_state_item(sid)
        for pool in (src_mgr.get_recurrent_tensors(), *src_mgr.get_conv_tensors()):
            vals = (
                torch.randint(
                    1, 200, (*pool[:, slot].shape, pool.element_size()),
                    dtype=torch.uint8, generator=gen,
                )
                .view(pool.dtype)
                .squeeze(-1)
            )
            pool[:, slot].copy_(vals)

    snap_reader = KDAStateSnapshotReader(
        state_manager_provider=lambda: src_mgr, profile=profile, torch_module=torch
    )
    restore_cuda = _DualStreamFakeCUDA(aux_name="unpack")
    monkeypatch.setattr(
        trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_restore, "_copy_kda_rows_from_host", lambda src, dst: dst.copy_(src)
    )
    writer = KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_mgr,
        profile=profile,
        torch_module=_make_dual_stream_torch(restore_cuda),
    )
    store, *_ = dma_test._build_dual_group_host_store(
        profile=profile,
        unit_count=unit_count,
        snapshot_reader=snap_reader,
        state_writer=writer,
    )
    for sid in sids:
        store.reserve(sid)
    store.write_rank_units_batch([(sid, 128) for sid in sids])
    store.retain_written()
    return store, src_mgr, dst_mgr, writer, restore_cuda


def test_async_decode_restore_overlaps_and_matches_sync_restore_bit_exact(monkeypatch):
    """begin_restore_decode_states launches async without blocking compute_stream;
    finish_restore_decode_states issues compute_stream.wait_event with zero CPU
    CUDA sync and produces bit-exact equivalence with restore_decode_states."""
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
    sids = (10, 11, 12, 13, 14)
    store_async, src_a, dst_a, writer_a, cuda_a = _build_populated_cuda_store(
        monkeypatch, sids=sids
    )
    store_sync, src_s, dst_s, writer_s, cuda_s = _build_populated_cuda_store(
        monkeypatch, sids=sids
    )

    # Gate the background DMA thread so we prove begin() returns immediately!
    dma_entered = Event()
    allow_dma = Event()
    orig_dma = trajectory_commit._dma_kda_snapshot_pages_batch

    def gated_dma(*args, **kwargs):
        dma_entered.set()
        assert allow_dma.wait(5), "background restore DMA gate timed out"
        return orig_dma(*args, **kwargs)

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", gated_dma)

    # Pre-bind sid 10 as already-resident (ON_HOLD) on both managers.
    slot10_a = dst_a.allocate_state_item(10)
    dst_a.get_recurrent_tensors()[:, slot10_a].fill_(99.0)
    slot10_s = dst_s.allocate_state_item(10)
    dst_s.get_recurrent_tensors()[:, slot10_s].fill_(99.0)

    # Async path: begin -> returns BEFORE DMA completes -> compute_stream untouched!
    pending = kda_lifecycle.begin_restore_decode_states(
        store_async,
        (10, 11, 12, 13),
        group_size=1,
        group_rank=0,
        rank=0,
    )
    assert pending is not None
    assert pending.sequence_ids == (11, 12, 13)
    assert dma_entered.wait(5)
    # compute_stream has NOT waited yet during begin!
    assert not any(op[0] == "wait" and op[1] == "compute" for op in cuda_a.trace)
    # Concurrent begin for another unslotted sequence while in-flight is rejected loudly.
    with pytest.raises(KDARecordStateInvalid, match="already in progress"):
        kda_lifecycle.begin_restore_decode_states(
            store_async, [14], group_size=1, group_rank=0, rank=0
        )

    # Unblock background DMA and finish at boundary t.
    allow_dma.set()
    restored_count = kda_lifecycle.finish_restore_decode_states(
        SimpleNamespace(facts=SimpleNamespace(rank=0)), pending
    )
    assert restored_count == 3
    # Zero CPU CUDA stream sync; compute_stream waits on restore_done!
    assert not any(op[0] == "sync" for op in cuda_a.trace)
    assert cuda_a.trace[-1][0] == "wait" and cuda_a.trace[-1][1] == "compute"

    # Double finish is rejected loudly.
    with pytest.raises(RuntimeError, match="already finished"):
        kda_lifecycle.finish_restore_decode_states(None, pending)

    # Sync path through the same K9 single path.
    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", orig_dma)
    sync_restored = kda_lifecycle.restore_decode_states(
        store_sync, (10, 11, 12, 13), group_size=1, group_rank=0, rank=0
    )
    assert sync_restored == (11, 12, 13)

    # Bit-exact parity between async and sync restored slots, and ON_HOLD sid 10 untouched!
    assert torch.all(dst_a.get_recurrent_tensors()[:, slot10_a] == 99.0)
    assert torch.all(dst_s.get_recurrent_tensors()[:, slot10_s] == 99.0)
    pools_a = (dst_a.get_recurrent_tensors(), *dst_a.get_conv_tensors())
    pools_s = (dst_s.get_recurrent_tensors(), *dst_s.get_conv_tensors())
    src_pools = (src_a.get_recurrent_tensors(), *src_a.get_conv_tensors())
    for sid in (11, 12, 13):
        sa = dst_a.get_sequence_state_item(sid)
        ss = dst_s.get_sequence_state_item(sid)
        so = src_a.get_sequence_state_item(sid)
        assert kda._pool_slot_bytes(pools_a, sa) == kda._pool_slot_bytes(pools_s, ss)
        assert kda._pool_slot_bytes(pools_a, sa) == kda._pool_slot_bytes(src_pools, so)

    writer_a._restore_transfer.close()
    writer_s._restore_transfer.close()


def test_lifecycle_handles_none_empty_already_resident_and_minimal_fake_store():
    # None store / empty sequence_ids -> None handle, finish(ctx, None) == 0.
    assert (
        kda_lifecycle.begin_restore_decode_states(
            None, [1, 2], group_size=1, group_rank=0, rank=0
        )
        is None
    )
    assert kda_lifecycle.finish_restore_decode_states(None, None) == 0
    kda_lifecycle.abort_restore_decode_states(None)

    # Minimal fake store implementing only state_writer_has_slot + restore_rank_units_batch.
    calls = []

    class _MinimalStore:
        def __init__(self, live: set[int]):
            self._live = set(live)

        def state_writer_has_slot(self, sid: int) -> bool:
            return int(sid) in self._live

        def restore_rank_units_batch(self, sids, *, group_size: int, group_rank: int):
            calls.append((tuple(sids), group_size, group_rank))
            self._live.update(int(s) for s in sids)
            return tuple((0, 0) for _ in sids)

    store = _MinimalStore(live={1, 2})
    # All already resident -> begin returns None.
    assert (
        kda_lifecycle.begin_restore_decode_states(
            store, [1, 2], group_size=8, group_rank=3, rank=3
        )
        is None
    )
    assert (
        kda_lifecycle.begin_restore_decode_states(
            store, [], group_size=8, group_rank=3, rank=3
        )
        is None
    )

    # Mixed live + prefilled -> begin filters to prefilled, finish delegates cleanly.
    handle = kda_lifecycle.begin_restore_decode_states(
        store, [1, 3, 2, 4], group_size=8, group_rank=3, rank=3
    )
    assert handle is not None
    assert handle.sequence_ids == (3, 4)
    assert calls == []
    assert kda_lifecycle.finish_restore_decode_states(object(), handle) == 2
    assert calls == [((3, 4), 8, 3)]


def test_async_restore_failure_and_abort_rollback_slots_and_unlock(monkeypatch):
    store, _src, dst_mgr, writer, cuda = _build_populated_cuda_store(
        monkeypatch, sids=(20, 21, 22)
    )

    # 1) Mid-wave DMA failure during async restore -> finish rolls back slots & unlocks!
    def boom_dma(*args, **kwargs):
        raise RuntimeError("injected async restore DMA error")

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", boom_dma)
    pending = kda_lifecycle.begin_restore_decode_states(
        store, [20, 21, 22], group_size=1, group_rank=0, rank=0
    )
    assert pending is not None
    with pytest.raises(RuntimeError, match="injected async restore DMA error"):
        kda_lifecycle.finish_restore_decode_states(None, pending)
    assert not any(dst_mgr.has_sequence_state_item(sid) for sid in (20, 21, 22))
    assert not store._decode_restore_lock.locked()

    # 2) Explicit abort_restore_decode_states drains, releases slots, unlocks, and is idempotent!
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
    pending2 = kda_lifecycle.begin_restore_decode_states(
        store, [20, 21], group_size=1, group_rank=0, rank=0
    )
    assert pending2 is not None
    kda_lifecycle.abort_restore_decode_states(pending2)
    # Idempotent second abort is a safe no-op.
    kda_lifecycle.abort_restore_decode_states(pending2)
    assert not dst_mgr.has_sequence_state_item(20)
    assert not dst_mgr.has_sequence_state_item(21)
    assert not store._decode_restore_lock.locked()

    # 3) Retry after abort succeeds cleanly!
    restored = kda_lifecycle.restore_decode_states(
        store, [20, 21, 22], group_size=1, group_rank=0, rank=0
    )
    assert restored == (20, 21, 22)
    assert all(dst_mgr.has_sequence_state_item(sid) for sid in (20, 21, 22))
    writer._restore_transfer.close()


def test_writer_begin_finish_and_restore_sequences_direct_api():
    """Verify KDAStateSnapshotWriter.begin_restore_sequences /
    finish_restore_sequences / restore_sequences directly (CPU path + empty/None)."""
    profile = kda._full_profile()
    unit_prof = kda._shard_profile(4)
    layout = SnapshotLayout(profile=profile)
    dst_mgr = kda._state_manager(profile, 4, "kv")
    dst_mgr.allocate_state_item(50)
    dst_mgr.allocate_state_item(51)
    writer = KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_mgr, profile=profile, torch_module=torch
    )

    assert writer.finish_restore_sequences(None) == 0
    empty_handle = writer.begin_restore_sequences(
        (), unit_profile=unit_prof, unit_indices=(0, 1, 2, 3), read_unit_into=lambda *a: 0
    )
    assert isinstance(empty_handle, PendingRestoreHandle)
    assert writer.finish_restore_sequences(empty_handle) == 0

    handle = writer.begin_restore_sequences(
        (50,),
        unit_profile=unit_prof,
        unit_indices=(0, 1, 2, 3),
        read_unit_into=lambda sid, unit, dst: dst.fill_(unit + 1),
    )
    assert handle.sequence_ids == (50,)
    assert writer.finish_restore_sequences(handle) == 1
    assert handle.outcomes == ((0, layout.total_bytes),)
    with pytest.raises(TrajectoryRestoreError, match="already finished"):
        writer.finish_restore_sequences(handle)

    count_restored = writer.restore_sequences(
        (51,),
        unit_profile=unit_prof,
        unit_indices=(0, 1, 2, 3),
        read_unit_into=lambda sid, unit, dst: dst.fill_(7),
    )
    assert count_restored == 1
