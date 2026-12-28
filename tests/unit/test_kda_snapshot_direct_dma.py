"""Unit tests for direct GPU DMA and native CPU KDA snapshot page transfers.

Covers:
* ``_SnapshotHostView`` layer base caching and linear-stride verification;
* Direct GPU DMA offload (``_KDAPrefillTransfer``) and restore
  (``_KDADecodeRestoreTransfer``) with reusable wave GPU buffers (0 persistent
  HBM between waves), zero pinned bounce slabs, single wave-end sync on
  offload, and GPU-GPU event ordering (zero host sync) on restore;
* Clean fallback when ``dma_kda_snapshot_pages_batch`` returns ``False``
  (unpinned Host KV pages) to pinned host slabs + ``copy_kda_snapshot_pages_cpu``
  and then to ``_copy_snapshot_pages``;
* Multi-group primary + auxiliary page-split regions with reversed physical
  layer order and non-contiguous pages, plus C++17 planner parity against
  ``core/KV_Storage/kda_snapshot_page_transfer.h``.
"""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from itertools import count, groupby
from pathlib import Path

import pytest
import torch

from batchgen.prefix_reuse import trajectory_commit, trajectory_restore
from batchgen.prefix_reuse.kda_record_map import (
    KDARecordMapGeometry,
    KDARecordSharedMap,
)
from batchgen.prefix_reuse.kda_record_store import (
    KDARecordStore,
    record_page_count,
)
from batchgen.prefix_reuse.trajectory_commit import (
    HostKVSnapshotArenaAllocator,
    SnapshotArenaCorrupt,
    SnapshotLayout,
    _SnapshotHostView,
    split_chunks_into_units,
)
from batchgen.prefix_reuse.trajectory_restore import (
    HostKVSnapshotArenaReader,
)
from tests.unit import test_kda_record_store as kda

REPO_ROOT = Path(__file__).resolve().parents[2]


class _MultiGroupHostPages:
    """Real memory-backed Host KV group with configurable layer order & stride."""

    def __init__(
        self,
        *,
        num_layers: int,
        num_pages: int,
        page_bytes: int,
        sentinel: int = 0xAB,
        non_linear_stride: bool = False,
    ):
        self.num_layers = int(num_layers)
        self.num_pages = int(num_pages)
        self.page_bytes = int(page_bytes)
        self._non_linear = bool(non_linear_stride)
        stride_pages = 2 if self._non_linear else 1
        self.data = torch.full(
            (num_layers, num_pages * stride_pages, page_bytes),
            sentinel,
            dtype=torch.uint8,
        )
        # Non-contiguous free list order to exercise run splitting/merging.
        evens = list(range(0, num_pages, 2))
        odds = list(range(1, num_pages, 2))
        self._free = evens + list(reversed(odds))
        self._chains: dict[int, list[int]] = {}
        self._rows: dict[int, list[int]] = {}
        self._resident: set[int] = set()

    def k_page_ptr(self, layer: int, page: int) -> int:
        idx = page * 2 if self._non_linear else page
        return int(self.data[layer, idx].data_ptr())

    def register_sequences(self, sids) -> None:
        for sid in sids:
            self._chains.setdefault(int(sid), [])
            self._rows.setdefault(int(sid), [])

    def allocate_pages_for_sequences(self, requests) -> None:
        for sid, tokens in requests:
            need = int(tokens)
            if len(self._free) < need:
                raise RuntimeError("Insufficient free pages")
            taken = [self._free.pop(0) for _ in range(need)]
            self._chains[int(sid)].extend(taken)
            self._rows[int(sid)].extend(taken)

    def build_page_table(self, sids):
        return [list(self._rows[int(sid)]) for sid in sids]

    def set_sequence_pages(self, sid: int, page_ids) -> None:
        self._rows[int(sid)] = [int(p) for p in page_ids]

    def retain_sequence_pages(self, sid: int, page_ids):
        pages = [int(p) for p in page_ids]
        chain = self._chains[int(sid)]
        for p in pages:
            chain.remove(p)
            self._resident.add(p)
        return pages

    def release_sequence_pages(self, sids) -> None:
        for sid in sids:
            for p in self._chains.pop(int(sid), []):
                self._free.append(p)

    def release_resident_pages(self, page_ids) -> None:
        for p in page_ids:
            self._resident.remove(int(p))
            self._free.append(int(p))

    def unregister_sequences(self, sids) -> None:
        for sid in sids:
            self._rows.pop(int(sid), None)


def _reference_plan_and_copy(
    buf: torch.Tensor,
    group_layer_bases,
    group_page_bytes,
    group_page_counts,
    unit_page_ids,
    unit_byte_len: int,
    *,
    to_host: bool,
) -> list[tuple[int, int, int, int, int]]:
    """Exact Python mirror of C++ PlanSnapshotPageCopies + CopySnapshotPagesCpu."""
    assert buf.dtype == torch.uint8 and buf.is_contiguous()
    flat = buf.reshape(-1)
    assert flat.numel() == len(unit_page_ids) * unit_byte_len
    base_buf = int(flat.data_ptr())
    segments: list[tuple[int, int, int, int, int]] = []
    for u, per_group in enumerate(unit_page_ids):
        cursor = base_buf + u * unit_byte_len
        remaining = unit_byte_len
        for g, pages in enumerate(per_group):
            page_bytes = int(group_page_bytes[g])
            page_count = int(group_page_counts[g])
            if any(p < 0 or p >= page_count for p in pages):
                raise SnapshotArenaCorrupt("snapshot page outside Host KV region")
            runs = []
            for _, run in groupby(enumerate(pages), key=lambda pair: pair[1] - pair[0]):
                run_items = list(run)
                runs.append((run_items[0][1], len(run_items)))
            for layer_idx, layer_base in enumerate(group_layer_bases[g]):
                if not layer_base:
                    raise SnapshotArenaCorrupt("null Host KV page")
                for first_page, run_count in runs:
                    host = int(layer_base) + first_page * page_bytes
                    room = run_count * page_bytes
                    take = min(room, remaining)
                    if take:
                        segments.append((host, cursor, take, g, layer_idx))
                        if to_host:
                            ctypes.memmove(host, cursor, take)
                        else:
                            ctypes.memmove(cursor, host, take)
                        cursor += take
                        remaining -= take
                    if remaining == 0:
                        break
                if remaining == 0:
                    break
            if remaining == 0:
                break
        if remaining != 0:
            raise SnapshotArenaCorrupt("snapshot exceeds Host KV page window")
    return segments


class _RecordingCUDA:
    """Fake CUDA runtime recording stream ops, syncs, and allocations."""

    def __init__(self):
        self.trace: list = []
        self.pinned_sizes: list[int] = []
        self.wave_buf_ptrs: list[int] = []
        self.compute_stream = self._ComputeStream(self)
        self._event_id = 0

    class _ComputeStream:
        def __init__(self, cuda):
            self._cuda = cuda

        def wait_event(self, event):
            self._cuda.trace.append(("compute_wait", event.name))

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
        idx = self._event_id
        self._event_id += 1
        name = f"ev_{idx}"

        class _Ev:
            def __init__(self):
                self.name = name

            def record(self, stream):
                who = "compute" if stream is cuda.compute_stream else "copy"
                cuda.trace.append(("record", who, self.name))

            def synchronize(self):
                cuda.trace.append(("ev_sync", self.name))

        return _Ev()

    def wait_event(self, event):
        self.trace.append(("copy_wait", event.name))

    def synchronize(self):
        self.trace.append(("stream_sync",))


def _make_recording_torch(cuda: _RecordingCUDA):
    class _FakeTorch:
        uint8 = torch.uint8
        inference_mode = staticmethod(torch.inference_mode)

        @staticmethod
        def empty(size, *, dtype, device, pin_memory=False):
            tensor = torch.empty(size, dtype=dtype, device=device)
            if pin_memory:
                cuda.pinned_sizes.append(size)
            elif isinstance(size, tuple) and len(size) == 3:
                cuda.wave_buf_ptrs.append(int(tensor.data_ptr()))
            return tensor

    _FakeTorch.cuda = cuda
    return _FakeTorch


def _build_dual_group_host_store(
    *,
    profile,
    unit_count: int,
    group_size: int = 1,
    group_rank: int = 0,
    num_pages: int = 256,
    primary_page_bytes: int = 96,
    aux_page_bytes: int = 16,
    primary_layers: tuple[int, ...] = (1, 0),
    aux_layers: tuple[int, ...] = (0, 1),
    non_linear: bool = False,
    snapshot_reader=None,
    state_writer=None,
):
    g0 = _MultiGroupHostPages(
        num_layers=len(primary_layers),
        num_pages=num_pages,
        page_bytes=primary_page_bytes,
        sentinel=0xAA,
        non_linear_stride=non_linear,
    )
    g1 = _MultiGroupHostPages(
        num_layers=len(aux_layers),
        num_pages=num_pages,
        page_bytes=aux_page_bytes,
        sentinel=0xBB,
        non_linear_stride=non_linear,
    )
    views = {
        0: _SnapshotHostView(g0, layers=primary_layers, page_bytes=primary_page_bytes, page_count=num_pages),
        1: _SnapshotHostView(g1, layers=aux_layers, page_bytes=aux_page_bytes, page_count=num_pages),
    }
    host_page_bytes_all_layers = (
        len(primary_layers) * primary_page_bytes + len(aux_layers) * aux_page_bytes
    )
    pseudo_ids = count(-1, -1)
    allocator = HostKVSnapshotArenaAllocator(
        host_views_provider=lambda: views,
        page_tokens=1,
        host_page_bytes_all_layers=host_page_bytes_all_layers,
        next_pseudo_sid=lambda: next(pseudo_ids),
    )
    reader = HostKVSnapshotArenaReader(
        host_views_provider=lambda: views,
        next_pseudo_sid=lambda: next(pseudo_ids),
    )
    pages_per_record = record_page_count(
        rank_profile=profile,
        group_size=group_size,
        unit_count=unit_count,
        host_page_bytes_all_layers=host_page_bytes_all_layers,
    )
    geom = KDARecordMapGeometry(
        capacity=32,
        group_ids=(0, 1),
        pages_per_group=pages_per_record,
        unit_count=unit_count,
        host_page_bytes_all_layers=host_page_bytes_all_layers,
    )
    smap = KDARecordSharedMap(
        bytearray(KDARecordSharedMap.required_bytes(geom)), geometry=geom
    )
    store = KDARecordStore(
        rank=group_rank,
        group_size=group_size,
        group_rank=group_rank,
        unit_count=unit_count,
        rank_profile=profile,
        host_page_bytes_all_layers=host_page_bytes_all_layers,
        arena_allocator=allocator,
        arena_reader=reader,
        snapshot_reader=snapshot_reader or kda._SnapshotReader((), profile),
        state_writer=state_writer or kda._StateWriter(),
        shared_map=smap,
    )
    return store, views, g0, g1, allocator, reader


# ---------------------------------------------------------------------------
# 1. _SnapshotHostView caching and stride verification
# ---------------------------------------------------------------------------


def test_snapshot_host_view_caches_bases_and_validates_linear_stride():
    g = _MultiGroupHostPages(num_layers=2, num_pages=8, page_bytes=64)
    view = _SnapshotHostView(g, layers=(1, 0), page_bytes=64, page_count=8)
    assert view.linear_stride is True
    assert view.layer_base_ptrs == (g.k_page_ptr(1, 0), g.k_page_ptr(0, 0))

    # Single-page view cannot check page 1, still valid with non-null base.
    single = _SnapshotHostView(g, layers=(0, 1), page_bytes=64, page_count=1)
    assert single.linear_stride is True
    assert single.layer_base_ptrs == (g.k_page_ptr(0, 0), g.k_page_ptr(1, 0))

    # Zero page_count -> linear_stride=False.
    empty = _SnapshotHostView(g, layers=(0, 1), page_bytes=64, page_count=0)
    assert empty.linear_stride is False
    assert empty.layer_base_ptrs == ()

    # Non-linear stride -> linear_stride=False.
    non_lin = _MultiGroupHostPages(
        num_layers=2, num_pages=8, page_bytes=64, non_linear_stride=True
    )
    bad = _SnapshotHostView(non_lin, layers=(0, 1), page_bytes=64, page_count=8)
    assert bad.linear_stride is False
    assert bad.layer_base_ptrs == (non_lin.k_page_ptr(0, 0), non_lin.k_page_ptr(1, 0))

    # Null pointer -> linear_stride=False.
    class _NullView:
        def k_page_ptr(self, layer, page):
            return 0

    null_view = _SnapshotHostView(_NullView(), layers=(0,), page_bytes=64, page_count=4)
    assert null_view.linear_stride is False
    assert null_view.layer_base_ptrs == (0,)


# ---------------------------------------------------------------------------
# 2. Direct GPU DMA offload + restore (multi-group, reusable wave buffer)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read_group_size", [1, 2, 4])
@pytest.mark.parametrize("layout_order", ["kv", "vk"])
def test_direct_gpu_dma_round_trip_reuses_wave_buffer_with_zero_bounce_slabs(
    monkeypatch, read_group_size, layout_order
):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    unit_count = 4
    seq_slots = [(101, 4), (102, 1), (103, 7), (104, 2), (105, 5)]

    src_manager = kda._state_manager(profile, 10, layout_order)
    slot_to_sid = {slot: sid for sid, slot in seq_slots}
    for slot in range(10):
        src_manager.allocate_state_item(slot_to_sid.get(slot, -100 - slot))

    gen = torch.Generator().manual_seed(42)
    src_pools = (src_manager.get_recurrent_tensors(), *src_manager.get_conv_tensors())
    canonical = tuple(
        torch.randint(
            0, 256, (*pool.shape, pool.element_size()), dtype=torch.uint8, generator=gen
        ).view(pool.dtype).squeeze(-1)
        for pool in src_pools
    )
    for pool, data in zip(src_pools, canonical, strict=True):
        if pool is src_pools[0] and layout_order == "vk":
            data = data.transpose(-1, -2)
        pool.copy_(data)

    offload_cuda = _RecordingCUDA()
    offload_calls = []

    def fake_dma(
        device_buf, group_layer_bases, group_page_bytes, group_page_counts,
        unit_page_ids, unit_byte_len, *, to_host
    ):
        segs = _reference_plan_and_copy(
            device_buf,
            group_layer_bases,
            group_page_bytes,
            group_page_counts,
            unit_page_ids,
            unit_byte_len,
            to_host=to_host,
        )
        offload_calls.append(
            {
                "to_host": to_host,
                "buf_ptr": int(device_buf.data_ptr()),
                "num_units": len(unit_page_ids),
                "unit_byte_len": unit_byte_len,
                "num_segs": len(segs),
                "unit_page_ids": unit_page_ids,
            }
        )
        return True

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", fake_dma)
    monkeypatch.setattr(
        trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_commit,
        "_copy_kda_rows_to_host",
        lambda *a, **kw: pytest.fail("pinned bounce D2H must not run on direct DMA"),
    )

    snap_reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: src_manager,
        profile=profile,
        torch_module=_make_recording_torch(offload_cuda),
    )
    store, views, g0, g1, allocator, arena_reader = _build_dual_group_host_store(
        profile=profile,
        unit_count=unit_count,
        snapshot_reader=snap_reader,
    )
    for sid, _ in seq_slots:
        store.reserve(sid)

    # Offload 5 sequences in 3 chunks (capacity=2): [2, 2, 1].
    written = store.write_rank_units_batch([(sid, 777) for sid, _ in seq_slots])
    assert written == tuple(sid for sid, _ in seq_slots)
    store.retain_written()

    # Direct GPU DMA assertions for offload:
    assert len(offload_calls) == 3
    assert all(call["to_host"] is True for call in offload_calls)
    assert [call["num_units"] for call in offload_calls] == [8, 8, 4]
    # Two alternating ping-pong GPU staging buffers allocated ONCE and reused
    # across all 3 chunks so pack overlaps with DMA D2H.
    assert len(offload_cuda.wave_buf_ptrs) == 2
    assert {call["buf_ptr"] for call in offload_calls} == set(offload_cuda.wave_buf_ptrs)
    assert offload_calls[0]["buf_ptr"] == offload_calls[2]["buf_ptr"]
    assert offload_calls[0]["buf_ptr"] != offload_calls[1]["buf_ptr"]
    # ZERO pinned bounce slabs allocated!
    assert offload_cuda.pinned_sizes == []
    # Exactly ONE stream.synchronize() at wave end!
    assert offload_cuda.trace.count(("stream_sync",)) == 1
    assert offload_cuda.trace[-1] == ("stream_sync",)
    for sid, _ in seq_slots:
        assert store.is_written(sid)
        assert store.shared_map.get(sid).written
        assert store.shared_map.get(sid).retained

    # Verify Host KV bytes match independent CPU reference bit-for-bit.
    for sid, slot in seq_slots:
        expected_full = tuple(
            torch.frombuffer(
                bytearray(pool[:, slot].contiguous().reshape(-1).view(torch.uint8).numpy()),
                dtype=torch.uint8,
            )
            for pool in canonical
        )
        expected_units = split_chunks_into_units(
            expected_full, profile=profile, unit_count=unit_count
        )
        record = store.record_for(sid)
        for u in range(unit_count):
            read_back = arena_reader.read(record.arena, layout=store.unit_layout, unit_index=u)
            assert kda._chunk_bytes(read_back) == kda._chunk_bytes(expected_units[u])

    # Now restore under read_group_size via direct GPU DMA!
    read_profile = kda._shard_profile(read_group_size)
    read_layout = SnapshotLayout(profile=read_profile)
    monkeypatch.setattr(
        trajectory_restore,
        "_RESTORE_STAGING_TARGET_BYTES",
        2 * read_layout.total_bytes,
    )
    monkeypatch.setattr(
        trajectory_restore,
        "_copy_kda_rows_from_host",
        lambda *a, **kw: pytest.fail("pinned bounce H2D must not run on direct DMA"),
    )

    for read_rank in range(read_group_size):
        offload_calls.clear()
        restore_cuda = _RecordingCUDA()
        dst_manager = kda._state_manager(read_profile, 10, layout_order)
        state_writer = trajectory_restore.KDAStateSnapshotWriter(
            state_manager_provider=lambda _m=dst_manager: _m,
            profile=profile,
            torch_module=_make_recording_torch(restore_cuda),
        )
        restore_store = KDARecordStore(
            rank=read_rank,
            group_size=1,
            group_rank=0,
            unit_count=unit_count,
            rank_profile=profile,
            host_page_bytes_all_layers=store._host_page_bytes_all_layers,
            arena_allocator=allocator,
            arena_reader=arena_reader,
            snapshot_reader=kda._SnapshotReader((), profile),
            state_writer=state_writer,
            shared_map=KDARecordSharedMap(
                bytearray(KDARecordSharedMap.required_bytes(store.shared_map.geometry)),
                geometry=store.shared_map.geometry,
            ),
        )
        restore_store.adopt(store.mirror_payload([sid for sid, _ in seq_slots]))
        outcomes = restore_store.restore_rank_units_batch(
            [sid for sid, _ in seq_slots],
            group_size=read_group_size,
            group_rank=read_rank,
        )
        assert len(outcomes) == len(seq_slots)
        assert all(nbytes == read_layout.total_bytes for _, nbytes in outcomes)

        # Direct GPU DMA assertions for restore:
        assert len(offload_calls) == 3
        assert all(call["to_host"] is False for call in offload_calls)
        units_per_rank = unit_count // read_group_size
        assert [call["num_units"] for call in offload_calls] == [
            2 * units_per_rank,
            2 * units_per_rank,
            1 * units_per_rank,
        ]
        # Two alternating GPU wave buffers pre-allocated once and reused across all 3 chunks!
        assert len(restore_cuda.wave_buf_ptrs) == 2
        assert {call["buf_ptr"] for call in offload_calls} == set(
            restore_cuda.wave_buf_ptrs
        )
        assert offload_calls[0]["buf_ptr"] == offload_calls[2]["buf_ptr"]
        assert offload_calls[0]["buf_ptr"] != offload_calls[1]["buf_ptr"]
        # ZERO pinned bounce slabs allocated!
        assert restore_cuda.pinned_sizes == []
        # ZERO host stream_sync on restore; compute stream waits on restore_done!
        assert ("stream_sync",) not in restore_cuda.trace
        assert restore_cuda.trace[-2:] == [
            ("record", "copy", "ev_3"),
            ("compute_wait", "ev_3"),
        ]

        # Verify restored GPU slots are bit-identical to rank's shard!
        dst_rec = dst_manager.get_recurrent_tensors()
        if layout_order == "vk":
            dst_rec = dst_rec.transpose(-1, -2)
        dst_pools = (dst_rec, *dst_manager.get_conv_tensors())
        for sid, src_slot in seq_slots:
            dst_slot = dst_manager.get_sequence_state_item(sid)
            expected_full = tuple(
                torch.frombuffer(
                    bytearray(
                        pool[:, src_slot].contiguous().reshape(-1).view(torch.uint8).numpy()
                    ),
                    dtype=torch.uint8,
                )
                for pool in canonical
            )
            expected_shard = kda._shard_chunks(expected_full, read_group_size, read_rank)
            assert kda._pool_slot_bytes(dst_pools, dst_slot) == kda._chunk_bytes(
                expected_shard
            )


# ---------------------------------------------------------------------------
# 3. Fallback when direct GPU DMA returns False (unpinned pages / CPU copy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_native_cpu_copy", [True, False])
def test_fallback_when_direct_gpu_dma_returns_false(monkeypatch, use_native_cpu_copy):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    unit_count = 4
    seq_slots = [(201, 2), (202, 0), (203, 3)]

    src_manager = kda._state_manager(profile, 6, "kv")
    slot_to_sid = {slot: sid for sid, slot in seq_slots}
    for slot in range(6):
        src_manager.allocate_state_item(slot_to_sid.get(slot, -1000 - slot))

    gen = torch.Generator().manual_seed(99)
    src_pools = (src_manager.get_recurrent_tensors(), *src_manager.get_conv_tensors())
    for pool in src_pools:
        pool.copy_(
            torch.randint(
                0, 256, (*pool.shape, pool.element_size()), dtype=torch.uint8, generator=gen
            ).view(pool.dtype).squeeze(-1)
        )

    dma_attempts = []
    cpu_copy_calls = []

    def fake_dma_false(*args, **kwargs):
        dma_attempts.append(kwargs["to_host"])
        return False

    def fake_cpu_copy(
        host_buf, group_layer_bases, group_page_bytes, group_page_counts,
        unit_page_ids, unit_byte_len, *, to_host
    ):
        if not use_native_cpu_copy:
            return False
        _reference_plan_and_copy(
            host_buf,
            group_layer_bases,
            group_page_bytes,
            group_page_counts,
            unit_page_ids,
            unit_byte_len,
            to_host=to_host,
        )
        cpu_copy_calls.append((to_host, len(unit_page_ids)))
        return True

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", fake_dma_false)
    monkeypatch.setattr(trajectory_commit, "_copy_kda_snapshot_pages_cpu", fake_cpu_copy)
    monkeypatch.setattr(
        trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", 2 * layout.total_bytes
    )
    monkeypatch.setattr(
        trajectory_commit,
        "_copy_kda_rows_to_host",
        lambda src, dst: dst.copy_(src),
    )
    monkeypatch.setattr(
        trajectory_restore,
        "_copy_kda_rows_from_host",
        lambda src, dst: dst.copy_(src),
    )

    offload_cuda = _RecordingCUDA()
    snap_reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: src_manager,
        profile=profile,
        torch_module=_make_recording_torch(offload_cuda),
    )
    dst_manager = kda._state_manager(profile, 6, "kv")
    restore_cuda = _RecordingCUDA()
    state_writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_manager,
        profile=profile,
        torch_module=_make_recording_torch(restore_cuda),
    )
    store, views, _, _, _, _ = _build_dual_group_host_store(
        profile=profile,
        unit_count=unit_count,
        snapshot_reader=snap_reader,
        state_writer=state_writer,
    )
    for sid, _ in seq_slots:
        store.reserve(sid)

    store.write_rank_units_batch([(sid, 555) for sid, _ in seq_slots])
    store.retain_written()
    # Direct DMA was probed ONLY on chunk 0 (returned False -> stayed on fallback for chunk 1).
    assert dma_attempts == [True]
    assert len(offload_cuda.pinned_sizes) == 2

    store.restore_rank_units_batch(
        [sid for sid, _ in seq_slots], group_size=1, group_rank=0
    )
    assert dma_attempts == [True, False]
    assert len(restore_cuda.pinned_sizes) == 2

    if use_native_cpu_copy:
        assert cpu_copy_calls == [(True, 8), (True, 4), (False, 8), (False, 4)]
    else:
        assert cpu_copy_calls == []

    dst_pools = (dst_manager.get_recurrent_tensors(), *dst_manager.get_conv_tensors())
    for sid, src_slot in seq_slots:
        dst_slot = dst_manager.get_sequence_state_item(sid)
        assert kda._pool_slot_bytes(dst_pools, dst_slot) == kda._pool_slot_bytes(
            src_pools, src_slot
        )


def test_direct_dma_mid_wave_failure_drains_and_rolls_back(monkeypatch):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    unit_count = 4
    src_manager = kda._state_manager(profile, 4, "kv")
    src_manager.allocate_state_item(10)
    src_manager.allocate_state_item(11)

    offload_cuda = _RecordingCUDA()
    call_no = 0

    def fail_on_chunk_1(*args, **kwargs):
        nonlocal call_no
        call_no += 1
        if call_no == 2:
            raise RuntimeError("simulated CUDA DMA failure on chunk 1")
        return True

    monkeypatch.setattr(trajectory_commit, "_dma_kda_snapshot_pages_batch", fail_on_chunk_1)
    monkeypatch.setattr(
        trajectory_commit, "_PREFILL_STAGING_TARGET_BYTES", layout.total_bytes
    )
    snap_reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: src_manager,
        profile=profile,
        torch_module=_make_recording_torch(offload_cuda),
    )
    store, _, _, _, _, _ = _build_dual_group_host_store(
        profile=profile, unit_count=unit_count, snapshot_reader=snap_reader
    )
    store.reserve(10)
    store.reserve(11)
    with pytest.raises(RuntimeError, match="simulated CUDA DMA failure"):
        store.write_rank_units_batch([(10, 100), (11, 100)])

    assert ("stream_sync",) in offload_cuda.trace
    assert not store.has_record(10) and not store.has_record(11)
    assert store.shared_map.get(10) is None and store.shared_map.get(11) is None


def test_direct_dma_restore_mid_wave_failure_drains_and_rolls_back_slots(monkeypatch):
    profile = kda._full_profile()
    layout = SnapshotLayout(profile=profile)
    unit_count = 4
    src_manager = kda._state_manager(profile, 4, "kv")
    src_manager.allocate_state_item(10)
    src_manager.allocate_state_item(11)

    # First populate records cleanly on CPU.
    snap_reader = trajectory_commit.KDAStateSnapshotReader(
        state_manager_provider=lambda: src_manager,
        profile=profile,
    )
    dst_manager = kda._state_manager(profile, 4, "kv")
    restore_cuda = _RecordingCUDA()
    state_writer = trajectory_restore.KDAStateSnapshotWriter(
        state_manager_provider=lambda: dst_manager,
        profile=profile,
        torch_module=_make_recording_torch(restore_cuda),
    )
    store, _, _, _, _, _ = _build_dual_group_host_store(
        profile=profile,
        unit_count=unit_count,
        snapshot_reader=snap_reader,
        state_writer=state_writer,
    )
    store.reserve(10)
    store.reserve(11)
    store.write_rank_units_batch([(10, 100), (11, 100)])
    store.retain_written()

    call_no = 0

    def fail_restore_chunk_1(*args, **kwargs):
        nonlocal call_no
        call_no += 1
        if call_no == 2:
            raise RuntimeError("simulated CUDA H2D DMA failure on chunk 1")
        return True

    monkeypatch.setattr(
        trajectory_commit, "_dma_kda_snapshot_pages_batch", fail_restore_chunk_1
    )
    monkeypatch.setattr(
        trajectory_restore, "_RESTORE_STAGING_TARGET_BYTES", layout.total_bytes
    )
    with pytest.raises(RuntimeError, match="simulated CUDA H2D DMA failure"):
        store.restore_rank_units_batch((10, 11), group_size=1, group_rank=0)

    assert ("stream_sync",) in restore_cuda.trace
    assert not dst_manager.has_sequence_state_item(10)
    assert not dst_manager.has_sequence_state_item(11)


def test_real_cpu_round_trip_multi_group_non_contiguous_and_non_linear_stride(
    monkeypatch,
):
    """Real CPU torch transfer over multi-group primary+aux page-split views,
    both with linear stride (direct_page_target built) and non-linear stride
    (direct_page_target is None, falls back to _copy_snapshot_pages)."""
    profile = kda._full_profile()
    unit_count = 4
    for non_linear in (False, True):
        src_manager = kda._state_manager(profile, 6, "vk")
        dst_manager = kda._state_manager(profile, 6, "kv")
        sids = (301, 302, 303)
        for sid in sids:
            src_manager.allocate_state_item(sid)
        gen = torch.Generator().manual_seed(123 + int(non_linear))
        src_pools = (
            src_manager.get_recurrent_tensors(),
            *src_manager.get_conv_tensors(),
        )
        for pool in src_pools:
            pool.copy_(
                torch.randint(
                    0, 256, (*pool.shape, pool.element_size()),
                    dtype=torch.uint8, generator=gen,
                ).view(pool.dtype).squeeze(-1)
            )
        snap_reader = trajectory_commit.KDAStateSnapshotReader(
            state_manager_provider=lambda _m=src_manager: _m,
            profile=profile,
        )
        state_writer = trajectory_restore.KDAStateSnapshotWriter(
            state_manager_provider=lambda _m=dst_manager: _m,
            profile=profile,
        )
        store, views, g0, g1, allocator, _ = _build_dual_group_host_store(
            profile=profile,
            unit_count=unit_count,
            non_linear=non_linear,
            snapshot_reader=snap_reader,
            state_writer=state_writer,
        )
        for sid in sids:
            store.reserve(sid)
        target = allocator.direct_page_target(
            {sid: store.record_for(sid).arena for sid in sids},
            tuple(range(unit_count)),
        )
        if non_linear:
            assert target is None
        else:
            assert target is not None
            assert target.group_ids == (0, 1)
            assert len(target.unit_page_ids_for(sids)) == len(sids) * unit_count

        store.write_rank_units_batch([(sid, 640) for sid in sids])
        store.retain_written()
        store.restore_rank_units_batch(sids, group_size=1, group_rank=0)

        src_canon = (src_pools[0].transpose(-1, -2), *src_pools[1:])
        dst_pools = (
            dst_manager.get_recurrent_tensors(),
            *dst_manager.get_conv_tensors(),
        )
        for sid in sids:
            s_slot = src_manager.get_sequence_state_item(sid)
            d_slot = dst_manager.get_sequence_state_item(sid)
            assert kda._pool_slot_bytes(dst_pools, d_slot) == kda._pool_slot_bytes(
                src_canon, s_slot
            )


# ---------------------------------------------------------------------------
# 4. Real C++17 planner + CPU copy parity check (multi-group & non-contiguous)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("c++") is None, reason="no C++17 compiler on PATH")
def test_cpp_header_planner_matches_python_direct_page_io_multi_group():
    """Compile and execute core/KV_Storage/kda_snapshot_page_transfer.h against
    a multi-group primary + aux page-split layout with non-contiguous pages."""
    cpp_source = r"""
#include "KV_Storage/kda_snapshot_page_transfer.h"
#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

using namespace batchgen::kv::kda_snapshot;

int main() {
    // Primary group: 2 layers x 8 pages x 96B (physical order: layer 1, layer 0)
    // Aux page-split group: 2 layers x 8 pages x 16B (physical order: layer 0, layer 1)
    constexpr std::size_t g0_pb = 96, g1_pb = 16;
    constexpr std::int64_t npages = 8;
    std::vector<uint8_t> g0_l0(npages * g0_pb, 0xAA), g0_l1(npages * g0_pb, 0xAA);
    std::vector<uint8_t> g1_l0(npages * g1_pb, 0xBB), g1_l1(npages * g1_pb, 0xBB);

    std::vector<PageGroup> groups = {
        PageGroup{{reinterpret_cast<std::uintptr_t>(g0_l1.data()),
                   reinterpret_cast<std::uintptr_t>(g0_l0.data())}, g0_pb, npages},
        PageGroup{{reinterpret_cast<std::uintptr_t>(g1_l0.data()),
                   reinterpret_cast<std::uintptr_t>(g1_l1.data())}, g1_pb, npages},
    };

    // 3 non-contiguous pages per group: [6, 2, 3] in g0, [7, 1, 2] in g1 ->
    // g0 capacity = 3 * 2 * 96 = 576B, g1 capacity = 3 * 2 * 16 = 96B -> total 672B.
    // Payload = 620B -> fills all 576B of g0 + 44B of g1 (l0 p7=16B, l0 p1..2=28B).
    constexpr std::size_t payload = 620;
    std::vector<uint8_t> src(payload), dst(payload, 0);
    for (std::size_t i = 0; i < payload; ++i) {
        src[i] = static_cast<uint8_t>((i * 37 + 19) & 0xFF);
    }

    TransferItem write_item;
    write_item.windows = {
        GroupWindow{0, {PageRun{6, 1}, PageRun{2, 2}}},
        GroupWindow{1, {PageRun{7, 1}, PageRun{1, 2}}},
    };
    write_item.spans = {BufferSpan{reinterpret_cast<std::uintptr_t>(src.data()), payload}};

    auto wsegs = PlanSnapshotPageCopies(groups, {write_item});
    assert(wsegs.size() == 6);
    assert(CopySnapshotPagesCpu(wsegs, true) == payload);

    // Untouched pages and untouched aux layer 1 remain intact.
    for (uint8_t b : g1_l1) assert(b == 0xBB);
    for (std::size_t i = 0; i < g0_pb; ++i) assert(g0_l0[i] == 0xAA);

    TransferItem read_item = write_item;
    read_item.spans[0].address = reinterpret_cast<std::uintptr_t>(dst.data());
    auto rsegs = PlanSnapshotPageCopies(groups, {read_item});
    assert(CopySnapshotPagesCpu(rsegs, false) == payload);
    assert(dst == src);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "test_planner.cpp"
        bin_path = Path(tmpdir) / "test_planner"
        src_path.write_text(cpp_source)
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(REPO_ROOT / "core"),
                str(src_path),
                "-o",
                str(bin_path),
            ],
            check=True,
        )
        subprocess.run([str(bin_path)], check=True)
