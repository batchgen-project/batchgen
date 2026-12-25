"""CPU contracts for the server-owned FlashHostPages memfd arena (no GPU)."""
import os
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.host_weight_budgets import (
    flash_host_pages_bytes,
    flash_host_pages_record_bytes,
)
from batchgen.models.hy.hy_v4_flash import host_prefix
from batchgen.models.hy.hy_v4_flash.host_prefix import FlashHostPages, _attach_arena


# --- geometry: the single source of truth ---------------------------------

@pytest.mark.parametrize("layers,page_tokens,expected", [
    (0, 4, 24),
    (2, 8, 24 + 2 * (2 * 132 + 4 * 131 * 4)),
    (1, 64, 24 + 16 * 132 + 4 * 131 * 4),
    (3, 8, 24 + 3 * (2 * 132 + 4 * 131 * 4)),
])
def test_record_bytes_values(layers, page_tokens, expected):
    assert flash_host_pages_record_bytes(layers, page_tokens) == expected


def test_arena_bytes_is_pages_times_record():
    assert flash_host_pages_bytes(2, 6, 8) == 6 * (flash_host_pages_record_bytes(2, 8) + 4) == 28488


@pytest.mark.parametrize("page_tokens", [0, 2, 3, 6, 10])
def test_record_bytes_rejects_partial_index_groups(page_tokens):
    with pytest.raises(ValueError, match="whole index groups"):
        flash_host_pages_record_bytes(1, page_tokens)


def test_record_bytes_rejects_negative_layers():
    with pytest.raises(ValueError, match="non-negative DSA layer count"):
        flash_host_pages_record_bytes(-1, 8)


def test_record_bytes_rejects_misaligned_record():
    # One layer with one 4-token group: 24 + 132 + 2096 = 2252, not 8-aligned.
    with pytest.raises(ValueError, match="8-byte aligned"):
        flash_host_pages_record_bytes(1, 4)


@pytest.mark.parametrize("pages", [0, -3])
def test_arena_bytes_rejects_non_positive_pages(pages):
    with pytest.raises(ValueError, match="positive host KV capacity"):
        flash_host_pages_bytes(2, pages, 8)


def test_class_uses_the_shared_geometry():
    arena = FlashHostPages.create(6, 8, (0, 2), 1, 0)
    assert arena.record_bytes == flash_host_pages_record_bytes(2, 8)
    assert arena.data.shape == (6, arena.record_bytes)
    source = Path(host_prefix.__file__).read_text()
    assert "4 * 131 * 4" not in source and "* 132 +" not in source


# --- create() without a server memfd ---------------------------------------

@pytest.mark.parametrize("identity", [None, (-1, -1), (os.getpid(), -1)])
def test_single_rank_without_identity_is_private_and_zeroed(identity):
    arena = FlashHostPages.create(6, 8, (0, 2), 1, 0, memfd_identity=identity)
    assert arena.data.numel() + arena.mrope_position_delta.nbytes == flash_host_pages_bytes(2, 6, 8)
    assert arena.data.count_nonzero() == 0
    assert arena.lengths.tolist() == [0] * 6


def test_multi_rank_without_identity_is_refused():
    with pytest.raises(RuntimeError, match="memfd"):
        FlashHostPages.create(6, 8, (0, 2), 2, 1)
    with pytest.raises(RuntimeError, match="memfd"):
        FlashHostPages.create(6, 8, (0, 2), 2, 0, memfd_identity=(-1, -1))


def test_create_validates_geometry_before_mapping():
    with pytest.raises(ValueError, match="positive host KV capacity"):
        FlashHostPages.create(0, 8, (0, 2), 1, 0)
    with pytest.raises(ValueError, match="whole index groups"):
        FlashHostPages.create(6, 6, (0, 2), 1, 0)


def test_identity_attaches_proc_path_and_barriers_multi_rank(monkeypatch):
    seen = []

    def fake_attach(path, nbytes):
        seen.append((path, nbytes))
        return torch.zeros(nbytes, dtype=torch.uint8)

    barrier = Mock()
    monkeypatch.setattr(host_prefix, "_attach_arena", fake_attach)
    monkeypatch.setattr(torch.distributed, "barrier", barrier)
    FlashHostPages.create(6, 8, (0, 2), 2, 1, memfd_identity=(1234, 17))
    assert seen == [("/proc/1234/fd/17", flash_host_pages_bytes(2, 6, 8))]
    barrier.assert_called_once_with()
    FlashHostPages.create(6, 8, (0, 2), 1, 0, memfd_identity=(1234, 17))
    assert barrier.call_count == 1  # single rank: no collective


# --- _attach_arena: flock / size-or-refuse ---------------------------------

def test_attach_sizes_empty_region_and_reattach_shares_bytes(tmp_path):
    path = tmp_path / "arena"
    path.write_bytes(b"")
    first = _attach_arena(str(path), 4096)
    assert path.stat().st_size == 4096
    assert first.numel() == 4096 and first.count_nonzero() == 0
    first[:8] = torch.arange(1, 9, dtype=torch.uint8)
    second = _attach_arena(str(path), 4096)
    assert second[:8].tolist() == list(range(1, 9))
    second[100] = 77
    assert int(first[100]) == 77  # one shared mapping, not a copy


def test_attach_refuses_a_region_of_another_size(tmp_path):
    path = tmp_path / "arena"
    path.write_bytes(b"")
    _attach_arena(str(path), 4096)
    with pytest.raises(ValueError, match="needs exactly 8192"):
        _attach_arena(str(path), 8192)
    assert path.stat().st_size == 4096


def test_attach_rejects_non_positive_size(tmp_path):
    path = tmp_path / "arena"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="positive size"):
        _attach_arena(str(path), 0)


# --- real anonymous memfd through /proc (Linux) ----------------------------

@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="memfd + /proc/<pid>/fd are Linux-only")
def test_memfd_arena_survives_reattach():
    from batchgen.runtime.memfd import create_memfd

    fd = create_memfd("batchgen_hy4_host_pages")
    try:
        identity = (os.getpid(), fd)
        layers = (0, 2)
        arena = FlashHostPages.create(6, 8, layers, 1, 0, memfd_identity=identity)
        assert os.fstat(fd).st_size == flash_host_pages_bytes(2, 6, 8)
        assert arena.data.count_nonzero() == 0
        arena.lengths[3] = 21
        arena.raw_ids[3] = torch.tensor([19, 20])
        del arena  # the "worker pool" goes away; the server still holds fd
        again = FlashHostPages.create(6, 8, layers, 1, 0, memfd_identity=identity)
        assert int(again.lengths[3]) == 21
        assert again.raw_ids[3].tolist() == [19, 20]
        with pytest.raises(ValueError, match="needs exactly"):
            FlashHostPages.create(7, 8, layers, 1, 0, memfd_identity=identity)
    finally:
        os.close(fd)


# --- prefix side state survives a worker-pool restart (P1-4) ---------------

def test_published_prefix_side_state_survives_worker_restart(tmp_path, monkeypatch):
    """A restart keeps the server-owned HostKV + PrefixCache pages, so the
    new cohort must find the Flash side state those pages were published
    with: store through one cohort's arena, drop it, attach a fresh arena to
    the same server-owned region and load the same prefix back."""
    from batchgen.models.hy.hy_v4_flash.wrappers import FlashPrefixState

    region = tmp_path / "server_owned_arena"
    region.write_bytes(b"")
    monkeypatch.setattr(
        host_prefix, "_attach_arena",
        lambda path, nbytes: _attach_arena(str(region), nbytes),
    )
    identity = (4321, 9)  # any published identity; the path is redirected
    layers, page_tokens, pages, length = (0, 2), 8, 6, 10
    host_pages = [4, 1]  # the primary host KV pages this prefix owns
    generator = torch.Generator().manual_seed(0)
    saved = FlashPrefixState(
        length,
        torch.tensor([108, 109]),
        {layer: torch.randint(0, 255, (length // 4, 132), dtype=torch.uint8, generator=generator)
         for layer in layers},
        {layer: torch.randn(1, 4, 131, generator=generator) for layer in layers},
    )
    ids = torch.arange(100, 100 + length)

    first_cohort = FlashHostPages.create(pages, page_tokens, layers, 1, 0, memfd_identity=identity)
    first_cohort.store(host_pages, 0, ids, saved)
    del first_cohort  # the worker pool dies; the server still holds the region

    restarted = FlashHostPages.create(pages, page_tokens, layers, 1, 0, memfd_identity=identity)
    restored = restarted.load(host_pages, length)
    assert restored.length == length
    assert restored.raw_ids.tolist() == [108, 109]
    for layer in layers:
        assert torch.equal(restored.groups[layer], saved.groups[layer])
        assert torch.equal(restored.tails[layer], saved.tails[layer])
    # A private (non-server-owned) arena is what the bug produced: empty
    # side state for pages the prefix cache still advertises.
    with pytest.raises(ValueError, match="Missing Flash side state"):
        FlashHostPages.create(pages, page_tokens, layers, 1, 0).load(host_pages, length)


# --- no named /dev/shm fallback remains ------------------------------------

def test_host_prefix_has_no_named_shm_fallback():
    source = Path(host_prefix.__file__).read_text()
    assert "NamedTemporaryFile" not in source
    assert "/dev/shm" not in source
    assert "import tempfile" not in source


# --- server owner of the memfd ---------------------------------------------

def test_worker_manager_creates_memfd_once_and_closes_it(monkeypatch):
    from batchgen.server import worker_manager as wm

    created = []

    def fake_create(name):
        created.append(name)
        created.append(os.open(os.devnull, os.O_RDONLY))
        return created[-1]

    monkeypatch.setattr(wm, "create_memfd", fake_create)
    manager = object.__new__(wm.WorkerManager)
    manager._flash_host_pages_memfd_fd = -1
    fd = manager._get_flash_host_pages_memfd_fd()
    assert manager._get_flash_host_pages_memfd_fd() == fd >= 0
    assert created == ["batchgen_hy4_host_pages", fd]
    manager._close_flash_host_pages_memfd()
    assert manager._flash_host_pages_memfd_fd == -1
    with pytest.raises(OSError):
        os.fstat(fd)
    manager._close_flash_host_pages_memfd()  # idempotent
