# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Driver lifecycle tests without a CUDA device."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.cuda_graph.vmm_arena import VmmArena


@pytest.fixture
def arena(monkeypatch):
    driver = Mock()
    driver.CUresult.CUDA_SUCCESS = 0
    driver.cuMemCreate.return_value = (0, 7)
    for call in ("cuMemMap", "cuMemUnmap", "cuMemSetAccess", "cuMemRelease", "cuMemAddressFree"):
        getattr(driver, call).return_value = (0,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    a = VmmArena.__new__(VmmArena)
    a._base, a._carved_bytes, a.nbytes, a._chunk_bytes = 4096, 512, 1024, 512
    a._chunk_sizes, a._mapped_bytes = (512, 512), 0
    a._handles, a._prop, a._access = [], None, None
    return a, driver


@pytest.mark.parametrize("mapped", [True, False])
def test_close(arena, mapped):
    a, driver = arena
    a.map()
    if not mapped:
        a.unmap()
    a.close()
    a.close()
    driver.cuMemUnmap.assert_called_once_with(4096, 1024)
    driver.cuMemAddressFree.assert_called_once_with(4096, 1024)
    assert a._base == a._carved_bytes == 0 and not a.is_mapped
    with pytest.raises(RuntimeError, match="closed"):
        a.map()
    with pytest.raises(RuntimeError, match="closed"):
        a.carve((1,), torch.float32)


def test_partial_map(arena):
    a, driver = arena
    driver.cuMemMap.side_effect = [(0,), (1,)]
    with pytest.raises(RuntimeError, match="driver"):
        a.map()
    driver.cuMemUnmap.assert_called_once_with(4096, 512)
    assert not a.is_mapped and driver.cuMemRelease.call_count == 2
    a.close()


def _constructed(monkeypatch, nbytes, chunk_bytes, granularity=64):
    driver = Mock()
    driver.CUresult.CUDA_SUCCESS = 0
    driver.cuMemGetAllocationGranularity.return_value = (0, granularity)
    driver.cuMemAddressReserve.return_value = (0, 4096)
    driver.cuMemCreate.side_effect = [(0, h) for h in range(100, 200)]
    for call in ("cuMemMap", "cuMemUnmap", "cuMemSetAccess", "cuMemRelease", "cuMemAddressFree"):
        getattr(driver, call).return_value = (0,)
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(driver=driver))
    return VmmArena(torch.device("cuda:0"), nbytes, chunk_bytes=chunk_bytes), driver


def test_tail_chunk_rounds_only_to_granularity(monkeypatch):
    a, driver = _constructed(monkeypatch, nbytes=1100, chunk_bytes=500)
    # chunk 500 -> 512; nbytes 1100 -> 1152 (granularity), not 1536 (chunk).
    assert (a._chunk_bytes, a.nbytes, a._chunk_sizes) == (512, 1152, (512, 512, 128))
    driver.cuMemAddressReserve.assert_called_once_with(1152, 512, 0, 0)
    a.map()
    assert [c.args[0] for c in driver.cuMemCreate.call_args_list] == [512, 512, 128]
    assert [c.args[:2] for c in driver.cuMemMap.call_args_list] == [
        (4096, 512), (4608, 512), (5120, 128)]
    driver.cuMemSetAccess.assert_called_once()
    assert driver.cuMemSetAccess.call_args.args[:2] == (4096, 1152)
    a.unmap()
    driver.cuMemUnmap.assert_called_once_with(4096, 1152)
    assert [c.args[0] for c in driver.cuMemRelease.call_args_list] == [100, 101, 102]
    a.map()  # remap after a full unmap maps the same exact chunks again
    assert [c.args[0] for c in driver.cuMemCreate.call_args_list][3:] == [512, 512, 128]
    a.close()
    driver.cuMemAddressFree.assert_called_once_with(4096, 1152)


@pytest.mark.parametrize("nbytes,sizes", [(1024, (512, 512)), (100, (128,)), (512, (512,))])
def test_exact_multiples_have_no_tail(monkeypatch, nbytes, sizes):
    a, _ = _constructed(monkeypatch, nbytes=nbytes, chunk_bytes=512)
    assert a._chunk_sizes == sizes and sum(sizes) == a.nbytes


def test_failed_tail_map_unmaps_only_the_mapped_prefix(monkeypatch):
    a, driver = _constructed(monkeypatch, nbytes=1100, chunk_bytes=512)
    driver.cuMemMap.side_effect = [(0,), (0,), (1,)]
    with pytest.raises(RuntimeError, match="driver"):
        a.map()
    driver.cuMemUnmap.assert_called_once_with(4096, 1024)
    # Two mapped chunks plus the tail handle whose map failed.
    assert driver.cuMemRelease.call_count == 3
    assert not a.is_mapped and a._mapped_bytes == 0
