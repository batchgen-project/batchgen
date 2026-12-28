"""CPU allocator accounting and source-executed worker geometry wiring."""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.kv_profile import (
    HostKVCatalogEntry,
    HostKVModelProfile,
    build_kv_catalog,
)
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from tests.unit.test_dual_kv_shared_pages import (
    KV,
    _allocate,
    _coordinator,
    _manager,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def forbid_device_initialization(monkeypatch):
    # All managers below use device="cpu"; an accidental CUDA path fails here.
    monkeypatch.setattr(
        torch.cuda,
        "_lazy_init",
        Mock(side_effect=AssertionError("CUDA execution forbidden")),
    )


@pytest.mark.parametrize("primary,auxiliary", [(16, 8), (8, 16), (8, 8)])
def test_dual_fast_count_uses_smaller_pool_without_mirror_or_tensor_comparison(
    monkeypatch, primary, auxiliary
):
    pair = _coordinator(primary, auxiliary)
    forbidden = Mock(side_effect=AssertionError("synchronizing capacity read"))
    monkeypatch.setattr(pair, "assert_mirrored_state", forbidden)
    monkeypatch.setattr(torch, "equal", forbidden)
    monkeypatch.setattr(pair.primary, "get_stats", forbidden)
    monkeypatch.setattr(pair.auxiliary, "get_stats", forbidden)
    assert pair.free_page_count_fast() == min(primary, auxiliary)
    # Changing CPU allocator metadata must be visible immediately.
    pair.primary._free_pages.pop(primary)
    assert pair.free_page_count_fast() == 0
    forbidden.assert_not_called()


def test_single_pool_free_accessor_is_cpu_only_and_deterministic(monkeypatch):
    first, second = _manager(), _manager()
    forbidden = Mock(side_effect=AssertionError("device synchronization"))
    monkeypatch.setattr(torch, "equal", forbidden)
    monkeypatch.setattr(first, "get_stats", forbidden)
    assert first.free_page_count_fast() == first.free_page_count == 16
    for count in (1, 3, 4):
        assert (
            first._free_pages.pop(count).tolist()
            == second._free_pages.pop(count).tolist()
        )
        assert first.free_page_count_fast() == second.free_page_count_fast()
    assert first.free_page_count_fast() == 8
    forbidden.assert_not_called()


def test_diagnostic_get_stats_retains_mirror_validation(monkeypatch):
    pair = _coordinator()
    sentinel = Mock(side_effect=RuntimeError("mirror sentinel"))
    monkeypatch.setattr(pair, "assert_mirrored_state", sentinel)
    with pytest.raises(RuntimeError, match="mirror sentinel"):
        pair.get_stats()
    sentinel.assert_called_once_with("get_stats")


def test_dual_pool_page_size_mismatch_is_still_rejected():
    with pytest.raises(ValueError, match="page size mismatch"):
        KV.DualKVCacheCoordinator(
            SimpleNamespace(config=SimpleNamespace(page_size_tokens=16)),
            SimpleNamespace(config=SimpleNamespace(page_size_tokens=64)),
        )


def test_exclusive_counts_track_actual_shared_prefix_reclamation(monkeypatch):
    pair = _coordinator()
    _allocate(pair)
    for manager in (pair.primary, pair.auxiliary):
        assert manager._sequences[101].pages.device.type == "cpu"
        assert manager.count_exclusive_gpu_pages(101) == 1
        assert manager.count_exclusive_gpu_pages(102) == 1
        # Verify the O(1) cache actually engages on real _SequenceState rows.
        assert 101 in manager._exclusive_count_cache
        assert 102 in manager._exclusive_count_cache
        orig_pages_102 = manager._sequences[102].pages
        # Second call with unchanged multi-ref version must hit cache without scanning.
        assert manager.count_exclusive_gpu_pages(102) == 1
        free = manager.free_page_count_fast()
        manager.free_pages_for_sequences([101])
        assert manager.free_page_count_fast() == free + 1
        # The shared keyed prefix now has a sole owner and is reclaimable;
        # zero multi-ref pages remain, so fast path returns numel() directly.
        assert not manager._multi_ref_gpu_pages
        assert manager.count_exclusive_gpu_pages(102) == 3
        assert manager._sequences[102].pages is orig_pages_102
        manager.free_pages_for_sequences([102])
        assert manager.free_page_count_fast() == free + 4
        with pytest.raises(KeyError):
            manager.count_exclusive_gpu_pages(102)


@pytest.mark.parametrize(
    "refcounts,expected", [([], 0), ([1], 1), ([2, 3], 0), ([1, 2, 1, 7], 2)]
)
def test_exclusive_count_uses_only_cpu_metadata(
    monkeypatch, refcounts, expected
):
    manager = _manager()
    pages = torch.arange(len(refcounts), dtype=torch.int32, device="cpu")
    manager._sequences[7] = SimpleNamespace(pages=pages)
    manager._gpu_page_refcounts = dict(enumerate(refcounts))
    forbidden = Mock(
        side_effect=AssertionError("tensor comparison or device wait")
    )
    monkeypatch.setattr(torch, "equal", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    assert manager.count_exclusive_gpu_pages(7) == expected
    forbidden.assert_not_called()


@pytest.mark.parametrize("count", [None, 0, -1])
def test_exclusive_count_refuses_broken_refcounts(count):
    manager = _manager()
    manager._sequences[7] = SimpleNamespace(
        pages=torch.tensor([0], device="cpu")
    )
    manager._gpu_page_refcounts = {} if count is None else {0: count}
    with pytest.raises(RuntimeError, match="no live reference"):
        manager.count_exclusive_gpu_pages(7)


def test_exclusive_count_refuses_device_metadata_before_readback():
    manager = _manager()
    readback = Mock(side_effect=AssertionError("device readback forbidden"))
    manager._sequences[7] = SimpleNamespace(
        pages=SimpleNamespace(
            device=SimpleNamespace(type="cuda"), tolist=readback
        )
    )
    with pytest.raises(RuntimeError, match="CPU allocator metadata"):
        manager.count_exclusive_gpu_pages(7)
    readback.assert_not_called()


@pytest.fixture
def worker_source_class():
    tree = ast.parse((ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py").read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_rank_facts_use_resolved_profile_and_repetition_interval_is_independent(
    monkeypatch, worker_source_class, page_size
):
    profile = HostKVModelProfile(
        num_layers=1, num_k_heads=1, k_head_dim=8, page_size=page_size
    )
    catalog = build_kv_catalog(
        [HostKVCatalogEntry("test-model", profile, ("test-model",))]
    )
    root = types.ModuleType("batchgen.worker.engine.composition_root")
    root.ensure_kv_catalog_initialized = lambda: catalog
    monkeypatch.setitem(sys.modules, root.__name__, root)
    methods = {
        node.name: node
        for node in worker_source_class.body
        if isinstance(node, ast.FunctionDef)
    }
    # Execute the real initialization prefix through profile resolution, before
    # admission configuration or GPU work. Page-buffer setup moved out of __init__.
    init = methods["__init__"]
    stop = next(
        i + 1
        for i, node in enumerate(init.body)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self" and target.attr == "page_size"
                for target in node.targets)
    )
    init.body = init.body[:stop]
    context = methods["_build_decode_phase_context"]
    namespace = dict(
        BatchGenWorkerArgs=SimpleNamespace,
        logging=SimpleNamespace(info=lambda *a: None),
        os=SimpleNamespace(environ={}),
        claim_process_phase_state=lambda worker: None,
        DecodePhaseContext=DecodePhaseContext,
        RankFacts=RankFacts,
        SchedulingState=SchedulingState,
    )
    exec(
        compile(
            ast.Module(body=[init, context], type_ignores=[]),
            "<worker geometry>",
            "exec",
        ),
        namespace,
    )
    worker = SimpleNamespace(
        rank=0,
        world_size=1,
        local_rank=0,
        local_world_size=1,
        rank_ctx=None,
        _phase_runtime=SimpleNamespace(
            server_layout=SimpleNamespace(decode=SimpleNamespace(attention=SimpleNamespace(group_size=1))),
        ),
        torch_device="cpu",
        max_step_tokens=1,
        crossing_reserve_pages=1,
        draft_kv_pages_per_seq=0,
        enable_prefix_cache=False,
        enable_host_kv_eviction=False,
        host_kv_chunk_size=0,
        prefix_cache_debug_stats=False,
        shared_prefix_admission=False,
        global_batch=None,
        seq_table=None,
        _traj=None,
        _prefix=Mock(prefix_cache_debug_stats=False, shared_prefix_admission=False),
        _kv_state=Mock(gpu_paged_kv_cache_manager=None),
        core_engine=None,
        parallel_manager=None,
        decode_lifecycle_observer=None,
    )
    namespace["__init__"](
        worker, SimpleNamespace(global_rank=0, model_name="test-model")
    )
    assert worker.page_size == profile.page_size
    assert (
        namespace["_build_decode_phase_context"](worker).facts.page_size
        == page_size
    )
    with pytest.raises(ValueError, match="Unsupported model"):
        namespace["__init__"](
            worker, SimpleNamespace(global_rank=0, model_name="unknown-model")
        )
    constants = {
        target.id: ast.literal_eval(node.value)
        for node in worker_source_class.body
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert constants["REPETITION_NGRAM_CHECK_INTERVAL"] == 64
    assert "PAGE_SIZE" not in constants
    refs = [
        node
        for node in ast.walk(worker_source_class)
        if isinstance(node, ast.Attribute)
        and node.attr == "REPETITION_NGRAM_CHECK_INTERVAL"
    ]
    assert len(refs) == 1
