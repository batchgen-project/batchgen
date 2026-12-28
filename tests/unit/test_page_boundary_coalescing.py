"""Unit tests for page-boundary host-stall coalescing optimizations."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_boundary_modules():
    """Import KV manager + worker modules without pulling Triton/native extensions."""
    saved = dict(sys.modules)
    saved_path = list(sys.path)
    try:
        for name, path in (
            ("batchgen", "batchgen"),
            ("batchgen.config", "batchgen/config"),
            ("batchgen.kv_cache", "batchgen/kv_cache"),
            ("batchgen.attention", "batchgen/attention"),
            ("batchgen.attention.mla", "batchgen/attention/mla"),
            ("batchgen.worker", "batchgen/worker"),
            ("batchgen.worker.admission", "batchgen/worker/admission"),
        ):
            module = types.ModuleType(name)
            module.__path__ = [str(REPO_ROOT / path)]
            sys.modules[name] = module

        kv_kernels_stub = types.ModuleType("batchgen.kv_cache.gpu_kv_kernels")
        kv_kernels_stub.run_paged_kv_token_update = lambda *a, **k: None
        kv_kernels_stub.run_paged_kv_token_update_fused = lambda *a, **k: None
        sys.modules["batchgen.kv_cache.gpu_kv_kernels"] = kv_kernels_stub

        native_stub = types.ModuleType("batchgen.runtime.native_loader")
        native_stub.core_engine = SimpleNamespace()
        sys.modules["batchgen.runtime.native_loader"] = native_stub

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        return SimpleNamespace(
            cb=importlib.import_module("batchgen.worker.engine.continuous_batching"),
            seq=importlib.import_module("batchgen.sequence"),
            mgr=importlib.import_module("batchgen.kv_cache.gpu_paged_kv_manager"),
            dual=importlib.import_module("batchgen.kv_cache.dual_kv_cache_coordinator"),
            boundary=importlib.import_module("batchgen.worker.boundary"),
            decode_engine=importlib.import_module("batchgen.worker.decode_engine"),
            kv_cap=importlib.import_module("batchgen.worker.kv_capacity_engine"),
            kv_state=importlib.import_module("batchgen.worker.kv_capacity_state"),
            indexing=importlib.import_module("batchgen.worker.indexing"),
            planner=importlib.import_module("batchgen.worker.admission.boundary_planner"),
            executor=importlib.import_module("batchgen.worker.admission.boundary_executor"),
        )
    finally:
        for name in [n for n in sys.modules if n not in saved]:
            del sys.modules[name]
        for name, module in saved.items():
            sys.modules[name] = module
        sys.path[:] = saved_path


NS = _load_boundary_modules()
FastBoundaryTimingStats = NS.cb.FastBoundaryTimingStats
validate_boundary_payload_alignment = NS.cb.validate_boundary_payload_alignment
DualKVCacheCoordinator = NS.dual.DualKVCacheCoordinator
DualPoolPageKeys = NS.dual.DualPoolPageKeys
GPUPagedKVCacheManager = NS.mgr.GPUPagedKVCacheManager
GPUPagedKVConfig = NS.mgr.GPUPagedKVConfig
SequenceStatus = NS.seq.SequenceStatus
boundary_mod = NS.boundary
decode_engine = NS.decode_engine
planner_mod = NS.planner
BoundaryPlanner = NS.planner.BoundaryPlanner
_digest_boundary_local_state = NS.planner._digest_boundary_local_state
_validate_pure_tp_local_payload = NS.planner._validate_pure_tp_local_payload
BoundaryDecisionRequest = NS.boundary.BoundaryDecisionRequest
BoundaryDecisions = NS.boundary.BoundaryDecisions
BoundaryHandler = NS.boundary.BoundaryHandler
BoundarySeqMeta = NS.boundary.BoundarySeqMeta
kv_mod = NS.kv_cap
KVCapacityEngine = NS.kv_cap.KVCapacityEngine
KVCapacityState = NS.kv_state.KVCapacityState
IndexLookupRequest = NS.indexing.IndexLookupRequest


def _make_kv_manager(
    *,
    num_layers: int = 4,
    num_pages: int = 64,
    page_size: int = 64,
    has_v_cache: bool = False,
    max_slots: int = 16,
    max_pages_per_seq: int = 32,
) -> GPUPagedKVCacheManager:
    cfg = GPUPagedKVConfig(
        num_layers=num_layers,
        num_pages=num_pages,
        page_size_tokens=page_size,
        num_k_heads=2,
        k_head_dim=8,
        num_v_heads=2 if has_v_cache else 0,
        v_head_dim=8 if has_v_cache else 0,
        kv_dtype=torch.float32,
        cuda_graph_max_slots=max_slots,
        cuda_graph_max_pages_per_sequence=max_pages_per_seq,
    )
    mgr = GPUPagedKVCacheManager(config=cfg, device="cpu")
    mgr.initialize()
    return mgr


# ---------------------------------------------------------------------------
# Tier 1: Lazy pointer tables & direct subset 3D pointer export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("has_v_cache", [False, True])
def test_lazy_active_page_pointer_tables_not_materialized_on_rebuild(has_v_cache: bool):
    mgr = _make_kv_manager(has_v_cache=has_v_cache)
    mgr.allocate_pages(10, 128)  # 2 pages
    mgr.allocate_pages(20, 64)   # 1 page

    # Before rebuild, accessing pointer tables must still fail fast.
    with pytest.raises(RuntimeError, match="rebuild_page_table"):
        mgr.export_layer_page_pointer_table()
    with pytest.raises(RuntimeError, match="rebuild_page_table"):
        mgr.get_padded_3d_page_pointers()

    mgr.rebuild_page_table([10, 20])
    # Lazy: rebuild must NOT eagerly materialize CPU pointer gather tables.
    assert mgr._k_active_page_ptr_table is None
    assert mgr._v_active_page_ptr_table is None
    assert mgr._active_page_indices is None
    assert mgr._gpu_page_table_manager._active_page_indices_cpu is None

    # Active page counts work without forcing pointer gather.
    counts = mgr.export_active_sequence_page_counts()
    assert counts.tolist() == [2, 1]
    assert mgr._k_active_page_ptr_table is None

    # On-demand access materializes exact pointer tables.
    k_flat, v_flat = mgr.export_layer_page_pointer_table()
    assert k_flat.shape == (4, 3)
    if has_v_cache:
        assert v_flat is not None and v_flat.shape == (4, 3)
    else:
        assert v_flat is None
    assert mgr._k_active_page_ptr_table is k_flat

    # Mutation invalidates cached tables and requires rebuild before export.
    mgr.grow_sequence_pages(10, 1)
    assert mgr._k_active_page_ptr_table is None
    with pytest.raises(RuntimeError, match="rebuild_page_table"):
        mgr.get_padded_3d_page_pointers()


@pytest.mark.parametrize("has_v_cache", [False, True])
def test_get_padded_3d_page_pointers_for_sequences_exact_match_and_no_mutation(
    has_v_cache: bool,
):
    mgr = _make_kv_manager(has_v_cache=has_v_cache)
    mgr.allocate_pages(10, 64)   # 1 page
    mgr.allocate_pages(20, 192)  # 3 pages
    mgr.allocate_pages(30, 128)  # 2 pages
    mgr.allocate_pages(40, 320)  # 5 pages

    # Establish an active page table for [10, 20].
    mgr.rebuild_page_table([10, 20])
    ptm = mgr._gpu_page_table_manager
    gpu_table_before = ptm.gpu_table.clone()
    graph_table_before = ptm._cuda_graph_table.clone()
    last_cpu_before = ptm._last_cpu_table.clone()
    slot_order_before = list(ptm.slot_to_seq_id)
    version_before = mgr.get_page_table_version()

    # Export pointers ONLY for [30, 40] directly.
    k_sub, v_sub = mgr.get_padded_3d_page_pointers_for_sequences([30, 40])
    counts_sub = mgr.export_sequence_page_counts([30, 40])

    # Verify page table manager state was untouched.
    assert torch.equal(ptm.gpu_table, gpu_table_before)
    assert torch.equal(ptm._cuda_graph_table, graph_table_before)
    assert torch.equal(ptm._last_cpu_table, last_cpu_before)
    assert list(ptm.slot_to_seq_id) == slot_order_before
    assert mgr.get_page_table_version() == version_before

    # Compare bit-for-bit with legacy rebuild + get_padded_3d_page_pointers().
    mgr.rebuild_page_table([30, 40])
    k_ref, v_ref = mgr.get_padded_3d_page_pointers()
    counts_ref = mgr.export_active_sequence_page_counts()

    assert counts_sub.dtype == counts_ref.dtype == torch.int32
    assert counts_sub.tolist() == counts_ref.tolist() == [2, 5]
    assert k_sub.shape == k_ref.shape == (4, 2, 5)
    assert k_sub.dtype == k_ref.dtype == torch.int64
    assert torch.equal(k_sub, k_ref)
    if has_v_cache:
        assert v_sub is not None and v_ref is not None
        assert torch.equal(v_sub, v_ref)
    else:
        assert v_sub is None and v_ref is None

    # Fail-fast on empty or unknown sequence ids.
    with pytest.raises(ValueError, match="non-empty"):
        mgr.get_padded_3d_page_pointers_for_sequences([])
    with pytest.raises(KeyError):
        mgr.get_padded_3d_page_pointers_for_sequences([999])


def test_prepare_dual_kv_load_pointers_avoids_page_table_rebuilds(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator", NS.dual
    )
    primary = _make_kv_manager(has_v_cache=False)
    aux = _make_kv_manager(has_v_cache=False)
    dual = DualKVCacheCoordinator(primary, aux)
    dual.allocate_pages_for_sequences([1, 2, 3, 4], [64, 128, 192, 64])
    dual.rebuild_page_table([1, 2])

    p_ver = primary.get_page_table_version()
    a_ver = aux.get_page_table_version()

    ctx = SimpleNamespace(host_view=None)
    pointers = KVCapacityEngine()._prepare_dual_kv_load_pointers(
        ctx, dual, [3, 4], [1, 2]
    )

    assert primary.get_page_table_version() == p_ver
    assert aux.get_page_table_version() == a_ver
    assert list(primary._gpu_page_table_manager.slot_to_seq_id) == [1, 2]
    assert list(aux._gpu_page_table_manager.slot_to_seq_id) == [1, 2]
    assert pointers.sequence_tensor.tolist() == [3, 4]
    assert pointers.primary_page_counts.tolist() == [3, 1]
    assert pointers.aux_page_counts.tolist() == [3, 1]
    assert pointers.primary_k_ptrs.shape == (4, 2, 3)
    assert pointers.aux_k_ptrs.shape == (4, 2, 3)


# ---------------------------------------------------------------------------
# Tier 1: O(1) pages_version short-circuit & bulk CUDA-graph table updates
# ---------------------------------------------------------------------------


def test_rebuild_page_table_o1_short_circuit_with_pages_version():
    mgr = _make_kv_manager()
    mgr.allocate_pages(1, 64)
    mgr.allocate_pages(2, 128)
    mgr.rebuild_page_table([1, 2])
    ptm = mgr._gpu_page_table_manager

    # Second identical rebuild must short-circuit without calling _acquire_cpu_staging.
    with patch.object(
        ptm, "_acquire_cpu_staging", side_effect=AssertionError("should short-circuit")
    ):
        table = mgr.rebuild_page_table([1, 2])
    assert ptm._last_rebuild_unchanged is True
    assert table.shape[0] == 2

    # Mutating a sequence bumps _pages_version and forces an actual rebuild.
    prev_version = mgr._pages_version
    mgr.extend_pages_for_sequence(1, 192)  # 1 -> 3 pages
    assert mgr._pages_version > prev_version
    table2 = mgr.rebuild_page_table([1, 2])
    assert ptm._last_rebuild_unchanged is False
    assert table2.shape == (2, 4)
    assert (table2[0, :3] >= 0).all()
    assert int(table2[0, 3].item()) == -1


def test_update_cuda_graph_table_bulk_shrink_and_heterogeneous_retired_rows():
    mgr = _make_kv_manager(num_pages=64, max_slots=8, max_pages_per_seq=16)
    mgr.allocate_pages(1, 64 * 10)  # 10 pages
    mgr.allocate_pages(2, 64 * 7)   # 7 pages
    mgr.allocate_pages(3, 64 * 5)   # 5 pages
    mgr.allocate_pages(4, 64 * 3)   # 3 pages
    mgr.rebuild_page_table([1, 2, 3, 4])

    ptm = mgr._gpu_page_table_manager
    gtable = ptm.get_cuda_graph_table()
    assert ptm._cuda_graph_row_extents[:4] == [10, 7, 5, 3]

    # Shrink both active width (max 2 pages -> fill_region width 3 < previous extent 10)
    # and active slot count (4 -> 2 with heterogeneous retired extents 5 and 3).
    mgr.allocate_pages(5, 64 * 2)   # 2 pages
    mgr.allocate_pages(6, 64 * 1)   # 1 page
    mgr.rebuild_page_table([5, 6])

    assert ptm._cuda_graph_row_extents[:4] == [2, 1, 0, 0]
    # Active rows have valid pages then -1 across all trailing columns.
    assert (gtable[0, :2] >= 0).all()
    assert (gtable[0, 2:] == -1).all()
    assert int(gtable[1, 0].item()) >= 0
    assert (gtable[1, 1:] == -1).all()
    # Retired rows are completely -1.
    assert (gtable[2:4, :] == -1).all()


def test_dual_kv_coordinator_fast_stats_free_and_single_normalize_keyed_alloc():
    primary = _make_kv_manager()
    aux = _make_kv_manager()
    dual = DualKVCacheCoordinator(primary, aux)

    keys = DualPoolPageKeys.from_rows(
        primary=[[100, 101], [100, 102]],
        auxiliary=[[200, 201], [200, 202]],
    )
    with patch.object(
        primary,
        "_normalize_shared_page_keys",
        wraps=primary._normalize_shared_page_keys,
    ) as spy_p, patch.object(
        aux,
        "_normalize_shared_page_keys",
        wraps=aux._normalize_shared_page_keys,
    ) as spy_a:
        dual.allocate_pages_for_sequences_with_page_keys([1, 2], [128, 128], keys)
        # Each pool normalizes exactly ONCE (not twice via count_new_shared_pages + allocate).
        assert spy_p.call_count == 1
        assert spy_a.call_count == 1

    # get_stats() and free_pages_for_sequences() do not invoke full assert_mirrored_state.
    with patch.object(
        dual,
        "assert_mirrored_state",
        side_effect=AssertionError("hot path must use O(1) mirror check"),
    ):
        stats = dual.get_stats()
        assert stats.num_used_pages == 3
        dual.free_pages_for_sequences([2])
        assert dual.get_stats().num_used_pages == 2

    # Inject a mismatch directly to verify O(1) mirror check catches divergence loudly.
    aux.allocate_pages(99, 64)
    with pytest.raises(RuntimeError, match="mismatch"):
        dual.get_stats()


# ---------------------------------------------------------------------------
# Tier 1 + Tier 3: Dead Rebuild #1 & #2 removal, redundant sync, observability
# ---------------------------------------------------------------------------


def test_release_host_kv_pages_for_batch_respects_rebuild_flag():
    gpu_kv = Mock()
    gpu_kv.is_initialized = True
    worker_view = Mock()
    seq_done = SimpleNamespace(global_idx=10)
    seq_live = SimpleNamespace(global_idx=11)
    pool = SimpleNamespace(get_sequence=lambda u: {"done": seq_done, "live": seq_live}[u])
    ctx = SimpleNamespace(
        host_view=worker_view,
        host_view_aux=None,
        core_engine=None,
        gpu_kv=gpu_kv,
        facts=SimpleNamespace(
            rank=0,
            enable_prefix_cache=False,
            rank_ctx=SimpleNamespace(owns_host_kv=lambda s: True),
        ),
        sched=SimpleNamespace(
            seq_table=SimpleNamespace(uuid_to_local={"done": 0, "live": 1}),
            pool=pool,
            trajectories=SimpleNamespace(kda_record_store=None),
        ),
    )

    KVCapacityEngine()._release_host_kv_pages_for_batch(
        ctx, ["done"], remaining_decode_uuids=["live"], rebuild_page_table=False
    )
    gpu_kv.rebuild_page_table.assert_not_called()

    KVCapacityEngine()._release_host_kv_pages_for_batch(
        ctx, ["done"], remaining_decode_uuids=["live"], rebuild_page_table=True
    )
    gpu_kv.rebuild_page_table.assert_called_once_with([11])


def test_dispatch_page_boundary_no_post_finalize_rebuild_and_no_redundant_cuda_sync(
    monkeypatch,
):
    actions = Mock()
    actions.wait_pending_kv_append_tasks.return_value = 0
    actions.global_batch.get_sequences_by_status.return_value = []
    actions.finalize_async_load_minimal.return_value = (["live", "pending"], [1, 2])
    actions.plan_boundary.return_value = ("dec", {}, None, 64, 1.0)
    actions.apply_boundary_decisions.return_value = (
        ["live", "pending"], [1, 2], None, [], [], [], False,
    )
    actions.get_local_indices_for_uuids.return_value = [1, 2]
    actions.check_host_kv_watermark_trigger.return_value = False

    actions.task.done.return_value = True
    gpu_mgr = SimpleNamespace(
        is_initialized=True,
        page_table_gpu_table=torch.zeros((2, 2), dtype=torch.int32),
        page_table_slot_order=[10, 20],
        _gpu_page_table_manager=SimpleNamespace(
            gpu_table=torch.zeros((2, 2), dtype=torch.int32),
            slot_to_seq_id=[10, 20],
        ),
        rebuild_page_table=actions.gpu_rebuild,
    )

    def _gather(outputs, value):
        outputs[:] = [value] * len(outputs)

    monkeypatch.setattr(
        decode_engine,
        "dist",
        SimpleNamespace(all_gather_object=_gather, barrier=actions.barrier),
    )
    monkeypatch.setattr(decode_engine.torch.cuda, "synchronize", actions.cuda_sync)

    actions.global_batch.get_sequence.side_effect = lambda u: SimpleNamespace(
        global_idx={"live": 10, "pending": 20}[u]
    )
    actions.kv_engine._get_effective_chunk_size.return_value = 64
    dispatch_page_boundary_fn = decode_engine.dispatch_page_boundary
    outcome = dispatch_page_boundary_fn(
        decode_uuids=["live"],
        batch=[1],
        gpu_manager=gpu_mgr,
        pending_async_load_task=actions.task,
        pending_load_uuids=["pending"],
        pending_load_local_indices=[2],
        pending_load_global_ids=[20],
        rank=0,
        world_size=2,
        torch_device="cuda:0",
        core_engine=object(),
        global_batch=actions.global_batch,
        local_to_uuid_map={1: "live", 2: "pending"},
        cb_debug=False,
        require_decode_tokens_read=actions.require_decode_tokens_read,
        wait_pending_kv_append_tasks=actions.wait_pending_kv_append_tasks,
        finalize_async_load_minimal=actions.finalize_async_load_minimal,
        rebuild_page_table_for_batch=actions.rebuild_page_table_for_batch,
        indices=IndexLookupRequest(
            0,
            {1: "live", 2: "pending"},
            {"live": 1, "pending": 2},
            actions.global_batch,
        ),
        plan_boundary=actions.plan_boundary,
        apply_boundary_decisions=actions.apply_boundary_decisions,
        sync_decode_moe_rank_counts=actions.sync_decode_moe_rank_counts,
        advance_boundary_count=actions.advance_boundary_count,
        kv_engine=actions.kv_engine,
        ctx=object(),
        check_host_kv_watermark_trigger=actions.check_host_kv_watermark_trigger,
        timing=FastBoundaryTimingStats(),
    )

    assert outcome.decode_uuids == ["live", "pending"]
    actions.task.result.assert_called_once()
    # No redundant device-wide torch.cuda.synchronize after task completion.
    actions.cuda_sync.assert_not_called()
    # Only the single final rebuild ran (post-finalize dead rebuild removed).
    assert actions.rebuild_page_table_for_batch.call_count == 1
    actions.gpu_rebuild.assert_not_called()


def test_decode_compact_log_contains_boundary_breakdown_fields():
    src = (REPO_ROOT / "batchgen" / "worker" / "decode_engine.py").read_text()
    for field in (
        "wa={timing.wait_async_load_ms:.1f}",
        "fin={timing.finalize_load_ms:.1f}",
        "la={timing.load_alloc_ms:.1f}",
        "ll={timing.load_launch_ms:.1f}",
        "moe={timing.moe_buffer_update_ms:.1f}",
    ):
        assert field in src, f"Missing compact boundary log field: {field}"


# ---------------------------------------------------------------------------
# Tier 2: Digest hashing, pure-TP fast path, boundary.py guard, watermark tensor
# ---------------------------------------------------------------------------


def _sample_seq_state() -> dict:
    return {
        "decoded_length": 12,
        "current_context_length": 76,
        "gpu_pages_allocated": 2,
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
        "kda_record_pages": 0,
        "host_token_capacity": 256,
        "prompt_length": 64,
        "reentry_decoded_baseline": 0,
        "max_decode_length": 100,
        "original_max_decode_length": 100,
        "trajectory_token_length": 76,
        "trajectory_decoded_length": 12,
        "total_decoded_before_eviction": 0,
    }


def _sample_cand_state() -> dict:
    return {
        "pages_needed": 3,
        "assigned_rank": 0,
        "decode_dp_group": 0,
        "status": "PREFILLED",
        "decoded_length": 0,
    }


def test_digest_boundary_local_state_deterministic_and_field_sensitive():
    s1 = _sample_seq_state()
    c1 = _sample_cand_state()
    d_base = _digest_boundary_local_state({"u1": s1, "u2": s1}, {"c1": c1})
    # Order-independent across dict insertion orders.
    d_reordered = _digest_boundary_local_state({"u2": s1, "u1": s1}, {"c1": c1})
    assert d_base == d_reordered
    assert len(d_base) == 16

    # Perturbing any field in seq_state changes the digest.
    for key, val in s1.items():
        mutated = dict(s1)
        mutated[key] = (not val) if isinstance(val, bool) else (val + 1)
        assert _digest_boundary_local_state({"u1": mutated, "u2": s1}, {"c1": c1}) != d_base, key

    # Perturbing any field in candidate_state changes the digest.
    for key, val in c1.items():
        mutated = dict(c1)
        mutated[key] = "ON_HOLD" if isinstance(val, str) else (val + 1)
        assert _digest_boundary_local_state({"u1": s1, "u2": s1}, {"c1": mutated}) != d_base, key


def test_validate_pure_tp_local_payload_enforces_all_invariants():
    s = _sample_seq_state()
    c = _sample_cand_state()
    # Valid case passes.
    _validate_pure_tp_local_payload(["u1"], {"u1": s}, {"c1": c}, [100, 100], [50, 50])

    # Missing active UUID.
    with pytest.raises(RuntimeError, match="missing"):
        _validate_pure_tp_local_payload(["u1", "u2"], {"u1": s}, {}, [100], [50])

    # Unexpected active UUID.
    with pytest.raises(RuntimeError, match="absent from decode list"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s, "extra": s}, {}, [100], [50])

    # Wrong decode_dp_group.
    bad_s = dict(s, decode_dp_group=1)
    with pytest.raises(RuntimeError, match="owner/rank mismatch"):
        _validate_pure_tp_local_payload(["u1"], {"u1": bad_s}, {}, [100], [50])

    # Active/candidate overlap.
    with pytest.raises(RuntimeError, match="also reported as load candidates"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s}, {"u1": c}, [100], [50])

    # Invalid candidate status.
    bad_c = dict(c, status="QUEUEING")
    with pytest.raises(RuntimeError, match="invalid status"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s}, {"c1": bad_c}, [100], [50])

    # Capacity checks: negative, free > total, divergent totals.
    with pytest.raises(RuntimeError, match="negative total_pages"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s}, {}, [-1], [0])
    with pytest.raises(RuntimeError, match="free_pages exceed total_pages"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s}, {}, [10], [11])
    with pytest.raises(RuntimeError, match="total page count diverged"):
        _validate_pure_tp_local_payload(["u1"], {"u1": s}, {}, [10, 11], [5, 5])


def test_boundary_planner_pure_tp_fast_path_and_gloo_broadcast(monkeypatch):
    meta_calls = []

    class _FakeTrajBook:
        def has_sequence(self, uuid):
            return True

        def metadata(self, slot):
            meta_calls.append(slot)
            return SimpleNamespace(token_length=76, decoded_length=12)

    traj_book = _FakeTrajBook()
    sync_meta_calls = []
    trajectories = SimpleNamespace(
        trajectory_book=traj_book,
        slot_for=lambda u: 7,
        has_sequence=lambda u: True,
        synchronize_metadata=lambda *a, **k: sync_meta_calls.append((a, k)),
        kda_state_manager=lambda: None,
    )

    seq = SimpleNamespace(
        uuid="u1",
        global_idx=1,
        kv_token_budget=1024,
        priority=0,
        decoded_length=12,
        current_context_length=76,
        gpu_pages_allocated=2,
        eos_reached=False,
        _rep_detected=False,
        completion_delivered=False,
        assigned_rank=0,
        decode_dp_group=0,
        host_pages_allocated=4,
        host_owned_pages=4,
        kda_record_pages=0,
        host_token_capacity=256,
        prompt_length=64,
        reentry_decoded_baseline=0,
        max_decode_length=100,
        original_max_decode_length=100,
        total_decoded_before_eviction=0,
        status=SequenceStatus.IN_DECODE,
        validate_metadata=lambda *a, **k: None,
        get_additional_gpu_pages_needed=lambda *a, **k: 0,
        get_reclaimable_gpu_pages=lambda *a, **k: 0,
        needs_host_kv_growth=lambda *a, **k: False,
        get_host_growth_pages=lambda cs: 0,
    )
    pool = SimpleNamespace(get_sequence=lambda u: seq if u == "u1" else None)
    gpu_mgr = SimpleNamespace(
        is_initialized=True,
        config=SimpleNamespace(num_pages=100),
        get_stats=lambda: SimpleNamespace(num_free_pages=50, num_total_pages=100),
        free_page_count_fast=lambda: 50,
        count_exclusive_gpu_pages=lambda sid: 2,
    )

    world_size = 4
    fake_gloo = object()
    gather_groups = []
    bcast_groups = []
    fake_decisions = BoundaryDecisions(
        completed_uuids=[],
        active_uuids=["u1"],
        host_growth_uuids=[],
        host_growth_pages=[],
        growth_feasible=False,
        host_evicted_uuids=[],
        onhold_uuids=[],
        seqs_needing_extension=[],
        new_load_uuids=[],
        decode_uuids_final=["u1"],
    )

    def _all_gather(out_list, inp, group=None):
        gather_groups.append(group)
        assert inp.device.type == "cpu" and inp.dim() == 1
        assert all(t.device.type == "cpu" and t.shape == inp.shape for t in out_list)
        for out_item in out_list:
            out_item.copy_(inp)

    def _broadcast_object_list(obj_list, src=0, group=None):
        bcast_groups.append(group)
        obj_list[0] = fake_decisions

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        new_group=lambda ranks, backend: fake_gloo,
        all_gather=_all_gather,
        all_gather_into_tensor=lambda *a, **k: pytest.fail(
            "Gloo pure-TP gather must use dist.all_gather on 1D CPU tensors"
        ),
        all_gather_object=lambda *a, **k: pytest.fail("should not fall back to all_gather_object"),
        all_reduce=lambda *a, **k: pytest.fail("pure-TP fast path must skip post_gather_errors all_reduce"),
        broadcast_object_list=_broadcast_object_list,
    )

    monkeypatch.setattr(planner_mod, "dist", fake_dist)
    monkeypatch.setattr(planner_mod, "_BOUNDARY_GLOO_GROUP_CACHE", {})
    monkeypatch.setattr(
        planner_mod,
        "validate_boundary_payload_alignment",
        lambda *a, **k: pytest.fail("pure-TP fast path validates once, not 8x"),
    )
    # Create CPU tensors even though ctx.facts.device claims type=="cuda".
    real_tensor = torch.tensor
    real_empty = torch.empty
    monkeypatch.setattr(
        planner_mod.torch,
        "tensor",
        lambda data, dtype=None, device=None: real_tensor(data, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        planner_mod.torch,
        "empty",
        lambda shape, dtype=None, device=None: real_empty(shape, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        planner_mod, "_compute_decisions", lambda *a, **k: fake_decisions
    )

    outputs = []
    for rank in (0, 2):
        meta_calls.clear()
        ctx = SimpleNamespace(
            facts=SimpleNamespace(
                rank=rank,
                world_size=world_size,
                attn_tp_size=world_size,
                device=SimpleNamespace(type="cuda"),
                host_kv_chunk_size=64,
                max_step_tokens=1,
                crossing_reserve_pages=0,
                rank_ctx=SimpleNamespace(num_nodes=1),
            ),
            sched=SimpleNamespace(
                pool=pool,
                seq_table=SimpleNamespace(uuid_to_local={"u1": 0}),
                trajectories=trajectories,
            ),
            host_view=None,
            core_engine=None,
            chunk_sizer=None,
        )
        timing = FastBoundaryTimingStats()
        kv_engine = KVCapacityEngine(KVCapacityState())
        with patch.object(KVCapacityEngine, "_get_effective_chunk_size", return_value=64), patch.object(
            KVCapacityEngine, "_gather_host_kv_stats_by_node", return_value=[]
        ):
            res = BoundaryPlanner().plan(
                ctx, lambda s: False, 512, ["u1"], gpu_mgr, timing, 0.0, kv_engine=kv_engine
            )
        # Trajectory metadata queried ONCE per sequence, not twice.
        assert len(meta_calls) == 1
        outputs.append(res)

    # Zero trajectory syncs on locally-owned pure-TP fast path.
    assert sync_meta_calls == []
    # Both rank 0 and follower rank 2 used the cached Gloo group for gather & broadcast.
    assert gather_groups == [fake_gloo, fake_gloo]
    assert bcast_groups == [fake_gloo, fake_gloo]
    # Rank 0 and non-rank-0 produced identical decisions and global_seq_state.
    assert outputs[0][0] == outputs[1][0] == fake_decisions
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][1]["u1"]["owning_rank"] == 0


def test_boundary_planner_pure_tp_digest_mismatch_falls_back_to_full_gather(monkeypatch):
    seq = SimpleNamespace(
        uuid="u1",
        global_idx=1,
        kv_token_budget=1024,
        priority=0,
        decoded_length=12,
        current_context_length=76,
        gpu_pages_allocated=2,
        eos_reached=False,
        _rep_detected=False,
        completion_delivered=False,
        assigned_rank=0,
        decode_dp_group=0,
        host_pages_allocated=4,
        host_owned_pages=4,
        kda_record_pages=0,
        host_token_capacity=256,
        prompt_length=64,
        reentry_decoded_baseline=0,
        max_decode_length=100,
        original_max_decode_length=100,
        total_decoded_before_eviction=0,
        status=SequenceStatus.IN_DECODE,
        validate_metadata=lambda *a, **k: None,
        get_additional_gpu_pages_needed=lambda *a, **k: 0,
        get_reclaimable_gpu_pages=lambda *a, **k: 0,
        needs_host_kv_growth=lambda *a, **k: False,
        get_host_growth_pages=lambda cs: 0,
    )
    pool = SimpleNamespace(get_sequence=lambda u: seq if u == "u1" else None)
    gpu_mgr = SimpleNamespace(
        is_initialized=True,
        config=SimpleNamespace(num_pages=100),
        get_stats=lambda: SimpleNamespace(num_free_pages=50, num_total_pages=100),
        free_page_count_fast=lambda: 50,
        count_exclusive_gpu_pages=lambda sid: 2,
    )

    fallback_called = []

    def _all_gather_into_tensor(out, inp):
        out[0].copy_(inp)
        out[1].copy_(inp)
        out[1, 3] = inp[3] ^ 0x55  # simulate digest mismatch on rank 1

    def _all_gather_object(out, payload):
        fallback_called.append(True)
        out[0] = payload
        diverged = dict(payload)
        diverged["seq_state"] = {"u1": dict(payload["seq_state"]["u1"], decoded_length=99)}
        out[1] = diverged

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        all_gather_into_tensor=_all_gather_into_tensor,
        all_gather_object=_all_gather_object,
    )
    monkeypatch.setattr(planner_mod, "dist", fake_dist)
    real_tensor = torch.tensor
    real_empty = torch.empty
    monkeypatch.setattr(
        planner_mod.torch,
        "tensor",
        lambda data, dtype=None, device=None: real_tensor(data, dtype=dtype, device="cpu"),
    )
    monkeypatch.setattr(
        planner_mod.torch,
        "empty",
        lambda shape, dtype=None, device=None: real_empty(shape, dtype=dtype, device="cpu"),
    )

    ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank=0,
            world_size=2,
            attn_tp_size=2,
            device=SimpleNamespace(type="cuda"),
            host_kv_chunk_size=64,
            max_step_tokens=1,
            crossing_reserve_pages=0,
            rank_ctx=SimpleNamespace(num_nodes=1),
        ),
        sched=SimpleNamespace(
            pool=pool,
            seq_table=SimpleNamespace(uuid_to_local={"u1": 0}),
            trajectories=SimpleNamespace(
                trajectory_book=None,
                kda_state_manager=lambda: None,
            ),
        ),
        host_view=None,
        core_engine=None,
        chunk_sizer=None,
    )
    kv_engine = KVCapacityEngine(KVCapacityState())
    with patch.object(KVCapacityEngine, "_get_effective_chunk_size", return_value=64):
        with pytest.raises(RuntimeError, match="DECODED_LENGTH diverged"):
            BoundaryPlanner().plan(
                ctx, lambda s: False, 512, ["u1"], gpu_mgr, FastBoundaryTimingStats(), 0.0,
                kv_engine=kv_engine,
            )
    assert fallback_called == [True]


def test_boundary_skips_eviction_candidate_sort_when_no_growth_debt(monkeypatch):
    monkeypatch.setattr(
        boundary_mod,
        "plan_host_kv_growth_evictions",
        lambda **kw: pytest.fail("must not sort eviction candidates when node_growth_uuids is empty"),
    )
    seq_state = {
        "u1": {
            "completed": False,
            "decoded_length": 5,
            "current_context_length": 69,
            "gpu_pages_allocated": 2,
            "additional_pages_needed": 0,
            "assigned_rank": 0,
            "decode_dp_group": 0,
            "needs_host_growth": False,
            "host_growth_pages": 0,
            "host_owned_pages": 4,
            "kda_record_pages": 0,
            "kv_token_budget": 1024,
        },
    }
    seq_meta = {
        "u1": BoundarySeqMeta(
            global_idx=1,
            priority=0,
            current_context_length=69,
            host_token_capacity=256,
            host_pages_allocated=4,
        ),
    }
    req = BoundaryDecisionRequest(
        decode_uuids=("u1",),
        global_seq_state=seq_state,
        global_candidate_info={},
        per_rank_free=(100,),
        per_rank_total=(200,),
        chunk_size=64,
        per_node_host_stats=(
            {"node_id": 0, "num_total_pages": 500, "num_free_pages": 120, "num_reclaimable_pages": 30},
        ),
        world_size=1,
        num_gpus_per_node=1,
        attn_tp_size=1,
        enable_host_kv_eviction=True,
        seq_meta=seq_meta,
    )
    decisions = BoundaryHandler.compute_decisions(req)
    assert decisions.host_evicted_uuids == []
    assert decisions.host_growth_uuids == []
    assert decisions.growth_feasible is False
    assert decisions.host_planned_free_pages is None


def test_validate_boundary_payload_alignment_large_batch_set_lookup():
    n = 1500
    uuids = [f"seq-{i}" for i in range(n)]
    seq_state = {
        u: {
            "assigned_rank": 0,
            "decode_dp_group": 0,
            "host_owned_pages": 2,
            "decoded_length": 10,
            "current_context_length": 74,
            "eos_reached": False,
            "rep_detected": False,
            "completed": False,
        }
        for u in uuids
    }
    payloads = [
        {
            "total_pages": 10000,
            "free_pages": 5000,
            "seq_state": seq_state,
            "candidate_state": {},
        }
    ]
    validate_boundary_payload_alignment(uuids, payloads, group_size=1)
    # Catch unexpected active UUID cleanly.
    seq_state["unexpected-extra"] = dict(seq_state["seq-0"])
    with pytest.raises(RuntimeError, match="absent from decode list"):
        validate_boundary_payload_alignment(uuids, payloads, group_size=1)


def test_watermark_trigger_uses_tensor_gather_when_cuda_dist_ready(monkeypatch):
    gather_calls = []

    def _all_gather(out_list, inp, group=None):
        gather_calls.append(tuple(inp.tolist()))
        out_list[0].copy_(inp)
        for t in out_list[1:]:
            t.zero_()

    fake_gloo = object()
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        new_group=lambda ranks, backend: fake_gloo,
        all_gather=_all_gather,
        all_gather_object=lambda *a, **k: pytest.fail("should use tensor gather"),
    )
    monkeypatch.setattr(kv_mod, "dist", fake_dist)

    pool = SimpleNamespace(
        has_queueing=lambda: True,
        has_evicted=lambda: False,
        get_sequences_by_status=lambda status: ["q1"],
    )
    stats = {
        "node_id": 0,
        "num_used_pages": 20,
        "num_total_pages": 100,
        "num_free_pages": 80,
        "free_percent": 80,
    }
    kv_state = KVCapacityState()
    should_trigger = KVCapacityEngine(kv_state)._check_host_kv_watermark_trigger(
        rank=0,
        local_rank=0,
        world_size=2,
        enable_decode_preemption=True,
        enable_host_kv_eviction=False,
        host_kv_watermark=70,
        pool=pool,
        _get_host_kv_utilization=lambda: dict(stats),
        _credit_reclaimable_prefix_pages=lambda s: s,
    )
    assert should_trigger is True
    assert gather_calls == [(1, 0, 20, 100, 80, 80)]
    assert kv_state.host_kv_page_stats == {
        "used": 20,
        "total": 100,
        "free_percent": 80,
        "num_nodes": 1,
    }


# ---------------------------------------------------------------------------
# Tier 3: C++ structural checks (no per-call std::async, pooled pinned slots,
# page-level dedup in BuildPageCopyPlan, single-pass batched ReleaseSequences)
# ---------------------------------------------------------------------------


def test_cpp_boundary_coalescing_structural_invariants():
    worker_view_src = (
        REPO_ROOT / "core" / "KV_Storage" / "host_paged_kv_worker_view.h"
    ).read_text()
    backend_src = (
        REPO_ROOT / "core" / "KV_Storage" / "host_paged_kv_backend.cpp"
    ).read_text()

    assert "std::async(" not in worker_view_src
    assert "class PinnedPointerSlotPool" in worker_view_src
    assert "class PersistentAsyncWorker" in worker_view_src
    assert "async_worker_.Stop()" in worker_view_src
    assert "seen_page_pairs" in worker_view_src

    assert "std::async(" not in backend_src
    assert "void HostPagedKVBackend::SharedState::ReleaseSequences(" in backend_src


def test_pinned_cpu_staging_inference_mode_transition_and_contiguity(monkeypatch):
    """Reproduce Suite 1 crash: staging allocated inside inference_mode must be
    mutable outside inference_mode and stay C-contiguous across shape changes."""
    mgr = NS.mgr._GPUPageTableManager(
        device=torch.device("cpu"),
        max_pages_per_sequence=128,
        max_slots=16,
    )

    class _FakeCudaDevice:
        type = "cuda"

    mgr.device = _FakeCudaDevice()
    real_empty = torch.empty

    def _cpu_empty(shape, *, dtype=None, pin_memory=False):
        return real_empty(shape, dtype=dtype)

    monkeypatch.setattr(torch, "empty", _cpu_empty)

    # First acquisition happens inside torch.inference_mode() (decode loop).
    with torch.inference_mode():
        v1, slot1 = mgr._acquire_cpu_staging(num_slots=8, desired_pages=100)
        assert v1.is_contiguous()
        assert not v1.is_inference()
        assert slot1 == 1
        mgr._last_valid_slot = slot1
        v2, slot2 = mgr._acquire_cpu_staging(num_slots=8, desired_pages=100)
        assert v2.is_contiguous()
        assert not v2.is_inference()
        assert slot2 == 0
        mgr._last_valid_slot = slot2

    # Subsequent acquisition runs outside inference_mode (decode-entry rebuild).
    # Must NOT raise "Inplace update to inference tensor outside InferenceMode".
    v3, slot3 = mgr._acquire_cpu_staging(num_slots=4, desired_pages=64)
    assert v3.is_contiguous()
    assert v3.shape == (4, 64)
    assert slot3 == 1
    v3[0, :3] = torch.tensor([7, 8, 9], dtype=torch.int32)
    assert v3[0, :3].tolist() == [7, 8, 9]

