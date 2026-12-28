"""Unit tests for boundary overlap & CPU Gloo control plane."""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from batchgen.worker.engine.continuous_batching import FastBoundaryTimingStats

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_overlap_modules():
    """Import KV managers and worker boundary modules without native/triton deps."""
    saved = dict(sys.modules)
    saved_path = list(sys.path)
    try:
        for name, path in (
            ("batchgen", "batchgen"),
            ("batchgen.config", "batchgen/config"),
            ("batchgen.kv_cache", "batchgen/kv_cache"),
            ("batchgen.attention", "batchgen/attention"),
            ("batchgen.attention.mla", "batchgen/attention/mla"),
            ("batchgen.prefill", "batchgen/prefill"),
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
        sys.modules.pop("batchgen.sampling", None)

        return SimpleNamespace(
            mgr=importlib.import_module("batchgen.kv_cache.gpu_paged_kv_manager"),
            dual=importlib.import_module("batchgen.kv_cache.dual_kv_cache_coordinator"),
            dual_host=importlib.import_module("batchgen.kv_cache.dual_host_kv_coordinator"),
            sync=importlib.import_module("batchgen.worker.sync"),
            decode_engine=importlib.import_module("batchgen.worker.decode_engine"),
            kv_cap=importlib.import_module("batchgen.worker.kv_capacity_engine"),
            kv_state=importlib.import_module("batchgen.worker.kv_capacity_state"),
            indexing=importlib.import_module("batchgen.worker.indexing"),
            async_dma=importlib.import_module("batchgen.worker.async_dma_channel"),
            planner=importlib.import_module("batchgen.worker.admission.boundary_planner"),
            executor=importlib.import_module("batchgen.worker.admission.boundary_executor"),
        )
    finally:
        for name in [n for n in sys.modules if n not in saved]:
            del sys.modules[name]
        for name, module in saved.items():
            sys.modules[name] = module
        sys.path[:] = saved_path


NS = _load_overlap_modules()
GPUPagedKVCacheManager = NS.mgr.GPUPagedKVCacheManager
GPUPagedKVConfig = NS.mgr.GPUPagedKVConfig
DualKVCacheCoordinator = NS.dual.DualKVCacheCoordinator
DualPoolPageKeys = NS.dual.DualPoolPageKeys
DualHostKVCoordinator = NS.dual_host.DualHostKVCoordinator
DualAsyncKVTask = NS.dual_host.DualAsyncKVTask
NoOpAsyncKVTask = NS.dual_host.NoOpAsyncKVTask
invoke_flat_paged_kv_load = NS.dual_host.invoke_flat_paged_kv_load
decode_engine = NS.decode_engine
dispatch_page_boundary = NS.decode_engine.dispatch_page_boundary
KVCapacityEngine = NS.kv_cap.KVCapacityEngine
KVCapacityState = NS.kv_state.KVCapacityState
IndexLookupRequest = NS.indexing.IndexLookupRequest
DecodeRoundAsyncChannel = NS.async_dma.DecodeRoundAsyncChannel
DeferredAsyncLoad = NS.executor.DeferredAsyncLoad
get_cpu_control_group = NS.sync.get_cpu_control_group
verify_decode_set_agreement = NS.sync.verify_decode_set_agreement


def _make_kv_manager(
    *,
    num_layers: int = 4,
    num_pages: int = 64,
    page_size: int = 64,
    has_v_cache: bool = False,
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
        cuda_graph_max_slots=16,
        cuda_graph_max_pages_per_sequence=32,
    )
    mgr = GPUPagedKVCacheManager(config=cfg, device="cpu")
    mgr.initialize()
    return mgr


# ---------------------------------------------------------------------------
# 1. Reordering: r and moe run BEFORE ll, and b runs on CPU Gloo
# ---------------------------------------------------------------------------


def test_dispatch_page_boundary_runs_r_and_moe_before_ll_and_gloo_barrier(
    monkeypatch,
):
    events = []
    fake_gloo = object()
    launched_concrete_task = SimpleNamespace(
        done=lambda: True, wait=lambda: events.append("task.wait"), abort_kda_restore=None
    )

    def _new_group(ranks, backend):
        assert backend == "gloo"
        events.append(("new_group", tuple(ranks), backend))
        return fake_gloo

    def _all_reduce(tensor, op=None, group=None):
        assert tensor.device.type == "cpu"
        assert group is fake_gloo
        events.append(("verify_all_reduce", group))

    def _barrier(group=None):
        events.append(("barrier", group))

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        ReduceOp=SimpleNamespace(MAX="MAX", MIN="MIN"),
        new_group=_new_group,
        all_reduce=_all_reduce,
        all_gather_object=lambda *a, **k: pytest.fail("digest agreed; no object gather"),
        barrier=_barrier,
    )
    monkeypatch.setattr(decode_engine, "dist", fake_dist)

    kv_stub = SimpleNamespace(
        _launch_dual_host_kv_load=lambda ctx, payload: (
            events.append("ll:kv_dma") or launched_concrete_task
        ),
        _begin_async_kda_restore=lambda ctx, gids: (
            events.append(("ll:kda_restore", tuple(gids))) or (object(), lambda: None)
        ),
    )

    timing = FastBoundaryTimingStats()

    def _plan(decode_uuids, gpu_manager, t, t0):
        events.append("plan")
        return "dec", {}, "view", 64, t0

    def _apply(decisions, decode_uuids, batch, gpu_manager, worker_view, seq_state, chunk, t, start, t0):
        events.append("apply:alloc_and_prep")
        deferred = DeferredAsyncLoad(
            kv=kv_stub,
            ctx=object(),
            worker_view=worker_view,
            new_load_global=[101, 102],
            mode="dual",
            payload="pointers",
            timing=t,
        )
        return decode_uuids, batch, deferred, ["u_new1", "u_new2"], [2, 3], [101, 102], False

    prev_task = SimpleNamespace(
        done=lambda: True, result=lambda: events.append("wa:prev_task.result")
    )

    def _finalize(task, uuids, locals_, globals_, cur_uuids, cur_batch, gpu_mgr):
        events.append("fin:integrate_prev")
        return cur_uuids + uuids, cur_batch + locals_

    global_batch_stub = SimpleNamespace(
        get_sequences_by_status=lambda s: [],
        get_sequence=lambda u: SimpleNamespace(global_idx={"u_live": 10, "u_prev": 100}[u]),
    )
    kv_engine_stub = SimpleNamespace(_get_effective_chunk_size=lambda ctx: 64)
    outcome = dispatch_page_boundary(
        decode_uuids=["u_live"],
        batch=[0],
        gpu_manager=None,
        pending_async_load_task=prev_task,
        pending_load_uuids=["u_prev"],
        pending_load_local_indices=[1],
        pending_load_global_ids=[100],
        rank=0,
        world_size=2,
        torch_device=torch.device("cpu"),
        core_engine=object(),
        global_batch=global_batch_stub,
        local_to_uuid_map={0: "u_live", 1: "u_prev"},
        cb_debug=False,
        require_decode_tokens_read=lambda tag: events.append("require_tokens"),
        wait_pending_kv_append_tasks=lambda sync_distributed_errors=True: (
            events.append("wait_kv_append") or 0
        ),
        finalize_async_load_minimal=_finalize,
        rebuild_page_table_for_batch=lambda b, gm: events.append(("r:rebuild", list(b))),
        indices=IndexLookupRequest(
            0,
            {0: "u_live", 1: "u_prev"},
            {"u_live": 0, "u_prev": 1},
            global_batch_stub,
        ),
        plan_boundary=_plan,
        apply_boundary_decisions=_apply,
        sync_decode_moe_rank_counts=lambda b, reason="": events.append(("moe:sync", list(b))),
        advance_boundary_count=lambda: 1,
        kv_engine=kv_engine_stub,
        ctx=object(),
        check_host_kv_watermark_trigger=lambda: (events.append("watermark") or False),
        timing=timing,
    )

    assert outcome.new_async_task is launched_concrete_task
    assert timing.load_launch_ms >= 0.0

    # Strict ordering proof:
    # wa -> Gloo barrier -> fin -> plan -> apply (alloc/prep) -> r -> moe -> ll (KV + KDA) -> Gloo b
    idx_wa = events.index("wa:prev_task.result")
    idx_wa_bar = events.index(("barrier", fake_gloo))
    idx_fin = events.index("fin:integrate_prev")
    idx_apply = events.index("apply:alloc_and_prep")
    idx_r = events.index(("r:rebuild", [0, 1]))
    idx_moe = events.index(("moe:sync", [0, 1]))
    idx_ll_kv = events.index("ll:kv_dma")
    idx_ll_kda = events.index(("ll:kda_restore", (101, 102)))
    idx_final_bar = len(events) - 1 - events[::-1].index(("barrier", fake_gloo))

    assert idx_wa < idx_wa_bar < idx_fin < idx_apply < idx_r < idx_moe < idx_ll_kv < idx_ll_kda < idx_final_bar
    # Only ONE Gloo group was ever created across the whole boundary.
    assert sum(1 for e in events if isinstance(e, tuple) and e[0] == "new_group") == 1


def test_deferred_async_load_single_flat_all_zero_returns_noop_and_attaches_kda():
    abort_cb = lambda: None
    kda_calls = []
    kv_stub = SimpleNamespace(
        _begin_async_kda_restore=lambda ctx, gids: (
            kda_calls.append(list(gids)) or (object(), abort_cb)
        )
    )
    view_stub = SimpleNamespace(
        async_load_layer_paged_kv_to_device_flat=lambda *a, **k: pytest.fail(
            "must not launch C++ flat load when all active_page_counts are 0"
        )
    )
    timing = FastBoundaryTimingStats()
    deferred = DeferredAsyncLoad(
        kv=kv_stub,
        ctx=object(),
        worker_view=view_stub,
        new_load_global=[501],
        mode="single_flat",
        payload={
            "sequence_tensor": torch.tensor([501], dtype=torch.int64),
            "active_page_counts": torch.tensor([0], dtype=torch.int32),
            "total_pages_per_seq": torch.tensor([0], dtype=torch.int32),
            "k_ptrs": torch.empty((4, 0), dtype=torch.int64),
            "v_ptrs": None,
            "host_page_offsets": torch.tensor([3], dtype=torch.int64),
        },
        timing=timing,
    )
    assert deferred.done() is False
    with patch.dict(
        sys.modules,
        {"batchgen.kv_cache.dual_host_kv_coordinator": NS.dual_host},
    ):
        task = deferred.launch()
    assert isinstance(task, NoOpAsyncKVTask)
    assert task.done() is True
    assert task.abort_kda_restore is abort_cb
    assert kda_calls == [[501]]
    # Idempotent launch returns the same task.
    assert deferred.launch() is task
    assert deferred.done() is True


# ---------------------------------------------------------------------------
# 2. Shared-prefix skip (data-race fix) across manager, coordinator, host, C++
# ---------------------------------------------------------------------------


def test_shared_prefix_skip_prevents_recopy_of_resident_and_inbatch_pages():
    mgr = _make_kv_manager(num_layers=4, num_pages=64, page_size=64, has_v_cache=True)

    # Active decode sequence 1 holds prefix keys [10, 11] + private [12].
    mgr.allocate_pages_for_sequences_with_page_keys(
        [1], [192], [[10, 11, 12]]
    )
    assert mgr.get_load_skip_leading_pages([1]).tolist() == [0]
    seq1_gpu_pages = set(mgr._sequences[1].pages.tolist())
    seq1_k_ptrs = set(mgr._k_page_ptr_table[0, list(seq1_gpu_pages)].tolist())

    # New load batch:
    # - seq 2 shares resident [10, 11] + new in-batch shared [20] + private [21] -> skip=2
    # - seq 3 shares resident [10, 11] + in-batch claimed [20] + private [22]   -> skip=3
    # - seq 4 shares ONLY resident [10, 11] (degenerate 0-copy case)            -> skip=2
    mgr.allocate_pages_for_sequences_with_page_keys(
        [2, 3, 4],
        [256, 256, 128],
        [
            [10, 11, 20, 21],
            [10, 11, 20, 22],
            [10, 11],
        ],
    )
    skips = mgr.get_load_skip_leading_pages([2, 3, 4])
    assert skips.dtype == torch.int64 and skips.device.type == "cpu"
    assert skips.tolist() == [2, 3, 2]

    counts, totals, k_2d, v_2d = mgr.get_flat_2d_page_pointers_for_sequences(
        [2, 3, 4], skip_leading_pages=skips
    )
    assert counts.tolist() == [2, 1, 0]
    assert totals.tolist() == [2, 1, 0]
    assert k_2d.shape == (4, 3)
    assert v_2d is not None and v_2d.shape == (4, 3)

    # CRITICAL DATA-RACE INVARIANT: none of the emitted H2D target device
    # pointers may alias ANY physical GPU page already resident for seq 1.
    emitted_k_layer0 = set(k_2d[0].tolist())
    assert emitted_k_layer0.isdisjoint(seq1_k_ptrs)
    assert len(emitted_k_layer0) == 3  # exactly pages for keys {20, 21, 22}

    # All-zero copy batch returns empty [num_layers, 0] cleanly.
    c0, t0, k0, v0 = mgr.get_flat_2d_page_pointers_for_sequences(
        [4], skip_leading_pages=[2]
    )
    assert c0.tolist() == [0] and t0.tolist() == [0]
    assert k0.shape == (4, 0) and v0 is not None and v0.shape == (4, 0)

    # Out-of-range skip_leading_pages fails loudly.
    with pytest.raises(ValueError, match="out of range"):
        mgr.get_flat_2d_page_pointers_for_sequences([4], skip_leading_pages=[3])
    with pytest.raises(ValueError, match="out of range"):
        mgr.get_flat_2d_page_pointers_for_sequences([4], skip_leading_pages=[-1])

    # Freeing clears recorded skip counts.
    mgr.free_pages_for_sequences([2, 3, 4])
    assert mgr.get_load_skip_leading_pages([2, 3, 4]).tolist() == [0, 0, 0]


def test_resident_page_after_newly_allocated_page_raises_loudly():
    mgr = _make_kv_manager(num_pages=32)
    # Pre-populate resident key 100.
    mgr.allocate_pages_for_sequences_with_page_keys([1], [64], [[100]])

    # Two new sequences share new key 200 at index 0, followed by pre-existing
    # resident key 100 at index 1. Both keys are "shared", so only the explicit
    # resident-after-new check catches this prefix-tree violation.
    with pytest.raises(
        ValueError,
        match="pre-existing resident shared GPU page appears after a newly allocated page",
    ):
        mgr.allocate_pages_for_sequences_with_page_keys(
            [2, 3],
            [128, 128],
            [[200, 100], [200, 100]],
        )


def test_dual_kv_skip_leading_pages_end_to_end_and_stale_binding_fail_fast(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_kv_cache_coordinator", NS.dual
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.kv_cache.dual_host_kv_coordinator", NS.dual_host
    )
    primary_gpu = _make_kv_manager(has_v_cache=False)
    aux_gpu = _make_kv_manager(has_v_cache=False)
    dual_gpu = DualKVCacheCoordinator(primary_gpu, aux_gpu)

    # Resident sequence 10.
    dual_gpu.allocate_pages_for_sequences_with_page_keys(
        [10],
        [192],
        DualPoolPageKeys.from_rows(primary=[[1, 2, 3]], auxiliary=[[101, 102, 103]]),
    )
    # New load batch [20, 30] sharing resident prefix [1, 2] / [101, 102].
    dual_gpu.allocate_pages_for_sequences_with_page_keys(
        [20, 30],
        [256, 192],
        DualPoolPageKeys.from_rows(
            primary=[[1, 2, 4, 5], [1, 2, 4]],
            auxiliary=[[101, 102, 104, 105], [101, 102, 104]],
        ),
    )
    assert dual_gpu.get_load_skip_leading_pages([20, 30]).tolist() == [2, 3]

    p_calls = []
    a_calls = []
    p_task = SimpleNamespace(done=lambda: True, wait=lambda: None)
    a_task = SimpleNamespace(done=lambda: True, wait=lambda: None)

    class _OffsetFlatView:
        def __init__(self, log, task):
            self._log = log
            self._task = task

        def async_load_layer_paged_kv_to_device_flat(
            self,
            sequence_ids,
            active_page_counts,
            total_pages_per_seq,
            k_device_ptrs_2d,
            v_device_ptrs_2d=None,
            tensors=(),
            host_page_offsets=None,
        ):
            self._log.append(
                (
                    sequence_ids,
                    active_page_counts,
                    total_pages_per_seq,
                    k_device_ptrs_2d,
                    host_page_offsets,
                )
            )
            return self._task

    dual_host = DualHostKVCoordinator(
        _OffsetFlatView(p_calls, p_task),
        _OffsetFlatView(a_calls, a_task),
    )
    engine = KVCapacityEngine()
    ctx = SimpleNamespace(host_view=dual_host)

    pointers = engine._prepare_dual_kv_load_pointers(ctx, dual_gpu, [20, 30])
    assert pointers.primary_page_counts.tolist() == [2, 0]
    assert pointers.aux_page_counts.tolist() == [2, 0]
    assert pointers.primary_k_ptrs.shape == (4, 2)
    assert pointers.primary_host_page_offsets.tolist() == [2, 3]
    assert pointers.aux_host_page_offsets.tolist() == [2, 3]

    task = engine._launch_dual_host_kv_load(ctx, pointers)
    assert isinstance(task, DualAsyncKVTask)
    assert len(p_calls) == 1 and len(a_calls) == 1
    assert p_calls[0][1] == [2, 0]
    assert p_calls[0][4].tolist() == [2, 3]
    assert a_calls[0][4].tolist() == [2, 3]

    # All-zero active counts returns NoOpAsyncKVTask without calling C++.
    p_calls.clear()
    a_calls.clear()
    pointers_zero = engine._prepare_dual_kv_load_pointers(ctx, dual_gpu, [30])
    assert pointers_zero.primary_page_counts.tolist() == [0]
    task_zero = engine._launch_dual_host_kv_load(ctx, pointers_zero)
    assert isinstance(task_zero, NoOpAsyncKVTask)
    assert task_zero.done() is True
    assert p_calls == [] and a_calls == []

    # Fail-fast when non-zero host_page_offsets hits a stale 6-arg binding.
    class _Stale6ArgView:
        def async_load_layer_paged_kv_to_device_flat(
            self, sequence_ids, active_page_counts, total_pages_per_seq, k_ptrs, v_ptrs=None, tensors=()
        ):
            return "stale"

    with pytest.raises(RuntimeError, match="host_page_offsets"):
        invoke_flat_paged_kv_load(
            _Stale6ArgView(),
            sequence_ids=[20],
            active_page_counts=[2],
            total_pages_per_seq=[2],
            k_device_ptrs=torch.zeros((4, 2), dtype=torch.int64),
            v_device_ptrs=None,
            host_page_offsets=torch.tensor([2], dtype=torch.int64),
        )


def test_cpp_flat_load_host_page_offsets_structural_invariants():
    header = (
        REPO_ROOT / "core" / "KV_Storage" / "host_paged_kv_worker_view.h"
    ).read_text(encoding="utf-8")
    binding = (REPO_ROOT / "core" / "batchgen_Binding.cpp").read_text(encoding="utf-8")

    assert "std::optional<torch::Tensor> host_page_offsets = std::nullopt" in header
    assert "offset > available || requested > available - offset" in header
    assert "pages[host_offset + slot]" in header
    assert 'py::arg("host_page_offsets") = py::none()' in binding


# ---------------------------------------------------------------------------
# 3. Persistent CPU Gloo control-plane collectives across boundary modules
# ---------------------------------------------------------------------------


def test_get_cpu_control_group_caches_and_propagates_errors():
    created = []
    gloo_obj = object()
    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        new_group=lambda ranks, backend: (created.append((tuple(ranks), backend)) or gloo_obj),
    )

    assert get_cpu_control_group(1, dist_mod=fake_dist) is None
    assert get_cpu_control_group(4, dist_mod=fake_dist) is gloo_obj
    assert get_cpu_control_group(4, dist_mod=fake_dist) is gloo_obj
    assert created == [((0, 1, 2, 3), "gloo")]

    # Real multi-rank failure raises loudly.
    broken_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        new_group=lambda ranks, backend: (_ for _ in ()).throw(RuntimeError("gloo init failed")),
    )
    with pytest.raises(RuntimeError, match="gloo init failed"):
        get_cpu_control_group(4, dist_mod=broken_dist)


def test_verify_decode_set_agreement_uses_cpu_gloo_group():
    fake_gloo = object()
    calls = []

    def _all_reduce(vec, op=None, group=None):
        assert vec.device.type == "cpu"
        assert group is fake_gloo
        calls.append(("all_reduce", vec.tolist(), group))

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        ReduceOp=SimpleNamespace(MAX="MAX"),
        new_group=lambda ranks, backend: fake_gloo,
        all_reduce=_all_reduce,
        all_gather_object=lambda *a, **k: pytest.fail("should not gather on matching digest"),
    )
    verify_decode_set_agreement(
        fake_dist, SimpleNamespace(type="cuda"), rank=0, world_size=4, decode_uuids=["u1", "u2"]
    )
    assert len(calls) == 1
    assert calls[0][2] is fake_gloo


def test_kv_capacity_engine_snapshot_and_growth_and_watermark_use_cpu_gloo(
    monkeypatch,
):
    fake_gloo = object()
    gloo_ops = []

    def _all_gather(out_list, inp, group=None):
        assert inp.device.type == "cpu" and inp.dim() == 1
        assert all(t.device.type == "cpu" and t.shape == inp.shape for t in out_list)
        assert group is fake_gloo
        gloo_ops.append(("all_gather", group))
        out_list[0].copy_(inp)
        for t in out_list[1:]:
            if inp.shape[0] == 6 and int(inp[0].item()) == 1:
                t.zero_()
            else:
                t.copy_(inp)

    def _all_reduce(tensor, op=None, group=None):
        assert tensor.device.type == "cpu"
        assert group is fake_gloo
        gloo_ops.append(("all_reduce", group))

    fake_dist = SimpleNamespace(
        is_initialized=lambda: True,
        group=SimpleNamespace(WORLD=object()),
        ReduceOp=SimpleNamespace(MIN="MIN", MAX="MAX"),
        new_group=lambda ranks, backend: fake_gloo,
        all_gather=_all_gather,
        all_reduce=_all_reduce,
        all_gather_into_tensor=lambda *a, **k: pytest.fail(
            "Gloo watermark gather must use dist.all_gather over 1D CPU tensors"
        ),
        all_gather_object=lambda *a, **k: pytest.fail("unexpected all_gather_object"),
    )

    monkeypatch.setattr(NS.kv_cap, "dist", fake_dist)

    import contextlib

    gpu_mgr = SimpleNamespace(
        is_initialized=True,
        capacity_snapshot=contextlib.nullcontext,
        get_stats=lambda: SimpleNamespace(num_total_pages=100, num_free_pages=60),
    )
    host_view = SimpleNamespace(
        get_stats=lambda: SimpleNamespace(num_total_pages=500, num_free_pages=200)
    )
    ctx = SimpleNamespace(
        facts=SimpleNamespace(
            rank=0,
            local_rank=0,
            world_size=2,
            attn_tp_size=2,
            device=SimpleNamespace(type="cuda"),
            rank_ctx=SimpleNamespace(node_id=0),
        ),
        gpu_kv=gpu_mgr,
        host_view=host_view,
        core_engine=None,
    )

    engine = KVCapacityEngine(KVCapacityState())
    snap = engine._snapshot_decode_capacity(ctx)
    assert snap.total_pages == 100
    assert snap.free_pages == (60,)

    ok = engine._collective_host_kv_growth_capacity_ok(ctx, [(1, 10)], host_view)
    assert ok is True

    wait_out = engine._wait_pending_kv_append_tasks(
        ctx,
        async_dma=DecodeRoundAsyncChannel(),
        sync_distributed_errors=True,
    )
    assert wait_out.num_tasks == 0

    triggered = engine._check_host_kv_watermark_trigger(
        rank=0,
        local_rank=0,
        world_size=2,
        enable_decode_preemption=True,
        enable_host_kv_eviction=False,
        host_kv_watermark=70,
        pool=SimpleNamespace(
            has_queueing=lambda: True,
            has_evicted=lambda: False,
            get_sequences_by_status=lambda s: ["q1"],
        ),
        _get_host_kv_utilization=lambda: {
            "node_id": 0,
            "num_used_pages": 20,
            "num_total_pages": 100,
            "num_free_pages": 80,
            "free_percent": 80,
        },
        _credit_reclaimable_prefix_pages=lambda s: s,
    )
    assert triggered is True
    assert [op for op, _ in gloo_ops] == [
        "all_gather",
        "all_gather",
        "all_reduce",
        "all_reduce",
        "all_gather",
    ]


# ---------------------------------------------------------------------------
# 4. Secondary non-b cleanups
# ---------------------------------------------------------------------------


def test_assert_private_writable_page_keys_exact_invariant():
    engine = KVCapacityEngine()
    mapped = {999}
    pool_mgr = SimpleNamespace(is_shared_page_key_mapped=lambda k: k in mapped)

    def _ctx(contexts):
        return SimpleNamespace(
            sched=SimpleNamespace(
                pool=SimpleNamespace(
                    get_sequence_by_global_idx=lambda sid: SimpleNamespace(
                        current_context_length=contexts[sid]
                    )
                )
            )
        )

    # Valid: shared prefix [1, 2, 3], distinct private tails [10, 11] and [20, 21].
    engine._assert_private_writable_page_keys(
        _ctx({1: 192, 2: 192}),
        "primary",
        pool_mgr,
        [1, 2],
        [[1, 2, 3, 10, 11], [1, 2, 3, 20, 21]],
        64,
    )

    # Fail 1: writable tail key duplicated across two sequences.
    with pytest.raises(RuntimeError, match="share writable logical page"):
        engine._assert_private_writable_page_keys(
            _ctx({1: 128, 2: 128}),
            "primary",
            pool_mgr,
            [1, 2],
            [[1, 2, 10], [1, 2, 10]],
            64,
        )

    # Fail 2: writable tail key collides with another sequence's prefix key.
    with pytest.raises(RuntimeError, match="share writable logical page"):
        engine._assert_private_writable_page_keys(
            _ctx({1: 192, 2: 64}),
            "primary",
            pool_mgr,
            [1, 2],
            [[1, 2, 3, 10], [1, 2, 20]],
            64,
        )

    # Fail 3: writable tail key already mapped in pool_manager.
    with pytest.raises(RuntimeError, match="share writable logical page"):
        engine._assert_private_writable_page_keys(
            _ctx({1: 128}),
            "primary",
            pool_mgr,
            [1],
            [[1, 2, 999]],
            64,
        )


def test_dual_kv_rebuild_page_table_mirrored_fast_path_and_keyed_full_path():
    primary = _make_kv_manager()
    aux = _make_kv_manager()
    dual = DualKVCacheCoordinator(primary, aux)

    # Unkeyed allocation: physical page ids are provably mirrored.
    dual.allocate_pages_for_sequences([1, 2], [128, 192])
    assert dual._page_ids_must_mirror() is True

    with patch.object(
        aux._gpu_page_table_manager,
        "_acquire_cpu_staging",
        side_effect=AssertionError(
            "mirrored rebuild_page_table must skip second auxiliary cpu_table build"
        ),
    ):
        table = dual.rebuild_page_table([1, 2])

    assert torch.equal(aux._gpu_page_table_manager.gpu_table, table)
    assert torch.equal(
        aux._gpu_page_table_manager.get_cuda_graph_table()[:2, :4],
        primary._gpu_page_table_manager.get_cuda_graph_table()[:2, :4],
    )
    assert aux._gpu_page_table_manager.slot_to_seq_id == [1, 2]

    # Keyed allocation: page ids can diverge -> full auxiliary rebuild runs.
    dual.reset_allocations()
    dual.allocate_pages_for_sequences_with_page_keys(
        [10, 20],
        [128, 128],
        DualPoolPageKeys.from_rows(
            primary=[[1, 2], [1, 3]],
            auxiliary=[[9, 8], [9, 7]],
        ),
    )
    assert dual._page_ids_must_mirror() is False
    dual.rebuild_page_table([10, 20])
    assert aux._gpu_page_table_manager.slot_to_seq_id == [10, 20]
    assert (
        aux._gpu_page_table_manager.gpu_table.shape
        == primary._gpu_page_table_manager.gpu_table.shape
    )


def test_batched_extend_pages_for_sequences_single_invalidation_and_rollback():
    primary = _make_kv_manager(num_pages=32)
    aux = _make_kv_manager(num_pages=32)
    dual = DualKVCacheCoordinator(primary, aux)
    dual.allocate_pages_for_sequences([1, 2, 3], [64, 64, 64])

    v_before = primary._pages_version
    added = dual.extend_pages_for_sequences([1, 2, 3], [192, 128, 256])
    assert added == [2, 1, 3]
    # Single invalidation across the whole batch (not 3x).
    assert primary._pages_version == v_before + 1
    assert primary._sequences[1].pages.numel() == 3
    assert primary._sequences[2].pages.numel() == 2
    assert primary._sequences[3].pages.numel() == 4
    assert torch.equal(primary._sequences[3].pages, aux._sequences[3].pages)


def test_decoupled_gpu_decode_removed_redundant_post_boundary_slot_rebuild():
    src = (REPO_ROOT / "batchgen" / "worker" / "decode_engine.py").read_text(
        encoding="utf-8"
    )
    assert "post_boundary_slot_order" not in src


def test_async_kv_tasks_expose_result_matching_native_kv_async_task():
    class _StubNativeTask:
        def __init__(self, *, err=None):
            self.waited = False
            self.err = err

        def done(self):
            return True

        def wait(self):
            self.waited = True
            if self.err is not None:
                raise self.err

    noop = NoOpAsyncKVTask()
    assert noop.done() is True
    assert noop.result() is None

    primary = _StubNativeTask()
    aux = _StubNativeTask()
    dual = DualAsyncKVTask(primary, aux)
    assert dual.done() is True
    assert dual.result() is None
    assert primary.waited and aux.waited

    failing_aux = _StubNativeTask(err=RuntimeError("aux dma boom"))
    dual_fail = DualAsyncKVTask(_StubNativeTask(), failing_aux)
    with pytest.raises(RuntimeError, match="aux dma boom"):
        dual_fail.result()

    timing = FastBoundaryTimingStats()
    deferred = DeferredAsyncLoad(
        kv=SimpleNamespace(_begin_async_kda_restore=lambda ctx, gids: (None, None)),
        ctx=SimpleNamespace(),
        worker_view=None,
        new_load_global=[],
        mode="single_flat",
        payload={"active_page_counts": torch.zeros(1, dtype=torch.int64)},
        timing=timing,
    )
    with patch.dict(
        sys.modules,
        {"batchgen.kv_cache.dual_host_kv_coordinator": NS.dual_host},
    ):
        assert deferred.result() is None
    assert deferred.done() is True


def test_dual_kv_copy_counts_clamp_never_exceeds_populated_or_skip_adjusted_total():
    # Reproduces Bug #9: mandatory=11 (with crossing reserve) > populated=10,
    # and skip_offsets=[1] with populated=10 -> emitted total=9.
    copy_counts = torch.tensor([11, 11], dtype=torch.int32)
    primary_page_counts = torch.tensor([10, 9], dtype=torch.int32)
    primary_host_page_offsets = torch.tensor([0, 1], dtype=torch.int64)
    p_cap = torch.clamp(
        copy_counts - primary_host_page_offsets.to(copy_counts.dtype), min=0
    )
    clamped = torch.minimum(
        primary_page_counts, p_cap.to(primary_page_counts.dtype)
    )
    assert clamped.tolist() == [10, 9]
    src = (
        REPO_ROOT / "batchgen" / "worker" / "admission" / "boundary_executor.py"
    ).read_text(encoding="utf-8")
    assert "torch.minimum(\n" in src
    assert "pointers.primary_page_counts = copy_counts" not in src
