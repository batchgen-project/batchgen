"""Regression tests for multi-node process-group teardown order, pre-readiness
prefix-pool budget measurement, K12 prefix_cache_debug_stats surfacing, and
HY4 decode-graph communicator release.
"""
from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

from batchgen.contracts import server_debug_state as ds
from batchgen.config.model_registry import DEBUG_KEY_REGISTRY

ROOT = Path(__file__).resolve().parents[2]


def _load_top_level_func(rel_path: str, func_name: str, namespace: dict):
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ROOT / rel_path))
    fn = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == func_name
    )
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(ROOT / rel_path), "exec"), namespace)
    return namespace[func_name]


def _load_class_method(rel_path: str, class_name: str, method_name: str, namespace: dict):
    src = (ROOT / rel_path).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ROOT / rel_path))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    fn = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    mod = ast.Module(body=[fn], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(ROOT / rel_path), "exec"), namespace)
    return namespace[method_name]


def test_destroy_process_groups_uses_reverse_numeric_order_before_world(monkeypatch):
    """2D meshes with >= 10 subgroups must not sort pg names lexicographically.

    PyTorch's default destroy_process_group(None) sorts strings ("2" > "11" > "1"),
    which deadlocks node 0 (TP group "1") against nodes 1..3 (TP groups "2".."4")
    when DP groups have names "10".."20". Numeric descending order guarantees every
    rank destroys DP groups before TP groups, then WORLD last.
    """
    world = object()
    tp1 = object()
    tp2 = object()
    dp5 = object()
    dp11 = object()
    dp12 = object()

    fake_world = types.SimpleNamespace(
        pg_names={
            world: "0",
            tp1: "1",
            tp2: "2",
            dp5: "5",
            dp11: "11",
            dp12: "12",
        }
    )
    fake_group_member = types.SimpleNamespace(WORLD=world)
    fake_c10d = types.SimpleNamespace(GroupMember=fake_group_member, _world=fake_world)

    destroyed = []
    fake_dist = types.SimpleNamespace(
        destroy_process_group=lambda group=None: destroyed.append(group)
    )

    monkeypatch.setitem(sys.modules, "torch.distributed.distributed_c10d", fake_c10d)
    fn = _load_top_level_func(
        "batchgen/worker/engine/server_worker_main_loop.py",
        "_destroy_process_groups_in_creation_order",
        {"dist": fake_dist, "sys": sys},
    )
    fn()

    assert destroyed == [dp12, dp11, dp5, tp2, tp1, None]

    # Signal-invoked helper must perform zero runtime imports (no import-lock deadlock).
    tree = ast.parse((ROOT / "batchgen/worker/engine/server_worker_main_loop.py").read_text(encoding="utf-8"))
    func_node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_destroy_process_groups_in_creation_order"
    )
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(func_node))


def test_prefix_cache_debug_stats_is_declared_k12_rewarm_key():
    key = DEBUG_KEY_REGISTRY.check_name("prefix_cache_debug_stats")
    assert key.owner == "core"
    assert key.phase == "both"
    assert key.tier == ds.TIER_REWARM

    state = DEBUG_KEY_REGISTRY.empty.changed(set={"prefix_cache_debug_stats": True})
    assert bool(state) is True
    assert state.get("prefix_cache_debug_stats") is True
    assert "prefix_cache_debug_stats=True" in ds.format_log_line(state, node=0)

    http_src = (ROOT / "batchgen/server/http_server.py").read_text(encoding="utf-8")
    assert '"prefix_cache_debug_stats": True' in http_src
    assert "server_args.prefix_cache_debug_stats" in http_src


def test_prepare_deployment_measures_prefix_kv_budget_when_prefix_cache_enabled():
    """Cold-start prepare_deployment must seed _prefill_pool_page_budget before readiness."""
    calls = []

    class _DummyCtx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_ns = {
        "logging": types.SimpleNamespace(info=lambda *a, **kw: None),
        "_startup_transient": types.SimpleNamespace(
            SEAM_DEPLOYMENT_PREPARE="deployment_prepare"
        ),
    }
    prepare_deployment = _load_class_method(
        "batchgen/worker/engine/batchgen_worker.py",
        "BatchGenWorker",
        "prepare_deployment",
        fake_ns,
    )

    comm = object()
    worker = types.SimpleNamespace(
        rank=0,
        world_size=1,
        local_rank=0,
        torch_device="cpu",
        enable_prefix_cache=True,
        model_context_length=73728,
        # Wave 2: startup phases and core-init state live on the lifecycle
        # engine; the communicator lives on the rank-sync engine.
        _worker_lifecycle_engine=types.SimpleNamespace(
            core_initialized=True,
            _startup_phase=lambda name: _DummyCtx(),
        ),
        _rank_sync_engine=types.SimpleNamespace(
            comm=comm,
            ensure_pynccl_communicator=lambda **kw: calls.append(("pynccl",)),
        ),
        _adopt_debug_state=lambda phase: None,
        _debug_state_values={},
        _prefill_state=types.SimpleNamespace(record_wave=lambda **kwargs: None),
        _phase_runtime=types.SimpleNamespace(
            update_phase_state=lambda **kwargs: None,
            server_layout=types.SimpleNamespace(prefill=types.SimpleNamespace(
                attention=types.SimpleNamespace(group_size=2),
            )),
        ),
        _persistent_phase_enabled=lambda: False,
        _desired_phase_key=lambda phase, wave_uuids=(): ("prefill", "resident_ep"),
        _load_decode_model=lambda comm=None: calls.append(("load_decode", comm)),
        _init_gpu_kv_with_actual_size=lambda: calls.append(("init_gpu_kv",)),
        _startup_decode_graph_capture=lambda key: ("capture", key),
        _probe_startup_transient=lambda **kw: calls.append(("probe",)),
        _transition_phase=lambda key: calls.append(("transition", key)),
        set_phase=lambda phase: calls.append(("set_phase", phase)),
        _install_prefill_weight_copy_pipeline=lambda flag: calls.append(("pipeline", flag)),
        _prefill_engine=types.SimpleNamespace(
            _measure_prefill_prefix_kv_budget=lambda *, attn_group_size: calls.append(
                ("measure_budget", attn_group_size)
            ),
        ),
    )

    prepare_deployment(worker)
    assert ("measure_budget", 2) in calls
    assert calls.index(("pipeline", False)) < calls.index(("measure_budget", 2))
    assert calls.index(("pynccl",)) < calls.index(("load_decode", comm))

    # Disabled prefix cache skips measurement cleanly.
    calls.clear()
    worker.enable_prefix_cache = False
    prepare_deployment(worker)
    assert not any(call[0] == "measure_budget" for call in calls)


def test_hy4_decode_graph_release_destroys_pynccl_communicators():
    destroyed = []

    class _FakeComm:
        def __init__(self, label):
            self._label = label

        def destroy(self):
            destroyed.append(self._label)

    fake_ns = {
        "logger": types.SimpleNamespace(warning=lambda *a, **kw: None),
    }
    release = _load_class_method(
        "batchgen/models/hy/hy_v4/decode_cuda_graph.py",
        "HyV4DecodeStepGraph",
        "release",
        fake_ns,
    )
    graph = types.SimpleNamespace(
        device=types.SimpleNamespace(type="cpu"),
        _graph_manager=None,
        bucketing=types.SimpleNamespace(bucket_sizes=[]),
        _statics={},
        _row_maps={},
        _primary_k_caches={},
        _aux_k_caches={},
        _kv_key_buffer=None,
        _index_key_buffer=None,
        _index_scale_buffer=None,
        _ladder_captured=True,
        _kv_signature=(1,),
        _step_active=True,
        _dp_comm=_FakeComm("dp"),
        _tp_comm=_FakeComm("tp"),
    )

    release(graph)
    assert destroyed == ["dp", "tp"]
    assert graph._dp_comm is None
    assert graph._tp_comm is None
