"""Slice 2a: the decode JIT prewarm runs at the startup graph capture and the
late-compile guard arms at readiness.

Covers, through the real sources (ast-lifted, never re-implemented):

- ``_capture_startup_decode_graphs`` runs ``_prewarm_decode_jit`` BEFORE
  ``_warmup_cuda_graphs`` (the KV pool is sized and the decode instance live,
  so geometry-keyed kernels compile before readiness);
- ``_prewarm_decode_jit``: manager without the hook is a no-op; the hook gets
  the worker's GPU KV manager, plus the graph bucket ladder exactly when the
  deployment requests whole-model decode graphs; a prewarm failure propagates;
- ``arm_late_compile_guard_at_readiness`` delegates to the manager hook and is
  a no-op without one;
- the main loop arms the guard before signalling readiness;
- GLM-5 PSM: ``prewarm_decode_graphs`` adopts the handed-down bucket ladder
  (nothing else sets it) and ``arm_late_compile_guard`` arms via
  ``triton_prewarm.arm_at_readiness`` only when CUDA is up.
"""

import ast
import functools
import pathlib
from types import SimpleNamespace

import pytest

from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen_kernels import post_readiness
from tests.worker.worker_fakes import make_graph_state

REPO = pathlib.Path(__file__).resolve().parents[2]
WORKER = REPO / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
GLM5_PSM = REPO / "batchgen" / "models" / "glm" / "glm5" / "Parallel_Strategy_Manager.py"
MAIN_LOOP = REPO / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"


def load_class_methods(path, class_name, names, namespace):
    """Lift methods out of a class body in ``path``, compiled from the real
    source (for modules that cannot import on a CPU-only machine, and for the
    worker's own kept orchestrator methods)."""
    wanted = set(names)
    tree = ast.parse(path.read_text(), filename=str(path))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in wanted:
                    module = ast.Module(body=[item], type_ignores=[])
                    code = compile(module, filename=str(path), mode="exec")
                    scope = dict(namespace)
                    exec(code, scope)
                    out[item.name] = scope[item.name]
    missing = wanted - out.keys()
    assert not missing, f"methods not found in {class_name}: {missing}"
    return out


# ---------------------------------------------------------------------------
# Worker seam (the startup orchestrator methods kept on BatchGenWorker)
# ---------------------------------------------------------------------------


def _worker_methods():
    """Lift the kept startup orchestrator methods from the real worker source.

    Load the worker bindings to exercise the real GraphRuntime on CPU.
    """
    return load_class_methods(
        WORKER, "BatchGenWorker",
        ["_capture_startup_decode_graphs", "_prewarm_startup_decode_jit",
         "_prewarm_decode_jit", "arm_late_compile_guard_at_readiness"],
        {"functools": functools, "post_readiness": post_readiness},
    )


def _capture_worker(methods, events, manager):
    worker = SimpleNamespace(
        rank=0,
        core_engine=None,
        parallel_manager=manager,
        # Real single-writer state owners: the capture reads the graph
        # counter/state and the prewarm pins the decode width through them.
        _graph=make_graph_state(),
        _decode_state=DecodeRuntimeState(),
        _decode_phase_context=lambda: "decode-ctx",
        _rank_sync_engine=SimpleNamespace(
            sync_decode_moe_rank_counts=lambda *a, **k: events.append("sync")),
        _bind_decode_graph_config_metadata=(
            lambda _: events.append("bind")),
        _kv_capacity_engine=SimpleNamespace(
            _get_cuda_graph_gpu_manager=lambda core_engine=None: "gpu-manager"),
        _whole_model_decode_graphs_requested=lambda: True,
        _decode_graph_bucket_sizes=lambda: [1, 2, 4],
    )

    def warmed():
        events.append("capture")
        worker._graph.decode_graph_captures += 1
        worker._graph.cuda_graph_manager = "captured-graphs"

    worker._warmup_cuda_graphs = warmed
    worker._prewarm_decode_jit = (
        lambda: methods["_prewarm_decode_jit"](worker))
    worker._prewarm_startup_decode_jit = (
        lambda: methods["_prewarm_startup_decode_jit"](worker))
    return worker


def test_startup_capture_prewarms_before_graph_capture():
    events = []
    methods = _worker_methods()
    manager = SimpleNamespace(
        prewarm_decode_graphs=lambda gpu, decode_buckets: events.append(
            ("prewarm", gpu, decode_buckets)),
    )
    worker = _capture_worker(methods, events, manager)
    methods["_capture_startup_decode_graphs"](worker)
    assert events == [
        "sync", "bind", ("prewarm", "gpu-manager", [1, 2, 4]), "capture",
    ]


def test_startup_capture_without_manager_hook_still_captures():
    events = []
    methods = _worker_methods()
    worker = _capture_worker(methods, events, SimpleNamespace())
    methods["_capture_startup_decode_graphs"](worker)
    assert events == ["sync", "bind", "capture"]


def test_startup_prewarm_failure_fails_startup():
    events = []
    methods = _worker_methods()

    def boom(gpu, decode_buckets):
        raise RuntimeError("geometry prewarm failed")

    worker = _capture_worker(
        methods, events, SimpleNamespace(prewarm_decode_graphs=boom))
    with pytest.raises(RuntimeError, match="geometry prewarm failed"):
        methods["_capture_startup_decode_graphs"](worker)
    assert "capture" not in events


def test_prewarm_jit_passes_buckets_only_for_whole_model_graphs():
    methods = _worker_methods()
    calls = []
    worker = SimpleNamespace(
        _graph=make_graph_state(),
        core_engine=None,
        parallel_manager=SimpleNamespace(
            prewarm_decode_graphs=lambda gpu, decode_buckets: calls.append(
                (gpu, decode_buckets))),
        _kv_capacity_engine=SimpleNamespace(
            _get_cuda_graph_gpu_manager=lambda core_engine=None: "gpu-manager"),
        _whole_model_decode_graphs_requested=lambda: False,
        _decode_graph_bucket_sizes=lambda: [1, 2],
    )
    methods["_prewarm_decode_jit"](worker)
    assert calls == [("gpu-manager", None)]


def test_arm_at_readiness_delegates_to_manager_hook():
    methods = _worker_methods()
    events = []
    post_readiness._reset_for_tests()
    try:
        worker = SimpleNamespace(rank=2, parallel_manager=SimpleNamespace(
            arm_late_compile_guard=lambda: events.append("armed")))
        methods["arm_late_compile_guard_at_readiness"](worker)
        assert events == ["armed"]
        # Every model arms the post-readiness event record, hook or not.
        assert post_readiness.armed()

        post_readiness._reset_for_tests()
        bare = SimpleNamespace(rank=0, parallel_manager=SimpleNamespace())
        methods["arm_late_compile_guard_at_readiness"](bare)  # no manager hook
        assert post_readiness.armed()
    finally:
        post_readiness._reset_for_tests()


# ---------------------------------------------------------------------------
# Main loop ordering
# ---------------------------------------------------------------------------


def test_main_loop_arms_guard_before_ready_signal():
    """The guard must arm after the global barrier and before the ready
    signal; later and a compile in the gap is invisible, earlier and the
    barrier wait is reported as late."""
    source = MAIN_LOOP.read_text()
    arm = source.index("worker.arm_late_compile_guard_at_readiness()")
    ready = source.index("_signal_local_worker_manager_ready(", source.index(
        "def "))  # first call site inside the function body
    barrier = source.index("dist.barrier()")
    assert barrier < arm < ready


# ---------------------------------------------------------------------------
# GLM-5 PSM seam (module cannot import on CPU: triton)
# ---------------------------------------------------------------------------

PHASE_GEOMETRY = "geometry"


def _glm5_methods(cuda_available, arm_calls):
    fake_torch = SimpleNamespace(cuda=SimpleNamespace(
        is_available=lambda: cuda_available))

    class FakeTritonPrewarm(SimpleNamespace):
        pass

    return load_class_methods(
        GLM5_PSM, "GLM5ParallelStrategyManager",
        ["prewarm_decode_graphs", "arm_late_compile_guard"],
        {
            "torch": fake_torch,
            "PHASE_GEOMETRY": PHASE_GEOMETRY,
            "triton_prewarm": FakeTritonPrewarm(
                arm_at_readiness=lambda rank: arm_calls.append(rank)),
        },
    )


def test_glm5_prewarm_adopts_the_handed_down_bucket_ladder():
    runs = []
    methods = _glm5_methods(cuda_available=True, arm_calls=[])
    psm = SimpleNamespace(
        decode_graph_buckets=None,
        engine_config=SimpleNamespace(
            Basic_Config=SimpleNamespace(enable_cuda_graphs=True)),
        global_rank=0,
        _prewarm_triton_kernels=lambda phase, gpu_manager=None: runs.append(
            (phase, gpu_manager)) or 0.0,
    )
    methods["prewarm_decode_graphs"](psm, "gpu-manager", decode_buckets=(1, 2, 8))
    assert psm.decode_graph_buckets == [1, 2, 8]
    assert runs == [(PHASE_GEOMETRY, "gpu-manager")]

    # CUDA prewarm requires the KV manager before accepting a new ladder.
    with pytest.raises(RuntimeError, match="requires a bound GPU KV manager"):
        methods["prewarm_decode_graphs"](psm, None, decode_buckets=(4,))
    assert psm.decode_graph_buckets == [1, 2, 8]
    assert runs == [(PHASE_GEOMETRY, "gpu-manager")]

    # No ladder handed down (eager deployment): ladder stays, phase runs.
    methods["prewarm_decode_graphs"](psm, "gpu-manager")
    assert psm.decode_graph_buckets == [1, 2, 8]
    assert len(runs) == 2


def test_glm5_arm_late_compile_guard_requires_cuda():
    arm_calls = []
    methods = _glm5_methods(cuda_available=False, arm_calls=arm_calls)
    methods["arm_late_compile_guard"](SimpleNamespace(global_rank=3))
    assert arm_calls == []


def test_glm5_arm_late_compile_guard_arms_with_rank(monkeypatch):
    arm_calls = []
    methods = _glm5_methods(cuda_available=True, arm_calls=arm_calls)
    import sys
    import types

    pkg = "batchgen.models.glm.glm5"
    fake = types.ModuleType(pkg + ".triton_prewarm")
    fake.arm_at_readiness = lambda rank: arm_calls.append(rank)
    monkeypatch.setitem(sys.modules, pkg + ".triton_prewarm", fake)
    # The method does ``from .triton_prewarm import arm_at_readiness`` with
    # the PSM module's package; the lifted function resolves the relative
    # import against this namespace.
    methods = load_class_methods(
        GLM5_PSM, "GLM5ParallelStrategyManager", ["arm_late_compile_guard"],
        {
            "torch": SimpleNamespace(cuda=SimpleNamespace(
                is_available=lambda: True)),
            "__package__": pkg,
            "__name__": pkg + ".Parallel_Strategy_Manager",
        },
    )
    methods["arm_late_compile_guard"](SimpleNamespace(global_rank=5))
    assert arm_calls == [5]
