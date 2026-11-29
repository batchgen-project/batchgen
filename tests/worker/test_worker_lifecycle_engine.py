"""D5 ("engine builds, worker binds") battery for the worker lifecycle seam.

Bucket A: the engine owns the watchdog handles and the startup-phase
reporter; the worker bridges the three historical attribute spellings
through properties. The bridge tests compile the property definitions from
the worker's own source (the worker module cannot be imported on a CPU-only
machine) and drive them against the real engine, in the three states the
design names: no engine yet, direct assignment, and installation through
the engine's own setter.

Bucket B/C: the plain functions are driven from their declared inputs, with
no stand-in worker.
"""

import ast
import pathlib
from types import SimpleNamespace

import pytest

from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.rank_context import RankContext
from batchgen.worker.startup_phases import (
    NULL_STARTUP_PHASE_REPORTER,
    STARTUP_PHASES,
)
from batchgen.worker.worker_lifecycle_engine import (
    DecodeGraphReleaseOutcome,
    WorkerLifecycleEngine,
    build_rank_context,
    release_decode_graph_state,
    unregister_fp8_weights,
    verify_manager_phase_contract,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SRC = ROOT / "batchgen" / "batchgen_worker.py"
ENGINE_SRC = ROOT / "batchgen" / "worker" / "worker_lifecycle_engine.py"

BRIDGED = ("_watchdog", "_decode_watchdog", "_startup_phase_reporter")


def test_engine_file_never_names_self_or_worker():
    """D5 permanence: no worker parameter and no ``self = worker`` rebinding.

    The boundary checker's census counts worker attributes only under the
    rebinding convention, so the moment either spelling comes back the census
    rises repo-wide; this local guard fails the suite in the same commit.
    ``self`` itself stays legal — it is the engine instance.
    """
    tree = ast.parse(ENGINE_SRC.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg != "worker", ast.dump(node)
        if isinstance(node, ast.Name):
            assert node.id != "worker", node.lineno
        if isinstance(node, ast.Assign):
            for target in node.targets:
                assert not (
                    isinstance(target, ast.Name) and target.id == "self"
                ), f"self rebinding at line {node.lineno}"


def _host_class(extra=()):
    """The worker's three property bridges, compiled from its real source.

    ``extra`` names further worker methods to carry over verbatim (the
    decode-watchdog ops, which act on the handle through the bridge).
    """
    tree = ast.parse(WORKER_SRC.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    defs = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and (node.name in BRIDGED or node.name in extra)
    ]
    # One getter and one setter per bridged attribute, plus the extras.
    assert len(defs) == 2 * len(BRIDGED) + len(extra), [d.name for d in defs]
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="Host", bases=[], keywords=[], body=defs, decorator_list=[]
            )
        ],
        type_ignores=[],
    )
    namespace = {"NULL_STARTUP_PHASE_REPORTER": NULL_STARTUP_PHASE_REPORTER}
    exec(compile(ast.fix_missing_locations(module), str(WORKER_SRC), "exec"), namespace)
    return namespace["Host"]


class _Watchdog:
    def __init__(self):
        self._active = None
        self.fed = 0

    def feed(self):
        self.fed += 1


# --------------------------------------------------------------------------- #
# Bucket A: the property bridge, in its three states
# --------------------------------------------------------------------------- #


def test_without_an_engine_the_bridge_reads_the_historical_defaults():
    host = _host_class()()
    assert host._watchdog is None
    assert host._decode_watchdog is None
    # The reporter's historical default was a class-level null reporter, not
    # None: a worker no server is watching still reports (and validates).
    assert host._startup_phase_reporter is NULL_STARTUP_PHASE_REPORTER


def test_direct_assignment_lazily_builds_the_engine_and_reads_back():
    host = _host_class()()
    sentinel = _Watchdog()
    host._watchdog = sentinel
    engine = host._worker_lifecycle_engine
    assert isinstance(engine, WorkerLifecycleEngine)
    assert engine._watchdog is sentinel
    assert host._watchdog is sentinel

    decode = _Watchdog()
    decode._active = True
    host._decode_watchdog = decode
    # Direct assignment is a plain store: unlike set_decode_watchdog it does
    # NOT initialize `_active` (test fixtures rely on the raw semantics).
    assert decode._active is True
    assert host._decode_watchdog is decode
    assert host._worker_lifecycle_engine is engine  # one engine, reused

    reporter = object()
    host._startup_phase_reporter = reporter
    assert host._startup_phase_reporter is reporter
    assert engine._startup_phase_reporter is reporter


def test_the_engine_setter_and_the_bridge_see_one_state():
    host = _host_class()()
    host._worker_lifecycle_engine = engine = WorkerLifecycleEngine()
    run = _Watchdog()
    engine.set_watchdog(watchdog=run)
    assert host._watchdog is run

    decode = _Watchdog()
    decode._active = True
    engine.set_decode_watchdog(watchdog=decode)
    # Installed disabled: only decode loops enable it.
    assert decode._active is False
    assert host._decode_watchdog is decode


def test_the_decode_watchdog_counts_only_between_enable_and_disable():
    # The worker's own enable/disable/feed act on the engine-owned handle
    # through the property bridge; the ops are compiled from the real source.
    host = _host_class(extra=(
        "feed_decode_watchdog",
        "enable_decode_watchdog",
        "disable_decode_watchdog",
    ))()
    host._worker_lifecycle_engine = engine = WorkerLifecycleEngine()
    # No handle installed: every operation is a no-op.
    engine.feed_watchdog()
    host.feed_decode_watchdog()
    host.enable_decode_watchdog()
    host.disable_decode_watchdog()

    decode = _Watchdog()
    engine.set_decode_watchdog(watchdog=decode)
    assert decode._active is False
    host.enable_decode_watchdog()
    assert decode._active is True
    assert decode.fed == 1  # enabling resets the timer with one feed
    host.feed_decode_watchdog()
    assert decode.fed == 2
    host.disable_decode_watchdog()
    assert decode._active is False

    run = _Watchdog()
    engine.set_watchdog(watchdog=run)
    engine.feed_watchdog()
    assert run.fed == 1


def test_the_startup_phase_defaults_to_the_validating_null_reporter():
    engine = WorkerLifecycleEngine()
    with engine._startup_phase(name=STARTUP_PHASES[0]):
        pass
    with pytest.raises(ValueError):
        with engine._startup_phase(name="not-a-declared-phase"):
            pass

    entered = []

    class Reporter:
        def phase(self, name):
            entered.append(name)
            return NULL_STARTUP_PHASE_REPORTER.phase(STARTUP_PHASES[0])

    engine.set_startup_phase_reporter(reporter=Reporter())
    with engine._startup_phase(name="model-build"):
        pass
    assert entered == ["model-build"]


# --------------------------------------------------------------------------- #
# Bucket C: the separable pure build and the read-only check
# --------------------------------------------------------------------------- #


def test_build_rank_context_builds_the_same_frozen_identity():
    built = build_rank_context(
        rank=5,
        world_size=16,
        local_rank=5,
        local_world_size=8,
        decode_group_size=4,
    )
    assert built == RankContext(
        rank=5,
        world_size=16,
        local_rank=5,
        local_world_size=8,
        decode_group_size=4,
    )


def test_the_phase_contract_check_keeps_its_raise_semantics():
    class Conforming:
        def phase_enter(self, key, ctx):
            return object(), {}

        def admit(self, key, ctx):
            return None

        def phase_exit(self, key, mode):
            return None

        def holds_instance(self, phase: str) -> bool:
            return False

    verify_manager_phase_contract(parallel_manager=Conforming())

    class Missing:
        pass

    with pytest.raises(RuntimeError, match="phase lifecycle contract failed for Missing"):
        verify_manager_phase_contract(parallel_manager=Missing())


# --------------------------------------------------------------------------- #
# Bucket B: teardown over declared inputs
# --------------------------------------------------------------------------- #


class _Fp8Module:
    def __init__(self):
        self.unregistered = 0

    def _unregister_fp8_weights(self):
        self.unregistered += 1


def _fp8_model(num_layers, first_k_dense_replace, num_local_experts):
    layers = []
    for _ in range(num_layers):
        mlp = SimpleNamespace(
            shared_experts=_Fp8Module(),
            experts=[_Fp8Module() for _ in range(num_local_experts)],
            cleaned=0,
        )
        mlp.cleanup = lambda mlp=mlp: setattr(mlp, "cleaned", mlp.cleaned + 1)
        layers.append(SimpleNamespace(self_attn=_Fp8Module(), mlp=mlp))
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    loaded = SimpleNamespace(first_k_dense_replace=first_k_dense_replace)
    config = SimpleNamespace(num_local_experts=num_local_experts)
    return model, loaded, config


def test_unregister_fp8_weights_skips_models_without_the_marker():
    model = SimpleNamespace(model=SimpleNamespace(layers=[]))
    unregister_fp8_weights(
        model=model,
        loaded_model_config=SimpleNamespace(),  # no first_k_dense_replace
        model_config=SimpleNamespace(num_local_experts=0),
    )


def test_unregister_fp8_weights_skips_moe_layers_without_deepseek_mlp():
    layers = [
        SimpleNamespace(self_attn=_Fp8Module(), block_sparse_moe=object())
        for _ in range(2)
    ]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    unregister_fp8_weights(
        model=model,
        loaded_model_config=SimpleNamespace(first_k_dense_replace=1),
        model_config=SimpleNamespace(num_local_experts=2),
    )
    # Returned before touching any attention module.
    assert all(layer.self_attn.unregistered == 0 for layer in layers)


def test_unregister_fp8_weights_walks_attention_experts_and_cleanup():
    model, loaded, config = _fp8_model(
        num_layers=3, first_k_dense_replace=1, num_local_experts=2
    )
    unregister_fp8_weights(
        model=model, loaded_model_config=loaded, model_config=config
    )
    layers = model.model.layers
    assert [layer.self_attn.unregistered for layer in layers] == [1, 1, 1]
    # Dense layers before first_k_dense_replace keep their MoE untouched.
    assert layers[0].mlp.shared_experts.unregistered == 0
    assert layers[0].mlp.cleaned == 0
    for layer in layers[1:]:
        assert layer.mlp.shared_experts.unregistered == 1
        assert [expert.unregistered for expert in layer.mlp.experts] == [1, 1]
        assert layer.mlp.cleaned == 1


def test_release_decode_graph_state_resets_the_handed_object_and_returns_the_probe():
    graph = GraphRuntime()
    released = []
    graph.decode_graph_captures = 2
    graph.cuda_graph_manager = object()
    graph.whole_model_segment = object()
    graph.whole_model_graph = True
    graph.k25_whole_model_graph = True
    graph.whole_model_segment_name = "k25_whole_model"
    graph.glm5_whole_model_graph_failed_buckets = {64}
    graph.cuda_graph_adapter = SimpleNamespace(
        release_context=lambda: released.append(True)
    )
    outcome = release_decode_graph_state(graph=graph)
    assert outcome == DecodeGraphReleaseOutcome(criticality_probe=None)
    assert released == [True]
    assert graph.decode_graph_captures == 0
    assert graph.cuda_graph_manager is None
    assert graph.whole_model_segment is None
    assert graph.whole_model_graph is False
    assert graph.k25_whole_model_graph is False
    assert graph.whole_model_segment_name is None
    assert graph.glm5_whole_model_graph_failed_buckets == set()


def test_release_decode_graph_state_tolerates_a_missing_adapter():
    graph = GraphRuntime()
    assert graph.cuda_graph_adapter is None
    outcome = release_decode_graph_state(graph=graph)
    assert outcome.criticality_probe is None
    assert graph.decode_graph_captures == 0
