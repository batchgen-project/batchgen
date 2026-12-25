"""D5 ("engine builds, worker binds") battery for the worker lifecycle seam.

Bucket A: the engine owns the watchdog handles and the startup-phase
reporter. Since the Wave 2 convergence the worker binds ONE engine in
``__init__`` and keeps only thin same-name forwarders (the property bridges
and the lazy engine build are deleted). The seam tests compile those
forwarders from the worker's own source (the worker module cannot be
imported on a CPU-only machine) and drive them against the real engine, in
the states the design names: engine defaults, direct assignment on the
engine, and installation through the engine's own setter.

Bucket B/C: the plain functions are driven from their declared inputs, with
no stand-in worker.
"""

import ast
import logging
import math
import pathlib
from types import SimpleNamespace

import pytest
import torch

from batchgen.worker import worker_lifecycle_engine
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.rank_context import RankContext
from batchgen.worker.startup_phases import (
    NULL_STARTUP_PHASE_REPORTER,
    STARTUP_PHASES,
)
from batchgen.worker.worker_lifecycle_engine import (
    WorkerLifecycleEngine,
    build_rank_context,
    release_decode_graph_state,
    unregister_fp8_weights,
    verify_manager_phase_contract,
)

ROOT = pathlib.Path(__file__).resolve().parents[2]
WORKER_SRC = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
ENGINE_SRC = ROOT / "batchgen" / "worker" / "worker_lifecycle_engine.py"


def _load_worker_methods(names, namespace):
    """Compile kept core/pinned methods from ``BatchGenWorker`` without GPU imports."""
    tree = ast.parse(WORKER_SRC.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    wanted = set(names)
    selected = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(selected) == len(wanted), wanted - {n.name for n in selected}
    scope = {"__name__": __name__, **namespace}
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(WORKER_SRC), "exec"),
        scope,
    )
    return {name: scope[name] for name in names}


@pytest.fixture
def resident_weight_handoff():
    skeleton = {
        "resident.proj": torch.ones(2, dtype=torch.bfloat16),
        "resident.norm": torch.ones(2, dtype=torch.float32),
        "untouched": torch.ones(1),
    }
    views = {
        "proj": torch.arange(4, dtype=torch.bfloat16)[1:3],
        "norm": torch.arange(4, dtype=torch.float32)[1:3],
    }
    modules = {"layer": views}
    reads = []
    handoffs = []

    class Storage:
        def get_tensor(self, module_key):
            reads.append(module_key)
            if module_key not in modules:
                raise RuntimeError("Module key not found in storage.")
            return modules[module_key]

    storage = Storage()

    def observe(stage, entries):
        assert entries is skeleton
        handoffs.append((stage, {key: tensor.data_ptr() for key, tensor in entries.items()}))

    class Family:
        def __init__(self, args):
            assert args.gpu_memory_frac == 0.75
            observe("initializer", args.skeleton_state_dict)

        def Init(self, attached_storage):
            assert attached_storage is storage
            config = SimpleNamespace(Basic_Config=SimpleNamespace(), EP_Config=SimpleNamespace())
            return SimpleNamespace(), config, SimpleNamespace(), SimpleNamespace()

    class DeclaringFamily(Family):
        @staticmethod
        def resident_weight_bindings(entries):
            assert entries is skeleton
            return {"resident.proj": ("layer", "proj"), "resident.norm": ("layer", "norm")}

    def run(family):
        def no_op(*args, **kwargs):
            pass

        def phase_manager(_loaded, _engine, _model, _core, entries, *_ranks):
            observe("phase manager", entries)

        def make_input_arguments(**kwargs):
            observe("initializer inputs", kwargs["skeleton_state_dict"])
            return SimpleNamespace(**kwargs)

        methods = _load_worker_methods(
            ("_initialize_core_components", "_rebind_resident_weights"),
            {
                "logging": logging,
                "torch": torch,
                "math": math,
                "config_torch_module_initializer": no_op,
                "load_model_config": lambda _: SimpleNamespace(),
                "load_model_tokenizer": lambda _: SimpleNamespace(eos_token_id=1),
                "resolve_max_model_len": lambda _, max_length: max_length,
                "reset_query_book": no_op,
                "InputArguments": make_input_arguments,
                "get_model_initializer": lambda _: family,
                "require_layer_truncation_applied": no_op,
                "_WeightPasses": no_op,
                "DualHostKVCoordinator": type("DualHostKVCoordinator", (), {}),
                "require_cuda_graph_flag_supported": no_op,
                "any_cuda_graph_requested": lambda *a, **k: False,
                "get_model_parallel_strategy_manager": lambda _: phase_manager,
                "verify_manager_phase_contract": no_op,
                "verify_manager_model_hooks": no_op,
            },
        )
        worker = SimpleNamespace(
            args=SimpleNamespace(
                device=0, host_kv_cache_size=0, global_host_kv_cache_size_gb=0,
                enable_ep_with_offloading=False, ep_offloading_ratio=0,
                pre_dequantize_weights=False, distributed_weight_config=None,
                decode_eplb_mode="off", decode_eplb_map=None,
                prefill_attention_tp=None, prefill_moe_ep=None, decode_attention_tp=None,
                decode_moe_ep=None, enable_prefix_cache=False, disable_cuda_graphs=True,
            ),
            rank=0, local_rank=0, global_rank=0, world_size=1, device=0,
            model_name="example/model",
            huggingface_ckpt_name="example/model", hf_cache_dir=None, cache_dir=None,
            converted_ckpt_dir=None, max_input_length=8, max_decoding_length=8,
            skeleton_state_dict=skeleton, weights_storage=storage, shm_name="weights", _spec_settings=None,
            tensor_meta_shm_name="metadata", kv_dtype="bfloat16", dist_init_addr=None,
            gpu_arch=None, gpu_memory_frac=0.75, enable_prepack=False,
            _kv_state=KVCapacityState(),
            _graph=SimpleNamespace(adopt_adapter=no_op),
            _traj=SimpleNamespace(bind_parallel_manager=no_op),
            _check_planned_server_layout=no_op, _resolve_server_layout=no_op,
            _verify_manager_phase_contract=no_op, _initialize_trajectory_book=no_op,
        )
        worker._rebind_resident_weights = methods["_rebind_resident_weights"].__get__(worker)
        methods["_initialize_core_components"](worker, 1)

    return SimpleNamespace(
        run=run, family=Family, declaring_family=DeclaringFamily,
        skeleton=skeleton, modules=modules, views=views, reads=reads, handoffs=handoffs,
    )


def test_declared_resident_entries_are_storage_views_at_both_handoffs(resident_weight_handoff):
    seam = resident_weight_handoff
    original = seam.skeleton.copy()

    seam.run(seam.declaring_family)

    expected = {
        "resident.proj": seam.views["proj"].data_ptr(),
        "resident.norm": seam.views["norm"].data_ptr(),
        "untouched": original["untouched"].data_ptr(),
    }
    assert seam.handoffs == [
        ("initializer inputs", expected), ("initializer", expected), ("phase manager", expected),
    ]
    assert seam.reads == ["layer"]
    assert seam.skeleton["resident.proj"] is seam.views["proj"]
    assert seam.skeleton["resident.norm"] is seam.views["norm"]
    assert seam.skeleton["untouched"] is original["untouched"]


def test_family_without_a_declaration_does_not_read_storage_or_change_the_skeleton(resident_weight_handoff):
    seam = resident_weight_handoff
    original = seam.skeleton.copy()

    seam.run(seam.family)

    assert seam.reads == []
    assert len(seam.handoffs) == 3
    assert all(seam.skeleton[key] is tensor for key, tensor in original.items())


@pytest.mark.parametrize(
    ("problem", "error", "key"),
    [
        ("module", RuntimeError, "resident.proj"),
        ("tensor", RuntimeError, "resident.norm"),
        ("shape", ValueError, "resident.norm"),
        ("dtype", ValueError, "resident.norm"),
    ],
)
def test_invalid_resident_binding_names_the_key_before_handoff(resident_weight_handoff, problem, error, key):
    seam = resident_weight_handoff
    original = seam.skeleton.copy()
    if problem == "module":
        seam.modules.clear()
    elif problem == "tensor":
        del seam.views["norm"]
    elif problem == "shape":
        seam.views["norm"] = torch.ones(1, 2, dtype=torch.float32)
    else:
        seam.views["norm"] = torch.ones(2, dtype=torch.bfloat16)

    with pytest.raises(error, match=repr(key)):
        seam.run(seam.declaring_family)

    assert seam.handoffs == []
    assert all(seam.skeleton[key] is tensor for key, tensor in original.items())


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


def _host(engine, *names):
    """A stand-in worker carrying the bound engine and real worker forwarders.

    The Wave 2 convergence deleted the property bridges and the lazy engine
    build: the worker binds ``self._worker_lifecycle_engine`` once in
    ``__init__`` and keeps thin same-name forwarders. Each named forwarder is
    compiled from the worker's real source and bound to the stand-in, so the
    test fails the moment a forwarder stops reaching the owning engine.
    """
    methods = _load_worker_methods(names, {})
    host = SimpleNamespace(_worker_lifecycle_engine=engine)
    for name in names:
        setattr(host, name, methods[name].__get__(host))
    return host


class _Watchdog:
    def __init__(self):
        self.is_active = None
        self.fed = 0
        self.disabled_depth = 0

    def set_active(self, active):
        self.is_active = active
        if active:
            self.feed()

    def feed(self):
        self.fed += 1

    def disable(self):
        from contextlib import contextmanager

        @contextmanager
        def _cm():
            self.disabled_depth += 1
            try:
                yield
            finally:
                self.disabled_depth -= 1

        return _cm()


# --------------------------------------------------------------------------- #
# Bucket A: the engine-owned handles, in their three states
# --------------------------------------------------------------------------- #


def test_without_an_engine_the_bridge_reads_the_historical_defaults():
    # The engine is the single owner now; its defaults ARE the historical
    # worker defaults the deleted bridge used to synthesize.
    engine = WorkerLifecycleEngine()
    assert engine._watchdog is None
    assert engine._decode_watchdog is None
    # The reporter's default on the engine is the null reporter, not None:
    # a worker no server is watching still reports (and validates).
    assert engine._startup_phase_reporter is NULL_STARTUP_PHASE_REPORTER


def test_direct_assignment_lazily_builds_the_engine_and_reads_back():
    # The lazy build is deleted with the bridge: the worker binds one engine
    # in __init__. A fixture's direct store now targets the engine, and keeps
    # the raw read-write semantics the bridge used to preserve.
    engine = WorkerLifecycleEngine()
    sentinel = _Watchdog()
    engine._watchdog = sentinel
    assert engine._watchdog is sentinel

    decode = _Watchdog()
    decode.is_active = True
    engine._decode_watchdog = decode
    # Direct assignment is a plain store: unlike set_decode_watchdog it does
    # NOT change activation (test fixtures rely on the raw semantics).
    assert decode.is_active is True
    assert engine._decode_watchdog is decode

    reporter = object()
    engine.set_startup_phase_reporter(reporter=reporter)
    assert engine._startup_phase_reporter is reporter


def test_the_engine_setter_and_the_bridge_see_one_state():
    # The worker's pinned set_watchdog/set_decode_watchdog forwarders (real
    # source) and the engine see one state: the engine-owned handles.
    engine = WorkerLifecycleEngine()
    host = _host(engine, "set_watchdog", "set_decode_watchdog")
    run = _Watchdog()
    host.set_watchdog(run)
    assert engine._watchdog is run

    decode = _Watchdog()
    decode.is_active = True
    host.set_decode_watchdog(decode)
    # Installed disabled: only decode loops enable it.
    assert decode.is_active is False
    assert engine._decode_watchdog is decode


def test_the_decode_watchdog_counts_only_between_enable_and_disable():
    # The worker's own enable/disable/feed forwarders act on the engine-owned
    # handle; the ops are compiled from the real source.
    engine = WorkerLifecycleEngine()
    host = _host(
        engine,
        "feed_decode_watchdog",
        "enable_decode_watchdog",
        "disable_decode_watchdog",
    )
    # No handle installed: every operation is a no-op.
    engine.feed_watchdog()
    host.feed_decode_watchdog()
    host.enable_decode_watchdog()
    host.disable_decode_watchdog()

    decode = _Watchdog()
    engine.set_decode_watchdog(watchdog=decode)
    assert decode.is_active is False
    host.enable_decode_watchdog()
    assert decode.is_active is True
    assert decode.fed == 1  # enabling resets the timer with one feed
    host.feed_decode_watchdog()
    assert decode.fed == 2
    host.disable_decode_watchdog()
    assert decode.is_active is False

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


def test_worker_lifecycle_engine_watchdog_convenience_methods():
    engine = WorkerLifecycleEngine()
    # Safe no-ops when no watchdogs are installed.
    engine.feed_watchdog()
    engine.feed_decode_watchdog()
    engine.enable_decode_watchdog()
    engine.disable_decode_watchdog()
    with engine.disable_watchdog():
        pass

    decode = _Watchdog()
    engine.set_decode_watchdog(watchdog=decode)
    assert decode.is_active is False
    engine.enable_decode_watchdog()
    assert decode.is_active is True
    assert decode.fed == 1
    engine.feed_decode_watchdog()
    assert decode.fed == 2
    engine.disable_decode_watchdog()
    assert decode.is_active is False

    run = _Watchdog()
    engine.set_watchdog(watchdog=run)
    with engine.disable_watchdog():
        assert run.disabled_depth == 1
    assert run.disabled_depth == 0


def test_unregister_fp8_weights_handles_fused_and_absent_experts():
    cleaned = []
    fused_layer = SimpleNamespace(
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(
            shared_experts=SimpleNamespace(),
            experts=SimpleNamespace(),  # non-subscriptable fused expert holder
            cleanup=lambda: cleaned.append("fused"),
        ),
    )
    absent_layer = SimpleNamespace(
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(
            shared_experts=SimpleNamespace(),
            cleanup=lambda: cleaned.append("absent"),
        ),
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[fused_layer, absent_layer]))
    unregister_fp8_weights(
        model=model,
        loaded_model_config=SimpleNamespace(first_k_dense_replace=0, quantization="fp8"),
        model_config=SimpleNamespace(num_local_experts=8),
    )
    assert cleaned == ["fused", "absent"]


def test_unregister_fp8_weights_handles_module_dict_experts():
    import torch.nn as nn

    class _TrackedExpert(nn.Module):
        def __init__(self):
            super().__init__()
            self.unregistered = 0

        def _unregister_fp8_weights(self):
            self.unregistered += 1

    e0, e1 = _TrackedExpert(), _TrackedExpert()
    empty_dict_layer = SimpleNamespace(
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(
            shared_experts=SimpleNamespace(),
            experts=nn.ModuleDict(),
        ),
    )
    keyed_dict_layer = SimpleNamespace(
        self_attn=SimpleNamespace(),
        mlp=SimpleNamespace(
            shared_experts=SimpleNamespace(),
            experts=nn.ModuleDict({"0": e0, "1": e1}),
        ),
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[empty_dict_layer, keyed_dict_layer]))
    unregister_fp8_weights(
        model=model,
        loaded_model_config=SimpleNamespace(first_k_dense_replace=0, quantization="fp8"),
        model_config=SimpleNamespace(num_local_experts=8),
    )
    assert (e0.unregistered, e1.unregistered) == (1, 1)


def test_release_decode_graph_state_resets_the_handed_object_including_probe():
    assert not hasattr(worker_lifecycle_engine, "DecodeGraphReleaseOutcome")
    graph = GraphRuntime()
    released = []
    graph.decode_graph_captures = 2
    graph.cuda_graph_manager = object()
    graph.whole_model_segment = object()
    graph.whole_model_graph = True
    graph.whole_model_segment_name = "k25_whole_model"
    graph.criticality_probe = object()
    graph.cuda_graph_adapter = SimpleNamespace(
        release_context=lambda: released.append(True)
    )
    assert release_decode_graph_state(graph=graph) is None
    assert released == [True]
    assert graph.decode_graph_captures == 0
    assert graph.cuda_graph_manager is None
    assert graph.whole_model_segment is None
    assert graph.whole_model_graph is False
    assert graph.whole_model_segment_name is None
    assert graph.criticality_probe is None


def test_release_decode_graph_state_tolerates_a_missing_adapter():
    graph = GraphRuntime()
    graph.criticality_probe = object()
    assert graph.cuda_graph_adapter is None
    assert release_decode_graph_state(graph=graph) is None
    assert graph.criticality_probe is None
    assert graph.decode_graph_captures == 0
