import contextlib
"""Kimi-K3 pre-readiness startup. CPU only: no weights, no GPU, no CUDA.

The HTTP server used to signal worker readiness right after BatchGenWorker(args)
and then do every one-time build — model, resident EP decode shards,
streamed-SP8 buffers, H2D weight schedule — on the first admission. These gates
pin the replacement contract: the workload-independent work happens before the
readiness event, only for the exact Kimi-K3 model id, exactly once, and the
first real prefill inherits it instead of rebuilding it.
"""

import ast
import copy
import functools
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from batchgen.contracts.phase_lifecycle import PhaseKey
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_engine import install_prefill_weight_copy_pipeline
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine

import pytest


ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
# S8: the communicator helpers run in RankSyncEngine (the worker delegates).
RANK_SYNC = ROOT / "batchgen" / "worker" / "rank_sync_engine.py"
PREFILL_ENGINE = ROOT / "batchgen" / "worker" / "prefill_engine.py"
MAIN_LOOP = ROOT / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"
KIMI_LINEAR_SERVING = (
    ROOT
    / "batchgen"
    / "models"
    / "moonshotai"
    / "kimi_linear"
    / "serving_modules.py"
)
KIMI_LINEAR_GRAPH = KIMI_LINEAR_SERVING.with_name("cuda_graph_segments.py")
INITIALIZER = KIMI_LINEAR_SERVING.with_name("kimi_initializer.py")


def _function(path, function_name, class_name=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if class_name is not None:
        body = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == class_name
        ).body
    return next(
        node
        for node in body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    )


def _isolated_method(path, class_name, function_name, globals_=None):
    """Compile ONE method out of its module, with no module-level imports."""
    method = copy.deepcopy(_function(path, function_name, class_name))
    module = ast.Module(
        body=[
            ast.ClassDef(
                name="Isolated",
                bases=[],
                keywords=[],
                body=[method],
                decorator_list=[],
            )
        ],
        type_ignores=[],
    )
    namespace = dict(globals_ or {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return getattr(namespace["Isolated"], function_name)


def _module_constant(path, name):
    tree = ast.parse(path.read_text())
    node = next(
        n
        for n in tree.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)
    )
    return ast.literal_eval(node.value)


def _body_source(function):
    """``function`` unparsed without its docstring."""
    body = copy.deepcopy(function).body
    if (
        isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return ast.unparse(ast.Module(body=body, type_ignores=[]))


def _calls(function):
    """``{called_name: [lineno, ...]}`` for every call in ``function``."""
    found = {}
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute):
            found.setdefault(node.func.attr, []).append(node.lineno)
        elif isinstance(node.func, ast.Name):
            found.setdefault(node.func.id, []).append(node.lineno)
    return found


def _startup_guard():
    """The ``if`` statement that gates the K3 startup call in the main loop."""
    impl = _function(MAIN_LOOP, "_server_worker_main_impl")
    return next(
        node
        for node in ast.walk(impl)
        if isinstance(node, ast.If)
        and "prepare_pre_readiness_startup" in _calls(node)
    )


# --------------------------------------------------------------------------- #
#  (4) ordering: the startup work precedes the barrier and the ready event
# --------------------------------------------------------------------------- #


def test_kimi_k3_startup_runs_before_the_all_worker_barrier_and_ready_signal():
    impl = _function(MAIN_LOOP, "_server_worker_main_impl")
    calls = _calls(impl)

    startup = calls["prepare_pre_readiness_startup"]
    ready = calls["_signal_local_worker_manager_ready"]
    assert len(startup) == 1 and len(ready) == 1

    # The hang watchdog arms at the READINESS boundary, never at spawn: the
    # model/weight build below legitimately exceeds watchdog_timeout with no
    # heartbeats, and startup is supervised by its own guards (the server's
    # startup-phase watchdog, --startup-timeout, the restart coordinator).
    # Behaviour: tests/unit/test_watchdog_readiness_arming.py.
    assert min(calls["set_watchdog"]) > ready[0]

    # ...and the readiness event, plus the all-worker barrier that guards it,
    # must both trail it, so no rank reports ready with the build outstanding.
    barrier_before_ready = max(line for line in calls["barrier"] if line < ready[0])
    assert startup[0] < barrier_before_ready < ready[0]

    # The worker is instantiated before any of this, and nothing responds to
    # requests until the main loop, which starts after the ready signal.
    assert max(calls["BatchGenWorker"]) < startup[0]


def test_kimi_k3_startup_failure_is_not_caught_and_so_blocks_readiness():
    guard = _startup_guard()
    # A try/except around the call would let a half-built worker go on to
    # signal ready. server_worker_main's own handler logs and _exit(1)s.
    assert not any(isinstance(node, ast.Try) for node in ast.walk(guard))


def test_decode_graph_reserves_kda_scratch_before_sequence_admission():
    """The graph scratch consumes one pool item during startup, not decode."""

    class SlotManager:
        def __init__(self, capacity):
            self.free = list(range(capacity))
            self.owners = {}

        def alloc(self, seq_id):
            if seq_id in self.owners:
                return self.owners[seq_id]
            if not self.free:
                raise RuntimeError("Insufficient free KDA state items")
            slot = self.free.pop()
            self.owners[seq_id] = slot
            return slot

    # Four user sequences plus one dedicated graph-scratch item.
    slots = SlotManager(capacity=5)
    wrapper = SimpleNamespace(slot_manager=slots)
    original_model_forward = object()
    original_layer_forward = object()
    inner = SimpleNamespace(
        forward=original_model_forward,
        layers=[SimpleNamespace(forward=original_layer_forward)],
    )
    graph = SimpleNamespace(
        _installed=False,
        _scratch_slot=None,
        _uses_block_residual=False,
        model=SimpleNamespace(model=inner),
        _orig_new_block_residual=None,
        _orig_layer_forwards={},
        _make_layer_forward=lambda layer_idx, orig: ("layer", layer_idx, orig),
        rank=1,
        mode="eager",
        bucketing=SimpleNamespace(bucket_sizes=[1, 2, 4]),
        compare_every=64,
    )
    install = _isolated_method(
        KIMI_LINEAR_GRAPH,
        "KimiLinearDecodeGraph",
        "install",
        {
            "KimiLinearKDAWrapper": wrapper,
            "GRAPH_SCRATCH_SEQ_ID": -1_000_001,
            "logger": SimpleNamespace(info=lambda *args, **kwargs: None),
        },
    ).__get__(graph)

    install()

    # Driver unification: install patches only the per-layer legacy arm. The
    # model-level forward stays the model's own callable (identity, not
    # equality) — the decode driver calls the step API instead.
    assert inner.forward is original_model_forward
    assert inner.layers[0].forward == ("layer", 0, original_layer_forward)
    assert graph._scratch_slot == slots.owners[-1_000_001]
    assert len(slots.free) == 4
    for sequence_id in range(4):
        slots.alloc(sequence_id)
    with pytest.raises(RuntimeError, match="Insufficient free KDA state items"):
        slots.alloc(4)

    # Idempotent re-installation must not consume another state item.
    install()
    assert len(slots.owners) == 5

    ensure_built = _function(
        KIMI_LINEAR_GRAPH,
        "_ensure_built",
        class_name="KimiLinearDecodeGraph",
    )
    assert "alloc" not in _calls(ensure_built), (
        "KDA scratch allocation must not return to first-decode lazy init"
    )


# --------------------------------------------------------------------------- #
#  (4) gating: the exact served model id, never a family match
# --------------------------------------------------------------------------- #


def test_kimi_k3_startup_is_gated_on_the_exact_model_ids():
    from batchgen.config import model_name_utils

    ids = model_name_utils.PRE_READINESS_STARTUP_MODEL_IDS
    # Kimi-K3, and Kimi-K3.1 (K3 + the DSA indexer, the same lifecycle).
    assert ids == frozenset({"moonshotai/Kimi-K3", "moonshotai/Kimi-K3.1-Pro"})

    test = _startup_guard().test

    def matches(name):
        return eval(
            compile(
                ast.Expression(ast.fix_missing_locations(copy.deepcopy(test))),
                "<guard>",
                "eval",
            ),
            {
                "runs_startup_before_readiness": (
                    model_name_utils.runs_startup_before_readiness
                ),
                "args": SimpleNamespace(model_name=name),
            },
        )

    assert matches("moonshotai/Kimi-K3")
    assert matches("moonshotai/Kimi-K3.1-Pro")
    # Every sibling that shares the Kimi-Linear architecture, the bare names,
    # case variants and an unlisted K3.x must all miss: they do not share
    # this lifecycle (or have not been validated on it).
    for other in (
        "moonshotai/Kimi-K2.5",
        "moonshotai/Kimi-Linear-48B-A3B-Instruct",
        "moonshotai/Kimi-K3-Instruct",
        "moonshotai/Kimi-K3.2",
        "Kimi-K3",
        "Kimi-K3.1-Pro",
        "moonshotai/kimi-k3",
        "moonshotai/kimi-k3.1-pro",
        "zai-org/GLM-5",
        None,
    ):
        assert not matches(other), other

    # One membership test of the served model id in the exact-id set — no
    # substring, prefix or case-folded family match anywhere in the predicate.
    assert ast.unparse(test) == "runs_startup_before_readiness(args.model_name)"
    predicate = ast.parse(
        Path(model_name_utils.__file__).read_text()
    )
    fn = next(n for n in predicate.body
              if isinstance(n, ast.FunctionDef) and n.name == "runs_startup_before_readiness")
    assert ast.unparse(fn.body[-1]) == "return model_name in PRE_READINESS_STARTUP_MODEL_IDS"


def test_the_startup_pass_resolves_the_models_own_runtime_extensions():
    """The startup pass resolves model/family native dependencies through
    the parallel manager's preload_runtime_extensions hook before readiness."""
    startup = _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    calls = _calls(startup)
    model = calls["preload"]
    assert len(model) == 1
    assert model[0] < min(calls["ensure_pynccl_communicator"])
    assert "getattr(self.parallel_manager, 'preload_runtime_extensions', None)" in (
        _body_source(startup)
    )


# --------------------------------------------------------------------------- #
#  (2) the startup pass itself: order, arguments, idempotence
# --------------------------------------------------------------------------- #


def _startup_worker(trace, *, default_mode="streamed_sp8"):
    """A worker whose every collaborator records instead of running."""
    manager = SimpleNamespace(
        set_comm=lambda comm: trace.append(("set_comm", comm)),
        shuffle_expert_store_if_needed=lambda name: trace.append(("shuffle", name)),
        default_prefill_moe_mode=lambda: default_mode,
        set_prefill_moe_mode=lambda mode: trace.append(("set_prefill_moe_mode", mode)),
        prepare_resident_ep_prefill_output=lambda n: trace.append(("prefill_output", n)),
    )

    lifecycle = WorkerLifecycleEngine()
    lifecycle._startup_phase = lambda name: contextlib.nullcontext()
    rank_sync = SimpleNamespace(
        comm="pynccl",
        ensure_pynccl_communicator=lambda **kwargs: trace.append(("ensure_pynccl",)),
    )
    worker = SimpleNamespace(
        rank=0,
        world_size=1,
        local_rank=0,
        torch_device="cuda:0",
        model=None,
        weight_copy_task=None,
        parallel_manager=manager,
        shm_name="weights",
        enable_prefix_cache=False,
        _worker_lifecycle_engine=lifecycle,
        _rank_sync_engine=rank_sync,
        _phase_runtime=PhaseRuntime(),
    )
    worker.Init = lambda *args, **kwargs: trace.append(("Init", args, kwargs))
    manager.preload_runtime_extensions = lambda: trace.append(
        ("preload_runtime_extensions",)
    )
    worker._load_decode_model = lambda comm=None: trace.append(
        ("load_decode_model", comm)
    )
    def transition(key):
        trace.append(("phase_enter", key.phase, key.prefill_moe_mode))
        worker.model = "prefill-model"
        worker.weight_copy_task = {"routed_expert": ["e0"]}
        return True, False
    worker._transition_phase = transition
    worker.set_phase = lambda phase: trace.append(("set_phase", phase))
    worker.enable_prefix_cache = True
    worker._phase_runtime.server_layout = SimpleNamespace(
        prefill=SimpleNamespace(attention=SimpleNamespace(group_size=1))
    )
    worker._prefill_engine = SimpleNamespace(
        _measure_prefill_prefix_kv_budget=lambda attn_group_size=1: trace.append(("measure",))
    )
    worker._install_prefill_weight_copy_pipeline = lambda k3_prefill_profile: trace.append(
        ("install_h2d", k3_prefill_profile)
    )
    # The startup pass sizes the decode buffers from the runtime cap.
    worker._max_decode_rank_bsz = lambda: 128
    # The worker's once-per-process read of the manager's server mode.
    worker._server_prefill_moe_mode = manager.default_prefill_moe_mode
    return worker


def _bind_startup(worker):
    return _isolated_method(
        WORKER,
        "BatchGenWorker",
        "prepare_pre_readiness_startup",
        {
            "logging": SimpleNamespace(info=lambda *a, **k: None),
            "_STARTUP_MAX_DECODING_LENGTH": _module_constant(
                WORKER, "_STARTUP_MAX_DECODING_LENGTH"
            ),
            "_MAX_DECODE_RANK_BSZ": 128,
            "PhaseKey": PhaseKey,
        },
    ).__get__(worker)


def test_kimi_k3_startup_builds_decode_shards_then_the_prefill_phase():
    trace = []
    worker = _startup_worker(trace)

    _bind_startup(worker)()

    assert trace == [
        # Core components first — everything below needs the parallel manager.
        ("Init", (None, 4096, 0), {}),
        # Compile/import the exact kernels otherwise first reached by KDA and
        # resident grouped MoE on the first admitted prefill.
        ("preload_runtime_extensions",),
        ("ensure_pynccl",),
        # The resident-EP decode MoE collectives run on this communicator, so
        # the manager holds it before configure_decoding, not at first decode.
        ("set_comm", "pynccl"),
        ("shuffle", "weights"),
        # Resident decode materializes the stacked MXFP4 EP shard, sized for
        # the largest per-rank batch the runtime decode path can admit.
        ("load_decode_model", "pynccl"),
        # Then the topology's own prefill mode, so the first admission finds
        # the streamed-SP8 buffers already attached.
        ("set_prefill_moe_mode", "streamed_sp8"),
        ("phase_enter", "prefill", "streamed_sp8"),
        ("set_phase", "prefill"),
        ("install_h2d", False),
        ("measure",),
    ]
    assert worker.model == "prefill-model"
    assert worker.weight_copy_task == {"routed_expert": ["e0"]}
    assert worker._worker_lifecycle_engine.pre_readiness_startup_completed


class _FlashMLAStub(ModuleType):
    """``flash_mla`` that records which symbols the preload actually reads."""

    def __init__(self, trace, symbols):
        super().__init__("flash_mla")
        self._trace = trace
        self._symbols = symbols

    def __getattr__(self, name):
        if name not in self._symbols:
            raise AttributeError(name)
        self._trace.append(f"flash_mla.{name}")
        return self._symbols[name]


def _bind_preload(monkeypatch, trace, rank, flash_mla):
    """Bind the preload alone. ``flash_mla=None`` makes its import fail."""
    conv1d = ModuleType("batchgen_kernels.conv1d")
    conv1d._get_ext = lambda: trace.append("causal_conv1d") or object()
    kda_fused_decode = ModuleType("batchgen_kernels.attention.kda_fused_decode")
    kda_fused_decode._get_ext = lambda: trace.append("kda_fused_decode") or object()
    dispatch = ModuleType("batchgen.ops.moe.dispatch_scatter_3d")
    dispatch._load_dispatch_reduce_module = (
        lambda: trace.append("dispatch_scatter_3d") or object()
    )
    monkeypatch.setitem(sys.modules, conv1d.__name__, conv1d)
    monkeypatch.setitem(sys.modules, kda_fused_decode.__name__, kda_fused_decode)
    monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)
    # A None entry makes ``import flash_mla`` raise regardless of what is
    # installed on the host running the test.
    monkeypatch.setitem(sys.modules, "flash_mla", flash_mla)

    worker = SimpleNamespace(
        rank=rank,
        _warmup_flash_mla=lambda module: trace.append("flash_mla.warmup"),
    )
    return _isolated_method(
        (ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "Parallel_Strategy_Manager.py"),
        "KimiLinearParallelStrategyManager",
        "_preload_family_runtime_extensions",
        {"logging": SimpleNamespace(info=lambda *a, **k: None)},
    ).__get__(worker)


def test_kimi_k3_startup_preloads_the_first_forward_extensions_and_flashmla(
    monkeypatch,
):
    trace = []
    flash_mla = _FlashMLAStub(
        trace,
        {"flash_mla_with_kvcache": lambda: None, "get_mla_metadata": lambda: None},
    )
    _bind_preload(monkeypatch, trace, 7, flash_mla)()

    # FlashMLA is validated last, but still inside the one pre-readiness pass:
    # both symbols the K3 NoPE decode consumes are resolved before the barrier.
    assert trace == [
        "causal_conv1d",
        "dispatch_scatter_3d",
        "kda_fused_decode",
        "flash_mla.flash_mla_with_kvcache",
        "flash_mla.get_mla_metadata",
        "flash_mla.warmup",
    ]


def test_kimi_k3_startup_fails_closed_when_flash_mla_is_not_importable(monkeypatch):
    preload = _bind_preload(monkeypatch, [], 3, None)

    # This is the exact first-decode ModuleNotFoundError, moved ahead of
    # readiness: an unimportable flash_mla must never reach an HTTP-ready rank.
    with pytest.raises(
        RuntimeError,
        match="Rank 3: required Kimi-K3 extension flash_mla failed to load",
    ):
        preload()


@pytest.mark.parametrize(
    "symbols",
    [
        # Symbol absent from the module entirely...
        {"flash_mla_with_kvcache": lambda: None},
        {"get_mla_metadata": lambda: None},
        # ...and present but not callable, i.e. a half-built extension whose
        # binding never resolved.
        {"flash_mla_with_kvcache": lambda: None, "get_mla_metadata": None},
    ],
)
def test_kimi_k3_startup_fails_closed_on_an_invalid_flash_mla(monkeypatch, symbols):
    trace = []
    preload = _bind_preload(monkeypatch, trace, 9, _FlashMLAStub(trace, symbols))

    with pytest.raises(
        RuntimeError,
        match=r"Rank 9: required Kimi-K3 extension flash_mla is missing callable "
        r"(flash_mla_with_kvcache|get_mla_metadata)",
    ):
        preload()


@pytest.mark.parametrize(
    ("path", "function_name"),
    [
        (KIMI_LINEAR_SERVING, "mla_decoding_nope_with_pagekv"),
        (KIMI_LINEAR_GRAPH, "_mla_decode_graph_safe"),
    ],
)
def test_kimi_k3_decode_imports_only_the_validated_flashmla_symbols(
    path, function_name
):
    # The dense decode math exists once: both spellings (eager and graph)
    # are bindings of `serving_modules.mla_decode_nope_core`, and only the
    # core reaches the kernel — through the capability-selected seam, never
    # a kernel package directly.
    binding = _function(path, function_name)
    assert [
        node.func.id
        for node in ast.walk(binding)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "mla_decode_nope_core"
    ] == ["mla_decode_nope_core"]

    decode = _function(KIMI_LINEAR_SERVING, "mla_decode_nope_core")
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "batchgen.ops.attention.mla.paged_decode"
        and [alias.name for alias in node.names] == ["mla_paged_decode"]
        for node in ast.walk(decode)
    )
    for function in (binding, decode):
        assert not any(
            isinstance(node, ast.ImportFrom)
            and (node.module or "").split(".")[0] in ("flash_mla", "flashinfer")
            for node in ast.walk(function)
        )
    seam = ast.parse(
        (ROOT / "batchgen" / "ops" / "attention" / "mla" / "paged_decode.py").read_text()
    )
    imported = {
        alias.name
        for node in ast.walk(seam)
        if isinstance(node, ast.ImportFrom) and node.module == "flash_mla"
        for alias in node.names
    }
    assert imported == {"flash_mla_with_kvcache", "get_mla_metadata"}

    # The pure-BF16 consumers must not pull in the legacy FP8/FA3 backend:
    # that module eagerly imports DeepGEMM although these K3 forwards do not
    # call it.
    assert not any(
        isinstance(node, ast.ImportFrom)
        and node.module == "batchgen.ops.attention.mla.flashmla_backend"
        for node in ast.walk(decode)
    )

    # Whatever the seam imports for Hopper is what startup must prove exists;
    # otherwise the readiness check can drift away from the failing path.
    # (The Blackwell launch is proven by the warmup, which runs the seam.)
    source = _body_source(
        _function((ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "Parallel_Strategy_Manager.py"), "_preload_family_runtime_extensions", "KimiLinearParallelStrategyManager")
    )
    for symbol in imported:
        assert symbol in source


def test_kimi_k3_graph_mla_preserves_the_tp_output_reduce():
    # The TP output reduce lives in the shared `_finish` -> `_decode_output_projection`
    # seam (o_proj first, the all-reduce after), and the one dense decode core runs
    # `_finish` exactly once — so the captured spelling keeps the reduce.
    finish = _function(KIMI_LINEAR_SERVING, "_finish")
    proj_calls = [
        node
        for node in ast.walk(finish)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_decode_output_projection"
    ]
    assert len(proj_calls) == 1
    finish_source = _body_source(finish)
    assert "module.o_proj" in finish_source and "_reduce_mla_tp_output" in finish_source

    proj_fn = _function(KIMI_LINEAR_SERVING, "_decode_output_projection")
    proj_source = _body_source(proj_fn)
    assert proj_source.index("small_m_bf16_linear(x, proj.weight)") < proj_source.index(
        "reduce(module, output)"
    )

    core = _function(KIMI_LINEAR_SERVING, "mla_decode_nope_core")
    finishes = [
        node
        for node in ast.walk(core)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_finish"
    ]
    assert len(finishes) == 1


def test_kimi_k3_flashmla_warmup_launches_the_real_decode_kernel_and_syncs(
    monkeypatch,
):
    trace = []

    class FakeTorch:
        int32 = "int32"
        bfloat16 = "bfloat16"

        class cuda:
            @staticmethod
            def current_device():
                trace.append("current_device")
                return 3

            @staticmethod
            def synchronize(device):
                trace.append(("synchronize", device))

        @staticmethod
        def device(kind, index):
            return f"{kind}:{index}"

        @staticmethod
        def ones(shape, *, dtype, device):
            value = ("ones", shape, dtype, device)
            trace.append(value)
            return value

        @staticmethod
        def tensor(value, *, dtype, device):
            return ("tensor", value, dtype, device)

        @staticmethod
        def zeros(shape, *, dtype, device):
            value = ("zeros", shape, dtype, device)
            trace.append(value)
            return value

    from batchgen.ops.attention.mla import paged_decode

    # The warmup runs the capability-selected seam the decode forward uses
    # (flash_mla on Hopper, flashinfer trtllm-gen on Blackwell).
    def seam(*args, **kwargs):
        trace.append(("decode", args, kwargs))

    monkeypatch.setattr(paged_decode, "mla_paged_decode", seam)
    from batchgen.ops.attention import varlen_dispatch
    monkeypatch.setattr(varlen_dispatch, "varlen_attention_func",
                        lambda *args, **kwargs: trace.append(("prefill", args, kwargs)))

    warmup = _isolated_method(
        (ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "Parallel_Strategy_Manager.py"),
        "KimiLinearParallelStrategyManager",
        "_warmup_flash_mla",
        {"torch": FakeTorch},
    ).__get__(SimpleNamespace(rank=11, loaded_model_config=SimpleNamespace(
        num_attention_heads=96, qk_nope_head_dim=128, qk_rope_head_dim=64, v_head_dim=128)))
    warmup(object())

    assert trace[0] == "current_device"
    query = ("zeros", (1, 1, 12, 576), "bfloat16", "cuda:3")
    blocked_k = ("zeros", (1, 64, 1, 576), "bfloat16", "cuda:3")
    block_table = ("zeros", (1, 1), "int32", "cuda:3")
    cache_seqlens = ("ones", (1,), "int32", "cuda:3")
    decode = next(item for item in trace if item[0] == "decode")
    assert decode[1] == (query, blocked_k, block_table, cache_seqlens, 512, 576 ** -0.5)
    assert decode[2] == {}
    prefill = next(item for item in trace if item[0] == "prefill")
    assert prefill[1][0][1] == (1, 96, 192)
    assert prefill[1][2][1] == (1, 96, 128)
    assert prefill[2]["sequence_lengths_q"] == prefill[2]["sequence_lengths_k"] == (1,)
    assert trace[-1] == ("synchronize", "cuda:3")


def test_kimi_k3_startup_fails_closed_when_a_runtime_extension_is_missing(
    monkeypatch,
):
    conv1d = ModuleType("batchgen_kernels.conv1d")
    conv1d._get_ext = lambda: object()
    dispatch = ModuleType("batchgen.ops.moe.dispatch_scatter_3d")
    dispatch._load_dispatch_reduce_module = lambda: None
    monkeypatch.setitem(sys.modules, conv1d.__name__, conv1d)
    monkeypatch.setitem(sys.modules, dispatch.__name__, dispatch)

    worker = SimpleNamespace(rank=14)
    preload = _isolated_method(
        (ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "Parallel_Strategy_Manager.py"),
        "KimiLinearParallelStrategyManager",
        "_preload_family_runtime_extensions",
        {"logging": SimpleNamespace(info=lambda *a, **k: None)},
    ).__get__(worker)

    with pytest.raises(
        RuntimeError,
        match="Rank 14: required Kimi-K3 extension dispatch_scatter_3d failed to load",
    ):
        preload()


def test_kimi_k3_startup_uses_the_runtime_decode_batch_cap():
    # The startup decode build is sized by the same per-rank decode width the
    # runtime decode configure uses (_max_decode_rank_bsz: the generic guard,
    # lifted to the planner's per-node cap for TP-group models), so the padded
    # MoE buffers built here already fit the worst admitted batch. The width
    # is not a caller argument: _load_decode_model derives it itself, so no
    # call site can size a decode configure differently.
    startup = _body_source(
        _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    )
    assert "self._load_decode_model(comm=self._rank_sync_engine.comm)" in startup
    load = _function(WORKER, "_load_decode_model", "BatchGenWorker")
    assert [a.arg for a in load.args.args] == ["self", "comm"]
    assert "_max_decode_rank_bsz" in _calls(load)


def test_kimi_k3_startup_is_idempotent():
    trace = []
    worker = _startup_worker(trace)
    startup = _bind_startup(worker)

    startup()
    first = list(trace)
    startup()
    startup()

    # A second call must not re-Init, re-enter configure_prefill or reinstall
    # the H2D queue — the weight daemon walks one schedule for the process.
    assert trace == first


def test_kimi_k3_startup_follows_the_topology_default_prefill_mode():
    trace = []
    worker = _startup_worker(trace, default_mode="streamed")
    _bind_startup(worker)()

    assert ("set_prefill_moe_mode", "streamed") in trace
    # The mode is the server mode every wave uses, never a literal here.
    source = _body_source(
        _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    )
    assert "self._server_prefill_moe_mode()" in source
    for literal in ("'streamed_sp8'", "'resident_ep'", "'streamed'"):
        assert literal not in source


def test_kimi_k3_startup_leaves_request_shaped_allocations_to_admission():
    trace = []
    worker = _startup_worker(trace)
    _bind_startup(worker)()

    # The QueryBook buffer pool needs tokenized prompt/decode widths and the
    # resident prefill output needs the admitted micro-batch token count;
    # neither is known before a request arrives.
    called = {entry[0] for entry in trace}
    assert "prefill_output" not in called
    source = _body_source(
        _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    )
    assert "_ensure_buffer_pool" not in source
    assert "prepare_resident_ep_prefill_output" not in source


def test_kimi_decode_graph_is_prewarmed_before_continuous_decode():
    """The first measured decode forward must not capture graphs lazily."""
    generate = _function(WORKER, "generate", "BatchGenWorker")
    calls = _calls(generate)
    # Slot 15 moved decode wave configuration (including prewarm_decode_jit)
    # into decode_engine.configure_decode_wave_local_rows_and_graphs, called by
    # generate() before decoding_continuous().
    assert len(calls["configure_decode_wave_local_rows_and_graphs"]) == 1
    assert len(calls["decoding_continuous"]) == 1
    assert (
        calls["configure_decode_wave_local_rows_and_graphs"][0]
        < calls["decoding_continuous"][0]
    )
    gen_source = _body_source(generate)
    assert "prewarm_decode_jit=self._prewarm_decode_wave_jit" in gen_source

    decode_engine_path = WORKER.parents[1] / "decode_engine.py"
    cfg_fn = _function(decode_engine_path, "configure_decode_wave_local_rows_and_graphs")
    cfg_calls = _calls(cfg_fn)
    assert len(cfg_calls["prewarm_decode_jit"]) == 1

    seam = _function(WORKER, "_prewarm_decode_jit", "BatchGenWorker")
    source = _body_source(seam)
    assert "prewarm_decode_graphs" in source
    assert "self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine)" in source


# --------------------------------------------------------------------------- #
#  (3) the H2D queue installation is shared and allocates the ring once
# --------------------------------------------------------------------------- #


class _RecordingCoreEngine:
    def __init__(self, trace):
        self._trace = trace

    def __getattr__(self, name):
        def call(*args):
            self._trace.append((name,) + args)

        return call


def _isolated_function(path, function_name, globals_=None):
    fn = copy.deepcopy(_function(path, function_name))
    module = ast.Module(body=[fn], type_ignores=[])
    namespace = dict(globals_ or {})
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[function_name]


def _bind_install(worker, trace, monkeypatch):
    expert_module = ModuleType(
        "batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert"
    )
    expert_module.KimiK3MXFP4ExpertWrapper = SimpleNamespace(
        reset_prefill_profile=lambda flag: trace.append(("expert_profile", flag))
    )
    sp8_module = ModuleType("batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4")
    sp8_module.StreamedSP8MXFP4MoELayer = SimpleNamespace(
        reset_prefill_profile=lambda flag: trace.append(("sp8_profile", flag))
    )
    monkeypatch.setitem(sys.modules, expert_module.__name__, expert_module)
    monkeypatch.setitem(sys.modules, sp8_module.__name__, sp8_module)
    fingerprint_fn = _isolated_function(WORKER, "_weight_copy_task_fingerprint")
    return _isolated_method(
        WORKER,
        "BatchGenWorker",
        "_install_prefill_weight_copy_pipeline",
        {
            "functools": functools,
            "install_prefill_weight_copy_pipeline": install_prefill_weight_copy_pipeline,
            "_weight_copy_task_fingerprint": fingerprint_fn,
        },
    ).__get__(worker)


def _install_worker(trace, *, streamed_sp8=True, task=None):
    def _reset_prefill_profile(enabled):
        if streamed_sp8 or enabled:
            trace.append(("expert_profile", enabled))
            trace.append(("sp8_profile", enabled))

    weight_copy_task = task if task is not None else {"routed_expert": ["a", "b"]}
    return SimpleNamespace(
        rank=0,
        world_size=1,
        local_rank=0,
        local_world_size=1,
        torch_device="cuda:0",
        args=SimpleNamespace(distributed_weight_config=None),
        engine_config=SimpleNamespace(
            GPU_Buffer_Config=SimpleNamespace(num_prefill_module_buffer={})
        ),
        _traj=SimpleNamespace(query_book_shm_prefix="qb_"),
        _kv_capacity_engine=SimpleNamespace(
            exchange_node_memfd_identity=lambda *a, **k: None
        ),
        core_engine=_RecordingCoreEngine(trace),
        parallel_manager=SimpleNamespace(
            prefill_uses_streamed_sp8=lambda: streamed_sp8,
            reset_prefill_profile=_reset_prefill_profile,
        ),
        _weight_passes=SimpleNamespace(
            close=lambda: trace.append(("close_weight_passes",))
        ),
        # Every install parks the cross-node transports before rebuilding.
        _cross_transport=SimpleNamespace(
            weight_copy_task=weight_copy_task,
            stop=lambda: trace.append(("stop_cross_comm",)),
            install_plan=lambda *args: trace.append(("install_cross_node_broadcast_plan",)),
            uninstall_replica_transport=lambda **kwargs: trace.append(
                ("uninstall_replica_transport",)
            ),
            install_replica_transport=lambda **kwargs: trace.append(
                ("install_replica_transport",)
            ),
            plan=None,
        ),
        _prefill_state=PrefillRuntimeState(),
    )


def test_streamed_sp8_ring_is_allocated_once_and_the_queue_reinstalled(monkeypatch):
    trace = []
    worker = _install_worker(trace)
    install = _bind_install(worker, trace, monkeypatch)

    install(prefill_profile_enabled=False)

    # First install: close every weight pass, allocate the ring, install the
    # queue and start the copy engine.
    assert trace == [
        ("close_weight_passes",),
        ("stop_h2d_worker",),
        ("stop_cross_comm",),
        ("uninstall_replica_transport",),
        ("reset_prefill_buffer",),
        ("reset_weight_stream_profile", False),
        ("expert_profile", False),
        ("sp8_profile", False),
        ("set_weight_copy_queue", {"routed_expert": ["a", "b"]}),
        ("install_cross_node_broadcast_plan",),
        ("start_h2d_worker",),
    ]
    assert worker._prefill_state.streamed_sp8_h2d_installed
    fingerprint = worker._prefill_state.streamed_sp8_weight_copy_fingerprint
    assert fingerprint == (("routed_expert", ("a", "b")),)

    # Re-entry (the first real prefill after startup, and every prefill after a
    # decode phase): the last weight pass parked the producer at the head of
    # the schedule, so the queue is installed again from its head. Resident
    # decode kept the ring in its prefill layout, so it is not reallocated.
    trace.clear()
    install(prefill_profile_enabled=False)
    assert trace == [
        ("close_weight_passes",),
        ("stop_h2d_worker",),
        ("stop_cross_comm",),
        ("uninstall_replica_transport",),
        ("resume_prefill_buffer",),
        ("reset_weight_stream_profile", False),
        ("expert_profile", False),
        ("sp8_profile", False),
        ("set_weight_copy_queue", {"routed_expert": ["a", "b"]}),
        ("install_cross_node_broadcast_plan",),
        ("start_h2d_worker",),
    ]
    assert worker._prefill_state.streamed_sp8_weight_copy_fingerprint == fingerprint


def test_streamed_sp8_rank_without_host_copies_installs_but_never_starts(
    monkeypatch,
):
    trace = []
    worker = _install_worker(trace, task={"routed_expert": []})
    install = _bind_install(worker, trace, monkeypatch)

    install(prefill_profile_enabled=False)
    install(prefill_profile_enabled=False)

    # A hierarchical non-source rank has an empty task: it still installs it,
    # so no stale list survives, but it never creates an H2D thread.
    names = [entry[0] for entry in trace]
    assert names.count("set_weight_copy_queue") == 2
    assert "start_h2d_worker" not in names


def test_streamed_sp8_reentry_rejects_a_changed_weight_schedule(monkeypatch):
    trace = []
    worker = _install_worker(trace)
    install = _bind_install(worker, trace, monkeypatch)
    install(prefill_profile_enabled=False)

    # Same experts, different order: the copy engine drains each list front to
    # front, so the distributed schedule would serve the wrong expert.
    worker._cross_transport.weight_copy_task = {"routed_expert": ["b", "a"]}
    with pytest.raises(RuntimeError, match="weight-copy schedule changed"):
        install(prefill_profile_enabled=False)


def test_non_streamed_prefill_reallocates_the_ring_on_every_install(monkeypatch):
    trace = []
    worker = _install_worker(trace, streamed_sp8=False)
    install = _bind_install(worker, trace, monkeypatch)

    install(prefill_profile_enabled=False)
    install(prefill_profile_enabled=False)

    # Outside streamed-SP8 decode may have resized the ring: both installs
    # reallocate it, and the fingerprint stays cleared so a later install
    # cannot claim re-entry.
    assert [entry[0] for entry in trace] == [
        "close_weight_passes",
        "stop_h2d_worker",
        "stop_cross_comm",
        "uninstall_replica_transport",
        "reset_prefill_buffer",
        "reset_weight_stream_profile",
        "set_weight_copy_queue",
        "install_replica_transport",
        "start_h2d_worker",
    ] * 2
    assert worker._prefill_state.streamed_sp8_h2d_installed is False
    assert worker._prefill_state.streamed_sp8_weight_copy_fingerprint is None


def test_startup_and_per_batch_prefill_share_one_installer():
    startup = _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    # R2: _config_prefill_for_batch's body lives on PrefillEngine.
    config = _function(PREFILL_ENGINE, "_config_prefill_for_batch", "PrefillEngine")

    for function, installer in (
        (startup, "_install_prefill_weight_copy_pipeline"),
        (config, "install_prefill_weight_copy_pipeline"),
    ):
        assert installer in _calls(function)
        # The install invariants live in one place only.
        source = _body_source(function)
        assert "set_weight_copy_queue" not in source
        assert "_streamed_sp8_h2d_installed" not in source



# --------------------------------------------------------------------------- #
#  (1) generate() reuses the extracted communicator helper
# --------------------------------------------------------------------------- #


def test_generate_reuses_the_pynccl_communicator_helper():
    generate = _function(WORKER, "generate", "BatchGenWorker")
    calls = _calls(generate)

    assert len(calls["ensure_pynccl_communicator"]) == 1
    # The creation block moved wholesale: generate() no longer builds either
    # half of the communicator itself.
    source = _body_source(generate)
    assert "PyNcclCommunicator(" not in source
    assert "StatelessProcessGroup.create" not in source
    assert "COMM_MASTER_ADDR" not in source

    # ...and the periodic health check still runs first, unchanged.
    assert calls["check_and_reinit_pynccl"][0] < calls[
        "ensure_pynccl_communicator"
    ][0]


def test_pynccl_helper_keeps_the_collective_creation_contract():
    helper = _function(RANK_SYNC, "ensure_pynccl_communicator", "RankSyncEngine")
    source = _body_source(helper)
    calls = _calls(helper)

    # The all-ranks vote, the port broadcast and the pre-TCPStore barrier are
    # collectives: dropping any of them on the idempotent path would hang the
    # ranks that still need to create a communicator.
    assert "all_reduce" in calls and "broadcast" in calls and "barrier" in calls
    assert "any_rank_needs_init" in source
    assert "StatelessProcessGroup.create" in source
    assert "PyNcclCommunicator(" in source
    # Single GPU and the all-to-all build both opt out, as before.
    assert "BATCHGEN_ENABLE_ALL_TO_ALL" in source
    assert "world_size == 1" in source


def test_startup_uses_the_same_helper_as_generate():
    startup = _function(WORKER, "prepare_pre_readiness_startup", "BatchGenWorker")
    assert "ensure_pynccl_communicator" in _calls(startup)
