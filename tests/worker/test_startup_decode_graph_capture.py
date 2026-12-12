"""Default-lifecycle decode graph capture happens before readiness.

Invariants pinned here:

* On the default lifecycle, ``prepare_deployment`` hands the startup
  transient probe a capture callable exactly when the deployment requests
  whole-model decode graphs AND the strategy manager retains its decode
  instance across the startup switch to prefill (the worker's own exit-mode
  decision suspends it). The capture runs once, before readiness, and the
  probe publishes the capture flavor as a measured value.
* The first decode configure reuses those graphs: across the startup capture
  and two decode intervals the graph setup runs once and the per-process
  capture counter reads one. Re-entering setup with the graphs present
  captures nothing; with them torn down it raises the capture-once guard.
* A deployment whose manager does not retain the decode instance (a
  build-always manager, a rank that streams part of its routed experts) and
  every eager deployment pass no capture and publish the existing named
  unavailable capture flavor, in the same startup order as before.
* A requested startup capture that produces no graph fails the startup
  instead of silently moving the capture back to the first decode configure.

The worker module cannot be imported on a CPU-only machine, so its kept
startup and graph-decision methods are compiled from ``batchgen/batchgen_worker.py``.
"""

from __future__ import annotations

import ast
import functools
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Optional

import pytest

import batchgen.cuda_graph as cuda_graph_module
from batchgen.composition_root import (
    any_cuda_graph_requested,
    get_wrapper_phase_bridge,
    should_warmup_decode_graphs_before_decode,
    whole_model_cuda_graph_requested,
)
from batchgen.config.cuda_graph_flag_policy import cli_enables_whole_model_graph
from batchgen.contracts import phase_state
from batchgen.cuda_graph import BatchSizeBucketing
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.phase_lifecycle import ExitMode, PhaseKey
from batchgen.worker import startup_transient as st
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_state import PrefillRuntimeState
from tests.unit.test_startup_transient import FakeCuda

_WORKER_SRC = Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"

MiB = 1024 * 1024
GLM5 = "zai-org/GLM-5.3-FP8"
GPT_OSS = "openai/gpt-oss-120b"
K25 = "moonshotai/Kimi-K2.5"
K3 = "moonshotai/Kimi-K3.1-Pro"
BUCKETS = [1, 2, 4, 8]
NO_STARTUP_CAPTURE = "this lifecycle captures no decode graph at startup"

_METHOD_NAMES = [
    "prepare_deployment",
    "_startup_decode_graph_capture",
    "_capture_startup_decode_graphs",
    "_phase_exit_mode",
    "_probe_startup_transient",
    "_warmup_cuda_graphs",
    "_decode_graph_capture_needed_at_configure",
    "_whole_model_decode_graphs_requested",
    "_prewarm_startup_decode_jit",
]


def _load(cuda=None, dist=None):
    torch = SimpleNamespace(cuda=cuda if cuda is not None else SimpleNamespace())
    torch.cuda.is_available = lambda: cuda is not None
    tree = ast.parse(_WORKER_SRC.read_text())
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    wanted = set(_METHOD_NAMES)
    selected = [
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    assert len(selected) == len(wanted), wanted - {n.name for n in selected}
    scope = {
        "__name__": __name__,
        "functools": functools,
        "os": os,
        "logging": logging,
        "Optional": Optional,
        "Callable": Callable,
        "torch": torch,
        "dist": dist or SimpleNamespace(is_initialized=lambda: False),
        "_startup_transient": st,
        "ExitMode": ExitMode,
        "PhaseKey": PhaseKey,
        "wrapper_phase": get_wrapper_phase_bridge(),
        "any_cuda_graph_requested": any_cuda_graph_requested,
        "cli_enables_whole_model_graph": cli_enables_whole_model_graph,
        "should_warmup_decode_graphs_before_decode": (
            should_warmup_decode_graphs_before_decode
        ),
        "whole_model_cuda_graph_requested": whole_model_cuda_graph_requested,
        "check_decode_width_within_buckets": check_decode_width_within_buckets,
        "_bind_graph_capture_kv_manager": lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("retained-instance setup must return or refuse before calling capture helpers")
        ),
        "_bind_graph_capture_kv_managers": lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("retained-instance setup must return or refuse before calling capture helpers")
        ),
    }
    exec(
        compile(ast.Module(body=selected, type_ignores=[]), str(_WORKER_SRC), "exec"),
        scope,
    )
    return {name: scope[name] for name in _METHOD_NAMES}


class Manager:
    """The strategy-manager surface the startup seam reads."""

    def __init__(self, retains_decode: bool, *, probe_step=None,
                 graphs_persist: bool = False):
        self.retains_decode = retains_decode
        # A manager that owns its decode ladder (Kimi-K3's planner buckets)
        # answers True; the worker then captures through the manager's prewarm
        # instead of its own whole-model capture.
        self.decode_graphs_persist_across_suspend = graphs_persist
        if probe_step is not None:
            self.startup_decode_probe_step = probe_step

    def holds_instance(self, phase):
        if phase not in ("prefill", "decode"):
            raise ValueError(phase)
        return phase == "decode" and self.retains_decode


class FakeGraphManager:
    """A captured ladder: every bucket of it is present for every segment."""

    def __init__(self, bucketing, device=None):
        self.bucketing = bucketing

    def has_bucket_for_all_segments(self, batch_size):
        return True


def _record_capture(graph, gpu_manager):
    """What the real whole-model capture tail of
    ``GraphRuntime.setup_cuda_graphs`` leaves set once its ladder is captured
    (manager, flags, signature, counter)."""
    bucketing = BatchSizeBucketing(BUCKETS)
    graph.cuda_graph_manager = FakeGraphManager(bucketing)
    graph.whole_model_graph = True
    graph.whole_model_bucketing = bucketing
    graph.whole_model_segment = SimpleNamespace(max_seqlen=1 << 17)
    adapter = graph.cuda_graph_adapter
    if adapter is not None:
        adapter._whole_model_active = True
        adapter._capture_attempted = True
        adapter._table_sig = ("page-tables", None)
        adapter._ctx = SimpleNamespace(max_seqlen_cap=1 << 17)
    graph.decode_graph_captures += 1


class SpyGraphRuntime(GraphRuntime):
    """The worker's real ``GraphRuntime`` with ``setup_cuda_graphs`` spied.

    The first call records what the real capture tail leaves behind (no GPU
    here); every later call runs the REAL ``GraphRuntime.setup_cuda_graphs``,
    which must never capture again for a retained instance. ``GraphRuntime``
    declares ``__slots__``, so the spy's own state is declared the same way.
    """

    __slots__ = ("setup_calls", "events", "capture_produces_graphs")

    def __init__(self, *, events, capture_produces_graphs):
        super().__init__()
        self.setup_calls = 0
        self.events = events
        self.capture_produces_graphs = capture_produces_graphs

    def setup_cuda_graphs(self, gpu_manager, **kwargs):
        self.setup_calls += 1
        self.events.append("graph_setup")
        if self.setup_calls == 1:
            if self.capture_produces_graphs:
                _record_capture(self, gpu_manager)
            return
        super().setup_cuda_graphs(gpu_manager, **kwargs)


class FakeRankSyncEngine:
    """``_rank_sync_engine``: the communicator init is one recorded event."""

    def __init__(self, worker, events):
        self._worker = worker
        self._events = events
        self.comm = object()

    def ensure_pynccl_communicator(self, *, rank, world_size, local_rank, torch_device):
        w = self._worker
        assert (rank, world_size, local_rank, torch_device) == (
            w.rank, w.world_size, w.local_rank, w.torch_device)
        self._events.append("comm")
        return self.comm

    def sync_decode_moe_rank_counts(self, ctx, batch, *, reason, decode_state):
        self._events.append(("sync_counts", reason))
        decode_state.update_batch_sizing(
            local_batch_size=len(batch), max_rank_batch_size=0,
        )
        return 0


class FakeKVCapacityEngine:
    """``_kv_capacity_engine``: the graph KV manager and the post-capture pool
    finalization the warmup tail runs."""

    def __init__(self, events):
        self._events = events
        self.gpu_manager = object()

    def _get_cuda_graph_gpu_manager(self, *, core_engine):
        return self.gpu_manager

    def _finalize_gpu_kv_pool_after_capture(
        self, gpu_manager, *, rank, local_rank, torch_device, gpu_memory_frac,
        whole_model_bucketing,
    ):
        assert gpu_manager is self.gpu_manager
        self._events.append("pool_finalized")


def _worker(model_name, *, retains_decode, graphs, cuda=None, dist=None,
            capture_produces_graphs=True, probe_step=None,
            manager_graphs_persist=False):
    """A worker whose startup and graph-decision methods are the real ones.

    Its ``_graph`` is a ``SpyGraphRuntime``: the first graph setup records
    what the real capture tail leaves behind; every later setup runs the REAL
    ``GraphRuntime.setup_cuda_graphs``, which must never capture again for a
    retained instance. ``_phase_runtime`` and ``_decode_state`` are the real
    owned state objects.
    """
    methods = _load(cuda=cuda, dist=dist)
    events = []
    Worker = type("Worker", (), dict(methods))
    worker = Worker()

    def unexpected_capture_helper(*args, **kwargs):
        raise AssertionError("retained-instance setup must return or refuse before calling capture helpers")

    def load_decode_model(comm=None):
        assert comm is worker._rank_sync_engine.comm
        events.append("decode_build")
        # The decode key derives its mode from the one server constant, the
        # same value every prefill key carries: no per-entry priming exists,
        # so no entry order can turn the resumable exit into RETIRE.
        worker._phase_runtime.update_phase_state(
            live_phase_key=worker._desired_phase_key("decode"),
            phase="decode",
            decode_padding_bsz=8,
        )

    def transition(key):
        # The real _transition_phase asks the same exit-mode question.
        events.append(("to_prefill", worker._phase_exit_mode(
            worker._phase_runtime.live_phase_key, key)))
        worker._phase_runtime.update_phase_state(live_phase_key=key)

    def sync_counts(batch, *, reason):
        events.append(("sync_counts", reason))
        worker._decode_state.update_batch_sizing(
            local_batch_size=len(batch), max_rank_batch_size=0,
        )

    graph_state = SpyGraphRuntime(
        events=events, capture_produces_graphs=capture_produces_graphs,
    )
    graph_state.decode_graph_ladder_logged = True
    if "glm" in model_name.lower():
        from batchgen.models.glm.glm5.cuda_graph_adapter import (
            Glm5CudaGraphAdapter,
        )
        adapter = Glm5CudaGraphAdapter(
            model_config=SimpleNamespace(),
            engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=graphs)),
            world_size=1,
            rank=0,
        )
        adapter._table_signature = lambda _ctx: ("page-tables", None)
        adapter._table_signature_from_managers = (
            lambda _mgr, probe_request=None: ("page-tables", None)
        )
        graph_state.cuda_graph_adapter = adapter
    elif "gpt-oss" in model_name.lower():
        from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import (
            GptOssCudaGraphAdapter,
        )
        graph_state.cuda_graph_adapter = GptOssCudaGraphAdapter(
            model_config=SimpleNamespace(),
            engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=graphs)),
            world_size=1,
            rank=0,
        )

    worker.__dict__.update(
        rank=0, local_rank=0, world_size=1, model_name=model_name,
        args=SimpleNamespace(
            enable_cuda_graph=graphs, disable_cuda_graphs=not graphs,
            cuda_graph_max_bucket_size=8, cuda_graph_num_buckets=4,
        ),
        engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=graphs)),
        parallel_manager=Manager(retains_decode, probe_step=probe_step,
                                 graphs_persist=manager_graphs_persist),
        torch_device="cpu", model_context_length=4096, gpu_memory_frac=0.9,
        enable_prefix_cache=False,
        _worker_lifecycle_engine=SimpleNamespace(
            _startup_phase=lambda *, name: nullcontext(),
            core_initialized=True,
            startup_probe=st.StartupProbe(),
        ),
        _rank_sync_engine=FakeRankSyncEngine(worker, events),
        _kv_capacity_engine=FakeKVCapacityEngine(events),
        _phase_runtime=PhaseRuntime(),
        _decode_state=DecodeRuntimeState(),
        _prefill_state=PrefillRuntimeState(),
        _step_observability_engine=SimpleNamespace(
            _warn_decode_graph_span_exceeded=unexpected_capture_helper,
        ),
        # S2: the decode-graph state is GraphRuntime's (its defaults are the
        # former None/False/0/set() fixtures).
        _graph=graph_state,
        events=events,
        _persistent_phase_enabled=lambda: False,
        _adopt_debug_state=lambda phase: None,
        _debug_state_values=None,
        _decode_phase_context=lambda: None,
        _desired_phase_key=lambda phase, wave_uuids=(): PhaseKey(phase, "streamed", ()),
        _load_decode_model=load_decode_model,
        _init_gpu_kv_with_actual_size=lambda: events.append("pool_sized"),
        _transition_phase=transition,
        set_phase=lambda phase: worker._phase_runtime.update_phase_state(phase=phase),
        _install_prefill_weight_copy_pipeline=lambda flag: None,
        _sync_decode_moe_rank_counts=sync_counts,
        _bind_decode_graph_config_metadata=(
            lambda batch: events.append(("bind_metadata", tuple(batch)))),
        _prewarm_decode_jit=lambda: events.append("jit_prewarm"),
        _debug_values=lambda: None,
        model_config=SimpleNamespace(),
        model=None, core_engine=None, glm5_disable_decode_host_kv_staging=False,
        _bind_graph_capture_kv_manager=unexpected_capture_helper,
        _bind_graph_capture_kv_managers=unexpected_capture_helper,
        _deployment_context_bound_tokens=unexpected_capture_helper,
        _warn_decode_graph_span_exceeded=unexpected_capture_helper,
        _release_stale_whole_model_graph_state=unexpected_capture_helper,
        _decode_graph_bucket_sizes=lambda: list(BUCKETS),
        _max_decode_rank_bsz=lambda: 8,
        # The [SERVER_CONFIG] snapshot (tested in tests/unit/test_server_config.py)
        # is the real probe's final act, so the loaded probe reaches it here.
        _snapshot_server_config=lambda: None,
    )
    return worker


def _set_decode_batch(worker, *, local=None, max_rank):
    sizing = {"max_rank_batch_size": max_rank}
    if local is not None:
        sizing["local_batch_size"] = local
    worker._decode_state.update_batch_sizing(**sizing)


def _decode_interval(worker, *, max_rank_batch):
    """One decode configure of the reuse lifecycle, as generate() runs it:
    the reuse switch asserts the graphs survived, then the real warmup
    trigger decides whether this configure captures."""
    worker._graph.assert_state_kept("prefill->decode", rank=worker.rank)
    _set_decode_batch(worker, local=max_rank_batch, max_rank=max_rank_batch)
    if worker._decode_graph_capture_needed_at_configure(has_queueing=False):
        worker._warmup_cuda_graphs()


@pytest.fixture(autouse=True)
def _attention_statics(monkeypatch):
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "max_seqlen", 512, raising=False)
    monkeypatch.setattr(ps, "cur_batch", [], raising=False)
    monkeypatch.setattr(cuda_graph_module, "CUDAGraphManager", FakeGraphManager)


def test_worker_bindings_share_the_attention_state():
    bridge = get_wrapper_phase_bridge()
    state = AttnWrapperBase.current_phase_state()
    assert bridge.current_phase_state() is state
    batch = [42]
    phase_state.bind_step(bridge, cur_batch=batch)
    assert state.cur_batch is batch


# ---- the retained GLM-5 instance captures at startup, once --------------------

def test_retained_instance_captures_inside_the_probe_before_the_prefill_switch():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    assert worker.events == [
        "comm", "decode_build", "pool_sized",
        ("sync_counts", "startup_graph_capture"), ("bind_metadata", ()),
        # The decode JIT prewarm runs inside the startup capture, before
        # the graphs bake the kernels they replay.
        "jit_prewarm",
        "graph_setup", "pool_finalized",
        ("to_prefill", ExitMode.SUSPEND),
    ]
    assert worker._graph.decode_graph_captures == 1
    assert worker._graph.cuda_graph_manager is not None
    # No CUDA here: the capture still ran exactly once, and the flavor names why
    # it carries no value.
    assert worker._worker_lifecycle_engine.startup_probe.deployment[1]["flavor"] == st.FLAVOR_CAPTURE
    assert worker._worker_lifecycle_engine.startup_probe.deployment[1]["seam"] == st.SEAM_DEPLOYMENT_PREPARE
    assert worker._worker_lifecycle_engine.startup_probe.deployment[1]["unavailable"] == "CUDA is unavailable"


def test_first_two_decode_intervals_reuse_the_startup_graphs():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    _decode_interval(worker, max_rank_batch=3)
    _decode_interval(worker, max_rank_batch=8)
    assert worker._graph.setup_calls == 1
    assert worker._graph.decode_graph_captures == 1
    assert worker.events.count("graph_setup") == 1


def test_without_the_startup_capture_the_first_configure_would_capture():
    # Control for the test above: the trigger is live, so "no capture at the
    # first configure" is the startup capture's doing, not a dead trigger.
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    _set_decode_batch(worker, max_rank=3)
    assert worker._decode_graph_capture_needed_at_configure(has_queueing=False)


def test_real_setup_reentered_with_the_graphs_present_captures_nothing():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    _set_decode_batch(worker, local=0, max_rank=2)
    worker._warmup_cuda_graphs()
    assert worker._graph.setup_calls == 2
    assert worker._graph.decode_graph_captures == 1


def test_real_setup_refuses_to_recapture_a_torn_down_retained_instance():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    worker._graph.cuda_graph_manager = None
    worker._graph.whole_model_graph = False
    worker._graph.cuda_graph_adapter._whole_model_active = False
    worker._graph.cuda_graph_adapter._capture_attempted = False
    worker._graph.whole_model_segment = None
    # The reuse switch names the teardown first ...
    with pytest.raises(RuntimeError, match="tore down the captured decode graph state"):
        worker._graph.assert_state_kept("prefill->decode", rank=worker.rank)
    # ... and should a configure still reach the setup, it refuses to capture.
    _set_decode_batch(worker, max_rank=2)
    assert worker._decode_graph_capture_needed_at_configure(has_queueing=False)
    with pytest.raises(RuntimeError, match="its graphs are captured once per process"):
        worker._warmup_cuda_graphs()
    assert worker._graph.setup_calls == 2
    assert worker._graph.decode_graph_captures == 1


def test_capture_flavor_is_measured_on_the_default_lifecycle():
    cuda = FakeCuda()
    gathered = []

    def all_gather_object(out, local):
        gathered.append(local)
        out[:] = [local]

    worker = _worker(
        GLM5, retains_decode=True, graphs=True, cuda=cuda,
        dist=SimpleNamespace(is_initialized=lambda: True, all_gather_object=all_gather_object),
        probe_step=lambda padding_bsz: cuda.transient(16 * MiB),
    )
    original = worker._warmup_cuda_graphs

    def capture_with_footprint():
        cuda.transient(64 * MiB, reserved_growth=32 * MiB, external_growth=8 * MiB)
        original()

    worker._warmup_cuda_graphs = capture_with_footprint
    worker.prepare_deployment()
    eager, captured = worker._worker_lifecycle_engine.startup_probe.deployment
    assert len(gathered) == 1
    assert captured["flavor"] == st.FLAVOR_CAPTURE
    assert captured["seam"] == st.SEAM_DEPLOYMENT_PREPARE
    assert captured["padding_bsz"] == 8
    assert captured["unavailable"] is None
    assert captured["allocator_gib"] * st.GIB == 64 * MiB
    assert captured["external_gib"] * st.GIB == 8 * MiB
    assert eager["unavailable"] is None
    assert worker._graph.decode_graph_captures == 1


def test_a_requested_startup_capture_that_produces_no_graph_fails_the_startup():
    worker = _worker(GLM5, retains_decode=True, graphs=True, capture_produces_graphs=False)
    with pytest.raises(RuntimeError, match="startup decode graph capture"):
        worker.prepare_deployment()
    # The worker never reached the prefill switch, so it never reports ready.
    assert not any(isinstance(e, tuple) and e[0] == "to_prefill" for e in worker.events)


def test_the_seam_refuses_to_decide_outside_the_startup_decode_phase():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    with pytest.raises(RuntimeError, match="live decode phase"):
        worker._startup_decode_graph_capture(PhaseKey("prefill", "streamed", ()))


# ---- refusal matrix: no retained instance or no graphs -> today's behavior -----

@pytest.mark.parametrize(
    "model_name, retains_decode, graphs, exit_mode",
    [
        # GLM-5 rank that streams part of its routed experts: no held instance.
        (GLM5, False, True, ExitMode.RETIRE),
        # Build-always managers under --enable-cuda-graph.
        (GPT_OSS, False, True, ExitMode.RETIRE),
        (K25, False, True, ExitMode.RETIRE),
        # Eager deployments, retained or not.
        (GLM5, True, False, ExitMode.SUSPEND),
        (GPT_OSS, False, False, ExitMode.RETIRE),
    ],
)
def test_no_startup_capture_without_a_retained_instance_and_requested_graphs(
    model_name, retains_decode, graphs, exit_mode,
):
    worker = _worker(model_name, retains_decode=retains_decode, graphs=graphs)
    worker.prepare_deployment()
    assert worker.events == [
        "comm", "decode_build", "pool_sized", ("to_prefill", exit_mode),
    ]
    assert worker._graph.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0
    assert worker._graph.cuda_graph_manager is None
    assert worker._worker_lifecycle_engine.startup_probe.deployment[1] == st.StartupTransient.missing(
        st.FLAVOR_CAPTURE, st.SEAM_DEPLOYMENT_PREPARE, 8, NO_STARTUP_CAPTURE,
    ).as_dict()


@pytest.mark.parametrize("model_name", [GLM5, GPT_OSS])
def test_a_rebuilt_instance_keeps_capturing_at_its_first_decode_configure(model_name):
    # The lazy capture stays where it was for a manager that rebuilds its
    # decode instance: the first configure's trigger still fires.
    worker = _worker(model_name, retains_decode=False, graphs=True)
    worker.prepare_deployment()
    _set_decode_batch(worker, max_rank=3)
    assert worker._decode_graph_capture_needed_at_configure(has_queueing=False)


def test_a_manager_owned_ladder_captures_before_readiness_without_whole_model_graphs():
    # Kimi-K3's decode ladder comes from the planner, so the deployment
    # requests no whole-model graph; the manager keeps the instance and its
    # graphs across SUSPEND, so the capture still belongs before readiness.
    # The worker reaches it through the manager's decode prewarm and runs no
    # whole-model capture of its own.
    worker = _worker(K3, retains_decode=True, graphs=False,
                     manager_graphs_persist=True)
    worker.prepare_deployment()
    assert worker.events == [
        "comm", "decode_build", "pool_sized",
        ("sync_counts", "startup_graph_capture"), ("bind_metadata", ()),
        "jit_prewarm", ("to_prefill", ExitMode.SUSPEND),
    ]
    # The manager's prewarm IS the capture: the worker runs no whole-model
    # capture and its own counter stays at zero.
    assert worker._graph.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0


def test_a_manager_without_persistent_graphs_captures_nothing_at_startup():
    # Same model, streamed decode: the manager declines instance reuse, so
    # its graphs are rebuilt per decode configure and nothing is captured
    # before readiness.
    worker = _worker(K3, retains_decode=True, graphs=False,
                     manager_graphs_persist=False)
    worker.prepare_deployment()
    assert "jit_prewarm" not in worker.events
    assert worker._graph.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0


# ---- kernel compilation before readiness, with or without graphs ---------------

@pytest.mark.parametrize(
    "retains_decode, graphs, exit_mode",
    [
        # Eager deployment that keeps its decode instance.
        (True, False, ExitMode.SUSPEND),
        # Eager deployment that rebuilds it.
        (False, False, ExitMode.RETIRE),
        # Graphs requested, but the instance is rebuilt: no graph is captured
        # at startup, the kernels still compile there.
        (False, True, ExitMode.RETIRE),
    ],
)
def test_a_manager_whose_decode_prewarm_compiles_kernels_prewarms_before_readiness(
    retains_decode, graphs, exit_mode,
):
    worker = _worker(GLM5, retains_decode=retains_decode, graphs=graphs)
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker.prepare_deployment()
    assert worker.events == [
        "comm", "decode_build", "pool_sized",
        ("sync_counts", "startup_graph_capture"), ("bind_metadata", ()), "jit_prewarm",
        ("to_prefill", exit_mode),
    ]
    # Compiling kernels captures no graph.
    assert worker._graph.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0


def test_a_manager_without_the_declaration_still_prewarms_nothing_at_startup():
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    assert not getattr(worker.parallel_manager, "decode_prewarm_compiles_kernels", False)
    worker.prepare_deployment()
    assert "jit_prewarm" not in worker.events


def test_the_glm5_manager_declares_that_its_decode_prewarm_compiles_kernels():
    import ast
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / (
        "batchgen/models/glm/glm5/Parallel_Strategy_Manager.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    manager = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "GLM5ParallelStrategyManager")
    declared = {
        target.id: ast.literal_eval(node.value)
        for node in manager.body if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id == "decode_prewarm_compiles_kernels"
    }
    assert declared.get("decode_prewarm_compiles_kernels") is True
