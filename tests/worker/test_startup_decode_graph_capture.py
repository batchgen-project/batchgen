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
startup and graph-decision methods are compiled from ``batchgen/worker/engine/batchgen_worker.py``.
"""

from __future__ import annotations

import ast
import functools
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Callable, Optional

import pytest

import batchgen.cuda_graph as cuda_graph_module
from batchgen.worker.engine.composition_root import (
    any_cuda_graph_requested,
    get_wrapper_phase_bridge,
    should_warmup_decode_graphs_before_decode,
    whole_model_cuda_graph_requested,
)
from batchgen.config.cuda_graph_flag_policy import cli_enables_whole_model_graph
from batchgen.contracts import phase_state
from batchgen.cuda_graph import BatchSizeBucketing
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets
from batchgen.eventlog import process as eventlog_process
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.contracts.phase_lifecycle import ExitMode, PhaseEnterContext, PhaseKey
from batchgen.worker import startup_transient as st
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill_state import PrefillRuntimeState
from tests.unit.test_startup_transient import FakeCuda

_WORKER_SRC = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"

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
    "_prewarm_decode_jit",
    "_prewarm_decode_wave_jit",
    "_prewarm_startup_spec_graphs",
    "_transition_phase",
    "_require_resumable_instance",
    "_load_decode_model",
    "_assert_phase_switch_clean",
]


_DEFAULT_DUAL_TYPE = type("Dual", (), {})


def _load(cuda=None, dist=None, dual_type=_DEFAULT_DUAL_TYPE):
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
        "DualKVCacheCoordinator": dual_type,
        "os": os,
        "logging": logging,
        "Optional": Optional,
        "Callable": Callable,
        "torch": torch,
        "dist": dist or SimpleNamespace(is_initialized=lambda: False),
        "_startup_transient": st,
        "ExitMode": ExitMode,
        "PhaseEnterContext": PhaseEnterContext,
        "CapturedGraphOwner": CapturedGraphOwner,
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
    worker._spec_settings = None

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
            model_config=SimpleNamespace(num_hidden_layers=36),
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
    worker._kv_state = SimpleNamespace(gpu_paged_kv_cache_manager=worker._kv_capacity_engine.gpu_manager)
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
    assert not gathered  # Single-rank probes use the local measurements.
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


def test_speculative_startup_captures_through_runtime_and_counts_it():
    events = []
    class Dual:
        primary, auxiliary = object(), object()
    method = _load(dual_type=Dual)["_prewarm_startup_spec_graphs"]
    runtime = SimpleNamespace(
        prewarm_verify_graphs=lambda **kw: events.append(("capture", kw)) or True,
        has_captured_verify_graphs=True, release_verify_graphs=lambda: None,
    )
    worker = SimpleNamespace(
        _ensure_spec_runtime=lambda: events.append("ensure"), _spec_runtime=runtime,
        parallel_manager=SimpleNamespace(),
        _kv_state=SimpleNamespace(gpu_paged_kv_cache_manager=Dual()), model_context_length=128,
        _bind_decode_graph_config_metadata=lambda rows: events.append(("bind", rows)),
        _graph=SimpleNamespace(record_capture=lambda owner: events.append(owner.name)))
    method(worker)
    assert events == ["ensure", ("bind", []), ("capture", dict(
        primary=Dual.primary, auxiliary=Dual.auxiliary, max_seqlen=128)), "spec_runtime.verify"]


def test_speculative_lifecycle_selects_only_verify_startup_capture():
    worker = _worker(K3, retains_decode=True, graphs=False)
    worker._spec_settings = object()
    worker._load_decode_model(comm=worker._rank_sync_engine.comm)
    capture = worker._startup_decode_graph_capture(worker._desired_phase_key("prefill"))
    assert capture.func == worker._prewarm_startup_spec_graphs
    assert capture.keywords == {"can_suspend": True}


@pytest.mark.parametrize("captured", [None, False])
def test_speculative_eager_verify_allows_retire_after_startup_jit(captured):
    worker = _worker(K3, retains_decode=False, graphs=True)
    worker._spec_settings = object()
    worker._ensure_spec_runtime = lambda: worker.events.append("ensure")
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker.parallel_manager.verify_graphs_requested = False
    worker._spec_runtime = SimpleNamespace(
        prewarm_verify_graphs=lambda **kw: worker.events.append("verify") or captured,
    )
    worker.prepare_deployment()
    assert worker.events.index("ensure") < worker.events.index("jit_prewarm") < worker.events.index("verify")
    assert worker.events[-1] == ("to_prefill", ExitMode.RETIRE)
    assert worker._graph.decode_graph_captures == 0


@pytest.mark.parametrize("manager_requested", [True, False])
def test_speculative_verify_graphs_refuse_retire_before_readiness(manager_requested):
    worker = _worker(K3, retains_decode=False, graphs=False)
    worker._spec_settings = object()
    worker._ensure_spec_runtime = lambda: None
    worker.parallel_manager.verify_graphs_requested = manager_requested
    worker.parallel_manager.decode_prewarm_compiles_kernels = manager_requested
    worker._prewarm_startup_decode_jit = lambda: pytest.fail("unexpected startup JIT prewarm")
    events = []
    worker._spec_runtime = SimpleNamespace(
        prewarm_verify_graphs=lambda **kw: events.append("capture") or True,
        release_verify_graphs=lambda: events.append("release"),
    )
    with pytest.raises(RuntimeError, match="speculative verify graphs require a resumable decode instance"):
        worker.prepare_deployment()
    assert events == ([] if manager_requested else ["capture", "release"])
    assert "jit_prewarm" not in worker.events
    assert worker._graph.decode_graph_captures == 0


@pytest.mark.parametrize("manager_requested", [False, True])
def test_speculative_decode_wave_skips_vanilla_graphs(manager_requested):
    worker = _worker(K3, retains_decode=True, graphs=True)
    worker._spec_settings = object()
    worker.parallel_manager.verify_graphs_requested = manager_requested
    del worker._prewarm_decode_jit
    worker.parallel_manager.prewarm_decode_graphs = lambda *a, **kw: worker.events.append("prewarm")
    # Exercise the callback wired into wave configuration, including its choice of helper.
    configure, = (
        node for node in ast.walk(ast.parse(_WORKER_SRC.read_text()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        and node.func.id == "configure_decode_wave_local_rows_and_graphs"
    )
    callback = next(kw.value for kw in configure.keywords if kw.arg == "prewarm_decode_jit")
    getattr(worker, callback.attr)()
    assert worker.events == (["prewarm"] if manager_requested else [])
    for has_queueing in (False, True):
        assert not worker._decode_graph_capture_needed_at_configure(has_queueing)


def test_speculative_startup_captures_manager_verify_ladder_when_runtime_declines():
    events = []
    class Dual:
        primary, auxiliary = object(), object()
    methods = _load(dual_type=Dual)
    runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: events.append(("runtime", kw)) or None)
    pm = SimpleNamespace(verify_graphs_requested=True, has_captured_verify_graphs=True,
                         release_verify_graphs=lambda: None)
    worker = SimpleNamespace(
        _ensure_spec_runtime=lambda: events.append("ensure"),
        _spec_runtime=runtime,
        _kv_state=SimpleNamespace(gpu_paged_kv_cache_manager=Dual()),
        model_context_length=128,
        parallel_manager=pm,
        _bind_decode_graph_config_metadata=lambda rows: events.append(("bind", rows)),
        _prewarm_startup_decode_jit=lambda: events.append("manager_prewarm"),
        _graph=SimpleNamespace(record_capture=lambda owner: events.append(owner.name)),
    )
    methods["_prewarm_startup_spec_graphs"](worker)
    assert events == [
        "ensure",
        ("bind", []),
        ("runtime", dict(primary=Dual.primary, auxiliary=Dual.auxiliary, max_seqlen=128)),
        "manager_prewarm",
        "parallel_manager.verify",
    ]


@pytest.mark.parametrize("runtime_graphs,manager_graphs", [(False, False), (True, False), (False, True), (True, True)])
def test_speculative_geometry_prewarm_completes_before_readiness(runtime_graphs, manager_graphs):
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker._spec_settings = object()
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker._ensure_spec_runtime = lambda: None
    worker.parallel_manager.verify_graphs_requested = manager_graphs
    worker.parallel_manager.has_captured_verify_graphs = manager_graphs
    worker.parallel_manager.release_verify_graphs = lambda: None
    worker._spec_runtime = SimpleNamespace(
        prewarm_verify_graphs=lambda **kw: worker.events.append("verify_prewarm") or runtime_graphs,
        has_captured_verify_graphs=runtime_graphs, release_verify_graphs=lambda: None,
    )
    # Use the same geometry hook as vanilla, including the manager invocation.
    worker._prewarm_decode_jit = type(worker)._prewarm_decode_jit.__get__(worker)
    worker.parallel_manager.prewarm_decode_graphs = lambda manager, **kw: worker.events.append(
        ("geometry_prewarm", manager, kw, worker._decode_state.current_decode_max_rank_batch_size))
    worker.prepare_deployment()
    worker.events.append("ready")
    geometry = [event for event in worker.events if isinstance(event, tuple) and event[0] == "geometry_prewarm"]
    assert geometry == [("geometry_prewarm", worker._kv_capacity_engine.gpu_manager, {"decode_buckets": None}, 1)]
    assert worker.events.index(geometry[0]) < worker.events.index("verify_prewarm") < worker.events.index("ready")
    assert worker._graph.decode_graph_captures == int(runtime_graphs) + int(manager_graphs)


@pytest.mark.parametrize("result", [False, 0.0, None, True])
def test_startup_prewarm_rejects_only_explicit_false(result):
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker._spec_settings = object()
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker.parallel_manager.prewarm_decode_graphs = lambda *a, **kw: result
    worker._ensure_spec_runtime = lambda: None
    worker._spec_runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: worker.events.append("verify"))
    worker._prewarm_decode_jit = type(worker)._prewarm_decode_jit.__get__(worker)
    if result is False:
        with pytest.raises(RuntimeError, match="startup decode JIT prewarm reported incomplete/failure"):
            worker.prepare_deployment()
            worker.events.append("ready")
        assert "ready" not in worker.events and "verify" not in worker.events
    else:
        worker.prepare_deployment()
        worker.events.append("ready")
        assert worker.events.index("verify") < worker.events.index("ready")


def test_speculative_startup_requires_bound_gpu_manager():
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker._spec_settings = object()
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker._ensure_spec_runtime = lambda: None
    worker._kv_capacity_engine.gpu_manager = None
    with pytest.raises(RuntimeError, match="startup decode JIT prewarm requires a bound GPU KV manager"):
        worker.prepare_deployment()
        worker.events.append("ready")
    assert "ready" not in worker.events and "jit_prewarm" not in worker.events


@pytest.mark.parametrize("compiles_kernels", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_startup_respects_graph_optional_manager_prewarm_contract(compiles_kernels, raises):
    worker = _worker(K3, retains_decode=True, graphs=False, manager_graphs_persist=True)
    worker.parallel_manager.decode_prewarm_compiles_kernels = compiles_kernels
    error = RuntimeError("required prewarm failed")

    def prewarm(*args, **kwargs):
        worker.events.append("prewarm")
        if raises:
            raise error
        return False

    worker.parallel_manager.prewarm_decode_graphs = prewarm
    worker._prewarm_decode_jit = type(worker)._prewarm_decode_jit.__get__(worker)
    if compiles_kernels or raises:
        with pytest.raises(RuntimeError) as exc:
            worker.prepare_deployment()
            worker.events.append("ready")
        if raises:
            assert exc.value is error
        else:
            assert "prewarm reported incomplete/failure" in str(exc.value)
        assert "ready" not in worker.events
        assert not any(isinstance(e, tuple) and e[0] == "to_prefill" for e in worker.events)
    else:
        worker.prepare_deployment()
        worker.events.append("ready")
        assert worker.events.index("prewarm") < worker.events.index("ready")


@pytest.mark.parametrize("state", ["decode_cache", "geometry_cache", "geometry_error",
                                   "decode_weights_missing", "geometry_weights_missing", "raises"])
def test_glm5_real_manager_completion_or_failure_controls_startup(monkeypatch, state):
    from tests.unit.test_glm5_triton_prewarm import glm5_prewarm_harness

    h = glm5_prewarm_harness(monkeypatch)
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker._spec_settings = object()
    worker._ensure_spec_runtime = lambda: None
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker._spec_runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: worker.events.append("verify"))
    worker._prewarm_decode_jit = type(worker)._prewarm_decode_jit.__get__(worker)
    worker.parallel_manager.prewarm_decode_graphs = h.manager.prewarm_decode_graphs
    if state.startswith("decode_"):
        worker.parallel_manager.prewarm_decode_graphs = lambda *a, **kw: h.manager._prewarm_triton_kernels(h.tp.PHASE_DECODE)
    if state == "decode_cache":
        h.tp._DONE_PHASES.add(h.tp.PHASE_DECODE)
    elif state == "geometry_cache":
        monkeypatch.setattr(h.tp, "_GEOMETRY_KEY", h.geometry.key())
    elif state == "geometry_error":
        h.tp.decode_geometry.side_effect = h.tp.Glm5PrewarmGeometryError("invalid startup geometry")
    elif state.endswith("weights_missing"):
        h.tp.decode_weights.return_value = None
    else:
        def fail(*a, **kw):
            raise RuntimeError("manager compilation failed")
        worker.parallel_manager.prewarm_decode_graphs = fail
    if state.endswith("cache"):
        worker.prepare_deployment()
        worker.events.append("ready")
        assert worker.events.index("verify") < worker.events.index("ready")
    else:
        expected = (h.tp.Glm5PrewarmGeometryError if state == "geometry_error" else
                    h.tp.Glm5PrewarmIncompleteError if state.endswith("weights_missing") else RuntimeError)
        with pytest.raises(expected):
            worker.prepare_deployment()
            worker.events.append("ready")
        assert "ready" not in worker.events and "verify" not in worker.events
    h.run.assert_not_called()


@pytest.mark.parametrize("prepared", [True, False])
def test_multirank_probe_forward_failure_propagates_before_capture(monkeypatch, prepared):
    from tests.unit.test_kimilinear_startup_probe import _build_probe_manager

    manager, slots, _, _ = _build_probe_manager(monkeypatch)
    initial_slots = slots.snapshot()
    manager.world_size, manager._comm = 2, object()
    events = []

    def forward():
        events.append("forward")
        raise RuntimeError("injected collective failure")

    manager.model.probe_recorder = forward
    dist = SimpleNamespace(is_initialized=lambda: True)
    worker = _worker(K3, retains_decode=True, graphs=True, cuda=FakeCuda(), dist=dist)
    worker.world_size = 2
    worker._phase_runtime.update_phase_state(phase="decode", decode_padding_bsz=4)
    worker.parallel_manager = manager if prepared else SimpleNamespace(
        startup_decode_probe_step=manager.startup_decode_probe_step)

    def consensus(local_error, *, world_size, group=None):
        assert local_error is None and world_size == 2
        events.append("consensus")

    monkeypatch.setattr(st, "probe_prepare_consensus", consensus)
    with pytest.raises(RuntimeError, match="injected collective failure"):
        worker._probe_startup_transient(seam="startup", capture=lambda: events.append("capture"))
    assert events == (["consensus", "forward"] if prepared else ["forward"])
    assert slots.snapshot() == initial_slots
    assert worker._worker_lifecycle_engine.startup_probe.deployment is None


@pytest.mark.parametrize("refused", [False, True])
def test_probe_publishes_before_paused_root_handler(monkeypatch, caplog, refused):
    from batchgen.ops.attention.mla import sparse_dispatch
    from tests.models.test_kimi_verify_graph import graph_fixture
    from tests.unit.test_glm5_startup_probe import glm_moe_first_gather

    runner = graph_fixture(monkeypatch).runner
    runner.prepare_capture()
    glm_forward = glm_moe_first_gather(monkeypatch)
    monkeypatch.setattr(sparse_dispatch, "_ANNOUNCED", set())
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "fa3")
    query = SimpleNamespace(shape=(1, 1, 2, 4))
    rows = SimpleNamespace(shape=(1, 3))

    def warmup(buckets):
        sparse_dispatch._announce("decode", query, rows)
        glm_forward()

    monkeypatch.setattr(runner.graphs, "warmup_and_capture_buckets", warmup)
    captured, gather_done, paused, unblock = Event(), Event(), Event(), Event()
    world, gloo = object(), object()
    groups = []

    def new_group(*, backend):
        groups.append(backend)
        return gloo

    def gather(out, payload, *, group):
        assert group is gloo
        out[:] = [payload, payload]
        if isinstance(payload, list):
            assert captured.is_set()
            gather_done.set()

    dist = SimpleNamespace(
        is_initialized=lambda: True, group=SimpleNamespace(WORLD=world), new_group=new_group,
        get_backend=lambda group: "nccl" if group is world else "gloo", all_gather_object=gather,
    )
    monkeypatch.setattr(st, "dist", dist)
    monkeypatch.setattr(st, "_probe_gloo_group", None)
    cuda = FakeCuda()
    peaks = iter((0, 0, 4 * MiB))

    @contextmanager
    def prepare(padding_bsz):
        if refused:
            raise RuntimeError("local preparation refused")
        yield lambda: cuda.transient(next(peaks))

    def capture():
        logging.info("CUDA graph bucket sizes: [1, 2, 4]")
        runner.capture()
        runner.log_capture_summary()
        captured.set()

    worker = _worker(K3, retains_decode=True, graphs=True, cuda=cuda, dist=dist)
    worker.world_size = 2
    worker._phase_runtime.update_phase_state(phase="decode", decode_padding_bsz=4)
    worker.parallel_manager.prepare_startup_decode_probe = prepare
    records = []

    class PausedHandler(logging.Handler):
        def emit(self, record):
            records.append((record, gather_done.is_set()))
            paused.set()
            unblock.wait()

    caplog.set_level(logging.INFO)
    root = logging.getLogger()
    handler = PausedHandler()
    root.addHandler(handler)
    try:
        with ThreadPoolExecutor(max_workers=1) as thread:
            task = thread.submit(worker._probe_startup_transient, seam="startup", capture=capture)
            try:
                assert gather_done.wait(timeout=2.0)
                assert paused.wait(timeout=2.0)
                assert captured.is_set()
                task.result(timeout=2.0)
                eager, graph = worker._worker_lifecycle_engine.startup_probe.deployment
                assert (eager["unavailable"] is not None) == refused
                assert graph["unavailable"] is None
            finally:
                unblock.set()
            assert eventlog_process.wait_deferred_startup_log_flushes()
    finally:
        root.removeHandler(handler)

    assert groups == ["gloo"]
    assert all(after_gather for _, after_gather in records)
    diagnostic, buckets, sparse, glm, pool, memory, rank, deployment = [r.getMessage() for r, _ in records]
    if refused:
        assert "rank 0: probe prepare failed (RuntimeError)" in diagnostic
        assert "local_trace=" in diagnostic and ":prepare)" in diagnostic
        assert records[0][0].exc_info is None
    else:
        assert "eager probe is not deterministic" in diagnostic
    assert buckets == "CUDA graph bucket sizes: [1, 2, 4]"
    assert sparse.startswith("[sparse-mla] first sparse decode")
    assert glm.startswith("[Glm5MoE] HOT PATH: dispatch_scatter_ragged")
    assert pool.startswith("K3MoEGraphBufferPool: allocated")
    assert memory.startswith("Kimi verify graph memory:")
    assert rank.startswith("[STARTUP_TRANSIENT] rank=0 ")
    assert deployment.startswith("[STARTUP_TRANSIENT] deployment ")


def test_probe_prepare_consensus_reuses_cpu_group_with_nccl_default(monkeypatch):
    world, gloo = object(), object()
    creations = []
    gathers = []

    def new_group(*, backend):
        creations.append(backend)
        return gloo

    def gather(output, tag, *, group):
        assert group is gloo
        gathers.append(tag)
        output[:] = [tag, None, "probe prepare failed (RuntimeError)"]

    monkeypatch.setattr(st, "_probe_gloo_group", None)
    monkeypatch.setattr(st, "dist", SimpleNamespace(
        is_initialized=lambda: True, group=SimpleNamespace(WORLD=world), new_group=new_group,
        get_backend=lambda group: "gloo" if group is gloo else "nccl", all_gather_object=gather,
    ))
    tag = "probe prepare failed (OutOfMemoryError)"
    for group in (None, None, gloo):
        assert st.probe_prepare_consensus(tag, world_size=3, group=group) == (
            f"rank 0: {tag}; rank 2: probe prepare failed (RuntimeError)")
    with pytest.raises(RuntimeError, match="CPU/Gloo"):
        st.probe_prepare_consensus(None, world_size=3, group=world)
    assert creations == ["gloo"] and gathers == [tag] * 3


def _run_model_probe_rank(rank, rendezvous, model_name):
    from datetime import timedelta

    import torch.distributed as dist

    from tests.unit.test_glm5_startup_probe import (
        _build_probe_manager as glm_manager,
    )
    from tests.unit.test_gptoss_startup_probe import (
        _build_probe_manager as gpt_manager,
    )

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        with pytest.MonkeyPatch.context() as patch:
            if model_name == GLM5:
                manager, model, moes = glm_manager(patch, cap=2, world_size=2, comm=object())
                moes[0].enable_ep_offloading = rank == 1
            else:
                manager, calls, _, layer, graph, _, _ = gpt_manager(patch, k=3, world_size=2)
                if rank == 1:
                    layer.mlp.non_persistent_expert_indices = [0]

            worker = _worker(model_name, retains_decode=True, graphs=True, cuda=FakeCuda(), dist=dist)
            worker.parallel_manager = manager
            worker.rank, worker.world_size = rank, 2
            worker._phase_runtime.update_phase_state(phase="decode", decode_padding_bsz=2)
            captures = []

            def capture():
                captures.append(True)

            worker._probe_startup_transient(seam="startup", capture=capture)
            eager, captured = worker._worker_lifecycle_engine.startup_probe.deployment
            assert eager["unavailable"] == "rank 1: probe prepare failed (StartupDecodeProbeError)"
            assert eager["allocator_gib"] is None
            assert captured["unavailable"] is None and captures == [True]

            if model_name == GLM5:
                assert model.calls == 0
                assert "_gate_decode" not in moes[0].__dict__
                moes[0].enable_ep_offloading = False
            else:
                assert not calls and layer.cuda_graph_manager is graph
                layer.mlp.non_persistent_expert_indices = []

            worker._probe_startup_transient(seam="startup", capture=capture)
            assert worker._worker_lifecycle_engine.startup_probe.deployment[0]["unavailable"] is None
            assert (model.calls if model_name == GLM5 else len(calls)) == 3

            def fail_forward(*args, **kwargs):
                raise RuntimeError("injected EP forward failure")

            if model_name == GLM5:
                model.probe_recorder = fail_forward
            else:
                patch.setattr(manager.model, "forward", fail_forward)
            worker._worker_lifecycle_engine.startup_probe = st.StartupProbe()
            with pytest.raises(RuntimeError, match="injected EP forward failure"):
                worker._probe_startup_transient(seam="startup", capture=capture)
            assert worker._worker_lifecycle_engine.startup_probe.deployment is None and captures == [True, True]
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("model_name", [GLM5, GPT_OSS])
def test_model_probe_negotiates_prepare_but_propagates_forward_failure(tmp_path, model_name):
    from torch.multiprocessing import spawn

    spawn(_run_model_probe_rank, args=((tmp_path / "rendezvous").as_uri(), model_name), nprocs=2)


def test_cold_loggers_do_not_block_capture_or_gloo_gather(monkeypatch, caplog):
    from batchgen.cuda_graph import graph_manager

    gloo = object()
    captured, gathered, held, release = Event(), Event(), Event(), Event()

    def gather(out, local, *, group):
        assert group is gloo and captured.is_set()
        out[:] = [local, local]
        gathered.set()

    dist = SimpleNamespace(is_initialized=lambda: True, group=SimpleNamespace(WORLD=gloo),
                           get_backend=lambda group: "gloo", all_gather_object=gather)
    monkeypatch.setattr(st, "dist", dist)
    worker = _worker(K3, retains_decode=True, graphs=True, cuda=FakeCuda(), dist=dist)
    worker.world_size = 2
    worker._phase_runtime.update_phase_state(phase="decode", decode_padding_bsz=4)
    monkeypatch.setattr(graph_manager.torch.cuda, "graph_pool_handle", lambda: None)
    manager = graph_manager.CUDAGraphManager(BatchSizeBucketing([1]))
    manager.register_segment("test", object())
    monkeypatch.setattr(manager, "_capture_one", lambda *args, **kwargs: None)
    child = logging.getLogger("batchgen.test.cold_startup")
    caplog.set_level(logging.INFO)
    graph_manager.logger._cache.clear()
    child._cache.clear()

    def capture():
        manager.warmup_and_capture_all()
        child.info("uninstrumented capture")
        captured.set()

    def hold_lock():
        logging._acquireLock()
        try:
            held.set()
            release.wait()
        finally:
            logging._releaseLock()

    with ThreadPoolExecutor(max_workers=2) as threads:
        holder = threads.submit(hold_lock)
        try:
            assert held.wait(2)
            task = threads.submit(worker._probe_startup_transient, seam="startup", capture=capture)
            task.result(timeout=2)
            assert captured.is_set() and gathered.is_set() and not holder.done()
        finally:
            release.set()
            assert eventlog_process.wait_deferred_startup_log_flushes()

    graph, uninstrumented, rank, deployment = caplog.messages
    assert graph == "CUDA graph capture [█] 1/1 BS=1"
    assert uninstrumented == "uninstrumented capture"
    assert rank.startswith("[STARTUP_TRANSIENT] rank=0 ")
    assert deployment.startswith("[STARTUP_TRANSIENT] deployment ")


@pytest.mark.parametrize("provider", ["kimi", "hy4"])
def test_verify_owner_survives_real_phase_transitions(monkeypatch, provider):
    """Run the worker's deployment, phase switch and resume checks on CPU."""
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import HyV4ParallelStrategyManager
    from batchgen.speculative.serving import ServingSpecRuntime

    worker = _worker(K3 if provider == "kimi" else "HY4", retains_decode=True, graphs=False)
    del worker._transition_phase, worker._load_decode_model
    worker._spec_settings = object()
    worker._ensure_spec_runtime = lambda: None
    worker._require_server_prefill_moe_mode = lambda key: None
    worker._request_phase_instance_reuse = lambda: True
    worker._prepare_phase_exit = lambda live, desired: None
    worker.init_nvshmem = lambda: None
    worker._prefill_engine = SimpleNamespace(bind_runtime=lambda **kw: None)
    worker._cross_transport = SimpleNamespace(set_weight_copy_task=lambda task: None)
    worker._install_decode_weight_copy_queue = lambda: None
    worker._assert_decode_attention_weights_registered = lambda: None
    worker._step_observability_engine._log_phase_memory_ledger = lambda *a, **kw: None
    worker._step_observability_engine._log_decode_parameter_residency = lambda *a, **kw: None
    worker._destroy_gpu_paged_kv_cache = lambda: None
    kv = worker._kv_capacity_engine
    kv._release_suspended_decode_kv_pool = lambda **kw: worker.events.append("suspend")
    kv._remap_reused_kv_pool = lambda **kw: worker.events.append("resume")
    kv._assert_kv_region_released = lambda *a, **kw: worker.events.append("released")
    kv._assert_kv_region_mapped = lambda *a, **kw: worker.events.append("mapped")

    class Manager:
        decode_experts_resident = False
        held = set()

        def holds_instance(self, phase):
            return phase in self.held

        def phase_enter(self, key, context):
            self.held.add(key.phase)
            self.decode_experts_resident = key.phase == "decode"
            return object(), {}

        def phase_exit(self, key, mode):
            assert mode is ExitMode.SUSPEND
            self.decode_experts_resident = False

    if provider == "kimi":
        import torch
        from tests.models.test_kimi_verify_graph import capture_graph, graph_fixture

        f = graph_fixture(monkeypatch)
        runtime = ServingSpecRuntime.__new__(ServingSpecRuntime)
        runtime.interface = f.interface

        def prewarm(**kwargs):
            with torch.no_grad():
                capture_graph(f.runner)
            f.interface.verify_graph = f.runner
            return True

        runtime.prewarm_verify_graphs = prewarm
        worker._spec_runtime = runtime
        worker.parallel_manager = Manager()
        release = runtime.release_verify_graphs
        name = "spec_runtime.verify"
    else:
        class HyManager(Manager):
            verify_graphs_requested = HyV4ParallelStrategyManager.verify_graphs_requested
            has_captured_verify_graphs = HyV4ParallelStrategyManager.has_captured_verify_graphs
            release_verify_graphs = HyV4ParallelStrategyManager.release_verify_graphs

        from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph

        ladder = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
        ladder.device = SimpleNamespace(type="cpu")
        ladder.verify_enabled = True
        ladder._ladder_captured = False
        ladder._graph_manager = None
        ladder._statics, ladder._row_maps = {}, {}
        ladder._primary_k_caches, ladder._aux_k_caches = {}, {}
        worker.parallel_manager = HyManager()
        worker.parallel_manager._decode_graph = ladder
        worker._spec_runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: False)
        worker._prewarm_decode_jit = lambda: setattr(ladder, "_ladder_captured", True)
        release = ladder.release
        name = "parallel_manager.verify"

    worker.prepare_deployment()
    prefill = worker._desired_phase_key("prefill")
    assert worker._phase_runtime.live_phase_key == prefill
    worker._load_decode_model()
    worker._transition_phase(prefill)
    worker._load_decode_model()
    assert worker.events.count("mapped") == worker.events.count("released") == 2
    assert worker._graph.decode_graph_captures == 1
    assert worker._graph.live_graph_owners() == (name,)
    release()
    if provider == "hy4":
        assert ladder.verify_enabled and not ladder.ladder_captured
    assert not worker._graph.state_present()
    with pytest.raises(RuntimeError, match=f"decode->prefill.*{name}"):
        worker._transition_phase(prefill)
    worker._graph.release_decode_instance()
    worker._graph.assert_no_live_graphs("retire", rank=0)
    if provider == "hy4":
        assert worker.parallel_manager._decode_graph is None
