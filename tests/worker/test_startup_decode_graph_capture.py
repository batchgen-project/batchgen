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

The worker module cannot be imported on a CPU-only machine, so its methods
are compiled from the real source (``tests.worker_method_source``).
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Event
from types import SimpleNamespace
from typing import Callable, Optional

import pytest

import batchgen.cuda_graph as cuda_graph_module
from batchgen.config.cuda_graph_flag_policy import (
    any_cuda_graph_requested,
    cli_enables_whole_model_graph,
    should_warmup_decode_graphs_before_decode,
    whole_model_cuda_graph_requested,
)
from batchgen.cuda_graph import BatchSizeBucketing
from batchgen.eventlog import process as eventlog_process
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets
from batchgen.models.wrappers import AttnWrapperBase
from batchgen.phase_lifecycle import ExitMode, PhaseKey
from batchgen.worker import startup_transient as st
from tests.unit.test_startup_transient import FakeCuda
from tests.worker.worker_fakes import make_graph_state
from tests.worker_method_source import load_worker_methods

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
    "_decode_graph_state_present",
    "_assert_decode_graph_state_kept",
    "_warmup_cuda_graphs",
    "_setup_cuda_graphs",
    "_decode_graph_capture_needed_at_configure",
    "_assert_decode_graph_capture_allowed",
    "_record_decode_graph_capture",
    "_whole_model_decode_graphs_requested",
    "_manager_decode_graphs_persist",
    "_manager_verify_graphs_persist",
    "_manager_decode_prewarm_compiles_kernels",
    "_prewarm_startup_decode_jit",
    "_prewarm_startup_spec_graphs",
]


def _load(cuda=None, dist=None):
    torch = SimpleNamespace(cuda=cuda if cuda is not None else SimpleNamespace())
    torch.cuda.is_available = lambda: cuda is not None
    return load_worker_methods(_METHOD_NAMES, {
        "os": os,
        "logging": logging,
        "Optional": Optional,
        "Callable": Callable,
        "torch": torch,
        "dist": dist or SimpleNamespace(is_initialized=lambda: False),
        "_startup_transient": st,
        "ExitMode": ExitMode,
        "PhaseKey": PhaseKey,
        "AttnWrapperBase": AttnWrapperBase,
        "DualKVCacheCoordinator": type("DualKVCacheCoordinator", (), {}),
        "post_readiness": SimpleNamespace(GRAPH_CAPTURE="graph_capture", record=lambda *args: None),
        "any_cuda_graph_requested": any_cuda_graph_requested,
        "cli_enables_whole_model_graph": cli_enables_whole_model_graph,
        "should_warmup_decode_graphs_before_decode": (
            should_warmup_decode_graphs_before_decode
        ),
        "whole_model_cuda_graph_requested": whole_model_cuda_graph_requested,
        "check_decode_width_within_buckets": check_decode_width_within_buckets,
    })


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


def _record_capture(worker, gpu_manager):
    """What the real whole-model capture tail of ``_setup_cuda_graphs`` leaves
    set once its ladder is captured (manager, flags, signature, counter)."""
    bucketing = BatchSizeBucketing(BUCKETS)
    worker._graph.cuda_graph_manager = FakeGraphManager(bucketing)
    worker._graph.whole_model_graph = True
    worker._graph.whole_model_bucketing = bucketing
    worker._graph.whole_model_segment = SimpleNamespace(max_seqlen=1 << 17)
    adapter = worker._graph.cuda_graph_adapter
    if adapter is not None:
        adapter._whole_model_active = True
        adapter._capture_attempted = True
        adapter._table_sig = ("page-tables", None)
        adapter._ctx = SimpleNamespace(max_seqlen_cap=1 << 17)
    worker._graph.decode_graph_captures += 1


def _worker(model_name, *, retains_decode, graphs, cuda=None, dist=None,
            capture_produces_graphs=True, probe_step=None,
            manager_graphs_persist=False):
    """A worker whose startup and graph-decision methods are the real ones.

    ``_setup_cuda_graphs`` is a spy: its first call records what the real
    capture tail leaves behind; every later call runs the REAL method, which
    must never capture again for a retained instance.
    """
    methods = _load(cuda=cuda, dist=dist)
    events = []
    real_setup = methods.pop("_setup_cuda_graphs")
    Worker = type("Worker", (), {
        **methods,
        "startup_transient": property(
            lambda self: self._startup_probe.deployment,
            lambda self, value: setattr(self._startup_probe, "deployment", value),
        ),
    })
    worker = Worker()
    worker._spec_settings = None

    def unexpected_capture_helper(*args, **kwargs):
        raise AssertionError("retained-instance setup must return or refuse before calling capture helpers")

    def setup(gpu_manager):
        worker.setup_calls += 1
        events.append("graph_setup")
        if worker.setup_calls == 1:
            if capture_produces_graphs:
                _record_capture(worker, gpu_manager)
            return
        real_setup(worker, gpu_manager)

    def load_decode_model(comm=None):
        events.append("decode_build")
        # The decode key derives its mode from the one server constant, the
        # same value every prefill key carries: no per-entry priming exists,
        # so no entry order can turn the resumable exit into RETIRE.
        worker._live_phase_key = worker._desired_phase_key("decode")
        worker._phase = "decode"
        worker._decode_padding_bsz = 8

    def transition(key):
        # The real _transition_phase asks the same exit-mode question.
        events.append(("to_prefill", worker._phase_exit_mode(worker._live_phase_key, key)))
        worker._live_phase_key = key

    def sync_counts(batch, *, reason):
        events.append(("sync_counts", reason))
        worker._current_decode_local_batch_size = len(batch)
        worker._current_decode_max_rank_batch_size = 0

    graph_state = make_graph_state()
    if "glm" in model_name.lower():
        from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter
        adapter = Glm5CudaGraphAdapter(
            model_config=SimpleNamespace(num_hidden_layers=36),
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
        from batchgen.models.openai.gpt_oss_120b.cuda_graph_adapter import GptOssCudaGraphAdapter
        graph_state.cuda_graph_adapter = GptOssCudaGraphAdapter(
            model_config=SimpleNamespace(num_hidden_layers=36),
            engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=graphs)),
            world_size=1,
            rank=0,
        )

    worker.__dict__.update(
        rank=0, local_rank=0, world_size=1, comm=object(), model_name=model_name,
        args=SimpleNamespace(
            enable_cuda_graph=graphs, disable_cuda_graphs=not graphs,
            cuda_graph_max_bucket_size=8, cuda_graph_num_buckets=4,
        ),
        engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(enable_cuda_graphs=graphs)),
        parallel_manager=Manager(retains_decode, probe_step=probe_step,
                                 graphs_persist=manager_graphs_persist),
        torch_device="cpu", model_context_length=4096, _startup_probe=st.StartupProbe(),
        enable_prefix_cache=False,
        _core_initialized=True, _live_phase_key=None, _phase=None,
        _decode_padding_bsz=None,
        _decode_graph_ladder_logged=True,
        # S2: the decode-graph state is GraphRuntime's (its defaults are the
        # former None/False/0/set() fixtures).
        _graph=graph_state,
        _criticality_probe_recapture=False,
        _current_decode_local_batch_size=0, _current_decode_max_rank_batch_size=0,
        setup_calls=0, events=events,
        _startup_phase=lambda name: nullcontext(),
        _ensure_pynccl_communicator=lambda: events.append("comm"),
        _persistent_phase_enabled=lambda: False,
        # Startup resolves the empty wave's debug flags before the key.
        _begin_prefill_wave=lambda uuids: None,
        _desired_phase_key=lambda phase, wave_uuids=(): PhaseKey(phase, "streamed", ()),
        _load_decode_model=load_decode_model,
        _init_gpu_kv_with_actual_size=lambda: events.append("pool_sized"),
        _transition_phase=transition,
        set_phase=lambda phase: setattr(worker, "_phase", phase),
        _install_prefill_weight_copy_pipeline=lambda flag: None,
        _sync_decode_moe_rank_counts=sync_counts,
        _bind_decode_attention_metadata_for_graph_config=(
            lambda batch: events.append(("bind_metadata", tuple(batch)))),
        _prewarm_decode_jit=lambda: events.append("jit_prewarm"),
        _get_cuda_graph_gpu_manager=lambda: object(),
        _finalize_gpu_kv_pool_after_capture=lambda gpu_manager: events.append("pool_finalized"),
        _setup_cuda_graphs=setup,
        model_config=SimpleNamespace(num_hidden_layers=36),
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


def _decode_interval(worker, *, max_rank_batch):
    """One decode configure of the reuse lifecycle, as generate() runs it:
    the reuse switch asserts the graphs survived, then the real warmup
    trigger decides whether this configure captures."""
    worker._assert_decode_graph_state_kept("prefill->decode")
    worker._current_decode_local_batch_size = max_rank_batch
    worker._current_decode_max_rank_batch_size = max_rank_batch
    if worker._decode_graph_capture_needed_at_configure(has_queueing=False):
        worker._warmup_cuda_graphs()


@pytest.fixture(autouse=True)
def _attention_statics(monkeypatch):
    ps = AttnWrapperBase.current_phase_state()
    monkeypatch.setattr(ps, "max_seqlen", 512, raising=False)
    monkeypatch.setattr(ps, "cur_batch", [], raising=False)
    monkeypatch.setattr(cuda_graph_module, "CUDAGraphManager", FakeGraphManager)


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
    assert worker.startup_transient[1]["flavor"] == st.FLAVOR_CAPTURE
    assert worker.startup_transient[1]["seam"] == st.SEAM_DEPLOYMENT_PREPARE
    assert worker.startup_transient[1]["unavailable"] == "CUDA is unavailable"


def test_first_two_decode_intervals_reuse_the_startup_graphs():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    _decode_interval(worker, max_rank_batch=3)
    _decode_interval(worker, max_rank_batch=8)
    assert worker.setup_calls == 1
    assert worker._graph.decode_graph_captures == 1
    assert worker.events.count("graph_setup") == 1


def test_without_the_startup_capture_the_first_configure_would_capture():
    # Control for the test above: the trigger is live, so "no capture at the
    # first configure" is the startup capture's doing, not a dead trigger.
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker._current_decode_max_rank_batch_size = 3
    assert worker._decode_graph_capture_needed_at_configure(has_queueing=False)


def test_real_setup_reentered_with_the_graphs_present_captures_nothing():
    worker = _worker(GLM5, retains_decode=True, graphs=True)
    worker.prepare_deployment()
    worker._current_decode_local_batch_size = 0
    worker._current_decode_max_rank_batch_size = 2
    worker._warmup_cuda_graphs()
    assert worker.setup_calls == 2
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
        worker._assert_decode_graph_state_kept("prefill->decode")
    # ... and should a configure still reach the setup, it refuses to capture.
    worker._current_decode_max_rank_batch_size = 2
    assert worker._decode_graph_capture_needed_at_configure(has_queueing=False)
    with pytest.raises(RuntimeError, match="its graphs are captured once per process"):
        worker._warmup_cuda_graphs()
    assert worker.setup_calls == 2
    assert worker._graph.decode_graph_captures == 1


def test_capture_flavor_is_measured_on_the_default_lifecycle():
    cuda = FakeCuda()

    def all_gather_object(*args, **kwargs):
        pytest.fail("single rank entered all_gather_object")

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
    eager, captured = worker.startup_transient
    assert worker.world_size == 1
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
    assert worker.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0
    assert worker._graph.cuda_graph_manager is None
    assert worker.startup_transient[1] == st.StartupTransient.missing(
        st.FLAVOR_CAPTURE, st.SEAM_DEPLOYMENT_PREPARE, 8, NO_STARTUP_CAPTURE,
    ).as_dict()


@pytest.mark.parametrize("model_name", [GLM5, GPT_OSS])
def test_a_rebuilt_instance_keeps_capturing_at_its_first_decode_configure(model_name):
    # The lazy capture stays where it was for a manager that rebuilds its
    # decode instance: the first configure's trigger still fires.
    worker = _worker(model_name, retains_decode=False, graphs=True)
    worker.prepare_deployment()
    worker._current_decode_max_rank_batch_size = 3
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
    assert worker.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0


def test_a_manager_without_persistent_graphs_captures_nothing_at_startup():
    # Same model, streamed decode: the manager declines instance reuse, so
    # its graphs are rebuilt per decode configure and nothing is captured
    # before readiness.
    worker = _worker(K3, retains_decode=True, graphs=False,
                     manager_graphs_persist=False)
    worker.prepare_deployment()
    assert "jit_prewarm" not in worker.events
    assert worker.setup_calls == 0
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
    assert worker.setup_calls == 0
    assert worker._graph.decode_graph_captures == 0


def test_a_manager_without_the_declaration_still_prewarms_nothing_at_startup():
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    assert not worker._manager_decode_prewarm_compiles_kernels()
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
    method = load_worker_methods(["_prewarm_startup_spec_graphs"], {
        "DualKVCacheCoordinator": Dual,
    })["_prewarm_startup_spec_graphs"]
    runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: events.append(("capture", kw)) or True)
    worker = SimpleNamespace(
        _ensure_spec_runtime=lambda: events.append("ensure"), _spec_runtime=runtime,
        _manager_decode_prewarm_compiles_kernels=lambda: False,
        gpu_paged_kv_cache_manager=Dual(), model_context_length=128,
        _bind_decode_attention_metadata_for_graph_config=lambda rows: events.append(("bind", rows)),
        _record_decode_graph_capture=lambda: events.append("record"))
    method(worker)
    assert events == ["ensure", ("bind", []), ("capture", dict(
        primary=Dual.primary, auxiliary=Dual.auxiliary, max_seqlen=128)), "record"]


def test_speculative_lifecycle_selects_only_verify_startup_capture():
    method = _load()["_startup_decode_graph_capture"]
    verify = lambda: None
    worker = SimpleNamespace(_spec_settings=object(), _prewarm_startup_spec_graphs=verify)
    assert method(worker, PhaseKey("prefill", "streamed", ())) is verify


def test_speculative_startup_captures_manager_verify_ladder_when_runtime_declines():
    events = []
    class Dual:
        primary, auxiliary = object(), object()
    methods = load_worker_methods(["_prewarm_startup_spec_graphs", "_manager_verify_graphs_persist"], {
        "DualKVCacheCoordinator": Dual,
    })
    runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: events.append(("runtime", kw)) or None)
    adapter = SimpleNamespace(verify_enabled=True)
    pm = SimpleNamespace(get_cuda_graph_adapter=lambda: adapter)
    worker = SimpleNamespace(
        _ensure_spec_runtime=lambda: events.append("ensure"),
        _spec_runtime=runtime,
        gpu_paged_kv_cache_manager=Dual(),
        model_context_length=128,
        parallel_manager=pm,
        _manager_decode_prewarm_compiles_kernels=lambda: False,
        _manager_decode_graphs_persist=lambda: True,
        _bind_decode_attention_metadata_for_graph_config=lambda rows: events.append(("bind", rows)),
        _prewarm_startup_decode_jit=lambda: events.append("manager_prewarm"),
        _record_decode_graph_capture=lambda: events.append("record"),
    )
    worker._manager_verify_graphs_persist = lambda: methods["_manager_verify_graphs_persist"](worker)
    methods["_prewarm_startup_spec_graphs"](worker)
    assert events == [
        "ensure",
        ("bind", []),
        ("runtime", dict(primary=Dual.primary, auxiliary=Dual.auxiliary, max_seqlen=128)),
        "manager_prewarm",
        "record",
    ]


@pytest.mark.parametrize("runtime_graphs,manager_graphs", [(False, False), (True, False), (False, True)])
def test_speculative_geometry_prewarm_completes_before_readiness(runtime_graphs, manager_graphs):
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker.gpu_paged_kv_cache_manager = object()
    worker._get_cuda_graph_gpu_manager = lambda: worker.gpu_paged_kv_cache_manager
    worker._spec_settings = object()
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker._ensure_spec_runtime = lambda: None
    worker._manager_verify_graphs_persist = lambda: manager_graphs
    worker._spec_runtime = SimpleNamespace(
        prewarm_verify_graphs=lambda **kw: worker.events.append("verify_prewarm") or runtime_graphs,
    )
    # Use the same geometry hook as vanilla, including the manager invocation.
    worker._prewarm_decode_jit = load_worker_methods(["_prewarm_decode_jit"], {})["_prewarm_decode_jit"].__get__(worker)
    worker.parallel_manager.prewarm_decode_graphs = lambda manager, **kw: worker.events.append(
        ("geometry_prewarm", manager, kw, worker._current_decode_max_rank_batch_size))
    worker.prepare_deployment()
    worker.events.append("ready")
    geometry = [event for event in worker.events if isinstance(event, tuple) and event[0] == "geometry_prewarm"]
    assert geometry == [("geometry_prewarm", worker._get_cuda_graph_gpu_manager(), {"decode_buckets": None}, 1)]
    assert worker.events.index(geometry[0]) < worker.events.index("verify_prewarm") < worker.events.index("ready")
    assert worker._graph.decode_graph_captures == int(runtime_graphs or manager_graphs)


@pytest.mark.parametrize("result", [False, 0.0, None, True])
def test_startup_prewarm_rejects_only_explicit_false(result):
    worker = _worker(GLM5, retains_decode=True, graphs=False)
    worker.gpu_paged_kv_cache_manager = object()
    worker._spec_settings = object()
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker.parallel_manager.prewarm_decode_graphs = lambda *a, **kw: result
    worker._ensure_spec_runtime = lambda: None
    worker._spec_runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: worker.events.append("verify"))
    worker._prewarm_decode_jit = load_worker_methods(["_prewarm_decode_jit"], {})["_prewarm_decode_jit"].__get__(worker)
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
    worker._get_cuda_graph_gpu_manager = lambda: None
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
    worker._prewarm_decode_jit = load_worker_methods(
        ["_prewarm_decode_jit"], {})["_prewarm_decode_jit"].__get__(worker)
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
    worker.gpu_paged_kv_cache_manager = object()
    worker._ensure_spec_runtime = lambda: None
    worker.parallel_manager.decode_prewarm_compiles_kernels = True
    worker._spec_runtime = SimpleNamespace(prewarm_verify_graphs=lambda **kw: worker.events.append("verify"))
    worker._prewarm_decode_jit = load_worker_methods(["_prewarm_decode_jit"], {})["_prewarm_decode_jit"].__get__(worker)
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
    worker.world_size, worker._phase, worker._decode_padding_bsz = 2, "decode", 4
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
    assert worker.startup_transient is None


@pytest.mark.parametrize("refused", [False, True])
def test_probe_publishes_before_paused_root_handler(monkeypatch, caplog, refused):
    from batchgen.attention.mla import sparse_dispatch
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
    worker.world_size, worker._phase, worker._decode_padding_bsz = 2, "decode", 4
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
                eager, graph = worker.startup_transient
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
    from tests.unit.test_glm5_startup_probe import _build_probe_manager as glm_manager
    from tests.unit.test_gptoss_startup_probe import _build_probe_manager as gpt_manager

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
            worker._phase, worker._decode_padding_bsz = "decode", 2
            captures = []

            def capture():
                captures.append(True)

            worker._probe_startup_transient(seam="startup", capture=capture)
            eager, captured = worker.startup_transient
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
            assert worker.startup_transient[0]["unavailable"] is None
            assert (model.calls if model_name == GLM5 else len(calls)) == 3

            def fail_forward(*args, **kwargs):
                raise RuntimeError("injected EP forward failure")

            if model_name == GLM5:
                model.probe_recorder = fail_forward
            else:
                patch.setattr(manager.model, "forward", fail_forward)
            worker.startup_transient = None
            with pytest.raises(RuntimeError, match="injected EP forward failure"):
                worker._probe_startup_transient(seam="startup", capture=capture)
            assert worker.startup_transient is None and captures == [True, True]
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
    worker.world_size, worker._phase, worker._decode_padding_bsz = 2, "decode", 4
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
