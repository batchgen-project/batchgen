"""Worker and adapter wiring of the GLM-5 decode criticality probe (CPU).

The worker stays model-neutral: it reaches the probe only through the model's
graph adapter (``ModelCudaGraphAdapter.criticality_probe_request`` /
``set_criticality_probe_request`` / ``install_criticality_probe``), and the
GLM-5 adapter owns the ``glm5_criticality_probe`` flag. Worker methods are
exec'd from ``batchgen_worker.py`` in isolation (no CUDA, core engine or
model), as tests/test_phase_instance_reuse.py does; the decode loop's
placement rules are source contracts over the same file.

Contract:

* decode configure keeps the resident decode graph when the requested probe
  equals the installed one (None included), and otherwise arms exactly one
  recapture, which the configured-capture refusal and the reuse lifecycle's
  capture-once guard both admit;
* the request is part of both capture signatures;
* the GLM-5 adapter parses the flag (cached for an unchanged request), refuses
  a request without the decode graph, and installs the probe into the
  whole-model segment for this round's request only; the base adapter has no
  probe;
* in the decode loop the delay-table update precedes both GLM-5 replays, the
  ring pair carries the probe tag, and every harvest feeds the probe.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch

from batchgen.cuda_graph.adapter import ModelCudaGraphAdapter
from batchgen.models.glm.glm5.criticality_probe import (
    DEBUG_KEY,
    CriticalityProbe,
    CriticalityProbeSpec,
)
from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter
from tests.worker.worker_fakes import make_graph_state
from tests.worker_method_source import delegated_method_names, worker_shaped_method_node

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "batchgen" / "batchgen_worker.py"
WORKER_TREE = ast.parse(WORKER.read_text())
ENGINE = ROOT / "batchgen" / "worker" / "decode_engine.py"
ENGINE_TREE = ast.parse(ENGINE.read_text())

_RAW = {
    "sites": ["after_router"],
    "schedule": [{"steps": 8, "delay_us": {}}, {"steps": 8, "delay_us": {"after_router": 10}}],
}


def _worker_class():
    return next(
        node for node in WORKER_TREE.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )


def _method_ast(name):
    if name == "decoding_continuous":
        return next(
            node for node in ENGINE_TREE.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
        )
    # S8/S7/S9: a delegated method resolves to its engine body (worker shape).
    if name in delegated_method_names():
        return worker_shaped_method_node(name)
    return next(
        node for node in _worker_class().body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _isolated(names, **globals_override):
    bodies = [copy.deepcopy(_method_ast(name)) for name in names]
    module = ast.Module(
        body=[ast.ClassDef(name="Worker", bases=[], keywords=[], body=bodies,
                           decorator_list=[])],
        type_ignores=[],
    )
    namespace = dict(globals_override)
    exec(compile(ast.fix_missing_locations(module), str(WORKER), "exec"), namespace)
    return namespace["Worker"]


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, *args, **kwargs):
        self.lines.append(args)

    warning = info


def _adapter():
    return Glm5CudaGraphAdapter(model_config=None, engine_config=None, world_size=2, rank=0)


def _probe(raw=_RAW):
    return CriticalityProbe(
        CriticalityProbeSpec.parse(raw), torch.device("cpu"), launch=lambda *a: None
    )


def _worker(*, adapter="glm5", installed=None, enable_cuda_graph=True):
    log = _Log()
    cls = _isolated(["_configure_criticality_probe"], Optional=Optional, logging=log)
    worker = cls()
    worker.rank = 0
    worker.args = SimpleNamespace(enable_cuda_graph=enable_cuda_graph, disable_cuda_graphs=False)
    worker._graph = make_graph_state(
        cuda_graph_adapter=_adapter() if adapter == "glm5" else adapter,
        # Wave 2: the probe, its request and the recapture latch are
        # GraphRuntime's (no worker mirror).
        criticality_probe=installed,
    )
    return worker, log


# --------------------------------------------------------------------------- #
# Decode configure decision
# --------------------------------------------------------------------------- #

def test_inactive_round_keeps_the_graph():
    worker, log = _worker()
    for debug in (None, {}, {"glm5_dispatch_trace": True}):
        worker._configure_criticality_probe(debug)
        assert worker._graph.criticality_probe_request is None
        assert worker._graph.criticality_probe_recapture is False
        assert worker._graph.cuda_graph_adapter._round_criticality_probe_request is None
    assert log.lines == []


def test_first_probe_round_arms_one_recapture():
    worker, log = _worker()
    worker._configure_criticality_probe({DEBUG_KEY: _RAW})
    spec = CriticalityProbeSpec.parse(_RAW)
    assert worker._graph.criticality_probe_request == spec.signature()
    assert worker._graph.criticality_probe_recapture is True
    assert worker._graph.cuda_graph_adapter._round_criticality_probe_request == spec.signature()
    assert len(log.lines) == 1


def test_same_request_keeps_the_instrumented_graph():
    worker, _ = _worker(installed=_probe())
    worker._configure_criticality_probe({DEBUG_KEY: dict(_RAW)})
    assert worker._graph.criticality_probe_recapture is False


@pytest.mark.parametrize(
    "debug",
    [None, {DEBUG_KEY: dict(_RAW, skip_steps_after_change=2)}],
    ids=["plain-round-after-probe", "different-request"],
)
def test_a_changed_request_arms_a_recapture(debug):
    worker, _ = _worker(installed=_probe())
    worker._configure_criticality_probe(debug)
    assert worker._graph.criticality_probe_recapture is True


def test_without_an_adapter_there_is_no_request():
    worker, _ = _worker(adapter=None)
    worker._configure_criticality_probe({DEBUG_KEY: _RAW})
    assert worker._graph.criticality_probe_request is None
    assert worker._graph.criticality_probe_recapture is False


def test_request_without_the_decode_graph_fails_loud():
    worker, _ = _worker(enable_cuda_graph=False)
    with pytest.raises(ValueError, match="--enable-cuda-graph"):
        worker._configure_criticality_probe({DEBUG_KEY: _RAW})
    worker, _ = _worker(enable_cuda_graph=False)
    worker._configure_criticality_probe({})


def test_malformed_request_fails_loud():
    worker, _ = _worker()
    with pytest.raises(ValueError, match="unknown site"):
        worker._configure_criticality_probe({DEBUG_KEY: dict(_RAW, sites=["x"])})


# --------------------------------------------------------------------------- #
# Adapters
# --------------------------------------------------------------------------- #

class _Kv:
    def get_cuda_graph_page_table_storage(self):
        return SimpleNamespace(data_ptr=lambda: 1, shape=(2, 3), dtype="i32", device="cuda:0")


def test_worker_capture_signature_carries_the_request():
    adapter = _adapter()
    gpu = SimpleNamespace(primary=_Kv(), auxiliary=_Kv())
    plain = adapter._table_signature_from_managers(gpu, probe_request=None)
    assert len(plain) == 3 and plain[-1] is None
    probed = adapter._table_signature_from_managers(gpu, probe_request=("probe",))
    assert probed[:-1] == plain[:-1] and probed[-1] == ("probe",)


def test_adapter_capture_signature_carries_the_round_request():
    adapter = _adapter()
    gpu = SimpleNamespace(primary=_Kv(), auxiliary=_Kv())
    plain = adapter.capture_signature(bucket=4, gpu_kv_manager=gpu, max_seqlen=64)
    assert plain[-1] is None
    request = adapter.criticality_probe_request({DEBUG_KEY: _RAW}, graph_enabled=True)
    # Parsing alone (the per-step mid-round check) does not change the round.
    assert adapter.capture_signature(bucket=4, gpu_kv_manager=gpu, max_seqlen=64) == plain
    adapter.set_criticality_probe_request(request)
    probed = adapter.capture_signature(bucket=4, gpu_kv_manager=gpu, max_seqlen=64)
    assert probed[:-1] == plain[:-1] and probed[-1] == request


def test_adapter_parse_is_cached_for_an_unchanged_request(monkeypatch):
    adapter = _adapter()
    parses = []
    real = CriticalityProbeSpec.parse.__func__

    def counting(cls, raw):
        parses.append(raw)
        return real(cls, raw)

    monkeypatch.setattr(CriticalityProbeSpec, "parse", classmethod(counting))
    first = adapter.criticality_probe_request({DEBUG_KEY: _RAW}, graph_enabled=True)
    for _ in range(5):
        assert adapter.criticality_probe_request(
            {DEBUG_KEY: dict(_RAW)}, graph_enabled=True
        ) == first
    assert len(parses) == 1
    assert adapter.criticality_probe_request({"other": 1}, graph_enabled=True) is None


def test_adapter_installs_only_this_rounds_request():
    adapter = _adapter()
    installed = []
    segment = SimpleNamespace(set_criticality_probe=installed.append)
    request = adapter.criticality_probe_request({DEBUG_KEY: _RAW}, graph_enabled=True)
    with pytest.raises(RuntimeError, match="not this round's"):
        adapter.install_criticality_probe(
            request, whole_model_segment=segment, device=torch.device("cpu"))
    adapter.set_criticality_probe_request(request)
    # A mid-round parse of another request must not change what is installed.
    other = adapter.criticality_probe_request(
        {DEBUG_KEY: dict(_RAW, skip_steps_after_change=2)}, graph_enabled=True)
    assert other != request
    monkey_launch = []
    import batchgen_kernels.common.spin_delay as spin_module

    original = spin_module.preload_spin_delay_kernel
    spin_module.preload_spin_delay_kernel = lambda: monkey_launch.append("preload")
    try:
        probe = adapter.install_criticality_probe(
            request, whole_model_segment=segment, device=torch.device("cpu"))
    finally:
        spin_module.preload_spin_delay_kernel = original
    assert monkey_launch == ["preload"]
    assert installed == [probe]
    assert probe.signature() == request
    with pytest.raises(RuntimeError, match="not produced by this adapter"):
        adapter.set_criticality_probe_request(("forged",))


class _NoProbeAdapter(ModelCudaGraphAdapter):
    def is_supported(self, engine_config):
        return True

    def select_buckets(self, engine_config):
        return [1]

    def advertised_modes(self):
        return []

    def build_segments(self, **kwargs):
        raise NotImplementedError

    def capture_signature(self, **kwargs):
        return None

    def capture_inputs_for(self, **kwargs):
        return {}

    def eligibility(self, batch_state):
        raise NotImplementedError

    def prepare_replay_inputs(self, **kwargs):
        return {}

    def stage_post_graph_kv(self, **kwargs):
        return None

    def run_eager_reference(self, **kwargs):
        return {}


def test_base_adapter_has_no_probe():
    adapter = _NoProbeAdapter()
    assert adapter.criticality_probe_request({DEBUG_KEY: _RAW}, graph_enabled=True) is None
    adapter.set_criticality_probe_request(None)
    with pytest.raises(RuntimeError, match="implements no criticality probe"):
        adapter.set_criticality_probe_request(("probe",))
    with pytest.raises(RuntimeError, match="implements no criticality probe"):
        adapter.install_criticality_probe(
            ("probe",), whole_model_segment=None, device=torch.device("cpu"))


# --------------------------------------------------------------------------- #
# Source contracts
# --------------------------------------------------------------------------- #

def _calls(method, attr):
    return sorted(
        node.lineno for node in ast.walk(method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute) and node.func.attr == attr
    )


def test_configure_runs_before_the_graph_warmup_decision_and_can_trigger_it():
    wave_cfg = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "configure_decode_wave_local_rows_and_graphs"
    )
    def _name_calls(method, name):
        return sorted(
            node.lineno for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name) and node.func.id == name
        )
    configure = _name_calls(wave_cfg, "configure_criticality_probe")
    warmup = _name_calls(wave_cfg, "warmup_cuda_graphs")
    config = _name_calls(wave_cfg, "bind_decode_attention_metadata_for_graph_config")
    assert len(configure) == 1 and warmup and config
    assert config[0] < configure[0] < warmup[0]
    trigger = next(
        node for node in ast.walk(wave_cfg)
        if isinstance(node, ast.If)
        and any(n.lineno == warmup[0] for n in ast.walk(node) if isinstance(n, ast.Call))
        and "decode_graph_capture_needed_at_configure" in ast.unparse(node.test)
    )
    assert trigger is not None
    decision = _method_ast("_decode_graph_capture_needed_at_configure")
    returned = [node for node in ast.walk(decision) if isinstance(node, ast.Return)]
    assert len(returned) == 1
    assert "generic_cuda_graph_warmup_needed" in ast.unparse(returned[0].value)
    assert "self._graph.criticality_probe_recapture" in ast.unparse(returned[0].value)


def _guards(method, predicate):
    return [
        node for node in ast.walk(method)
        if isinstance(node, ast.If)
        and predicate(ast.unparse(node.test))
        and any(isinstance(n, (ast.Raise, ast.Return)) for n in node.body)
    ]


def _graph_runtime_method(name):
    tree = ast.parse((ROOT / "batchgen" / "worker" / "graph_runtime.py").read_text())
    runtime = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GraphRuntime"
    )
    return next(
        node for node in runtime.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _warmup_setup_call():
    """The worker's one ``self._graph.setup_cuda_graphs(...)`` call."""
    calls = [
        node for node in ast.walk(_method_ast("_warmup_cuda_graphs"))
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "self._graph.setup_cuda_graphs"
    ]
    assert len(calls) == 1
    return {kw.arg: ast.unparse(kw.value) for kw in calls[0].keywords}


def test_capture_path_admits_only_the_armed_recapture():
    # Wave 2: the capture loop is GraphRuntime.setup_cuda_graphs, reached by
    # the worker's _warmup_cuda_graphs with the capture-once guard and the
    # counter bound to the same GraphRuntime.
    setup = _graph_runtime_method("setup_cuda_graphs")
    # E2-b: changed-state guard lives in Glm5CudaGraphAdapter.check_capture_reuse;
    # the capture-once guard stays the single K1 gate in GraphRuntime.
    adapter_src = (
        ROOT / "batchgen" / "models" / "glm" / "glm5" / "cuda_graph_adapter.py"
    ).read_text()
    adapter_tree = ast.parse(adapter_src)
    check_fn = next(
        n for n in ast.walk(adapter_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "check_capture_reuse"
    )
    inline = _guards(check_fn, lambda test: "capture_attempted" in test)
    assert len(inline) == 1
    assert "criticality_probe_recapture" in ast.unparse(inline[0].test)
    assert not _guards(setup, lambda test: "persistent_phase" in test)
    once = _guards(
        _graph_runtime_method("assert_capture_allowed"),
        lambda test: "persistent_phase" in test,
    )
    assert len(once) == 1
    assert "self.criticality_probe_recapture" in ast.unparse(once[0].test)
    # The reuse lifecycle is the manager's decode-instance hold.
    kwargs = _warmup_setup_call()
    guard = kwargs["assert_decode_graph_capture_allowed"]
    assert "self._graph.assert_capture_allowed" in guard
    assert "persistent_phase=self.parallel_manager.holds_instance('decode')" in guard
    src = ast.unparse(setup)
    # prepare_capture installs the probe before warmup_and_capture_buckets runs.
    assert "install_criticality_probe(" in adapter_src
    assert src.index("prepare_capture(") < src.index(
        "manager.warmup_and_capture_buckets"
    )
    assert src.index("record_decode_graph_capture()") < src.rindex(
        "self.criticality_probe_recapture = False"
    )


def test_every_decode_graph_capture_is_guarded_then_counted():
    # Each capture call is preceded by the single K1 capture-once guard and
    # followed by a count, so a reused instance of any model is captured once.
    src = ast.unparse(_graph_runtime_method("setup_cuda_graphs"))
    guard = "assert_decode_graph_capture_allowed()"
    record = "record_decode_graph_capture()"
    captures = [
        index
        for call in ("warmup_and_capture_buckets(", "warmup_and_capture_all(")
        for index in _find_all(src, call)
    ]
    guards = _find_all(src, guard)
    records = _find_all(src, record)
    assert captures and len(guards) == 1
    for capture in captures:
        assert any(g < capture for g in guards)
        assert any(r > capture for r in records)
    # The worker binds the guard and the counter to its own GraphRuntime.
    kwargs = _warmup_setup_call()
    assert kwargs["record_decode_graph_capture"] == "self._graph.record_capture"
    counter = ast.unparse(_graph_runtime_method("record_capture"))
    assert "self.decode_graph_captures = " in counter


def _find_all(text, needle):
    found, start = [], 0
    while (index := text.find(needle, start)) >= 0:
        found.append(index)
        start = index + 1
    return found


def test_release_drops_the_installed_probe():
    # The probe's spin nodes live in the decode graphs, so it goes with them.
    assert "self._graph.update_graph_state(criticality_probe=None)" in ast.unparse(
        _method_ast("_release_stale_whole_model_graph_state")
    )
    # Wave 2: the decode release is a plain engine function that clears the
    # probe on the GraphRuntime it is handed; the deep free calls it directly.
    import inspect as _inspect

    from batchgen.worker.worker_lifecycle_engine import release_decode_graph_state

    assert "graph.criticality_probe = None" in _inspect.getsource(release_decode_graph_state)
    assert "release_decode_graph_state(graph=self._graph)" in ast.unparse(
        _method_ast("deep_free_model_memory")
    )


def test_decode_loop_updates_the_table_before_each_glm5_replay_and_tags_the_pair():
    loop = _method_ast("decoding_continuous")
    fwd = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "execute_decode_step_forward_and_sample"
    )
    replays = [
        node for node in ast.walk(fwd)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("manager.replay", "graph_state.cuda_graph_manager.replay")
    ]
    glm5_replays = [
        node for node in replays
        if ast.unparse(node.args[0]) in ("wm_seg_name", "'glm5_whole_model'")
    ]
    assert len(glm5_replays) == 1
    before = _calls(fwd, "before_replay")
    assert len(before) == 1
    for replay, update in zip(sorted(n.lineno for n in glm5_replays), before):
        assert update < replay
        assert not [r.lineno for r in replays if update < r.lineno < replay]
    ends = [
        node for node in ast.walk(loop)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "_fwd_ring.end"
    ]
    assert len(ends) == 1
    assert [ast.unparse(kw.value) for kw in ends[0].keywords if kw.arg == "tag"] == ["_probe_tag"]
    rb = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "complete_decode_step_readback"
    )
    harvests = [
        node for node in ast.walk(rb)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "fwd_ring.harvest"
    ]
    records = [
        node for node in ast.walk(rb)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "probe.record"
    ]
    assert len(harvests) == 2 and len(records) == 2
    finish = next(
        node for node in ENGINE_TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "finish_decode_round"
    )
    finish_calls = [
        ast.unparse(node.func) for node in ast.walk(finish) if isinstance(node, ast.Call)
    ]
    assert finish_calls.count("fwd_ring.harvest") == finish_calls.count("probe.record") == 1


def test_worker_never_names_the_model_or_imports_the_probe_module():
    src = WORKER.read_text()
    assert "criticality_probe import" not in src
    assert "glm5_criticality_probe" not in src
    for name in ("_configure_criticality_probe",):
        body = ast.unparse(_method_ast(name)).lower()
        assert "glm" not in body


def test_spin_kernel_is_part_of_every_dsa_preflight_contract():
    import batchgen.runtime_preflight as preflight

    ext = "batchgen_kernels.common._C_spin_delay"
    assert ext in preflight._GLM5_DSA_EXTENSIONS
    for model_type in ("glm_moe_dsa", "glm_moe_dsa_5_2", "glm_moe_dsa_5_3"):
        assert ext in preflight._CONTRACTS[model_type].extensions
