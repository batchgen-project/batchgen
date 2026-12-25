"""The worker's decode CUDA-graph state machine, as owned by ``GraphRuntime``.

These tests pin what the worker's loose graph attributes guaranteed before
S2 moved them here (29 then; 18 since S6 deleted the eleven Phase-C fields
that nothing ever set):

* the initial value of every field, because the seven that the worker never
  set in ``__init__`` were read through ``getattr(self, name, <falsy>)`` --
  the field initializers ARE those defaults, and a direct read is only
  equivalent while that holds;
* the capture-once counter: reset with the captured graphs when the decode
  instance is released, kept (with all graph state) while it is held;
* failed-bucket quarantine;
* the single owner of bucket-size generation;
* the startup adapter backstop and the shutdown drop order.

One of today's asymmetries (the capture-OOM bookkeeping gap) is pinned here
as PINNED, NOT ENDORSED: it is reproduced exactly because S2 is
behavior-neutral, and it is a separate fix.
"""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

import inspect

from batchgen.cuda_graph.adapter import GraphMode, ModelCudaGraphAdapter
from batchgen.cuda_graph.buckets import generate_bucket_sizes
from batchgen.contracts.phase_lifecycle import PHASES
from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime
from batchgen.worker.phase_runtime import PhaseLifecycleObserver, PhaseRuntime
from batchgen.worker.worker_lifecycle_engine import release_decode_graph_state

_ROOT = Path(__file__).resolve().parents[2]
_WORKER_SRC = _ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"


# The fields the worker never assigned in ``__init__``: every read of
# them before the first capture went through a getattr default.
LATE_INIT = {
    "whole_model_bucketing": None,
    "whole_model_segment": None,
    "whole_model_segment_name": None,
}

# Every field, with the value a fresh runtime starts at (model-agnostic after E2-c).
INITIAL = {
    "cuda_graph_manager": None,
    "cuda_graph_adapter": None,
    "whole_model_graph": False,
    "decode_graph_captures": 0,
    "decode_graph_span_warn_monotonic": None,
    "criticality_probe": None,
    "criticality_probe_recapture": False,
    "criticality_probe_request": None,
    "decode_graph_ladder_logged": False,
    **LATE_INIT,
}

# The retired model-specific fields deleted in S6 and Phase E2-c.
DELETED_PHASE_C_FIELDS = (
    "cuda_graph_adapter_dual",
    "glm5_moe_cuda_graph_manager",
    "glm5_layer_cuda_graph_manager",
    "glm5_layer_graph_failed_buckets",
    "glm5_layer_graph_capture_attempted_for_batch",
    "glm5_layer_graph_signature",
    "glm5_layer_graph_max_seqlen",
    "glm5_moe_graph_failed_buckets",
    "glm5_dsa_graph_capture_attempted_for_batch",
    "glm5_moe_graph_capture_attempted_for_batch",
    "glm5_dsa_graph_page_table_change_after_capture_logged",
    "k25_whole_model_graph",
    "glm5_whole_model_graph",
    "glm5_whole_model_graph_failed_buckets",
    "glm5_whole_model_graph_capture_attempted_for_batch",
    "glm5_whole_model_graph_state_change_after_capture_logged",
    "glm5_whole_model_graph_signature",
    "glm5_whole_model_graph_unavailable_reason",
    "glm5_whole_model_all_short",
    "glm5_whole_model_index_topk",
    "glm5_whole_model_capture_input_ids",
)


def _worker_method(name: str) -> ast.FunctionDef:
    """The AST of a KEPT worker method (pinned public / orchestrator).

    ``deep_free_model_memory`` is a pinned public method and the teardown
    composition root (D5): its ``del self.model`` must drop the worker's own
    reference, so the body stays on the worker and is read here directly.
    """
    tree = ast.parse(_WORKER_SRC.read_text())
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    return next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _compile_worker_method(name: str, namespace: dict):
    """Compile a kept worker method as a standalone function (first arg: self)."""
    module = ast.Module(body=[_worker_method(name)], type_ignores=[])
    ast.fix_missing_locations(module)
    scope = dict(namespace)
    exec(compile(module, str(_WORKER_SRC), "exec"), scope)  # noqa: S102
    return scope[name]


def _graph_fields_assigned_in(method: ast.FunctionDef) -> set:
    """``self._graph.<field>`` assignment targets inside ``method``."""
    fields = set()
    for node in ast.walk(method):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and ast.unparse(target).startswith("self._graph.")
            ):
                fields.add(target.attr)
    return fields


def _release_fields() -> set:
    """Inventory of handles cleared by the owner on instance release."""
    return {
        node.attr
        for method in (GraphRuntime.release_decode_instance, GraphRuntime._clear_captured_graphs)
        for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(method))))
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Store)
        and ast.unparse(node.value) == "self"
    }


# --------------------------------------------------------------------------- #
# the state table
# --------------------------------------------------------------------------- #


def test_the_runtime_owns_exactly_the_twelve_graph_fields():
    own = {
        name
        for name in GraphRuntime.__slots__
        if not name.startswith("_")
    }
    assert own == set(INITIAL), (own ^ set(INITIAL))
    assert len(own) == 12, len(own)


def test_the_phase_c_fields_are_gone_from_runtime_worker_and_engine():
    assert not set(DELETED_PHASE_C_FIELDS) & set(GraphRuntime.__slots__)
    sources = [
        _WORKER_SRC.read_text(),
        (_ROOT / "batchgen" / "worker" / "decode_engine.py").read_text(),
        (_ROOT / "batchgen" / "worker" / "graph_runtime.py").read_text(),
    ]
    for name in DELETED_PHASE_C_FIELDS:
        for src in sources:
            assert name not in src, name


@pytest.mark.parametrize("name,expected", sorted(INITIAL.items(), key=lambda kv: kv[0]))
def test_each_field_starts_at_the_value_its_old_getattr_default_returned(
    name, expected
):
    assert getattr(GraphRuntime(), name) == expected


def test_the_late_init_fields_are_falsy_so_a_direct_read_replaces_getattr():
    """The worker now reads these without a default; absent used to mean falsy."""
    graph = GraphRuntime()
    for name in LATE_INIT:
        assert not getattr(graph, name), name


def test_the_segment_name_default_is_spelled_at_the_read_not_in_the_field():
    """``whole_model_segment_name`` is the one non-falsy old default.

    The field starts at None, so the read site in ``decode_engine`` resolves it
    through ``GraphRuntime.whole_model_segment_name_or_default()`` instead of a
    raw attribute read that would hand replay ``None``.
    """
    assert GraphRuntime().whole_model_segment_name is None
    worker_src = _WORKER_SRC.read_text()
    engine_src = (_ROOT / "batchgen" / "worker" / "decode_engine.py").read_text()
    # Wave 3/4: the decode replay read lives on decode_engine and goes through
    # GraphRuntime's defaulting accessor.
    assert (
        "deps.graph_runtime.whole_model_segment_name_or_default()" in engine_src
    ), "the read site must keep the absent=>default semantics"
    assert '"_whole_model_segment_name"' not in worker_src
    assert '"_whole_model_segment_name"' not in engine_src
    graph = GraphRuntime()
    assert graph.whole_model_segment_name_or_default() == "whole_model"
    assert graph.whole_model_segment_name_or_default("glm5_whole_model") == "glm5_whole_model"
    graph.whole_model_segment_name = "k25_whole_model"
    assert graph.whole_model_segment_name_or_default("glm5_whole_model") == "k25_whole_model"


def test_failed_buckets_are_owned_per_adapter_instance_not_shared():
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    a = Glm5CudaGraphAdapter(model_config=None, engine_config=None, world_size=1, rank=0)
    b = Glm5CudaGraphAdapter(model_config=None, engine_config=None, world_size=1, rank=0)
    a.record_capture_failure(bucket=64)
    assert a._failed_buckets == {64}
    assert b._failed_buckets == set()


# --------------------------------------------------------------------------- #
# capture-once guard
# --------------------------------------------------------------------------- #


def test_the_capture_counter_increments_per_capture_episode():
    graph = GraphRuntime()
    assert graph.decode_graph_captures == 0
    graph.decode_graph_captures += 1
    assert graph.decode_graph_captures == 1


def test_the_capture_counter_is_reset_when_the_decode_instance_is_released():
    """The counter is the capture-once guard of a reused decode instance.

    The deep free does not touch graph state itself: it refuses to run under
    any held instance (a hold never outlives the model it references) and
    otherwise calls ``release_decode_graph_state`` unconditionally; that
    release resets the counter together with the captured graphs (a later
    decode instance is a new owner and captures its own).
    """
    deep_free = _worker_method("deep_free_model_memory")
    assert not _graph_fields_assigned_in(deep_free)
    deep_free_src = ast.unparse(deep_free)
    # The ex-#649 silent preserve is gone: no hold survives the deep free.
    assert "if not self.parallel_manager.holds_instance" not in deep_free_src
    assert "retire it before the deep free" in deep_free_src
    assert deep_free_src.count("release_decode_graph_state(graph=self._graph)") == 1

    reset = _release_fields()
    assert "decode_graph_captures" in reset
    assert reset <= set(INITIAL), reset - set(INITIAL)

    graph = GraphRuntime()
    graph.decode_graph_captures = 1
    graph.cuda_graph_manager = object()
    graph.whole_model_graph = True
    graph.criticality_probe = object()
    assert release_decode_graph_state(graph=graph) is None
    assert graph.decode_graph_captures == 0
    # Everything the release resets returns to its initial value.
    for name in reset:
        assert getattr(graph, name) == INITIAL[name], name
    assert graph.criticality_probe is None


def _deep_free_worker(*, held: bool):
    """A fake worker on which the real deep free and release can run (CPU)."""
    import gc
    import logging
    import time

    deep_free = _compile_worker_method(
        "deep_free_model_memory",
        {
            "torch": SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
            "sys": SimpleNamespace(modules={}),
            "time": time,
            "gc": gc,
            "logging": logging,
            "PHASES": PHASES,
            # Wave 2: the deep free calls the plain engine function directly.
            "release_decode_graph_state": release_decode_graph_state,
        },
    )
    graph = GraphRuntime()
    graph.decode_graph_captures = 1
    graph.cuda_graph_manager = object()
    graph.whole_model_segment = object()
    graph.whole_model_graph = True
    graph.whole_model_segment_name = "k25_whole_model"
    graph.criticality_probe = object()
    worker = SimpleNamespace(
        _graph=graph,
        model=object(),
        rank=0,
        parallel_manager=SimpleNamespace(
            holds_instance=lambda name: held and name == "decode",
            persistent_phase_instances=False,
            model=None,
            release_class_level_buffers=lambda: None,
        ),
        _step_observability_engine=SimpleNamespace(
            _log_phase_memory_ledger=lambda *a, **k: None,
        ),
        _decode_phase_context=lambda: None,
        _prefill_engine=SimpleNamespace(bind_runtime=lambda **k: None),
        _phase_runtime=PhaseRuntime(),
    )
    worker._spec_runtime = None
    worker._deep_free = lambda: deep_free(worker)
    return worker


@pytest.mark.parametrize("held", [False, True])
def test_the_deep_free_refuses_a_held_instance_and_releases_otherwise(held):
    # Deep free is the model's retirement: a hold never outlives the model it
    # references, so a held instance refuses the deep free by name (the
    # RETIRE path retires every kept instance first); an unheld one releases
    # the graph state unconditionally.
    worker = _deep_free_worker(held=held)
    graph = worker._graph
    if held:
        original_model = worker.model
        with pytest.raises(RuntimeError, match="retire it before the deep free"):
            worker._deep_free()
        # Refused at the top, before anything was freed: the model and the
        # graph state are exactly as they were.
        assert worker.model is original_model
        assert graph.decode_graph_captures == 1
        assert graph.cuda_graph_manager is not None
    else:
        worker._deep_free()
        assert worker.model is None
        assert graph.decode_graph_captures == 0
        assert graph.cuda_graph_manager is None
        assert graph.whole_model_segment is None
        assert graph.whole_model_graph is False
        assert graph.whole_model_segment_name is None


def test_the_decode_release_resets_the_whole_model_segment_descriptor():
    """E2-c: ``whole_model_segment_name`` is released with the graphs it describes,
    while the retired ``k25_whole_model_graph`` flag is gone from GraphRuntime.
    """
    reset = _release_fields()
    assert "whole_model_segment_name" in reset
    graph = GraphRuntime()
    assert not hasattr(graph, "k25_whole_model_graph")
    graph.whole_model_segment_name = "k25_whole_model"
    assert release_decode_graph_state(graph=graph) is None
    assert graph.whole_model_segment_name is None


def test_the_oom_rollback_quarantines_only_the_failing_bucket():
    """Capture-OOM rolls back the manager and delegates failed-bucket recording
    to the model adapter's ``on_capture_oom`` hook (plus legacy ``record_failed_bucket``
    when a plan supplies one).
    """
    setup = ast.parse(textwrap.dedent(inspect.getsource(GraphRuntime.setup_cuda_graphs))).body[0]
    handler = next(
        node
        for node in ast.walk(setup)
        if isinstance(node, ast.ExceptHandler)
        and "OutOfMemoryError" in ast.unparse(node.type)
    )
    calls = [
        ast.unparse(node.func)
        for node in ast.walk(handler)
        if isinstance(node, ast.Call)
    ]
    assert "adapter.on_capture_oom" in calls, calls
    assigned = {
        target.attr
        for node in ast.walk(handler)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "self"
    }
    assert "cuda_graph_manager" in assigned


def test_graph_runtime_absorbed_guard_and_query_methods(monkeypatch):
    from batchgen_kernels import post_readiness

    recorded = []
    monkeypatch.setattr(
        post_readiness,
        "record",
        lambda kind, where, count=1: recorded.append((kind, where, count)) or True,
    )
    graph = GraphRuntime()
    assert graph.state_present() is False
    assert graph.whole_model_segment_name_or_default() == "whole_model"
    assert graph.whole_model_segment_name_or_default("custom") == "custom"

    graph.whole_model_segment_name = "seg_a"
    assert graph.whole_model_segment_name_or_default() == "seg_a"

    # Zero captures: both guards pass even when state is absent.
    graph.assert_state_kept("prefill->decode", rank=0)
    graph.assert_capture_allowed(rank=0, persistent_phase=True)

    # Record capture increments counter and emits post-readiness record.
    assert graph.record_capture() == 1
    assert graph.decode_graph_captures == 1
    assert recorded == [(post_readiness.GRAPH_CAPTURE, "decode graph capture #1", 1)]

    # Captured once without state present fails assert_state_kept.
    with pytest.raises(RuntimeError, match="tore down the captured decode graph state"):
        graph.assert_state_kept("decode->prefill", rank=2)

    graph.cuda_graph_manager = object()
    assert graph.state_present() is True
    graph.assert_state_kept("decode->prefill", rank=2)

    # Capture-once guard blocks persistent recapture unless recapture is armed.
    with pytest.raises(RuntimeError, match="captured once per process"):
        graph.assert_capture_allowed(rank=2, persistent_phase=True)
    graph.assert_capture_allowed(rank=2, persistent_phase=False)
    graph.criticality_probe_recapture = True
    graph.assert_capture_allowed(rank=2, persistent_phase=True)


# --------------------------------------------------------------------------- #
# failed-bucket quarantine (adapter-owned since E2-c)
# --------------------------------------------------------------------------- #


def test_a_failed_bucket_is_added_and_filters_the_capture_list():
    from batchgen.models.glm.glm5.cuda_graph_adapter import Glm5CudaGraphAdapter

    adapter = Glm5CudaGraphAdapter(
        model_config=SimpleNamespace(),
        engine_config=SimpleNamespace(),
        world_size=1,
        rank=0,
    )
    adapter.record_capture_failure(bucket=64)
    adapter.record_capture_failure(bucket=64)

    assert adapter._failed_buckets == {64}
    bucket_sizes = [1, 16, 64, 128]
    assert [
        bucket
        for bucket in bucket_sizes
        if bucket not in adapter._failed_buckets
    ] == [1, 16, 128]


def test_the_capture_loop_filters_against_the_adapters_failed_set():
    # E2-c: failed_buckets lives exclusively on Glm5CudaGraphAdapter;
    # GraphRuntime is model-agnostic and check_capture_reuse filters against it.
    src = inspect.getsource(GraphRuntime.setup_cuda_graphs)
    assert "capture_reuse_snapshot()" not in src
    adapter_src = (
        _ROOT / "batchgen" / "models" / "glm" / "glm5" / "cuda_graph_adapter.py"
    ).read_text()
    assert "self._failed_buckets" in adapter_src


# --------------------------------------------------------------------------- #
# bucket sizes: one owner
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "max_bucket,num_buckets,expected",
    [
        (256, 9, [1, 2, 4, 8, 16, 32, 64, 128, 256]),
        (256, 16, [1, 2, 3, 4, 6, 10, 14, 20, 28, 40, 56, 80, 128, 160, 192, 256]),
        (16, 16, list(range(1, 17))),
        (128, 16, [1, 2, 3, 4, 5, 7, 10, 14, 20, 24, 32, 48, 64, 80, 96, 128]),
        (128, 1, [128]),
    ],
)
def test_bucket_sizes_match_the_generator_the_worker_used_to_carry(
    max_bucket, num_buckets, expected
):
    """The values the deleted worker copy produced, by its own docstring."""
    assert generate_bucket_sizes(max_bucket, num_buckets) == expected


def test_the_package_implements_the_generator_exactly_once():
    """One implementation, and no delegating copy.

    The worker used to carry a second copy of the geometric spacing (its
    ``_generate_bucket_sizes`` static method) while ``buckets.py``'s docstring
    already claimed the move had happened. GraphRuntime's delegating method
    went dead once the worker took its ladder from ``decode_graph_bucket_sizes``
    (main 1c372209) and was deleted.
    """
    implementations, delegators = [], []
    for path in sorted((_ROOT / "batchgen").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not (
                isinstance(node, ast.FunctionDef)
                and node.name in {"generate_bucket_sizes", "_generate_bucket_sizes"}
            ):
                continue
            where = f"{path.relative_to(_ROOT)}:{node.lineno}"
            body = [
                stmt
                for stmt in node.body
                if not (
                    isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                )
            ]
            is_delegation = (
                len(body) == 2
                and isinstance(body[0], ast.ImportFrom)
                and isinstance(body[1], ast.Return)
                and isinstance(body[1].value, ast.Call)
            )
            (delegators if is_delegation else implementations).append(where)
    assert len(implementations) == 1, implementations
    assert implementations[0].startswith(
        "batchgen/cuda_graph/buckets.py"
    ), implementations
    assert not delegators, delegators

    # The algorithm's inner helper exists only inside that one implementation.
    helpers = [
        f"{path.relative_to(_ROOT)}:{node.lineno}"
        for path in sorted((_ROOT / "batchgen").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "_round_nice"
    ]
    assert len(helpers) == 1, helpers
    assert helpers[0].startswith("batchgen/cuda_graph/buckets.py"), helpers


# --------------------------------------------------------------------------- #
# adapter handle
# --------------------------------------------------------------------------- #


class _RealAdapter(ModelCudaGraphAdapter):
    def __init__(self):
        self.released = []

    def advertised_modes(self):
        return [GraphMode.WHOLE_MODEL]

    def is_supported(self, *a, **k):
        return True

    def select_buckets(self, *a, **k):
        return []

    def build_segments(self, *a, **k):
        return None

    def capture_signature(self, *a, **k):
        return ()

    def capture_inputs_for(self, *a, **k):
        return {}

    def eligibility(self, *a, **k):
        return None

    def prepare_replay_inputs(self, *a, **k):
        return {}

    def stage_post_graph_kv(self, *a, **k):
        return None

    def run_eager_reference(self, *a, **k):
        return {}


def test_a_model_without_an_adapter_leaves_the_handle_none():
    graph = GraphRuntime()
    graph.adopt_adapter(SimpleNamespace(), model_name="no-adapter-model")
    assert graph.cuda_graph_adapter is None


def test_a_real_adapter_is_adopted():
    graph = GraphRuntime()
    adapter = _RealAdapter()
    graph.adopt_adapter(
        SimpleNamespace(get_cuda_graph_adapter=lambda: adapter),
        model_name="real-model",
    )
    assert graph.cuda_graph_adapter is adapter


def test_a_duck_typed_adapter_is_rejected_at_adoption():
    class LooksRight:
        def advertised_modes(self):
            return [GraphMode.EAGER]

    graph = GraphRuntime()
    with pytest.raises(RuntimeError) as excinfo:
        graph.adopt_adapter(
            SimpleNamespace(get_cuda_graph_adapter=lambda: LooksRight()),
            model_name="duck-model",
        )
    message = str(excinfo.value)
    assert "'duck-model'" in message
    assert "ModelCudaGraphAdapter" in message
    assert "batchgen.cuda_graph.adapter.ModelCudaGraphAdapter" in message


# --------------------------------------------------------------------------- #
# per-step seam objects
# --------------------------------------------------------------------------- #


def test_make_batch_state_builds_the_adapter_snapshot():
    state = GraphRuntime().make_batch_state(
        local_bsz=2,
        max_rank_bsz=4,
        rank_token_counts=None,
        cache_seqlens=None,
        position_ids=None,
        max_seqlen=17,
        cur_batch_sequence_ids=("a", "b"),
        gpu_kv_manager=None,
        decode_iter=0,
        input_ids=None,
        device=None,
    )
    assert (state.local_bsz, state.max_rank_bsz, state.max_seqlen) == (2, 4, 17)
    assert state.cur_batch_sequence_ids == ("a", "b")


# --------------------------------------------------------------------------- #
# shutdown
# --------------------------------------------------------------------------- #


def test_drop_refs_clears_exactly_the_three_retaining_refs():
    graph = GraphRuntime()
    graph.cuda_graph_adapter = _RealAdapter()
    graph.cuda_graph_manager = object()
    graph.whole_model_segment = object()
    graph.whole_model_graph = True
    graph.decode_graph_captures = 1

    graph.drop_refs_for_shutdown()

    for name in (
        "cuda_graph_adapter",
        "cuda_graph_manager",
        "whole_model_segment",
    ):
        assert getattr(graph, name) is None, name
    # Nothing else is touched: the ordered shutdown nulls these three only
    # (the two Phase-C managers it also nulled were deleted in S6).
    assert graph.whole_model_graph is True
    assert graph.decode_graph_captures == 1


def test_drop_refs_is_idempotent():
    graph = GraphRuntime()
    graph.cuda_graph_manager = object()
    graph.drop_refs_for_shutdown()
    graph.drop_refs_for_shutdown()
    assert graph.cuda_graph_manager is None


def test_the_adapter_ref_is_dropped_before_the_manager_and_the_segment():
    """Order is load-bearing: the adapter's ``_ctx`` holds the other refs."""
    source = Path(
        GraphRuntime.__module__.replace(".", "/") + ".py"
    )
    tree = ast.parse((_ROOT / source).read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "drop_refs_for_shutdown"
    )
    order = [
        node.targets[0].attr
        for node in method.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Attribute)
    ]
    assert order == [
        "cuda_graph_adapter",
        "cuda_graph_manager",
        "whole_model_segment",
    ], order


def test_the_ordered_shutdown_calls_the_runtime_instead_of_five_setattrs():
    loop = (_ROOT / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py").read_text()
    lifecycle = (
        _ROOT / "batchgen" / "worker" / "worker_lifecycle_engine.py"
    ).read_text()
    assert "teardown_runtime_resources(" in loop
    assert "graph.drop_refs_for_shutdown()" in lifecycle
    for old in (
        '"_cuda_graph_adapter"',
        '"_cuda_graph_manager"',
        '"_glm5_moe_cuda_graph_manager"',
        '"_glm5_layer_cuda_graph_manager"',
        '"_whole_model_segment"',
    ):
        assert old not in loop, old
        assert old not in lifecycle, old


def test_graph_runtime_never_names_worker():
    """The real runtime accepts values, never a worker or a worker rebind."""
    path = _ROOT / "batchgen" / "worker" / "graph_runtime.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "GraphRuntime"
    )
    methods = {
        node.name for node in cls.body if isinstance(node, ast.FunctionDef)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg != "worker", ast.dump(node)
        if isinstance(node, ast.Name):
            assert node.id not in {"worker", "BatchGenWorker"}, node.lineno
            if node.id == "self":
                assert isinstance(node.ctx, ast.Load), node.lineno
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "self":
                assert node.attr in set(GraphRuntime.__slots__) | methods, (node.lineno, node.attr)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "batchgen_worker" not in ast.unparse(node), node.lineno

    # Deleted ferry dataclasses & sentinel must be gone.
    top_names = {
        getattr(n, "name", None) for n in tree.body if isinstance(n, ast.ClassDef)
    }
    assert "GraphSetupContext" not in top_names
    assert "GraphSetupOutcome" not in top_names
    assert not any(
        isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "GRAPH_SETUP_UNCHANGED" for t in n.targets)
        for n in tree.body
    )

    setup = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "setup_cuda_graphs"
    )
    assert [arg.arg for arg in setup.args.args] == ["self", "gpu_manager"]
    assert not setup.args.posonlyargs
    assert setup.args.vararg is None and setup.args.kwarg is None
    assert not any(
        ast.unparse(d) in {"staticmethod", "classmethod"}
        for d in setup.decorator_list
    )
    assert not any(isinstance(node, (ast.Yield, ast.YieldFrom)) for node in ast.walk(setup))


def test_stale_graph_release_preserves_instance_guard_and_drops_buckets():
    graph = GraphRuntime()
    dropped = []
    graph.cuda_graph_manager = SimpleNamespace(
        bucketing=SimpleNamespace(bucket_sizes=[1, 4]), drop_bucket=dropped.append,
    )
    graph.criticality_probe = object()
    graph.record_capture()
    assert graph._captured_fields == {"cuda_graph_manager"}
    graph.release_stale_whole_model_graph_state(torch_device="cpu")
    assert not graph._captured_fields
    assert dropped == [1, 4]
    assert graph.decode_graph_captures == 1
    assert graph.criticality_probe is None
    assert not graph.state_present()


def test_keep_requires_every_owner_and_retire_detects_any_survivor():
    graph = GraphRuntime()
    graph.cuda_graph_manager = object()
    graph.whole_model_segment = object()
    graph.record_capture()
    first, second = [1], [2]
    for name, state in (("first", first), ("second", second)):
        graph.record_capture(CapturedGraphOwner(name, state.__len__, state.clear))
    graph.assert_state_kept(rank=0)
    graph.whole_model_segment = None
    with pytest.raises(RuntimeError, match="whole_model_segment"):
        graph.assert_state_kept(rank=0)
    graph.whole_model_segment = object()
    first.clear()
    assert not graph.state_present()
    with pytest.raises(RuntimeError, match="first"):
        graph.assert_state_kept(rank=0)
    with pytest.raises(RuntimeError, match="second"):
        graph.assert_no_live_graphs("retire", rank=0)
    graph.release_decode_instance()
    assert not second
    graph.assert_no_live_graphs("retire", rank=0)


@pytest.mark.parametrize("shutdown", [False, True])
def test_release_cannot_hide_a_live_owner(shutdown):
    graph = GraphRuntime()
    graph.record_capture(CapturedGraphOwner("stuck", lambda: True, lambda: None))
    with pytest.raises(RuntimeError, match="stuck"):
        if shutdown:
            graph.drop_refs_for_shutdown()
        else:
            graph.release_decode_instance()
    assert graph.decode_graph_captures == 1
    assert graph.live_graph_owners() == ("stuck",)


def test_deep_free_releases_verify_before_model_deletion():
    worker = _deep_free_worker(held=False)
    released = []
    runtime = SimpleNamespace(sequences={}, has_captured_verify_graphs=True,
                              on_sequences_evicted=lambda ids: None)

    def release():
        released.append(worker.model)
        runtime.has_captured_verify_graphs = False

    runtime.release_verify_graphs = release
    worker._spec_runtime = runtime
    worker.decode_lifecycle_observer = PhaseLifecycleObserver(runtime)
    worker._graph.record_capture(CapturedGraphOwner.verify("verify", runtime))
    model = worker.model
    worker._deep_free()
    assert released == [model]
    assert worker.model is None
    worker._graph.assert_no_live_graphs("retire", rank=0)
