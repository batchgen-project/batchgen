"""Every streamed model forward of the worker runs inside one weight pass.

The core engine leases a weight only inside a pass (begin_weight_pass /
end_weight_pass), so the worker arms one per forward, carries the next one
while another forward follows, and closes every pass it armed before a loop
exits or a phase installs its weight-copy lists. A forward that raises stops
the producer and aborts its passes instead of draining them.

batchgen_worker imports the whole engine, so ``_WeightPasses`` is compiled in
isolation against a fake core engine and the wiring is checked statically.
"""
import ast
import contextlib
import copy
import logging
import math
import re
import time
from pathlib import Path

import pytest

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
TREE = ast.parse(WORKER.read_text())
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"
ENGINE_TREE = ast.parse(ENGINE.read_text())
WORKER_CLASS = next(
    node for node in TREE.body
    if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
)
DECODE_RUN = next(
    node for node in ENGINE_TREE.body
    if isinstance(node, ast.FunctionDef) and node.name == "run_decoupled_gpu_decode"
)
PREFILL_ENGINE = (
    Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "prefill_engine.py"
)
PREFILL_ENGINE_CLASS = next(
    node for node in ast.parse(PREFILL_ENGINE.read_text()).body
    if isinstance(node, ast.ClassDef) and node.name == "PrefillEngine"
)
# S5b: the prefill forwards moved verbatim to PrefillEngine (self = worker);
# their weight-pass statements are the same statements in the same order.
# Step 4: the one model pass both drivers share lives beside them.
PREFILL_ENGINE_FORWARDS = (
    "prefill", "prefill_prepacked", "_prefill_prepacked_pool",
    "_prefill_model_pass",
)


WEIGHT_PASSES = (
    Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "weight_passes.py"
)


def _load_weight_passes():
    klass = next(
        node for node in ast.parse(WEIGHT_PASSES.read_text()).body
        if isinstance(node, ast.ClassDef) and node.name == "WeightPasses"
    )
    namespace = {
        "contextmanager": contextlib.contextmanager,
        "logging": logging,
        "math": math,
        "time": time,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[copy.deepcopy(klass)], type_ignores=[])), str(WEIGHT_PASSES), "exec"),
        namespace)
    return namespace["WeightPasses"]


WeightPasses = _load_weight_passes()


class _CleanupError(RuntimeError):
    pass


class _ForwardError(RuntimeError):
    pass


class _StallError(RuntimeError):
    pass


class FakeEngine:
    """Records the pass calls and enforces the engine's pass contract."""

    def __init__(self, installed=True, cancel_error=None, end_error=None,
                 stop_error=None, abort_error=None):
        self.installed = installed
        self.cancel_error = cancel_error
        self.end_error = end_error
        self.stop_error = stop_error
        self.abort_error = abort_error
        self.producer_running = True
        self.calls = []
        self.open = []
        # Passes begun with produce_only=True (the engine marks only a real pass).
        self.produce_only = set()
        self._next = 1

    def stop_h2d_worker(self):
        # The engine joins the producer, then raises a recorded failure.
        self.producer_running = False
        self.calls.append("stop")
        if self.stop_error is not None:
            raise self.stop_error

    def abort_weight_passes(self):
        assert not self.producer_running, "abort requires a stopped producer"
        aborted = list(self.open)
        self.open = []
        self.calls.append(("abort", aborted))
        if self.abort_error is not None:
            raise self.abort_error
        return {"passes": len(aborted), "pending_skips": 0, "freed": {},
                "daemon_leases": 0, "schedule_lost": False}

    def begin_weight_pass(self, produce_only=False):
        if not self.installed:
            self.calls.append(("begin", 0))
            return 0
        assert len(self.open) < 2, "at most two passes may be open"
        pass_id = self._next
        self._next += 1
        self.open.append(pass_id)
        if produce_only:
            self.produce_only.add(pass_id)
        self.calls.append(("begin", pass_id))
        return pass_id

    def end_weight_pass(self, pass_id):
        assert pass_id != 0
        assert self.open and self.open[0] == pass_id, "only the oldest pass ends"
        if self.end_error is not None:
            # The drain timed out: the pass stays open.
            self.calls.append(("end failed", pass_id))
            raise self.end_error
        self.open.pop(0)
        self.calls.append(("end", pass_id))
        return {
            "pass": pass_id,
            "copied": {"routed_expert": 3},
            "skipped": {"routed_expert": 1},
            "released_on_landing": {},
            "carried": 2,
        }

    def cancel_weight_pass(self, pass_id):
        assert pass_id != 0
        assert pass_id in self.open
        self.calls.append(("cancel", pass_id))
        if self.cancel_error is not None:
            raise self.cancel_error
        return {"pass": pass_id, "freed_present": 0,
                "release_on_landing": 0, "pending": 0}


def test_plain_pass_begins_before_and_ends_after_the_forward(caplog):
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=3)

    with caplog.at_level(logging.INFO):
        with passes.scope("prefill"):
            passes.begin()
            engine.calls.append("forward")
            passes.end()

    assert engine.calls == [("begin", 1), "forward", ("end", 1)]
    assert engine.open == []
    assert passes.totals == {
        "passes": 1,
        "copied": {"routed_expert": 3},
        "skipped": {"routed_expert": 1},
        "released_on_landing": {},
        "carried": 2,
    }
    assert (
        "[WEIGHT_PASS] rank 3 pass 1 copied=routed_expert:3 "
        "skipped=routed_expert:1 released_on_landing=- carried=2"
    ) in caplog.messages


def test_carry_arms_the_next_pass_at_the_start_and_the_next_forward_reuses_it():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)

    with passes.scope("prefill"):
        for index in range(3):
            passes.begin(carry=index + 1 < 3)
            engine.calls.append(f"forward {index}")
            passes.end()

    assert engine.calls == [
        ("begin", 1), ("begin", 2), "forward 0", ("end", 1),
        ("begin", 3), "forward 1", ("end", 2),
        "forward 2", ("end", 3),
    ]
    assert engine.open == []
    assert passes.totals["passes"] == 3


def test_leaving_the_scope_cancels_and_ends_a_carried_pass_that_will_not_run():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)

    with passes.scope("decode"):
        passes.begin(carry=True)
        passes.end()

    assert engine.calls == [
        ("begin", 1), ("begin", 2), ("end", 1), ("cancel", 2), ("end", 2),
    ]
    assert engine.open == []
    # A phase install closes again; nothing is left to close.
    passes.close()
    assert engine.calls[-1] == ("end", 2)


def test_a_carried_pass_keeps_the_produce_only_mark_it_was_begun_with():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)

    with passes.scope("prefill"):
        for index in range(2):
            passes.begin(carry=index + 1 < 2, produce_only=True)
            passes.end()

    # The carried pass is marked when it is begun, not when it is taken.
    assert engine.calls == [("begin", 1), ("begin", 2), ("end", 1), ("end", 2)]
    assert engine.produce_only == {1, 2}

    for carried, taken in ((True, False), (False, True)):
        engine = FakeEngine()
        passes = WeightPasses(engine, rank=0)
        with pytest.raises(RuntimeError, match="was carried as"):
            with passes.scope("prefill"):
                passes.begin(carry=True, produce_only=carried)
                passes.end()
                passes.begin(produce_only=taken)
        # The refused begin leaves the carried pass open; the scope aborts it.
        assert engine.calls[-2:] == ["stop", ("abort", [2])]
        assert engine.produce_only == ({1, 2} if carried else set())


def test_an_install_time_close_ends_a_pass_left_open():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)
    # A carried pass whose loop never reached its scope exit.
    passes._carried = engine.begin_weight_pass()

    passes.close()

    assert engine.calls == [("begin", 1), ("cancel", 1), ("end", 1)]
    assert engine.open == []


def test_a_forward_that_raises_stops_the_producer_then_aborts_its_passes():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)
    failure = _ForwardError("forward failed")

    with pytest.raises(_ForwardError) as raised:
        with passes.scope("prefill"):
            passes.begin(carry=True)
            raise failure

    assert raised.value is failure
    assert raised.value.__context__ is None
    # No cancel and no end: ending would drain the producer.
    assert engine.calls == [("begin", 1), ("begin", 2), "stop", ("abort", [1, 2])]
    assert engine.open == []
    assert passes._current is None and passes._carried is None
    # The next install closes again; nothing is left to close.
    passes.close()
    assert engine.calls[-1] == ("abort", [1, 2])


def test_an_end_that_cannot_drain_aborts_and_reraises_the_drain_error():
    stall = _StallError("weight stream stalled")
    engine = FakeEngine(end_error=stall)
    passes = WeightPasses(engine, rank=0)

    with pytest.raises(_StallError) as raised:
        with passes.scope("decode"):
            passes.begin(carry=True)
            passes.end()

    assert raised.value is stall
    assert engine.calls == [
        ("begin", 1), ("begin", 2), ("end failed", 1), "stop", ("abort", [1, 2]),
    ]
    assert passes._current is None and passes._carried is None


def test_a_raise_with_no_open_pass_makes_no_engine_call():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)

    with pytest.raises(_ForwardError):
        with passes.scope("prefill"):
            passes.begin()
            passes.end()
            raise _ForwardError("after the last forward")

    assert engine.calls == [("begin", 1), ("end", 1)]
    assert engine.producer_running

    nothing_installed = FakeEngine(installed=False)
    passes = WeightPasses(nothing_installed, rank=0)
    with pytest.raises(_ForwardError):
        with passes.scope("decode"):
            passes.begin(carry=True)
            raise _ForwardError("forward failed")
    assert nothing_installed.calls == [("begin", 0)]


def test_a_producer_failure_from_the_stop_is_chained_and_the_abort_still_runs():
    producer = _CleanupError("HtoD producer failed: copy failed")
    engine = FakeEngine(stop_error=producer)
    passes = WeightPasses(engine, rank=0)
    failure = _ForwardError("forward failed")

    with pytest.raises(_ForwardError) as raised:
        with passes.scope("prefill"):
            passes.begin()
            raise failure

    assert raised.value is failure
    assert raised.value.__context__ is producer
    assert engine.calls == [("begin", 1), "stop", ("abort", [1])]
    assert engine.open == []


def test_a_failed_abort_is_chained_and_forgets_the_passes():
    cleanup = _CleanupError("abort refused")
    engine = FakeEngine(abort_error=cleanup)
    passes = WeightPasses(engine, rank=0)
    failure = _ForwardError("forward failed")

    with pytest.raises(_ForwardError) as raised:
        with passes.scope("prefill"):
            passes.begin(carry=True)
            raise failure

    assert raised.value is failure
    assert raised.value.__context__ is cleanup
    # Nothing is cancelled or ended later for a pass the engine dropped.
    assert passes._current is None and passes._carried is None
    passes.close()
    assert engine.calls[-1] == ("abort", [1, 2])


def test_stop_and_abort_failures_are_both_chained_behind_the_forward_error():
    producer = _CleanupError("HtoD producer failed")
    cleanup = _CleanupError("abort refused")
    engine = FakeEngine(stop_error=producer, abort_error=cleanup)
    passes = WeightPasses(engine, rank=0)
    failure = _ForwardError("forward failed")

    with pytest.raises(_ForwardError) as raised:
        with passes.scope("prefill"):
            passes.begin()
            raise failure

    assert raised.value is failure
    assert raised.value.__context__ is cleanup
    assert cleanup.__context__ is producer


def test_a_cancel_failure_on_a_normal_exit_is_raised():
    cleanup = _CleanupError("cancel refused")
    engine = FakeEngine(cancel_error=cleanup)
    passes = WeightPasses(engine, rank=0)

    with pytest.raises(_CleanupError) as raised:
        with passes.scope("decode"):
            passes.begin(carry=True)
            passes.end()

    assert raised.value is cleanup
    assert "stop" not in engine.calls


def test_pass_zero_is_a_no_op(caplog):
    engine = FakeEngine(installed=False)
    passes = WeightPasses(engine, rank=0)

    with caplog.at_level(logging.INFO):
        with passes.scope("decode"):
            for _ in range(2):
                passes.begin(carry=True)
                passes.end()

    # Nothing installed: one begin per forward, no carry, end or cancel.
    assert engine.calls == [("begin", 0), ("begin", 0)]
    assert passes.totals["passes"] == 0
    assert not any("[WEIGHT_PASS]" in message for message in caplog.messages)


def test_decode_logs_one_summary_per_loop_exit(caplog):
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=5)

    with caplog.at_level(logging.INFO):
        with passes.scope("decode"):
            for _ in range(4):
                passes.begin(carry=True)
                passes.end()

    lines = [m for m in caplog.messages if "[WEIGHT_PASS]" in m]
    # Four steps plus the carried pass of the step that never ran.
    assert lines == [
        "[WEIGHT_PASS] rank 5 decode passes=5 copied=routed_expert:15 "
        "skipped=routed_expert:5 released_on_landing=- carried=10"
    ]


def test_misuse_fails_loud():
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)

    with pytest.raises(RuntimeError, match="outside a scope"):
        passes.begin()
    with pytest.raises(RuntimeError, match="no weight pass to end"):
        passes.end()
    with passes.scope("prefill"):
        with pytest.raises(RuntimeError, match="inside the prefill one"):
            with passes.scope("decode"):
                pass
        passes.begin()
        with pytest.raises(RuntimeError, match="was not ended"):
            passes.begin()
        passes.end()
    assert engine.open == []


# --------------------------------------------------------------------------- #
#  Static wiring of the worker
# --------------------------------------------------------------------------- #


def _method(name):
    if name == "decoding_continuous":
        # S4b: body moved to decode_engine.DecoupledGpuDecode.run; same statements, same order.
        return DECODE_RUN
    owner = PREFILL_ENGINE_CLASS if name in PREFILL_ENGINE_FORWARDS else WORKER_CLASS
    return next(
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _parents(function):
    parents = {}
    for node in ast.walk(function):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


def _ancestors(node, parents):
    while node in parents:
        node = parents[node]
        yield node


def _is_pass_call(node, name):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == name
        and ast.unparse(node.func.value)
        in ("self._weight_passes", "ctx._weight_passes", "weight_passes")
    )


def _scope_phases(with_node):
    return [
        item.context_expr.args[0].value
        for item in with_node.items
        if _is_pass_call(item.context_expr, "scope")
    ]


def _forward_calls(function, matches):
    return [
        node for node in ast.walk(function)
        if isinstance(node, ast.Call) and matches(ast.unparse(node.func))
    ]


def _assert_in_a_pass(function, call, phase=None):
    """``call`` runs between a begin and an end of the forward loop's
    iteration, and that loop runs inside a weight-pass scope (of this or the
    calling method). The forward loop is the innermost enclosing loop that
    begins passes: a decoder-layer call also sits inside the layer loop."""
    parents = _parents(function)
    loop = next(
        node for node in _ancestors(call, parents)
        if isinstance(node, (ast.For, ast.While))
        and any(_is_pass_call(n, "begin") for n in ast.walk(node))
    )
    begins = [n.lineno for n in ast.walk(loop) if _is_pass_call(n, "begin")]
    ends = [n.lineno for n in ast.walk(loop) if _is_pass_call(n, "end")]
    assert any(line < call.lineno for line in begins), ast.unparse(call)
    assert any(line > call.lineno for line in ends), ast.unparse(call)
    scopes = [
        phases
        for node in _ancestors(loop, parents)
        if isinstance(node, ast.With)
        for phases in _scope_phases(node)
    ]
    if phase is not None:
        assert scopes == [phase], ast.unparse(call)
    return scopes


def _assert_called_in_scope(caller, callee, phase):
    parents = _parents(_method(caller))
    calls = _forward_calls(_method(caller), lambda name: name in (f"self.{callee}", callee))
    assert calls, (caller, callee)
    for call in calls:
        phases = [
            p for node in _ancestors(call, parents)
            if isinstance(node, ast.With) for p in _scope_phases(node)
        ]
        assert phases == [phase], (caller, callee)


def test_every_prefill_forward_runs_inside_a_weight_pass():
    calls = _forward_calls(_method("prefill"), _is_model_forward)
    assert calls, "prefill"
    for call in calls:
        _assert_in_a_pass(_method("prefill"), call, phase="prefill")

    # Step 4 of the three-step extraction: the prepacked and pooled drivers
    # share ONE model pass. The decoder-layer drives live there (and only
    # there), while each driver's loop still begins and ends a weight pass
    # around its one pass call.
    model_pass = _method("_prefill_model_pass")
    layer_calls = _forward_calls(model_pass, lambda func: func == "decoder_layer")
    assert len(layer_calls) == 2
    assert not [n for n in ast.walk(model_pass) if _is_pass_call(n, "begin")]
    assert not [n for n in ast.walk(model_pass) if _is_pass_call(n, "end")]

    prepacked = _method("prefill_prepacked")
    calls = _forward_calls(
        prepacked, lambda func: func in ("self._prefill_model_pass", "_prefill_model_pass")
    )
    assert len(calls) == 1
    _assert_in_a_pass(prepacked, calls[0], phase="prefill")

    pool = _method("_prefill_prepacked_pool")
    calls = _forward_calls(
        pool, lambda func: func in ("self._prefill_model_pass", "_prefill_model_pass")
    )
    assert len(calls) == 1
    # The pooled wave's scope is opened by its only caller.
    assert _assert_in_a_pass(pool, calls[0]) == []
    _assert_called_in_scope("prefill_prepacked", "_prefill_prepacked_pool", "prefill")


def test_every_transport_only_prefill_pass_is_a_weight_pass():
    generate = _method("generate")
    calls = _forward_calls(
        generate,
        lambda func: func in {
            "self.parallel_manager.run_streamed_sp8_transport_only_prefill",
            "self.parallel_manager.run_resident_ep_collective_only_prefill",
        },
    )
    assert len(calls) == 2
    for call in calls:
        _assert_in_a_pass(generate, call, phase="prefill")


def test_every_decode_step_runs_inside_a_weight_pass():
    decode_fwd = next(
        n for n in ENGINE_TREE.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "execute_decode_step_forward_and_sample"
    )
    calls = _forward_calls(decode_fwd, lambda func: func == "decode_model_forward")
    assert len(calls) == 1
    begins = [n.lineno for n in ast.walk(decode_fwd) if _is_pass_call(n, "begin")]
    ends = [n.lineno for n in ast.walk(decode_fwd) if _is_pass_call(n, "end")]
    assert any(line < calls[0].lineno for line in begins)
    assert any(line > calls[0].lineno for line in ends)

    # One scope around the whole call, so every return of the decode loop
    # closes the pass the last step carried.
    _assert_called_in_scope("generate", "decoding_continuous", "decode")


# Every way the worker drives the model: the model or its inner model (called
# or ``.forward``), a decoder layer, an indexed ``layers[...]`` entry, or a
# probing re-run of the model.
MODEL_FORWARD = re.compile(
    r"(?:self\.|ctx\.)?_?model(\.model)?(\.forward)?"
    r"|decoder_layer"
    r"|.*\.layers\[.+\](\.forward)?"
    r"|.*\brun_model_with_probes"
)

# Model forwards that run outside every weight pass (empty after E2-c moved
# eager graph-compare reruns into ModelCudaGraphAdapter.run_eager_reference).
UNSTREAMED_FORWARDS: dict = {}


def _is_model_forward(func):
    return MODEL_FORWARD.fullmatch(func) is not None


def test_no_other_model_forward_escapes_the_weight_passes():
    """Every eager model forward or decoder-layer drive is one of the wrapped
    sites or a listed unstreamed one; ``_decode_model_forward`` is the
    forward itself."""
    wrapped = {
        "prefill", "_prefill_model_pass", "_decode_model_forward",
    }
    found = set()
    engine_fns = [n for n in ENGINE_TREE.body if isinstance(n, ast.FunctionDef)]
    functions = [*WORKER_CLASS.body, *engine_fns, *PREFILL_ENGINE_CLASS.body]
    for function in functions:
        if not isinstance(function, ast.FunctionDef):
            continue
        owner = function.name
        for call in _forward_calls(function, _is_model_forward):
            site = (owner, ast.unparse(call.func))
            if site in UNSTREAMED_FORWARDS:
                found.add(site)
                continue
            assert owner in wrapped, site
    # The list holds no stale entry.
    assert found == set(UNSTREAMED_FORWARDS)
    callers = {
        function.name
        for function in functions
        if isinstance(function, ast.FunctionDef)
        and _forward_calls(
            function,
            lambda func: func in ("self._decode_model_forward", "decode_model_forward"),
        )
    }
    assert callers == {"execute_decode_step_forward_and_sample"}


def test_the_unstreamed_forwards_only_rerun_a_graph_replay():
    """Each listed site sits in the graph-replay branch of a decode step,
    which arms no pass, inside the compare's forced-eager block."""
    for (name, callee), reason in UNSTREAMED_FORWARDS.items():
        function = next(
            n for n in ENGINE_TREE.body
            if isinstance(n, ast.FunctionDef) and n.name == name
        )
        parents = _parents(function)
        calls = _forward_calls(function, lambda func: func == callee)
        assert len(calls) == 1, (name, callee)
        lineage = [calls[0], *_ancestors(calls[0], parents)]
        assert any(
            isinstance(node, ast.With)
            and any(
                ast.unparse(item.context_expr) == "force_segmented_graph_eager()"
                for item in node.items
            )
            for node in lineage
        ), reason
        graph_branch = next(
            node for node in lineage
            if isinstance(node, ast.If) and ast.unparse(node.test) == "use_graph"
        )
        assert any(statement in lineage for statement in graph_branch.body), reason
        branch_calls = [
            node for statement in graph_branch.body
            for node in ast.walk(statement) if isinstance(node, ast.Call)
        ]
        assert any(
            ast.unparse(node.func) == "graph_state.cuda_graph_manager.replay"
            for node in branch_calls
        ), reason
        assert not any(
            _is_pass_call(node, "begin") for node in branch_calls
        ), reason


def test_worker_calls_no_removed_weight_buffer_binding():
    removed = {"clear_weight_copy_queue", "get_weights_pinned", "clear_expert_buffer"}
    called = {
        node.func.attr
        for node in ast.walk(TREE)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert not removed & called


def test_profiled_prefill_records_the_pass_counts_without_stopping_the_producer():
    prefill = _method("prefill_prepacked")
    (profile,) = _calls_named(prefill, "self._parallel_manager.emit_prefill_profile_log")
    bindings = {kw.arg: ast.unparse(kw.value) for kw in profile.keywords}
    assert bindings["weight_passes"] == "self._weight_passes"
    assert bindings["core_engine"] == "self._core_engine"
    k3_psm_path = (
        Path(__file__).resolve().parents[1]
        / "batchgen"
        / "models"
        / "moonshotai"
        / "kimi_linear"
        / "Parallel_Strategy_Manager.py"
    )
    k3_psm_tree = ast.parse(k3_psm_path.read_text())
    k3_profile_log = next(
        node for node in ast.walk(k3_psm_tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "emit_prefill_profile_log"
    )
    for function in (prefill, k3_profile_log):
        assert not any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "stop_h2d_worker"
            for node in ast.walk(function)
        )
    record = next(
        node for node in ast.walk(k3_profile_log)
        if isinstance(node, ast.Dict)
        and any(
            isinstance(key, ast.Constant) and key.value == "weight_stream"
            for key in node.keys
        )
    )
    values = {key.value: ast.unparse(value)
              for key, value in zip(record.keys, record.values)}
    assert values["weight_stream"] == "core_engine.get_weight_stream_profile()"
    assert values["weight_passes"] == "weight_passes.totals"


# The two worker methods that stop the producer: the prefill install, and the
# exit step of every phase transition (_transition_phase), which runs before a
# decode install. They replaced the per-case decode build and persistent
# activation stops when the worker moved to the phase-lifecycle state machine.
INSTALL_PATHS = (
    "_install_prefill_weight_copy_pipeline",
    "_prepare_phase_exit",
)

WORKER_ENGINE_MODULES = sorted(
    (Path(__file__).resolve().parents[1] / "batchgen" / "worker").glob("*.py")
)


def _calls_attr(function, attr):
    return [
        n for n in ast.walk(function)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
        and n.func.attr == attr
    ]


def _calls_named(function, name):
    return [
        n for n in ast.walk(function)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == name
    ]


def _worker_methods():
    return [n for n in WORKER_CLASS.body if isinstance(n, ast.FunctionDef)]


def _prefill_engine_fn(name):
    path = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "prefill_engine.py"
    tree = ast.parse(path.read_text())
    return next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)


def test_every_install_path_closes_the_weight_passes_before_stopping():
    installer_fn = _prefill_engine_fn("install_prefill_weight_copy_pipeline")
    for name, function in (
        ("install_prefill_weight_copy_pipeline", installer_fn),
        ("_prepare_phase_exit", _method("_prepare_phase_exit")),
    ):
        closes = [n.lineno for n in ast.walk(function) if _is_pass_call(n, "close")]
        stops = [n.lineno for n in _calls_attr(function, "stop_h2d_worker")]
        assert closes and stops, name
        assert min(closes) < min(stops), name

    # No other worker method stops the producer, so no install path is
    # missed. _WeightPasses._abort stops it only after a forward raised.
    stopping = {
        function.name
        for function in _worker_methods()
        if _calls_attr(function, "stop_h2d_worker")
    }
    assert stopping == {"_prepare_phase_exit"}
    # Nor does any extracted engine outside install_prefill_weight_copy_pipeline
    # (and replica_transport_engine's staggered queue update inside install_replica_transport).
    for module in WORKER_ENGINE_MODULES:
        tree = ast.parse(module.read_text())
        for attr in ("stop_h2d_worker", "set_weight_copy_queue"):
            calls = _calls_attr(tree, attr)
            if module.name == "prefill_engine.py":
                in_installer = _calls_attr(installer_fn, attr)
                assert len(calls) == len(in_installer), (module.name, attr)
            elif module.name == "replica_transport_engine.py" and attr == "set_weight_copy_queue":
                assert len(calls) == 1, (module.name, attr)
            elif module.name == "weight_passes.py" and attr == "stop_h2d_worker":
                # WeightPasses._abort stops the producer only after a forward raised.
                assert len(calls) == 1, (module.name, attr)
            else:
                assert not calls, (module.name, attr)

    # Every transition out of a live phase runs the exit step before the
    # next phase is entered.
    transition = _method("_transition_phase")
    exits = _calls_named(transition, "self._prepare_phase_exit")
    enters = _calls_attr(transition, "phase_enter")
    assert len(exits) == 1 and len(enters) == 1
    assert exits[0].lineno < enters[0].lineno
    parents = _parents(transition)
    guards = [
        ast.unparse(node.test) for node in _ancestors(exits[0], parents)
        if isinstance(node, ast.If)
    ]
    assert guards == ["live is not None"]

    # A decode install follows the transition that stopped the producer.
    for function in _worker_methods():
        installs = _calls_named(function, "self._install_decode_weight_copy_queue")
        if not installs or function.name == "_install_decode_weight_copy_queue":
            continue
        transitions = _calls_named(function, "self._transition_phase")
        assert transitions, function.name
        for install in installs:
            assert any(t.lineno < install.lineno for t in transitions), function.name


def test_every_phase_installs_its_schedule_through_one_installer():
    installing = {
        function.name
        for function in _worker_methods()
        if _calls_attr(function, "set_weight_copy_queue")
    }
    assert installing == {"_install_decode_weight_copy_queue"}
    # The replica transport only re-installs the prefill installer's own
    # schedule, after the installer set it and before the producer starts.
    replica_callers = {
        function.name
        for function in _worker_methods()
        if any(
            isinstance(n, ast.Attribute)
            and n.attr == "install_replica_transport"
            for n in ast.walk(function)
        )
    }
    assert not replica_callers
    assert {
        fn.name for fn in _worker_methods()
        if _calls_named(fn, "install_prefill_weight_copy_pipeline")
    } == {"_install_prefill_weight_copy_pipeline"}
    installer = _prefill_engine_fn("install_prefill_weight_copy_pipeline")
    queue_sets = [n.lineno for n in _calls_attr(installer, "set_weight_copy_queue")]
    starts = [n.lineno for n in _calls_attr(installer, "start_h2d_worker")]
    assert len(queue_sets) == 1 and len(starts) == 1
    assert len(_calls_named(installer, "cross_transport.install_replica_transport")) == 1
    installs = _calls_named(installer, "install_replica_transport")
    assert len(installs) == 2
    for call in installs:
        assert queue_sets[0] < call.lineno < starts[0]
    replica_tree = ast.parse(
        (Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "replica_transport_engine.py").read_text()
    )
    transport_cls = next(
        n for n in replica_tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CrossNodeTransport"
    )
    replica = next(
        n for n in transport_cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "install_replica_transport"
    )
    assert not _calls_attr(replica, "start_h2d_worker")
    assert [ast.unparse(n.args[0]) for n in _calls_attr(
        replica, "set_weight_copy_queue")] == ["staggered"]

    # Every decode entry, including the persistent-phase build, installs the
    # decode schedule after it transitions, so its decode forwards never see
    # the prefill lists.
    decode_entries = {
        function.name
        for function in _worker_methods()
        if any(
            ast.unparse(call.args[0]) == "'decode'"
            for call in _calls_named(function, "self._desired_phase_key")
        )
    }
    assert decode_entries == {"_load_decode_model", "_build_persistent_phase_instances"}
    for name in decode_entries:
        function = _method(name)
        resolution = next(
            n.lineno for n in _calls_named(function, "self._desired_phase_key")
            if ast.unparse(n.args[0]) == "'decode'"
        )
        transitions = sorted(
            n.lineno for n in _calls_named(function, "self._transition_phase")
        )
        # The decode transition is the first one after the decode key; the
        # decode install sits between it and any later transition.
        into_decode = next(line for line in transitions if line > resolution)
        out_of_decode = next(
            (line for line in transitions if line > into_decode), float("inf")
        )
        assert any(
            into_decode < n.lineno < out_of_decode
            for n in _calls_named(function, "self._install_decode_weight_copy_queue")
        ), name


def test_the_weight_passes_are_bound_to_the_core_engine():
    source = ast.unparse(_method("_initialize_core_components"))
    assert "self._weight_passes = _WeightPasses(self.core_engine, self.rank)" in source
    assert "self._weight_passes = None" in ast.unparse(_method("__init__"))


@pytest.mark.parametrize("seconds", [-0.1, math.inf, -math.inf, math.nan, True, None, "1"])
def test_invalid_end_delay_preserves_previous_setting(seconds):
    passes = WeightPasses(FakeEngine(), rank=0)
    passes.set_end_delay(2.5)
    with pytest.raises(ValueError, match="finite and non-negative"):
        passes.set_end_delay(seconds)
    assert passes.end_delay_s == 2.5
    passes.set_end_delay(0.0)
    assert passes.end_delay_s == 0.0


def test_end_delay_sleeps_before_closing_a_prefill_pass_only(monkeypatch):
    engine = FakeEngine()
    passes = WeightPasses(engine, rank=0)
    passes.set_end_delay(2.5)
    sleeps = []
    monkeypatch.setattr(time, "sleep", lambda s: sleeps.append((s, list(engine.open))))

    with passes.scope("prefill"):
        passes.begin()
        passes.end()
    # The delay runs while the pass is still open, i.e. before end_weight_pass.
    assert sleeps == [(2.5, [1])]

    with passes.scope("decode"):
        passes.begin()
        passes.end()
    assert len(sleeps) == 1


def test_weight_pass_end_delay_parses_only_this_rank():
    func = next(
        node for node in TREE.body
        if isinstance(node, ast.FunctionDef) and node.name == "_weight_pass_end_delay"
    )
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[copy.deepcopy(func)], type_ignores=[])), str(WORKER), "exec"),
        namespace)
    parse = namespace["_weight_pass_end_delay"]

    assert parse(None, 5) == 0.0
    assert parse({"rank": 5, "seconds": 3}, 5) == 3.0
    assert parse({"rank": 4, "seconds": 3}, 5) == 0.0
    for bad in ({"rank": 5}, {"rank": "5", "seconds": 1}, {"rank": 5, "seconds": 0},
                {"rank": 5, "seconds": 61}, 7):
        with pytest.raises(ValueError):
            parse(bad, 5)


def test_prefill_config_installs_the_end_delay_before_the_forward():
    # The per-batch prefill config resolves its phase key first, and that
    # resolution reads the batch's debug flags, the end delay among them.
    # The body runs in PrefillEngine with explicit callables, so the pin
    # reads the engine's method, not the worker's delegator.
    config = next(
        node for node in PREFILL_ENGINE_CLASS.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_config_prefill_for_batch"
    )
    resolutions = [
        statement for statement in config.body
        if _calls_named(statement, "desired_phase_key")
    ]
    assert len(resolutions) == 1
    assert ast.unparse(resolutions[0]) == (
        "desired_key = desired_phase_key('prefill', "
        "wave_uuids=tuple(prefill_uuids))"
    )
    transitions = _calls_named(config, "transition_phase")
    assert transitions
    assert resolutions[0].lineno < min(t.lineno for t in transitions)

    resolve = _method("_desired_phase_key")
    prefill_guard = next(
        index for index, statement in enumerate(resolve.body)
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "phase != 'prefill'"
    )
    # Unconditional on the prefill path: a later statement of the body, not
    # nested under another branch.
    assert any(
        ast.unparse(statement) == (
            "self._weight_passes.set_end_delay(_weight_pass_end_delay("
            "prefill_debug.get('weight_pass_end_delay'), self.rank))"
        )
        for statement in resolve.body[prefill_guard + 1:]
    )
