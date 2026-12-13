"""D2: the step-observability engine never receives the worker.

The engine is a small real class that owns the observability state the worker
used to carry (the Nsight decode-capture counters and the phase-switch clock);
every other input arrives as a frozen ``DecodePhaseContext`` or as an explicit
value the worker's same-name delegator resolves. These tests make that
permanent: the engine file may not name the worker or rebind ``self``, its
``self`` may touch only the engine's own declared state and methods, and each
worker delegator builds the context / resolves the declared values before the
engine call.
"""

import ast
import logging
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "batchgen" / "worker" / "step_observability_engine.py"
WORKER = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"

# The engine-owned state (formerly worker attributes; single writer is the
# engine since D2) and nothing else.
ENGINE_STATE_FIELDS = {
    "_nsys_decode_profile_forward_count",
    "_nsys_decode_profile_started",
    "_nsys_decode_profile_stopped",
    "_phase_end",
}


def _engine_class() -> ast.ClassDef:
    tree = ast.parse(ENGINE.read_text())
    return next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "StepObservabilityEngine"
    )


def _engine_methods() -> dict:
    return {
        node.name: node for node in _engine_class().body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


# --------------------------------------------------------------------------- #
#  D2 permanence: the engine reads contexts and values, never a worker
# --------------------------------------------------------------------------- #


def test_engine_file_never_names_self_or_worker():
    """D2 permanence: no worker parameter and no ``self = worker`` rebinding.

    The boundary checker's census counts worker attributes only under the
    rebinding convention, so the moment either spelling comes back the census
    rises repo-wide; this local guard fails the suite in the same commit.
    ``self`` itself stays legal — it is the engine instance — so the companion
    guard below confines what it may reach.
    """
    tree = ast.parse(ENGINE.read_text())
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


def test_engine_self_touches_only_declared_engine_state():
    """Every ``self.<attr>`` in the engine file is engine state or an engine
    method: a worker attribute smuggled back through ``self`` cannot parse."""
    methods = _engine_methods()
    allowed = ENGINE_STATE_FIELDS | set(methods)
    for node in ast.walk(_engine_class()):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            assert node.attr in allowed, (node.attr, node.lineno)


def test_the_engine_owns_exactly_the_observability_state():
    """``__init__`` declares the four fields the worker used to carry — the
    nsys capture counters and the phase clock — and nothing more."""
    init = _engine_methods()["__init__"]
    assigned = {
        node.attr
        for stmt in ast.walk(init)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign))
        for node in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    }
    assert assigned == ENGINE_STATE_FIELDS
    # The worker no longer initializes (or owns) the migrated counters.
    worker_src = WORKER.read_text()
    for field in (
        "_nsys_decode_profile_forward_count",
        "_nsys_decode_profile_started",
        "_nsys_decode_profile_stopped",
        "_phase_end",
    ):
        assert f"self.{field}" not in worker_src, field


# --------------------------------------------------------------------------- #
#  Direct worker call sites pass contexts and values, never the worker
# --------------------------------------------------------------------------- #


def _worker_class() -> ast.ClassDef:
    tree = ast.parse(WORKER.read_text())
    return next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )


RETIRED_DELEGATORS = (
    "_log_batch_statistics",
    "_log_prefill_entry_hbm",
    "_log_decode_parameter_residency",
    "_log_phase_memory_ledger",
    "_warn_decode_graph_span_exceeded",
    "_nsys_prefill_profile_begin",
    "_nsys_prefill_profile_end",
    "_emit_prefix_cache_metric",
    "_prefix_host_resource_fields",
    "_warn_sampling_bad_rows",
    "_nsys_decode_profile_begin_forward",
    "_nsys_decode_profile_end_forward",
    "_mark_phase_end",
    "_pause_phase_switch_clock",
    "_resume_phase_switch_clock",
    "_log_phase_switch",
)


def _obs_calls_in_worker():
    """Return every direct call or functools.partial targeting ``self._step_observability_engine``."""
    tree = ast.parse(WORKER.read_text())
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Attribute)
            and isinstance(node.func.value.value, ast.Name)
            and node.func.value.value.id == "self"
            and node.func.value.attr == "_step_observability_engine"
        ):
            calls.append((node.func.attr, node, False))
        elif (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "partial"
            and node.args
            and isinstance(node.args[0], ast.Attribute)
            and isinstance(node.args[0].value, ast.Attribute)
            and isinstance(node.args[0].value.value, ast.Name)
            and node.args[0].value.value.id == "self"
            and node.args[0].value.attr == "_step_observability_engine"
        ):
            calls.append((node.args[0].attr, node, True))
    return calls


def test_retired_observability_delegators_are_gone_from_worker():
    """Wave 3+4 stripped the 16 thin forwarding shells; callers talk to the engine directly."""
    worker_methods = {
        node.name
        for node in _worker_class().body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    remaining = sorted(set(RETIRED_DELEGATORS) & worker_methods)
    assert remaining == [], remaining


def test_no_worker_call_site_hands_the_engine_the_worker():
    """No direct call or partial into ``_step_observability_engine`` passes bare ``self``."""
    calls = _obs_calls_in_worker()
    assert calls, "expected direct _step_observability_engine call sites in batchgen_worker.py"
    for method_name, call, is_partial in calls:
        args_to_check = list(call.args[1:] if is_partial else call.args) + [
            kw.value for kw in call.keywords
        ]
        for arg in args_to_check:
            assert not (
                isinstance(arg, ast.Name) and arg.id == "self"
            ), f"{method_name} at line {call.lineno} passes the worker to the engine"


def test_ctx_observability_calls_pass_the_frozen_context():
    """Every ctx-taking observability method receives a DecodePhaseContext at its call sites."""
    engine_methods = _engine_methods()
    ctx_methods = {
        name
        for name, fn in engine_methods.items()
        if len(fn.args.args) >= 2 and fn.args.args[1].arg == "ctx"
    }
    calls = _obs_calls_in_worker()
    seen_ctx_calls = 0
    for method_name, call, is_partial in calls:
        if method_name not in ctx_methods:
            continue
        seen_ctx_calls += 1
        pos_args = call.args[1:] if is_partial else call.args
        assert pos_args, f"{method_name} at line {call.lineno} missing ctx argument"
        ctx_arg = ast.unparse(pos_args[0])
        assert ctx_arg in {"decode_ctx", "self._decode_phase_context()"}, (
            method_name,
            call.lineno,
            ctx_arg,
        )
    assert seen_ctx_calls > 0


def test_direct_call_sites_resolve_declared_values():
    """Worker-computed values still travel explicitly at the direct engine call sites."""
    src = WORKER.read_text()
    assert "phase_mem_switch_index=self._phase_runtime.phase_mem_switch_index" in src
    assert "decode_model=self.model" in src
    assert "self._graph.warmup_cuda_graphs(" in src
    assert "warn_span=self._step_observability_engine._warn_decode_graph_span_exceeded" in src
    runtime = (ENGINE.parent / "graph_runtime.py").read_text()
    assert "warn_span(decode_ctx, step_max_seqlen, span, graph_state=self)" in runtime
    assert "persistent_phase=self._persistent_phase_enabled()" in src


def test_drain_latch_goes_through_the_prefix_owner_call():
    """The P1 owner call stays: the drain latch is written only through
    ``PrefixReuseState.mark_drain_metric_emitted`` on the passed state."""
    methods = _engine_methods()
    drain = ast.unparse(methods["_maybe_emit_prefix_drain_metric"])
    assert "ctx.sched.prefix.mark_drain_metric_emitted()" in drain
    assert "ctx.sched.prefix.prefix_drain_metric_emitted" in drain
    assert "ctx.sched.pool.all_completed()" in drain


# --------------------------------------------------------------------------- #
#  Behavioral: the engine-owned phase clock
# --------------------------------------------------------------------------- #


def _engine():
    from batchgen.worker.step_observability_engine import StepObservabilityEngine

    return StepObservabilityEngine()


def test_phase_clock_logs_the_switch_once(caplog):
    engine = _engine()
    engine._mark_phase_end("prefill")
    with caplog.at_level(logging.INFO):
        engine._log_phase_switch("decode", rank=3, persistent_phase=False)
    lines = [r.getMessage() for r in caplog.records if "[PHASE_SWITCH]" in r.getMessage()]
    assert len(lines) == 1
    assert "direction=prefill_to_decode" in lines[0]
    assert "rank=3" in lines[0]
    # The switch consumed the clock: a second switch without a new mark is
    # silent, exactly as the worker-attribute clock behaved.
    caplog.clear()
    with caplog.at_level(logging.INFO):
        engine._log_phase_switch("prefill", rank=3, persistent_phase=False)
    assert not [r for r in caplog.records if "[PHASE_SWITCH]" in r.getMessage()]


def test_phase_clock_same_phase_is_silent(caplog):
    engine = _engine()
    engine._mark_phase_end("decode")
    with caplog.at_level(logging.INFO):
        engine._log_phase_switch("decode", rank=0, persistent_phase=True)
    assert not [r for r in caplog.records if "[PHASE_SWITCH]" in r.getMessage()]


def test_phase_clock_pause_excludes_idle_time(caplog):
    engine = _engine()
    engine._mark_phase_end("prefill")
    engine._pause_phase_switch_clock()
    paused_busy = engine._phase_end[2]
    assert engine._phase_end[1] is None
    time.sleep(0.05)  # idle while paused: must not count
    engine._resume_phase_switch_clock()
    assert engine._phase_end[1] is not None
    with caplog.at_level(logging.INFO):
        engine._log_phase_switch("decode", rank=0, persistent_phase=False)
    (line,) = [
        r.getMessage() for r in caplog.records if "[PHASE_SWITCH]" in r.getMessage()
    ]
    seconds = float(line.split("seconds=")[1].split(" ")[0])
    assert seconds < 0.05 + paused_busy + 0.04


def test_pause_and_resume_are_safe_with_no_marked_phase():
    engine = _engine()
    engine._pause_phase_switch_clock()
    engine._resume_phase_switch_clock()
    assert engine._phase_end is None
