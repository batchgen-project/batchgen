# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#  Licensed under the Apache License, Version 2.0                               #
# ---------------------------------------------------------------------------- #
"""Decode-exit disposal of an in-flight boundary GPU-KV load (CPU, no GPU).

A boundary that launches an async GPU-KV load allocates GPU pages (with
registered shared-page keys) for rows that are NOT yet in ``decode_uuids``;
only the finalize step moves them in. A decode-loop exit that drops its
pending-load state therefore strands those pages: no later path frees pages
for a row outside ``decode_uuids``, and the row's next load trips
``_assert_private_writable_page_keys`` ("only a committed prefix page may be
shared"), which the collective turns into a cohort-fatal SCHED_INVARIANT.

Two checks, each with a non-vacuity control:

  * ``_integrate_pending_async_load`` runs the canonical disposal protocol in
    order (task.wait -> cuda.synchronize -> dist.barrier -> finalize) and
    returns the finalize result; a None task skips the wait but never the
    barrier or the finalize.
  * In ``decoding_continuous``, every exit of the watermark branch integrates
    the pending load BEFORE ``_put_sequences_on_hold``, so the hold frees the
    loaded rows' pages like any other resident row's.

Run: python -m pytest tests/test_decode_exit_pending_load_integration.py -x -q
"""

from __future__ import annotations

import ast
import copy
import types
from pathlib import Path
from typing import List, Optional, Tuple

from tests.worker_method_source import delegated_method_names, worker_shaped_method_node

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "batchgen" / "batchgen_worker.py"
ENGINE = ROOT / "batchgen" / "worker" / "decode_engine.py"


def _isolated_worker_method(function_name, globals_=None):
    """Compile one worker method without importing the GPU/JIT-heavy module."""
    tree = ast.parse(WORKER.read_text())
    worker = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    # S10c: a delegated method compiles from its engine body (worker shape).
    method = worker_shaped_method_node(function_name) if function_name in delegated_method_names() else copy.deepcopy(next(
        node
        for node in worker.body
        if isinstance(node, ast.FunctionDef) and node.name == function_name
    ))
    module = ast.Module(
        body=[ast.ClassDef(
            name="Isolated",
            bases=[],
            keywords=[],
            body=[method],
            decorator_list=[],
        )],
        type_ignores=[],
    )
    namespace = {
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        **(globals_ or {}),
    }
    exec(compile(ast.fix_missing_locations(module), str(WORKER), "exec"), namespace)
    return getattr(namespace["Isolated"], function_name)


def _make_worker_and_calls():
    calls: List[str] = []

    class _Task:
        def wait(self):
            calls.append("task.wait")

    def _finalize(task, uuids, local, global_ids, decode_uuids, batch, mgr):
        calls.append("finalize")
        assert uuids == ["u1"]
        assert local == [3]
        assert global_ids == [17]
        return decode_uuids + uuids, batch + local

    worker = types.SimpleNamespace(
        torch_device="cpu",
        _finalize_async_load_minimal=_finalize,
    )
    globals_ = {
        "torch": types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                synchronize=lambda device: calls.append("cuda.synchronize")
            )
        ),
        "dist": types.SimpleNamespace(
            barrier=lambda: calls.append("dist.barrier")
        ),
    }
    return worker, calls, _Task, globals_


def test_integrate_pending_async_load_runs_protocol_in_order():
    worker, calls, _Task, globals_ = _make_worker_and_calls()
    method = _isolated_worker_method("_integrate_pending_async_load", globals_)

    decode_uuids, batch = method(
        worker, _Task(), ["u1"], [3], [17], ["u0"], [1], object()
    )

    assert calls == ["task.wait", "cuda.synchronize", "dist.barrier", "finalize"]
    assert decode_uuids == ["u0", "u1"]
    assert batch == [1, 3]


def test_integrate_pending_async_load_none_task_still_barriers_and_finalizes():
    worker, calls, _Task, globals_ = _make_worker_and_calls()
    method = _isolated_worker_method("_integrate_pending_async_load", globals_)

    decode_uuids, batch = method(
        worker, None, ["u1"], [3], [17], [], [], object()
    )

    assert calls == ["dist.barrier", "finalize"]
    assert decode_uuids == ["u1"]
    assert batch == [3]


def test_watermark_exit_integrates_pending_load_before_hold():
    tree = ast.parse(ENGINE.read_text())
    (helper,) = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "decide_after_page_boundary"]
    (watermark,) = [node for node in helper.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "watermark_triggered"]
    (pending,) = [node for node in watermark.body if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "pending_load_uuids"]

    def sites(name):
        return [(body_index, call) for body_index, statement in enumerate(watermark.body)
                for call in ast.walk(statement) if isinstance(call, ast.Call)
                and ast.unparse(call.func) == name]

    (integrate_index, integrate), = sites("integrate_pending_async_load")
    (hold_index, hold), = sites("put_sequences_on_hold")
    assert watermark.body[integrate_index] is pending
    assert pending.body[0].value is integrate
    assert watermark.body[hold_index].value is hold
    assert integrate_index < hold_index, (
        "pending rows must join decode_uuids before the hold frees pages"
    )
    assert isinstance(watermark.body[-1], ast.Return)
    assert ast.unparse(watermark.body[-1].value.func) == "BoundaryDecisionOutcome"
    assert {kw.arg: ast.unparse(kw.value) for kw in watermark.body[-1].value.keywords}[
        "control"
    ] == "_BOUNDARY_BREAK"

    worker_tree = ast.parse((ROOT / "batchgen" / "batchgen_worker.py").read_text())
    (engine,) = [node for node in worker_tree.body if isinstance(node, ast.ClassDef)
                 and node.name == "BatchGenWorker"]
    (run,) = [node for node in engine.body if isinstance(node, ast.FunctionDef)
              and node.name == "_run_decoupled_gpu_decode"]
    (loop,) = [node for node in run.body if isinstance(node, ast.While)
               and ast.unparse(node.test) == "decode_uuids"]
    (boundary,) = [node for node in loop.body if isinstance(node, ast.If)
                   and ast.unparse(node.test) == (
                       "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS"
                   )]
    (caller,) = [node for node in ast.walk(run) if isinstance(node, ast.Call)
                 and ast.unparse(node.func) == helper.name]
    assert any(isinstance(node, ast.Assign) and node.value is caller
               and ast.unparse(node.targets[0]) == "_decision" for node in ast.walk(boundary))
    bound = {kw.arg: ast.unparse(kw.value) for kw in caller.keywords}
    assert bound["watermark_triggered"] == "watermark_triggered"
    assert bound["integrate_pending_async_load"] == "self._integrate_pending_async_load"
    assert bound["put_sequences_on_hold"] == "self._put_sequences_on_hold"
    control = [ast.unparse(node) for node in boundary.body]
    exit_branch, = [node for node in boundary.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "_control == _BOUNDARY_BREAK"]
    assert isinstance(exit_branch.body[-1], ast.Break)
    assert control.index("_control = _decision.control") < boundary.body.index(exit_branch)
