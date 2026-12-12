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
import types
from pathlib import Path
from typing import List

from batchgen.worker import kv_capacity_engine

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "batchgen" / "worker" / "decode_engine.py"


def _make_engine_and_calls(monkeypatch):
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

    monkeypatch.setattr(
        kv_capacity_engine.torch.cuda, "synchronize",
        lambda device: calls.append("cuda.synchronize"),
    )
    monkeypatch.setattr(kv_capacity_engine.dist, "barrier", lambda: calls.append("dist.barrier"))
    engine = kv_capacity_engine.KVCapacityEngine()
    ctx = types.SimpleNamespace(facts=types.SimpleNamespace(device="cpu"))
    return engine, ctx, _finalize, calls, _Task


def test_integrate_pending_async_load_runs_protocol_in_order(monkeypatch):
    engine, ctx, finalize, calls, _Task = _make_engine_and_calls(monkeypatch)

    decode_uuids, batch = engine._integrate_pending_async_load(
        ctx, _Task(), ["u1"], [3], [17], ["u0"], [1], object(),
        _finalize_async_load_minimal=finalize,
    )

    assert calls == ["task.wait", "cuda.synchronize", "dist.barrier", "finalize"]
    assert decode_uuids == ["u0", "u1"]
    assert batch == [1, 3]


def test_integrate_pending_async_load_none_task_still_barriers_and_finalizes(monkeypatch):
    engine, ctx, finalize, calls, _Task = _make_engine_and_calls(monkeypatch)

    decode_uuids, batch = engine._integrate_pending_async_load(
        ctx, None, ["u1"], [3], [17], [], [], object(),
        _finalize_async_load_minimal=finalize,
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

    (integrate_index, integrate), = sites("deps.kv_engine._integrate_pending_async_load")
    (hold_index, hold), = sites("deps.kv_engine._put_sequences_on_hold")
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

    (run,) = [node for node in tree.body if isinstance(node, ast.FunctionDef)
              and node.name == "run_decoupled_gpu_decode"]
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
    assert ast.unparse(caller.args[0]) == "deps"
    assert ast.unparse(integrate.args[0]) == "deps.phase_ctx"
    assert ast.unparse(hold.args[0]) == "deps.phase_ctx"
    control = [ast.unparse(node) for node in boundary.body]
    exit_branch, = [node for node in boundary.body if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "_control == _BOUNDARY_BREAK"]
    assert isinstance(exit_branch.body[-1], ast.Break)
    assert control.index("_control = _decision.control") < boundary.body.index(exit_branch)
