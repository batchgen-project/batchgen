"""Regression: every decode step must complete the host-KV appends it launched.

`async_append_decode_kv_to_host` returns a KVAsyncTask backed by a std::async
thread that reads the worker view's page table on its own thread, unlocked.
The deferred host-KV flush used to let up to 256 of those stay in flight
across decode steps, where they overlapped the next admission wave's
register/allocate on the main thread. A torn read lands one token's KV in a
page that now belongs to a freshly prefilled sequence; on the 512x4096 K3
contract every collapsed sequence was in a wave after the first and died at
its 2nd or ~28th token, while the first wave (no page-table mutation in
flight) was clean.

`_flush_deferred_kv_to_host` now only launches the appends; the decode loop
drains them right after the sampled-token readback so the wait is timed in a
step-split slot of its own. The drain must still run every step that
launched appends, before anything that can mutate a page table.

batchgen_worker imports the whole engine, so this is a static check on the
method bodies: the wait must be guarded by the pending list being non-empty,
never by a count threshold.
"""
import ast
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"


def _is_wait_call(node):
    return (
        isinstance(node, ast.Call)
        and (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "_wait_pending_kv_append_tasks")
            or (isinstance(node.func, ast.Name) and node.func.id == "wait_pending_kv_append_tasks")
        )
    )


def _stmt_calls(stmt, func_src):
    value = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign)) else None
    return isinstance(value, ast.Call) and ast.unparse(value.func) == func_src


def _single(body, predicate, what):
    hits = [i for i, stmt in enumerate(body) if predicate(stmt)]
    assert len(hits) == 1, f"expected exactly one {what}, got {hits}"
    return hits[0]


def test_flush_only_launches_appends():
    # A wait inside the flush would put the device-sync drain back into the
    # launch slot of the decode step split.
    tree = ast.parse(ENGINE.with_name("kv_capacity_engine.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_flush_deferred_kv_to_host")
    assert not [n for n in ast.walk(fn) if _is_wait_call(n)]


def test_decode_step_drains_appends_after_readback_without_a_count_threshold():
    engine_tree = ast.parse(ENGINE.read_text())
    rb_fn = next(
        n for n in engine_tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "complete_decode_step_readback"
    )
    body = rb_fn.body

    flush = _single(body, lambda s: _stmt_calls(s, "flush_deferred_kv_to_host"),
                    "host-KV append launch")
    readback = _single(body, lambda s: _stmt_calls(s, "wait_decode_tokens"),
                       "sampled-token readback")
    drain = _single(
        body,
        lambda s: isinstance(s, ast.If) and any(
            isinstance(b, (ast.Expr, ast.Assign)) and _is_wait_call(b.value) for b in s.body),
        "per-step append drain",
    )
    bookkeeping = _single(
        body,
        lambda s: isinstance(s, ast.For)
        and ast.unparse(s.iter) == "enumerate(zip(batch, batch_sequences))",
        "per-sequence bookkeeping loop",
    )
    assert flush < readback < drain < bookkeeping

    stmt = body[drain]
    # Query the live channel after flush has registered this step's appends.
    assert ast.unparse(stmt.test) == "has_pending_kv_appends()", ast.dump(stmt.test)
    assert not stmt.orelse
    wait_stmt, abort_guard = stmt.body
    wait = wait_stmt.value
    assert _is_wait_call(wait)
    assert [(k.arg, ast.unparse(k.value)) for k in wait.keywords] == [
        ("defer_errors", "True"),
        ("cohort_shutdown_probe", "cohort_shutdown_requested"),
    ]
    assert isinstance(abort_guard, ast.If)
    assert 'aborted_for_shutdown' in ast.unparse(abort_guard.test)
    assert '_READBACK_SHUTDOWN' in ast.unparse(abort_guard.body)

    # Nothing between the launch and the drain can skip the drain -- with one
    # exception, and only because it drains by another route. When the token
    # wait above reports ABANDONED the step's device work is parked behind a
    # collective whose peer is dead, so this unbounded drain (a task join
    # ending in a device sync) would never return: it IS the wedge, one level
    # down. That exit returns, and runs the same `defer_errors=True` drain
    # inside `_quiesce_decode_for_cohort_shutdown` under a deadline, which
    # self-exits rather than unwind with appends still in flight. So the
    # invariant this test defends -- never leave the step with unlocked
    # page-table readers running while teardown releases the mapping -- is
    # still enforced on every path out of here.
    between = body[flush + 1:drain]
    for stmt in between:
        exits = [n for n in ast.walk(stmt)
                 if isinstance(n, (ast.Break, ast.Continue, ast.Return))]
        if not exits:
            continue
        assert len(exits) == 1 and isinstance(exits[0], ast.Return), ast.dump(stmt)
        assert "_READBACK_SHUTDOWN" in ast.unparse(exits[0]), (
            "an exit between the append launch and the per-step drain must "
            "signal _READBACK_SHUTDOWN so the caller quiesces: " + ast.unparse(stmt)
        )
    run_fn = next(
        n for n in engine_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "run_decoupled_gpu_decode"
    )
    shutdown_handlers = [
        n for n in ast.walk(run_fn)
        if isinstance(n, ast.If)
        and ast.unparse(n.test) == "_rb_control == _READBACK_SHUTDOWN"
    ]
    assert len(shutdown_handlers) == 1
    assert "handle_decode_cohort_shutdown(deps, pending_async_task)" in ast.unparse(shutdown_handlers[0])
    shutdown_handler = next(
        n for n in engine_tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "handle_decode_cohort_shutdown"
    )
    assert "deps.quiesce_decode(" in ast.unparse(shutdown_handler)
    assert any(
        isinstance(n, ast.keyword) and n.arg == "quiesce_decode"
        and ast.unparse(n.value) == "quiesce_decode_for_cohort_shutdown"
        for n in ast.walk(ast.parse(WORKER.read_text()))
    )


def test_worker_shutdown_passes_the_engine_and_live_channel_directly():
    tree = ast.parse(WORKER.read_text())
    shutdown = next(
        node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
        and node.name == "_quiesce_decode_for_cohort_shutdown"
    )
    call, = (
        node for node in ast.walk(shutdown) if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "quiesce_decode_for_cohort_shutdown"
    )
    bindings = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
    assert bindings["kv_engine"] == "self._kv_capacity_engine"
    assert bindings["decode_ctx"] == "self._decode_phase_context()"
    assert bindings["pending_kv_append_tasks"] == bindings["async_dma"] + ".pending_kv_append_tasks"
    assert "wait_pending_kv_append_tasks" not in bindings
