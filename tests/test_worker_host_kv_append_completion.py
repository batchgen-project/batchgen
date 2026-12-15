"""Regression: page-table mutation must wait for all decode offload readers.

Steady decode launches and polls event-backed offloads without a task-count
threshold or a host wait. Membership changes require both pool events to
retire before the boundary can mutate pages. Shutdown instead follows the
bounded quiesce route and retains sources if completion cannot be proved.
"""
import ast
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"


def _method(name):
    source = (ENGINE.with_name("kv_capacity_engine.py") if name == "_flush_deferred_kv_to_host" else ENGINE).read_text()
    tree = ast.parse(source)
    target = "run_decoupled_gpu_decode" if name == "decoding_continuous" else name
    return next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef)
                and n.name == target)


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


def test_decode_step_polls_offloads_and_fences_them_before_page_mutation():
    engine_tree = ast.parse(ENGINE.read_text())
    rb_fn = next(
        n for n in engine_tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "complete_decode_step_readback"
    )
    body = rb_fn.body
    flush = _single(body, lambda s: _stmt_calls(s, "deps.kv_engine._flush_deferred_kv_to_host"),
                    "host-KV append launch")
    seal = _single(body, lambda s: isinstance(s, ast.If)
                   and any(_stmt_calls(b, "seal_decode_offloads") for b in s.body),
                   "offload event registration")
    poll = _single(body, lambda s: _stmt_calls(s, "deps.async_dma.poll_retired_offloads"),
                   "unconditional offload poll")
    begin = _single(body, lambda s: _stmt_calls(s, "begin_deferred_decode_step"),
                    "shared token consumer registration")
    assert flush < seal < poll < begin
    assert not any(_is_wait_call(n) for n in ast.walk(rb_fn))

    consumer = _method("finish_deferred_decode_step")
    retired = _single(consumer.body, lambda s: _stmt_calls(s, "deps.async_dma.poll_retired_offloads"),
                      "readback retirement poll")
    consume = _single(consumer.body, lambda s: _stmt_calls(s, "consume_deferred_decode_tokens"),
                      "count-aware token consumer")
    assert retired < consume
    assert not any(_is_wait_call(n) for n in ast.walk(consumer))

    run_fn = _method("decoding_continuous")
    (boundary,) = [n for n in ast.walk(run_fn) if isinstance(n, ast.If)
                   and ast.unparse(n.test) == "_resolution.commit.action_flags & STEP_BOUNDARY_ACTIONS"]
    fence = _single(boundary.body, lambda s: isinstance(s, ast.While)
                    and "async_dma.has_pending_offload_slots()" in ast.unparse(s.test),
                    "both-pool completion fence")
    require = _single(boundary.body, lambda s: _stmt_calls(s, "async_dma.require_retired_offloads"),
                      "completed-offload assertion")
    mutate = _single(boundary.body, lambda s: "deps.boundary_executor.page_boundary_fast(" in ast.unparse(s),
                     "page-table mutation boundary")
    assert fence < require < mutate
    assert any(_stmt_calls(s, "async_dma.poll_retired_offloads") for s in boundary.body[fence].body)
    (shutdown,) = [n for n in boundary.body[fence].body if isinstance(n, ast.If)]
    assert [ast.unparse(s) for s in shutdown.body] == [
        "handle_decode_cohort_shutdown(deps, pending_async_task)",
        "_step_timer.finish(_step_split)",
        "return (decode_uuids, batch)",
    ]
    shutdown_handlers = [n for n in ast.walk(run_fn) if isinstance(n, ast.If)
                         and ast.unparse(n.test) == "_rb_control == _READBACK_SHUTDOWN"]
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
    assert bindings["async_dma"] + ".pending_kv_append_tasks" in bindings["pending_kv_append_tasks"]
    assert bindings["async_dma"] + ".pending_offload_tasks" in bindings["pending_kv_append_tasks"]
    assert "wait_pending_kv_append_tasks" not in bindings
