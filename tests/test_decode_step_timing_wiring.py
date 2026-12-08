"""Wiring of the decode step timing into ``BatchGenWorker.decoding_continuous``.

batchgen_worker imports the whole engine, so these are static checks on the
shipping method body. The ring and split logic themselves are unit-tested in
``tests/worker/test_step_timing.py``.
"""

import ast
from pathlib import Path

WORKER = Path(__file__).resolve().parents[1] / "batchgen" / "batchgen_worker.py"
ENGINE = Path(__file__).resolve().parents[1] / "batchgen" / "worker" / "decode_engine.py"


def _decoding_continuous():
    source = WORKER.read_text()
    tree = ast.parse(source)
    worker = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    fn = next(
        node for node in worker.body
        if isinstance(node, ast.FunctionDef) and node.name == "_run_decoupled_gpu_decode"
    )
    return source, fn


def _decode_loop(fn):
    return next(
        node for node in fn.body
        if isinstance(node, ast.While) and ast.unparse(node.test) == "decode_uuids"
    )


def _index(body, predicate, what):
    hits = [i for i, stmt in enumerate(body) if predicate(stmt)]
    assert len(hits) == 1, f"expected exactly one {what} in the decode loop body, got {hits}"
    return hits[0]


def _assigns(name):
    def predicate(stmt):
        return (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == name
        )
    return predicate


def _calls(func_src):
    def predicate(stmt):
        value = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign)) else None
        return isinstance(value, ast.Call) and ast.unparse(value.func) == func_src
    return predicate


def _loop_exits(stmts):
    """Break/Continue nodes in ``stmts`` that would leave the ENCLOSING loop."""
    found = []

    def visit(node):
        if isinstance(node, (ast.Break, ast.Continue)):
            found.append(node)
            return
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            # break/continue inside an inner loop body target that inner loop.
            for child in node.orelse:
                visit(child)
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    for stmt in stmts:
        visit(stmt)
    return found


def _readback_helper():
    source = ENGINE.read_text()
    tree = ast.parse(source)
    return next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "complete_decode_step_readback"
    )


def test_forward_event_pair_brackets_forward_and_sample():
    _, fn = _decoding_continuous()
    body = _decode_loop(fn).body

    t0 = _index(body, _assigns("_split_t0"), "_split_t0")
    begin = _index(body, _calls("_fwd_ring.begin"), "_fwd_ring.begin")
    forward = _index(
        body,
        lambda s: isinstance(s, ast.With)
        and ast.unparse(s.items[0].context_expr) == "torch.inference_mode()",
        "inference_mode forward block",
    )
    t1 = _index(body, _assigns("_split_t1"), "_split_t1")
    end = _index(body, _calls("_fwd_ring.end"), "_fwd_ring.end")
    readback = _index(body, _calls("complete_decode_step_readback"), "readback call")

    assert begin == t0 + 1 and begin < forward < t1 < end < readback
    # The end marker is recorded on the stream that produced the tokens.
    assert "current_stream(self.torch_device)" in ast.unparse(body[end])
    # Every begun slot reaches end(): nothing between them can leave the
    # decode-loop iteration early.
    assert _loop_exits(body[begin + 1:end]) == []

    launches = [n for n in ast.walk(_readback_helper()) if isinstance(n, ast.Call)
                and ast.unparse(n.func) == "readback_ring.launch"]
    assert len(launches) == 2  # Fixed-width and explicit-count launches.


def test_forward_events_are_timing_events_harvested_after_the_split():
    engine_tree = ast.parse(ENGINE.read_text())
    initialize = next(
        node for node in engine_tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "initialize_decode_round_observability"
    )
    ring_ctor = [
        node for node in ast.walk(initialize)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "ForwardEventRing"
    ]
    assert len(ring_ctor) == 1
    assert ast.unparse(ring_ctor[0].args[0]) == "FORWARD_EVENT_RING_SLOTS"
    assert "torch.cuda.Event(enable_timing=True)" in ast.unparse(ring_ctor[0].args[1])

    body = _readback_helper().body
    t5 = _index(body, _assigns("split_end"), "split_end")
    marks_index = _index(body, _assigns("split_marks"), "split marks")
    harvest = _index(body, _calls("fwd_ring.harvest"), "fwd_ring.harvest")
    assert t5 < marks_index < harvest
    marks = ast.unparse(body[marks_index].value)
    assert marks == (
        "deferred_decode_step_marks(forward_start, split_t0, split_t1, split_t2, "
        "rb_marks[0], rb_marks[1], rb_marks[2], split_kv, split_end)"
    )
    assert not any(_calls("accumulate_decode_step_split")(stmt) for stmt in body)
    assert "split_marks=split_marks" in ast.unparse(body[-1])


def test_decode_loop_never_captures_a_cuda_graph():
    """The ring's record points live in this method; it must only replay."""
    _, fn = _decoding_continuous()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            for forbidden in (
                "torch.cuda.graph",
                "CUDAGraph",
                "capture_begin",
                "capture_end",
                "warmup_and_capture",
                "_capture_one",
                "capture_graph",
            ):
                assert forbidden not in func, f"decode loop calls {func}"


def test_heartbeat_lines_use_the_new_split_labels():
    _, fn = _decoding_continuous()
    tree = ast.parse(ENGINE.read_text())
    heartbeat = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "record_decode_step_heartbeat"
    )
    finish = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "finish_decode_round"
    )
    # The old labels changed meaning; no log line in the worker may keep
    # emitting them (string literals, including f-string parts).
    literals = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    for old in ("forward+sample", "kv_flush", "token_readback"):
        assert not [s for s in literals if old in s], old
    # The split accumulator is round-local, never a worker attribute that a
    # hot reload could carry across a slot-layout change.
    assert not [
        node for operation in (fn, heartbeat, finish) for node in ast.walk(operation)
        if isinstance(node, ast.Attribute) and node.attr == "_decode_step_split"
    ]
    # The 30 s heartbeat and the interval-end line.
    for operation, ring in ((heartbeat, "forward_event_ring"), (finish, "fwd_ring")):
        calls = [
            ast.unparse(node.func) for node in ast.walk(operation)
            if isinstance(node, ast.Call)
        ]
        assert calls.count("format_decode_step_split") == 1
        assert calls.count(f"{ring}.take_summary") == 1
