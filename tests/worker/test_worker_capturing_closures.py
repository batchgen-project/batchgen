"""Source guard: closures defined in the worker that capture it, and where they go.

This is the other half of criterion P3's second question.  The hand-off guard
beside this one covers the case where the worker passes a bound method of itself
to an object.  A closure is the other route: a function defined inside a worker
method, referring to the enclosing ``self``, carries the whole worker with it
wherever it is handed.  The criteria named one such holder ("the KV stats
backend closes over the worker") and tested none.

Every worker-capturing closure is listed below with **where it goes**, and the
list is exact in both directions: a new one fails, and a listed one that has
moved or gone fails too.  The destination is part of the entry on purpose --
the same closure handed to a sort key and handed to a constructor are entirely
different facts, and a guard that recorded only "a closure exists here" would
not notice the change.

The worker resolves the GPU manager inline for prewarm. The graph runtime
receives the manager directly and never retains it or a worker callback.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"

# (defining method, closure name, destination) -- exact, only shrinks.
ALLOWED = set()

# The destinations that keep the closure after the call returns.
KEPT_BEYOND_THE_CALL = {"DecodeProfileCapture", "phase_state.bind_kv_append"}


def _parents(tree):
    out = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _captures_self(fn) -> bool:
    own = {
        arg.arg
        for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs
    }
    if "self" in own:
        return False
    return any(
        isinstance(node, ast.Name) and node.id == "self"
        for node in ast.walk(fn)
    )


def _destination(parents, method, node, name) -> str:
    """The call this closure is handed to, 'returned', or 'local'."""
    cursor = node
    while cursor is not None and cursor is not method:
        parent = parents.get(cursor)
        if isinstance(parent, ast.Return):
            return "returned"
        if isinstance(parent, ast.Call) and cursor is not parent.func:
            return ast.unparse(parent.func)
        cursor = parent
    if name == "<lambda>":
        return "local"
    for node2 in ast.walk(method):
        if isinstance(node2, ast.Call):
            for arg in list(node2.args) + [kw.value for kw in node2.keywords]:
                if isinstance(arg, ast.Name) and arg.id == name:
                    return ast.unparse(node2.func)
        if (
            isinstance(node2, ast.Return)
            and isinstance(node2.value, ast.Name)
            and node2.value.id == name
        ):
            return "returned"
    return "local"


def _closures():
    tree = ast.parse(WORKER.read_text(), filename=str(WORKER))
    parents = _parents(tree)
    found = set()
    for cls in [node for node in tree.body if isinstance(node, ast.ClassDef)]:
        for method in cls.body:
            if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(method):
                if node is method:
                    continue
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ) and _captures_self(node):
                    name = getattr(node, "name", "<lambda>")
                    found.add(
                        (
                            method.name,
                            name,
                            _destination(parents, method, node, name),
                        )
                    )
    return found


def test_prewarm_only_calls_the_manager_getter_inline():
    worker = ast.parse(WORKER.read_text())
    method, = (n for n in ast.walk(worker) if isinstance(n, ast.FunctionDef)
               and n.name == "_prewarm_decode_jit")
    dispatch, = (n for n in ast.walk(method) if isinstance(n, ast.Call)
                 and ast.unparse(n.func) == "self._graph.prewarm_decode_jit")
    manager, = (kw.value for kw in dispatch.keywords if kw.arg == "gpu_manager")
    assert isinstance(manager, ast.Call)
    assert ast.unparse(manager.func) == "self._kv_capacity_engine._get_cuda_graph_gpu_manager"
    assert not any(kw.arg == "get_gpu_manager" for kw in dispatch.keywords)

    tree = ast.parse((ROOT / "batchgen/worker/graph_runtime.py").read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "prewarm_decode_jit")
    assert "get_gpu_manager" not in {arg.arg for arg in fn.args.kwonlyargs}
    parents = _parents(fn)
    use, = (n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "gpu_manager")
    call = parents[use]
    assert isinstance(call, ast.Call) and ast.unparse(call.func) == "prewarm"
    assert call.args == [use]
    assert not any(isinstance(n, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef))
                   for n in ast.walk(fn) if n is not fn)


def test_no_unlisted_closure_captures_the_worker():
    new = sorted(_closures() - ALLOWED)
    assert not new, "\n  ".join(
        [
            "a closure in the worker captures it and is not on the "
            "only-shrinks list (or an existing one changed destination); give "
            "the closure the values it needs as arguments, or add it here with "
            "the reason:"
        ]
        + [f"{method}: {name} -> {dest}" for method, name, dest in new]
    )


def test_the_list_is_not_padded_with_closures_that_are_already_gone():
    stale = sorted(ALLOWED - _closures())
    assert not stale, "\n  ".join(
        [
            "these listed closures no longer exist, or no longer go where the "
            "list says; update the entry so a regression cannot hide behind it:"
        ]
        + [f"{method}: {name} -> {dest}" for method, name, dest in stale]
    )


def test_no_capture_outlives_the_call_that_receives_them():
    """The claim worth protecting, separate from the inventory.

    A transient capture costs nothing: the callee uses it and drops it.  A
    capture that is stored keeps the whole worker reachable from wherever it
    was stored, which is what criterion P3 is about.  Zero worker-capturing
    closures outlive their call now; any new one fails immediately.
    """
    kept = sorted(
        entry for entry in _closures() if entry[2] in KEPT_BEYOND_THE_CALL
    )
    assert len(kept) == 0, "\n  ".join(
        [
            f"expected 0 captures kept beyond their call, found {len(kept)}:"
        ]
        + [f"{method}: {name} -> {dest}" for method, name, dest in kept]
    )
