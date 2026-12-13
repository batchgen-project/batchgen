"""Source guard: which worker attributes an engine file still writes.

Completion criterion P1 says every piece of mutable state has one owner, with
a source-level test that fails when a module other than the owner writes it.
Every other state item on that list already has its test; this is the row that
had none -- the worker's own attributes, written from the engine files under
``batchgen/worker/``.

An engine is not the owner of a worker attribute. The intended direction is
that an engine operation receives what it needs as declared inputs and returns
what it produces, so the worker applies its own writes. Until every engine
reaches that shape, this list records the writes that remain, and **it may only
shrink**: an entry appearing here that is not listed is a regression, and the
fix is to return the value and let the worker apply it, not to extend the list.

What counts as a write to the worker, in an engine file: a store or ``del`` of
an attribute whose receiver is a parameter literally named ``worker``, or
``self`` inside an operation that opens by rebinding ``self = worker`` (the
spelling the pre-seam engines use so a moved body reads unchanged). Those two
receivers are what an engine can reach the worker through.

NOT caught, and deliberately so: mutation of an object the worker merely holds
(``worker.pool.add(...)`` mutates the pool, which has its own owner and its own
guard), writes through a differently named alias, and ``setattr`` with a
computed name. None of those exists in the tree today; if one appears, the
check to extend is this file, with the reason.

The process entry point and batch-local slot owner now share the worker
package with the engines. Their existing lifecycle writes are pinned to
exact functions and attributes, separately from the zero engine budget.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENGINES = ROOT / "batchgen" / "worker"

# file -> the attribute names that file still writes on the worker. Only shrinks.
ALLOWED = {
    # D8 Slot 19 removed batchgen/worker/decode_engine.py from this list
    # entirely: all 18 decode stages are pure explicit-parameter functions and
    # the thin composition root (_run_decoupled_gpu_decode) moved back onto
    # BatchGenWorker, matching D5 worker_lifecycle_engine.py. Zero worker
    # attributes are written by any engine file.
}


def _worker_receivers(fn: ast.AST) -> set:
    """The names that denote the worker inside this operation."""
    names = set()
    args = [a.arg for a in fn.args.posonlyargs + fn.args.args]
    if "worker" in args:
        names.add("worker")
    for statement in fn.body[:3]:
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id == "self"
            and isinstance(statement.value, ast.Name)
            and statement.value.id == "worker"
        ):
            names.add("self")
    return names


def _writes(path: Path) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    found = {}
    for fn in [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]:
        receivers = _worker_receivers(fn)
        if not receivers:
            continue
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Name)
                and node.value.id in receivers
            ):
                found.setdefault(node.attr, []).append((fn.name, node.lineno))
    return found


def _measured() -> dict:
    out = {}
    lifecycle = {
        "engine/server_worker_main_loop.py": {
            "_runtime_shutdown_complete": ["_shutdown_worker_runtime"],
        },
        "state/query_slots.py": {"query_book": ["ensure_query_book", "reset_query_book"]},
    }
    for path in sorted(ENGINES.rglob("*.py")):
        writes = _writes(path)
        owner = lifecycle.pop(path.relative_to(ENGINES).as_posix(), None)
        if owner is not None:
            assert {
                attr: [name for name, _ in sites] for attr, sites in writes.items()
            } == owner, path
        elif writes:
            out[str(path.relative_to(ROOT))] = writes
    assert not lifecycle, f"Missing worker state owners: {sorted(lifecycle)}"
    return out


def test_no_engine_file_writes_a_worker_attribute_that_is_not_listed():
    measured = _measured()
    new = []
    for relpath, writes in sorted(measured.items()):
        allowed = set(ALLOWED.get(relpath, ()))
        for attr in sorted(writes):
            if attr not in allowed:
                sites = ", ".join(
                    f"{name}:{line}" for name, line in writes[attr]
                )
                new.append(f"{relpath} -> {attr} ({sites})")
    assert not new, (
        "an engine file writes a worker attribute that is not on the "
        "only-shrinks list; return the value and let the worker apply it:\n  "
        + "\n  ".join(new)
    )


def test_the_list_names_no_file_that_no_longer_exists():
    missing = [
        relpath for relpath in ALLOWED if not (ROOT / relpath).exists()
    ]
    assert not missing, (
        "the list names files that are gone; delete their entries: "
        + ", ".join(sorted(missing))
    )


def test_the_list_is_not_padded_with_writes_that_are_already_gone():
    """A stale entry hides a regression, so the list must stay exact.

    This is the half that makes the guard a ratchet rather than a ceiling: when
    a conversion removes a write, its entry has to go, otherwise the same write
    could come back unnoticed.
    """
    measured = _measured()
    stale = []
    for relpath, attrs in sorted(ALLOWED.items()):
        found = set(measured.get(relpath, {}))
        for attr in sorted(set(attrs) - found):
            stale.append(f"{relpath} -> {attr}")
    assert not stale, (
        "these listed writes no longer exist; remove them from the list so a "
        "regression cannot hide behind them:\n  " + "\n  ".join(stale)
    )
