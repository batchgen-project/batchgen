"""Source guard: the query book is mutated directly only where pinned.

The worker's ``query_book`` dict (local slot -> ``QueryBookEntry``) is owned
by ``batchgen/worker/state/query_slots.py``: its binding/release/refresh helpers
(``bind_query_book_slot``, ``release_query_book_slot``,
``refresh_query_book_entry``, ``bind_local_sequence_to_query_book``,
``release_local_query_slot``, ``make_query_book_entry``), and its attribute
lifecycle pair (``ensure_query_book``, ``reset_query_book``) are the intended
write path. Every mutation inside that module is an owner write.  The offender list reached EMPTY on
2026-11-26 (every direct outside mutation was routed through the owner
helpers), and it may never grow again: any entry appearing here is a
regression, and the fix is to route the new write through an owner helper,
not to extend the list.

Covered patterns, on any receiver whose final spelling is ``query_book``
(``self.query_book``, ``req.query_book``, a bare local/parameter named
``query_book`` — the dict is passed into engine helpers under that name):
subscript assignment and ``del``, container-mutator calls (``pop``,
``update``, ``clear``, ``setdefault``, ...), and attribute rebinding/``del``
of ``.query_book``.  Rebinding a BARE name is a local rebind, not a mutation
of the worker's dict, and is not flagged.  NOT caught: mutation through an
alias with another spelling (``book = self.query_book; book[i] = e`` — no
such alias exists in the tree today), ``getattr``/``setattr`` with dynamic
names, and mutation after the dict is passed to a parameter with another
name.  ``_pending_migrated_query_book`` is a different dict and is out of
scope here.
"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "batchgen"
OWNER = PACKAGE / "worker" / "state" / "query_slots.py"
TARGET = "query_book"
MUTATORS = {
    "clear", "pop", "popitem", "setdefault", "update",
}


def _is_target(expr: ast.AST) -> bool:
    return (
        isinstance(expr, ast.Attribute) and expr.attr == TARGET
    ) or (
        isinstance(expr, ast.Name) and expr.id == TARGET
    )


def _is_worker_init_null_decl(tree: ast.Module) -> set[int]:
    """Return line numbers of the ``self.query_book = None`` slot declaration
    in ``BatchGenWorker.__init__`` when immediately followed by
    ``reset_query_book(self)`` (required by the K15 AST uninitialized-read
    audit; every live lifecycle transition still goes through
    ``reset_query_book`` / ``ensure_query_book``).
    """
    allowed: set[int] = set()
    for node in tree.body:
        if not (isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"):
            continue
        for member in node.body:
            if not (isinstance(member, ast.FunctionDef) and member.name == "__init__"):
                continue
            body = member.body
            for idx, stmt in enumerate(body[:-1]):
                nxt = body[idx + 1]
                if (
                    isinstance(stmt, ast.Assign)
                    and len(stmt.targets) == 1
                    and isinstance(stmt.targets[0], ast.Attribute)
                    and isinstance(stmt.targets[0].value, ast.Name)
                    and stmt.targets[0].value.id == "self"
                    and stmt.targets[0].attr == TARGET
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is None
                    and isinstance(nxt, ast.Expr)
                    and isinstance(nxt.value, ast.Call)
                    and isinstance(nxt.value.func, ast.Name)
                    and nxt.value.func.id == "reset_query_book"
                    and len(nxt.value.args) == 1
                    and isinstance(nxt.value.args[0], ast.Name)
                    and nxt.value.args[0].id == "self"
                ):
                    allowed.add(stmt.targets[0].lineno)
    return allowed


def _offences(path: Path):
    tree = ast.parse(path.read_text(), filename=str(path))
    allowed_init_decl_lines = _is_worker_init_null_decl(tree)
    found = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr == TARGET
            and isinstance(node.ctx, (ast.Store, ast.Del))
        ):
            if node.lineno in allowed_init_decl_lines:
                continue
            found.append((node.lineno, f"rebinding .{TARGET}"))
        elif isinstance(node, ast.Subscript) and isinstance(
            node.ctx, (ast.Store, ast.Del)
        ):
            if _is_target(node.value):
                found.append((node.lineno, f"item write on {TARGET}"))
        elif isinstance(node, ast.Call):
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr in MUTATORS
                and _is_target(func.value)
            ):
                found.append((node.lineno, f"{TARGET}.{func.attr}("))
    return found


# The exact outside mutations that exist today.  The list reached empty on
# 2026-11-26; it must stay empty.  A new direct mutation outside the owner
# module is routed through a ``batchgen/worker/state/query_slots.py`` helper, never added
# here.
KNOWN_OFFENDERS: list = []


def test_the_query_book_is_mutated_only_where_pinned():
    offenders = sorted(
        {
            f"{path.relative_to(ROOT)}: {what}"
            for path in sorted(PACKAGE.rglob("*.py"))
            if path != OWNER
            for _line, what in _offences(path)
        }
    )
    assert offenders == KNOWN_OFFENDERS


def test_the_guard_sees_each_kind_of_write(tmp_path):
    """The guard is not vacuous: every kind of mutation it names is detected."""
    sample = tmp_path / "sample.py"
    sample.write_text(
        "def f(self, query_book, entry):\n"
        "    self.query_book = {}\n"
        "    self.query_book[0] = entry\n"
        "    del query_book[1]\n"
        "    query_book.pop(2, None)\n"
        "    self.query_book.update({})\n"
        "    query_book = {}\n"
        "    self._pending_migrated_query_book[3] = entry\n"
        "    return query_book.get(0)\n"
    )
    lines = sorted(line for line, _ in _offences(sample))
    # Line 7 rebinds a bare local name (no state mutation) and line 8 touches
    # a different dict; neither is flagged.
    assert lines == [2, 3, 4, 5, 6]

    # Only BatchGenWorker.__init__'s None-declaration paired with
    # reset_query_book(self) is exempted; any dict rebind or non-init None
    # assignment is still flagged.
    init_sample = tmp_path / "init_sample.py"
    init_sample.write_text(
        "class BatchGenWorker:\n"
        "    def __init__(self):\n"
        "        self.query_book = None\n"
        "        reset_query_book(self)\n"
        "        self.query_book = {}\n"
        "    def other(self):\n"
        "        self.query_book = None\n"
    )
    assert sorted(line for line, _ in _offences(init_sample)) == [5, 7]
