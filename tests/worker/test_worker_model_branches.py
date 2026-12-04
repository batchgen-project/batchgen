"""Source guard: model-specific branch spans in worker and engines may only shrink.

Phase E2 removes model-family ``if`` branches from ``batchgen/batchgen_worker.py``
and ``batchgen/worker/**/*.py``. This AST ratchet pins exact per-file branch-span
line counts (matching ``design-phase-e2-model-branches.md``) so:
  - ``prefill_engine.py``, ``worker_lifecycle_engine.py``, ``step_observability_engine.py``,
    ``kv_capacity_engine.py``, ``rank_sync_engine.py``, ``replica_transport_engine.py``,
    and ``trajectory_store.py`` remain at 0 forever;
  - ``batchgen_worker.py``, ``graph_runtime.py``, and ``decode_engine.py`` may only
    shrink as E2-b and E2-c land.
"""

from __future__ import annotations

import ast
import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[2]
MODEL_FAMILY_RE = re.compile(
    r"(glm|kimi|k3|k25|k2_5|k2\.5|k2\.6|deepseek|gpt_oss|qwen|minimax|mixtral)",
    re.IGNORECASE,
)

# Exact per-file model-branch span line budgets after Phase E2-c.
# Every worker and engine file (batchgen_worker.py and all of batchgen/worker/**)
# must remain at 0 model-family branches forever.
KNOWN_MODEL_BRANCH_SPANS: dict[str, int] = {}


def _measure_model_branch_spans() -> dict:
    files = [REPO / "batchgen" / "batchgen_worker.py"] + sorted(
        (REPO / "batchgen" / "worker").rglob("*.py")
    )
    by_file: dict[str, int] = {}
    for path in files:
        src = path.read_text()
        lines = src.splitlines()
        tree = ast.parse(src, filename=str(path))
        file_total = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                covered: set[int] = set()

                def _visit(
                    n: ast.AST,
                    _lines: list[str] = lines,
                    _covered: set[int] = covered,
                ) -> None:
                    if isinstance(n, ast.If):
                        t = n.test
                        test_src = "\n".join(
                            _lines[t.lineno - 1 : getattr(t, "end_lineno", t.lineno)]
                        )
                        if MODEL_FAMILY_RE.search(test_src):
                            for ln in range(
                                n.lineno, getattr(n, "end_lineno", n.lineno) + 1
                            ):
                                _covered.add(ln)
                            return
                    for child in ast.iter_child_nodes(n):
                        if not isinstance(
                            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                        ):
                            _visit(child, _lines, _covered)

                for stmt in node.body:
                    _visit(stmt)
                file_total += len(covered)
        if file_total:
            by_file[str(path.relative_to(REPO))] = file_total
    return by_file


def test_worker_and_engine_model_branch_spans_only_shrink():
    measured = _measure_model_branch_spans()
    for rel, count in measured.items():
        budget = KNOWN_MODEL_BRANCH_SPANS.get(rel, 0)
        assert count <= budget, (
            f"Model-family branch span rose in {rel}: {count} > budget {budget}"
        )
    assert measured == KNOWN_MODEL_BRANCH_SPANS, (
        "Model-branch spans changed; update KNOWN_MODEL_BRANCH_SPANS when "
        f"shrinking: measured={measured} budget={KNOWN_MODEL_BRANCH_SPANS}"
    )


MODEL_DEF_RE = re.compile(
    r"(glm|kimi|k3|k25|k2_5|k2\.5|k2\.6|deepseek|gpt_oss|qwen|minimax|mixtral|dsa)",
    re.IGNORECASE,
)
WORKER_ARCH_DEF_RE = re.compile(
    r"(glm|kimi|k3|k25|k2_5|k2\.5|k2\.6|deepseek|gpt_oss|qwen|minimax|mixtral|dsa|kda)",
    re.IGNORECASE,
)


def test_worker_and_engine_have_no_model_named_definitions():
    """No function, method, or class in batchgen_worker.py or batchgen/worker/**
    may carry a model-family or DSA name; model-specific hooks belong in
    batchgen/models/** or behind a generic adapter/protocol seam."""
    files = [REPO / "batchgen" / "batchgen_worker.py"] + sorted(
        (REPO / "batchgen" / "worker").rglob("*.py")
    )
    offenders: dict[str, list[str]] = {}
    for path in files:
        rel = str(path.relative_to(REPO))
        tree = ast.parse(path.read_text(), filename=str(path))
        pattern = WORKER_ARCH_DEF_RE if rel == "batchgen/batchgen_worker.py" else MODEL_DEF_RE
        bad = [
            f"{node.name}@L{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and pattern.search(node.name)
        ]
        if bad:
            offenders[rel] = bad
    assert offenders == {}, (
        f"Model/architecture-named definitions found in worker layer: {offenders}"
    )


def test_worker_and_engine_method_decorators_match_signature():
    """Guard against orphaned @staticmethod/@classmethod decorators after method moves."""
    files = [REPO / "batchgen" / "batchgen_worker.py"] + sorted(
        (REPO / "batchgen" / "worker").rglob("*.py")
    )
    bad: list[str] = []
    for path in files:
        rel = str(path.relative_to(REPO))
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for item in node.body:
                if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                decs = {ast.unparse(d) for d in item.decorator_list}
                first = item.args.args[0].arg if item.args.args else None
                if "staticmethod" in decs and first in ("self", "cls"):
                    bad.append(f"{rel}:{item.lineno} {node.name}.{item.name} (@staticmethod with {first})")
                elif "classmethod" in decs and first == "self":
                    bad.append(f"{rel}:{item.lineno} {node.name}.{item.name} (@classmethod with self)")
                elif "staticmethod" not in decs and "classmethod" not in decs and first != "self":
                    bad.append(f"{rel}:{item.lineno} {node.name}.{item.name} (missing self)")
    assert bad == [], f"Inconsistent method decorators in worker layer: {bad}"
