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

# Exact per-file model-branch span line budgets after Phase E2-a.
# Every non-listed file under batchgen/worker/ must remain at 0.
KNOWN_MODEL_BRANCH_SPANS = {
    "batchgen/batchgen_worker.py": 106,
    "batchgen/worker/decode_engine.py": 339,
    "batchgen/worker/graph_runtime.py": 745,
}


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
