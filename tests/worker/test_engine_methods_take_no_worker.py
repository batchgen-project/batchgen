"""Keep all converted worker engines on declared inputs.

Covers all nine worker engine modules under ``batchgen/worker/``:
``decode_engine.py``, ``graph_runtime.py``, ``kv_capacity_engine.py``,
``prefill_engine.py``, ``rank_sync_engine.py``, ``replica_transport_engine.py``,
``step_observability_engine.py``, ``sync.py``, and
``worker_lifecycle_engine.py``. It checks parameter names throughout each file,
including module functions and nested callables, and direct assignments of
``worker`` or ``_worker`` to ``self``. Workers passed under other names or
hidden inside contexts or closures are covered by the companion closure and
context guards.
"""

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = ROOT / "batchgen" / "worker"
ENGINE_MODULES = (
    "decode_engine.py",
    "graph_runtime.py",
    "kv_capacity_engine.py",
    "prefill_engine.py",
    "rank_sync_engine.py",
    "replica_transport_engine.py",
    "step_observability_engine.py",
    "sync.py",
    "worker_lifecycle_engine.py",
)
WORKER_NAMES = {"worker", "_worker"}


@pytest.mark.parametrize("module_name", ENGINE_MODULES)
def test_engine_takes_no_worker(module_name):
    engine_source = WORKER_DIR / module_name
    tree = ast.parse(
        engine_source.read_text(encoding="utf-8"), filename=str(engine_source)
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg not in WORKER_NAMES, (
                f"{engine_source}:{node.lineno}: parameter {node.arg!r} "
                f"hands the worker to {module_name}. Pass the required "
                "values or operations explicitly."
            )

        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.NamedExpr)):
            targets = (node.target,)
        else:
            continue

        if isinstance(node.value, ast.Name) and node.value.id in WORKER_NAMES:
            assert not any(
                isinstance(target, ast.Name) and target.id == "self"
                for target in targets
            ), (
                f"{engine_source}:{node.lineno}: cannot rebind self to "
                f"{node.value.id!r}. Keep self as the engine instance and "
                "pass the required values or operations explicitly."
            )
