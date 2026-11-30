"""Keep the converted prefill engine on declared inputs.

This Phase D guard covers only ``batchgen/worker/prefill_engine.py``. Other
engine files gain coverage as their phases convert. It checks parameter names
throughout the file, including module functions and nested callables, and
direct assignments of ``worker`` or ``_worker`` to ``self``. Workers passed
under other names or hidden inside contexts or closures are outside the scope
of this syntax check.
"""

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENGINE_SOURCE = ROOT / "batchgen" / "worker" / "prefill_engine.py"
WORKER_NAMES = {"worker", "_worker"}


def test_prefill_engine_takes_no_worker():
    tree = ast.parse(
        ENGINE_SOURCE.read_text(encoding="utf-8"), filename=str(ENGINE_SOURCE)
    )

    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert node.arg not in WORKER_NAMES, (
                f"{ENGINE_SOURCE}:{node.lineno}: parameter {node.arg!r} "
                "hands the worker to the prefill engine. Pass the required "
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
                f"{ENGINE_SOURCE}:{node.lineno}: cannot rebind self to "
                f"{node.value.id!r}. Keep self as the engine instance and "
                "pass the required values or operations explicitly."
            )
