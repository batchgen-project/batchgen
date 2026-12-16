"""Tests enforcing zero direct L1 server -> L4 model imports and verifying the
distributed weight store composition boundary."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.worker.engine.composition_root import get_distributed_weight_store_adapter
from batchgen.contracts.distributed_weight_store import DistributedWeightStoreAdapter

ROOT = Path(__file__).resolve().parents[2]
SERVER_DIR = ROOT / "batchgen" / "server"


def _collect_server_model_imports() -> list[tuple[str, int, str]]:
    violations: list[tuple[str, int, str]] = []
    for py_file in sorted(SERVER_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        rel = py_file.relative_to(ROOT).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "batchgen.models" or alias.name.startswith("batchgen.models."):
                        violations.append((rel, node.lineno, alias.name))
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "batchgen.models" or node.module.startswith("batchgen.models."):
                    violations.append((rel, node.lineno, node.module))
    return violations


def test_server_layer_has_zero_direct_model_imports() -> None:
    assert _collect_server_model_imports() == []


def test_distributed_weight_store_adapter_contract() -> None:
    adapter = get_distributed_weight_store_adapter()
    assert isinstance(adapter, DistributedWeightStoreAdapter)
    assert adapter.store_file_name == "store.bin"
    assert adapter.metadata_file_name == "metadata.tsv"
    assert adapter.manifest_file_name == "store_manifest.json"
    assert adapter.complete_file_name == "COMPLETE"
    assert adapter.node_shm_label(0) == "distributed_k3_node0"
    assert adapter.node_shm_label(3) == "distributed_k3_node3"


def test_worker_manager_distributed_daemon_rejects_unsupported_model() -> None:
    # Load WorkerManager._start_distributed_weight_daemon without triggering GPU imports.
    wm_path = SERVER_DIR / "worker_manager.py"
    source = wm_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(wm_path))
    fn_node = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "WorkerManager":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_start_distributed_weight_daemon":
                    fn_node = item
                    break
    assert fn_node is not None
    lines = source.splitlines()
    snippet = "\n".join(line[4:] for line in lines[fn_node.lineno - 1 : fn_node.end_lineno])
    ns: dict = {}
    exec(compile(snippet, str(wm_path), "exec"), ns)
    dummy = SimpleNamespace(
        args=SimpleNamespace(model="zai-org/GLM-5.2-FP8", nnodes=2, node_rank=0),
        _distributed_weight_config_path=Path("/nonexistent/node0.json"),
    )
    with pytest.raises(ValueError, match="supports Kimi-K3 and HY4-A49B only"):
        ns["_start_distributed_weight_daemon"](dummy)
