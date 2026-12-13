"""Direct CPU tests for Stage 3 Wave 1 Slice 3 (comm, shared allocator, replica).

Verifies:
1. K15 4-element MODULE_CONTRACT on node_memory_allocator, rank_sync_engine,
   and replica_transport_engine.
2. Zero reverse import from replica_transport_engine -> batchgen_worker (L3
   import cycle eliminated).
3. NodeSharedMemfd and allocate_node_shared_tensor validation / fail-loud
   error paths and idempotent fd release directly on CPU.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch

from batchgen.worker import node_memory_allocator
from batchgen.worker.node_memory_allocator import (
    NodeSharedMemfd,
    allocate_node_shared_int64,
    allocate_node_shared_tensor,
)

ROOT = Path(__file__).resolve().parents[2]
REPLICA_ENGINE = ROOT / "batchgen" / "worker" / "replica_transport_engine.py"
RANK_SYNC_ENGINE = ROOT / "batchgen" / "worker" / "rank_sync_engine.py"
ALLOCATOR = ROOT / "batchgen" / "worker" / "node_memory_allocator.py"


def _literal_contract(path: Path) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_CONTRACT":
                    return ast.literal_eval(node.value)
    raise AssertionError(f"MODULE_CONTRACT not found in {path}")


@pytest.mark.parametrize("path", [ALLOCATOR, RANK_SYNC_ENGINE, REPLICA_ENGINE])
def test_wave1_comm_replica_modules_declare_k15_contract(path: Path):
    contract = _literal_contract(path)
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] in {"process", "batch", "phase", "round", "stateless"}
    assert isinstance(contract["owned_mutable_state"], (tuple, list))
    assert isinstance(contract["allowed_collaborators"], (tuple, list))


def test_replica_transport_engine_does_not_import_batchgen_worker():
    tree = ast.parse(REPLICA_ENGINE.read_text(), filename=str(REPLICA_ENGINE))
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name)
    assert "batchgen.worker.engine.batchgen_worker" not in imported_modules
    assert "batchgen.worker.node_memory_allocator" in imported_modules


def test_node_shared_memfd_release_fd_is_idempotent(monkeypatch):
    closed = []
    monkeypatch.setattr(node_memory_allocator.os, "close", lambda fd: closed.append(fd))
    holder = NodeSharedMemfd(42, mapping="keep-alive")
    holder.release_fd()
    holder.release_fd()
    assert closed == [42]
    assert holder.fd == -1
    assert holder.mapping == "keep-alive"


def test_allocate_node_shared_tensor_rejects_bad_dtype_and_shape():
    with pytest.raises(ValueError, match="unsupported shared tensor dtype"):
        allocate_node_shared_tensor(
            "bad", 1, 1, torch.float16, True, lambda p, f: (p, f), lambda: None
        )
    with pytest.raises(ValueError, match="shape must be positive"):
        allocate_node_shared_tensor(
            "bad", 0, 4, torch.int32, True, lambda p, f: (p, f), lambda: None
        )


def test_allocate_node_shared_attacher_fails_loud_when_no_creator_published():
    with pytest.raises(RuntimeError, match="no rank published a memfd"):
        allocate_node_shared_tensor(
            "missing", 2, 4, torch.int32, False, lambda _p, _f: (-1, -1), lambda: None
        )
    with pytest.raises(RuntimeError, match="no rank published a memfd"):
        allocate_node_shared_int64(
            "missing", 2, 4, False, lambda _p, _f: (-1, -1), lambda: None
        )


def test_trajectory_and_replica_storage_share_the_bound_memfd_exchange():
    tree = ast.parse((ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py").read_text())
    exchanges = {
        ast.unparse(node.func): ast.unparse(kw.value)
        for node in ast.walk(tree) if isinstance(node, ast.Call)
        for kw in node.keywords if kw.arg == "exchange"
    }
    exchange = "self._kv_capacity_engine.exchange_node_memfd_identity"
    assert exchanges["allocate_node_shared_tensor"] == exchange
    assert exchanges["install_prefill_weight_copy_pipeline"] == exchange
