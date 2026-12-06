"""Direct CPU tests for Wave 3 Slice 10 (K15 worker coverage + MODULE.md routing)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
VALID_LIFETIMES = {"process", "batch", "phase", "round", "stateless"}

CORE_WORKER_MODULES = (
    "batchgen/worker/worker_lifecycle_engine.py",
    "batchgen/worker/rank_context.py",
    "batchgen/worker/node_memory_allocator.py",
    "batchgen/worker/replica_transport_engine.py",
    "batchgen/worker/rank_sync_engine.py",
    "batchgen/worker/prefix_reuse_state.py",
    "batchgen/worker/graph_runtime.py",
    "batchgen/worker/sequence_table.py",
    "batchgen/worker/trajectory_store.py",
    "batchgen/worker/completion.py",
    "batchgen/worker/token_logprobs.py",
    "batchgen/worker/phase_runtime.py",
    "batchgen/worker/admission/context.py",
    "batchgen/worker/gpu_residency.py",
    "batchgen/worker/prefill_mirror.py",
    "batchgen/worker/prefill_engine.py",
    "batchgen/worker/kv_capacity_engine.py",
    "batchgen/worker/step_observability_engine.py",
    "batchgen/worker/decode_engine.py",
    "batchgen/worker/async_dma_channel.py",
    "batchgen/worker/sampling_residency.py",
    "batchgen/worker/deferred_readback.py",
    "batchgen/worker/admission/intake.py",
    "batchgen/worker/admission/prefill_selection.py",
    "batchgen/worker/admission/decode_entry.py",
    "batchgen/worker/admission/boundary_planner.py",
    "batchgen/worker/admission/boundary_executor.py",
    "batchgen/worker/admission/plan.py",
    "batchgen/worker/sync.py",
)


def _read_module_contract(rel_path: str) -> dict:
    tree = ast.parse((REPO / rel_path).read_text(encoding="utf-8"), filename=rel_path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT" for t in node.targets
        ):
            val = ast.literal_eval(node.value)
            assert isinstance(val, dict), rel_path
            return val
    raise AssertionError(f"{rel_path}: missing top-level MODULE_CONTRACT")


def test_every_control_plane_module_declares_valid_k15_contract() -> None:
    """Every non-__init__ file under worker/, server/, kv_cache/ + model_hooks.py has a valid K15 contract."""
    forbidden_roots = {
        "batchgen",
        "batchgen.worker",
        "batchgen.server",
        "batchgen.kv_cache",
        "batchgen.models",
        "batchgen.worker.admission",
    }
    checked = 0
    for sub in ("batchgen/worker", "batchgen/server", "batchgen/kv_cache"):
        for path in sorted((REPO / sub).rglob("*.py")):
            if path.name == "__init__.py":
                continue
            rel_path = path.relative_to(REPO).as_posix()
            contract = _read_module_contract(rel_path)
            assert isinstance(contract.get("purpose"), str) and contract["purpose"].strip(), rel_path
            assert contract.get("state_lifetime") in VALID_LIFETIMES, (rel_path, contract.get("state_lifetime"))
            assert isinstance(contract.get("owned_mutable_state"), (list, tuple)), rel_path
            assert isinstance(contract.get("allowed_collaborators"), (list, tuple)), rel_path
            for collab in contract["allowed_collaborators"]:
                assert collab not in forbidden_roots, (rel_path, collab)
                assert "*" not in collab and not collab.endswith("/"), (rel_path, collab)
            if sub == "batchgen/worker":
                assert "batchgen.batchgen_worker" not in contract["allowed_collaborators"], rel_path
            checked += 1
    mh_contract = _read_module_contract("batchgen/model_hooks.py")
    assert mh_contract["state_lifetime"] in VALID_LIFETIMES
    assert checked >= 78


def test_every_core_worker_module_declares_valid_k15_contract() -> None:
    assert len(CORE_WORKER_MODULES) == 29
    for rel_path in CORE_WORKER_MODULES:
        contract = _read_module_contract(rel_path)
        assert isinstance(contract.get("purpose"), str) and contract["purpose"].strip(), rel_path
        assert contract.get("state_lifetime") in VALID_LIFETIMES, (rel_path, contract.get("state_lifetime"))
        assert isinstance(contract.get("owned_mutable_state"), (list, tuple)), rel_path
        assert isinstance(contract.get("allowed_collaborators"), (list, tuple)), rel_path
        assert "batchgen.batchgen_worker" not in contract["allowed_collaborators"], rel_path


def test_worker_module_doc_routes_every_core_module() -> None:
    doc = (REPO / "batchgen" / "worker" / "MODULE.md").read_text(encoding="utf-8")
    assert "## Worker Control-Plane Change-Routing Table" in doc
    worker_files = [
        p.relative_to(REPO).as_posix()
        for p in sorted((REPO / "batchgen" / "worker").rglob("*.py"))
        if p.name != "__init__.py"
    ]
    assert len(worker_files) == 45
    for rel_path in worker_files:
        assert f"`{rel_path}`" in doc, f"missing from batchgen/worker/MODULE.md: {rel_path}"


def test_no_worker_submodule_imports_batchgen_worker() -> None:
    for path in sorted((REPO / "batchgen" / "worker").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "batchgen.batchgen_worker", str(path)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "batchgen.batchgen_worker", str(path)
