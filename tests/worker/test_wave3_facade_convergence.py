"""Direct CPU tests for Wave 3 Slice 10 (K15 worker coverage + MODULE.md routing)."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FACADE = "batchgen.worker.engine.batchgen_worker"
ENTRYPOINT = "batchgen/worker/engine/server_worker_main_loop.py"
VALID_LIFETIMES = {"process", "batch", "phase", "round", "stateless"}

CORE_WORKER_MODULES = (
    "batchgen/worker/worker_lifecycle_engine.py",
    "batchgen/worker/rank_context.py",
    "batchgen/worker/node_memory_allocator.py",
    "batchgen/worker/replica_transport_engine.py",
    "batchgen/worker/rank_sync_engine.py",
    "batchgen/worker/prefix_reuse_state.py",
    "batchgen/worker/graph_runtime.py",
    "batchgen/worker/state/query_slots.py",
    "batchgen/worker/state/query_book.py",
    "batchgen/worker/engine/continuous_batching.py",
    "batchgen/worker/state/sequence_table.py",
    "batchgen/worker/state/trajectory_store.py",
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
    """Every non-__init__ file under worker/, server/, kv_cache/ + contracts/model_hooks.py has a valid K15 contract."""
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
                assert (FACADE in contract["allowed_collaborators"]) == (rel_path == ENTRYPOINT), rel_path
            checked += 1
    mh_contract = _read_module_contract("batchgen/contracts/model_hooks.py")
    assert mh_contract["state_lifetime"] in VALID_LIFETIMES
    assert checked >= 78


def test_every_core_worker_module_declares_valid_k15_contract() -> None:
    assert len(CORE_WORKER_MODULES) == 32
    for rel_path in CORE_WORKER_MODULES:
        contract = _read_module_contract(rel_path)
        assert isinstance(contract.get("purpose"), str) and contract["purpose"].strip(), rel_path
        assert contract.get("state_lifetime") in VALID_LIFETIMES, (rel_path, contract.get("state_lifetime"))
        assert isinstance(contract.get("owned_mutable_state"), (list, tuple)), rel_path
        assert isinstance(contract.get("allowed_collaborators"), (list, tuple)), rel_path
        assert FACADE not in contract["allowed_collaborators"], rel_path


def test_control_plane_entrypoint_contracts():
    for path, lifetime in (
        ("batchgen/worker/engine/batchgen_worker.py", "process"),
        (ENTRYPOINT, "process"),
        ("batchgen/server/__init__.py", "stateless"),
        ("batchgen/kv_cache/__init__.py", "stateless"),
        ("batchgen/worker/admission/__init__.py", "stateless"),
    ):
        contract = _read_module_contract(path)
        assert set(contract) == {"purpose", "state_lifetime", "owned_mutable_state",
                                 "allowed_collaborators"}
        assert contract["state_lifetime"] == lifetime
        if lifetime == "stateless":
            assert contract["owned_mutable_state"] == ()

    tree = ast.parse((REPO / "batchgen/worker/__init__.py").read_text())
    assert ast.get_docstring(tree) and len(tree.body) == 1


def test_control_plane_routing_tables_match_module_lifetimes():
    for package in ("worker", "server", "kv_cache"):
        root = REPO / "batchgen" / package
        rows = [line.split("|") for line in (root / "MODULE.md").read_text().splitlines()
                if line.startswith("|")]
        for path in root.rglob("*.py"):
            if path.name == "__init__.py":
                continue
            rel = path.relative_to(REPO).as_posix()
            lifetime = _read_module_contract(rel)["state_lifetime"]
            matches = [row for row in rows if row[2].strip() == f"`{rel}`"]
            assert len(matches) == 1, rel
            assert matches[0][3].strip() == f"`{lifetime}`", rel


def test_only_process_entrypoint_imports_worker_facade() -> None:
    importers = set()
    for path in sorted((REPO / "batchgen" / "worker").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if node.level:
                    package = ".".join(path.parent.relative_to(REPO).parts)
                    module = resolve_name("." * node.level + module, package)
                imported = {module, *(f"{module}.{alias.name}" for alias in node.names)}
            elif isinstance(node, ast.Import):
                imported = {alias.name for alias in node.names}
            else:
                continue
            if FACADE in imported:
                importers.add(path.relative_to(REPO).as_posix())
    assert importers == {ENTRYPOINT}
