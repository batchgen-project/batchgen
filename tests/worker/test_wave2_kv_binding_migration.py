"""Direct CPU tests for Stage 3 Wave 2 Slice 4 (KV binding, observability, migration).

Verifies:
1. K15 4-element MODULE_CONTRACT on kv_capacity_engine, step_observability_engine,
   and admission/boundary_executor.
2. Zero ad-hoc StepObservabilityEngine() instantiations inside kv_capacity_engine.
3. BoundaryExecutor accepts and uses an injected KVCapacityEngine instead of
   constructing a throwaway instance.
4. BatchGenWorker no longer defines a _get_or_create_gloo_group relay; migration
   wiring passes RankSyncEngine.get_or_create_gloo_group directly.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
KV_ENGINE = ROOT / "batchgen" / "worker" / "kv_capacity_engine.py"
OBS_ENGINE = ROOT / "batchgen" / "worker" / "step_observability_engine.py"
BOUNDARY_EXECUTOR = ROOT / "batchgen" / "worker" / "admission" / "boundary_executor.py"


def _literal_contract(path: Path) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_CONTRACT":
                    return ast.literal_eval(node.value)
    raise AssertionError(f"MODULE_CONTRACT not found in {path}")


@pytest.mark.parametrize("path", [KV_ENGINE, OBS_ENGINE, BOUNDARY_EXECUTOR])
def test_wave2_slice4_modules_declare_k15_contract(path: Path):
    contract = _literal_contract(path)
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] in {"process", "batch", "phase", "round", "stateless"}
    assert isinstance(contract["owned_mutable_state"], (tuple, list))
    assert isinstance(contract["allowed_collaborators"], (tuple, list))


def test_kv_capacity_engine_never_instantiates_step_observability_engine():
    tree = ast.parse(KV_ENGINE.read_text(), filename=str(KV_ENGINE))
    bad_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "StepObservabilityEngine"
    ]
    assert bad_calls == []


def test_worker_has_no_gloo_group_relay():
    tree = ast.parse(WORKER.read_text(), filename=str(WORKER))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker"
    )
    methods = {
        node.name for node in cls.body if isinstance(node, ast.FunctionDef)
    }
    assert "_get_or_create_gloo_group" not in methods
    assert "get_or_create_gloo_group" not in methods
    assert any(
        isinstance(node, ast.Attribute)
        and ast.unparse(node) == "self._rank_sync_engine.get_or_create_gloo_group"
        for node in ast.walk(cls)
    )


def test_boundary_executor_accepts_injected_kv_capacity_engine():
    tree = ast.parse(BOUNDARY_EXECUTOR.read_text(), filename=str(BOUNDARY_EXECUTOR))
    cls = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "BoundaryExecutor"
    )
    apply_fn = next(
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == "apply"
    )
    kwonly = [arg.arg for arg in apply_fn.args.kwonlyargs]
    assert "kv_capacity_engine" in kwonly


def test_emit_prefix_cache_metric_for_ctx_is_stateless_and_honors_flag(monkeypatch):
    from batchgen.prefix_reuse import metrics
    from batchgen.worker.step_observability_engine import emit_prefix_cache_metric_for_ctx

    emitted = []
    monkeypatch.setattr(
        metrics,
        "emit_prefix_cache_metric",
        lambda **kwargs: emitted.append(kwargs),
    )
    ctx_off = SimpleNamespace(facts=SimpleNamespace(prefix_cache_debug_stats=False, rank=2))
    emit_prefix_cache_metric_for_ctx(ctx_off, "prefix_reclaim", released_pages=4)
    assert emitted == []

    ctx_on = SimpleNamespace(facts=SimpleNamespace(prefix_cache_debug_stats=True, rank=2))
    emit_prefix_cache_metric_for_ctx(ctx_on, "prefix_reclaim", released_pages=4)
    assert emitted == [{"phase": "prefix_reclaim", "rank": 2, "released_pages": 4}]
