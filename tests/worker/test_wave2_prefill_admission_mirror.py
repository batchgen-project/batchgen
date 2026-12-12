"""Direct CPU tests for Stage 3 Wave 2 Slice 6 (Prefill <-> KV cycle removal).

Verifies:
1. K15 4-element MODULE_CONTRACT on batchgen/worker/prefill_engine.py.
2. KVCapacityEngine no longer takes any _prefill_pool_segment_host_pages
   callback (Prefill <-> KV responsibility cycle eliminated).
3. Both collective host-capacity vote and reclaim-retry take pool_segment_pages
   as a plain integer value resolved per transaction from the live wave.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PREFILL_ENGINE = ROOT / "batchgen" / "worker" / "prefill_engine.py"
KV_ENGINE = ROOT / "batchgen" / "worker" / "kv_capacity_engine.py"


def _literal_contract(path: Path) -> dict:
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "MODULE_CONTRACT":
                    return ast.literal_eval(node.value)
    raise AssertionError(f"MODULE_CONTRACT not found in {path}")


def test_prefill_engine_declares_k15_contract():
    contract = _literal_contract(PREFILL_ENGINE)
    assert isinstance(contract["purpose"], str) and contract["purpose"].strip()
    assert contract["state_lifetime"] == "process"
    assert contract["owned_mutable_state"] == ("PrefillEngine._prefill_state",)
    assert "batchgen.worker.prefill" in contract["allowed_collaborators"]


def test_kv_capacity_engine_has_no_prefill_callback():
    source = KV_ENGINE.read_text()
    assert "_prefill_pool_segment_host_pages" not in source
    tree = ast.parse(source, filename=str(KV_ENGINE))
    cls = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "KVCapacityEngine"
    )
    methods = {
        node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)
    }
    for name in (
        "_collective_prefill_host_capacity_ok",
        "_retry_prefill_host_capacity_after_reclaim",
    ):
        all_args = [
            arg.arg
            for arg in (methods[name].args.args + methods[name].args.kwonlyargs)
        ]
        assert "pool_segment_pages" in all_args
        assert "_prefill_pool_segment_host_pages" not in all_args
