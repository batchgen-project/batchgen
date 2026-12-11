"""CPU checks for the context-built KV stats manager.

The stats backend used to be a class nested inside the worker-shaped
``_make_kv_cache_manager`` that closed over the whole worker. It is now a
module-level class (``batchgen.worker.kv_capacity_engine._TorchKVStatsBackend``)
constructed from the frozen context's two KV handles, and the manager is built
fresh on every call. These tests pin both halves:

- the backend holds exactly the two references it is constructed with, and
  neither the backend class nor ``_make_kv_cache_manager`` mentions a worker;
- ``_get_host_kv_free_pages`` routes one read through the fresh
  ``KVCacheManager`` for every stats-tier flag combination, reading the same
  host view at the same moments.

The engine module imports on CPU (tests/unit/conftest.py stubs triton and the
native loader), so the real classes are imported and exercised directly; the
structural pins parse the engine source itself.
"""

from __future__ import annotations

import ast
import pathlib
import types

import torch

from batchgen.worker.admission.context import (
    DecodePhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.kv_capacity_engine import (
    KVCapacityEngine,
    _TorchKVStatsBackend,
)
from batchgen.worker.kv_manager import KVStats

KV_CAPACITY_SOURCE = (
    pathlib.Path(__file__).resolve().parents[2]
    / "batchgen"
    / "worker"
    / "kv_capacity_engine.py"
)


def _engine_tree() -> ast.Module:
    return ast.parse(
        KV_CAPACITY_SOURCE.read_text(), filename=str(KV_CAPACITY_SOURCE)
    )


def _module_level_class(name: str) -> ast.ClassDef:
    for node in _engine_tree().body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"{KV_CAPACITY_SOURCE} has no module-level class {name}")


def _engine_method(name: str) -> ast.FunctionDef:
    for node in _engine_tree().body:
        if isinstance(node, ast.ClassDef) and node.name == "KVCapacityEngine":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError(f"KVCapacityEngine has no method {name}")


def _identifiers(node: ast.AST) -> set:
    names = set()
    for item in ast.walk(node):
        if isinstance(item, ast.Name):
            names.add(item.id)
        elif isinstance(item, ast.arg):
            names.add(item.arg)
        elif isinstance(item, ast.Attribute):
            names.add(item.attr)
        elif isinstance(item, ast.keyword) and item.arg is not None:
            names.add(item.arg)
    return names


class _FakeHostView:
    """Counts its reads so the moments of each read stay observable."""

    def __init__(self, free: int, used: int, total: int) -> None:
        self._stats = types.SimpleNamespace(
            num_free_pages=free, num_used_pages=used, num_total_pages=total
        )
        self.calls = 0

    def get_stats(self):
        self.calls += 1
        return self._stats


def _make_ctx(*, host_view, gpu_kv=None) -> DecodePhaseContext:
    """A frozen decode context carrying exactly the two KV stats handles."""
    return DecodePhaseContext(
        facts=RankFacts(
            rank=0,
            world_size=1,
            local_rank=0,
            local_world_size=1,
            rank_ctx=None,
            attn_tp_size=1,
            device=torch.device("cpu"),
            page_size=1,
            decision_interval=1,
            enable_prefix_cache=False,
            enable_host_kv_eviction=False,
            host_kv_chunk_size=1,
        ),
        sched=SchedulingState(pool=None, seq_table=None, trajectories=None),
        gpu_kv=gpu_kv,
        host_view=host_view,
        core_engine=None,
        gpu_resident=None,
        prefix_coordinator=None,
        prefix_runtime=None,
        chunk_sizer=None,
        parallel_manager=None,
    )


def test_backend_holds_exactly_the_two_constructed_references():
    host_view = object()
    gpu_kv = object()
    backend = _TorchKVStatsBackend(host_view, gpu_kv)
    assert vars(backend) == {"_host_view": host_view, "_gpu_kv": gpu_kv}


def test_backend_reads_the_given_handles_and_tolerates_unbound_gpu():
    host_view = _FakeHostView(free=11, used=5, total=16)
    backend = _TorchKVStatsBackend(host_view, None)
    assert backend.get_host_stats() == KVStats(
        num_free_pages=11, num_used_pages=5, num_total_pages=16
    )
    assert backend.get_gpu_stats() is None
    assert host_view.calls == 1


def test_backend_and_manager_factory_never_mention_a_worker():
    assert "worker" not in _identifiers(_module_level_class("_TorchKVStatsBackend"))
    assert "worker" not in _identifiers(_engine_method("_make_kv_cache_manager"))


def test_manager_factory_builds_backend_from_the_context_handles():
    """The fresh manager's backend carries the context's two references."""
    host_view = _FakeHostView(free=1, used=0, total=1)
    gpu_kv = object()
    manager = KVCapacityEngine()._make_kv_cache_manager(
        _make_ctx(host_view=host_view, gpu_kv=gpu_kv)
    )
    backend = manager._backend
    assert isinstance(backend, _TorchKVStatsBackend)
    assert vars(backend) == {"_host_view": host_view, "_gpu_kv": gpu_kv}


# --------------------------------------------------------------------------- #
#  _get_host_kv_free_pages behaviour across the stats-tier flags
# --------------------------------------------------------------------------- #


def test_free_pages_routes_unconditionally_through_kv_cache_manager():
    """Single canonical path (K9): one read through the fresh KVCacheManager."""
    view = _FakeHostView(free=42, used=58, total=100)
    engine = KVCapacityEngine()
    assert engine._get_host_kv_free_pages(_make_ctx(host_view=view)) == 42
    assert view.calls == 1


def test_legacy_kv_stats_helpers_are_retired():
    """No legacy dual-path KV stats helpers remain on KVCapacityEngine."""
    tree = _engine_tree()
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KVCapacityEngine"
    )
    names = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
    assert "_legacy_get_host_kv_free_pages" not in names
    assert "_legacy_get_host_kv_utilization" not in names
