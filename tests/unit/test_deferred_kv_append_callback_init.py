"""Regression test for _install_decode_kv_append_callbacks deferred-KV init.

Verifies two invariants directly against ``batchgen/batchgen_worker.py``:
1. ``BatchGenWorker.__init__`` initializes ``_deferred_kv_entries`` and
   ``_deferred_kv_entries_aux`` (plus the companion deferred-KV channel slots)
   so a newly constructed worker never raises AttributeError on step 1.
2. ``BatchGenWorker._install_decode_kv_append_callbacks`` succeeds even on a
   bare worker instance (e.g. ``__new__``) before those attributes exist, and
   binds the deferred append channel cleanly through ``KVCapacityEngine``.
"""

from __future__ import annotations

import ast
import pathlib
import textwrap
import types

WORKER_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "batchgen" / "batchgen_worker.py"
)


def _extract_worker_method_node(method_name: str) -> ast.FunctionDef:
    tree = ast.parse(WORKER_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"BatchGenWorker.{method_name} not found")


def test_worker_init_initializes_deferred_kv_channel_attributes():
    init_node = _extract_worker_method_node("__init__")
    written = set()
    for node in ast.walk(init_node):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if (
                    isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"
                ):
                    written.add(target.attr)
        elif isinstance(node, ast.AnnAssign):
            target = node.target
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                written.add(target.attr)

    for attr in (
        "_deferred_kv_entries",
        "_deferred_kv_entries_aux",
        "_deferred_kv_batch",
        "_deferred_kv_worker_view",
        "_deferred_kv_worker_view_aux",
    ):
        assert attr in written, f"BatchGenWorker.__init__ must initialize self.{attr}"


def test_install_decode_kv_append_callbacks_without_preexisting_deferred_lists(
    monkeypatch,
):
    import sys

    if "batchgen.kv_cache.dual_host_kv_coordinator" not in sys.modules:
        fake_kv_pkg = types.ModuleType("batchgen.kv_cache")
        fake_kv_pkg.__path__ = []
        fake_dual = types.ModuleType("batchgen.kv_cache.dual_host_kv_coordinator")
        fake_dual.DualAsyncKVTask = object
        fake_dual.DualHostKVCoordinator = object
        fake_dual_kv = types.ModuleType("batchgen.kv_cache.dual_kv_cache_coordinator")
        fake_dual_kv.DualKVCacheCoordinator = object
        fake_dual_kv.DualPoolPageKeys = object
        fake_gpu_kv = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
        fake_gpu_kv.GPUPagedKVCacheManager = object
        fake_health = types.ModuleType("batchgen.kv_cache.host_kv_health")
        fake_health.format_host_kv_health = lambda *a, **kw: ""
        fake_native = types.ModuleType("batchgen.native_loader")
        fake_native.core_engine = types.SimpleNamespace()
        for mod_name, mod in (
            ("batchgen.kv_cache", fake_kv_pkg),
            ("batchgen.kv_cache.dual_host_kv_coordinator", fake_dual),
            ("batchgen.kv_cache.dual_kv_cache_coordinator", fake_dual_kv),
            ("batchgen.kv_cache.gpu_paged_kv_manager", fake_gpu_kv),
            ("batchgen.kv_cache.host_kv_health", fake_health),
            ("batchgen.native_loader", fake_native),
        ):
            monkeypatch.setitem(sys.modules, mod_name, mod)

    src_lines = WORKER_PATH.read_text(encoding="utf-8").splitlines()
    method_node = _extract_worker_method_node("_install_decode_kv_append_callbacks")
    method_src = textwrap.dedent(
        "\n".join(src_lines[method_node.lineno - 1 : method_node.end_lineno])
    )

    bound = []

    class _FakePhaseState:
        def bind_kv_append(self, target, **kwargs):
            bound.append((target, kwargs))

    ns = {
        "BATCHGEN_SYNC_KV": False,
        "phase_state": _FakePhaseState(),
        "Attn_Wrapper": object(),
        "AttnWrapperBase": object(),
    }
    exec(compile(method_src, str(WORKER_PATH), "exec"), ns)
    install_fn = ns["_install_decode_kv_append_callbacks"]

    kv_view = object()
    worker = types.SimpleNamespace(
        core_engine=types.SimpleNamespace(host_paged_kv_worker_view=kv_view),
        torch_device="cpu",
        _aux_layers_with_slots=lambda: (),
        _decode_phase_context=lambda: None,
        _ensure_async_dma=lambda: None,
    )
    assert not hasattr(worker, "_deferred_kv_entries")
    assert not hasattr(worker, "_deferred_kv_entries_aux")

    seq = types.SimpleNamespace(global_idx=7, current_context_length=12)
    install_fn(worker, [0], [seq])

    assert worker._deferred_kv_entries == []
    assert worker._deferred_kv_entries_aux == []
    assert worker._deferred_kv_batch == ([7], [11])
    assert worker._deferred_kv_worker_view is kv_view
    assert worker._deferred_kv_worker_view_aux is None
    assert len(bound) == 3

    _, cb_kwargs = bound[0]
    cb_kwargs["kv_append_callback"](0, "k_tok", "v_tok")
    assert worker._deferred_kv_entries == [(0, "k_tok", "v_tok")]
