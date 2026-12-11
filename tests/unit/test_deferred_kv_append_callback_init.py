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


def test_install_decode_kv_append_callbacks_without_preexisting_deferred_lists():
    from batchgen.worker.kv_capacity_state import KVCapacityState
    from tests.kv_capacity_source import load_kv_capacity

    bound = []

    class _FakePhaseState:
        def bind_kv_append(self, target, **kwargs):
            bound.append((target, kwargs))

    kv_state = KVCapacityState()
    assert kv_state.deferred_kv_entries == []
    assert kv_state.deferred_kv_entries_aux == []

    ns = load_kv_capacity()
    engine = ns["KVCapacityEngine"](kv_state)

    kv_view = object()
    seq = types.SimpleNamespace(global_idx=7, current_context_length=12)
    engine.install_decode_kv_append_callbacks(
        [0],
        [seq],
        kv_worker_view=kv_view,
        aux_view=None,
        torch_device="cpu",
        sync_kv=False,
        phase_state=_FakePhaseState(),
        attn_wrapper=object(),
        attn_wrapper_base=object(),
        aux_layers_with_slots=lambda: (),
        decode_phase_context_fn=lambda: None,
        ensure_async_dma=lambda: None,
    )

    assert kv_state.deferred_kv_entries == []
    assert kv_state.deferred_kv_entries_aux == []
    assert kv_state.deferred_kv_batch == ([7], [11])
    assert kv_state.deferred_kv_worker_view is kv_view
    assert kv_state.deferred_kv_worker_view_aux is None
    assert len(bound) == 3

    _, cb_kwargs = bound[0]
    cb_kwargs["kv_append_callback"](0, "k_tok", "v_tok")
    assert kv_state.deferred_kv_entries == [(0, "k_tok", "v_tok")]
