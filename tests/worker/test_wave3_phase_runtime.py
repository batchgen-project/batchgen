"""Direct CPU tests for Wave 3 Slice 9 (PhaseRuntime + decode_engine K15)."""

from __future__ import annotations

import pytest

from batchgen.worker import decode_engine, phase_runtime
from batchgen.worker.phase_runtime import (
    PhaseRuntime,
    assert_decode_phase_active,
    assert_gpu_kv_rebind_allowed,
)


def test_phase_runtime_and_decode_engine_declare_k15_contracts() -> None:
    pr_contract = phase_runtime.MODULE_CONTRACT
    assert pr_contract["state_lifetime"] == "phase"
    assert "PhaseRuntime._held_decode_phase_context" in pr_contract["owned_mutable_state"]
    assert "PhaseRuntime.phase_prefill_profile" in pr_contract["owned_mutable_state"]
    assert pr_contract["allowed_collaborators"] == ()
    assert isinstance(pr_contract["purpose"], str) and pr_contract["purpose"].strip()

    de_contract = decode_engine.MODULE_CONTRACT
    assert de_contract["state_lifetime"] == "stateless"
    assert de_contract["owned_mutable_state"] == ()
    assert "batchgen.worker.sampling_residency" in de_contract["allowed_collaborators"]
    assert "batchgen.worker.engine.batchgen_worker" not in de_contract["allowed_collaborators"]
    assert isinstance(de_contract["purpose"], str) and de_contract["purpose"].strip()


def test_phase_runtime_enter_exit_and_rebind_guards() -> None:
    rt = PhaseRuntime()
    assert rt.held_decode_phase_context is None

    # Out of phase: rebind allowed, decode active fails loud.
    rt.assert_gpu_kv_rebind_allowed(rank=0)
    with pytest.raises(RuntimeError, match="no held decode-phase context"):
        rt.assert_decode_phase_active(rank=0)

    # Enter phase pins the context; nested entry and GPU KV rebind fail loud.
    ctx = object()
    assert rt.enter_decode_phase(ctx, rank=1) is ctx
    assert rt.held_decode_phase_context is ctx
    rt.assert_decode_phase_active(rank=1)
    with pytest.raises(RuntimeError, match="held decode context"):
        rt.enter_decode_phase(object(), rank=1)
    with pytest.raises(RuntimeError, match="decode-phase context is held"):
        rt.assert_gpu_kv_rebind_allowed(rank=1)

    # Exit drops the context unconditionally and re-enables rebind + next entry.
    rt.exit_decode_phase()
    assert rt.held_decode_phase_context is None
    rt.exit_decode_phase()
    rt.assert_gpu_kv_rebind_allowed(rank=1)
    assert_gpu_kv_rebind_allowed(None, rank=1)
    with pytest.raises(RuntimeError, match="no held decode-phase context"):
        assert_decode_phase_active(None, rank=1)

    # Single-writer enforcement: direct attribute writes, instance __dict__, and None entry fail loud.
    assert not hasattr(rt, "__dict__")
    with pytest.raises(TypeError):
        vars(rt)
    with pytest.raises(AttributeError):
        rt.held_decode_phase_context = object()  # type: ignore[misc]
    with pytest.raises(ValueError, match="non-None"):
        rt.enter_decode_phase(None, rank=1)


def test_phase_runtime_decode_phase_context_helper() -> None:
    rt = PhaseRuntime()
    built = []

    def build_fn():
        obj = object()
        built.append(obj)
        return obj

    # Out of phase: invokes build_fn each time.
    first = rt.decode_phase_context(build_fn)
    second = rt.decode_phase_context(build_fn)
    assert len(built) == 2
    assert first is built[0] and second is built[1]

    # Inside phase: returns held context without invoking build_fn.
    held = object()
    rt.enter_decode_phase(held, rank=0)
    assert rt.decode_phase_context(build_fn) is held
    assert len(built) == 2

    rt.exit_decode_phase()
    third = rt.decode_phase_context(build_fn)
    assert len(built) == 3 and third is built[2]


def test_worker_held_decode_phase_context_has_no_setter() -> None:
    """BatchGenWorker._held_decode_phase_context must be read-only (no bypass setter)."""
    import ast
    from pathlib import Path

    worker_src = Path(__file__).resolve().parents[2] / "batchgen" / "worker" / "engine" / "batchgen_worker.py"
    tree = ast.parse(worker_src.read_text(encoding="utf-8"), filename=str(worker_src))
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    setters = [
        n for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_held_decode_phase_context"
        and any(
            isinstance(d, ast.Attribute) and d.attr == "setter"
            for d in n.decorator_list
        )
    ]
    assert setters == []
