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
    assert pr_contract["owned_mutable_state"] == ("held_decode_phase_context",)
    assert pr_contract["allowed_collaborators"] == ()
    assert isinstance(pr_contract["purpose"], str) and pr_contract["purpose"].strip()

    de_contract = decode_engine.MODULE_CONTRACT
    assert de_contract["state_lifetime"] == "round"
    assert de_contract["owned_mutable_state"] == ()
    assert "batchgen.worker.sampling_residency" in de_contract["allowed_collaborators"]
    assert "batchgen.batchgen_worker" not in de_contract["allowed_collaborators"]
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
