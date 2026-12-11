"""Unit and single-writer contract tests for PrefillRuntimeState."""

from __future__ import annotations

from batchgen.worker.prefill_state import PrefillRuntimeState, MODULE_CONTRACT


def test_prefill_runtime_state_initialization_and_mutators():
    state = PrefillRuntimeState()
    assert state.pool_page_budget == 0
    assert state.wave_ordinal == 0
    assert not state.streamed_sp8_h2d_installed

    state.update_pool_state(pool_page_budget=512, prefix_kv_budget_bytes=1024)
    assert state.pool_page_budget == 512
    assert state.prefix_kv_budget_bytes == 1024

    state.record_wave(wave_ordinal=1, wave_uuids=["u1", "u2"])
    assert state.wave_ordinal == 1
    assert state.wave_uuids == ["u1", "u2"]

    assert state.increment_global_passes() == 1
    assert state.increment_global_passes() == 2

    state.set_streamed_sp8_fingerprint(True, "fp123")
    assert state.streamed_sp8_h2d_installed
    assert state.streamed_sp8_weight_copy_fingerprint == "fp123"


def test_prefill_runtime_state_module_contract():
    assert MODULE_CONTRACT["state_lifetime"] == "phase"
    assert "PrefillRuntimeState.pool_page_budget" in MODULE_CONTRACT["owned_mutable_state"]
    assert MODULE_CONTRACT["allowed_collaborators"] == ()
