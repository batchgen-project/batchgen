"""Unit and single-writer contract tests for PrefillRuntimeState."""

from __future__ import annotations

from batchgen.worker.prefill_state import MODULE_CONTRACT, PrefillRuntimeState
from tests.worker.state_writes import assert_single_writer


def test_prefill_runtime_state_initialization_and_mutators():
    state = PrefillRuntimeState()
    assert state.pool_page_budget is None
    assert state.prefix_kv_budget_bytes is None
    assert state.global_passes is None
    assert state.admission_live is False
    assert state.wave_ordinal == 0
    assert not state.streamed_sp8_h2d_installed

    state.update_pool_state(pool_page_budget=512, prefix_kv_budget_bytes=1024)
    assert state.pool_page_budget == 512
    assert state.prefix_kv_budget_bytes == 1024

    # Explicit None clears optional pool fields via _UNSET sentinel.
    state.update_pool_state(pool_wave="wave-1")
    assert state.pool_wave == "wave-1"
    state.clear_pool_wave()
    assert state.pool_wave is None
    state.update_pool_state(prefix_kv_budget_bytes=None)
    assert state.prefix_kv_budget_bytes is None

    state.update_admission_state(
        live=True, selection="sel", state=("s",), totals=(10,), reservation_outcome="ok"
    )
    assert state.admission_live is True
    assert state.admission_selection == "sel"
    state.update_admission_state(
        live=False, selection=None, state=None, totals=None, reservation_outcome=None
    )
    assert state.admission_live is False
    assert state.admission_selection is None
    assert state.admission_state is None
    assert state.admission_totals is None
    assert state.reservation_outcome is None

    state.record_wave(wave_ordinal=1, wave_uuids=["u1", "u2"])
    assert state.wave_ordinal == 1
    assert state.wave_uuids == ["u1", "u2"]

    assert state.increment_global_passes() == 1
    assert state.increment_global_passes() == 2
    state.set_global_passes(None)
    assert state.global_passes is None

    state.set_streamed_sp8_fingerprint(True, "fp123")
    assert state.streamed_sp8_h2d_installed
    assert state.streamed_sp8_weight_copy_fingerprint == "fp123"


def test_prefill_runtime_state_module_contract():
    assert MODULE_CONTRACT["state_lifetime"] == "phase"
    assert "PrefillRuntimeState.pool_page_budget" in MODULE_CONTRACT["owned_mutable_state"]
    assert MODULE_CONTRACT["allowed_collaborators"] == ()


def test_prefill_state_has_no_external_writes():
    assert_single_writer(PrefillRuntimeState, PrefillRuntimeState.__slots__)
