"""Unit and single-writer contract tests for DecodeRuntimeState."""

from __future__ import annotations

from batchgen.worker.decode_state import DecodeRuntimeState, MODULE_CONTRACT


def test_decode_runtime_state_initialization_and_mutators():
    state = DecodeRuntimeState()
    assert state.boundary_count == 0
    assert state.current_decode_local_batch_size == 0

    state.record_boundary(15.5)
    assert state.boundary_count == 1
    assert state.cumulative_boundary_ms == 15.5

    state.record_forward(2.5)
    assert state.cumulative_decode_iterations == 1
    assert state.cumulative_forward_ms == 2.5

    state.update_batch_sizing(local_batch_size=8, group_idx=1, tokens_unread=32)
    assert state.current_decode_local_batch_size == 8
    assert state.decode_group_idx == 1
    assert state.decode_tokens_unread == 32


def test_decode_runtime_state_module_contract():
    assert MODULE_CONTRACT["state_lifetime"] == "round"
    assert "DecodeRuntimeState.boundary_count" in MODULE_CONTRACT["owned_mutable_state"]
    assert MODULE_CONTRACT["allowed_collaborators"] == ()
