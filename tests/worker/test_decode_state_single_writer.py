"""Unit and single-writer contract tests for DecodeRuntimeState."""

from __future__ import annotations

from batchgen.worker.decode_state import MODULE_CONTRACT, DecodeRuntimeState
from tests.worker.state_writes import assert_single_writer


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
    assert MODULE_CONTRACT["allowed_collaborators"] == (
        "batchgen.eventlog.counters",
        "batchgen.worker.token_logprobs",
    )


def test_decode_state_has_no_external_writes():
    assert_single_writer(
        DecodeRuntimeState,
        DecodeRuntimeState.__slots__,
        exempt=("worker/decode_engine.py",),
    )


def test_decode_metadata_invalidation_keeps_staging_event():
    state = DecodeRuntimeState()
    event = object()
    state.update_metadata_staging(
        batch_key="batch", cpu_seqlens=[8, 16], staging_event=event
    )
    state.invalidate_metadata_cache()
    assert state.decode_metadata_batch_key is None
    assert state.decode_metadata_cpu_seqlens is None
    assert state.decode_metadata_staging_event is event


def test_decode_timing_updates_do_not_double_count_steps_or_boundaries():
    state = DecodeRuntimeState()
    counters = object()
    state.publish_step_counters(counters)
    state.advance_boundary_count()
    state.record_boundary_timing(3.5)
    state.record_forward(1.5)
    state.set_cumulative_iterations(7)
    state.add_forward_time(0.5)
    assert state.step_counters is counters
    assert state.boundary_count == state.cumulative_decode_boundaries == 1
    assert state.cumulative_boundary_ms == 3.5
    assert state.cumulative_decode_iterations == 7
    assert state.cumulative_forward_ms == 2.0


def test_decode_logprob_histories_are_lazy_and_selectively_discarded():
    state = DecodeRuntimeState()
    state.discard_logprob_histories(["unknown"])
    assert state.batch_logprobs is None
    history = object()
    state.register_logprob_history("accepted", history)
    state.register_logprob_history("rejected", object())
    state.discard_logprob_histories(["unknown", "rejected"])
    assert state.batch_logprobs == {"accepted": history}
