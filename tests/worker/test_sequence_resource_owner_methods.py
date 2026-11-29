# ---------------------------------------------------------------------------- #
#  BatchGen                                                                     #
#  Copyright (c) 2025-2026 BatchGen Team                                        #
#  Licensed under the Apache License, Version 2.0                               #
# ---------------------------------------------------------------------------- #
"""Unit tests for the ``SequenceEntry`` resource-scalar lifecycle methods.

Each method owns one group of per-sequence resource-scalar writes that the
worker and the engines previously assigned directly (pinned by
``test_sequence_resource_scalars_single_writer``).  These tests pin the exact
fields each method writes, the one observable write order (a held group is
saved before it is cleared; the eviction snapshot reads the decoded length,
not the re-entry length), and the fields each method must NOT touch.
"""

import pytest

from batchgen.sequence import (
    AdmittedPromptRebindError,
    HostReservationCommitError,
    SequenceEntry,
)

PAGE = SequenceEntry.PAGE_SIZE


def _entry(**overrides):
    seq = SequenceEntry(
        uuid="u" * 32, global_idx=7, prompt_length=100, max_decode_length=50
    )
    for name, value in overrides.items():
        setattr(seq, name, value)
    return seq


# --------------------------------------------------------------------------- #
#  drop_decode_group                                                           #
# --------------------------------------------------------------------------- #

def test_drop_decode_group_saves_the_held_group_before_clearing():
    seq = _entry(decode_dp_group=3, evicted_from_dp_group=None)
    seq.drop_decode_group()
    assert (seq.decode_dp_group, seq.evicted_from_dp_group) == (None, 3)


def test_drop_decode_group_keeps_the_record_when_no_group_is_held():
    # A redundant drop (already evicted, never re-grouped) must not erase the
    # earlier record.
    seq = _entry(decode_dp_group=None, evicted_from_dp_group=5)
    seq.drop_decode_group()
    assert (seq.decode_dp_group, seq.evicted_from_dp_group) == (None, 5)


def test_drop_decode_group_saves_nothing_when_never_grouped():
    seq = _entry()
    assert (seq.decode_dp_group, seq.evicted_from_dp_group) == (None, None)
    seq.drop_decode_group()
    assert (seq.decode_dp_group, seq.evicted_from_dp_group) == (None, None)


# --------------------------------------------------------------------------- #
#  assign_decode_group                                                         #
# --------------------------------------------------------------------------- #

def test_assign_decode_group_stamps_the_group_and_clears_the_record():
    # Symmetric to drop_decode_group: a re-entry that returns to the group it
    # decoded on is grouped again, so the eviction record is cleared.
    seq = _entry(decode_dp_group=None, evicted_from_dp_group=2)
    seq.assign_decode_group(3)
    assert (seq.decode_dp_group, seq.evicted_from_dp_group) == (3, None)


# --------------------------------------------------------------------------- #
#  mirror_decode_state                                                         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("slot", [-1, 1.5, "2", None])
def test_assign_buffer_slot_refuses_invalid_slots_without_losing_the_binding(slot):
    seq = _entry()
    seq.assign_buffer_slot(3)
    with pytest.raises(ValueError, match="buffer slot must be a non-negative int"):
        seq.assign_buffer_slot(slot)
    assert seq._buffer_slot == 3


def test_release_buffer_slot_accepts_an_unbound_or_bound_entry():
    seq = _entry()
    seq.release_buffer_slot()
    assert seq._buffer_slot == -1
    seq.assign_buffer_slot(0)
    seq.release_buffer_slot()
    assert seq._buffer_slot == -1


def test_admission_prompt_stamp_precedes_the_full_length_identity_bind():
    seq = _entry()
    seq.bind_admission_prompt_length(120)
    assert seq.prompt_length == 120
    assert (seq.original_prompt_length, seq.current_context_length) == (100, 100)
    seq.bind_admitted_prompt(120)
    assert (seq.original_prompt_length, seq.current_context_length) == (120, 120)


def test_migration_restores_the_effective_prompt_before_rebasing_decode():
    observed = []

    class ObservedSequence(SequenceEntry):
        def rebase_decoded_length(self, decoded_length):
            observed.append(self.prompt_length)
            super().rebase_decoded_length(decoded_length)

    seq = ObservedSequence("u", global_idx=7, prompt_length=100, max_decode_length=50)
    seq.restore_migrated_lengths(120, 25)
    assert observed == [120]
    assert (seq.original_prompt_length, seq.decoded_length, seq.current_context_length) == (
        100, 25, 125,
    )


def test_mirror_prompt_length_keeps_the_received_decode_context_until_repair():
    seq = _entry()
    seq.mirror_decode_state(7, 999, 3)
    seq.mirror_prompt_length(120)
    assert seq.prompt_length == 120
    assert (seq.original_prompt_length, seq.decoded_length, seq.current_context_length) == (
        100, 7, 999,
    )
    assert seq.gpu_pages_allocated == 3


def test_mirror_decode_state_adopts_the_triple_without_validation():
    # Deliberately inconsistent: ccl != original_prompt_length + dl.  A
    # mirror must not validate or assert -- other local fields are stale at
    # mirror time, and the call sites repair the identity afterwards.
    seq = _entry(host_pages_allocated=4, host_owned_pages=4,
                 host_token_capacity=4 * PAGE)
    seq.mirror_decode_state(7, 999, 3)
    assert seq.decoded_length == 7
    assert seq.current_context_length == 999
    assert seq.gpu_pages_allocated == 3
    # Not a host-side or prompt write.
    assert seq.host_pages_allocated == 4
    assert seq.host_owned_pages == 4
    assert seq.host_token_capacity == 4 * PAGE
    assert seq.prompt_length == 100


# --------------------------------------------------------------------------- #
#  mirror_host_counters                                                        #
# --------------------------------------------------------------------------- #

def test_mirror_host_counters_adopts_even_a_terminal_capacity_gap():
    # tokens != pages * PAGE_SIZE: commit_host_reservation refuses this, but
    # the mirror adopts whatever the owner reported (the planner explicitly
    # admits terminal capacity gaps via allow_terminal_capacity_gap).
    seq = _entry(gpu_pages_allocated=4, decoded_length=30,
                 current_context_length=130)
    seq.mirror_host_counters(5, 2, 5 * PAGE - 1)
    assert seq.host_pages_allocated == 5
    assert seq.host_owned_pages == 2
    assert seq.host_token_capacity == 5 * PAGE - 1
    # Not a GPU-side or length write.
    assert seq.gpu_pages_allocated == 4
    assert seq.decoded_length == 30
    assert seq.current_context_length == 130


# --------------------------------------------------------------------------- #
#  grow_host_kv                                                                #
# --------------------------------------------------------------------------- #

def test_grow_host_kv_increments_exactly_the_three_host_counters():
    seq = _entry(
        host_pages_allocated=2,
        host_owned_pages=1,
        host_token_capacity=2 * PAGE,
        gpu_pages_allocated=4,
    )
    seq.grow_host_kv(3)
    assert seq.host_token_capacity == 5 * PAGE
    assert seq.host_pages_allocated == 5
    assert seq.host_owned_pages == 4
    # Not a GPU-side or length write.
    assert seq.gpu_pages_allocated == 4
    assert seq.current_context_length == 100


# --------------------------------------------------------------------------- #
#  release_gpu_pages                                                           #
# --------------------------------------------------------------------------- #

def test_release_gpu_pages_zeroes_only_the_gpu_page_count():
    seq = _entry(
        gpu_pages_allocated=12,
        had_initial_gpu_reservation=True,
        host_pages_allocated=4,
        host_owned_pages=4,
        host_token_capacity=4 * PAGE,
    )
    seq.release_gpu_pages()
    assert seq.gpu_pages_allocated == 0
    # Unlike reset_gpu_allocation: a resumed sequence keeps its reservation
    # history, so the next load takes the extension buffer.
    assert seq.had_initial_gpu_reservation is True
    # Host counters are untouched (host KV is retained on hold).
    assert seq.host_pages_allocated == 4
    assert seq.host_owned_pages == 4
    assert seq.host_token_capacity == 4 * PAGE


def test_release_gpu_pages_is_idempotent():
    seq = _entry(gpu_pages_allocated=12)
    seq.release_gpu_pages()
    seq.release_gpu_pages()
    assert seq.gpu_pages_allocated == 0


# --------------------------------------------------------------------------- #
#  release_all_kv                                                              #
# --------------------------------------------------------------------------- #

def test_release_all_kv_zeroes_the_four_kv_counters_and_nothing_else():
    seq = _entry(
        gpu_pages_allocated=6,
        host_pages_allocated=4,
        host_owned_pages=3,
        host_token_capacity=4 * PAGE,
        decode_dp_group=1,
        evicted_from_dp_group=2,
        decoded_length=30,
        current_context_length=130,
    )
    seq.release_all_kv()
    assert seq.gpu_pages_allocated == 0
    assert seq.host_pages_allocated == 0
    assert seq.host_owned_pages == 0
    assert seq.host_token_capacity == 0
    # The eviction path keeps the group record and the lengths; they are
    # restamped by their own owners.
    assert seq.decode_dp_group == 1
    assert seq.evicted_from_dp_group == 2
    assert seq.decoded_length == 30
    assert seq.current_context_length == 130


# --------------------------------------------------------------------------- #
#  finish_and_release                                                          #
# --------------------------------------------------------------------------- #

def test_finish_and_release_zeroes_kv_and_clears_the_saved_group():
    seq = _entry(
        gpu_pages_allocated=6,
        host_pages_allocated=4,
        host_owned_pages=3,
        host_token_capacity=4 * PAGE,
        decode_dp_group=1,
        evicted_from_dp_group=2,
        decoded_length=30,
        current_context_length=130,
    )
    seq.finish_and_release()
    assert seq.gpu_pages_allocated == 0
    assert seq.host_pages_allocated == 0
    assert seq.host_owned_pages == 0
    assert seq.host_token_capacity == 0
    assert seq.evicted_from_dp_group is None
    # Completion does not touch the live group binding or the lengths.
    assert seq.decode_dp_group == 1
    assert seq.decoded_length == 30
    assert seq.current_context_length == 130


# --------------------------------------------------------------------------- #
#  begin_eviction                                                              #
# --------------------------------------------------------------------------- #

def test_begin_eviction_restamps_the_three_length_scalars():
    seq = _entry(decoded_length=30, current_context_length=130)
    assert seq.prompt_length == 100
    seq.begin_eviction(120)
    # The snapshot reads the decoded length (30), never the re-entry length.
    assert seq.total_decoded_before_eviction == 30
    assert seq.prompt_length == 120
    assert seq.current_context_length == 120
    # Untouched: the caller computes the re-entry length from these.
    assert seq.decoded_length == 30
    assert seq.reentry_decoded_baseline == 0
    assert seq.original_prompt_length == 100
    # No resource counter is written here; the KV release is a separate call.
    seq2 = _entry(decoded_length=30, gpu_pages_allocated=6, host_pages_allocated=4)
    seq2.begin_eviction(120)
    assert seq2.gpu_pages_allocated == 6
    assert seq2.host_pages_allocated == 4


# --------------------------------------------------------------------------- #
#  commit_host_reservation                                                     #
# --------------------------------------------------------------------------- #

def test_commit_host_reservation_stamps_exactly_the_three_host_counters():
    seq = _entry(
        host_pages_allocated=1,
        host_owned_pages=1,
        host_token_capacity=PAGE,
        gpu_pages_allocated=4,
        decoded_length=30,
        current_context_length=130,
    )
    seq.commit_host_reservation(7, 7 * PAGE, 5)
    assert seq.host_pages_allocated == 7
    assert seq.host_token_capacity == 7 * PAGE
    assert seq.host_owned_pages == 5
    # Not a GPU-side or length write.
    assert seq.gpu_pages_allocated == 4
    assert seq.decoded_length == 30
    assert seq.current_context_length == 130


def test_commit_host_reservation_migration_form_owns_every_page():
    # The migration rebase re-stamps all three from the destination's
    # allocation: (p, p * PAGE_SIZE, p).
    seq = _entry(host_pages_allocated=3, host_owned_pages=2,
                 host_token_capacity=3 * PAGE)
    seq.commit_host_reservation(9, 9 * PAGE, 9)
    assert (seq.host_pages_allocated, seq.host_owned_pages) == (9, 9)
    assert seq.host_token_capacity == 9 * PAGE


def test_commit_host_reservation_refuses_a_broken_capacity_identity():
    seq = _entry(host_pages_allocated=3, host_owned_pages=2,
                 host_token_capacity=3 * PAGE)
    with pytest.raises(HostReservationCommitError, match="tokens="):
        seq.commit_host_reservation(7, 7 * PAGE - 1, 7)
    # Refused before any write: the commit is all-or-nothing.
    assert seq.host_pages_allocated == 3
    assert seq.host_owned_pages == 2
    assert seq.host_token_capacity == 3 * PAGE


def test_commit_host_reservation_refuses_owning_more_than_allocated():
    seq = _entry(host_pages_allocated=3, host_owned_pages=2,
                 host_token_capacity=3 * PAGE)
    with pytest.raises(HostReservationCommitError, match="exceeds pages"):
        seq.commit_host_reservation(7, 7 * PAGE, 8)
    assert seq.host_pages_allocated == 3
    assert seq.host_owned_pages == 2
    assert seq.host_token_capacity == 3 * PAGE


# --------------------------------------------------------------------------- #
#  share_owned_pages                                                           #
# --------------------------------------------------------------------------- #

def test_share_owned_pages_deducts_only_the_owned_count():
    seq = _entry(host_pages_allocated=5, host_owned_pages=5,
                 host_token_capacity=5 * PAGE)
    seq.share_owned_pages(2, where="unit share")
    assert seq.host_owned_pages == 3
    # The chain allocation and capacity are not what sharing moves.
    assert seq.host_pages_allocated == 5
    assert seq.host_token_capacity == 5 * PAGE


def test_share_owned_pages_zero_share_still_passes_the_invariant():
    # A rank that shares nothing (a non-owner at reservation, an empty retain at prefix commit)
    # still goes through HOST_OWNED_PAGE, so an empty chain is refused.
    seq = _entry(host_pages_allocated=4, host_owned_pages=4)
    seq.share_owned_pages(0, where="unit zero share")
    assert seq.host_owned_pages == 4

    empty = _entry(host_pages_allocated=0, host_owned_pages=0)
    with pytest.raises(RuntimeError, match=r"HOST_OWNED_PAGE broken at unit zero"):
        empty.share_owned_pages(0, where="unit zero share on empty chain")


def test_share_owned_pages_refuses_sharing_the_whole_chain():
    seq = _entry(host_pages_allocated=3, host_owned_pages=3)
    with pytest.raises(RuntimeError, match=r"\[SCHED_INVARIANT\] HOST_OWNED_PAGE"):
        seq.share_owned_pages(3, where="unit full share")
    # Refused before the write.
    assert seq.host_owned_pages == 3


# --------------------------------------------------------------------------- #
#  grant_gpu_pages                                                             #
# --------------------------------------------------------------------------- #

def test_grant_gpu_pages_initial_stamps_the_total_and_marks_the_reservation():
    seq = _entry(
        host_pages_allocated=4,
        host_owned_pages=4,
        host_token_capacity=4 * PAGE,
        decoded_length=30,
        current_context_length=130,
    )
    assert seq.had_initial_gpu_reservation is False
    seq.grant_gpu_pages(6, initial=True)
    assert seq.gpu_pages_allocated == 6
    assert seq.had_initial_gpu_reservation is True
    # Not a host-side or length write.
    assert seq.host_pages_allocated == 4
    assert seq.host_owned_pages == 4
    assert seq.host_token_capacity == 4 * PAGE
    assert seq.decoded_length == 30
    assert seq.current_context_length == 130


def test_grant_gpu_pages_extension_writes_the_total_and_keeps_the_flag():
    # The page-boundary extension commits the new TOTAL (not a delta) and
    # never touches the reservation flag, in either state.
    seq = _entry(gpu_pages_allocated=6, had_initial_gpu_reservation=True)
    seq.grant_gpu_pages(8, initial=False)
    assert seq.gpu_pages_allocated == 8
    assert seq.had_initial_gpu_reservation is True

    fresh = _entry(gpu_pages_allocated=2)
    fresh.grant_gpu_pages(3, initial=False)
    assert fresh.gpu_pages_allocated == 3
    assert fresh.had_initial_gpu_reservation is False


def test_grant_gpu_pages_marks_after_the_scalar_write():
    # Inside the method the scalar is committed BEFORE the reservation is
    # marked, the statement order of every site it replaced; any sizing that
    # reads the flag therefore happens in the caller, before the call.
    seen = []

    class _Observed(SequenceEntry):
        def mark_initial_gpu_reservation_done(self):
            seen.append(self.gpu_pages_allocated)
            super().mark_initial_gpu_reservation_done()

    seq = _Observed(
        uuid="u" * 32, global_idx=7, prompt_length=100, max_decode_length=50
    )
    seq.grant_gpu_pages(5, initial=True)
    assert seen == [5]


def test_grant_gpu_pages_redundant_initial_restamp_is_idempotent():
    # Decode entry re-stamps a sequence the allocator already granted: the
    # recomputed total overwrites and the flag simply stays set.
    seq = _entry()
    seq.grant_gpu_pages(6, initial=True)
    seq.grant_gpu_pages(6, initial=True)
    assert seq.gpu_pages_allocated == 6
    assert seq.had_initial_gpu_reservation is True


# --------------------------------------------------------------------------- #
#  rebase_decoded_length                                                       #
# --------------------------------------------------------------------------- #

def test_rebase_decoded_length_restores_the_context_identity():
    seq = _entry(decoded_length=5, current_context_length=105)
    seq.rebase_decoded_length(42)
    assert seq.decoded_length == 42
    # ccl == original_prompt_length + dl, from the ORIGINAL prompt length.
    assert seq.current_context_length == 100 + 42
    # Not a prompt or resource write.
    assert seq.prompt_length == 100
    assert seq.original_prompt_length == 100
    assert seq.host_pages_allocated == 0
    assert seq.gpu_pages_allocated == 0


def test_rebase_decoded_length_uses_original_prompt_after_reentry():
    # After an eviction cycle prompt_length holds the re-entry length; the
    # identity is anchored on original_prompt_length, exactly as the
    # migration-receive site computed it.
    seq = _entry(decoded_length=30, current_context_length=130)
    seq.begin_eviction(120)
    seq.rebase_decoded_length(30)
    assert seq.prompt_length == 120
    assert seq.current_context_length == 100 + 30


# --------------------------------------------------------------------------- #
#  bind_admitted_prompt                                                        #
# --------------------------------------------------------------------------- #

def test_bind_admitted_prompt_stamps_the_three_length_fields():
    # Admission binds the tokenized length over the pre-tokenization guess.
    seq = _entry()
    seq.bind_admitted_prompt(93)
    assert seq.prompt_length == 93
    assert seq.original_prompt_length == 93
    assert seq.current_context_length == 93
    # Not a counter or resource write.
    assert seq.decoded_length == 0
    assert seq.gpu_pages_allocated == 0
    assert seq.host_pages_allocated == 0


def test_bind_admitted_prompt_refuses_a_sequence_that_already_decoded():
    seq = _entry(decoded_length=3, current_context_length=103)
    with pytest.raises(AdmittedPromptRebindError, match="decoded_length=3"):
        seq.bind_admitted_prompt(93)
    # Refused before any write.
    assert seq.prompt_length == 100
    assert seq.original_prompt_length == 100
    assert seq.current_context_length == 103


# --------------------------------------------------------------------------- #
#  advance_one_token                                                           #
# --------------------------------------------------------------------------- #

def test_advance_one_token_increments_and_rebuilds_the_identity():
    seq = _entry(decoded_length=4, current_context_length=104)
    seq.advance_one_token()
    assert seq.decoded_length == 5
    assert seq.current_context_length == 100 + 5
    seq.advance_one_token()
    assert seq.decoded_length == 6
    assert seq.current_context_length == 100 + 6
    # Not a prompt or resource write.
    assert seq.prompt_length == 100
    assert seq.original_prompt_length == 100
    assert seq.gpu_pages_allocated == 0


def test_advance_one_token_anchors_on_the_original_prompt_after_reentry():
    # After an eviction cycle prompt_length holds the re-entry length; the
    # advance rebuilds the identity from original_prompt_length, exactly as
    # every decode-step site computed it.
    seq = _entry(decoded_length=30, current_context_length=130)
    seq.begin_eviction(120)
    seq.advance_one_token()
    assert seq.decoded_length == 31
    assert seq.current_context_length == 100 + 31
    assert seq.prompt_length == 120


# --------------------------------------------------------------------------- #
#  repair_context_identity                                                     #
# --------------------------------------------------------------------------- #

def test_repair_context_identity_rebuilds_and_returns_the_repaired_value():
    seq = _entry(decoded_length=7, current_context_length=0)  # stale mirror
    repaired = seq.repair_context_identity()
    assert repaired == 100 + 7
    assert seq.current_context_length == 100 + 7
    # Not a counter or prompt write.
    assert seq.decoded_length == 7
    assert seq.prompt_length == 100
    assert seq.original_prompt_length == 100


def test_repair_context_identity_is_a_no_op_on_a_consistent_row():
    seq = _entry(decoded_length=7, current_context_length=107)
    assert seq.repair_context_identity() == 107
    assert seq.current_context_length == 107


def test_repair_context_identity_anchors_on_the_original_prompt():
    # prompt_length holds the re-entry length after an eviction; the repair
    # uses original_prompt_length, never prompt_length.
    seq = _entry(decoded_length=30, current_context_length=130)
    seq.begin_eviction(120)
    seq.current_context_length = 0  # corrupt the mirror
    assert seq.repair_context_identity() == 100 + 30
    assert seq.prompt_length == 120
