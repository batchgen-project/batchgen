"""Pure CPU prefill selection under exact page admission.

For a 100-token prompt, 128-token host chunk and page size 64, the
reservation is ceil((100 + 128) / 64) = 4 pages.
"""

from __future__ import annotations

import pytest

from batchgen.worker.prefill import (
    PrefillCandidate,
    PrefillScheduler,
    PrefillSelectionRequest,
    compute_prefill_host_reservation,
    host_kv_eviction_enabled,
    prefill_host_reserve_page_deficit,
)

_PAGE = 64
_GPN = 8  # gpus per node


def _cand(
    uuid,
    *,
    rank=0,
    node=None,
    evicted=False,
    gidx=0,
    decoded=0,
    prompt=100,
    budget=100000,
    host_kv_replication_factor=1,
    cached_prefix_pages=0,
    computed_tokens=None,
    shared_prefix_segments=(),
):
    return PrefillCandidate(
        uuid=uuid,
        assigned_rank=rank,
        node_id=rank // _GPN if node is None else node,
        is_evicted=evicted,
        global_idx=gidx,
        total_decoded_before_eviction=decoded,
        prompt_length=prompt,
        kv_token_budget=budget,
        page_size=_PAGE,
        host_kv_replication_factor=host_kv_replication_factor,
        cached_prefix_pages=cached_prefix_pages,
        computed_tokens=computed_tokens,
        shared_prefix_segments=tuple(shared_prefix_segments),
    )


def _req(
    candidates,
    per_node_free,
    *,
    chunk=128,
    gpus_per_node=_GPN,
    per_rank_sequence_free=None,
    per_node_sequence_free=None,
    per_node_host_reclaimable=None,
    wave_budget=None,
    prefill_attn_group_size=1,
):
    return PrefillSelectionRequest(
        candidates=tuple(candidates),
        per_node_host_free=tuple(per_node_free),
        chunk_size=chunk,
        num_nodes=len(per_node_free),
        gpus_per_node=gpus_per_node,
        per_rank_sequence_free=(
            tuple(per_rank_sequence_free)
            if per_rank_sequence_free is not None else None
        ),
        per_node_sequence_free=(
            tuple(per_node_sequence_free)
            if per_node_sequence_free is not None else None
        ),
        per_node_host_reclaimable=(
            tuple(per_node_host_reclaimable)
            if per_node_host_reclaimable is not None else None
        ),
        group_compute_token_budget=wave_budget,
        prefill_attn_group_size=prefill_attn_group_size,
    )


def test_empty_candidates_returns_empty():
    assert PrefillScheduler.select_prefill_batch(_req([], [100])) == []


def test_selection_reservation_formula_is_shared_with_worker_allocator():
    pages, tokens = compute_prefill_host_reservation(
        prompt_length=100,
        kv_token_budget=100000,
        page_size=_PAGE,
        chunk_size=128,
    )
    assert (pages, tokens) == (4, 4 * _PAGE)
    assert PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100)], [pages], chunk=128)
    ) == ["a"]


def test_reservation_formula_caps_at_budget_before_rounding():
    pages, tokens = compute_prefill_host_reservation(
        prompt_length=100,
        kv_token_budget=200,
        page_size=_PAGE,
        chunk_size=128,
    )
    assert (pages, tokens) == (4, 4 * _PAGE)


def test_single_candidate_fits_exactly():
    # prompt 100 → 4 pages; node free 4 → fits
    plan = PrefillScheduler.select_prefill_batch(_req([_cand("a", prompt=100)], [4]))
    assert plan == ["a"]


def test_single_candidate_one_page_short():
    # 4 pages needed, only 3 free → not selected
    plan = PrefillScheduler.select_prefill_batch(_req([_cand("a", prompt=100)], [3]))
    assert plan == []


def test_admission_reclaim_target_uses_exact_scheduler_reservation():
    candidate = _cand("a", prompt=100)
    request = _req([candidate], [3])
    required = PrefillScheduler.required_host_pages(candidate, request)
    assert required == 4
    assert PrefillScheduler.select_prefill_batch(request) == []
    assert PrefillScheduler.select_prefill_batch(
        _req([candidate], [3 + (required - 3)])
    ) == ["a"]


def test_long_cached_prefix_fits_private_pages_without_evicting_its_seed():
    # H200 16K repro: 455 total pages, 245 retained by seed, 210 free.
    # A full admission reservation needs 248 pages, but a 245-page hit
    # needs only 3 private pages. Reclaiming 38 before lookup destroys it.
    cold = _cand("hit", prompt=15719, budget=15847)
    warm = _cand(
        "hit", prompt=15719, budget=15847,
        cached_prefix_pages=245,
    )
    assert PrefillScheduler.required_host_pages(cold, _req([cold], [210])) == 248
    assert PrefillScheduler.select_prefill_batch(_req([cold], [210])) == []
    assert PrefillScheduler.required_host_pages(warm, _req([warm], [210])) == 3
    assert PrefillScheduler.select_prefill_batch(_req([warm], [210])) == ["hit"]


def test_cached_pages_reduce_each_replicated_host_reservation():
    candidate = _cand(
        "tp", prompt=15719, budget=15847,
        host_kv_replication_factor=8, cached_prefix_pages=245,
    )
    request = _req([candidate], [24])
    assert PrefillScheduler.required_host_pages(candidate, request) == 24
    assert PrefillScheduler.select_prefill_batch(request) == ["tp"]


def test_cached_pages_cannot_exceed_initial_reservation():
    candidate = _cand("bad", prompt=100, cached_prefix_pages=35)
    with pytest.raises(ValueError, match="invalid cached_prefix_pages"):
        PrefillScheduler.required_host_pages(candidate, _req([candidate], [100]))


def test_kv_token_budget_caps_capacity():
    # budget 200 → initial_capacity = min(228, 200) = 200 → req_pages = ceil(200/64)=4
    plan = PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100, budget=200)], [4])
    )
    assert plan == ["a"]
    # one page short of the capped requirement
    plan2 = PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100, budget=200)], [3])
    )
    assert plan2 == []


def test_chunk_size_dominates_when_large():
    # chunk 4096 → prompt+chunk = 4196 > gpu_tokens 128 → capacity 4196
    # req_pages = ceil(4196/64) = 66
    plan = PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100)], [66], chunk=4096)
    )
    assert plan == ["a"]
    plan2 = PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100)], [65], chunk=4096)
    )
    assert plan2 == []


def test_evicted_admitted_before_queueing():
    # node free fits exactly one 4-page candidate
    q = _cand("q", evicted=False, gidx=0, prompt=100)
    e = _cand("e", evicted=True, gidx=1, decoded=50, prompt=100)
    plan = PrefillScheduler.select_prefill_batch(_req([q, e], [4]))
    assert plan == ["e"]  # evicted wins the single slot


def test_chunked_host_kv_reentry_selects_evicted_without_cli_switch():
    """Bounded chunking owns eviction; the deprecated switch is irrelevant."""
    assert host_kv_eviction_enabled(8192)
    e = _cand("e", evicted=True, gidx=1, decoded=50, prompt=100)
    assert PrefillScheduler.select_prefill_batch(_req([e], [4])) == ["e"]


def test_evicted_ordered_most_decoded_first():
    e1 = _cand("e1", evicted=True, gidx=0, decoded=10, prompt=100)
    e2 = _cand("e2", evicted=True, gidx=1, decoded=50, prompt=100)
    plan = PrefillScheduler.select_prefill_batch(_req([e1, e2], [4]))
    assert plan == ["e2"]  # 50 > 10 decoded → higher priority


def test_evicted_tiebreak_global_idx():
    e1 = _cand("e1", evicted=True, gidx=5, decoded=50, prompt=100)
    e2 = _cand("e2", evicted=True, gidx=2, decoded=50, prompt=100)
    plan = PrefillScheduler.select_prefill_batch(_req([e1, e2], [4]))
    assert plan == ["e2"]  # equal decoded → lower global_idx


def test_queueing_ordered_by_global_idx():
    q1 = _cand("q1", gidx=5, prompt=100)
    q2 = _cand("q2", gidx=2, prompt=100)
    plan = PrefillScheduler.select_prefill_batch(_req([q1, q2], [4]))
    assert plan == ["q2"]


def test_per_node_capacity_independent():
    # node0 (rank 0) and node1 (rank 8) each have room for one
    c0 = _cand("c0", rank=0, prompt=100)
    c1 = _cand("c1", rank=8, prompt=100)
    plan = PrefillScheduler.select_prefill_batch(_req([c0, c1], [4, 4]))
    assert set(plan) == {"c0", "c1"}


def test_full_node_blocks_only_its_sequences():
    c0 = _cand("c0", rank=0, prompt=100)   # node 0
    c1 = _cand("c1", rank=8, prompt=100)   # node 1, no free pages
    plan = PrefillScheduler.select_prefill_batch(_req([c0, c1], [4, 0]))
    assert plan == ["c0"]


def test_greedy_fill_until_node_exhausted():
    # node free for two 4-page candidates = 8; third is dropped
    cands = [_cand(f"q{i}", gidx=i, prompt=100) for i in range(3)]
    plan = PrefillScheduler.select_prefill_batch(_req(cands, [8]))
    assert plan == ["q0", "q1"]


def test_tp8_host_kv_replication_is_charged_to_node_capacity():
    # Each candidate needs 4 pages per rank.  A TP8 serve group consumes
    # 8 * 4 = 32 pages from the node-level host KV allocator.
    cands = [
        _cand(
            f"q{i}",
            gidx=i,
            prompt=100,
            host_kv_replication_factor=8,
        )
        for i in range(2)
    ]
    assert PrefillScheduler.select_prefill_batch(_req(cands, [31])) == []
    assert PrefillScheduler.select_prefill_batch(_req(cands, [32])) == ["q0"]
    assert PrefillScheduler.select_prefill_batch(_req(cands, [64])) == [
        "q0",
        "q1",
    ]


def test_host_kv_replication_factor_must_be_positive():
    with pytest.raises(ValueError, match="host_kv_replication_factor=0"):
        PrefillScheduler.select_prefill_batch(
            _req(
                [_cand("q0", host_kv_replication_factor=0)],
                [1000],
            )
        )


def test_no_eviction_candidates_pure_queueing_order():
    cands = [_cand(f"q{i}", gidx=2 - i, prompt=100) for i in range(3)]  # gidx 2,1,0
    plan = PrefillScheduler.select_prefill_batch(_req(cands, [200]))
    # all fit (200 >= 3*4=12), order by global_idx ascending
    assert plan == ["q2", "q1", "q0"]  # uuids q2(gidx0), q1(gidx1), q0(gidx2)


def test_persistent_kda_limit_is_per_rank_when_requested():
    cands = [
        _cand("r0-a", rank=0, gidx=0),
        _cand("r0-b", rank=0, gidx=1),
        _cand("r0-c", rank=0, gidx=2),
        _cand("r1-a", rank=1, gidx=3),
    ]
    plan = PrefillScheduler.select_prefill_batch(
        _req(cands, [200], per_rank_sequence_free=[2, 2])
    )
    assert plan == ["r0-a", "r0-b", "r1-a"]


def test_persistent_kda_limit_is_per_node_for_tp8_group():
    cands = [
        _cand("n0-a", rank=0, gidx=0),
        _cand("n0-b", rank=1, gidx=1),
        _cand("n0-c", rank=7, gidx=2),
        _cand("n1-a", rank=8, gidx=3),
    ]
    plan = PrefillScheduler.select_prefill_batch(
        _req(cands, [200, 200], per_node_sequence_free=[2, 2])
    )
    assert plan == ["n0-a", "n0-b", "n1-a"]


def test_tp8_capacity_uses_group_node_not_legacy_assigned_rank():
    # The legacy rank balancer can assign all requests to ranks 0..15 while
    # TP8 decode groups place four requests on each physical node. Admission
    # must follow the latter or a 16-request W2 batch is split unnecessarily.
    cands = [
        _cand(f"q{i}", rank=i, node=i % 4, gidx=i)
        for i in range(16)
    ]
    plan = PrefillScheduler.select_prefill_batch(
        _req(
            cands,
            [1000, 1000, 1000, 1000],
            per_node_sequence_free=[4, 4, 4, 4],
        )
    )
    assert plan == [f"q{i}" for i in range(16)]


def test_asymmetric_node_slot_capacity_is_applied_from_gathered_vector():
    cands = [
        _cand("n0", rank=0, node=0, gidx=0),
        _cand("n1-a", rank=0, node=1, gidx=1),
        _cand("n1-b", rank=0, node=1, gidx=2),
    ]
    plan = PrefillScheduler.select_prefill_batch(
        _req(
            cands,
            [200, 200],
            per_node_sequence_free=[0, 2],
        )
    )
    assert plan == ["n1-a", "n1-b"]


def test_persistent_kda_limits_cannot_have_two_scopes():
    with pytest.raises(ValueError, match="scoped to rank or node"):
        PrefillScheduler.select_prefill_batch(
            _req(
                [_cand("a")],
                [4],
                per_rank_sequence_free=[1],
                per_node_sequence_free=[1],
            )
        )


# --------------------------------------------------------------------------- #
#  Evictable retained prefix pages in the admission budget
# --------------------------------------------------------------------------- #


def test_reclaimable_pages_admit_beyond_physical_free():
    # 4 pages needed, 1 physically free, 3 retained but evictable.
    candidate = _cand("a", prompt=100)
    assert PrefillScheduler.select_prefill_batch(
        _req([candidate], [1])
    ) == []
    assert PrefillScheduler.select_prefill_batch(
        _req([candidate], [1], per_node_host_reclaimable=[3])
    ) == ["a"]


def test_reclaimable_pages_are_still_a_bound_not_a_bypass():
    # One page short of the reservation stays one page short.
    assert PrefillScheduler.select_prefill_batch(
        _req([_cand("a", prompt=100)], [1], per_node_host_reclaimable=[2])
    ) == []


def test_reclaimable_none_reproduces_the_free_only_selection():
    cands = [_cand(f"q{i}", gidx=i) for i in range(3)]
    free_only = PrefillScheduler.select_prefill_batch(_req(cands, [10]))
    assert free_only == ["q0", "q1"]
    assert PrefillScheduler.select_prefill_batch(
        _req(cands, [10], per_node_host_reclaimable=[0])
    ) == free_only


def test_reclaimable_budget_is_charged_per_node():
    cands = [
        _cand("n0", rank=0, node=0, gidx=0),
        _cand("n1", rank=0, node=1, gidx=1),
    ]
    plan = PrefillScheduler.select_prefill_batch(
        _req(cands, [0, 0], per_node_host_reclaimable=[4, 0])
    )
    assert plan == ["n0"]


def test_reclaimable_budget_does_not_lift_sequence_slot_limits():
    cands = [_cand(f"q{i}", gidx=i) for i in range(3)]
    plan = PrefillScheduler.select_prefill_batch(
        _req(
            cands, [0],
            per_node_sequence_free=[1],
            per_node_host_reclaimable=[10 * 4],
        )
    )
    assert plan == ["q0"]


def test_reclaimable_budget_leaves_the_slot_admissible_walk_unbounded():
    # slot_admissible_candidates lifts the host-page bound entirely, so the
    # reclaimable vector must not change what it returns.
    cands = [_cand(f"q{i}", gidx=i) for i in range(3)]
    expected = ["q0", "q1", "q2"]
    assert [
        c.uuid for c in PrefillScheduler.slot_admissible_candidates(
            _req(cands, [0])
        )
    ] == expected
    assert [
        c.uuid for c in PrefillScheduler.slot_admissible_candidates(
            _req(cands, [0], per_node_host_reclaimable=[4])
        )
    ] == expected


def test_reclaimable_pages_do_not_discount_the_reservation():
    # Full-charge stays: the budget grows, the per-candidate demand does not.
    candidate = _cand("a", prompt=100)
    assert PrefillScheduler.required_host_pages(
        candidate, _req([candidate], [1], per_node_host_reclaimable=[3])
    ) == 4


def test_reclaimable_vector_must_have_one_value_per_node():
    with pytest.raises(ValueError, match="one value per node"):
        PrefillScheduler.select_prefill_batch(
            _req([_cand("a")], [4, 4], per_node_host_reclaimable=[0])
        )


def test_reclaimable_values_must_be_non_negative():
    with pytest.raises(ValueError, match="per_node_host_reclaimable values"):
        PrefillScheduler.select_prefill_batch(
            _req([_cand("a")], [4], per_node_host_reclaimable=[-1])
        )


# --------------------------------------------------------------------------- #
#  Reserve-time reclaim deficit
# --------------------------------------------------------------------------- #


def test_reserve_deficit_is_the_gathered_need_above_free():
    assert prefill_host_reserve_page_deficit({0: (40, 10), 1: (0, 5)}, 0) == 30
    # The short node is not this one: nothing to reclaim here.
    assert prefill_host_reserve_page_deficit({0: (40, 10), 1: (0, 5)}, 1) == 0
    assert prefill_host_reserve_page_deficit({0: (10, 40)}, 0) == 0
    assert prefill_host_reserve_page_deficit({0: (0, 0)}, 0) == 0


def test_reserve_deficit_names_a_broken_snapshot():
    with pytest.raises(ValueError, match="no gathered host-KV capacity row"):
        prefill_host_reserve_page_deficit({0: (40, 10)}, 1)
    with pytest.raises(ValueError, match="invalid host-KV capacity row"):
        prefill_host_reserve_page_deficit({0: (40, -1)}, 0)
    with pytest.raises(ValueError, match="invalid host-KV capacity row"):
        prefill_host_reserve_page_deficit({0: (-1, 10)}, 0)


def test_request_and_candidate_are_frozen():
    req = _req([_cand("a")], [4])
    with pytest.raises((AttributeError, Exception)):
        req.chunk_size = 1  # type: ignore[misc]
    c = _cand("a")
    with pytest.raises((AttributeError, Exception)):
        c.uuid = "b"  # type: ignore[misc]


# --------------------------------------------------------------------------- #
#  Clause C7: per-wave binding-cap record
# --------------------------------------------------------------------------- #


from batchgen.worker.prefill import (  # noqa: E402 (grouped with its tests)
    PREFILL_CAP_ALL_CANDIDATES_ADMITTED,
    PREFILL_CAP_HOST_KV_PAGES,
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PREFILL_CAP_SEQUENCE_SLOTS,
    PrefillWaveCapRecord,
)


def test_wave_record_all_candidates_admitted():
    # Two prompt=100 candidates (4 pages each) into 8 free pages: everything
    # offered is taken, which is not a cap and must be named as such.
    wave = PrefillScheduler.select_prefill_wave(
        _req([_cand("a", gidx=0), _cand("b", gidx=1)], [8])
    )
    assert wave.admitted_uuids == ("a", "b")
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_ALL_CANDIDATES_ADMITTED
    assert record.candidates_offered == 2
    assert record.candidates_admitted == 2
    assert record.admitted_prompt_tokens == 200
    assert record.first_blocked_uuid is None


def test_wave_record_scheduling_pool_empty():
    wave = PrefillScheduler.select_prefill_wave(_req([], [100]))
    assert wave.admitted_uuids == ()
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_SCHEDULING_POOL_EMPTY
    assert record.candidates_offered == 0
    assert record.candidates_admitted == 0
    assert record.admitted_prompt_tokens == 0
    assert record.first_blocked_uuid is None


def test_wave_record_host_kv_pages_binding():
    # 6 free pages: "a" takes 4, "b" needs 4 but only 2 remain.
    wave = PrefillScheduler.select_prefill_wave(
        _req([_cand("a", gidx=0), _cand("b", gidx=1)], [6])
    )
    assert wave.admitted_uuids == ("a",)
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert record.candidates_offered == 2
    assert record.candidates_admitted == 1
    assert record.admitted_prompt_tokens == 100
    assert record.first_blocked_uuid == "b"
    assert record.first_blocked_node == 0
    assert record.first_blocked_needed == 4
    assert record.first_blocked_available == 2


def test_wave_record_sequence_slots_per_rank_binding():
    # Pages are plentiful; rank 0 has one slot, so "b" is refused a slot.
    wave = PrefillScheduler.select_prefill_wave(
        _req(
            [_cand("a", gidx=0), _cand("b", gidx=1)],
            [1000],
            per_rank_sequence_free=[1] + [0] * (_GPN - 1),
        )
    )
    assert wave.admitted_uuids == ("a",)
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_SEQUENCE_SLOTS
    assert record.candidates_admitted == 1
    assert record.first_blocked_uuid == "b"
    assert record.first_blocked_node == 0
    assert record.first_blocked_needed == 1
    assert record.first_blocked_available == 0


def test_wave_record_sequence_slots_per_node_binding():
    wave = PrefillScheduler.select_prefill_wave(
        _req(
            [_cand("a", gidx=0), _cand("b", gidx=1)],
            [1000],
            per_node_sequence_free=[1],
        )
    )
    assert wave.admitted_uuids == ("a",)
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_SEQUENCE_SLOTS
    assert record.first_blocked_uuid == "b"
    assert record.first_blocked_available == 0


def test_wave_record_names_the_first_refusal_in_priority_order():
    # Node 0 has no pages, so "a" (highest priority) is refused Host pages;
    # node 1 then runs out of sequence slots for "c". The binding cap is the
    # quantity that stopped the wave from taking the NEXT candidate: "a"'s.
    wave = PrefillScheduler.select_prefill_wave(
        _req(
            [
                _cand("a", gidx=0, node=0),
                _cand("b", gidx=1, node=1, rank=_GPN),
                _cand("c", gidx=2, node=1, rank=_GPN),
            ],
            [0, 1000],
            per_node_sequence_free=[1, 1],
        )
    )
    assert wave.admitted_uuids == ("b",)
    record = wave.cap_record
    assert record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert record.first_blocked_uuid == "a"
    assert record.first_blocked_node == 0
    assert record.first_blocked_needed == 4
    assert record.first_blocked_available == 0


def test_select_prefill_batch_is_the_wave_selection_uuid_list():
    # Behaviour preservation: the legacy entry returns exactly the wave
    # selection's uuids, in order, for a capacity-cut and an all-admitted wave.
    for free in ([40], [8], [0]):
        req = _req([_cand("a", gidx=0), _cand("b", gidx=1)], free)
        assert PrefillScheduler.select_prefill_batch(req) == list(
            PrefillScheduler.select_prefill_wave(req).admitted_uuids
        )


def test_wave_record_describe_names_cap_and_counts():
    record = PrefillWaveCapRecord(
        cap=PREFILL_CAP_HOST_KV_PAGES,
        candidates_offered=5,
        candidates_admitted=2,
        admitted_prompt_tokens=200,
        first_blocked_uuid="abcdef0123456789",
        first_blocked_node=1,
        first_blocked_needed=4,
        first_blocked_available=6,
    )
    text = record.describe()
    assert text == (
        "host_kv_pages (admitted=2/5, admitted_prompt_tokens=200); "
        "first blocked seq abcdef01 on node 1: needed=4, available=6"
    )
    exhausted = PrefillWaveCapRecord(
        cap=PREFILL_CAP_ALL_CANDIDATES_ADMITTED,
        candidates_offered=3,
        candidates_admitted=3,
        admitted_prompt_tokens=300,
    )
    assert exhausted.describe() == (
        "all_candidates_admitted (admitted=3/3, admitted_prompt_tokens=300)"
    )


class _RecorderWorker:
    """Explicit recorder inputs held by its caller."""

    def __init__(self, rank=0):
        self.rank = rank
        self._prefill_wave_ordinal = 0
        self.prefill_binding_cap_counts = {}


def _host_record():
    return PrefillWaveCapRecord(
        cap=PREFILL_CAP_HOST_KV_PAGES,
        candidates_offered=2,
        candidates_admitted=1,
        admitted_prompt_tokens=100,
        first_blocked_uuid="b" * 32,
        first_blocked_node=0,
        first_blocked_needed=4,
        first_blocked_available=6,
    )


def test_binding_cap_recorder_counts_and_logs_one_line(caplog):
    import logging

    from batchgen.worker.prefill import record_prefill_binding_cap

    worker = _RecorderWorker(rank=0)
    wave_ordinal = worker._prefill_wave_ordinal
    with caplog.at_level(logging.INFO):
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=worker.prefill_binding_cap_counts,
            rank=worker.rank,
            record=_host_record(),
        )
    assert wave_ordinal == 1
    assert worker.prefill_binding_cap_counts == {PREFILL_CAP_HOST_KV_PAGES: 1}
    lines = [
        r.getMessage() for r in caplog.records if "binding cap" in r.getMessage()
    ]
    assert len(lines) == 1
    assert lines[0] == (
        "[PREFILL] Wave 1 binding cap: host_kv_pages (admitted=1/2, "
        "admitted_prompt_tokens=100); first blocked seq bbbbbbbb on node 0: "
        "needed=4, available=6"
    )


def test_binding_cap_recorder_accumulates_per_cap_name(caplog):
    import logging

    from batchgen.worker.prefill import record_prefill_binding_cap

    worker = _RecorderWorker(rank=0)
    wave_ordinal = worker._prefill_wave_ordinal
    empty = PrefillWaveCapRecord(
        cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
        candidates_offered=0,
        candidates_admitted=0,
        admitted_prompt_tokens=0,
    )
    with caplog.at_level(logging.INFO):
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=worker.prefill_binding_cap_counts,
            rank=worker.rank,
            record=_host_record(),
        )
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=worker.prefill_binding_cap_counts,
            rank=worker.rank,
            record=_host_record(),
        )
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=worker.prefill_binding_cap_counts,
            rank=worker.rank,
            record=empty,
        )
    assert wave_ordinal == 3
    assert worker.prefill_binding_cap_counts == {
        PREFILL_CAP_HOST_KV_PAGES: 2,
        PREFILL_CAP_SCHEDULING_POOL_EMPTY: 1,
    }
    assert any("Wave 3 binding cap: scheduling_pool_empty" in r.getMessage()
               for r in caplog.records)


def test_binding_cap_recorder_counts_on_every_rank_logs_on_rank0_only(caplog):
    import logging

    from batchgen.worker.prefill import record_prefill_binding_cap

    worker = _RecorderWorker(rank=3)
    wave_ordinal = worker._prefill_wave_ordinal
    with caplog.at_level(logging.INFO):
        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=worker.prefill_binding_cap_counts,
            rank=worker.rank,
            record=_host_record(),
        )
    assert wave_ordinal == 1
    assert worker.prefill_binding_cap_counts == {PREFILL_CAP_HOST_KV_PAGES: 1}
    assert not [
        r for r in caplog.records if "binding cap" in r.getMessage()
    ]


# --------------------------------------------------------------------------- #
#  Clause C7: the wave is formed against the per-DP-worker compute budget
# --------------------------------------------------------------------------- #

_BIG_FREE = 10**9  # Host pages never bind in these tests.


def _wave(cands, **kwargs):
    return PrefillScheduler.select_prefill_wave(
        _req(cands, [_BIG_FREE], **kwargs))


def test_the_budget_ends_the_wave_and_is_the_recorded_cap():
    cands = [_cand(f"s{i}", gidx=i, prompt=300, budget=10**6) for i in range(3)]
    wave = _wave(cands, wave_budget=700)
    assert wave.admitted_uuids == ("s0", "s1")
    record = wave.cap_record
    assert record.cap == "token_budget"
    assert (record.first_blocked_uuid, record.first_blocked_needed,
            record.first_blocked_available) == ("s2", 300, 100)


def test_a_smaller_later_candidate_still_fills_the_budget():
    cands = [
        _cand("a", gidx=0, prompt=400, budget=10**6),
        _cand("b", gidx=1, prompt=400, budget=10**6),
        _cand("c", gidx=2, prompt=100, budget=10**6),
    ]
    wave = _wave(cands, wave_budget=600)
    assert wave.admitted_uuids == ("a", "c")
    assert wave.cap_record.first_blocked_uuid == "b"


def test_a_workers_first_candidate_is_taken_even_above_the_budget():
    cands = [_cand("long", prompt=5000, budget=10**6),
             _cand("next", gidx=1, prompt=10, budget=10**6)]
    wave = _wave(cands, wave_budget=1000)
    assert wave.admitted_uuids == ("long",)
    assert wave.cap_record.cap == "token_budget"


def test_each_attention_group_has_its_own_budget():
    # Group size 1: ranks 0 and 1 are two attention groups.
    cands = [
        _cand("r0a", rank=0, gidx=0, prompt=600, budget=10**6),
        _cand("r1a", rank=1, gidx=1, prompt=600, budget=10**6),
        _cand("r0b", rank=0, gidx=2, prompt=600, budget=10**6),
    ]
    assert _wave(cands, wave_budget=1000).admitted_uuids == ("r0a", "r1a")


def test_ranks_of_one_attention_group_share_one_budget():
    # Group size 8: ranks 0..7 are one prefill attention group.
    cands = [
        _cand("r0", rank=0, gidx=0, prompt=600, budget=10**6),
        _cand("r5", rank=5, gidx=1, prompt=600, budget=10**6),
        _cand("r8", rank=8, node=0, gidx=2, prompt=600, budget=10**6),
    ]
    wave = _wave(cands, wave_budget=1000, prefill_attn_group_size=8)
    assert wave.admitted_uuids == ("r0", "r8")


def test_restored_prefix_tokens_cost_nothing():
    cands = [
        _cand("a", gidx=0, prompt=900, budget=10**6, computed_tokens=100),
        _cand("b", gidx=1, prompt=900, budget=10**6, computed_tokens=100),
    ]
    assert _wave(cands, wave_budget=250).admitted_uuids == ("a", "b")


def test_a_prefix_shared_inside_the_wave_counts_once_per_worker():
    # Two rows read one 10-page (640-token) shared segment: the second adds
    # only its 60-token tail to its worker's budget.
    shared = ((7, 10),)
    cands = [
        _cand("a", gidx=0, prompt=700, budget=10**6, shared_prefix_segments=shared),
        _cand("b", gidx=1, prompt=700, budget=10**6, shared_prefix_segments=shared),
    ]
    assert _wave(cands, wave_budget=760).admitted_uuids == ("a", "b")
    assert _wave(cands, wave_budget=759).admitted_uuids == ("a",)


def test_the_budget_is_checked_before_the_slot_capacities():
    cands = [_cand("a", gidx=0, prompt=600, budget=10**6),
             _cand("b", gidx=1, prompt=600, budget=10**6)]
    wave = PrefillScheduler.select_prefill_wave(_req(
        cands, [_BIG_FREE], wave_budget=1000, per_rank_sequence_free=[1]))
    assert wave.admitted_uuids == ("a",)
    assert wave.cap_record.cap == "token_budget"


def test_no_budget_keeps_the_capacity_only_walk():
    cands = [_cand(f"s{i}", gidx=i, prompt=300, budget=10**6) for i in range(3)]
    wave = _wave(cands)
    assert len(wave.admitted_uuids) == 3
    assert wave.cap_record.cap == "all_candidates_admitted"


@pytest.mark.parametrize("bad", [0, -1])
def test_a_non_positive_budget_is_refused(bad):
    with pytest.raises(ValueError, match="group_compute_token_budget"):
        _wave([_cand("a")], wave_budget=bad)


def test_computed_tokens_outside_the_prompt_are_refused():
    with pytest.raises(ValueError, match="computed_tokens"):
        _wave([_cand("a", prompt=100, computed_tokens=101)], wave_budget=1000)
