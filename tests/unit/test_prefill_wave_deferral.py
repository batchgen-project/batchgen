"""Unit tests for Runtime Feature prefill wave admission fixes.

Covers two first-principles prefill wave admission invariants:
  1. ``_balance_free_grouped_wave`` only treats a shared-prefix segment as an
     atomic family key when it covers a material fraction (>= 25%) of the
     candidate's prompt tokens, and never shrinks a multi-rank free wave from
     ``>= wave_groups`` candidates down to ``< wave_groups`` candidates.
  2. ``PrefillScheduler.select_prefill_wave`` and
     ``PrefillEngine._prepare_prefill_batch`` defer an undersized
     ``host_kv_pages``-capped tail wave (``admitted_prompt_tokens <
     max(1, group_compute_token_budget // 4)``) into decode strictly when
     buffered decode work exists (``has_buffered_decode_work=True``),
     guaranteeing deadlock-freedom while avoiding full weight-streaming waves
     for a handful of tiny residual prompts.
"""

from __future__ import annotations

import logging
import pytest

from batchgen.sequence import SequenceStatus
from batchgen.worker.prefill import (
    PREFILL_CAP_ALL_CANDIDATES_ADMITTED,
    PREFILL_CAP_HOST_KV_PAGES,
    PREFILL_CAP_SEQUENCE_SLOTS,
    PREFILL_CAP_TOKEN_BUDGET,
    PrefillCandidate,
    PrefillProgressGuard,
    PrefillScheduler,
    PrefillSelectionRequest,
)


PAGE_SIZE = 64


def _cand(
    uuid: str,
    *,
    gidx: int,
    prompt_length: int,
    assigned_rank: int = 0,
    page_size: int = PAGE_SIZE,
    shared_prefix_segments: tuple[tuple[int, int], ...] = (),
    prefill_order: int | None = None,
    rank_pinned: bool = False,
    is_evicted: bool = False,
) -> PrefillCandidate:
    return PrefillCandidate(
        uuid=uuid,
        assigned_rank=assigned_rank,
        node_id=0,
        is_evicted=is_evicted,
        global_idx=gidx,
        total_decoded_before_eviction=0,
        prompt_length=prompt_length,
        kv_token_budget=max(prompt_length + 4096, 8192),
        page_size=page_size,
        prefill_order=gidx if prefill_order is None else prefill_order,
        shared_prefix_segments=shared_prefix_segments,
        rank_pinned=rank_pinned,
    )


def _free_req(
    candidates: list[PrefillCandidate],
    *,
    host_free: int = 10_000_000,
    per_rank_slots: tuple[int, ...] = (64,) * 8,
    budget: int | None = 262_500,
    gpus_per_node: int = 8,
    has_buffered_decode_work: bool = False,
) -> PrefillSelectionRequest:
    return PrefillSelectionRequest(
        candidates=tuple(candidates),
        per_node_host_free=(host_free,),
        chunk_size=2048,
        num_nodes=1,
        gpus_per_node=gpus_per_node,
        per_rank_sequence_free=per_rank_slots,
        group_compute_token_budget=budget,
        prefill_attn_group_size=1,
        decode_attn_group_size=gpus_per_node,
        free_rank_placement=True,
        has_buffered_decode_work=has_buffered_decode_work,
    )


# ---------------------------------------------------------------------------
# 1. Bug 10C-1: Incidental tiny shared prefixes & multi-rank anti-starvation
# ---------------------------------------------------------------------------


def test_incidental_tiny_prefix_does_not_starve_distinct_64k_wave():
    """25/32 admitted 64K prompts sharing a 1-page boilerplate header with 1
    unadmitted prompt must NOT be dropped as an incomplete family."""
    boilerplate_key = 9001
    candidates: list[PrefillCandidate] = []
    # First 7 prompts have no shared prefix; next 26 share a 1-page (64-token)
    # boilerplate header (0.1% of 64,148-token prompt). Budget=262,500 * 8 =
    # 2,100,000 admits 32 prompts (7 + 25), leaving the 26th boilerplate member
    # unadmitted at index 32.
    for i in range(40):
        segs = ((boilerplate_key, 1),) if 7 <= i < 33 else ()
        candidates.append(
            _cand(
                f"distinct-{i:03d}",
                gidx=i,
                prompt_length=64_148,
                assigned_rank=i % 8,
                shared_prefix_segments=segs,
            )
        )

    sel = PrefillScheduler.select_prefill_wave(_free_req(candidates))
    assert sel.cap_record.cap == PREFILL_CAP_TOKEN_BUDGET
    # Full 32-sequence wave (4 prompts per DP rank), NOT starved down to 7!
    assert len(sel.admitted_uuids) == 32
    assert sel.cap_record.candidates_admitted == 32


@pytest.mark.parametrize(
    ("shared_pages", "expect_trimmed"),
    [
        (3, False),  # 3 * 64 = 192 / 1024 = 18.75% < 25% -> incidental, keep all
        (4, True),   # 4 * 64 = 256 / 1024 = 25.00% >= 25% -> material, hold back partial
    ],
)
def test_material_prefix_threshold_25pct_boundary(shared_pages, expect_trimmed):
    """Exact 25% prompt-token threshold separates incidental headers from
    genuine shared-prefix families."""
    # 8 complete ungrouped prompts + 4 admitted members of a 5-member prefix
    # family (5th member sits past the 12-slot cap). Because 8 >= wave_groups
    # (8), holding back a material partial family leaves all 8 ranks busy.
    candidates: list[PrefillCandidate] = [
        _cand(f"solo-{i}", gidx=i, prompt_length=1024, assigned_rank=i % 8)
        for i in range(8)
    ] + [
        _cand(
            f"fam-{j}",
            gidx=8 + j,
            prompt_length=1024,
            assigned_rank=j % 8,
            shared_prefix_segments=((555, shared_pages),),
        )
        for j in range(5)
    ]

    sel = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            # max_rank_cap=6 >= 5 so the 5-member family is rank-placeable,
            # while total wave slots = 12 cuts the 5th family member out.
            per_rank_slots=(6, 6, 0, 0, 0, 0, 0, 0),
            budget=1_000_000,
        )
    )
    if expect_trimmed:
        assert list(sel.admitted_uuids) == [f"solo-{i}" for i in range(8)]
    else:
        assert len(sel.admitted_uuids) == 12


def test_complete_units_trimming_never_shrinks_multi_rank_wave_below_wave_groups():
    """Even for a genuine material (>= 25%) shared-prefix family, trimming
    incomplete families must never shrink a >= wave_groups wave down to
    < wave_groups candidates (leaving DP ranks idle)."""
    material_key = 7777
    # 7 complete solo prompts + 25 admitted members of a 26-member material
    # family (50% shared prefix: 500 * 64 = 32,000 / 64,000).
    # Dropping the incomplete family would leave only 7 < 8 candidates!
    candidates: list[PrefillCandidate] = [
        _cand(f"solo-{i}", gidx=i, prompt_length=64_000, assigned_rank=i % 8)
        for i in range(7)
    ] + [
        _cand(
            f"fam-{j:02d}",
            gidx=7 + j,
            prompt_length=64_000,
            assigned_rank=(7 + j) % 8,
            shared_prefix_segments=((material_key, 500),),
        )
        for j in range(26)
    ]

    sel = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            per_rank_slots=(32,) * 8,
            # Limit total wave slots to 32 so 7 solo + 25 fam are admitted and
            # 1 fam member remains unadmitted.
            budget=262_500,
        )
    )
    # Wait: under shared prefix credit, 7*64K + 64K + 25*32K = 1,312K < 2,100K,
    # so use a slot cap of 32 (4 per rank) to cut mid-family cleanly.
    sel_slot = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            per_rank_slots=(4,) * 8,  # 32 wave slots -> 7 solo + 25 fam admitted
            budget=1_000_000,
        )
    )
    assert len(sel.admitted_uuids) == 33  # all admitted under generous budget
    assert len(sel_slot.admitted_uuids) == 32
    assert len(sel_slot.admitted_uuids) >= 8


def test_suite4_grouped_16x32_preserves_complete_families_across_waves():
    """16 families x 32 members = 512 (~99% shared 64K prefix + 1-page root)
    keeps every family 100% intact across 3 waves (256 + 192 + 64)."""
    num_families = 16
    group_size = 32
    shared_pages = 990
    root_pages = 1
    tail_tokens = 640
    prompt_len = (root_pages + shared_pages) * PAGE_SIZE + tail_tokens

    candidates: list[PrefillCandidate] = []
    idx = 0
    for fam in range(num_families):
        for m in range(group_size):
            candidates.append(
                _cand(
                    f"g{fam:02d}-m{m:02d}",
                    gidx=idx,
                    prompt_length=prompt_len,
                    assigned_rank=idx % 8,
                    shared_prefix_segments=(
                        (1, root_pages),
                        (1000 + fam, shared_pages),
                    ),
                )
            )
            idx += 1

    # Per-rank slot cap >= 32 (so 32-member families are rank-placeable), while
    # Host KV capacity cuts mid-family after 8+0.5 families in wave 1 and 6+0.5
    # families in wave 2 -> clean 256 + 192 + 64 waves with zero split families!
    probe = _free_req(candidates, per_rank_slots=(64,) * 8, budget=262_500)
    pages_per_seq = PrefillScheduler.required_host_pages(candidates[0], probe)
    wave_host_caps = [
        (8 * group_size + 16) * pages_per_seq,
        (6 * group_size + 16) * pages_per_seq,
        10_000_000,
    ]
    remaining = list(candidates)
    wave_sizes: list[int] = []
    for host_cap in wave_host_caps:
        if not remaining:
            break
        sel = PrefillScheduler.select_prefill_wave(
            _free_req(
                remaining,
                host_free=host_cap,
                per_rank_slots=(64,) * 8,
                budget=262_500,
            )
        )
        admitted_set = set(sel.admitted_uuids)
        admitted_cands = [c for c in remaining if c.uuid in admitted_set]
        fams = {c.shared_prefix_segments[-1][0] for c in admitted_cands}
        # Every family admitted in the wave must be 100% complete (32 members).
        assert len(admitted_cands) == len(fams) * group_size
        wave_sizes.append(len(admitted_cands))
        remaining = [c for c in remaining if c.uuid not in admitted_set]

    assert remaining == []
    assert wave_sizes == [256, 192, 64]
    assert sum(wave_sizes) == 512


# ---------------------------------------------------------------------------
# 2. Bug 10C-2: Undersized host_kv_pages tail wave deferral
# ---------------------------------------------------------------------------


def test_undersized_host_kv_tail_wave_defers_when_decode_work_buffered():
    """Tiny host_kv_pages residual waves (e.g., 11 prompts / 8,263 tokens or
    3 prompts / 4,973 tokens) defer cleanly when buffered decode work exists."""
    # Construct 11 small prompts totaling 8,263 tokens, followed by a blocked
    # prompt that exceeds remaining Host KV free pages.
    small_lens = [751] * 10 + [753]
    assert sum(small_lens) == 8_263
    candidates = [
        _cand(f"small-{i:02d}", gidx=i, prompt_length=plen, assigned_rank=i % 8)
        for i, plen in enumerate(small_lens)
    ] + [
        _cand("blocked-big", gidx=11, prompt_length=25_000, assigned_rank=0)
    ]

    probe_req = _free_req(candidates, host_free=10_000_000, budget=262_500)
    small_pages = sum(
        PrefillScheduler.required_host_pages(c, probe_req) for c in candidates[:11]
    )
    big_pages = PrefillScheduler.required_host_pages(candidates[11], probe_req)
    # Free pages fit all 11 small prompts plus partial room, but NOT blocked-big.
    host_free = small_pages + big_pages - 1

    deferred = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            host_free=host_free,
            budget=262_500,
            has_buffered_decode_work=True,
        )
    )
    assert deferred.admitted_uuids == ()
    assert deferred.deferred_undersized_host_kv_wave is True
    assert deferred.deferred_admitted_count == 11
    assert deferred.deferred_admitted_prompt_tokens == 8_263
    assert deferred.cap_record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert deferred.cap_record.candidates_offered == 12
    assert deferred.cap_record.candidates_admitted == 0
    assert deferred.cap_record.admitted_prompt_tokens == 0
    assert deferred.cap_record.first_blocked_uuid == "blocked-big"


def test_undersized_host_kv_wave_never_defers_without_buffered_decode_work():
    """Deadlock-freedom guarantee: with has_buffered_decode_work=False, even a
    tiny host_kv_pages tail wave MUST be admitted so forward progress occurs."""
    small_lens = [1657, 1658, 1658]
    assert sum(small_lens) == 4_973
    candidates = [
        _cand(f"small-{i}", gidx=i, prompt_length=plen, assigned_rank=i)
        for i, plen in enumerate(small_lens)
    ] + [
        _cand("blocked-big", gidx=3, prompt_length=25_000, assigned_rank=3)
    ]
    probe_req = _free_req(candidates, host_free=10_000_000, budget=262_500)
    small_pages = sum(
        PrefillScheduler.required_host_pages(c, probe_req) for c in candidates[:3]
    )
    big_pages = PrefillScheduler.required_host_pages(candidates[3], probe_req)
    host_free = small_pages + big_pages - 1

    sel = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            host_free=host_free,
            budget=262_500,
            has_buffered_decode_work=False,
        )
    )
    assert sel.deferred_undersized_host_kv_wave is False
    assert sel.admitted_uuids == ("small-0", "small-1", "small-2")
    assert sel.cap_record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert sel.cap_record.admitted_prompt_tokens == 4_973


@pytest.mark.parametrize(
    ("prompt_tokens", "expect_deferred"),
    [
        (65_624, True),   # 1 token below threshold (262_500 // 4 == 65_625)
        (65_625, False),  # exact threshold -> meaningful wave, do NOT defer
        (80_000, False),  # above threshold -> do NOT defer
    ],
)
def test_host_kv_tail_deferral_exact_token_threshold(
    prompt_tokens, expect_deferred
):
    """Deferral triggers strictly for admitted_prompt_tokens < budget // 4."""
    candidates = [
        _cand("fit", gidx=0, prompt_length=prompt_tokens, assigned_rank=0),
        _cand("blocked", gidx=1, prompt_length=80_000, assigned_rank=1),
    ]
    probe_req = _free_req(candidates, host_free=10_000_000, budget=262_500)
    fit_pages = PrefillScheduler.required_host_pages(candidates[0], probe_req)
    blocked_pages = PrefillScheduler.required_host_pages(candidates[1], probe_req)
    host_free = fit_pages + blocked_pages - 1

    sel = PrefillScheduler.select_prefill_wave(
        _free_req(
            candidates,
            host_free=host_free,
            budget=262_500,
            has_buffered_decode_work=True,
        )
    )
    assert sel.deferred_undersized_host_kv_wave is expect_deferred
    if expect_deferred:
        assert sel.admitted_uuids == ()
    else:
        assert sel.admitted_uuids == ("fit",)


def test_non_host_kv_caps_and_unconfigured_budget_never_defer():
    """all_candidates_admitted, sequence_slots, token_budget, and budget=None
    must never trigger host_kv_pages tail deferral."""
    tiny = [
        _cand(f"t-{i}", gidx=i, prompt_length=500, assigned_rank=i)
        for i in range(3)
    ]

    # 1. all_candidates_admitted (final tail of the entire batch): never defer.
    all_adm = PrefillScheduler.select_prefill_wave(
        _free_req(tiny, budget=262_500, has_buffered_decode_work=True)
    )
    assert all_adm.cap_record.cap == PREFILL_CAP_ALL_CANDIDATES_ADMITTED
    assert all_adm.deferred_undersized_host_kv_wave is False
    assert len(all_adm.admitted_uuids) == 3

    # 2. sequence_slots binding cap: never defer.
    slot_cap = PrefillScheduler.select_prefill_wave(
        _free_req(
            tiny,
            per_rank_slots=(1, 1, 0, 0, 0, 0, 0, 0),
            budget=262_500,
            has_buffered_decode_work=True,
        )
    )
    assert slot_cap.cap_record.cap == PREFILL_CAP_SEQUENCE_SLOTS
    assert slot_cap.deferred_undersized_host_kv_wave is False
    assert len(slot_cap.admitted_uuids) == 2

    # 3. token_budget binding cap (same attention group): never defer.
    same_group_tiny = [
        _cand(f"tg-{i}", gidx=i, prompt_length=500, assigned_rank=0)
        for i in range(3)
    ]
    tok_cap = PrefillScheduler.select_prefill_wave(
        PrefillSelectionRequest(
            candidates=tuple(same_group_tiny),
            per_node_host_free=(10_000_000,),
            chunk_size=2048,
            num_nodes=1,
            gpus_per_node=1,
            group_compute_token_budget=800,
            prefill_attn_group_size=1,
            decode_attn_group_size=1,
            free_rank_placement=False,
            has_buffered_decode_work=True,
        )
    )
    assert tok_cap.cap_record.cap == PREFILL_CAP_TOKEN_BUDGET
    assert tok_cap.deferred_undersized_host_kv_wave is False
    assert tok_cap.admitted_uuids == ("tg-0",)

    # 4. group_compute_token_budget=None with host_kv_pages cap: never defer.
    probe = _free_req(tiny, budget=None)
    p0 = PrefillScheduler.required_host_pages(tiny[0], probe)
    no_budget = PrefillScheduler.select_prefill_wave(
        _free_req(
            tiny,
            host_free=p0,
            budget=None,
            has_buffered_decode_work=True,
        )
    )
    assert no_budget.cap_record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert no_budget.deferred_undersized_host_kv_wave is False
    assert no_budget.admitted_uuids == ("t-0",)


def test_prepare_prefill_batch_defers_undersized_host_kv_wave_and_exits_cleanly(
    caplog,
):
    """End-to-end check through the real PrefillEngine._prepare_prefill_batch:
    defers tiny host_kv_pages tail wave when PREFILLED/IN_DECODE work exists,
    logs clearly, resets PrefillProgressGuard, and admits normally once live
    work drains."""
    from tests.unit.test_prefill_admission_reclaim import (
        FakeHostPool,
        FakePrefixCoordinator,
        FakeWorker,
        NEED,
        PROMPT,
        _seq,
    )

    # Pool can hold 10 prompts total, while live-prefilled occupies 8 prompts
    # worth of Host KV pages, leaving only 2 prompts free (20% residual tail <<
    # half of what the empty pool admits for the 5 queued prompts).
    pool = FakeHostPool(total_pages=10 * NEED + 5)
    held_pages = pool.take(8 * NEED)
    coordinator = FakePrefixCoordinator(pool)
    worker = FakeWorker(
        pool=pool,
        coordinator=coordinator,
        slot_limit=8,
        pool_mode=True,
        sequences=[
            _seq("q0", 0, PROMPT),
            _seq("q1", 1, PROMPT),
            _seq("q2", 2, PROMPT),
            _seq("q3", 3, PROMPT),
            _seq("q4", 4, PROMPT),
            _seq("live-prefilled", 5, PROMPT, status=SequenceStatus.PREFILLED),
        ],
    )
    worker.enable_prefix_cache = False
    worker.global_batch.has_queueing = lambda: bool(
        worker.global_batch.get_sequences_by_status(SequenceStatus.QUEUEING)
    )
    worker.global_batch.has_evicted = lambda: bool(
        worker.global_batch.get_sequences_by_status(SequenceStatus.EVICTED)
    )
    guard = PrefillProgressGuard(limit=3)

    with caplog.at_level(logging.INFO):
        batch = worker._prepare_prefill_batch()

    assert batch == []
    assert worker.prefill_state.admission_live is True
    assert worker.prefill_state.binding_cap_counts == {PREFILL_CAP_HOST_KV_PAGES: 1}
    assert any(
        "[PREFILL] Deferring undersized host_kv_pages tail wave" in r.getMessage()
        for r in caplog.records
    )

    # Guard must stay at streak=0 because live buffered decode work exists.
    guard.observe(
        admitted=len(batch),
        live=worker.prefill_state.admission_live,
        state=worker._prefill_admission_guard_state(),
        describe=worker._describe_last_prefill_admission,
    )
    assert guard.streak == 0

    # Once decode finishes and no buffered decode work remains, the exact same
    # residual pool state MUST still admit ["q0", "q1"] (strict deadlock-freedom).
    worker.global_batch.remove_sequence("live-prefilled")
    worker.dist.calls.clear()
    resumed = worker._prepare_prefill_batch()
    assert resumed == ["q0", "q1"]
    assert worker.prefill_state.admission_live is False
    pool.release_resident_pages(held_pages)


def test_short_prompts_large_chunk_never_defer_at_high_pool_share():
    """Regression for the short-prompt / large-chunk Host-KV livelock.

    When adaptive chunk_size grows to 65,536 tokens (~1,029 Host pages/seq) on
    short ~255-token prompts, even a 100%-empty 266,305-page Host KV pool only
    holds ~258 sequences (~65,790 prompt tokens < budget // 4 = 131,072). A
    wave at 71% free (~184 sequences / ~46,920 prompt tokens) captures >70% of
    the entire pool and MUST NOT defer; a genuine 10% residual sliver on the
    same pool still defers cleanly.
    """
    candidates = [
        PrefillCandidate(
            uuid=f"math-{i:04d}",
            assigned_rank=i % 8,
            node_id=0,
            is_evicted=False,
            global_idx=i,
            total_decoded_before_eviction=0,
            prompt_length=255,
            kv_token_budget=262_144,
            page_size=64,
            prefill_order=i,
        )
        for i in range(320)
    ]
    base = dict(
        candidates=tuple(candidates),
        chunk_size=65_536,
        num_nodes=1,
        gpus_per_node=8,
        group_compute_token_budget=524_288,
        prefill_attn_group_size=1,
        decode_attn_group_size=1,
        free_rank_placement=False,
        has_buffered_decode_work=True,
        per_node_host_total=(266_305,),
    )

    # 71% free (~189,450 pages): admits ~184 seqs (~46,920 tokens >= 65,790 // 2).
    high_free = PrefillScheduler.select_prefill_wave(
        PrefillSelectionRequest(per_node_host_free=(189_450,), **base)
    )
    assert high_free.deferred_undersized_host_kv_wave is False
    assert high_free.cap_record.cap == PREFILL_CAP_HOST_KV_PAGES
    assert len(high_free.admitted_uuids) == 184

    # 10% free (~26,630 pages): admits ~25 seqs (~6,375 tokens < 65,790 // 2).
    tiny_tail = PrefillScheduler.select_prefill_wave(
        PrefillSelectionRequest(per_node_host_free=(26_630,), **base)
    )
    assert tiny_tail.deferred_undersized_host_kv_wave is True
    assert tiny_tail.admitted_uuids == ()
    assert tiny_tail.deferred_admitted_count == 25
    # 259 seqs fit in an empty 266,305-page pool (1,028 pages/seq): 259 * 255 // 2 = 33,022.
    assert tiny_tail.deferred_threshold == 33_022


def test_full_pool_never_defers_when_waiting_cannot_admit_more_tokens():
    """When per_node_host_free == per_node_host_total, waiting for decode to
    free Host KV pages cannot grow the wave, so deferral MUST NOT trigger."""
    candidates = [
        _cand(f"p-{i}", gidx=i, prompt_length=500, assigned_rank=i % 8)
        for i in range(4)
    ]
    probe = _free_req(candidates, host_free=10_000_000, budget=262_500)
    per_seq_pages = PrefillScheduler.required_host_pages(candidates[0], probe)
    total_pages = 2 * per_seq_pages

    sel = PrefillScheduler.select_prefill_wave(
        PrefillSelectionRequest(
            candidates=tuple(candidates),
            per_node_host_free=(total_pages,),
            per_node_host_total=(total_pages,),
            chunk_size=2048,
            num_nodes=1,
            gpus_per_node=8,
            per_rank_sequence_free=(64,) * 8,
            group_compute_token_budget=262_500,
            prefill_attn_group_size=1,
            decode_attn_group_size=8,
            free_rank_placement=True,
            has_buffered_decode_work=True,
        )
    )
    assert sel.deferred_undersized_host_kv_wave is False
    assert sel.admitted_uuids == ("p-0", "p-1")


def test_prefill_deferral_suppresses_decode_watermark_until_host_kv_freed():
    """End-to-end livelock prevention across PrefillEngine and KVCapacityEngine:
    after Prefill defers an undersized wave at free=F, Decode's Host-KV
    watermark trigger MUST stay suppressed while total_free <= F, then fire
    once Decode releases Host KV pages so total_free > F, and clear the floor
    once Prefill admits."""
    from batchgen.worker.kv_capacity_state import KVCapacityState
    from tests.unit.test_prefill_admission_reclaim import (
        FakeHostPool,
        FakePrefixCoordinator,
        FakeWorker,
        NEED,
        PROMPT,
        _seq,
    )

    pool = FakeHostPool(total_pages=20 * NEED)
    held_pages = pool.take(18 * NEED)  # 2 * NEED free (10% of pool)
    coordinator = FakePrefixCoordinator(pool)
    worker = FakeWorker(
        pool=pool,
        coordinator=coordinator,
        slot_limit=16,
        pool_mode=True,
        sequences=[
            _seq(f"q{i}", i, PROMPT) for i in range(6)
        ] + [
            _seq("live-decode", 6, PROMPT, status=SequenceStatus.IN_DECODE),
        ],
    )
    worker.enable_prefix_cache = False
    worker.global_batch.has_queueing = lambda: bool(
        worker.global_batch.get_sequences_by_status(SequenceStatus.QUEUEING)
    )
    worker.global_batch.has_evicted = lambda: bool(
        worker.global_batch.get_sequences_by_status(SequenceStatus.EVICTED)
    )

    kv_state = KVCapacityState()
    worker.prefill_engine._kv_state = kv_state
    worker.kv_engine._kv_state = kv_state

    # 1. Prefill defers the 2-sequence tail wave and arms the deferral floor.
    batch = worker._prepare_prefill_batch()
    assert batch == []
    assert kv_state.watermark_deferral_free_pages == 2 * NEED

    def _util():
        st = pool.get_stats()
        free_pct = int((st.num_free_pages / st.num_total_pages) * 100)
        return {
            "node_id": 0,
            "num_used_pages": st.num_used_pages,
            "num_total_pages": st.num_total_pages,
            "num_free_pages": st.num_free_pages,
            "free_percent": free_pct,
        }

    wm_kwargs = dict(
        rank=0,
        local_rank=0,
        world_size=1,
        enable_decode_preemption=True,
        enable_host_kv_eviction=False,
        host_kv_watermark=5,  # 10% free > 5% watermark would otherwise bounce immediately
        pool=worker.global_batch,
        _get_host_kv_utilization=_util,
        _credit_reclaimable_prefix_pages=lambda s: s,
    )

    # 2. Unchanged free pages (10% > 5% watermark): MUST stay suppressed.
    assert worker.kv_engine._check_host_kv_watermark_trigger(**wm_kwargs) is False

    # 3. Decode grows (fewer free pages): MUST stay suppressed.
    grown = pool.take(1)
    assert worker.kv_engine._check_host_kv_watermark_trigger(**wm_kwargs) is False
    pool.release_resident_pages(grown)

    # 4. Decode completes work and frees pages beyond floor: MUST now trigger.
    released_chunk = held_pages[: 10 * NEED]
    pool.release_resident_pages(released_chunk)
    assert worker.kv_engine._check_host_kv_watermark_trigger(**wm_kwargs) is True

    # 5. Re-entering Prefill admits the full 6-sequence wave and clears floor.
    admitted = worker._prepare_prefill_batch()
    assert len(admitted) == 6
    assert kv_state.watermark_deferral_free_pages is None
