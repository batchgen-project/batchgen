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

    # Pool holds room for 2 queued prompts (2 * 640 = 1280 tokens << 524288 // 4),
    # while the 3rd queued prompt is blocked on host_kv_pages.
    pool = FakeHostPool(total_pages=2 * NEED + 5)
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
            _seq("live-prefilled", 3, PROMPT, status=SequenceStatus.PREFILLED),
        ],
    )
    worker.enable_prefix_cache = False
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
    # pool state MUST admit ["q0", "q1"] (strict deadlock-freedom).
    worker.global_batch.remove_sequence("live-prefilled")
    worker.dist.calls.clear()
    resumed = worker._prepare_prefill_batch()
    assert resumed == ["q0", "q1"]
    assert worker.prefill_state.admission_live is False
