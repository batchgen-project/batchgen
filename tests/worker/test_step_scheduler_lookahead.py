"""CPU simulations of exact votes, spare-capacity grants and later reclamation."""

from dataclasses import replace
from random import Random

import pytest

from batchgen.contracts.decode_step import StepActionFlags
from batchgen.sequence import SequenceBatch, SequenceStatus
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.boundary import BoundaryHandler
from batchgen.worker.step_control_transport import (
    LocalSingleRankStepControlTransport,
)
from batchgen.worker.step_scheduler import StepScheduler
from tests.worker.test_stage4_exact_page_admission import request, sequence


def _row(ctx=64, mapped=1, *, budget=4096, group=0, tail=0, size=64, **overrides):
    seq = sequence(ctx=ctx, budget=budget, mapped=mapped, page_size=size)
    seq.record_gpu_lookahead(tail)
    return dict(
        completed=False, assigned_rank=0, decode_dp_group=group, decoded_length=0,
        needs_host_growth=False, current_context_length=ctx, kv_token_budget=budget,
        gpu_pages_allocated=mapped, exclusive_gpu_pages=mapped,
        additional_pages_needed=seq.get_additional_gpu_pages_needed(),
        reclaimable_gpu_pages=seq.get_reclaimable_gpu_pages(
            max_step_tokens=1, crossing_reserve_pages=0,
        ),
    ) | overrides


def _load(ctx=64, *, budget=4096, group=0):
    seq = sequence(ctx=ctx, budget=budget, mapped=0)
    return dict(
        current_context_length=ctx, kv_token_budget=budget, assigned_rank=0,
        pages_needed=seq.get_gpu_pages_for_initial_load(), decode_dp_group=group,
        decoded_length=0,
    )


def test_staggered_rows_only_vote_when_the_next_write_needs_a_page():
    rows = [sequence(i, ctx=64+i, mapped=1 if i == 0 else 2) for i in range(64)]
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(),
        async_dma=DecodeRoundAsyncChannel(), page_size=64,
    )
    scheduler.bind(rows, model_context_length=4096)
    assert scheduler.flags(sequences=rows) == StepActionFlags.ANY_GPU_SHORTFALL
    states = {s.uuid: _row(s.current_context_length, s.gpu_pages_allocated) for s in rows}
    plan = BoundaryHandler.compute_decisions(request(states, free=513))
    assert plan.seqs_needing_extension == [rows[0].uuid]
    assert list(plan.extension_pages.values()) == [5] + [4] * 63
    for s in rows:
        s.grant_gpu_pages(s.gpu_pages_allocated + plan.extension_pages[s.uuid], initial=False)
    scheduler.bind(rows, model_context_length=4096)
    for _ in range(257):
        assert scheduler.flags(sequences=rows) == StepActionFlags.NONE
        for s in rows:
            s.advance_tokens(1)
    assert rows[-1].current_context_length == 6 * 64
    assert scheduler.flags(sequences=rows) == StepActionFlags.ANY_GPU_SHORTFALL


@pytest.mark.parametrize("free,horizon", [(5, 0), (9, 0), (10, 1), (16, 2), (22, 3), (40, 4)])
def test_extensions_and_loads_share_one_horizon_after_mandatory_and_draft(free, horizon):
    states = {"crossing": _row(), "staggered": _row(ctx=63)}
    plan = BoundaryHandler.compute_decisions(
        request(states, free=free, candidates={"load": _load()}, draft=2)
    )
    assert plan.new_load_uuids == ["load"]
    assert plan.load_pages == {"load": 2 + horizon}
    assert plan.extension_pages == {
        "crossing": 1 + horizon, **({"staggered": horizon} if horizon else {}),
    }
    assert not plan.onhold_uuids
    assert free - sum(plan.extension_pages.values()) - plan.load_pages["load"] - 2 >= (free - 5) // 2


def test_budget_caps_and_existing_runway_release_space_for_other_rows():
    states = {
        "one-left": _row(budget=65),
        "partial-tail": _row(ctx=63, budget=129),
        "already-mapped": _row(mapped=6, tail=4),
        "full": _row(),
        "done": _row(completed=True),
    }
    # Two mandatory extensions, one mandatory load, one completion credit.
    plan = BoundaryHandler.compute_decisions(
        request(states, free=16, candidates={"new": _load(ctx=63, budget=65)})
    )
    assert plan.extension_pages == {"one-left": 1, "partial-tail": 2, "full": 5}
    assert plan.load_pages == {"new": 2}
    assert plan.completed_uuids == ["done"]
    assert plan.trim_pages == {}


def test_tp_uses_tightest_replica_independently_per_group():
    states = {"first": _row(group=0), "other": _row(group=1)}
    req = request(states, candidates={"new": _load(group=1)})
    plan = BoundaryHandler.compute_decisions(replace(
        req, per_rank_free=(20, 4, 18, 48), per_rank_total=(64,) * 4,
        world_size=4, attn_tp_size=2,
    ))
    assert plan.extension_pages == {"first": 3, "other": 5}
    assert plan.load_pages == {"new": 6}


def test_lookahead_uses_next_write_and_runtime_page_size_not_speculative_width():
    states = {"row": _row(ctx=31, mapped=2, size=16, additional_pages_needed=2)}
    req = replace(request(states, free=100), page_size=16)
    assert BoundaryHandler.compute_decisions(req).extension_pages == {"row": 4}


def test_unused_tail_yields_to_later_mandatory_demand_without_holding_or_deferring():
    states = {"donor": _row(ctx=63, mapped=5, tail=4), "crossing": _row()}
    plan = BoundaryHandler.compute_decisions(request(states, candidates={"new": _load()}))
    assert not plan.onhold_uuids
    assert plan.trim_pages == {"donor": 3}
    assert plan.extension_pages == {"crossing": 1}
    assert plan.load_pages == {"new": 2}
    assert states["donor"]["gpu_pages_allocated"] == 5


def test_load_vote_counts_unused_tails_after_a_shared_prefix_release():
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(),
        async_dma=DecodeRoundAsyncChannel(), page_size=64,
    )
    pool = SequenceBatch()
    active = sequence(0, ctx=63, mapped=2)
    active.status = SequenceStatus.IN_DECODE
    active.record_gpu_lookahead(1)
    waiting = sequence(1, ctx=320, mapped=0)
    waiting.status = SequenceStatus.PREFILLED
    pool.add_sequence(active)
    pool.add_sequence(waiting)
    owned = {active.uuid: 0, waiting.uuid: 1}
    scheduler.bind([active], model_context_length=4096)
    assert scheduler.admission_ready(pool, owned, 5)
    assert scheduler.flags(sequences=[active]) == StepActionFlags.NONE
    active.advance_tokens(1)
    scheduler.bind([active], model_context_length=4096)
    assert not scheduler.admission_ready(pool, owned, 5)
    assert scheduler.admission_ready(pool, owned, 6)


def test_held_rows_do_not_double_credit_private_tails():
    states = {"donor": _row(ctx=63, mapped=2, tail=1), "a": _row(), "b": _row()}
    plan = BoundaryHandler.compute_decisions(request(states, candidates={"load": _load(ctx=1)}))
    assert plan.onhold_uuids == ["donor"]
    assert plan.trim_pages == plan.load_pages == {}
    assert plan.extension_pages == {"a": 1, "b": 1}


def test_initial_load_alone_and_malformed_budget():
    plan = BoundaryHandler.compute_decisions(request({}, free=10, candidates={"new": _load()}))
    assert plan.load_pages == {"new": 6}
    assert plan.extension_pages == {}
    with pytest.raises(ValueError, match="exceeds its token budget"):
        BoundaryHandler.compute_decisions(request({"bad": _row(budget=65, mapped=3)}, free=10))
    row = _row()
    del row["kv_token_budget"]
    with pytest.raises(KeyError, match="kv_token_budget"):
        BoundaryHandler.compute_decisions(request({"bad": row}, free=10))


def test_lookahead_preserves_exact_hold_and_load_choices_under_pressure():
    """Compare the same pool with spare tails mapped or returned to the allocator."""
    rng = Random(19)
    for _ in range(256):
        rows, exact = {}, {}
        free = rng.randrange(4)
        exact_free = free
        for i in range(8):
            pages = rng.randint(2, 6)
            tail = rng.randint(0, 4) if i < 2 else 0
            ctx = 64 * pages - int(tail > 0)
            private = rng.randint(1, pages)
            done = rng.random() < 0.1
            rows[str(i)] = _row(ctx, pages + tail, tail=tail,
                                exclusive_gpu_pages=private + tail, completed=done)
            exact[str(i)] = _row(ctx, pages, exclusive_gpu_pages=private, completed=done)
            exact_free += tail
        loads = {f"new-{i}": _load(ctx=rng.randrange(256)) for i in range(3)}
        draft = rng.randrange(3)
        plan = BoundaryHandler.compute_decisions(request(rows, free=free, candidates=loads, draft=draft))
        baseline = BoundaryHandler.compute_decisions(
            request(exact, free=exact_free, candidates=loads, draft=draft)
        )
        assert plan.onhold_uuids == baseline.onhold_uuids
        assert plan.new_load_uuids == baseline.new_load_uuids
        assert plan.decode_uuids_final == baseline.decode_uuids_final
        released = sum(rows[u]["exclusive_gpu_pages"] for u in plan.completed_uuids + plan.onhold_uuids)
        charged = sum(plan.extension_pages.values()) + sum(plan.load_pages.values())
        assert charged + draft * len(plan.load_pages) <= free + released + sum(plan.trim_pages.values())


def test_reclaim_excludes_accepted_writes_and_speculative_reserve():
    seq = sequence(ctx=63, mapped=5)
    seq.record_gpu_lookahead(4)
    opts = dict(max_step_tokens=4, crossing_reserve_pages=1)
    assert seq.get_reclaimable_gpu_pages(**opts) == 3
    seq.advance_tokens(64)
    assert seq.get_reclaimable_gpu_pages(**opts) == 2
    seq.release_gpu_pages()
    assert seq.gpu_lookahead_pages == 0


def test_planning_skips_retained_prefix_stats_without_growth():
    stats = (dict(node_id=0, num_total_pages=9, num_free_pages=1, num_reclaimable_pages=object()),)
    req = replace(request({"row": _row()}, free=1), per_node_host_stats=stats)
    plan = BoundaryHandler.compute_decisions(req)
    assert not plan.host_growth_uuids and plan.host_planned_free_pages is None
    assert plan.extension_pages == {"row": 1}


def test_width6_high_concurrency_admission_ready_respects_lookahead_headroom():
    # 16 active width-6 rows (16 * 6 = 96 >= 64) require 2 * 16 = 32 spare pages
    # before admission_ready votes ANY_LOAD_LAUNCH_CANDIDATE.
    rows = [sequence(i, ctx=64 + i, mapped=3, page_size=64) for i in range(16)]
    for s in rows:
        s.status = SequenceStatus.IN_DECODE
    waiting = sequence(100, ctx=128, mapped=0, page_size=64)
    waiting.status = SequenceStatus.ON_HOLD
    pool = SequenceBatch()
    for s in (*rows, waiting):
        pool.add_sequence(s)
    owned = {s.uuid: s.global_idx for s in (*rows, waiting)}
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(),
        async_dma=DecodeRoundAsyncChannel(),
        page_size=64,
        max_step_tokens=6,
    )
    scheduler.bind(rows, model_context_length=4096)
    min_pages = waiting.get_gpu_pages_for_initial_load(max_step_tokens=6)
    assert not scheduler.admission_ready(pool, owned, min_pages + 31)
    assert scheduler.admission_ready(pool, owned, min_pages + 32)
    # After granting 1 coalesced page, >= 10 width-6 steps run with zero boundary flags.
    for s in rows:
        s.grant_gpu_pages(s.gpu_pages_allocated + 1, initial=False)
    scheduler.bind(rows, model_context_length=4096)
    for _ in range(10):
        assert scheduler.flags(sequences=rows, admission=scheduler.admission_ready(pool, owned, min_pages + 10)) == StepActionFlags.NONE
        for s in rows:
            s.advance_tokens(6)
