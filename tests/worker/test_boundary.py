"""Unit tests for `batchgen.worker.boundary.BoundaryHandler`.

Pure CPU tests over the rank-0 page-boundary decision with fabricated
snapshot inputs — no server, no NCCL, no global_batch. Topology: 8
GPUs/node (ranks 0-7 = node 0, 8-15 = node 1).

The deeper host-KV growth/eviction integration (which composes the
pre-existing pure helper `plan_host_kv_growth_evictions`) is exercised
end-to-end on real boundaries by the compare-mode gate (every decode
boundary runs both legacy and native and asserts the BoundaryDecisions
are equal). These unit tests pin the deterministically-predictable
phases: completion split, GPU extension/on-hold, loading, scheduler error.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from batchgen.worker.boundary import (
    BoundaryDecisionRequest,
    BoundaryHandler,
    BoundarySeqMeta,
)
from batchgen.worker.decode import reduce_decode_capacity_snapshot

_PACKAGE = Path(__file__).parents[2] / "batchgen"


def _module_function_node(relative_path: str, name: str) -> ast.FunctionDef:
    """The named module-level function, parsed from the real source file."""
    tree = ast.parse((_PACKAGE / relative_path).read_text())
    (node,) = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return node


def _kv_engine_method_node(name: str) -> ast.FunctionDef:
    """The named ``KVCapacityEngine`` method, parsed from the real source."""
    tree = ast.parse((_PACKAGE / "worker" / "kv_capacity_engine.py").read_text())
    (owner,) = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "KVCapacityEngine"
    ]
    (node,) = [
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return node


_GPN = 8


def _state(
    *, assigned_rank, completed=False, decoded_length=10,
    additional_pages_needed=0, gpu_pages_allocated=4, host_pages_allocated=2,
    needs_host_growth=False, host_growth_pages=0,
    current_context_length=100, host_token_capacity=4096, decode_dp_group=None,
    kda_record_pages=0,
):
    return {
        "completed": completed,
        "active": not completed,
        "assigned_rank": assigned_rank,
        "decoded_length": decoded_length,
        "additional_pages_needed": additional_pages_needed,
        "gpu_pages_allocated": gpu_pages_allocated,
        "exclusive_gpu_pages": gpu_pages_allocated,  # prefix-free fixture
        "host_pages_allocated": host_pages_allocated,
        "host_owned_pages": host_pages_allocated,  # prefix-free row
        "kda_record_pages": kda_record_pages,
        "needs_host_growth": needs_host_growth,
        "host_growth_pages": host_growth_pages,
        "current_context_length": current_context_length,
        "kv_token_budget": max(current_context_length + 1, 4096),
        "host_token_capacity": host_token_capacity,
        "decode_dp_group": decode_dp_group,
    }


def _meta(gidx, *, priority=0, ctx=100, cap=4096, host_pages=2):
    return BoundarySeqMeta(
        global_idx=gidx, priority=priority,
        current_context_length=ctx, host_token_capacity=cap,
        host_pages_allocated=host_pages,
    )


def _req(
    *, decode_uuids, global_seq_state, per_rank_free, world_size,
    global_candidate_info=None, per_node_host_stats=None, seq_meta=None,
    chunk_size=64, enable_host_kv_eviction=False,
    attn_tp_size=1, per_rank_total=None, max_rank_bsz=0,
    per_rank_free_state_slots=(),
):
    if seq_meta is None:
        seq_meta = {u: _meta(i) for i, u in enumerate(decode_uuids)}
    return BoundaryDecisionRequest(
        decode_uuids=tuple(decode_uuids),
        global_seq_state=global_seq_state,
        global_candidate_info={
            uuid: {"current_context_length": (row["pages_needed"] - 1) * 64,
                   "kv_token_budget": 4096, **row}
            for uuid, row in (global_candidate_info or {}).items()
        },
        per_rank_free=tuple(per_rank_free),
        per_rank_total=(tuple(per_rank_total) if per_rank_total is not None else ()),
        chunk_size=chunk_size,
        per_node_host_stats=tuple(per_node_host_stats) if per_node_host_stats else None,
        seq_meta=seq_meta,
        world_size=world_size,
        num_gpus_per_node=_GPN,
        enable_host_kv_eviction=enable_host_kv_eviction,
        attn_tp_size=attn_tp_size,
        max_rank_bsz=max_rank_bsz,
        per_rank_free_state_slots=tuple(per_rank_free_state_slots),
    )


def test_completion_split():
    state = {
        "a": _state(assigned_rank=0, completed=True),
        "b": _state(assigned_rank=0, completed=False),
        "c": _state(assigned_rank=1, completed=True),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a", "b", "c"], global_seq_state=state,
             per_rank_free=[100] * 8, world_size=8)
    )
    assert plan.completed_uuids == ["a", "c"]
    assert plan.active_uuids == ["b"]
    assert plan.decode_uuids_final == ["b"]  # no onhold, no eviction
    assert plan.onhold_uuids == []
    assert plan.host_evicted_uuids == []
    assert plan.scheduler_error is None



def test_host_plan_follows_owning_rank_not_assigned_rank():
    """G=8: the group leader's node holds the chain, assigned_rank does not.

    Every row below reports a stale node-0 ``assigned_rank`` while its serve
    group (1) is resident on node 1, so a node mapping keyed on assigned_rank
    charges the growth to node 0's roomy pool and plans nothing on node 1 —
    which then runs dry when the leader actually grows the shared chain.
    """
    state = {
        # 17 pages of growth, owned by group 1's leader (rank 8, node 1).
        "grow": {**_state(assigned_rank=3, decode_dp_group=1,
                          needs_host_growth=True, host_growth_pages=17),
                 "owning_rank": 8},
        "victim": {**_state(assigned_rank=4, decode_dp_group=1,
                            decoded_length=5, host_pages_allocated=40),
                   "owning_rank": 8},
        "keeper": {**_state(assigned_rank=5, decode_dp_group=1,
                            decoded_length=500, host_pages_allocated=40),
                   "owning_rank": 8},
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["grow", "victim", "keeper"],
            global_seq_state=state,
            per_rank_free=[100] * 16,
            world_size=16,
            attn_tp_size=8,
            enable_host_kv_eviction=True,
            per_node_host_stats=[
                {"node_id": 0, "num_total_pages": 1000, "num_free_pages": 900},
                {"node_id": 1, "num_total_pages": 455, "num_free_pages": 5},
            ],
        )
    )

    # Node 1 is the only planned node: 5 free + the victim's 40 released pages
    # cover the 17 pages of growth exactly. Node 0 is charged nothing.
    assert plan.host_planned_free_pages == {1: 45}
    assert plan.host_evicted_uuids == ["victim"]
    assert plan.host_growth_uuids == ["grow"]
    assert plan.growth_feasible is True
    assert plan.scheduler_error is None


def test_g1_owning_rank_matches_assigned_rank_and_changes_nothing():
    """At G==1 the worker stamps owning_rank = the single reporting rank."""
    base = {
        "done": _state(assigned_rank=0, completed=True, host_pages_allocated=99),
        "grow": _state(assigned_rank=2, needs_host_growth=True, host_growth_pages=17),
    }
    stamped = {
        uuid: {**state, "owning_rank": state["assigned_rank"]}
        for uuid, state in base.items()
    }
    stats = [{"node_id": 0, "num_total_pages": 455, "num_free_pages": 15}]
    plans = [
        BoundaryHandler.compute_decisions(
            _req(decode_uuids=["done", "grow"], global_seq_state=seq_state,
                 per_rank_free=[100] * 8, world_size=8,
                 per_node_host_stats=stats)
        )
        for seq_state in (base, stamped)
    ]
    assert plans[0] == plans[1]
    assert plans[0].host_planned_free_pages == {0: 114}


def test_no_stats_no_growth_is_clean():
    state = {"a": _state(assigned_rank=0), "b": _state(assigned_rank=1)}
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a", "b"], global_seq_state=state,
             per_rank_free=[100] * 8, world_size=8)
    )
    assert plan.active_uuids == ["a", "b"]
    assert plan.host_growth_uuids == []
    assert plan.growth_feasible is False  # no growth needed
    assert plan.scheduler_error is None


def test_growth_requested_without_stats_sets_scheduler_error():
    state = {
        "a": _state(assigned_rank=0, needs_host_growth=True, host_growth_pages=5),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a"], global_seq_state=state,
             per_rank_free=[100] * 8, world_size=8, per_node_host_stats=None)
    )
    # growth requested with no stats → a scheduler error is raised. (The
    # "stats are missing" error fires first, then the downstream "remaining
    # growth but no host KV plan" check overwrites it — last writer wins,
    # exactly as in the legacy control flow.)
    assert plan.scheduler_error is not None
    assert "HOST_KV_GROWTH_PLAN" in plan.scheduler_error
    assert plan.growth_feasible is False


def test_gpu_extension_all_fit_no_onhold():
    state = {
        "a": _state(assigned_rank=0, additional_pages_needed=3),
        "b": _state(assigned_rank=1, additional_pages_needed=2),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a", "b"], global_seq_state=state,
             per_rank_free=[10] * 8, world_size=8)
    )
    assert set(plan.seqs_needing_extension) == {"a", "b"}
    assert plan.onhold_uuids == []
    assert set(plan.decode_uuids_final) == {"a", "b"}


def test_boundary_rejects_divergent_total_page_capacity():
    state = {"a": _state(assigned_rank=0)}
    with pytest.raises(ValueError, match="total page count diverged"):
        BoundaryHandler.compute_decisions(
            _req(
                decode_uuids=["a"],
                global_seq_state=state,
                per_rank_free=[10] * 8,
                per_rank_total=[100, 99] + [100] * 6,
                world_size=8,
            )
        )


def test_capacity_snapshot_uses_one_rank_tp_extension_shortfall():
    snapshot = reduce_decode_capacity_snapshot(
        (100,) * 8,
        (7,) + (100,) * 7,
        world_size=8,
        attn_tp_size=8,
    )
    # A replicated sequence must fit on the tightest rank, even when all
    # peers report ample free pages.
    assert snapshot.free_pages == (7,)
    state = {
        "a": _state(
            assigned_rank=3, decode_dp_group=0,
            additional_pages_needed=8,
        ),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["a"],
            global_seq_state=state,
            per_rank_free=[7] + [100] * 7,
            per_rank_total=[100] * 8,
            world_size=8,
            attn_tp_size=8,
        )
    )
    assert plan.onhold_uuids == ["a"]


def test_tp_new_load_rejects_one_rank_group_shortfall():
    candidates = {
        "new": {
            "decoded_length": 20,
            "pages_needed": 8,
            "assigned_rank": 3,
            "decode_dp_group": 0,
        },
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=[],
            global_seq_state={},
            global_candidate_info=candidates,
            per_rank_free=[7] + [100] * 7,
            per_rank_total=[100] * 8,
            world_size=8,
            attn_tp_size=8,
            seq_meta={"new": _meta(0)},
        )
    )
    assert plan.new_load_uuids == []


def test_boundary_capacity_validation_precedes_rank0_broadcast():
    package = Path(__file__).parents[2] / "batchgen"
    source = (package / "worker" / "decode_engine.py").read_text()
    (dispatch,) = [
        node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == "dispatch_page_boundary"
    ]
    boundary_source = ast.get_source_segment(source, dispatch)
    uuid_guard = boundary_source.index("verify_decode_set_agreement(")
    empty_return = boundary_source.index("if not decode_uuids:")
    # The gather and the rank-0 decision live in BoundaryPlanner.plan.
    planner_source = (package / "worker" / "admission" / "boundary_planner.py").read_text()
    snapshot_check = planner_source.index(
        "reduce_decode_capacity_snapshot(\n            tuple(per_rank_total)"
    )
    rank0_planner = planner_source.index(
        "if ctx.facts.rank == 0:\n            try:\n"
        "                decisions = _compute_decisions("
    )
    assert uuid_guard < empty_return
    assert snapshot_check < rank0_planner


def test_page_boundary_guards_token_readback_before_any_other_statement():
    """The boundary reads every row's stop state, so a deferred decode step's
    sampled tokens must be drained before anything else runs."""
    dispatch = _module_function_node("worker/decode_engine.py", "dispatch_page_boundary")
    body = dispatch.body[1:] if ast.get_docstring(dispatch) is not None else dispatch.body
    assert (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Call)
        and ast.unparse(body[0].value.func) == "require_decode_tokens_read"
    ), "dispatch_page_boundary must call the readback guard in its first executable statement"

    # The decode round hands the guard over as the dispatch keyword and never
    # calls it itself: the dispatched body owns the ordering.
    wrapper = _module_function_node("worker/decode_engine.py", "run_decoupled_gpu_decode")
    guard_calls = [
        node for node in ast.walk(wrapper)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "require_decode_tokens_read"
    ]
    (dispatch_call,) = [
        node for node in ast.walk(wrapper)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "deps.boundary_executor.page_boundary_fast"
    ]
    bound_values = [
        kw.value for kw in dispatch_call.keywords
        if kw.arg == "require_decode_tokens_read"
    ]
    (guard,) = bound_values
    assert isinstance(guard, ast.Lambda)
    assert guard_calls == [guard.body]
    assert ast.unparse(guard) == "lambda where: require_decode_tokens_read(deps, where)"


def test_boundary_new_load_respects_existing_decode_row_cap():
    state = {"a": _state(assigned_rank=0)}
    candidates = {
        "new": {"decoded_length": 20, "pages_needed": 1, "assigned_rank": 0}
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["a"],
            global_seq_state=state,
            global_candidate_info=candidates,
            per_rank_free=[100] * 8,
            world_size=8,
            max_rank_bsz=1,
        )
    )
    assert plan.new_load_uuids == []


def test_gpu_onhold_when_rank_free_insufficient():
    # rank 0 needs 8 pages total but only 5 free → must shed
    state = {
        "a": _state(assigned_rank=0, additional_pages_needed=8,
                    gpu_pages_allocated=4, decoded_length=5),
        "b": _state(assigned_rank=0, additional_pages_needed=0,
                    gpu_pages_allocated=4, decoded_length=50),
    }
    free = [5] + [100] * 7
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a", "b"], global_seq_state=state,
             per_rank_free=free, world_size=8)
    )
    # something on rank 0 must be put on hold to free pages
    assert len(plan.onhold_uuids) >= 1
    # on-hold sequences are excluded from the final decode set
    for u in plan.onhold_uuids:
        assert u not in plan.decode_uuids_final


def test_onhold_priority_then_decoded_length_order():
    # both on rank 0; need to shed exactly one. Lower priority shed first;
    # within equal priority, smaller decoded_length shed first.
    state = {
        "lo_short": _state(assigned_rank=0, additional_pages_needed=8,
                           gpu_pages_allocated=10, decoded_length=5),
        "lo_long": _state(assigned_rank=0, additional_pages_needed=0,
                          gpu_pages_allocated=10, decoded_length=99),
    }
    seq_meta = {"lo_short": _meta(0, priority=0), "lo_long": _meta(1, priority=0)}
    free = [2] + [100] * 7  # rank0 has 2 free, needs 8 → shed ~1 seq (10 pages)
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["lo_short", "lo_long"], global_seq_state=state,
             per_rank_free=free, world_size=8, seq_meta=seq_meta)
    )
    # equal priority → smaller decoded_length ("lo_short") shed first
    assert plan.onhold_uuids[0] == "lo_short"


def test_loading_selection_from_candidates():
    state = {"a": _state(assigned_rank=0)}
    candidates = {
        "x": {"decoded_length": 50, "pages_needed": 3, "assigned_rank": 1},
        "y": {"decoded_length": 90, "pages_needed": 3, "assigned_rank": 1},
    }
    seq_meta = {"a": _meta(0), "x": _meta(10), "y": _meta(11)}
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["a"], global_seq_state=state, per_rank_free=[100] * 8,
             world_size=8, global_candidate_info=candidates, seq_meta=seq_meta)
    )
    # LONGEST_FIRST → both fit on rank 1; "y" (decoded 90) ordered before "x"
    assert set(plan.new_load_uuids) == {"x", "y"}
    assert plan.new_load_uuids[0] == "y"


def test_loading_excludes_completed_and_onhold():
    state = {
        "done": _state(assigned_rank=1, completed=True),
        "a": _state(assigned_rank=0),
    }
    # candidate "done" is completed → must be excluded from loading
    candidates = {
        "done": {"decoded_length": 50, "pages_needed": 2, "assigned_rank": 1},
        "fresh": {"decoded_length": 60, "pages_needed": 2, "assigned_rank": 1},
    }
    seq_meta = {"done": _meta(0), "a": _meta(1), "fresh": _meta(2)}
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["done", "a"], global_seq_state=state,
             per_rank_free=[100] * 8, world_size=8,
             global_candidate_info=candidates, seq_meta=seq_meta)
    )
    assert "done" not in plan.new_load_uuids
    assert "fresh" in plan.new_load_uuids


def test_tp_loading_uses_group_capacity_and_not_assigned_rank():
    state = {
        "active": _state(assigned_rank=1, decode_dp_group=0),
    }
    candidates = {
        # Both candidates are in group 0.  A rank-based planner would admit
        # both because their stale assigned_rank values differ; TP8 must
        # charge them to the same replicated GPU-capacity bucket.
        "x": {
            "decoded_length": 50, "pages_needed": 60,
            "assigned_rank": 1, "decode_dp_group": 0,
        },
        "y": {
            "decoded_length": 40, "pages_needed": 60,
            "assigned_rank": 6, "decode_dp_group": 0,
        },
        "z": {
            "decoded_length": 30, "pages_needed": 60,
            "assigned_rank": 8, "decode_dp_group": 1,
        },
    }
    seq_meta = {u: _meta(i) for i, u in enumerate(["active", "x", "y", "z"])}
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["active"],
            global_seq_state=state,
            per_rank_free=[100] * 16,
            world_size=16,
            global_candidate_info=candidates,
            seq_meta=seq_meta,
            attn_tp_size=8,
        )
    )
    assert plan.new_load_uuids == ["x", "z"]


def test_loading_fills_only_rows_left_under_decode_padding_cap():
    # Regression: loads were limited only by free GPU pages, so a large pool
    # grew per-rank decode batches to ~306 against MoE buffers padded for 128
    # and every rank hung in the next decode step.
    state = {
        "r1a": _state(assigned_rank=1), "r1b": _state(assigned_rank=1),
        "r2a": _state(assigned_rank=2), "r2b": _state(assigned_rank=2),
        "r2c": _state(assigned_rank=2),
    }
    candidates = {
        f"c{rank}{i}": {"decoded_length": 100 - i, "pages_needed": 1, "assigned_rank": rank}
        for rank, n in ((1, 3), (2, 2), (3, 1)) for i in range(n)
    }
    seq_meta = {u: _meta(i) for i, u in enumerate([*state, *candidates])}
    kwargs = dict(decode_uuids=list(state), global_seq_state=state, per_rank_free=[100] * 8,
                  world_size=8, global_candidate_info=candidates, seq_meta=seq_meta)
    capped = BoundaryHandler.compute_decisions(_req(**kwargs, max_rank_bsz=3))
    assert capped.new_load_uuids == ["c10", "c30"]
    uncapped = BoundaryHandler.compute_decisions(_req(**kwargs))
    assert sorted(uncapped.new_load_uuids) == sorted(candidates)


def test_loading_cap_counts_rows_after_completion_and_onhold():
    # Rank 1 starts at the cap (3 rows); one completes and one goes on hold
    # (no GPU pages for its extension), so exactly two slots open this boundary.
    state = {
        "done": _state(assigned_rank=1, completed=True),
        "held": _state(assigned_rank=1, additional_pages_needed=10),
        "keep": _state(assigned_rank=1),
    }
    candidates = {
        f"c{i}": {"decoded_length": 100 - i, "pages_needed": 1, "assigned_rank": 1}
        for i in range(4)
    }
    seq_meta = {u: _meta(i) for i, u in enumerate([*state, *candidates])}
    per_rank_free = [100] * 8
    per_rank_free[1] = 4  # Completion credit still cannot cover the 10-page debt.
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=list(state), global_seq_state=state, per_rank_free=per_rank_free,
             world_size=8, global_candidate_info=candidates, seq_meta=seq_meta, max_rank_bsz=3)
    )
    assert plan.completed_uuids == ["done"]
    assert plan.onhold_uuids == ["held"]
    assert plan.new_load_uuids == ["c0", "c1"]


def test_tp_loading_cap_counts_decode_groups():
    state = {"active": _state(assigned_rank=3, decode_dp_group=0)}
    candidates = {
        "x": {"decoded_length": 50, "pages_needed": 1, "assigned_rank": 1, "decode_dp_group": 0},
        "z": {"decoded_length": 30, "pages_needed": 1, "assigned_rank": 8, "decode_dp_group": 1},
        "w": {"decoded_length": 20, "pages_needed": 1, "assigned_rank": 9, "decode_dp_group": 1},
    }
    seq_meta = {u: _meta(i) for i, u in enumerate(["active", "x", "z", "w"])}
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=["active"], global_seq_state=state, per_rank_free=[100] * 16,
             world_size=16, global_candidate_info=candidates, seq_meta=seq_meta,
             attn_tp_size=8, max_rank_bsz=1)
    )
    assert plan.new_load_uuids == ["z"]


def test_decode_padding_cap_reaches_the_boundary_request():
    """Wiring guard: the boundary is not unit-instantiable, so check the source.

    The cap travels phase_runtime.decode_padding_bsz -> page_boundary_fast's
    plan_boundary -> BoundaryPlanner.plan -> the frozen request.
    """
    dispatch = ast.unparse(_module_function_node(
        "worker/admission/boundary_executor.py", "page_boundary_fast"
    ))
    assert "getattr(phase_runtime, 'decode_padding_bsz', 0) or 0" in dispatch
    builder = ast.unparse(_kv_engine_method_node("_make_boundary_decision_request"))
    assert "max_rank_bsz=max_rank_bsz" in builder


def test_tp_extension_uses_tightest_rank_in_group():
    state = {
        "a": _state(
            assigned_rank=3, decode_dp_group=0,
            additional_pages_needed=8,
        ),
    }
    # Group 0's rank 0 has only five free pages, so the replicated extension
    # cannot be admitted even though the other seven ranks have capacity.
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["a"],
            global_seq_state=state,
            per_rank_free=[5] + [100] * 7 + [100] * 8,
            world_size=16,
            attn_tp_size=8,
        )
    )
    assert plan.onhold_uuids == ["a"]
    assert plan.decode_uuids_final == []


def test_tp_host_growth_uses_group_owner_node_not_assigned_rank():
    """Host-KV planning must charge the node that owns the shared chain.

    ``assigned_rank`` is deliberately placed on node 1 while the TP-8 group
    is group 0.  The group leader (rank 0) owns node 0's host region, so a
    growth request must use node 0's free pages.  Charging node 1 would
    incorrectly reject the growth (and could evict rows from the wrong pool).
    """
    state = {
        "a": _state(
            assigned_rank=9,
            decode_dp_group=0,
            needs_host_growth=True,
            host_growth_pages=2,
        ),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["a"],
            global_seq_state=state,
            per_rank_free=[100] * 16,
            per_rank_total=[100] * 16,
            world_size=16,
            attn_tp_size=8,
            per_node_host_stats=[
                {"node_id": 0, "num_free_pages": 20, "num_total_pages": 100},
                {"node_id": 1, "num_free_pages": 0, "num_total_pages": 100},
            ],
        )
    )
    assert plan.growth_feasible is True
    assert plan.host_growth_uuids == ["a"]
    assert plan.scheduler_error is None


def test_request_and_meta_are_frozen():
    req = _req(decode_uuids=["a"], global_seq_state={"a": _state(assigned_rank=0)},
               per_rank_free=[1] * 8, world_size=8)
    with pytest.raises((AttributeError, Exception)):
        req.world_size = 16  # type: ignore[misc]
    m = _meta(0)
    with pytest.raises((AttributeError, Exception)):
        m.global_idx = 9  # type: ignore[misc]


def test_empty_decode_uuids():
    plan = BoundaryHandler.compute_decisions(
        _req(decode_uuids=[], global_seq_state={}, per_rank_free=[100] * 8, world_size=8)
    )
    assert plan.completed_uuids == []
    assert plan.active_uuids == []
    assert plan.decode_uuids_final == []
    assert plan.new_load_uuids == []
    assert plan.scheduler_error is None


def test_select_for_loading_checks_slots_before_pages_and_counts_admitted_only():
    from batchgen.worker.engine.continuous_batching import (
        select_sequences_for_loading,
    )

    candidates = {
        "big": {"decoded_length": 90, "pages_needed": 50, "assigned_rank": 0},
        "a": {"decoded_length": 80, "pages_needed": 1, "assigned_rank": 0},
        "b": {"decoded_length": 70, "pages_needed": 1, "assigned_rank": 0},
        "c": {"decoded_length": 60, "pages_needed": 1, "assigned_rank": 1},
    }
    # "big" does not fit rank 0's pages, so it must not use up rank 0's slot.
    loads, _ = select_sequences_for_loading(
        candidates, per_rank_free_pages=[10, 10], exclude_uuids=set(),
        per_group_seq_slots=[1, 0],
    )
    assert loads == ["a"]


# --------------------------------------------------------------------------
# No-thrash growth wiring: reclaimable supply, exact cover, cost-aware victims
# --------------------------------------------------------------------------


def _growth_req(state, *, free, total=10_000, reclaimable=None, seq_meta=None):
    stats = {"node_id": 0, "num_total_pages": total, "num_free_pages": free}
    if reclaimable is not None:
        stats["num_reclaimable_pages"] = reclaimable
    return _req(
        decode_uuids=list(state), global_seq_state=state,
        per_rank_free=[100] * 8, world_size=8, enable_host_kv_eviction=True,
        per_node_host_stats=[stats], seq_meta=seq_meta,
    )


def test_one_page_growth_debt_with_one_free_page_evicts_nothing():
    # The deleted margin required 1 + int(10000 * 0.05) = 501 free pages.
    state = {"grow": _state(assigned_rank=0, needs_host_growth=True,
                            host_growth_pages=1)}
    state.update({f"b{i}": _state(assigned_rank=0, host_pages_allocated=8)
                  for i in range(70)})
    plan = BoundaryHandler.compute_decisions(_growth_req(state, free=1))
    assert plan.host_evicted_uuids == []
    assert plan.host_growth_uuids == ["grow"]
    assert plan.growth_feasible is True
    assert plan.scheduler_error is None


def test_reclaimable_prefix_pages_are_growth_supply():
    state = {"grow": _state(assigned_rank=0, needs_host_growth=True,
                            host_growth_pages=40)}
    state.update({f"b{i}": _state(assigned_rank=0, host_pages_allocated=8)
                  for i in range(30)})
    plan = BoundaryHandler.compute_decisions(
        _growth_req(state, free=0, reclaimable=40)
    )
    assert plan.host_evicted_uuids == []
    assert plan.host_growth_uuids == ["grow"]
    assert plan.growth_feasible is True
    # The planned free count is what the growth phase reaches after it
    # reclaims the retained pages.
    assert plan.host_planned_free_pages == {0: 40}
    short = BoundaryHandler.compute_decisions(
        _growth_req(state, free=0, reclaimable=39)
    )
    assert len(short.host_evicted_uuids) == 1


def test_one_page_debt_on_full_pool_evicts_one_row_not_a_wave():
    state = {"grow": _state(assigned_rank=0, needs_host_growth=True,
                            host_growth_pages=1, host_pages_allocated=8)}
    state.update({f"b{i:02d}": _state(assigned_rank=0, host_pages_allocated=8)
                  for i in range(70)})
    # Equal contexts: the grower closes 8 + 1 pages per token-cost unit and
    # beats every bystander's 8, so it retires its own debt.
    plan = BoundaryHandler.compute_decisions(_growth_req(state, free=0))
    assert plan.host_evicted_uuids == ["grow"]
    assert plan.host_growth_uuids == []
    assert plan.scheduler_error is None


def test_boundary_victims_are_cost_aware_on_seq_meta_context():
    # Same owned pages, different recompute cost: the short-context row is
    # the cheaper victim regardless of decoded_length or global order.
    state = {
        "grow": _state(assigned_rank=0, needs_host_growth=True,
                       host_growth_pages=6, host_pages_allocated=1),
        "long": _state(assigned_rank=0, host_pages_allocated=8, decoded_length=1),
        "short": _state(assigned_rank=0, host_pages_allocated=8, decoded_length=900),
    }
    seq_meta = {
        "grow": _meta(0, ctx=50_000),
        "long": _meta(1, ctx=40_000),
        "short": _meta(2, ctx=2_000),
    }
    plan = BoundaryHandler.compute_decisions(
        _growth_req(state, free=0, seq_meta=seq_meta)
    )
    assert plan.host_evicted_uuids == ["short"]
    assert plan.host_growth_uuids == ["grow"]


def test_boundary_wires_kda_record_pages_into_the_eviction_benefit():
    # 表 B: two bystanders identical except for kda_record_pages. The record
    # holder's eviction returns owned + record pages of the ONE combined
    # host budget, so it is the better victim (16/ctx beats 8/ctx) although
    # plain-first ordering (global_idx) would pick the other.
    state = {
        "grow": _state(assigned_rank=0, needs_host_growth=True,
                       host_growth_pages=1, host_pages_allocated=1),
        "plain": _state(assigned_rank=0, host_pages_allocated=8),
        "record": _state(assigned_rank=0, host_pages_allocated=8,
                         kda_record_pages=8),
    }
    seq_meta = {
        "grow": _meta(0, ctx=50_000),
        "plain": _meta(1, ctx=2_000),
        "record": _meta(2, ctx=2_000),
    }
    plan = BoundaryHandler.compute_decisions(
        _growth_req(state, free=0, seq_meta=seq_meta)
    )
    assert plan.host_evicted_uuids == ["record"]
    assert plan.host_growth_uuids == ["grow"]


def test_boundary_candidate_without_kda_record_pages_fails_loud():
    # The field is produced for every gathered row; a candidate without it
    # means the producer was not wired, never "0".
    state = {
        "grow": _state(assigned_rank=0, needs_host_growth=True,
                       host_growth_pages=6),
        "bare": _state(assigned_rank=0, host_pages_allocated=8),
    }
    del state["bare"]["kda_record_pages"]
    with pytest.raises(RuntimeError, match="bare has no kda_record_pages"):
        BoundaryHandler.compute_decisions(_growth_req(state, free=0))


def test_boundary_candidate_without_seq_meta_fails_loud():
    state = {
        "grow": _state(assigned_rank=0, needs_host_growth=True,
                       host_growth_pages=6),
        "ghost": _state(assigned_rank=0, host_pages_allocated=8),
    }
    with pytest.raises(RuntimeError, match="ghost has no boundary seq_meta"):
        BoundaryHandler.compute_decisions(
            _growth_req(state, free=0, seq_meta={"grow": _meta(0)})
        )


def test_growth_phase_reclaims_before_the_fresh_preflight():
    """Wiring guard: the worker's boundary is not unit-instantiable."""
    # The boundary's carry-out is BoundaryExecutor.apply.
    boundary_source = (
        Path(__file__).parents[2]
        / "batchgen" / "worker" / "admission" / "boundary_executor.py"
    ).read_text()
    growth = boundary_source[
        boundary_source.index(
            "if decisions.growth_feasible and decisions.host_growth_uuids:\n"
            "            host_grow_requests"
        ):
    ]
    reclaim = growth.index(
        "if ctx.facts.enable_prefix_cache:\n"
        "                kv._reclaim_host_prefix_pages_for_growth("
    )
    preflight = growth.index("kv._collective_host_kv_growth_capacity_ok(")
    allocate = growth.index("worker_view.grow_pages_for_sequences(")
    assert reclaim < preflight < allocate
    # The planner's stats come from the gather that reports reclaimable pages.
    # The gather is a KVCapacityEngine method; located by AST, not by text.
    gather = ast.unparse(_kv_engine_method_node("_gather_host_kv_stats_by_node"))
    assert "count_releasable_pages(0)" in gather
    assert "'num_reclaimable_pages'" in gather


def test_boundary_load_bounds_new_prefilled_by_onhold_state_holders():
    # Active: 1 IN_DECODE row. Candidates: 2 ON_HOLD rows (1 fits free KV,
    # 1 too big so it remains ON_HOLD holding its state slot) + 3 PREFILLED
    # rows. With max_rank_bsz=4, live holders are 1 IN_DECODE + 2 ON_HOLD = 3,
    # so only 1 new PREFILLED row may load alongside the resumed ON_HOLD row.
    state = {
        "dec-0": _state(assigned_rank=0, gpu_pages_allocated=4),
    }
    candidates = {
        "oh-fit": {
            "pages_needed": 4,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "ON_HOLD",
            "decoded_length": 0,
        },
        "oh-big": {
            "pages_needed": 90,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "ON_HOLD",
            "decoded_length": 0,
        },
        "pf-0": {
            "pages_needed": 4,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "PREFILLED",
            "decoded_length": 0,
        },
        "pf-1": {
            "pages_needed": 4,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "PREFILLED",
            "decoded_length": 0,
        },
    }
    seq_meta = {
        "dec-0": _meta(0),
        "pf-0": _meta(1),
        "pf-1": _meta(2),
        "oh-fit": _meta(100),
        "oh-big": _meta(101),
    }
    plan = BoundaryHandler.compute_decisions(
        _req(
            decode_uuids=["dec-0"],
            global_seq_state=state,
            global_candidate_info=candidates,
            per_rank_free=[50],
            per_rank_total=[100],
            world_size=1,
            seq_meta=seq_meta,
            max_rank_bsz=4,
            per_rank_free_state_slots=[1],
        )
    )
    assert plan.new_load_uuids == ["oh-fit", "pf-0"]


def test_high_crossing_rate_boundary_preserves_coalesced_lookahead_headroom():
    from dataclasses import replace

    # 80 active width-6 sequences on one rank (80 * 6 >= 64) after an eviction
    # frees 200 pages: loading must preserve 2 * 80 = 160 pages so coalesced
    # lookahead grants horizon >= 1 instead of packing down to ~0 and thrashing
    # ON_HOLD on the very next decode step.
    state = {
        f"s{i}": _state(
            assigned_rank=0,
            current_context_length=640,
            gpu_pages_allocated=11,
            additional_pages_needed=0,
        )
        for i in range(80)
    }
    candidates = {
        "oh-180": {
            "pages_needed": 180,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "ON_HOLD",
            "decoded_length": 500,
            "kv_token_budget": 16384,
        },
        "oh-30": {
            "pages_needed": 30,
            "assigned_rank": 0,
            "decode_dp_group": None,
            "status": "ON_HOLD",
            "decoded_length": 400,
        },
    }
    seq_meta = {u: _meta(i) for i, u in enumerate([*state, *candidates])}
    plan = BoundaryHandler.compute_decisions(
        replace(
            _req(
                decode_uuids=list(state),
                global_seq_state=state,
                global_candidate_info=candidates,
                per_rank_free=[200],
                per_rank_total=[8192],
                world_size=1,
                seq_meta=seq_meta,
            ),
            max_step_tokens=6,
            page_size=64,
        )
    )
    # oh-180 does not fit inside 200 - 160 = 40; oh-30 fits and leaves 170 >= 160
    # spare pages, so coalesced lookahead grants +1 page to every active row.
    assert plan.new_load_uuids == ["oh-30"]
    assert all(plan.extension_pages.get(f"s{i}", 0) >= 1 for i in range(80))
