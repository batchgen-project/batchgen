"""CPU-only invariants for the per-step and speculative contract seams."""

from __future__ import annotations

import dataclasses
import itertools
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.contracts.decode_step import (
    STEP_CONTROL_ORDER,
    DecodeStepExecutor,
    DecodeStepOutcome,
    DecodeStepPlan,
    StepControlCommit,
    StepControlVote,
    StepSchedulingPolicy,
    clamped_verify_write_width,
    required_new_logical_pages,
)
from batchgen.contracts.decode_step import (
    StepActionFlags as Flags,
)
from batchgen.contracts.spec_algorithm import (
    SpecAcceptResult,
    SpecAlgorithm,
    SpecCapability,
    SpecDraftPlan,
    SpecSchedulingPolicy,
    SpecVerifyResult,
    UnsupportedSpecModelError,
)


@pytest.mark.parametrize("first", ["decode_step", "spec_algorithm"])
def test_contract_imports_never_load_torch(first):
    code = f"""
import importlib.abc
import sys
class NoRuntimeImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == 'torch' or fullname.startswith(
            ('batchgen.worker', 'batchgen.models', 'batchgen.speculative')
        ):
            raise AssertionError(fullname)
sys.meta_path.insert(0, NoRuntimeImports())
__import__('batchgen.contracts.{first}')
import batchgen.contracts.decode_step
import batchgen.contracts.spec_algorithm
assert 'torch' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_page_accounting_exhaustive_endpoints(page_size):
    # Count occupied page starts independently of the implementation formula.
    for endpoint, mapped in itertools.product(
        range(5 * page_size + 1), range(8)
    ):
        occupied = len(range(0, endpoint, page_size))
        assert required_new_logical_pages(endpoint, mapped, page_size) == max(
            0, occupied - mapped
        )


@pytest.mark.parametrize(
    "page_size,draft_k,depth",
    list(itertools.product([16, 64, 128], [0, 1, 3, 7, 15], [0, 1])),
)
def test_write_endpoint_with_lookahead_and_budget_clamp(
    page_size, draft_k, depth
):
    for ctx in (0, page_size - 1, page_size, page_size + 1, 2 * page_size):
        for remaining in (0, 1, draft_k, draft_k + 1, 3 * page_size):
            budget = ctx + remaining
            upper = ctx + depth * (draft_k + 1)
            endpoint = min(upper + draft_k + 1, budget)
            for mapped in range(5):
                expected = max(0, len(range(0, endpoint, page_size)) - mapped)
                assert (
                    required_new_logical_pages(endpoint, mapped, page_size)
                    == expected
                )
            assert clamped_verify_write_width(draft_k, ctx, budget) == min(
                draft_k + 1, remaining
            )


def test_aligned_context_counterexample_and_multi_page_jump():
    assert required_new_logical_pages(64 + 1, 1, 64) == 1
    assert required_new_logical_pages(16 + 33, 1, 16) == 3


@pytest.mark.parametrize("draft_k", [0, 1, 3, 7, 15])
def test_verify_width_exhaustive_small_budgets(draft_k):
    for ctx, budget in itertools.product(range(65), repeat=2):
        allowed_positions = [
            pos for pos in range(ctx, ctx + draft_k + 1) if pos < budget
        ]
        assert clamped_verify_write_width(draft_k, ctx, budget) == len(
            allowed_positions
        )


@pytest.mark.parametrize(
    "args", [(-1, 0, 64), (1, -1, 64), (1, 0, 0), (1, 0, -1), (1.5, 0, 64)]
)
def test_invalid_page_geometry_fails(args):
    with pytest.raises(ValueError):
        required_new_logical_pages(*args)


@pytest.mark.parametrize("args", [(-1, 0, 0), (0, -1, 0), (0, 0, -1)])
def test_invalid_verify_width_fails(args):
    with pytest.raises(ValueError):
        clamped_verify_write_width(*args)


def _plan(**changes):
    fields = dict(
        step_id=2,
        draft_k=3,
        step_advance_cap=4,
        verify_write_width_cap=4,
        batch_key=(10, 20),
        row_epochs=(1, 2),
        ctx_upper=(64, 128),
        kv_token_budgets=(65, 256),
        host_token_capacities=(68, 132),
    )
    return DecodeStepPlan(**(fields | changes))


def test_plan_bounds_budget_clamp_and_host_runway():
    plan = _plan()
    assert plan.write_right_endpoints == (65, 132)
    assert _plan(clamp_verify_to_budget=False).write_right_endpoints == (
        68,
        132,
    )
    with pytest.raises(ValueError, match="host token capacity"):
        _plan(host_token_capacities=(64, 132))
    with pytest.raises(ValueError, match="host token capacity"):
        _plan(host_token_capacities=(65, 132), clamp_verify_to_budget=False)
    with pytest.raises(dataclasses.FrozenInstanceError):
        plan.step_id = 3


@pytest.mark.parametrize(
    "changes",
    [
        dict(row_epochs=(1,)),
        dict(batch_key=(10, 10)),
        dict(step_id=-1),
        dict(step_advance_cap=5),
        dict(verify_write_width_cap=5),
        dict(ctx_upper=[64, 128]),
    ],
)
def test_invalid_plan_rejected(changes):
    with pytest.raises(ValueError):
        _plan(**changes)


def test_outcomes_distinguish_pending_empty_and_retired_without_touching_handles():
    class DeviceHandle:
        def __bool__(self):
            raise AssertionError("device handle was read")

    plan = _plan()
    pending = DecodeStepOutcome(
        2, plan.batch_key, plan.row_epochs, forward_handle=DeviceHandle()
    )
    pending.validate_for(plan)
    retired = dataclasses.replace(
        pending,
        retired_token_counts=(1, 4),
        completion_flags=(True, False),
        primary_offload_event_tags=("primary:2",),
        auxiliary_offload_event_tags=("auxiliary:2",),
    )
    retired.validate_for(plan)
    empty = DecodeStepOutcome(
        2, (), (), retired_token_counts=(), completion_flags=()
    )
    assert empty.retired_token_counts == ()
    for changed in (
        dict(step_id=3),
        dict(batch_key=(20, 10)),
        dict(row_epochs=(2, 2)),
        dict(retired_token_counts=(1, 5)),
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(retired, **changed).validate_for(plan)
    with pytest.raises(ValueError):
        dataclasses.replace(pending, retired_token_counts=(1, 1))


def test_all_action_bit_combinations_propagate_and_empty_ranks_are_neutral():
    for mask in range(64):
        votes = [
            StepControlVote(9),
            StepControlVote(9, Flags(mask), local_active_count=2),
            StepControlVote(9),
        ]
        commit = StepControlCommit(9, Flags(mask))
        commit.validate_votes(votes, previous_step_id=8)
        assert commit.must_abort == bool(
            mask & Flags.ANY_OFFLOAD_OR_ALLOC_ERROR
        )
        assert StepControlVote.from_words(votes[1].to_words()) == votes[1]
        assert len(votes[1].to_words()) == 9
    # No local rows does not hide a node's interrupt or offload failure.
    votes = [
        StepControlVote(10),
        StepControlVote(10, Flags.ANY_OFFLOAD_OR_ALLOC_ERROR),
    ]
    with pytest.raises(ValueError, match="preserve"):
        StepControlCommit(10).validate_votes(votes, previous_step_id=9)


def test_vote_union_preserves_independent_node_actions():
    flags = (
        Flags.ANY_GPU_SHORTFALL,
        Flags.ANY_HOST_GROWTH_DUE,
        Flags.PHASE_INTERRUPT_REQUESTED,
    )
    votes = [StepControlVote(4, flag) for flag in flags]
    StepControlCommit(4, Flags(22)).validate_votes(votes, previous_step_id=3)


def test_draft_depth_wire_roundtrip_and_exact_minimum():
    votes = [StepControlVote(1, proposed_draft_k=k) for k in (9, 3, 0, 9)]
    for vote in votes:
        assert StepControlVote.from_words(vote.to_words()) == vote
    StepControlCommit(1, agreed_draft_k=0).validate_votes(votes, previous_step_id=0)
    with pytest.raises(ValueError, match="minimum"):
        StepControlCommit(1, agreed_draft_k=3).validate_votes(votes, previous_step_id=0)


@pytest.mark.parametrize("depth", [-1, True, 1.5, 1 << 63])
def test_draft_depth_requires_nonnegative_int64(depth):
    with pytest.raises(ValueError):
        StepControlVote(1, proposed_draft_k=depth)
    with pytest.raises(ValueError):
        StepControlCommit(1, agreed_draft_k=depth)


@pytest.mark.parametrize("previous", [7, 8])
def test_stale_or_repeated_steps_rejected(previous):
    with pytest.raises(ValueError, match="monotonically"):
        StepControlCommit(7).validate_votes(
            [StepControlVote(7)], previous_step_id=previous
        )


def test_commit_rejects_missing_votes_mismatched_steps_and_reordered_collectives():
    with pytest.raises(ValueError, match="requires votes"):
        StepControlCommit(1).validate_votes([], previous_step_id=0)
    with pytest.raises(ValueError, match="committed step"):
        StepControlCommit(2).validate_votes(
            [StepControlVote(1)], previous_step_id=0
        )
    with pytest.raises(ValueError, match="ordering"):
        StepControlCommit(
            1, collective_order=tuple(reversed(STEP_CONTROL_ORDER))
        )
    assert STEP_CONTROL_ORDER == (
        "vote",
        "reclaim_completed",
        "host_growth_and_eviction",
        "gpu_eviction_and_extension",
        "load_integration",
        "load_launch",
        "phase_exit",
    )


@pytest.mark.parametrize(
    "changes",
    [
        dict(step_id=-1),
        dict(action_flags=256),
        dict(admit_count=-1),
        dict(evict_count=-1),
        dict(compact_flag=1),
        dict(admit_count=1),
    ],
)
def test_control_validation(changes):
    for contract in (StepControlVote, StepControlCommit):
        with pytest.raises(ValueError):
            contract(**(dict(step_id=0) | changes))


def test_error_commit_refuses_mutation_and_vote_wire_is_bounded():
    for changes in (
        dict(admit_count=1),
        dict(evict_count=1),
        dict(compact_flag=True),
    ):
        with pytest.raises(ValueError, match="abort"):
            StepControlCommit(1, Flags.ANY_OFFLOAD_OR_ALLOC_ERROR, **changes)
    with pytest.raises(ValueError, match="int64"):
        StepControlVote(1 << 63)
    for words in ((0,) * 8, (0,) * 7 + (2, 0), (0,) * 8 + (-1,)):
        with pytest.raises(ValueError):
            StepControlVote.from_words(words)


@pytest.mark.parametrize(
    "capability",
    [
        SpecCapability(1, True, (41,), uses_target_embedded_weights=True),
        SpecCapability(
            5,
            True,
            (2, 17, 31),
            requires_target_lm_head_ref=True,
            has_draft_kv=True,
            draft_kv_layers=1,
        ),
        SpecCapability(
            15,
            True,
            (1, 8, 19, 27, 43),
            requires_target_embed_ref=True,
            requires_target_lm_head_ref=True,
            has_draft_kv=True,
            draft_kv_layers=5,
        ),
    ],
    ids=["native-mtp", "eagle-3", "dflash"],
)
def test_spec_capabilities_cover_all_algorithms(capability):
    assert capability.requires_hidden_states
    assert capability.requires_rollback_via_cache_seqlens
    assert not capability.supports_linear_attention_state
    assert len(capability.hidden_state_layers) in (1, 3, 5)
    assert capability.has_draft_kv == (capability.draft_kv_layers > 0)
    assert capability.uses_target_embedded_weights == (
        capability.max_draft_k == 1
    )
    assert capability.requires_target_embed_ref == (
        capability.max_draft_k == 15
    )
    assert capability.requires_target_lm_head_ref == (
        capability.max_draft_k > 1
    )
    capability.validate_model("paged-model", has_linear_attention_state=False)
    with pytest.raises(UnsupportedSpecModelError, match="recurrent-model"):
        capability.validate_model(
            "recurrent-model", has_linear_attention_state=True
        )
    with pytest.raises(dataclasses.FrozenInstanceError):
        capability.max_draft_k = 2


@pytest.mark.parametrize(
    "changes",
    [
        dict(max_draft_k=-1),
        dict(hidden_state_layers=(1,)),
        dict(requires_hidden_states=True),
        dict(requires_hidden_states=True, hidden_state_layers=(1, 1)),
        dict(requires_hidden_states=True, hidden_state_layers=(-1,)),
        dict(has_draft_kv=True),
        dict(draft_kv_layers=1),
        dict(draft_kv_layers=-1),
    ],
)
def test_invalid_capabilities_fail(changes):
    with pytest.raises(ValueError):
        SpecCapability(**(dict(max_draft_k=1) | changes))


def test_protocols_require_complete_lifecycle_and_allow_opaque_results():
    methods = (
        "load",
        "on_prefill",
        "propose",
        "accept",
        "on_commit",
        "on_sequences_finished",
        "on_sequences_evicted",
        "on_sequences_resumed",
        "stats",
    )
    plugin = SimpleNamespace(
        name="test",
        capability=SpecCapability(0),
        **{name: lambda *a, **k: None for name in methods},
    )
    assert isinstance(plugin, SpecAlgorithm)
    for name in methods:
        assert callable(getattr(SpecAlgorithm, name))
        incomplete = SimpleNamespace(
            **{key: value for key, value in vars(plugin).items() if key != name}
        )
        assert not isinstance(incomplete, SpecAlgorithm)
    for protocol, names in (
        (
            DecodeStepExecutor,
            (
                "prepare_step",
                "launch_step",
                "harvest_retired_step",
                "gather_compact_state",
            ),
        ),
        (StepSchedulingPolicy, ("decide_next_step", "on_step_retired")),
        (SpecSchedulingPolicy, ("decide_draft_k", "on_step_retired")),
    ):
        assert isinstance(
            SimpleNamespace(**{name: lambda *a: None for name in names}),
            protocol,
        )
    marker = object()
    assert SpecDraftPlan(15, marker).tokens is marker
    assert SpecVerifyResult(marker, {7: marker}).hidden_taps[7] is marker
    assert SpecAcceptResult(marker, marker).counts is marker


@pytest.mark.parametrize("spec_rank", [0, 1])
@pytest.mark.parametrize("depth", [0, 3])
def test_commit_rejects_heterogeneous_executor_capability(spec_rank, depth):
    votes = [StepControlVote(1), StepControlVote(1)]
    votes[spec_rank] = StepControlVote(1, Flags.SPECULATIVE_DECODE, proposed_draft_k=depth)
    with pytest.raises(ValueError, match="heterogeneous speculative executor state across ranks"):
        StepControlCommit(1, Flags.SPECULATIVE_DECODE).validate_votes(votes, previous_step_id=0)


@pytest.mark.parametrize("flags", [Flags.NONE, Flags.SPECULATIVE_DECODE,
                                  Flags.SPECULATIVE_DECODE | Flags.ANY_COMPLETIONS])
def test_executor_capability_preserves_wire_shape_and_is_not_a_boundary(flags):
    from batchgen.contracts.decode_step import STEP_BOUNDARY_ACTIONS, STEP_CONTROL_VOTE_WORDS
    votes = [StepControlVote(1, flags, proposed_draft_k=k) for k in (0, 3)]
    StepControlCommit(1, flags).validate_votes(votes, previous_step_id=0)
    for vote in votes:
        assert STEP_CONTROL_VOTE_WORDS == len(vote.to_words()) == 9
        assert all(0 <= word < 1 << 63 for word in vote.to_words())
        assert StepControlVote.from_words(vote.to_words()) == vote
    assert STEP_BOUNDARY_ACTIONS == 63
    assert not flags & STEP_BOUNDARY_ACTIONS
