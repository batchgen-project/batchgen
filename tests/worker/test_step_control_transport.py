"""Fixed-width consensus rejects mixed executor capabilities before execution."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.contracts.decode_step import (
    STEP_BOUNDARY_ACTIONS, StepActionFlags as Flags, StepControlCommit, StepControlVote,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.step_control_transport import LocalSingleRankStepControlTransport, _ConsensusTransport
from batchgen.worker.step_scheduler import StepScheduler


@pytest.mark.parametrize("groups", [((0, 1),), ((0,), (1,))])
@pytest.mark.parametrize("spec_rank", [0, 1])
@pytest.mark.parametrize("depth", [0, 3])
def test_transport_rejects_mixed_executors_and_latches_failure(groups, spec_rank, depth):
    transport = _ConsensusTransport(world_size=2, tp_group_ranks=groups)
    votes = [StepControlVote(1), StepControlVote(1)]
    votes[spec_rank] = StepControlVote(1, Flags.SPECULATIVE_DECODE, proposed_draft_k=depth)
    handle = transport._begin(votes[0])
    with pytest.raises(ValueError, match="heterogeneous speculative executor state across ranks"):
        transport._assemble(handle, [v.to_words() for v in votes], 1, 0)
    assert handle.commit is None
    with pytest.raises(RuntimeError, match="control transport failed"):
        transport._begin(StepControlVote(2))


@pytest.mark.parametrize("speculative,depths", [(False, (0, 0)), (True, (3, 0)), (True, (3, 9))])
def test_homogeneous_executor_votes_keep_minimum_depth_without_boundary(speculative, depths):
    transport = _ConsensusTransport(world_size=2, tp_group_ranks=((0,), (1,)))
    flags = Flags.SPECULATIVE_DECODE if speculative else Flags.NONE
    votes = [StepControlVote(1, flags, local_active_count=rows, proposed_draft_k=k)
             for rows, k in zip((1, 0), depths)]
    handle = transport._begin(votes[0])
    commit = transport._assemble(handle, [v.to_words() for v in votes], 1, 0)
    assert commit.agreed_draft_k == min(depths)
    assert commit.action_flags == flags
    assert not commit.action_flags & STEP_BOUNDARY_ACTIONS


@pytest.mark.parametrize("depth", [None, 0, 3])
def test_scheduler_votes_capability_even_for_empty_rank_and_zero_depth(depth):
    applied = Mock()
    executor = None if depth is None else SimpleNamespace(
        propose_next_draft_k=Mock(return_value=depth), apply_agreed_draft_k=applied)
    scheduler = StepScheduler(transport=LocalSingleRankStepControlTransport(),
                              async_dma=DecodeRoundAsyncChannel(), page_size=64, executor=executor)
    scheduler.bind([], model_context_length=128)
    vote = scheduler.vote(1, Flags.NONE)
    assert vote.proposed_draft_k == (depth or 0)
    assert bool(vote.action_flags & Flags.SPECULATIVE_DECODE) == (depth is not None)
    scheduler.apply(scheduler.poll_commit())
    if depth is None:
        applied.assert_not_called()
    else:
        executor.propose_next_draft_k.assert_called_once_with(1)
        applied.assert_called_once_with(depth)


@pytest.mark.parametrize("speculative", [False, True])
def test_apply_rejects_capability_mismatch_before_mutating_controller(speculative):
    executor = SimpleNamespace(propose_next_draft_k=Mock(), apply_agreed_draft_k=Mock()) if speculative else None
    scheduler = StepScheduler(transport=LocalSingleRankStepControlTransport(),
                              async_dma=DecodeRoundAsyncChannel(), page_size=64, executor=executor)
    scheduler.controller = SimpleNamespace(apply_commit=Mock())
    flags = Flags.NONE if speculative else Flags.SPECULATIVE_DECODE
    with pytest.raises(ValueError, match="speculative executor capability does not match committed step"):
        scheduler.apply(SimpleNamespace(commit=StepControlCommit(1, flags)))
    scheduler.controller.apply_commit.assert_not_called()
    if executor is not None:
        executor.apply_agreed_draft_k.assert_not_called()
