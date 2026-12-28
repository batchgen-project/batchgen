"""Fixed-width consensus rejects mixed executor capabilities before execution."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.decode_step import (
    STEP_BOUNDARY_ACTIONS, StepActionFlags as Flags, StepControlCommit, StepControlVote,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.step_control_transport import (
    LocalSingleRankStepControlTransport, SideStreamNcclStepControlTransport, _ConsensusTransport,
)
from batchgen.worker.step_scheduler import StepScheduler


@pytest.fixture
def nccl_transport(monkeypatch):
    group = object()
    stream = SimpleNamespace(synchronize=Mock(side_effect=AssertionError("host stream wait")))
    event = SimpleNamespace(record=Mock(), query=Mock(return_value=False), synchronize=Mock())
    work = SimpleNamespace(
        is_completed=Mock(return_value=False), wait=Mock(return_value=True),
        block_current_stream=Mock(),
        is_success=Mock(side_effect=NotImplementedError("WorkNCCL::isSuccess() is deprecated")),
        exception=Mock(side_effect=TypeError(
            "Unable to convert function return value to a Python type! ... -> std::exception_ptr")),
    )

    def gather(output, source, **kwargs):
        assert kwargs == dict(group=group, async_op=True)
        assert source.dtype == output.dtype == torch.int64
        assert source.shape == (9,) and output.shape == (18,)
        output.view(2, 9).copy_(source.expand(2, 9))
        return work

    dist = SimpleNamespace(
        get_backend=Mock(return_value="nccl"), get_world_size=Mock(return_value=2),
        all_gather_into_tensor=Mock(side_effect=gather),
    )
    active, allocations = [], []

    @contextmanager
    def stream_context(selected):
        active.append(selected)
        try:
            yield
        finally:
            active.pop()

    def allocate(shape, *, dtype, device, pin_memory=False):
        tensor = torch.empty(shape, dtype=dtype)
        allocations.append((id(tensor), device, pin_memory, tuple(active)))
        return tensor

    transport = SideStreamNcclStepControlTransport(
        world_size=2, dist=dist, process_group=group, side_stream=stream,
        stream_context=stream_context, event_factory=lambda: event, tensor_factory=allocate,
    )
    device_sync = Mock(side_effect=AssertionError("host device wait"))
    monkeypatch.setattr(torch.cuda, "synchronize", device_sync)
    return SimpleNamespace(transport=transport, dist=dist, work=work, event=event,
                           stream=stream, device_sync=device_sync, allocations=allocations)


def test_control_buffer_allocation_stream(nccl_transport):
    case = nccl_transport
    transport = case.transport
    assert case.allocations == [
        (id(transport._send_host), "cpu", True, ()),
        (id(transport._gather_host), "cpu", True, ()),
        (id(transport._send_device), "cuda", False, (case.stream,)),
        (id(transport._gather_device), "cuda", False, (case.stream,)),
    ]


def assert_transport_refuses_retries(case, handle):
    with pytest.raises(RuntimeError, match="control transport failed"):
        case.transport.submit_vote(StepControlVote(2))
    for retry in (case.transport.poll_commit, case.transport.wait_commit):
        with pytest.raises(RuntimeError, match="control transport failed"):
            retry(handle, step_id=1, previous_step_id=0)


@pytest.mark.parametrize("method", ["poll_commit", "wait_commit"])
@pytest.mark.parametrize("ready", [False, True])
def test_work_nccl_29_wait_error_precedes_event_and_latches_failure(nccl_transport, method, ready):
    case = nccl_transport
    handle = case.transport.submit_vote(StepControlVote(1))
    case.event.query.return_value = ready
    case.work.is_completed.return_value = True
    error = RuntimeError("NCCL peer aborted")
    case.work.wait.side_effect = error
    assert case.transport._gather_host.tolist() == [list(handle.vote.to_words())] * 2

    with pytest.raises(RuntimeError, match="^NCCL peer aborted$") as caught:
        getattr(case.transport, method)(handle, step_id=1, previous_step_id=0)
    assert caught.value is error
    assert case.transport._failed is True
    assert case.transport._pending is None
    assert handle.commit is None and handle.votes == ()
    case.event.query.assert_not_called()
    case.event.synchronize.assert_not_called()
    case.work.wait.assert_called_once_with()
    case.work.is_success.assert_not_called()
    case.work.exception.assert_not_called()
    assert_transport_refuses_retries(case, handle)
    assert case.dist.all_gather_into_tensor.call_count == 1


@pytest.mark.parametrize("method", ["poll_commit", "wait_commit"])
def test_nccl_work_error_after_event_query_prevents_commit(nccl_transport, method):
    case = nccl_transport
    handle = case.transport.submit_vote(StepControlVote(1))
    error = RuntimeError("nccl error")
    case.work.wait.side_effect = error

    def ready_with_error():
        case.work.is_completed.return_value = True
        return True

    case.event.query.side_effect = ready_with_error
    with pytest.raises(RuntimeError, match="^nccl error$") as caught:
        getattr(case.transport, method)(handle, step_id=1, previous_step_id=0)
    assert caught.value is error
    assert case.transport._failed is True and case.transport._pending is None
    assert handle.commit is None and handle.votes == ()
    case.event.query.assert_called_once_with()
    case.work.wait.assert_called_once_with()


def test_nccl_wait_rechecks_work_after_synchronize(nccl_transport):
    case = nccl_transport
    handle = case.transport.submit_vote(StepControlVote(1))
    case.work.wait.side_effect = RuntimeError("nccl error")

    def fail_during_synchronize():
        case.work.is_completed.return_value = True
        case.event.query.return_value = True

    case.event.synchronize.side_effect = fail_during_synchronize
    with pytest.raises(RuntimeError, match="^nccl error$"):
        case.transport.wait_commit(handle, step_id=1, previous_step_id=0)
    case.event.synchronize.assert_called_once_with()
    case.event.query.assert_not_called()
    assert case.transport._failed is True and case.transport._pending is None
    assert handle.commit is None


def test_work_nccl_29_poll_verifies_once_on_side_stream(nccl_transport, monkeypatch):
    case = nccl_transport
    trace = []

    @contextmanager
    def stream_context(selected):
        assert selected is case.stream
        trace.append("enter")
        try:
            yield
        finally:
            trace.append("exit")

    handle = case.transport.submit_vote(StepControlVote(1, Flags.PHASE_INTERRUPT_REQUESTED))
    monkeypatch.setattr(case.transport, "_stream_context", stream_context)

    def is_completed():
        trace.append("is_completed")
        return case.work.is_completed.call_count > 1

    case.work.is_completed.side_effect = is_completed
    case.work.wait.side_effect = lambda: trace.append("wait")
    assert case.transport.poll_commit(handle, step_id=1, previous_step_id=0) is None
    case.work.wait.assert_not_called()
    assert case.transport.poll_commit(handle, step_id=1, previous_step_id=0) is None
    case.event.query.return_value = True
    commit = case.transport.poll_commit(handle, step_id=1, previous_step_id=0)
    assert isinstance(commit, StepControlCommit)
    assert commit.step_id == 1 and commit.action_flags == Flags.PHASE_INTERRUPT_REQUESTED
    assert case.transport.poll_commit(handle, step_id=1, previous_step_id=0) is commit
    assert case.transport.wait_commit(handle, step_id=1, previous_step_id=0) is commit
    assert case.transport._failed is False and case.transport._pending is None
    case.work.exception.assert_not_called()
    assert trace == ["enter", "is_completed", "exit", "enter", "is_completed", "wait", "exit"]
    case.work.is_success.assert_not_called()
    case.work.block_current_stream.assert_called_once_with()
    case.work.wait.assert_called_once_with()
    case.event.synchronize.assert_not_called()
    case.stream.synchronize.assert_not_called()
    case.device_sync.assert_not_called()


@pytest.mark.parametrize("operation,message", [
    ("query", "CUDA event query error"),
    ("synchronize", "CUDA event sync error"),
    ("tolist", "host readback error"),
])
def test_nccl_event_and_readback_errors_latch_failure(nccl_transport, operation, message):
    case = nccl_transport
    handle = case.transport.submit_vote(StepControlVote(1))
    case.work.is_completed.return_value = True
    case.event.query.return_value = True
    if operation == "tolist":
        case.transport._gather_host = Mock()
        failing_call = case.transport._gather_host.tolist
    else:
        failing_call = getattr(case.event, operation)
    error = RuntimeError(message)
    failing_call.side_effect = error

    commit = case.transport.wait_commit if operation == "synchronize" else case.transport.poll_commit
    with pytest.raises(RuntimeError) as caught:
        commit(handle, step_id=1, previous_step_id=0)
    assert caught.value is error
    assert case.transport._failed is True and case.transport._pending is None
    assert handle.work_verified is False and handle.commit is None
    assert_transport_refuses_retries(case, handle)
    failing_call.assert_called_once_with()
    case.work.wait.assert_called_once_with()
    case.dist.all_gather_into_tensor.assert_called_once()


@pytest.mark.parametrize("boundary", [False, True], ids=["per_step", "boundary_fence"])
@pytest.mark.parametrize("failure", ["pending_event", "ready_event", "during_event_query"])
def test_scheduler_propagates_nccl_work_error(nccl_transport, boundary, failure):
    case = nccl_transport
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport() if boundary else case.transport,
        boundary_transport=case.transport if boundary else None,
        async_dma=DecodeRoundAsyncChannel(), page_size=64,
    )
    scheduler.bind([], model_context_length=128)
    if boundary:
        scheduler.begin_boundary_fence(1)
        poll = lambda: scheduler.poll_boundary_fence(1)
    else:
        scheduler.vote(1, Flags.NONE)
        poll = scheduler.poll_commit
    handle = case.transport._pending
    error = RuntimeError("nccl error")
    case.work.wait.side_effect = error
    case.work.is_completed.return_value = failure != "during_event_query"
    case.event.query.return_value = failure != "pending_event"
    if failure == "during_event_query":
        def ready_with_error():
            case.work.is_completed.return_value = True
            return True
        case.event.query.side_effect = ready_with_error

    with pytest.raises(RuntimeError, match="^nccl error$") as caught:
        poll()
    assert caught.value is error
    assert case.transport._failed is True and case.transport._pending is None
    assert handle.commit is None and handle.votes == ()
    assert scheduler.controller._resolution is None
    assert scheduler.controller.last_committed_step_id == -1
    assert scheduler._last_boundary == -1
    with pytest.raises(RuntimeError, match="control transport failed"):
        poll()
    case.work.wait.assert_called_once_with()
    case.event.synchronize.assert_not_called()


def test_nccl_submit_requires_work_handle_and_latches_failure(nccl_transport):
    case = nccl_transport
    case.dist.all_gather_into_tensor.side_effect = None
    case.dist.all_gather_into_tensor.return_value = None
    with pytest.raises(RuntimeError, match="^async step control all_gather returned no Work handle$"):
        case.transport.submit_vote(StepControlVote(1))
    assert case.transport._failed is True and case.transport._pending is None
    case.event.record.assert_not_called()
    case.event.query.assert_not_called()
    case.work.block_current_stream.assert_not_called()
    with pytest.raises(RuntimeError, match="control transport failed"):
        case.transport.submit_vote(StepControlVote(2))
    assert case.dist.all_gather_into_tensor.call_count == 1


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


def _gloo_step_transport_rank(rank: int, store_path: str) -> None:
    from datetime import timedelta
    import time
    from batchgen.worker.step_control_transport import create_step_control_transport

    dist = torch.distributed
    store = dist.FileStore(store_path, 2)
    store.set(f"ready/{rank}", "1")
    store.wait([f"ready/{1 - rank}"], timedelta(seconds=15))
    dist.init_process_group(
        "gloo", store=store, rank=rank, world_size=2, timeout=timedelta(seconds=5),
    )
    try:
        transport = create_step_control_transport(
            "gloo", world_size=2, tp_group_ranks=((0, 1),),
        )
        assert transport.stream is None
        vote = StepControlVote(
            1,
            Flags.ANY_COMPLETIONS if rank == 1 else Flags.NONE,
            local_active_count=4,
            tp_checksum=42,
        )
        handle = transport.submit_vote(vote)
        commit = None
        deadline = time.monotonic() + 5.0
        while commit is None:
            assert time.monotonic() < deadline
            commit = transport.poll_commit(handle, step_id=1, previous_step_id=0)
            if commit is None:
                time.sleep(0.001)
        assert commit.step_id == 1
        assert commit.action_flags == Flags.ANY_COMPLETIONS
    finally:
        dist.destroy_process_group()


def test_async_gloo_step_control_transport_real_two_rank(tmp_path):
    torch.multiprocessing.spawn(
        _gloo_step_transport_rank, args=(str(tmp_path / "gloo_step_store"),), nprocs=2,
    )

