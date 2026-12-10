"""CPU checks of speculative boundary ownership and host-only depth choices."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.spec_algorithm import SpecCapability
from batchgen.speculative.serving import ServingSpecPolicy
from batchgen.worker.spec_serving_stepper import BoundaryGatherShutdown, SpecServingControl


def control(**kwargs):
    return SpecServingControl(**(dict(
        world_size=4, process_group=object(), tp_size=2, tp_group=object(),
        bind_counts=lambda counts, host_counts: None,
        begin_forward=Mock(), end_forward=Mock(), max_draft_k=9,
    ) | kwargs))


@pytest.mark.parametrize("entry", ["bind_rows", "_gather", "history_width", "validate_sampling"])
@pytest.mark.parametrize("missing", ["both", "deadline_check", "shutdown_probe"])
def test_serving_gathers_require_both_wait_hooks(monkeypatch, entry, missing):
    ctl = control(require_wait_hooks=True)
    gather = Mock(side_effect=AssertionError("collective before hook validation"))
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    hooks = dict(deadline_check=Mock(), shutdown_probe=Mock(return_value=False))
    if missing == "both":
        hooks.clear()
    else:
        hooks.pop(missing)
    with pytest.raises(ValueError, match="serving speculative boundary gather requires deadline_check and shutdown_probe"):
        getattr(ctl, entry)("greedy" if entry == "validate_sampling" else 2, **hooks)
    gather.assert_not_called()


def test_single_rank_serving_control_needs_no_wait_hooks():
    ctl = control(world_size=1, tp_size=1, require_wait_hooks=True)
    ctl.bind_rows(2)
    assert ctl._gather(2**53 + 17) == [2**53 + 17]
    assert ctl.history_width(7) == 7
    ctl.validate_sampling("greedy")


@pytest.mark.parametrize("hook", ["deadline_check", "shutdown_probe"])
def test_async_boundary_gather_requires_work_handle(monkeypatch, hook):
    ctl = control()
    gather = Mock(return_value=None)
    monkeypatch.setattr(torch.distributed, "all_gather", gather)
    with pytest.raises(RuntimeError, match="^async boundary spec gather returned no Work handle$"):
        ctl._gather(2, **{hook: Mock(return_value=False)})
    assert gather.call_count == 1
    assert gather.call_args.kwargs == dict(group=ctl.process_group, async_op=True)


def test_voted_depth_is_frozen_until_next_commit_including_empty_rank(monkeypatch):
    ctl = control()
    monkeypatch.setattr(ctl, '_gather', lambda value, **kw: [value] * 4)
    ctl.bind_rows(2)
    assert ctl.agreed_depth == 9
    policy = ServingSpecPolicy(ctl, 9)
    capability = SpecCapability(9)
    assert policy.propose_draft_k(0, 2, capability) == 9
    ctl.apply_agreed_draft_k(3)
    policy.policy.acceptance_ema = 0
    monkeypatch.setattr(ctl, '_gather', Mock(side_effect=AssertionError('hot-path collective')))
    ctl.begin_step()
    assert policy.decide_draft_k(0, 2, capability) == 3
    assert policy.decide_draft_k(0, 0, capability) == 3
    assert ctl.choose_depth(9, 2) == 3
    assert policy.propose_draft_k(1, 2, capability) == 0
    assert policy.propose_draft_k(2, 0, capability) == 9
    ctl.end_step()
    monkeypatch.setattr(ctl, '_gather', lambda value, **kw: [value] * 4)
    ctl.bind_rows(0)
    assert ctl.agreed_depth == 3


@pytest.mark.parametrize("depth", [0, 3, 9])
def test_boundary_rebind_preserves_voted_depth(depth):
    ctl = control()
    ctl._gather = lambda value, **kw: [value] * 4
    ctl.apply_agreed_draft_k(depth)
    for rows in (2, 0, 1):
        ctl.bind_rows(rows)
        assert ctl.agreed_depth == depth
        assert ctl.choose_depth(9, rows) == depth


@pytest.mark.parametrize("group", [None, object()])
def test_nccl_boundary_requires_group_and_stream_at_construction(monkeypatch, group):
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda pg: "nccl")
    # Validation must happen before any pinned-memory or CUDA allocation.
    monkeypatch.setattr(torch, "empty", Mock(side_effect=AssertionError("allocation before validation")))
    with pytest.raises(ValueError, match="boundary transport's group and stream"):
        control(device="cuda", process_group=group, stream=None)


@pytest.mark.parametrize('extra', [(), ('width',), ('max_group_rows',), ('width', 'max_group_rows')])
def test_bind_tokens_passes_only_supported_geometry(extra):
    seen = []
    # Real keyword-only signatures, including the legacy two-argument stub.
    args = ', '.join(('counts', 'host_counts', *extra))
    namespace = {'seen': seen}
    exec(f'def bind(*, {args}):\n    seen.append(locals())', namespace)
    ctl = control(bind_counts=namespace['bind'])
    ctl._gather = lambda value, **kw: [2, 2, 5, 5]
    ctl.bind_rows(2)
    ctl.begin_step()
    ctl.bind_tokens(8, width=4)
    assert seen[0]['counts'] == (8, 8, 20, 20)
    assert seen[0]['host_counts'].tolist() == [8, 8, 20, 20]
    if 'width' in extra:
        assert seen[0]['width'] == 4
    if 'max_group_rows' in extra:
        assert seen[0]['max_group_rows'] == 5


def test_boundary_nccl_uses_borrowed_stream_and_rejects_active_step(monkeypatch):
    class Group:
        pass
    group = Group()
    active, gathers, waits = [], [], []
    stream = SimpleNamespace(synchronize=Mock(side_effect=AssertionError('stream synchronize')))
    event = SimpleNamespace(record=Mock(), synchronize=lambda: waits.append('boundary'))

    @contextmanager
    def stream_context(selected):
        assert selected is stream
        active.append(selected)
        yield
        active.pop()

    def gather(out, value, *, group):
        assert active == [stream]
        gathers.append(group)
        for result in out:
            result.copy_(value)

    ctl = control(process_group=group, stream=stream)
    ctl.device = torch.device('cuda')
    empty = torch.empty
    allocations = []

    def allocate(shape, *, dtype, device, pin_memory=False):
        tensor = empty(shape, dtype=dtype)
        allocations.append((id(tensor), str(device), pin_memory, tuple(active)))
        return tensor

    monkeypatch.setattr(torch, 'empty', allocate)
    monkeypatch.setattr(torch.distributed, 'ProcessGroup', Group)
    monkeypatch.setattr(torch.distributed, 'is_initialized', lambda: True)
    monkeypatch.setattr(torch.distributed, 'get_backend', lambda group: 'nccl')
    monkeypatch.setattr(torch.distributed, 'all_gather', gather)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'stream', stream_context)
    monkeypatch.setattr(torch.cuda, 'Stream', Mock(side_effect=AssertionError('new stream')))
    monkeypatch.setattr(torch.cuda, 'Event', lambda: event)
    ctl.bind_rows(2)
    assert ctl.history_width(7) == 7
    assert allocations == [
        (id(ctl._gather_pinned), "cpu", True, ()),
        (id(ctl._gather_local_pinned), "cpu", True, ()),
        *((id(tensor), "cuda", False, (stream,))
          for tensor in [ctl._gather_local_dev, *ctl._gather_dev_list]),
    ]
    assert event.record.call_count == 2
    event.record.assert_called_with(stream)
    assert gathers == [group, group] and waits == ['boundary', 'boundary']
    ctl.begin_step()
    for call in (lambda: ctl.bind_rows(2), lambda: ctl.history_width(7), lambda: ctl._gather(1)):
        with pytest.raises(RuntimeError, match='during a step'):
            call()
    assert len(gathers) == 2


@pytest.fixture
def async_nccl_gather(monkeypatch):
    class Group:
        pass

    group, stream = Group(), object()
    ctl = control(process_group=group, stream=stream)
    ctl.device = torch.device("cuda")
    active, trace = [], []
    work_completed = {"done": False}

    def wait_completed():
        assert active == [stream], "completed Work.wait() must execute on the boundary side stream"
        assert work_completed["done"], "blocking NCCL wait called while Work is still in flight"
        trace.append("wait")
        return True

    work = SimpleNamespace(
        is_completed=Mock(side_effect=lambda: work_completed["done"]),
        is_success=Mock(side_effect=NotImplementedError("WorkNCCL::isSuccess() is deprecated")),
        exception=Mock(side_effect=TypeError("Unable to convert std::exception_ptr")),
        wait=Mock(side_effect=wait_completed),
    )

    @contextmanager
    def stream_context(selected):
        assert selected is stream
        active.append(selected)
        try:
            yield
        finally:
            active.pop()

    def gather(out, local, *, group, async_op):
        assert active == [stream] and group is ctl.process_group
        assert async_op is True
        assert local.dtype == torch.int64 and local.shape == (1,)
        assert len(out) == ctl.world_size
        assert all(t.dtype == torch.int64 and t.shape == (1,) for t in out)
        trace.append("submit")

        def order():
            assert active == [stream]
            trace.append("order")
            for rank, result in enumerate(out):
                result.copy_(local + rank)

        work.block_current_stream = Mock(side_effect=order)
        return work

    def record(selected):
        assert selected is stream and active == [stream]
        assert trace[-1] == "copy"
        trace.append("record")

    def query():
        assert not active
        assert "record" in trace
        trace.append("query")
        ready = trace.count("query") > 1
        if ready:
            work_completed["done"] = True
        return ready

    event = SimpleNamespace(
        record=Mock(side_effect=record), query=Mock(side_effect=query),
        synchronize=Mock(side_effect=AssertionError("blocking event synchronize")),
    )
    empty, cat = torch.empty, torch.cat

    def ordered_cat(tensors):
        assert active == [stream] and trace[-1] == "order"
        trace.append("copy")
        return cat(tensors)

    monkeypatch.setenv("TORCH_NCCL_BLOCKING_WAIT", "1")
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: empty(shape, dtype=kw["dtype"], device="cpu"))
    monkeypatch.setattr(torch, "cat", ordered_cat)
    monkeypatch.setattr(torch.distributed, "ProcessGroup", Group)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_backend", lambda group: "nccl")
    collective = Mock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "all_gather", collective)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "Event", lambda: event)
    return SimpleNamespace(
        ctl=ctl, work=work, event=event, gather=collective, trace=trace, work_completed=work_completed,
    )


@pytest.mark.parametrize("hooks", ["both", "deadline", "shutdown"])
def test_nccl_boundary_orders_stream_without_blocking_host(async_nccl_gather, hooks):
    case = async_nccl_gather
    deadline, shutdown = Mock(), Mock(return_value=False)
    kwargs = {}
    if hooks != "shutdown":
        kwargs["deadline_check"] = deadline
    if hooks != "deadline":
        kwargs["shutdown_probe"] = shutdown
    value = 2**53 + 17
    result = case.ctl._gather(value, **kwargs)
    assert result == [value + rank for rank in range(4)]
    assert all(type(value) is int for value in result)
    assert case.gather.call_args.kwargs == dict(group=case.ctl.process_group, async_op=True)
    case.work.block_current_stream.assert_called_once_with()
    case.work.wait.assert_called_once_with()
    case.work.is_success.assert_not_called()
    case.work.exception.assert_not_called()
    assert case.work.is_completed.called
    assert case.trace == ["submit", "order", "copy", "record", "query", "query", "wait"]
    if hooks != "shutdown":
        deadline.assert_called_once_with("boundary spec gather")
    if hooks != "deadline":
        shutdown.assert_called_once_with()


def test_nccl_boundary_requires_async_work_handle(async_nccl_gather):
    case = async_nccl_gather
    case.gather.side_effect = None
    case.gather.return_value = None
    with pytest.raises(RuntimeError, match="^async boundary spec gather returned no Work handle$"):
        case.ctl._gather(2, deadline_check=Mock(), shutdown_probe=Mock(return_value=False))
    assert case.gather.call_args.kwargs == dict(group=case.ctl.process_group, async_op=True)
    case.event.record.assert_not_called()
    case.event.query.assert_not_called()
    case.work.wait.assert_not_called()


@pytest.mark.parametrize("shutdown", [False, True])
def test_nccl_boundary_stalled_event_obeys_wait_hooks(async_nccl_gather, shutdown):
    case = async_nccl_gather
    case.event.query.side_effect = None
    case.event.query.return_value = False
    deadline = Mock(side_effect=TimeoutError("boundary deadline"))
    probe = Mock(return_value=shutdown)
    expected = BoundaryGatherShutdown if shutdown else TimeoutError
    with pytest.raises(expected, match="cohort shutdown" if shutdown else "boundary deadline"):
        case.ctl._gather(2, deadline_check=deadline, shutdown_probe=probe)
    case.work.block_current_stream.assert_called_once_with()
    case.work.wait.assert_not_called()
    assert case.work.is_completed.called
    case.event.query.assert_called_once_with()
    probe.assert_called_once_with()
    if shutdown:
        deadline.assert_not_called()
    else:
        deadline.assert_called_once_with("boundary spec gather")


@pytest.mark.parametrize("abort", [None, "deadline", "shutdown"])
def test_nccl_boundary_without_stream_block_polls_work_first(async_nccl_gather, abort):
    case = async_nccl_gather
    gather = case.gather.side_effect

    def without_stream_block(*args, **kwargs):
        work = gather(*args, **kwargs)
        order = work.block_current_stream.side_effect
        work.block_current_stream = None
        work.is_completed.side_effect = lambda: case.work.is_completed.call_count > 2
        work.wait.side_effect = order
        return work

    case.gather.side_effect = without_stream_block
    deadline = Mock(side_effect=TimeoutError("work deadline") if abort == "deadline" else None)
    probe = Mock(return_value=abort == "shutdown")
    if abort:
        with pytest.raises(TimeoutError if abort == "deadline" else BoundaryGatherShutdown):
            case.ctl._gather(2, deadline_check=deadline, shutdown_probe=probe)
        case.work.wait.assert_not_called()
        case.event.record.assert_not_called()
    else:
        assert case.ctl._gather(2, deadline_check=deadline, shutdown_probe=probe) == [2, 3, 4, 5]
        assert case.work.is_completed.call_count >= 2
        case.work.wait.assert_called_once_with()
        assert case.event.query.call_count == 2


@pytest.mark.parametrize('modes', [(0, 1, 1, 1), (0, 0, 0, 1)])
def test_sampling_rejects_disagreement_within_any_tp_group(modes):
    ctl = control()
    ctl._gather = lambda value, **kw: modes
    with pytest.raises(ValueError, match='TP peers disagree on sampling mode'):
        ctl.validate_sampling('greedy')


def test_sampling_allows_different_dp_groups_and_broadcasts_only_to_tp(monkeypatch):
    groups = [object(), object()]
    broadcasts = []
    monkeypatch.setattr(torch.distributed, 'broadcast', lambda samples, **kw: broadcasts.append(kw))
    for rank in range(4):
        ctl = control(rank=rank, tp_group=groups[rank // 2])
        ctl._gather = lambda value, **kw: [0, 0, 1, 1]
        ctl.validate_sampling('greedy' if rank < 2 else 'stochastic')
        if rank >= 2:
            ctl.uniform((2, 4), device='cpu')
            ctl.uniform((0, 4), device='cpu')
    assert broadcasts == [dict(src=2, group=groups[1])] * 2


@pytest.mark.parametrize("ready", [False, True])
def test_nccl_boundary_work_error_surfaces_during_event(async_nccl_gather, ready):
    case = async_nccl_gather
    case.work_completed["done"] = True
    case.event.query.side_effect = None
    case.event.query.return_value = ready
    failure = RuntimeError("NCCL boundary peer failed")
    case.work.wait.side_effect = failure
    deadline = Mock(side_effect=AssertionError("Work error must precede deadline"))
    with pytest.raises(RuntimeError) as caught:
        case.ctl._gather(2, deadline_check=deadline, shutdown_probe=lambda: False)
    assert caught.value is failure
    case.work.wait.assert_called_once_with()
    case.work.is_success.assert_not_called()
    case.work.exception.assert_not_called()
    case.work.block_current_stream.assert_called_once_with()
    case.event.query.assert_called_once_with()
    deadline.assert_not_called()
