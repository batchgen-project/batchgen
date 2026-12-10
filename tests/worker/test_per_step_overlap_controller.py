"""CPU-only overlap lifecycle, transport ordering and distributed simulations."""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import pytest
import torch

from batchgen.contracts.decode_step import (
    STEP_CONTROL_ORDER,
    DecodeStepOutcome,
    StepControlVote,
    clamped_verify_write_width,
    required_new_logical_pages,
)
from batchgen.contracts.decode_step import (
    StepActionFlags as Flags,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.per_step_overlap_controller import (
    CompactionPlan,
    DeliveryReadyRecord,
    PerStepOverlapController,
    RowTrackingState,
    StepControlAbortError,
)
from batchgen.worker.step_control_transport import (
    LocalSingleRankStepControlTransport,
    SideStreamNcclStepControlTransport,
    StepControlTransport,
    create_step_control_transport,
)


@pytest.fixture(autouse=True)
def forbid_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail(
            "CPU suite attempted GPU execution or global synchronization"
        )

    for name in ("init", "synchronize", "Stream", "Event"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)


class Event:
    def __init__(self, ready=False):
        self.ready = ready
        self.queries = 0
        self.boundary_waits = 0
        self.allow_boundary = False

    def query(self):
        self.queries += 1
        return self.ready

    def synchronize(self):
        assert self.allow_boundary, "unexpected event synchronization"
        self.boundary_waits += 1
        self.ready = True

    def wait(self):
        pytest.fail("blocking event wait is forbidden")


class Work:
    def __init__(self):
        self.ready = False
        self.waits = 0
        self.allow_boundary = False

    def is_completed(self):
        return self.ready

    def wait(self):
        assert self.allow_boundary or self.ready, "unexpected blocking work wait"
        self.waits += 1
        self.ready = True


class GatherWorld:
    """CPU simulation of NCCL and its side-stream readback across all ranks."""

    def __init__(self, size):
        self.size = size
        self.pending = {}
        self.streams = {}
        self.submissions = [0] * size
        self.auto_complete = True

    def rank(self, rank):
        world = self

        class Dist:
            @staticmethod
            def get_backend(group):
                assert group == "dedicated"
                return "nccl"

            @staticmethod
            def get_world_size(group):
                return world.size

            @staticmethod
            def all_gather_into_tensor(output, tensor, *, group, async_op):
                assert group == "dedicated" and async_op is True
                assert tensor.data.dtype == torch.int64 and tensor.data.shape == (9,)
                assert rank not in world.pending

                class SideWork(Work):
                    def block_current_stream(self):
                        def dependency():
                            assert self.ready
                        world.streams[rank].queue.append(dependency)

                    def is_completed(self):
                        return self.ready

                    def is_success(self):
                        raise NotImplementedError("WorkNCCL::isSuccess() is deprecated")

                    def exception(self):
                        raise TypeError("Unable to convert std::exception_ptr")

                work = SideWork()
                world.pending[rank] = (output.data, tensor.data, work)
                world.submissions[rank] += 1
                return work

        return Dist()

    def complete(self):
        assert len(self.pending) == self.size
        # Run each H2D, complete the collective, then its dependent D2H/event.
        for stream in self.streams.values():
            stream.queue.pop(0)()
        for output, _, work in self.pending.values():
            for rank, dst in enumerate(output.view(self.size, 9)):
                dst.copy_(self.pending[rank][1])
            work.ready = True
        for stream in self.streams.values():
            stream.drain()
        self.pending.clear()


def nccl(world, rank=0, **kwargs):
    stream = FakeSideStream()
    world.streams[rank] = stream

    class SideEvent(Event):
        def record(self, active):
            assert active is stream and stream.current
            self.ready = False
            stream.queue.append(lambda: setattr(self, "ready", True))
            if len(world.pending) == world.size and world.auto_complete:
                world.complete()

        def synchronize(self):
            assert self.allow_boundary
            self.boundary_waits += 1
            world.complete()

    return create_step_control_transport(
        "side_stream_nccl",
        world_size=world.size,
        dist=world.rank(rank),
        process_group="dedicated",
        side_stream=stream,
        stream_context=stream.context,
        event_factory=SideEvent,
        tensor_factory=lambda *a, **kw: FakeBuffer(*a, **kw, stream=stream),
        **kwargs,
    )


def row(seq=1, epoch=11, *, ctx=64, budget=256, primary=1, aux=None, host=4096):
    return RowTrackingState(seq, epoch, ctx, 0, budget, host, primary, aux)


def controller(rows=None, **kwargs):
    return PerStepOverlapController(
        transport=LocalSingleRankStepControlTransport(),
        rows=(row(),) if rows is None else rows,
        **kwargs,
    )


def binding(c):
    return dict(batch_key=c.batch_key, row_epochs=c.row_epochs)


def launch(c, step=0, k=0, event=None):
    plan = c.plan_step(step_id=step, draft_k=k, **binding(c))
    c.record_launch(plan, forward_event=Event() if event is None else event)
    return plan


def harvest(c, step, counts, flags):
    c.harvest(
        DecodeStepOutcome(
            step,
            c.batch_key,
            c.row_epochs,
            retired_token_counts=counts,
            completion_flags=flags,
        )
    )


def offload(c, step=0, primary=None, aux=None, tasks=()):
    c.record_offload(
        step_id=step,
        **binding(c),
        primary_event=Event(True) if primary is None else primary,
        aux_event=aux,
        tasks=tasks,
    )


def commit(c, step, **kwargs):
    c.submit_vote(step_id=step, **binding(c), **kwargs)
    result = c.poll_commit(**binding(c))
    assert result is not None
    return result


@pytest.mark.parametrize("last_pending", ["primary", "aux", "forward"])
def test_three_point_completion_dual_pool_and_coalesced_compaction(
    last_pending,
):
    c = controller(
        (row(aux=1), row(2, 12, budget=65, aux=1), row(3, 13, aux=1))
    )
    events = {
        name: Event(name != last_pending)
        for name in ("primary", "aux", "forward")
    }
    launch(c, event=events["forward"])
    offload(c, primary=events["primary"], aux=events["aux"])
    harvest(c, 0, (1, 1, 1), (True, False, False))
    assert [r.finish_reason for r in c.retirements] == ["eos", "length"]
    assert [r.decoded_confirmed for r in c.rows] == [1, 1, 1]
    next_plan = c.plan_step(step_id=1, draft_k=15, **binding(c))
    assert next_plan.active_mask == (False, False, True)
    assert next_plan.write_widths == (0, 0, 16)
    assert next_plan.new_pages_primary[:2] == (0, 0)
    assert next_plan.new_pages_aux[:2] == (0, 0)
    delivered = c.overlap_cycle(step_id=1, **binding(c))
    assert delivered == (
        DeliveryReadyRecord(1, 11, "eos", 1),
        DeliveryReadyRecord(2, 12, "length", 1),
    )
    pending = commit(c, 1)
    assert pending.compaction is None
    assert c.apply_commit(pending, **binding(c)) is None
    assert c.batch_key == (1, 2, 3)
    events[last_pending].ready = True
    assert c.overlap_cycle(step_id=2, **binding(c)) == ()
    resolution = commit(c, 2)
    assert resolution.compaction == CompactionPlan((2,), (3,), (13,), (11, 12))
    calls = []
    actions = {
        stage: lambda res, stage=stage: calls.append(stage)
        for stage in reversed(STEP_CONTROL_ORDER[1:])
    }
    plan = c.apply_commit(resolution, **binding(c), actions=actions)
    assert calls == list(STEP_CONTROL_ORDER[1:])
    assert c.batch_key == plan.new_batch_key == (3,)
    assert c.row_epochs == (13,)
    assert all(r.delivered and r.reclaimed for r in c.retirements)
    assert all(event.boundary_waits == 0 for event in events.values())
    assert c.last_committed_step_id == c.last_submitted_step_id == 2
    with pytest.raises(FrozenInstanceError):
        plan.keep_indices = ()


def test_newer_forward_blocks_reclaim_and_finished_rows_never_bill_again():
    c = controller()
    launch(c, event=Event(True))
    offload(c)
    latest = Event()
    launch(c, step=1, event=latest)
    offload(c, step=1)
    harvest(c, 0, (1,), (True,))
    assert c.retirements[0].last_fwd_event is latest
    with pytest.raises(ValueError, match="zero further"):
        harvest(c, 1, (1,), (True,))
    assert c.rows[0].decoded_confirmed == 1
    harvest(c, 1, (0,), (True,))
    c.overlap_cycle(step_id=2, **binding(c))
    resolution = commit(c, 2)
    assert resolution.compaction is None
    c.apply_commit(resolution, **binding(c))
    latest.ready = True
    resolution = commit(c, 3)
    assert resolution.compaction.reclaimed_epochs == (11,)
    c.apply_commit(resolution, **binding(c))
    assert c.batch_key == ()


def test_missing_offload_and_undelivered_text_cannot_release_slots():
    c = controller()
    launch(c, event=Event(True))
    harvest(c, 0, (1,), (True,))
    c.overlap_cycle(step_id=1, **binding(c))
    result = commit(c, 1)
    assert result.compaction is None
    c.apply_commit(result, **binding(c))
    offload(c)
    result = commit(c, 2)
    assert result.compaction is not None

    other = controller()
    launch(other, event=Event(True))
    harvest(other, 0, (1,), (True,))
    offload(other)
    assert commit(other, 1).compaction is None


@pytest.mark.parametrize("change", ["epoch", "sequence", "swap"])
@pytest.mark.parametrize(
    "transition",
    ["plan", "readback", "offload", "cycle", "vote", "poll", "compact"],
)
def test_same_length_rebind_guard_every_transition(change, transition):
    c = controller(tuple(row(i, i + 10) for i in range(4)))
    launch(c, event=Event(True))
    offload(c)
    harvest(c, 0, (1,) * 4, (True,) * 4)
    c.overlap_cycle(step_id=1, **binding(c))
    result = commit(c, 1)
    wrong = binding(c)
    if change == "epoch":
        wrong["row_epochs"] = (100,) + c.row_epochs[1:]
    elif change == "sequence":
        wrong["batch_key"] = (100,) + c.batch_key[1:]
    else:
        wrong["batch_key"] = (1, 0, 2, 3)
    with pytest.raises(ValueError, match="batch_key/row_epochs"):
        if transition == "plan":
            c.plan_step(step_id=2, draft_k=0, **wrong)
        elif transition == "readback":
            c.harvest(
                DecodeStepOutcome(
                    0,
                    **wrong,
                    retired_token_counts=(0,) * 4,
                    completion_flags=(True,) * 4,
                )
            )
        elif transition == "offload":
            c.record_offload(step_id=0, **wrong, primary_event=Event(True))
        elif transition == "cycle":
            c.overlap_cycle(step_id=2, **wrong)
        elif transition == "vote":
            c.submit_vote(step_id=2, **wrong)
        elif transition == "poll":
            c.poll_commit(**wrong)
        else:
            c.apply_commit(result, **wrong)
    assert len(c.rows) == 4


def test_explicit_rebind_rejects_reused_epochs_and_pending_work():
    c = controller(tuple(row(i, i + 10) for i in range(4)))
    new = (row(0, 100),) + c.rows[1:]
    c.rebind(new, **binding(c))
    assert c.row_epochs == (100, 11, 12, 13)
    with pytest.raises(ValueError, match="reuse"):
        c.rebind((row(0, 10),) + c.rows[1:], **binding(c))
    launch(c)
    with pytest.raises(RuntimeError, match="in-flight"):
        c.rebind(c.rows, **binding(c))


@pytest.mark.parametrize("size", [1, 8, 32, 128])
@pytest.mark.parametrize("k", [0, 1, 3, 15])
@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_exact_aligned_page_demand_shape_matrix(size, k, page_size):
    c = controller(
        tuple(row(i, i, ctx=page_size, primary=1, aux=0) for i in range(size)),
        page_size=page_size,
    )
    output = c.plan_step(step_id=0, draft_k=k, **binding(c))
    assert output.new_pages_primary == (1,) * size
    assert output.new_pages_aux == (2,) * size
    assert output.write_widths == (k + 1,) * size
    assert output.plan.write_right_endpoints == (page_size + k + 1,) * size


@pytest.mark.parametrize("depth", [0, 1, 2, 5])
def test_lookahead_multi_page_jump_and_clamp(depth):
    c = controller((row(ctx=16, budget=1000, primary=1, aux=2),), page_size=16)
    output = c.plan_step(
        step_id=0,
        draft_k=15,
        lookahead_depth=depth,
        previous_step_advance=16,
        **binding(c),
    )
    assert output.plan.ctx_upper == (16 + depth * 16,)
    assert output.new_pages_primary == (depth + 1,)
    assert output.new_pages_aux == (max(0, depth),)
    clamped = controller((row(ctx=64, budget=66, host=66),))
    output = clamped.plan_step(
        step_id=0,
        draft_k=15,
        lookahead_depth=depth,
        previous_step_advance=16,
        **binding(clamped),
    )
    assert output.plan.write_right_endpoints == (66,)
    assert output.write_widths == (
        clamped_verify_write_width(15, 64 + depth * 16, 66),
    )
    assert output.new_pages_primary == (1,)


def test_registered_inflight_advance_and_host_runway_fail_before_launch():
    c = controller((row(ctx=16),), page_size=16)
    launch(c, step=0, k=15)
    output = c.plan_step(step_id=1, draft_k=15, **binding(c))
    assert output.plan.ctx_upper == (32,)
    assert output.new_pages_primary == (2,)
    short = controller((row(host=64),))
    with pytest.raises(ValueError, match="host token capacity"):
        short.plan_step(step_id=0, draft_k=0, **binding(short))
    # Division through float loses this one-token page crossing.
    assert required_new_logical_pages((1 << 60) + 1, 1 << 54, 64) == 1


@pytest.mark.parametrize(
    "field",
    ["row_epoch", "mapped_logical_pages_primary", "mapped_logical_pages_aux"],
)
def test_int32_row_metadata_is_bounded(field):
    with pytest.raises(ValueError, match="int32"):
        replace(row(), **{field: 1 << 31})


def test_local_transport_factory_and_handle_validation():
    transport = create_step_control_transport("local")
    assert isinstance(transport, StepControlTransport)
    handle = transport.submit_vote(
        StepControlVote(1, Flags.PHASE_INTERRUPT_REQUESTED)
    )
    with pytest.raises(RuntimeError, match="in-flight"):
        transport.submit_vote(StepControlVote(2))
    with pytest.raises(ValueError, match="step_id"):
        transport.poll_commit(handle, step_id=2, previous_step_id=0)
    result = transport.poll_commit(handle, step_id=1, previous_step_id=0)
    assert result.action_flags == Flags.PHASE_INTERRUPT_REQUESTED
    assert (
        transport.wait_commit(handle, step_id=1, previous_step_id=0) == result
    )
    with pytest.raises(ValueError, match="monotonically"):
        transport.submit_vote(StepControlVote(1))
    with pytest.raises(ValueError, match="monotonically"):
        transport.poll_commit(handle, step_id=1, previous_step_id=1)
    with pytest.raises(ValueError, match="foreign"):
        LocalSingleRankStepControlTransport().poll_commit(
            handle, step_id=1, previous_step_id=0
        )
    with pytest.raises(ValueError, match="world_size"):
        create_step_control_transport("local", world_size=4)
    with pytest.raises(ValueError, match="unknown"):
        create_step_control_transport("not-a-backend")


def test_nccl_multirank_pending_ready_and_preallocated_buffer_reuse():
    world = GatherWorld(2)
    transports = [nccl(world, rank) for rank in range(2)]
    pointers = [tuple(b.data.data_ptr() for b in (t._send_host, t._send_device, t._gather_device, t._gather_host)) for t in transports]
    for step in (0, 1):
        h0 = transports[0].submit_vote(StepControlVote(step))
        assert (
            transports[0].poll_commit(
                h0, step_id=step, previous_step_id=step - 1
            )
            is None
        )
        assert h0.work.waits == 0
        h1 = transports[1].submit_vote(StepControlVote(step))
        for t, h in zip(transports, (h0, h1)):
            assert (
                t.poll_commit(
                    h, step_id=step, previous_step_id=step - 1
                ).step_id
                == step
            )
            assert h.work.waits == 1
    assert pointers == [
        tuple(b.data.data_ptr() for b in (t._send_host, t._send_device, t._gather_device, t._gather_host)) for t in transports
    ]


def test_nccl_multirank_wait_is_only_at_explicit_boundary():
    world = GatherWorld(1)
    t = nccl(world)
    world.auto_complete = False
    handle = t.submit_vote(StepControlVote(0))
    handle.event.allow_boundary = True
    result = t.wait_commit(handle, step_id=0, previous_step_id=-1)
    assert result.step_id == 0 and handle.event.boundary_waits == 1
    assert handle.work.waits == 1


class FakeSideStream:
    def __init__(self):
        self.queue = []
        self.trace = []
        self.current = False

    @contextmanager
    def context(self, stream):
        assert stream is self
        self.current = True
        try:
            yield
        finally:
            self.current = False

    def drain(self):
        for action in self.queue:
            action()
        self.queue.clear()


class FakeBuffer:
    def __init__(self, shape, *, dtype, device, pin_memory=False, stream):
        assert dtype == torch.int64
        assert device != "cpu" or pin_memory
        self.data = torch.zeros(shape, dtype=dtype)
        self.stream = stream
        self.device = device

    def __setitem__(self, index, value):
        assert self.device == "cpu"
        self.data[index] = value

    def view(self, *shape):
        return SimpleNamespace(data=self.data.view(*shape))

    def copy_(self, other, *, non_blocking):
        assert non_blocking and self.stream.current
        self.stream.trace.append("D2H" if self.device == "cpu" else "H2D")
        self.stream.queue.append(lambda: self.data.copy_(other.data))

    def tolist(self):
        assert self.device == "cpu" and not self.stream.queue
        return self.data.tolist()


def nccl_fixture():
    stream = FakeSideStream()

    class SideEvent(Event):
        def record(self, active):
            assert active is stream and stream.current
            self.ready = False
            stream.trace.append("record")
            stream.queue.append(lambda: setattr(self, "ready", True))

        def synchronize(self):
            assert self.allow_boundary
            self.boundary_waits += 1
            stream.drain()

    event = SideEvent()

    class SideDist:
        @staticmethod
        def get_backend(group):
            return "nccl"

        @staticmethod
        def get_world_size(group):
            return 1

        @staticmethod
        def all_gather_into_tensor(output, source, *, group, async_op):
            assert stream.current and async_op
            stream.trace.append("gather")

            class SideWork(Work):
                def block_current_stream(self):
                    assert stream.current
                    stream.trace.append("dependency")
                    stream.queue.append(lambda: output.data.copy_(source.data))

                def is_completed(self):
                    return False

                def is_success(self):
                    raise NotImplementedError("WorkNCCL::isSuccess() is deprecated")

                def exception(self):
                    raise TypeError("Unable to convert std::exception_ptr")

            return SideWork()

    t = create_step_control_transport(
        "side_stream_nccl",
        world_size=1,
        dist=SideDist(),
        process_group="dedicated",
        side_stream=stream,
        stream_context=stream.context,
        event_factory=lambda: event,
        tensor_factory=lambda *a, **kw: FakeBuffer(*a, **kw, stream=stream),
    )
    return t, stream, event


def test_nccl_orders_private_collective_before_d2h_without_host_wait():
    t, stream, event = nccl_fixture()
    assert isinstance(t, SideStreamNcclStepControlTransport)
    for step in (0, 1):
        h = t.submit_vote(
            StepControlVote(step, Flags.PHASE_INTERRUPT_REQUESTED)
        )
        assert t.poll_commit(h, step_id=step, previous_step_id=step - 1) is None
        assert h.work.waits == event.boundary_waits == 0
        assert stream.trace[-5:] == [
            "H2D",
            "gather",
            "dependency",
            "D2H",
            "record",
        ]
        stream.drain()
        result = t.poll_commit(h, step_id=step, previous_step_id=step - 1)
        assert result.step_id == step
        assert result.action_flags == Flags.PHASE_INTERRUPT_REQUESTED
        assert h.work.waits == event.boundary_waits == 0
    assert event.queries == 4


def test_nccl_explicit_boundary_wait():
    t, _, event = nccl_fixture()
    h = t.submit_vote(StepControlVote(0))
    event.allow_boundary = True
    assert t.wait_commit(h, step_id=0, previous_step_id=-1).step_id == 0
    assert event.boundary_waits == 1 and h.work.waits == 0


@pytest.mark.parametrize("proposals,expected", [((9, 9, 3, 3, 9, 9), 3), ((9, 9, 0, 0, 9, 9), 0)])
def test_scheduler_draft_agreement_uses_one_nonblocking_collective(proposals, expected):
    from batchgen.worker.step_scheduler import StepScheduler
    world = GatherWorld(6)
    world.auto_complete = False
    schedulers, applied = [], [[] for _ in proposals]
    for rank, depth in enumerate(proposals):
        scheduler = StepScheduler(
            transport=nccl(world, rank, tp_group_ranks=((0, 1), (2, 3), (4, 5))),
            async_dma=DecodeRoundAsyncChannel(), page_size=64,
            executor=SimpleNamespace(
                propose_next_draft_k=lambda step, depth=depth: depth,
                apply_agreed_draft_k=applied[rank].append,
            ),
        )
        scheduler.controller = PerStepOverlapController(
            transport=scheduler.transport, rows=() if rank >= 4 else (row(),),
        )
        schedulers.append(scheduler)
    for scheduler in schedulers:
        scheduler.vote(0, Flags.NONE)
        assert scheduler.poll_commit() is None
    world.complete()
    for scheduler in schedulers:
        resolution = scheduler.poll_commit()
        assert resolution.commit.agreed_draft_k == expected
        scheduler.apply(resolution)
        assert scheduler.transport._event.boundary_waits == 0
    assert applied == [[expected]] * 6
    assert world.submissions == [1] * 6


@pytest.mark.parametrize(
    "step_class", ["steady", "page-extension", "completion", "admission"]
)
def test_four_rank_consensus_with_empty_rank_and_tp_deduplication(step_class):
    world = GatherWorld(4)
    transports = [
        nccl(
            world,
            r,
            tp_group_ranks=((0, 1), (2,), (3,)),
            expected_load_holder_mask=15,
            load_holder_masks=(1, 2, 4, 8),
        )
        for r in range(4)
    ]
    controllers = [
        PerStepOverlapController(transport=t, rows=() if i == 3 else (row(),))
        for i, t in enumerate(transports)
    ]
    if step_class == "completion":
        for c in controllers[:2]:
            launch(c, event=Event(True))
            offload(c)
            harvest(c, 0, (1,), (True,))
            c.overlap_cycle(step_id=1, **binding(c))
    for i, c in enumerate(controllers):
        if step_class == "page-extension":
            plan = c.plan_step(step_id=1, draft_k=15, **binding(c))
            assert plan.new_pages_primary == (() if i == 3 else (1,))
        c.submit_vote(
            step_id=1,
            **binding(c),
            load_ready_mask=(1 << i) if step_class == "admission" else 0,
            admit_count=(2 if i < 2 else 1 if i == 2 else 0)
            if step_class == "admission"
            else 0,
        )
        if i < 3:
            assert c.poll_commit(**binding(c)) is None
    results = [c.poll_commit(**binding(c)) for c in controllers]
    assert all(r.commit == results[0].commit for r in results)
    assert results[0].commit.admit_count == (
        3 if step_class == "admission" else 0
    )
    assert results[0].commit.compact_flag == (step_class == "completion")
    assert world.submissions == [1, 1, 1, 1]
    for c, result in zip(controllers, results):
        order = []
        c.apply_commit(
            result,
            **binding(c),
            actions={
                stage: lambda res, stage=stage, order=order: order.append(stage)
                for stage in STEP_CONTROL_ORDER[1:]
            },
        )
        assert order == list(STEP_CONTROL_ORDER[1:])
    assert controllers[3].batch_key == ()


def test_four_rank_error_or_is_lossless_and_membership_is_unchanged():
    world = GatherWorld(4)
    groups = tuple((i,) for i in range(4))
    ts = [
        nccl(
            world,
            r,
            tp_group_ranks=groups,
            expected_load_holder_mask=15,
            load_holder_masks=(1, 2, 4, 8),
        )
        for r in range(4)
    ]
    flags = [
        Flags.ANY_COMPACT_OR_LOAD_READY | Flags.ANY_LOAD_LAUNCH_CANDIDATE,
        Flags.ANY_HOST_GROWTH_DUE,
        Flags.ANY_GPU_SHORTFALL,
        Flags.ANY_OFFLOAD_OR_ALLOC_ERROR | Flags.PHASE_INTERRUPT_REQUESTED,
    ]
    handles = [
        t.submit_vote(
            StepControlVote(
                7, flags[r], 0 if r == 3 else 1, 1 << r, r, 2, 1, True
            )
        )
        for r, t in enumerate(ts)
    ]
    for t, h in zip(ts, handles):
        result = t.poll_commit(h, step_id=7, previous_step_id=6)
        assert int(result.action_flags) == 63
        assert result.must_abort
        assert (
            result.admit_count,
            result.evict_count,
            result.compact_flag,
        ) == (0, 0, False)

    world = GatherWorld(4)
    cs = [
        PerStepOverlapController(
            transport=nccl(world, r, tp_group_ranks=groups),
            rows=() if r == 3 else (row(),),
        )
        for r in range(4)
    ]
    cs[3].latch_allocation_error()
    for c in cs:
        c.submit_vote(
            step_id=0, **binding(c), evict_count=0 if not c.rows else 1
        )
    for c in cs:
        before = c.rows
        with pytest.raises(StepControlAbortError, match="zero membership"):
            c.poll_commit(**binding(c))
        assert c.aborted and c.rows == before


@pytest.mark.parametrize("mismatch", ["step_id", "tp_checksum", "proposal"])
def test_mismatched_rank_votes_fail_loudly(mismatch):
    world = GatherWorld(4)
    ts = [nccl(world, r) for r in range(4)]
    votes = [StepControlVote(2) for _ in ts]
    changes = (
        {"step_id": 3}
        if mismatch == "step_id"
        else {"tp_checksum": 9}
        if mismatch == "tp_checksum"
        else {"local_active_count": 1}
    )
    votes[1] = replace(votes[1], **changes)
    hs = [t.submit_vote(v) for t, v in zip(ts, votes)]
    for t, h in zip(ts, hs):
        with pytest.raises(ValueError, match="step_id|tp_checksum|proposals"):
            t.poll_commit(h, step_id=h.vote.step_id, previous_step_id=1)


@pytest.mark.parametrize("ready", [(1, 0), (1, 2)])
def test_load_readiness_requires_both_owning_pools(ready):
    world = GatherWorld(2)
    ts = [
        nccl(world, r, expected_load_holder_mask=3, load_holder_masks=(1, 2))
        for r in range(2)
    ]
    hs = [
        t.submit_vote(
            StepControlVote(
                0,
                Flags.ANY_COMPACT_OR_LOAD_READY,
                load_ready_mask=ready[r],
                admit_count=3,
            )
        )
        for r, t in enumerate(ts)
    ]
    for t, h in zip(ts, hs):
        result = t.poll_commit(h, step_id=0, previous_step_id=-1)
        assert result.admit_count == (3 if ready == (1, 2) else 0)
        assert tuple(v.load_ready_mask for v in h.votes) == ready


def test_unowned_readiness_and_bad_group_configuration_fail_loud():
    t = LocalSingleRankStepControlTransport()
    h = t.submit_vote(
        StepControlVote(0, Flags.ANY_COMPACT_OR_LOAD_READY, load_ready_mask=1)
    )
    with pytest.raises(ValueError, match="unowned"):
        t.poll_commit(h, step_id=0, previous_step_id=-1)
    with pytest.raises(ValueError, match="partition"):
        LocalSingleRankStepControlTransport(tp_group_ranks=((1,),))
    with pytest.raises(ValueError, match="cover"):
        LocalSingleRankStepControlTransport(expected_load_holder_mask=1)


@pytest.mark.parametrize("consume_error", [False, True])
def test_deferred_offload_failure_survives_error_message_consumption(
    consume_error,
):
    channel = DecodeRoundAsyncChannel()
    c = controller(async_dma_channel=channel)
    launch(c, event=Event(True))
    task = Future()
    task.set_exception(RuntimeError("offload failed"))
    offload(c, tasks=(task,))
    harvest(c, 0, (1,), (True,))
    channel.poll_retired_offloads()
    if consume_error:
        channel.take_deferred_wait_errors()
    vote = c.submit_vote(step_id=1, **binding(c))
    assert vote.action_flags & Flags.ANY_OFFLOAD_OR_ALLOC_ERROR
    with pytest.raises(StepControlAbortError):
        c.poll_commit(**binding(c))
    assert c.batch_key == (1,) and not c.retirements[0].reclaimed


def test_error_arriving_after_vote_prevents_mutation_and_next_launch():
    c = controller()
    launch(c, event=Event(True))
    task = Future()
    offload(c, tasks=(task,))
    harvest(c, 0, (1,), (True,))
    resolution = commit(c, 1)
    task.set_exception(RuntimeError("late DMA failure"))
    with pytest.raises(StepControlAbortError, match="after vote"):
        c.apply_commit(resolution, **binding(c))
    with pytest.raises(StepControlAbortError, match="latched"):
        c.plan_step(step_id=2, draft_k=0, **binding(c))
    assert (
        c.submit_vote(step_id=2, **binding(c)).action_flags
        & Flags.ANY_OFFLOAD_OR_ALLOC_ERROR
    )
    with pytest.raises(StepControlAbortError):
        c.poll_commit(**binding(c))


def test_retired_cpu_gloo_backend_is_rejected_before_initialization():
    with pytest.raises(ValueError, match="unknown step control backend: 'cpu_gloo'"):
        create_step_control_transport("cpu_gloo", world_size=2)


def test_ordered_capacity_updates_are_atomic_and_affect_next_page_demand():
    c = controller((row(aux=0, host=65),))
    resolution = commit(c, 0, action_flags=Flags.ANY_HOST_GROWTH_DUE)
    args = dict(
        host_token_capacities=(256,),
        mapped_logical_pages_primary=(2,),
        mapped_logical_pages_aux=(2,),
    )
    with pytest.raises(RuntimeError, match="ordered"):
        c.update_capacity(**binding(c), **args)
    c.apply_commit(
        resolution,
        **binding(c),
        actions={
            "gpu_eviction_and_extension": lambda res: c.update_capacity(
                **binding(c), **args
            ),
        },
    )
    output = c.plan_step(step_id=1, draft_k=15, **binding(c))
    assert output.new_pages_primary == output.new_pages_aux == (0,)
    before = c.rows
    with pytest.raises(ValueError, match="int32"):
        c.update_capacity(
            **binding(c), **{**args, "mapped_logical_pages_aux": (-1,)}
        )
    assert c.rows == before


def test_callback_failure_latches_error_and_prevents_new_launch():
    c = controller()
    output = c.plan_step(step_id=0, draft_k=0, **binding(c))
    resolution = commit(c, 0, action_flags=Flags.ANY_GPU_SHORTFALL)
    calls = []

    def fail(res):
        calls.append("failed")
        raise RuntimeError("allocator refused after preflight")

    with pytest.raises(RuntimeError, match="allocator refused"):
        c.apply_commit(
            resolution,
            **binding(c),
            actions={
                "gpu_eviction_and_extension": fail,
                "load_launch": lambda res: calls.append("must not launch"),
            },
        )
    assert calls == ["failed"]
    with pytest.raises(StepControlAbortError, match="latched"):
        c.record_launch(output, forward_event=Event())
    assert (
        c.submit_vote(step_id=1, **binding(c)).action_flags
        & Flags.ANY_OFFLOAD_OR_ALLOC_ERROR
    )


def test_readback_validation_is_atomic_and_monotonic():
    c = controller((row(), row(2, 12, budget=65)))
    launch(c, k=3)
    before = c.rows
    with pytest.raises(ValueError, match="budget"):
        harvest(c, 0, (1, 2), (True, False))
    assert c.rows == before and not c.retirements
    with pytest.raises(ValueError, match="oldest"):
        harvest(c, 1, (1, 1), (True, True))
    harvest(c, 0, (1, 1), (True, False))
    with pytest.raises(ValueError, match="oldest"):
        harvest(c, 0, (1, 1), (True, False))


def test_control_replay_and_out_of_order_calls_are_rejected():
    c = controller(())
    c.submit_vote(step_id=0, **binding(c))
    with pytest.raises(RuntimeError, match="previous control"):
        c.submit_vote(step_id=1, **binding(c))
    resolution = c.poll_commit(**binding(c))
    with pytest.raises(ValueError, match="unknown"):
        c.apply_commit(
            resolution, **binding(c), actions={"vote": lambda res: None}
        )
    c.apply_commit(resolution, **binding(c))
    with pytest.raises(ValueError, match="pending"):
        c.apply_commit(resolution, **binding(c))
    with pytest.raises(ValueError, match="step_id"):
        c.submit_vote(step_id=0, **binding(c))


def test_missing_nccl_stream_dependency_fails_instead_of_falling_back():
    t, _, _ = nccl_fixture()
    t._dist.all_gather_into_tensor = lambda *args, **kwargs: Work()
    with pytest.raises(AttributeError, match="block_current_stream"):
        t.submit_vote(StepControlVote(0))
    with pytest.raises(RuntimeError, match="failed"):
        t.submit_vote(StepControlVote(1))


def test_wrong_process_group_backend_and_size_are_refused():
    world = GatherWorld(2)
    with pytest.raises(ValueError, match="world_size"):
        SideStreamNcclStepControlTransport(
            world_size=1, dist=world.rank(0), process_group="dedicated"
        )
    dist = world.rank(0)
    dist.get_backend = lambda group: "gloo"
    with pytest.raises(ValueError, match="nccl"):
        SideStreamNcclStepControlTransport(
            world_size=2, dist=dist, process_group="dedicated"
        )


def test_stale_plan_after_readback_is_rejected_before_tracking_launch():
    c = controller()
    stale = c.plan_step(step_id=1, draft_k=0, **binding(c))
    launch(c, step=0)
    harvest(c, 0, (1,), (False,))
    with pytest.raises(ValueError, match="stale context"):
        c.record_launch(stale, forward_event=Event())


def test_retired_offload_binding_is_checked_even_for_external_channel_records():
    c = controller()
    c.async_dma_channel.record_offload_events(
        step_id=0, batch_key=(1,), row_epochs=(99,), primary_event=Event(True)
    )
    with pytest.raises(ValueError, match="offload batch_key/row_epochs"):
        c.overlap_cycle(step_id=1, **binding(c))
    assert (
        c.submit_vote(step_id=2, **binding(c)).action_flags
        & Flags.ANY_OFFLOAD_OR_ALLOC_ERROR
    )
