"""CPU-only regression simulations for the production per-step worker seams."""
from __future__ import annotations

import ast
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import pytest
import torch

from batchgen.sequence import SequenceEntry
from batchgen.worker import decode_engine
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    NativeTaskResult,
)
from batchgen.worker.completion import (
    CompletionContext,
    CompletionHandler,
    CompletionOutlet,
)
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.deferred_readback import TokenReadbackRing
from batchgen.worker.kv_plan import effective_chunk_size, host_capacity_due
from batchgen.worker.step_control_transport import (
    LocalSingleRankStepControlTransport,
)
from batchgen.worker.step_scheduler import StepScheduler
from batchgen.worker.state.trajectory_store import TrajectoryStore
from tests.test_decode_deferred_token_readback import Book
from tests.worker.test_decode_round_deps import make_deps


class Event:
    def __init__(self, ready=True):
        self.ready = ready

    def query(self):
        return self.ready

    def record(self, stream=None):
        pass

    def synchronize(self):
        pytest.fail("steady decode must never synchronize")


class NativeTask:
    def __init__(self, ready=False, error=None):
        self.ready, self.error, self.results = ready, error, 0

    def done(self):
        return self.ready

    def result(self):
        assert self.ready, "native result read before retirement"
        self.results += 1
        if self.error:
            raise self.error

    def wait(self):
        pytest.fail("steady decode must never wait for native KV tasks")


def sequence(i=0, *, budget=100, page_size=64):
    entry = type("PageSequence", (SequenceEntry,), {"PAGE_SIZE": page_size})
    seq = entry(f"row-{i}", i, 7, budget)
    seq.host_token_capacity = 4096
    seq.gpu_pages_allocated = 64
    seq.assigned_rank = 0
    seq.decoded_length = 1
    seq.current_context_length = 8
    return seq


def worker_for(seqs, width):
    store = TrajectoryStore()
    store.trajectory_book = Book(seqs, first_token=lambda seq: 3 + seq.global_idx)
    return make_deps(
        rank_ctx=SimpleNamespace(rank=0),
        completion_ctx=CompletionContext(frozenset({2}), 10000, 0),
        phase_ctx=SimpleNamespace(facts=SimpleNamespace(max_step_tokens=width)),
        decode_state=DecodeRuntimeState(), async_dma=DecodeRoundAsyncChannel(), traj_store=store,
    )


def ring_for(batch, width):
    return TokenReadbackRing(
        batch, lambda n: torch.empty((n, width), dtype=torch.int64), Event,
        max_step_tokens=width,
        count_buffer_factory=lambda n: torch.empty(n, dtype=torch.int32),
    )


@pytest.mark.parametrize("batch", [1, 8, 32, 128])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_pinned_ring_shapes_counts_and_exact_large_token_ids(batch, width):
    ring = ring_for(batch, width)
    tokens = torch.arange(batch * width, dtype=torch.int64).reshape(batch, width) + 2**40
    counts = torch.arange(batch, dtype=torch.int32) % (width + 1)
    slot = ring.launch(tokens, batch, None, counts)
    actual, accepted = ring.read_tokens_and_counts(slot, batch)
    assert actual == tokens.tolist()
    assert accepted == counts.tolist()
    assert all(buf.dtype == torch.int64 and buf.shape == (batch, width) for buf in ring._buffers)
    assert all(buf.dtype == torch.int32 and buf.shape == (batch,) for buf in ring._counts)
    assert ring.in_flight() == 0


def test_ragged_counts_match_sequential_eos_budget_and_repetition():
    seqs = [sequence(i) for i in range(5)]
    seqs[2].max_decode_length = 2
    seqs[3]._rep_last_token, seqs[3]._rep_count = 9, 30
    refs = [sequence(i) for i in range(5)]
    refs[2].max_decode_length = 2
    refs[3]._rep_last_token, refs[3]._rep_count = 9, 30
    worker, reference = worker_for(seqs, 16), worker_for(refs, 1)
    counts = [1, 4, 2, 16, 0]
    tokens = [[2**40 + i] * 16 for i in range(5)]
    tokens[1][:4] = [11, 2, 12, 13]
    tokens[3] = [9] * 16
    pending = decode_engine.begin_deferred_decode_step(worker, list(range(5)), seqs, 0, 5, 1)
    assert [s.decoded_length for s in seqs] == [1] * 5
    decode_engine.consume_deferred_decode_tokens(worker, pending, tokens, counts)
    for column in range(16):
        active = [i for i, seq in enumerate(refs) if column < counts[i] and not CompletionHandler.is_sequence_completed(reference.completion_ctx, seq)]
        for i in active:
            step = decode_engine.begin_deferred_decode_step(reference, [i], [refs[i]], 0, 1, column + 1)
            decode_engine.consume_deferred_decode_tokens(reference, step, [[tokens[i][column]]], [1])
    assert pending.accepted_counts == (1, 2, 1, 2, 0)
    for seq, ref in zip(seqs, refs):
        assert (seq.decoded_length, seq.current_context_length, seq.eos_reached, seq._rep_detected) == (
            ref.decoded_length, ref.current_context_length, ref.eos_reached, ref._rep_detected,
        )
        assert seq.current_context_length == seq.original_prompt_length + seq.decoded_length
        assert worker.traj_store.decoded_tokens_for_sequence(seq.uuid).tolist() == reference.traj_store.decoded_tokens_for_sequence(ref.uuid).tolist()


@pytest.mark.parametrize("ignore_eos", [False, True])
def test_clamp_context_budget_and_mid_chain_eos(ignore_eos):
    seq = sequence()
    seq.ignore_eos = ignore_eos
    ctx = CompletionContext(frozenset({2}), seq.current_context_length + 3, 0)
    result = CompletionHandler.clamp_accepted_tokens_for_sequence(ctx, seq, [8, 2, 9, 10], 4)
    assert result == ((3, False, "length") if ignore_eos else (2, True, "stop"))
    assert seq.decoded_length == 1
    with pytest.raises(ValueError):
        CompletionHandler.clamp_accepted_tokens_for_sequence(ctx, seq, [1], 2)


@pytest.mark.parametrize("batch", [1, 8, 32, 128])
def test_eos_step_three_delivers_by_step_four_before_offload_reclamation(batch, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: pytest.fail("device sync"))
    seqs = [sequence(i) for i in range(batch)]
    worker = worker_for(seqs, 1)
    dma = worker.async_dma
    scheduler = StepScheduler(transport=LocalSingleRankStepControlTransport(), async_dma=dma, page_size=64)
    scheduler.bind(seqs, model_context_length=10000)
    worker.decode_state.step_scheduler = scheduler
    queue = SimpleQueue()
    from batchgen.worker.rank_context import RankContext

    outlet = CompletionOutlet(
        decode_ctx=SimpleNamespace(
            facts=SimpleNamespace(rank_ctx=RankContext(rank=0, local_rank=0, world_size=1, local_world_size=1, decode_group_size=1)),
            sched=SimpleNamespace(trajectories=worker.traj_store, prefix=SimpleNamespace(prefix_sequence_states={})),
        ),
        completion_ctx=CompletionContext(frozenset({2}), 10000, 0),
        query_book={}, tokenizer=SimpleNamespace(decode=lambda ids, **kw: str(ids)),
        pad_token_id=0, detokenization_include_special_tokens=False,
        response_queue=queue, kv_capacity_engine=None, step_observability_engine=None,
    )
    pending = None
    tasks = []
    delivered = []
    for step_id in range(1, 6):
        scheduler.vote(step_id, scheduler.flags(sequences=seqs))
        scheduler.apply(scheduler.poll_commit())
        plan = scheduler.plan(step_id)
        scheduler.launched(plan, Event())
        if pending is not None:
            old, rows = pending
            decode_engine.consume_deferred_decode_tokens(worker, old, rows, [1] * batch)
        task = NativeTask()
        tasks.append(task)
        dma.record_kv_append(task, object())
        scheduler.offload(step_id)
        token_rows = [[2 if step_id == 3 and i == 0 else 11 + i] for i in range(batch)]
        pending = (decode_engine.begin_deferred_decode_step(worker, list(range(batch)), seqs, 0, batch, step_id), token_rows)
        for item in scheduler.deliveries(step_id):
            delivered.append((item.seq_id, step_id))
            outlet.deliver_completion(seqs[item.seq_id])
    assert delivered == [(0, 4)]
    assert seqs[0].decoded_length == 4  # prefill token + three decode steps
    assert seqs[0].eos_reached
    assert queue.get_nowait()["request_id"] == seqs[0].uuid
    assert queue.empty()
    assert dma.has_pending_offload_slots()
    assert all(task.results == 0 for task in tasks)
    assert not any(row.reclaimed for row in scheduler.controller.retirements)
    for task in tasks:
        task.ready = True
    assert len(dma.poll_retired_offloads()) == 5
    assert all(task.results == 1 for task in tasks)


def test_native_task_error_is_polled_and_votes_abort_before_membership_change():
    dma = DecodeRoundAsyncChannel()
    scheduler = StepScheduler(transport=LocalSingleRankStepControlTransport(), async_dma=dma, page_size=64)
    seq = sequence()
    scheduler.bind([seq], model_context_length=10000)
    scheduler.vote(1, scheduler.flags(sequences=[seq]))
    scheduler.apply(scheduler.poll_commit())
    scheduler.launched(scheduler.plan(1), Event())
    seq.advance_tokens(1)
    task = NativeTask(error=RuntimeError("copy failed"))
    dma.record_kv_append(task)
    scheduler.offload(1)
    assert dma.poll_retired_offloads() == ()
    task.ready = True
    scheduler.vote(2, scheduler.flags(sequences=[seq]))
    with pytest.raises(RuntimeError, match="all ranks abort"):
        scheduler.poll_commit()
    assert scheduler.controller.aborted


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
@pytest.mark.parametrize("width", [1, 2, 4, 16])
def test_runway_is_step_width_and_resolved_page_size(page_size, width):
    chunk = effective_chunk_size(0, page_size=page_size, max_step_tokens=width)
    assert chunk >= 3 * width and chunk % page_size == 0
    assert chunk - page_size < 3 * width
    seq = sequence(page_size=page_size)
    seq.host_token_capacity = seq.current_context_length + 3 * width
    assert seq.needs_host_kv_growth(chunk, max_step_tokens=width)
    seq.host_token_capacity += 1
    assert not seq.needs_host_kv_growth(chunk, max_step_tokens=width)
    assert host_capacity_due(100, 100 - width + 1, kv_token_budget=128, max_step_tokens=width)
    assert not host_capacity_due(100, 100 - width, kv_token_budget=128, max_step_tokens=width)


def test_runtime_has_one_consensus_path_and_no_steady_append_wait():
    source = (Path(__file__).resolve().parents[2] / "batchgen/worker/decode_engine.py").read_text()
    tree = ast.parse(source)
    methods = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    run = ast.unparse(methods["run_decoupled_gpu_decode"])
    assert "DECISION_INTERVAL" not in run
    assert "step_control.vote" in run and "step_control.poll_commit" in run
    assert "step_control.launched" in run and "step_control.offload" in run
    loop = next(n for n in methods["run_decoupled_gpu_decode"].body if isinstance(n, ast.While))
    steady = ast.unparse(loop) + ast.unparse(methods["finish_deferred_decode_step"]) + ast.unparse(methods["prepare_decode_step_kv_and_profiling"])
    assert "_wait_pending_kv_append_tasks" not in steady
    assert "synchronize(" not in steady
    assert "poll_retired_offloads" in steady
    shutdown = ast.unparse(methods["handle_decode_cohort_shutdown"])
    assert "wait_pending_kv_append_tasks" in shutdown
    assert "pending_offload_tasks" in shutdown


def test_advance_tokens_rejects_non_integer_or_negative_without_mutation():
    seq = sequence()
    for count in [-1, True, 1.5]:
        with pytest.raises(ValueError):
            seq.advance_tokens(count)
        assert seq.decoded_length == 1
    seq.advance_tokens(0)
    seq.advance_tokens(16)
    assert (seq.decoded_length, seq.current_context_length) == (17, 24)


def test_late_offload_error_is_committed_before_boundary_mutation():
    dma = DecodeRoundAsyncChannel()
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(), async_dma=dma, page_size=64,
        boundary_transport=LocalSingleRankStepControlTransport(),
    )
    scheduler.bind([sequence()], model_context_length=10000)
    scheduler.vote(1, 0)
    scheduler.apply(scheduler.poll_commit())
    scheduler.launched(scheduler.plan(1), Event())
    task = NativeTask(error=RuntimeError("late copy failure"))
    dma.record_kv_append(task)
    scheduler.offload(1)
    scheduler.harvested(1, [1], [False])
    scheduler.vote(2, 0)
    resolution = scheduler.poll_commit()
    task.ready = True
    dma.poll_retired_offloads()
    scheduler.apply(resolution)  # No unilateral failure after the agreed vote.
    scheduler.begin_boundary_fence(2)
    with pytest.raises(RuntimeError, match="all ranks abort"):
        scheduler.poll_boundary_fence(2)
    assert scheduler.controller.rows[0].seq_id == 0


def test_shutdown_waits_for_both_pool_fences_then_releases_ring():
    from batchgen.worker.async_dma_channel import (
        quiesce_decode_for_cohort_shutdown,
    )

    dma = DecodeRoundAsyncChannel()
    primary, auxiliary = Event(), Event(False)
    task = NativeTask(ready=True)
    dma.record_offload_events(
        step_id=1, batch_key=(0,), row_epochs=(0,), primary_event=primary,
        aux_event=auxiliary, tasks=(NativeTaskResult(task),), keepalive_tensors=(object(),),
    )
    assert not dma.pending_offload_tasks[0].done()
    calls = []

    def poll_until(*, ready, **kw):
        if not ready():
            calls.append("aux fence")
            assert dma.has_pending_offload_slots()
            auxiliary.ready = True
        return ready()

    rank_sync = SimpleNamespace(
        record_quiesce_device_event=lambda **kwargs: Event(), poll_until=poll_until,
        pending_kv_appends_done=lambda pending_tasks: all(t.done() for t in pending_tasks),
    )
    out = quiesce_decode_for_cohort_shutdown(
        rank_sync, rank=0, torch_device="cpu", pending_kv_append_tasks=dma.pending_offload_tasks,
        pending_async_task=None,
        wait_pending_kv_append_tasks=lambda **kw: calls.append(("drain", kw)),
        disable_decode_watchdog=lambda: calls.append("watchdog"),
        take_deferred_wait_errors=dma.take_deferred_wait_errors,
        poll_retired_offloads=dma.poll_retired_offloads,
    )
    assert not out.self_exit_required
    assert calls == ["aux fence", ("drain", {"defer_errors": True, "device_sync": False}), "watchdog"]
    assert not dma.has_pending_offload_slots() and task.results == 1


def test_completion_fan_in_routes_remote_owner_and_merges_migrated_logprobs():
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel
    queue = SimpleQueue()
    message = {"request_id": "remote", "decoded_length": 2, "token_logprobs": []}
    frames = [([], {"remote": {0: "first"}}), ([message], {"remote": {1: "second"}})]
    channel = CompletionDeliveryChannel(rank=0, world_size=2, response_queue=queue, exchange=lambda _: frames)
    channel.advance(has_completions=True)
    channel.drain()
    assert queue.get_nowait()["token_logprobs"] == ["first", "second"]
    assert queue.empty() and not channel._histories


@pytest.mark.parametrize("width", [1, 2, 4, 16])
@pytest.mark.parametrize("rows", [1, 8, 32, 128])
def test_moe_budget_counts_rows_times_maximum_step_width(rows, width):
    from batchgen.worker.decode_engine import resolve_decode_step_rank_batch_size
    maximum, counts, refreshed = resolve_decode_step_rank_batch_size(
        make_deps(
            phase_ctx=SimpleNamespace(facts=SimpleNamespace(max_step_tokens=width)),
            decode_state=SimpleNamespace(current_decode_rank_token_counts=(rows, 0),
                current_decode_local_batch_size=rows, current_decode_max_rank_batch_size=rows),
        ), batch=list(range(rows)),
    )
    assert (maximum, counts, refreshed) == (rows * width, (rows * width, 0), False)


def test_readback_rejects_token_and_count_dtype_changes():
    ring = ring_for(1, 4)
    with pytest.raises(ValueError, match="token dtype"):
        ring.launch(torch.ones((1, 4), dtype=torch.int32), 1, None, torch.ones(1, dtype=torch.int32))
    with pytest.raises(ValueError, match="int32"):
        ring.launch(torch.ones((1, 4), dtype=torch.int64), 1, None, torch.ones(1, dtype=torch.int64))
    assert ring.in_flight() == 0


def test_runtime_executor_shared_launch_retirement_and_rebind_guard():
    from batchgen.contracts.decode_step import DecodeStepExecutor
    from batchgen.worker.vanilla_stepper import DecodeForwardInputs, VanillaDecodeStepper
    inputs = DecodeForwardInputs({"value": 123})
    executor = VanillaDecodeStepper(forward=lambda value: SimpleNamespace(new_tokens=value), inputs=inputs)
    assert isinstance(executor, DecodeStepExecutor)
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(), async_dma=DecodeRoundAsyncChannel(),
        page_size=64, executor=executor,
    )
    scheduler.bind([sequence()], model_context_length=10000)
    scheduler.vote(1, 0)
    scheduler.apply(scheduler.poll_commit())
    plan = scheduler.plan(1)
    outcome = scheduler.execute(plan)
    assert outcome.device_tokens == 123
    scheduler.launched(plan, Event())
    with pytest.raises(RuntimeError, match="unretired decode readbacks"):
        scheduler.bind([sequence()], model_context_length=10000)
    scheduler.offload(1)
    scheduler.harvested(1, [1], [False])
    scheduler.bind([sequence()], model_context_length=10000)
    assert not executor._pending


@pytest.mark.parametrize("page_size", [16, 32, 64, 128])
def test_forward_metadata_assert_uses_resolved_page_geometry(page_size, monkeypatch):
    from batchgen.worker.decode_engine import prepare_decode_step_forward_metadata
    seq = sequence(page_size=page_size)
    seq.gpu_pages_allocated = 1
    seq.rebase_decoded_length(page_size - seq.original_prompt_length)
    monkeypatch.setattr(decode_engine, "read_decode_step_model_metadata", lambda *a: False)
    args = dict(
        deps=make_deps(rank_ctx=SimpleNamespace(rank=0),
            global_batch=SimpleNamespace(get_sequence=lambda _: seq),
            seq_table=SimpleNamespace(local_to_uuid={0: seq.uuid}),
            phase_ctx=SimpleNamespace(facts=SimpleNamespace(page_size=page_size)), decode_assert_enabled=True),
        batch=[0], decode_uuids=[seq.uuid], probe_adapter=None, probe_round_request=None,
        probe_mismatch_logged=False,
    )
    assert prepare_decode_step_forward_metadata(**args).batch_sequences == [seq]
    seq.advance_tokens(1)
    with pytest.raises(RuntimeError, match="cache_seqlens overrun"):
        prepare_decode_step_forward_metadata(**args)


def test_tp_vote_does_not_propose_compaction_from_rank_local_fence_timing():
    scheduler = StepScheduler(
        transport=LocalSingleRankStepControlTransport(), async_dma=DecodeRoundAsyncChannel(), page_size=64,
    )
    seq = sequence()
    scheduler.bind([seq], model_context_length=10000)
    scheduler.controller._compaction_candidate = lambda: pytest.fail("rank-local compaction proposal")
    seq.eos_reached = True
    vote = scheduler.vote(1, scheduler.flags(sequences=[seq]))
    assert vote.action_flags and not vote.compact_flag


@pytest.mark.parametrize("tp_size,group_idx,prefill_assigned_rank", [
    (2, 0, 5),
    (2, 3, 1),
    (4, 1, 0),
    (8, 0, 7),
])
def test_tp_deliver_completion_uses_group_leader_not_prefill_assigned_rank(
    tp_size, group_idx, prefill_assigned_rank,
):
    from batchgen.worker.rank_context import RankContext

    group_ranks = list(range(group_idx * tp_size, (group_idx + 1) * tp_size))
    delivered_by = []
    for rank in group_ranks:
        seq = sequence(0)
        seq.assigned_rank = prefill_assigned_rank
        seq.decode_dp_group = group_idx
        seq.eos_reached = True
        queue = SimpleQueue()
        outlet = CompletionOutlet(
            decode_ctx=SimpleNamespace(
                facts=SimpleNamespace(
                    rank_ctx=RankContext(
                        rank=rank, local_rank=rank, world_size=8, local_world_size=8, decode_group_size=tp_size,
                    )
                ),
                sched=SimpleNamespace(
                    trajectories=SimpleNamespace(
                        decoded_tokens_for_sequence=lambda _u: torch.tensor([11, 2])
                    ),
                    prefix=SimpleNamespace(prefix_sequence_states={}),
                ),
            ),
            completion_ctx=CompletionContext(frozenset({2}), 10000, rank),
            query_book={},
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: str(ids)),
            pad_token_id=0,
            detokenization_include_special_tokens=False,
            response_queue=queue,
            kv_capacity_engine=None,
            step_observability_engine=None,
        )
        outlet.deliver_completion(seq)
        assert seq.completion_delivered is True
        if not queue.empty():
            delivered_by.append((rank, queue.get_nowait()["request_id"]))
            assert queue.empty()
    assert delivered_by == [(group_idx * tp_size, "row-0")]

