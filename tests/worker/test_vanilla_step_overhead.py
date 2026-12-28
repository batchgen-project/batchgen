"""CPU regressions for exact step demand and payload-gated control work."""

import ast
from concurrent.futures import Future
from dataclasses import replace
from pathlib import Path
from queue import SimpleQueue
from types import SimpleNamespace

import pytest

from batchgen.contracts.decode_step import STEP_BOUNDARY_ACTIONS, StepActionFlags, StepControlVote
from batchgen.sequence import SequenceBatch, SequenceStatus
from batchgen.worker.admission.plan import StatusEdge, TransitionPlan
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.completion_delivery import CompletionDeliveryChannel
from batchgen.worker.step_control_transport import LocalSingleRankStepControlTransport
from batchgen.worker.step_scheduler import StepScheduler
from batchgen.worker import step_timing
from tests.worker.test_per_step_overlap_controller import GatherWorld, nccl
from tests.worker.test_stage3_per_step_decode_loop import Event, sequence


def scheduler(seqs=(), **kwargs):
    control = StepScheduler(
        transport=LocalSingleRankStepControlTransport(),
        boundary_transport=LocalSingleRankStepControlTransport(),
        async_dma=DecodeRoundAsyncChannel(), page_size=64, **kwargs,
    )
    control.bind(seqs, model_context_length=10000)
    return control


@pytest.mark.parametrize("width", [1, 4, 16])
@pytest.mark.parametrize("reserve", [0, 1])
def test_page_trigger_matches_allocator_across_crossing_and_budget(width, reserve):
    seq = sequence(budget=200)
    seq.gpu_pages_allocated = 1
    control = scheduler([seq], max_step_tokens=width, crossing_reserve_pages=reserve)
    for ctx in range(48, 80):
        seq.current_context_length = ctx
        flagged = bool(control.flags(sequences=[seq]) & StepActionFlags.ANY_GPU_SHORTFALL)
        pages = seq.get_additional_gpu_pages_needed(
            max_step_tokens=width, crossing_reserve_pages=reserve,
        )
        assert flagged == (pages > 0)
        if flagged:
            seq.gpu_pages_allocated += pages
            assert not control.flags(sequences=[seq]) & StepActionFlags.ANY_GPU_SHORTFALL


def test_ctx_63_with_one_page_does_not_trigger_an_empty_boundary():
    seq = sequence(budget=200)
    seq.current_context_length = 62
    seq.decoded_length = 55
    seq.gpu_pages_allocated = 1
    control = scheduler([seq])
    control.launched(control.plan(1), Event())
    # The vanilla launch already advanced SequenceEntry, before readback.
    seq.advance_tokens(1)
    assert seq.current_context_length == 63
    assert control._pending_readbacks == {1}
    assert not control.flags(sequences=[seq]) & StepActionFlags.ANY_GPU_SHORTFALL
    assert control.plan(2).new_pages_primary == (0,)
    seq.advance_tokens(1)
    assert control.flags(sequences=[seq]) & StepActionFlags.ANY_GPU_SHORTFALL
    assert seq.get_additional_gpu_pages_needed() == 1


@pytest.mark.parametrize("width", [4, 16])
def test_variable_width_vote_projects_unretired_step_and_rejects_stale_context(width):
    seq = sequence(budget=200)
    seq.current_context_length = 64 - 2 * width
    seq.decoded_length = seq.current_context_length - seq.original_prompt_length
    seq.gpu_pages_allocated = 1
    control = scheduler([seq], max_step_tokens=width)
    control.launched(control.plan(1), Event())
    # Exact boundary: ctx + unretired(width) + next(width) == 64 fits in 1 page.
    assert not (control.flags(sequences=[seq]) & StepActionFlags.ANY_GPU_SHORTFALL)
    # One token closer: ctx + 2*width == 65 > 64 triggers GPU shortfall.
    seq2 = sequence(budget=200)
    seq2.current_context_length = 65 - 2 * width
    seq2.decoded_length = seq2.current_context_length - seq2.original_prompt_length
    seq2.gpu_pages_allocated = 1
    control2 = scheduler([seq2], max_step_tokens=width)
    control2.launched(control2.plan(1), Event())
    assert control2.flags(sequences=[seq2]) & StepActionFlags.ANY_GPU_SHORTFALL
    # Retiring 1 accepted token clears shortfall when ctx + 1 + width <= 64.
    control2.offload(1)
    seq2.advance_tokens(1)
    control2.harvested(1, [1], [False])
    assert not (control2.flags(sequences=[seq2]) & StepActionFlags.ANY_GPU_SHORTFALL)
    # Stale sequence context behind confirmed controller row must fail fast.
    seq2.current_context_length -= 1
    with pytest.raises(RuntimeError, match="lags confirmed readback"):
        control2.flags(sequences=[seq2])


def test_empty_completion_vote_submits_and_waits_for_nothing(monkeypatch):
    import torch.distributed as dist

    calls = []
    monkeypatch.setattr(dist, "new_group", lambda **kw: "cpu-completions")
    monkeypatch.setattr(dist, "all_gather_object", lambda *a, **kw: calls.append(a))
    channel = CompletionDeliveryChannel(rank=0, world_size=2, response_queue=None)
    pending = Future()
    monkeypatch.setattr(pending, "result", lambda: pytest.fail("empty vote waited"))
    channel._pending = pending
    for _ in range(10):
        channel.stage()
        channel.advance(has_completions=False)
    assert not calls and channel._jobs.empty()
    assert channel._pending is pending


def test_remote_payload_vote_uses_nine_words_without_a_boundary(monkeypatch):
    world = GatherWorld(2)
    transports = [nccl(world, rank, tp_group_ranks=((0,), (1,))) for rank in range(2)]
    votes = [StepControlVote(1), StepControlVote(1, StepActionFlags.ANY_COMPLETIONS)]
    handles = [transport.submit_vote(vote) for transport, vote in zip(transports, votes)]
    for transport, handle in zip(transports, handles):
        commit = transport.poll_commit(handle, step_id=1, previous_step_id=-1)
        assert commit.action_flags == StepActionFlags.ANY_COMPLETIONS
        assert not commit.action_flags & STEP_BOUNDARY_ACTIONS
    assert all(len(vote.to_words()) == 9 for vote in votes)
    assert StepControlVote.from_words(votes[1].to_words()) == votes[1]


def test_completion_collectives_merge_logprobs_before_ordered_delivery(monkeypatch):
    import torch.distributed as dist

    queue, calls = SimpleQueue(), []
    remote_frames = [([], {"remote": {0: "first"}}),
                     ([{"request_id": "remote", "decoded_length": 2, "token_logprobs": []}],
                      {"remote": {1: "second"}})]

    def gather(frames, local, *, group):
        calls.append(local)
        frames[:] = [local, remote_frames[len(calls) - 1]]

    monkeypatch.setattr(dist, "new_group", lambda **kw: "cpu-completions")
    monkeypatch.setattr(dist, "all_gather_object", gather)
    channel = CompletionDeliveryChannel(rank=0, world_size=2, response_queue=queue)
    channel.advance(has_completions=True)  # Remote logprobs only.
    channel.drain()
    channel.advance(has_completions=False)
    channel.put({"request_id": "local", "decoded_length": 0})
    channel.advance(has_completions=True)
    channel.drain()
    assert len(calls) == 2
    assert queue.get_nowait()["request_id"] == "local"
    assert queue.get_nowait()["token_logprobs"] == ["first", "second"]
    assert queue.empty()


def test_staged_payload_and_boundary_flush_survive_rebind():
    queue = SimpleQueue()
    channel = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=queue)
    control = scheduler(completions=channel)
    channel.stage({"row": SimpleNamespace(records={0: "logprob"})})
    vote = control.vote(1, StepActionFlags.NONE)
    assert vote.action_flags == StepActionFlags.ANY_COMPLETIONS
    resolution = control.poll_commit()
    control.apply(resolution)
    control.exchange_completions(resolution)
    # Retirement after the vote must be included by the boundary fence.
    channel.put({"request_id": "row", "decoded_length": 1, "token_logprobs": []})
    control.begin_boundary_fence(1)
    assert control.poll_boundary_fence(1)
    control.flush_completions()
    control.bind([], model_context_length=10000)
    assert queue.get_nowait()["token_logprobs"] == ["logprob"]
    assert not channel.has_payload


def test_completion_missing_vote_and_exchange_errors_fail_loudly():
    channel = CompletionDeliveryChannel(rank=0, world_size=1, response_queue=None)
    channel.put({"request_id": "one"})
    with pytest.raises(RuntimeError, match="omitted"):
        channel.advance(has_completions=False)

    def fail(frame):
        raise RuntimeError("collective failed")

    channel = CompletionDeliveryChannel(rank=0, world_size=2, response_queue=None, exchange=fail)
    channel.advance(has_completions=True)
    with pytest.raises(RuntimeError, match="collective failed"):
        channel.drain()


def test_admission_cache_checks_fit_without_resorting_or_rescanning(monkeypatch):
    pool = SequenceBatch()
    seq = sequence(budget=300)
    seq.status = SequenceStatus.PREFILLED
    seq.current_context_length = 128
    pool.add_sequence(seq)
    control = scheduler()
    owned = {seq.uuid: 0}
    calls = []
    original = SequenceBatch.minimum_resumable_pages

    def minimum(self, *args, **kwargs):
        calls.append(self.scheduling_epoch)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(SequenceBatch, "minimum_resumable_pages", minimum)
    monkeypatch.setattr(SequenceBatch, "get_sequences_by_status", lambda *a: pytest.fail("sorted waiting rows"))
    for _ in range(10):
        assert not control.admission_ready(pool, owned, 2)
    assert len(calls) == 1
    assert control.admission_ready(pool, owned, 3)
    assert len(calls) == 1  # Capacity changes need only an integer comparison.
    small = sequence(1)
    small.status = SequenceStatus.ON_HOLD
    owned[small.uuid] = 1
    pool.add_sequence(small)
    assert control.admission_ready(pool, owned, 1)
    pool.remove_sequence(small.uuid)
    assert not control.admission_ready(pool, owned, 1)
    control.bind([], model_context_length=10000)
    assert not control.admission_ready(pool, {}, 100)


def test_admission_status_transition_and_uuid_replacement_invalidate_cache():
    pool = SequenceBatch()
    seq = sequence()
    seq.status = SequenceStatus.PREFILLED
    pool.add_sequence(seq)
    control = scheduler()
    owned = {seq.uuid: 0}
    assert control.admission_ready(pool, owned, 1)
    transitions, missing = pool.plan_transitions([seq.uuid], SequenceStatus.IN_DECODE)
    assert not missing
    # Use the same transition vocabulary as initial GPU load integration.
    plan = TransitionPlan(StatusEdge.DECODE_ENTRY, transitions)
    assert not pool.apply(plan)
    assert not control.admission_ready(pool, owned, 1)
    replacement = sequence()
    replacement.status = SequenceStatus.ON_HOLD
    pool.add_sequence(replacement)
    assert control.admission_ready(pool, owned, 1)


def test_admission_accounts_for_draft_pool_charge():
    pool = SequenceBatch()
    seq = sequence()
    seq.status = SequenceStatus.PREFILLED
    pool.add_sequence(seq)
    control = scheduler(draft_kv_pages_per_seq=2)
    owned = {seq.uuid: 0}
    assert not control.admission_ready(pool, owned, 2)
    assert control.admission_ready(pool, owned, 3)


def test_identity_is_cached_and_hot_steps_do_not_hash_or_rebuild_fences(monkeypatch):
    seq = sequence()
    control = scheduler([seq])
    c = control.controller
    keys, epochs = c.batch_key, c.row_epochs
    original_rows = c.rows
    import batchgen.worker.per_step_overlap_controller as overlap

    with monkeypatch.context() as patch:
        patch.setattr(overlap.hashlib, "blake2b", lambda *a, **k: pytest.fail("hot-loop hash"))
        for step in (1, 2):
            control.vote(step, StepActionFlags.NONE)
            control.apply(control.poll_commit())
            control.launched(control.plan(step), Event())
            control.offload(step)
            assert c.rows is original_rows
            control.harvested(step, [1], [False])
            original_rows = c.rows
            assert c.batch_key is keys and c.row_epochs is epochs
    c._poll_offloads()
    c.rebind((replace(c.rows[0], seq_id=9, row_epoch=99),), batch_key=keys, row_epochs=epochs)
    assert c.batch_key == (9,) and c.row_epochs == (99,)
    assert c.batch_key is not keys and c.row_epochs is not epochs


@pytest.mark.parametrize("counts,stops", [([1, 2], [False, False]), ([2, 1], [False, True])])
def test_progress_checksum_detects_per_row_count_and_stop_divergence(counts, stops):
    controls = [scheduler([sequence(0), sequence(1)], max_step_tokens=2) for _ in range(2)]
    for control, accepted, completed in zip(
        controls, ([2, 1], counts), ([False, False], stops), strict=True,
    ):
        control.launched(control.plan(1), Event())
        control.offload(1)
        control.harvested(1, accepted, completed)
    votes = [control.vote(2, StepActionFlags.NONE) for control in controls]
    assert votes[0].tp_checksum != votes[1].tp_checksum


def test_complete_host_timing_has_no_gap(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(step_timing.time, "perf_counter", lambda: now[0])
    timer = step_timing.DecodeStepTimer()
    for name, end in [("loop", 1), ("scheduler", 3), ("control", 6), ("completion", 10)]:
        now[0] = end
        timer.mark(name)
    timer.forward((11, 12, 14, 17, 21, 26, 32))
    now[0] = 40
    timer.mark("completion")
    now[0] = 41
    split = step_timing.new_decode_step_split()
    timer.finish(split)
    buckets = dict(zip(step_timing.DECODE_STEP_SPLIT_SEGMENTS, split[2:]))
    assert split[1] == sum(split[2:]) == 41000
    assert buckets["scheduler"] == 2000 and buckets["control"] == 3000
    assert buckets["completion"] == 12000


def test_boundary_only_iteration_is_fully_accounted(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(step_timing.time, "perf_counter", lambda: now[0])
    timer = step_timing.DecodeStepTimer()
    now[0] = 0.002
    timer.mark("control")
    now[0] = 0.008
    timer.mark("boundary")
    now[0] = 0.011
    timer.mark("completion")
    split = step_timing.new_decode_step_split()
    timer.finish(split)
    assert split[1] == pytest.approx(sum(split[2:])) == 11
    assert split[2:8] == [0.0] * 6


def test_worker_timing_wraps_control_plan_delivery_and_every_normal_exit():
    root = Path(__file__).resolve().parents[2]
    tree = ast.parse((root / "batchgen/worker/decode_engine.py").read_text())
    run = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "run_decoupled_gpu_decode")
    loop = next(n for n in run.body if isinstance(n, ast.While))
    body = ast.unparse(loop)
    assert body.index("DecodeStepTimer()") < body.index("step_control.vote(")
    assert body.index("step_control.poll_commit()") < body.index("mark('control')")
    assert body.index("step_control.plan(") < body.index("forward_start =")
    assert body.rindex("step_control.deliver(") < body.rindex("mark('completion')")
    for parent in ast.walk(loop):
        statements = getattr(parent, "body", ())
        if isinstance(statements, list):
            for index, stmt in enumerate(statements):
                if isinstance(stmt, (ast.Return, ast.Break, ast.Continue)):
                    assert "_step_timer.finish(_step_split)" == ast.unparse(statements[index - 1])


def test_admission_ready_respects_slot_cap_pending_loads_and_state_slots():
    pool = SequenceBatch()
    active = sequence(0)
    active.status = SequenceStatus.IN_DECODE
    waiting = sequence(1)
    waiting.status = SequenceStatus.PREFILLED
    pool.add_sequence(active)
    pool.add_sequence(waiting)
    control = scheduler([active])
    owned = {active.uuid: 0, waiting.uuid: 1}
    assert control.admission_ready(pool, owned, 100)
    # Full decode slot cap must suppress spurious per-step admission boundaries.
    assert not control.admission_ready(pool, owned, 100, max_rank_bsz=1)
    assert control.admission_ready(pool, owned, 100, max_rank_bsz=2)
    # In-flight async load must suppress new load launch votes until integrated.
    assert not control.admission_ready(pool, owned, 100, max_rank_bsz=2, pending_load_count=1)
    # Exhausted recurrent/KDA state slots must suppress spurious boundaries.
    assert not control.admission_ready(pool, owned, 100, max_rank_bsz=2, free_state_slots=0)
    assert control.admission_ready(pool, owned, 100, max_rank_bsz=2, free_state_slots=1)
