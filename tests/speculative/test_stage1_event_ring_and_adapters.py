"""CPU acceptance matrix and asynchronous decode lifecycle simulation."""

from __future__ import annotations

import ast
import gc
import subprocess
import sys
import weakref
from concurrent.futures import Future
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from batchgen.contracts.decode_step import (
    DecodeStepExecutor,
    DecodeStepPlan,
    clamped_verify_write_width,
    required_new_logical_pages,
)
from batchgen.contracts.kv_profile import HostKVModelProfile
from batchgen.contracts.spec_algorithm import (
    SpecAcceptResult,
    SpecCapability,
    SpecDraftPlan,
    SpecSchedulingPolicy,
    SpecVerifyResult,
    UnsupportedSpecModelError,
)
from batchgen.speculative import composition
from batchgen.speculative.accept import (
    greedy_chain_accept,
    stochastic_chain_accept,
)
from batchgen.speculative.policy import AdaptiveSpecSchedulingPolicy
from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor
from batchgen.speculative.vanilla_adapter import (
    DecodeTensorState,
    StepEvents,
    VanillaDecodeStepExecutor,
)
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    OffloadEventSlot,
    RetiredOffload,
)


class Event:
    def __init__(self, ready=False):
        self.ready = ready
        self.queries = 0

    def query(self):
        self.queries += 1
        return self.ready

    def synchronize(self):
        pytest.fail("event synchronization is forbidden")

    def wait(self):
        pytest.fail("event wait is forbidden")


@pytest.fixture(autouse=True)
def forbid_gpu_execution(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("CPU suite attempted GPU execution or synchronization")

    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    monkeypatch.setattr(torch.cuda, "init", forbidden)
    monkeypatch.setattr(torch.Tensor, "cuda", forbidden)


def test_event_ring_dual_pool_keepalive_and_forward_reclaim():
    channel = DecodeRoundAsyncChannel()
    source = torch.ones(3)
    ref = weakref.ref(source)
    primary, aux, forward = Event(), Event(), Event()
    task = Future()
    task.set_result(None)
    sources = [source]
    assert (
        channel.record_offload_events(
            step_id=1,
            batch_key=(1, 2),
            row_epochs=(11, 12),
            primary_event=primary,
            aux_event=aux,
            tasks=[task],
            keepalive_tensors=sources,
        )
        == 1
    )
    sources.clear()
    del source
    gc.collect()
    assert ref() is not None
    with pytest.raises(RuntimeError, match="undrained"):
        channel.reset_round()
    assert not channel.is_row_epoch_reclaimable(11, forward_event=forward)
    assert channel.poll_retired_offloads() == ()
    primary.ready = True
    assert channel.poll_retired_offloads() == ()
    assert ref() is not None
    aux.ready = True
    assert channel.poll_retired_offloads() == (
        RetiredOffload(1, (1, 2), (11, 12), 1),
    )
    assert ref() is None
    assert not channel.is_row_epoch_reclaimable(11, forward_event=forward)
    forward.ready = True
    assert channel.is_row_epoch_reclaimable(11, forward_event=forward)
    assert channel.is_row_epoch_reclaimable(12)
    assert channel.retired_offload_watermarks == ((1, 11), (1, 12))
    assert not channel.has_pending_offload_slots()
    channel.reset_round()
    assert channel.retired_offload_watermarks == ()


def test_event_ring_order_pending_tasks_and_failure_latch():
    channel = DecodeRoundAsyncChannel()
    task = Future()
    for step in (1, 2):
        channel.record_offload_events(
            step_id=step,
            batch_key=(1,),
            row_epochs=(7,),
            primary_event=Event(True),
            tasks=(task,) if step == 1 else (),
        )
    assert channel.poll_retired_offloads() == ()
    task.set_exception(RuntimeError("copy failed"))
    assert len(channel.poll_retired_offloads()) == 2
    assert channel.take_deferred_wait_errors() == (
        "offload step 1: copy failed",
    )
    assert not channel.is_row_epoch_reclaimable(7)
    assert channel.retired_offload_watermarks == ()
    with pytest.raises(RuntimeError, match="failure"):
        channel.reset_round()


def test_event_ring_requires_events_monotonic_steps_and_queryable_tasks():
    channel = DecodeRoundAsyncChannel()
    args = dict(
        step_id=0, batch_key=(1,), row_epochs=(1,), primary_event=Event(True)
    )
    with pytest.raises(ValueError, match="primary_event"):
        channel.record_offload_events(**{**args, "primary_event": None})
    with pytest.raises(ValueError, match="aux_event"):
        channel.record_offload_events(**args, aux_event=object())
    with pytest.raises(TypeError, match="offload tasks"):
        channel.record_offload_events(**args, tasks=(object(),))
    with pytest.raises(ValueError, match="identities"):
        channel.record_offload_events(**{**args, "row_epochs": ()})
    channel.record_offload_events(**args)
    channel.poll_retired_offloads()
    with pytest.raises(ValueError, match="monotonically"):
        channel.record_offload_events(**args)
    slot = OffloadEventSlot(1, (1,), (1,), Event(), None, (), ())
    with pytest.raises(FrozenInstanceError):
        slot.step_id = 2


@pytest.mark.parametrize("k", [1, 3, 5, 15])
@pytest.mark.parametrize("b", [1, 8, 32, 128])
def test_policy_concurrency_and_drain(k, b):
    policy = AdaptiveSpecSchedulingPolicy()
    assert isinstance(policy, SpecSchedulingPolicy)
    assert policy.decide_draft_k(0, b, SpecCapability(k)) == (
        0 if b == 128 else k
    )
    assert policy.active_count == b
    policy.decide_draft_k(1, 128, SpecCapability(k))
    assert policy.decide_draft_k(2, 1, SpecCapability(k)) == k


def test_policy_ema_scale_down_probe_and_validation():
    policy = AdaptiveSpecSchedulingPolicy(ema_alpha=1)
    cap = SpecCapability(15)
    assert policy.decide_draft_k(0, 64, cap) == 7
    policy.on_step_retired(0, 15, (1, 1, 0))
    assert policy.acceptance_ema == 0
    assert policy.decide_draft_k(1, 64, cap) == 0
    policy.on_step_retired(1, 0, (1, 1))
    assert policy.acceptance_ema == 0
    assert policy.decide_draft_k(2, 8, cap) == 15
    assert policy.decide_draft_k(3, 8, cap) == 0
    assert policy.decide_draft_k(10, 8, cap) == 15
    policy.on_step_retired(10, 15, (16, 16))
    assert policy.acceptance_ema == 1
    with pytest.raises(ValueError):
        policy.on_step_retired(10, 15, (16,))
    with pytest.raises(ValueError):
        policy.on_step_retired(11, 3, (5,))
    with pytest.raises(ValueError):
        AdaptiveSpecSchedulingPolicy(concurrency_shoulder=0)


def test_policy_recovery_does_not_require_contiguous_step_ids():
    policy = AdaptiveSpecSchedulingPolicy(ema_alpha=1, probe_interval=8)
    cap = SpecCapability(3)
    assert policy.decide_draft_k(1, 8, cap) == 3
    policy.on_step_retired(1, 3, (1,) * 8)
    assert [policy.decide_draft_k(step, 8, cap) for step in (3, 5, 7, 9)] == [
        0,
        0,
        0,
        3,
    ]


def test_policy_fixed_verify_width_keeps_full_draft_k_at_high_concurrency():
    from batchgen.speculative.algorithms.mtp import HyV4DflyAlgorithm

    dfly_cap = HyV4DflyAlgorithm.capture_capability(5, (41,))
    assert dfly_cap.fixed_verify_width is True

    policy = AdaptiveSpecSchedulingPolicy(
        concurrency_shoulder=32,
        disable_concurrency=128,
        acceptance_threshold=0.1,
        ema_alpha=1.0,
        probe_interval=8,
    )
    assert policy.decide_draft_k(0, 0, dfly_cap) == 0
    for step, active in enumerate((1, 32, 64, 128, 256), start=1):
        assert policy.decide_draft_k(step, active, dfly_cap) == 5
    # Low acceptance circuit breaker still applies and probes periodically.
    policy.on_step_retired(5, 5, (1,) * 128)
    assert policy.acceptance_ema == 0.0
    assert policy.decide_draft_k(6, 128, dfly_cap) == 0
    assert policy.decide_draft_k(12, 128, dfly_cap) == 0
    assert policy.decide_draft_k(13, 128, dfly_cap) == 5


def accept(kind, drafts, targets, *, finished=None, budget=None, eos=None):
    b, k = drafts.shape
    finished = (
        torch.zeros(b, dtype=torch.bool) if finished is None else finished
    )
    budget = (
        torch.full((b,), k + 1, dtype=torch.int32) if budget is None else budget
    )
    scores = F.one_hot(targets, 24).to(torch.float32)
    args = dict(
        row_finished_mask=finished, remaining_budget=budget, eos_token_ids=eos
    )
    if kind == "greedy":
        return greedy_chain_accept(drafts, scores, **args)
    return stochastic_chain_accept(
        drafts,
        F.one_hot(drafts, 24).to(torch.float32),
        scores,
        uniform_samples=torch.full((b, k + 1), 0.5),
        **args,
    )


@pytest.mark.parametrize("kind", ["greedy", "stochastic"])
@pytest.mark.parametrize("k", [0, 1, 3, 15])
@pytest.mark.parametrize("b", [1, 8, 32, 128])
def test_full_acceptance_shape_matrix(kind, k, b, monkeypatch):
    targets = torch.arange(k + 1).expand(b, -1)
    drafts = targets[:, :k].clone()

    def no_scalar(*args, **kwargs):
        pytest.fail("acceptance attempted host tensor readback")

    with monkeypatch.context() as m:
        for name in ("item", "tolist", "cpu", "numpy"):
            m.setattr(torch.Tensor, name, no_scalar)
        acc = accept(kind, drafts, targets)
    assert torch.equal(acc.tokens, targets)
    assert torch.equal(acc.counts, torch.full((b,), k + 1, dtype=torch.int64))
    assert acc.tokens.dtype == acc.counts.dtype == torch.int64


@pytest.mark.parametrize("kind", ["greedy", "stochastic"])
@pytest.mark.parametrize("k", [1, 3, 15])
def test_every_rejection_position(kind, k):
    targets = torch.arange(k + 1).repeat(k + 1, 1)
    drafts = targets[:, :k].clone()
    for j in range(k):
        drafts[j, j:] = 22
    acc = accept(kind, drafts, targets)
    assert acc.counts.tolist() == list(range(1, k + 2))
    for row, count in enumerate(acc.counts):
        assert torch.equal(acc.tokens[row, :count], targets[row, :count])
        assert (acc.tokens[row, count:] == -1).all()


@pytest.mark.parametrize("kind", ["greedy", "stochastic"])
@pytest.mark.parametrize("k", [0, 1, 3, 15])
def test_eos_budget_and_finished_masks(kind, k):
    targets = torch.arange(k + 1).repeat(6, 1)
    drafts = targets[:, :k].clone()
    budget = torch.tensor([k + 1, 1, 0, k + 1, k + 1, k + 1], dtype=torch.int32)
    flags = torch.tensor([False, False, False, True, False, False])
    eos_position = min(k, 2)
    targets[4, eos_position] = 20
    targets[5, 0] = 21
    drafts[4] = targets[4, :k]
    drafts[5] = targets[5, :k]
    acc = accept(
        kind, drafts, targets, budget=budget, finished=flags, eos=(20, 21)
    )
    assert acc.counts.tolist() == [k + 1, 1, 0, 0, eos_position + 1, 1]
    assert (acc.tokens[2:4] == -1).all()
    assert acc.tokens[4, eos_position] == 20
    assert (acc.tokens[4, eos_position + 1 :] == -1).all()


@pytest.mark.parametrize("k", [0, 1, 3, 15])
def test_empty_rank(k):
    for kind in ("greedy", "stochastic"):
        acc = accept(
            kind,
            torch.empty((0, k), dtype=torch.int64),
            torch.empty((0, k + 1), dtype=torch.int64),
        )
        assert acc.tokens.shape == (0, k + 1)
        assert acc.counts.shape == (0,)


def test_rejection_sampling_distribution_and_fp32_normalization():
    # A distribution test, not a performance benchmark. Fixed independent draws.
    generator = torch.Generator().manual_seed(319)
    n = 30000
    q = torch.tensor([0.75, 0.25, 0.0], dtype=torch.float32)
    p = torch.tensor([0.125, 0.375, 0.5], dtype=torch.float32)
    drafts = torch.multinomial(q, n, replacement=True, generator=generator)[
        :, None
    ]
    result = stochastic_chain_accept(
        drafts,
        q.expand(n, 1, 3).to(torch.bfloat16),
        p.expand(n, 2, 3).to(torch.bfloat16),
        uniform_samples=torch.rand((n, 2), generator=generator),
        row_finished_mask=torch.zeros(n, dtype=torch.bool),
        remaining_budget=torch.ones(n, dtype=torch.int32),
    )
    empirical = torch.bincount(result.tokens[:, 0], minlength=3) / n
    assert torch.allclose(empirical, p, atol=0.012, rtol=0)


def test_invalid_sampling_inputs_fail_loud():
    drafts = torch.zeros((1, 1), dtype=torch.int64)
    args = dict(
        row_finished_mask=torch.tensor([False]),
        remaining_budget=torch.tensor([2], dtype=torch.int32),
        uniform_samples=torch.tensor([[0.5, 0.5]]),
    )
    with pytest.raises(RuntimeError, match="probability mass"):
        stochastic_chain_accept(
            drafts, torch.zeros((1, 1, 2)), torch.ones((1, 2, 2)), **args
        )
    with pytest.raises(RuntimeError, match="zero proposal"):
        stochastic_chain_accept(
            drafts, torch.tensor([[[0.0, 1.0]]]), torch.ones((1, 2, 2)), **args
        )
    with pytest.raises(ValueError, match="int64"):
        greedy_chain_accept(
            drafts.int(),
            torch.ones((1, 2, 2)),
            row_finished_mask=args["row_finished_mask"],
            remaining_budget=args["remaining_budget"],
        )


def test_sampling_zero_mass_suffix_and_near_one_uniform():
    probs = torch.tensor([[[0.25, 0.75, 0.0], [0.25, 0.75, 0.0]]])
    result = stochastic_chain_accept(
        torch.tensor([[0]]),
        probs[:, :1],
        probs,
        uniform_samples=torch.tensor([[0.5, 1 - 1e-12]], dtype=torch.float64),
        row_finished_mask=torch.tensor([False]),
        remaining_budget=torch.tensor([2], dtype=torch.int32),
    )
    assert result.tokens.tolist() == [[0, 1]]


def test_event_ring_fifo_and_cancelled_task_error():
    channel = DecodeRoundAsyncChannel()
    first = Event()
    cancelled = Future()
    cancelled.cancel()
    channel.record_offload_events(
        step_id=1, batch_key=(0,), row_epochs=(0,), primary_event=first
    )
    channel.record_offload_events(
        step_id=2,
        batch_key=(1,),
        row_epochs=(1,),
        primary_event=Event(True),
        tasks=(cancelled,),
    )
    assert channel.poll_retired_offloads() == ()
    first.ready = True
    assert [r.step_id for r in channel.poll_retired_offloads()] == [1, 2]
    assert channel.is_row_epoch_reclaimable(0)
    assert not channel.is_row_epoch_reclaimable(1)
    assert len(channel.take_deferred_wait_errors()) == 1


def state_for(b, *, budget=32, ctx=63, eos=()):
    return DecodeTensorState(
        tuple(range(b)),
        tuple(range(100, 100 + b)),
        torch.full((b,), ctx, dtype=torch.int32),
        torch.full((b,), budget, dtype=torch.int32),
        torch.zeros(b, dtype=torch.bool),
        torch.zeros(b, dtype=torch.int64),
        eos_token_ids=eos,
    )


def plan_for(state, step, k):
    ctx = tuple(state.cache_seqlens.tolist())
    budgets = tuple((state.cache_seqlens + state.remaining_budget).tolist())
    return DecodeStepPlan(
        step,
        k,
        k + 1,
        k + 1,
        state.batch_key,
        state.row_epochs,
        ctx,
        budgets,
        budgets,
    )


def compact(state, permutation, *, batch_key, row_epochs):
    return replace(
        state,
        batch_key=batch_key,
        row_epochs=row_epochs,
        cache_seqlens=state.cache_seqlens[permutation],
        remaining_budget=state.remaining_budget[permutation],
        row_finished_mask=state.row_finished_mask[permutation],
        last_tokens=state.last_tokens[permutation],
        hidden_taps={
            key: value[permutation] for key, value in state.hidden_taps.items()
        },
    )


class EventFactory:
    def __init__(self):
        self.events = []
        self.reads = 0

    def __call__(self, acc, flags):
        def readback():
            assert events.forward_event.ready and events.readback_event.ready
            self.reads += 1
            return tuple(acc.counts.tolist()), tuple(flags.tolist())

        events = StepEvents(Event(), Event(), readback)
        self.events.append(events)
        return events

    def ready(self, index=-1):
        self.events[index].forward_event.ready = True
        self.events[index].readback_event.ready = True


class ChainAlgorithm:
    name = "test-chain"

    def __init__(self, k):
        self.capability = SpecCapability(k)
        self.calls = []

    def load(self, engine, draft_path, cfg):
        pass

    def on_prefill(self, view, hidden_taps, first_tokens):
        pass

    def propose(self, view, hidden_taps, last_tokens):
        self.calls.append(("propose", view.draft_k))
        return SpecDraftPlan(
            view.draft_k,
            torch.zeros(
                (len(view.plan.batch_key), view.draft_k), dtype=torch.int64
            ),
        )

    def accept(self, proposal, verify, view):
        self.calls.append(("accept", proposal.draft_k))
        return greedy_chain_accept(
            proposal.tokens,
            verify.logits,
            row_finished_mask=view.state.row_finished_mask,
            remaining_budget=view.state.remaining_budget,
            eos_token_ids=view.state.eos_token_ids,
        )

    def on_commit(self, view, acc, verify):
        self.calls.append(("commit", view.draft_k))

    def on_sequences_finished(self, ids):
        pass

    def on_sequences_evicted(self, ids):
        pass

    def on_sequences_resumed(self, view, hidden_taps):
        pass

    def stats(self):
        return {}


def verify_all(view, proposal):
    return SpecVerifyResult(
        F.one_hot(
            torch.zeros(
                (len(view.plan.batch_key), view.draft_k + 1), dtype=torch.int64
            ),
            4,
        ).float(),
        {},
    )


@pytest.mark.parametrize("b", [0, 1, 8, 32, 128])
def test_vanilla_single_forward_and_nonblocking_harvest(b):
    state, events, calls = state_for(b), EventFactory(), []

    def forward(view):
        calls.append(view)
        return SpecAcceptResult(
            torch.ones((b, 1), dtype=torch.int64),
            torch.ones(b, dtype=torch.int64),
        )

    executor = VanillaDecodeStepExecutor(
        state=state,
        forward_fn=forward,
        compact_fn=compact,
        event_factory=events,
    )
    assert isinstance(executor, DecodeStepExecutor)
    plan = plan_for(state, 0, 0)
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    assert len(calls) == 1
    assert executor.harvest_retired_step(outcome) is None
    events.events[0].forward_event.ready = True
    assert executor.harvest_retired_step(outcome) is None
    assert events.reads == 0
    events.ready()
    retired = executor.harvest_retired_step(outcome)
    assert retired.retired_token_counts == (1,) * b
    assert executor.state.cache_seqlens.dtype == torch.int32
    with pytest.raises(ValueError, match="unknown"):
        executor.harvest_retired_step(outcome)


@pytest.mark.parametrize("k", [1, 3, 15])
def test_spec_adapter_single_verify_and_policy_zero(k):
    state, events, algorithm = state_for(8), EventFactory(), ChainAlgorithm(k)
    calls = []

    def verify(view, proposal):
        calls.append(view.draft_k)
        return verify_all(view, proposal)

    policy = AdaptiveSpecSchedulingPolicy(
        concurrency_shoulder=2, disable_concurrency=4
    )
    executor = SpeculativeDecodeStepExecutor(
        algorithm=algorithm,
        policy=policy,
        state=state,
        verify_forward_fn=verify,
        compact_fn=compact,
        event_factory=events,
        model_name="test-model",
        has_linear_attention_state=False,
    )
    plan = plan_for(state, 0, k)
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    assert calls == [0]
    assert algorithm.calls == [("propose", 0), ("accept", 0), ("commit", 0)]
    assert outcome.device_token_counts.tolist() == [1] * 8
    events.ready()
    executor.harvest_retired_step(outcome)
    executor.gather_compact_state(
        torch.tensor([0]), batch_key=(0,), row_epochs=(100,)
    )
    plan = plan_for(executor.state, 1, k)
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    assert calls == [0, k]
    assert outcome.device_token_counts.tolist() == [k + 1]


def test_identity_prepared_state_and_compaction_guards():
    state, events = state_for(2), EventFactory()
    executor = VanillaDecodeStepExecutor(
        state=state,
        forward_fn=lambda view: SpecAcceptResult(
            torch.zeros((2, 1), dtype=torch.int64),
            torch.ones(2, dtype=torch.int64),
        ),
        compact_fn=compact,
        event_factory=events,
    )
    plan = plan_for(state, 0, 0)
    for changed in (
        replace(plan, batch_key=(2, 3)),
        replace(plan, row_epochs=(110, 111)),
    ):
        with pytest.raises(ValueError, match="mismatch"):
            executor.prepare_step(changed)
    with pytest.raises(ValueError, match="mismatch"):
        executor.gather_compact_state(
            torch.tensor([0, 1]), batch_key=(0, 1), row_epochs=(101, 100)
        )
    with pytest.raises(RuntimeError, match="permutation"):
        executor.gather_compact_state(
            torch.tensor([1, 0]), batch_key=(0, 1), row_epochs=(100, 101)
        )
    prepared = executor.prepare_step(plan)
    with pytest.raises(RuntimeError, match="prepared"):
        executor.gather_compact_state(
            torch.tensor([0]), batch_key=(0,), row_epochs=(100,)
        )
    with pytest.raises(ValueError, match="prepared"):
        executor.launch_step(replace(plan, step_id=1), prepared)
    outcome = executor.launch_step(plan, prepared)
    with pytest.raises(ValueError, match="prepared"):
        executor.launch_step(plan, prepared)
    # Pending readback belongs to its captured identities, not current live rows.
    executor.gather_compact_state(
        torch.tensor([1]), batch_key=(1,), row_epochs=(101,)
    )
    with pytest.raises(ValueError, match="mismatched"):
        executor.harvest_retired_step(replace(outcome, row_epochs=(9, 9)))
    events.ready()
    assert executor.harvest_retired_step(outcome).batch_key == (0, 1)


@pytest.mark.parametrize("k", [1, 3, 15])
@pytest.mark.parametrize("page_size", [16, 64])
def test_multistep_variable_acceptance_page_accounting_and_dual_retirement(
    k, page_size
):
    profile = HostKVModelProfile(1, 1, 8, page_size=page_size)
    state = state_for(8, ctx=profile.page_size - 1, eos=(3,))
    state = replace(
        state,
        remaining_budget=torch.tensor(
            [1, 3, 5, 9, 13, 17, 21, 25], dtype=torch.int32
        ),
    )
    algorithm, events, channel = (
        ChainAlgorithm(k),
        EventFactory(),
        DecodeRoundAsyncChannel(),
    )
    calls = []
    observed_counts = set()
    mapped = [{key: 1 for key in state.batch_key} for _ in range(2)]

    def verify(view, proposal):
        calls.append(view)
        targets = torch.zeros(
            (len(view.plan.batch_key), view.draft_k + 1), dtype=torch.int64
        )
        for row, key in enumerate(view.plan.batch_key):
            count = 1 + (key * view.draft_k // 7 + view.plan.step_id) % (
                view.draft_k + 1
            )
            if count <= view.draft_k:
                targets[row, count - 1] = 1
            if key == 5 and view.plan.step_id == 1:
                targets[row, min(1, view.draft_k)] = 3
            expected = clamped_verify_write_width(
                view.draft_k,
                int(view.state.cache_seqlens[row]),
                int(
                    view.state.cache_seqlens[row]
                    + view.state.remaining_budget[row]
                ),
            )
            if view.state.row_finished_mask[row]:
                expected = 0
            assert int(view.write_widths[row]) == expected
            assert int(view.write_mask[row].sum()) == expected
        return SpecVerifyResult(F.one_hot(targets, 4).float(), {})

    executor = SpeculativeDecodeStepExecutor(
        algorithm=algorithm,
        policy=AdaptiveSpecSchedulingPolicy(acceptance_threshold=0),
        state=state,
        verify_forward_fn=verify,
        compact_fn=compact,
        event_factory=events,
        model_name="test-model",
        has_linear_attention_state=False,
    )
    pending = []
    for step in range(40):
        if not executor.state.batch_key:
            break
        state = executor.state
        plan = plan_for(state, step, k)
        for pool in mapped:
            for key, endpoint in zip(
                plan.batch_key, plan.write_right_endpoints
            ):
                pool[key] += required_new_logical_pages(
                    endpoint, pool[key], profile.page_size
                )
                assert (
                    pool[key]
                    == (endpoint + profile.page_size - 1) // profile.page_size
                )
        outcome = executor.launch_step(plan, executor.prepare_step(plan))
        pending.append(outcome)
        assert executor.harvest_retired_step(outcome) is None
        # Launch t+1 before retiring t; logical completion must mask that row.
        if len(pending) > 1:
            old = pending.pop(0)
            old.readback_handle.forward_event.ready = (
                old.readback_handle.readback_event.ready
            ) = True
            retired = executor.harvest_retired_step(old)
            observed_counts.update(retired.retired_token_counts)
            p, a = Event(True), Event()
            channel.record_offload_events(
                step_id=retired.step_id,
                batch_key=retired.batch_key,
                row_epochs=retired.row_epochs,
                primary_event=p,
                aux_event=a,
                keepalive_tensors=(old.device_tokens,),
            )
            assert channel.poll_retired_offloads() == ()
            assert all(
                not channel.is_row_epoch_reclaimable(epoch)
                for epoch in retired.row_epochs
            )
            a.ready = True
            assert len(channel.poll_retired_offloads()) == 1
        # Reclaim only after the latest forward retires; pinned readback may lag.
        outcome.forward_handle.ready = True
        # Only rows already finished before this launch have their last write
        # retired above. Newly finished rows still need this step's offload.
        keep = [
            i
            for i, flag in enumerate(state.row_finished_mask.tolist())
            if not flag
        ]
        for i, epoch in enumerate(state.row_epochs):
            if i not in keep:
                assert channel.is_row_epoch_reclaimable(
                    epoch, forward_event=outcome.forward_handle
                )
        executor.gather_compact_state(
            torch.tensor(keep, dtype=torch.int64),
            batch_key=tuple(state.batch_key[i] for i in keep),
            row_epochs=tuple(state.row_epochs[i] for i in keep),
        )
    assert executor.state.batch_key == ()
    assert len(calls) > 1
    for outcome in pending:
        outcome.readback_handle.forward_event.ready = (
            outcome.readback_handle.readback_event.ready
        ) = True
        retired = executor.harvest_retired_step(outcome)
        observed_counts.update(retired.retired_token_counts)
        channel.record_offload_events(
            step_id=retired.step_id,
            batch_key=retired.batch_key,
            row_epochs=retired.row_epochs,
            primary_event=Event(True),
            aux_event=Event(True),
        )
        assert len(channel.poll_retired_offloads()) == 1
    assert 1 in observed_counts
    assert max(observed_counts) == k + 1
    assert len(algorithm.calls) == 3 * len(calls)
    assert not channel.has_pending_offload_slots()
    channel.reset_round()


def test_composition_factories_unknown_algorithm_and_capability(monkeypatch):
    from batchgen.worker.engine import composition_root

    assert (
        composition_root.create_decode_step_executor
        is composition.create_decode_step_executor
    )
    assert (
        composition_root.create_spec_scheduling_policy
        is composition.create_spec_scheduling_policy
    )
    assert (
        composition_root.list_spec_algorithms
        is composition.list_spec_algorithms
    )
    monkeypatch.setattr(composition, "_ALGORITHMS", {})
    composition.register_spec_algorithm("test-chain", lambda: ChainAlgorithm(3))
    assert composition_root.list_spec_algorithms() == ("test-chain",)
    assert (
        composition.create_spec_algorithm("test-chain").capability.max_draft_k
        == 3
    )
    with pytest.raises(ValueError, match="already registered"):
        composition.register_spec_algorithm(
            "test-chain", lambda: ChainAlgorithm(3)
        )
    with pytest.raises(KeyError, match="unknown"):
        composition_root.create_decode_step_executor(algorithm="missing")
    composition.register_spec_algorithm("invalid", lambda: object())
    with pytest.raises(TypeError, match="invalid"):
        composition.create_spec_algorithm("invalid")
    with pytest.raises(UnsupportedSpecModelError, match="checkpoint"):
        composition_root.create_decode_step_executor(
            algorithm="test-chain",
            state=state_for(1),
            verify_forward_fn=verify_all,
            compact_fn=compact,
            event_factory=EventFactory(),
            model_name="recurrent-test-model",
            has_linear_attention_state=True,
        )


def test_speculative_modules_declare_contracts_and_no_forbidden_imports_or_sync():
    root = Path(__file__).resolve().parents[2] / "batchgen"
    for path in (root / "speculative").glob("*.py"):
        tree = ast.parse(path.read_text())
        contracts = [
            node.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(t, ast.Name) and t.id == "MODULE_CONTRACT"
                for t in node.targets
            )
        ]
        assert len(contracts) == 1
        assert set(ast.literal_eval(contracts[0])) == {
            "purpose",
            "state_lifetime",
            "owned_mutable_state",
            "allowed_collaborators",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith(
                    ("batchgen.worker", "batchgen.scheduler", "batchgen.server")
                )
            if isinstance(node, ast.Call) and isinstance(
                node.func, ast.Attribute
            ):
                assert node.func.attr not in {
                    "synchronize",
                    "wait",
                    "item",
                    "tolist",
                    "cpu",
                    "numpy",
                }
    # Only the composition root wires speculative providers into the worker.
    provider_imports = set()
    for path in (root / "worker").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                modules = (node.module or "",)
            elif isinstance(node, ast.Import):
                modules = (alias.name for alias in node.names)
            else:
                continue
            for module in modules:
                if module.startswith("batchgen.speculative"):
                    provider_imports.add((path, module))
    composition_root = root / "worker" / "engine" / "composition_root.py"
    assert provider_imports == {
        (composition_root, "batchgen.speculative.composition"),
        (composition_root, "batchgen.speculative.serving"),
    }


@pytest.mark.parametrize(
    "fault", ["event", "count", "dtype", "compact", "readback"]
)
def test_backend_failure_poisoning(fault):
    state, events = state_for(1), EventFactory()

    def forward(view):
        return SpecAcceptResult(
            torch.tensor(
                [[1]], dtype=torch.int32 if fault == "dtype" else torch.int64
            ),
            torch.tensor([0 if fault == "count" else 1]),
        )

    def event_factory(acc, flags):
        if fault == "event":
            return StepEvents(None, Event(), lambda: ((1,), (False,)))
        if fault == "readback":
            return StepEvents(
                Event(True), Event(True), lambda: ((2,), (False,))
            )
        return events(acc, flags)

    def compact_fn(state, permutation, **kwargs):
        if fault == "compact":
            raise RuntimeError("partial compact failure")
        return compact(state, permutation, **kwargs)

    executor = VanillaDecodeStepExecutor(
        state=state,
        forward_fn=forward,
        compact_fn=compact_fn,
        event_factory=event_factory,
    )
    plan = plan_for(state, 0, 0)
    if fault in ("event", "count", "dtype"):
        with pytest.raises((ValueError, RuntimeError)):
            executor.launch_step(plan, executor.prepare_step(plan))
    else:
        outcome = executor.launch_step(plan, executor.prepare_step(plan))
        with pytest.raises((ValueError, RuntimeError)):
            if fault == "compact":
                executor.gather_compact_state(
                    torch.tensor([0]), batch_key=(0,), row_epochs=(100,)
                )
            else:
                executor.harvest_retired_step(outcome)
    with pytest.raises(RuntimeError, match="failed"):
        executor.prepare_step(plan_for(executor.state, 1, 0))


def test_retirement_is_ordered_and_write_caps_are_enforced():
    state, events, algorithm = state_for(2), EventFactory(), ChainAlgorithm(3)
    state = replace(
        state, remaining_budget=torch.tensor([1, 20], dtype=torch.int32)
    )
    executor = SpeculativeDecodeStepExecutor(
        algorithm=algorithm,
        policy=AdaptiveSpecSchedulingPolicy(),
        state=state,
        verify_forward_fn=verify_all,
        compact_fn=compact,
        event_factory=events,
        model_name="test-model",
        has_linear_attention_state=False,
    )
    outcomes = []
    for step in range(2):
        plan = replace(
            plan_for(executor.state, step, 3),
            step_advance_cap=2,
            verify_write_width_cap=2,
        )
        prepared = executor.prepare_step(plan)
        assert prepared.view.write_widths.tolist() == (
            [1, 2] if step == 0 else [0, 2]
        )
        outcomes.append(executor.launch_step(plan, prepared))
    events.ready(1)
    assert executor.harvest_retired_step(outcomes[1]) is None
    events.ready(0)
    assert executor.harvest_retired_step(outcomes[0]).retired_token_counts == (
        1,
        2,
    )
    assert executor.harvest_retired_step(outcomes[1]).retired_token_counts == (
        0,
        2,
    )
    assert executor.state.row_finished_mask.tolist() == [True, False]


@pytest.mark.parametrize(
    "fault",
    [
        "draft_depth",
        "proposal_dtype",
        "tree",
        "verify_width",
        "hidden_layers",
        "policy",
    ],
)
def test_spec_backend_invalid_contracts_fail_loud(fault):
    algorithm = ChainAlgorithm(3)
    if fault == "hidden_layers":
        algorithm.capability = SpecCapability(
            3, requires_hidden_states=True, hidden_state_layers=(2,)
        )
    original = algorithm.propose

    def propose(view, taps, last):
        proposal = original(view, taps, last)
        if fault == "draft_depth":
            return replace(proposal, draft_k=2)
        if fault == "proposal_dtype":
            return replace(proposal, tokens=proposal.tokens.int())
        if fault == "tree":
            return replace(
                proposal, tree_parents=torch.zeros_like(proposal.tokens)
            )
        return proposal

    algorithm.propose = propose

    def verify(view, proposal):
        result = verify_all(view, proposal)
        return (
            replace(result, logits=result.logits[:, :1])
            if fault == "verify_width"
            else result
        )

    policy = AdaptiveSpecSchedulingPolicy()
    if fault == "policy":
        policy.decide_draft_k = lambda *args: 99
    executor = SpeculativeDecodeStepExecutor(
        algorithm=algorithm,
        policy=policy,
        state=state_for(1),
        verify_forward_fn=verify,
        compact_fn=compact,
        event_factory=EventFactory(),
        model_name="test-model",
        has_linear_attention_state=False,
    )
    plan = plan_for(executor.state, 0, 3)
    with pytest.raises(ValueError):
        executor.launch_step(plan, executor.prepare_step(plan))


def test_factory_discovery_remains_importable_without_torch():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name == 'torch' or name.startswith('torch.'):
        raise AssertionError('factory discovery must not import torch')
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from batchgen.worker.engine.composition_root import list_spec_algorithms, create_spec_scheduling_policy, create_decode_step_executor
assert list_spec_algorithms() == ('dflash', 'dfly', 'dspark', 'eagle3', 'mtp')
create_spec_scheduling_policy()
try:
    create_decode_step_executor(algorithm='unknown')
except KeyError:
    pass
else:
    raise AssertionError('unknown provider must be refused')
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=15
    )
    assert result.returncode == 0, result.stderr


def test_final_verify_masks_page_overflow_before_lookup_and_host_append(monkeypatch):
    from batchgen.contracts.decode_step import DecodeAdmissionConfig
    from batchgen.models.spec_verify_contexts import BoundedVerifyWriter
    from tests.kv_cache.test_multi_token_decode_kv_write import (
        GPU_GLOBALS,
        _copy_captured,
        _inputs,
        _manager,
    )

    batch, width, budget = 32, 7, 5184
    contexts = (5180, 5183) + (5177,) * (batch - 2)
    admission = DecodeAdmissionConfig(64, width, crossing_reserve_pages=1)
    pages = admission.initial_pages(contexts[0], budget)
    assert pages == 81
    assert admission.additional_pages(5187, pages, budget) == 0
    plan = DecodeStepPlan(
        0, width - 1, width, width, tuple(range(batch)), tuple(range(100, 100 + batch)),
        contexts, (budget,) * batch, (pages * 64,) * batch,
    )
    assert plan.write_right_endpoints == (budget,) * batch
    # Serving includes the sampled anchor in host context but not in KV.
    starts = tuple(ctx - 1 for ctx in contexts)
    counts = tuple(budget - ctx for ctx in contexts)
    state = replace(
        state_for(batch), cache_seqlens=torch.tensor(starts, dtype=torch.int32),
        remaining_budget=torch.tensor(counts, dtype=torch.int32),
    )
    manager = _manager("mla", batch)
    slots = torch.arange(batch, dtype=torch.int32)
    table = torch.full((batch, pages), -1, dtype=torch.int32)
    table[:, -1] = slots
    manager._gpu_page_table_manager.gpu_table = table
    k, _, _ = _inputs("mla", batch, width)

    def write(**call):
        expected = [[row] * count + [-1] * (width - count) for row, count in enumerate(counts)]
        assert call["slot_indices"].view(batch, width).tolist() == expected
        assert call["token_indices"].view(batch, width)[0, :4].tolist() == list(range(5179, 5183))
        _copy_captured(call)

    monkeypatch.setitem(GPU_GLOBALS, "run_paged_kv_token_update_fused", write)
    appends = []
    offload = composition.AcceptedKVOffload(
        positions=dict(enumerate(starts)), append=lambda **kw: appends.append(kw) or {},
        record_events=lambda **kw: None,
    )

    def verify(view, proposal):
        assert view.write_widths.tolist() == list(counts)
        offload.begin(view)
        BoundedVerifyWriter(view, manager, None, offload.capture).write(1, k)
        return verify_all(view, proposal)

    events = EventFactory()
    executor = SpeculativeDecodeStepExecutor(
        algorithm=ChainAlgorithm(6), policy=AdaptiveSpecSchedulingPolicy(),
        state=state, verify_forward_fn=verify, compact_fn=compact, event_factory=events,
        model_name="test-model", has_linear_attention_state=False, retire_fn=offload.retire,
    )
    outcome = executor.launch_step(plan, executor.prepare_step(plan))
    events.ready()
    assert executor.harvest_retired_step(outcome).retired_token_counts == counts
    assert len(appends[0]["primary_entries"]) == 1
    assert appends[0]["raw_start_positions"] == starts
    assert appends[0]["token_counts"] == counts
