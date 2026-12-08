"""CPU parity for batched verification bookkeeping and native greedy proposals."""
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.speculative.algorithms.common import AlgorithmBase
from batchgen.speculative.vanilla_adapter import VanillaDecodeStepExecutor
from tests.speculative.test_stage1_event_ring_and_adapters import plan_for, state_for
from tests.speculative.test_stage5_algorithms import build, prime, make_view, make_state


@pytest.mark.parametrize("initial", [False, True])
@pytest.mark.parametrize("counts", [[0, 1, 4, 0, 2], [0]*5, [4]*5, []])
def test_save_taps_preserves_per_row_reference(monkeypatch, initial, counts):
    algo = AlgorithmBase()
    ids = tuple(10 + i for i in range(len(counts)))
    epochs = tuple(100 + i for i in range(len(counts)))
    counts = torch.tensor(counts, dtype=torch.int64)
    view = SimpleNamespace(state=SimpleNamespace(batch_key=ids, row_epochs=epochs))
    taps = {l: torch.randn(len(ids), 4, 7) for l in (2, 9)}
    algo._rows = {seq: (0, {l: torch.randn(7) for l in taps}) for seq in ids}
    expected = {
        seq: (epoch, {l: x[row, max(int(counts[row])-1, 0)].clone()
                     if initial or counts[row] > 0 else algo._rows[seq][1][l].clone()
                     for l, x in taps.items()})
        for row, (seq, epoch) in enumerate(zip(ids, epochs))
    }
    where = Mock(wraps=torch.where)
    monkeypatch.setattr(torch, "where", where)
    algo._save_taps(view, taps, counts, initial=initial)
    assert where.call_count == (len(taps) if ids and not initial else 0)
    for seq in ids:
        assert algo._rows[seq][0] == expected[seq][0]
        for l in taps:
            torch.testing.assert_close(algo._rows[seq][1][l], expected[seq][1][l], rtol=0, atol=0)


@pytest.mark.parametrize("row", [0, 1])
@pytest.mark.parametrize("field,message", [("ctx_upper", "context exceeds"),
                                           ("kv_token_budgets", "budget exceeds")])
def test_prepare_step_batched_bounds_catch_every_row(row, field, message):
    state = state_for(2)
    plan = plan_for(state, 0, 0)
    bounds = list(getattr(plan, field))
    bounds[row] -= 1
    plan = replace(plan, **{field: tuple(bounds)})
    executor = VanillaDecodeStepExecutor(state=state, forward_fn=Mock(), compact_fn=Mock(), event_factory=Mock())
    with pytest.raises(RuntimeError, match=message):
        executor.prepare_step(plan)


def test_prepare_step_batches_assertions_and_preserves_error_order(monkeypatch):
    state = state_for(2)
    plan = plan_for(state, 0, 0)
    executor = VanillaDecodeStepExecutor(state=state, forward_fn=Mock(), compact_fn=Mock(), event_factory=Mock())
    check = Mock(wraps=torch._assert_async)
    monkeypatch.setattr(torch, "_assert_async", check)
    prepared = executor.prepare_step(plan)
    assert check.call_count == 3  # Two bounds plus the existing int32 endpoint check.
    torch.testing.assert_close(prepared.view.write_widths, state.remaining_budget.clamp(max=1))
    executor._prepared = None
    ctx, budgets = list(plan.ctx_upper), list(plan.kv_token_budgets)
    budgets[0] -= 1
    ctx[1] -= 1
    with pytest.raises(RuntimeError, match="budget exceeds"):
        executor.prepare_step(replace(plan, ctx_upper=tuple(ctx), kv_token_budgets=tuple(budgets)))


@pytest.mark.parametrize("sampling", ["greedy", "stochastic"])
def test_dfly_native_greedy_skips_full_logits_and_probabilities(monkeypatch, sampling):
    algorithm, engine = build("dfly", sampling=sampling)
    state = make_state(algorithm.cfg)
    prime(algorithm, state)
    view = make_view(state, 3)
    original = algorithm.target_lm_head
    greedy = Mock(side_effect=lambda x: original(x).argmax(-1))
    algorithm.target_greedy_lm_head = greedy
    if sampling == "greedy":
        algorithm.target_lm_head = Mock(side_effect=AssertionError("full logits requested"))
        monkeypatch.setattr(algorithm, "_probabilities", Mock(side_effect=AssertionError("probabilities requested")))
    else:
        algorithm.target_greedy_lm_head = Mock(side_effect=AssertionError("greedy used for stochastic"))
    proposal = algorithm.propose(view, state.hidden_taps, state.last_tokens)
    assert proposal.tokens.shape == (3, 3)
    assert algorithm.stats()["confidence"].shape == (3, 3)
    if sampling == "greedy":
        assert greedy.call_count == 3 and proposal.draft_probs is None
        # Compare the full proposal, including recurrent hidden correction.
        reference, _ = build("dfly", sampling="greedy")
        prime(reference, state)
        expected = reference.propose(view, state.hidden_taps, state.last_tokens)
        torch.testing.assert_close(proposal.tokens, expected.tokens, rtol=0, atol=0)
        torch.testing.assert_close(algorithm._confidence, reference._confidence, rtol=0, atol=0)
    else:
        assert proposal.draft_probs.shape == (3, 3, algorithm.cfg.vocab_size)


def test_target_engine_preserves_greedy_model_seam():
    from batchgen.speculative.composition import target_engine
    greedy = Mock()
    target = dict(embed_tokens=Mock(), lm_head=Mock(), greedy_lm_head=greedy,
                  has_linear_attention_state=False)
    engine = target_engine(target, model_name="test", device="cpu", dtype=torch.float32, bindings={})
    assert engine.target_greedy_lm_head is greedy


def test_inference_mode_preserves_versioned_write_metadata():
    with torch.inference_mode():
        state = state_for(2)
        assert not state.cache_seqlens.is_inference()
        executor = VanillaDecodeStepExecutor(state=state, forward_fn=Mock(), compact_fn=Mock(), event_factory=Mock())
        prepared = executor.prepare_step(plan_for(state, 0, 0))
        assert not prepared.view.write_widths.is_inference()
        before = state.cache_seqlens._version
        state.cache_seqlens.add_(1)
        assert state.cache_seqlens._version == before + 1
