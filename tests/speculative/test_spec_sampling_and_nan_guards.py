"""Vanilla distribution parity and fail-loud speculative logit validation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.composition_root import create_decode_step_executor
from batchgen.contracts.spec_algorithm import SpecDraftPlan, SpecVerifyResult
from batchgen.sampling import sample_tokens
from batchgen.speculative.accept import greedy_chain_accept
from batchgen.speculative.algorithms.common import AlgorithmBase
from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor
from tests.speculative.test_stage5_algorithms import (
    build,
    compact,
    cpu_only as cpu_only,
    events,
    make_state,
    make_view,
    prime,
    verified,
)


CORRUPT_ROWS = [
    pytest.param([float("nan"), 1.0], "NaN", id="nan"),
    pytest.param([float("inf"), 1.0], r"\+inf", id="positive-inf"),
    pytest.param([float("-inf"), float("-inf")], "finite", id="all-negative-inf"),
]


def algorithm_for(parameters=None, *, sampling="stochastic", vocab_size=2):
    algorithm = AlgorithmBase(sampling=sampling)
    algorithm.cfg = SimpleNamespace(vocab_size=vocab_size)
    algorithm.device = torch.device("cpu")
    algorithm.sampling_parameters = parameters
    return algorithm


def vanilla_distribution(logits, parameters, monkeypatch):
    """Capture the real vanilla sampler's final probabilities before its draw."""
    vocab = logits.shape[-1]
    flat = logits.reshape(-1, vocab)
    width = logits.shape[1] if logits.ndim == 3 else 1
    temperature, top_p, top_k = (p.repeat_interleave(width) for p in parameters)
    captured = []

    def capture(probs, num_samples):
        assert num_samples == 1
        captured.append(probs.clone())
        return probs.argmax(-1, keepdim=True)

    with monkeypatch.context() as oracle:
        oracle.setattr(torch, "multinomial", capture)
        tokens = sample_tokens(flat, temperature, top_p, top_k)
    expected = torch.zeros_like(flat).scatter(-1, tokens, 1)
    sampled = temperature > 0
    if sampled.any():
        assert len(captured) == 1
        expected[sampled] = captured[0]
    else:
        assert not captured
    return expected.reshape_as(logits)


def test_exact_top_p_tie_matches_vanilla(monkeypatch):
    logits = torch.tensor([[0.0, 0.0]])
    parameters = (torch.tensor([1.0]), torch.tensor([0.5]), torch.tensor([0]))
    actual = algorithm_for(parameters)._probabilities(logits)
    assert torch.equal(actual, torch.tensor([[0.5, 0.5]]))
    assert torch.equal(actual, vanilla_distribution(logits, parameters, monkeypatch))


@pytest.mark.parametrize("top_p", [0.0, 0.49, 0.5, 0.51, 0.9, 1.0])
@pytest.mark.parametrize("top_k", [0, 1, 2, 100])
@pytest.mark.parametrize("temperature", [0.0, 0.5, 1.0, 2.0])
@pytest.mark.parametrize("with_positions", [False, True], ids=["BV", "BMV"])
def test_distribution_matrix_matches_vanilla(
    monkeypatch, top_p, top_k, temperature, with_positions
):
    logits = torch.tensor([
        [0.0, 0.0, -torch.inf, -torch.inf],
        [3.0, -1.0, 2.0, 0.0],
        [-torch.inf, -2.0, 4.0, 4.0],
        [0.1, 0.4, 0.2, 0.3],
    ])
    if with_positions:
        logits = torch.stack((logits, logits.flip(-1), logits.roll(1, -1)), dim=1)
    parameters = (
        torch.full((4,), temperature), torch.full((4,), top_p),
        torch.full((4,), top_k, dtype=torch.int64),
    )
    actual = algorithm_for(parameters, vocab_size=4)._probabilities(logits)
    expected = vanilla_distribution(logits, parameters, monkeypatch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)
    torch.testing.assert_close(actual.sum(-1), torch.ones_like(actual[..., 0]))


@pytest.mark.parametrize("with_positions", [False, True])
@pytest.mark.parametrize("disabled_filters", [False, True])
def test_mixed_rows_match_vanilla(monkeypatch, with_positions, disabled_filters):
    logits = torch.tensor([
        [2.0, 2.0, 0.0, -1.0], [0.0, 0.0, -torch.inf, -torch.inf],
        [1.0, 3.0, 2.0, -1.0], [0.0, -1.0, 2.0, 1.0],
    ])
    if with_positions:
        logits = torch.stack((logits, logits.flip(-1)), dim=1)
    parameters = (
        torch.tensor([-1.0 if disabled_filters else 0.0, 1.0, 0.5, 2.0]),
        torch.tensor([0.0, 0.5, 0.8, 1.5 if disabled_filters else 1.0]),
        torch.tensor([1, -3 if disabled_filters else 0, 2, 0]),
    )
    actual = algorithm_for(parameters, vocab_size=4)._probabilities(logits)
    torch.testing.assert_close(
        actual, vanilla_distribution(logits, parameters, monkeypatch), rtol=0, atol=1e-6
    )


def test_greedy_temperature_never_overflows_softmax_inputs(monkeypatch):
    maximum = torch.finfo(torch.float32).max
    logits = torch.tensor([[maximum, -maximum], [-maximum, maximum], [0.0, 0.0]])
    parameters = (torch.tensor([0.0, -1.0, 1.0]), torch.ones(3), torch.zeros(3))
    softmax = torch.softmax

    def checked_softmax(scores, *args, **kwargs):
        assert not torch.isnan(scores).any()
        assert not torch.isposinf(scores).any()
        assert torch.isfinite(scores).any(-1).all()
        return softmax(scores, *args, **kwargs)

    monkeypatch.setattr(torch, "softmax", checked_softmax)
    actual = algorithm_for(parameters)._probabilities(logits)
    assert torch.equal(actual, torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]))


def greedy_accept(logits, *, finished=None, budget=None):
    batch, width, _ = logits.shape
    return greedy_chain_accept(
        torch.zeros((batch, width - 1), dtype=torch.int64), logits,
        row_finished_mask=torch.zeros(batch, dtype=torch.bool) if finished is None else finished,
        remaining_budget=torch.full((batch,), width, dtype=torch.int32) if budget is None else budget,
    )


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("position", [0, 1, "all"])
def test_greedy_accept_rejects_corrupt_active_logits(bad_row, message, position):
    logits = torch.tensor([[[2.0, 1.0], [2.0, 1.0]]])
    logits[0, slice(None) if position == "all" else position] = torch.tensor(bad_row)
    with pytest.raises(RuntimeError, match=message):
        greedy_accept(logits)


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("budget_dtype", [torch.int32, torch.int64])
def test_greedy_accept_ignores_inactive_logits(bad_row, message, budget_dtype):
    logits = torch.tensor([[bad_row, bad_row], [bad_row, bad_row], [[2.0, 1.0], bad_row]])
    result = greedy_accept(
        logits, finished=torch.tensor([True, False, False]),
        budget=torch.tensor([2, 0, 1], dtype=budget_dtype),
    )
    assert torch.equal(result.counts, torch.tensor([0, 0, 1]))
    assert torch.equal(result.tokens, torch.tensor([[-1, -1], [-1, -1], [0, -1]]))


def test_greedy_accept_allows_partial_negative_inf():
    result = greedy_chain_accept(
        torch.tensor([[1]]), torch.tensor([[[-torch.inf, 1.0], [2.0, -torch.inf]]]),
        row_finished_mask=torch.tensor([False]), remaining_budget=torch.tensor([2]),
    )
    assert torch.equal(result.tokens, torch.tensor([[1, 0]]))
    assert torch.equal(result.counts, torch.tensor([2]))


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("temperatures", [None, [1.0, 0.5], [0.0, 1.0]])
@pytest.mark.parametrize("bad_index", [0, 1])
@pytest.mark.parametrize("with_positions", [False, True])
def test_probabilities_reject_corrupt_active_logits(
    bad_row, message, temperatures, bad_index, with_positions
):
    parameters = None if temperatures is None else (
        torch.tensor(temperatures), torch.ones(2), torch.zeros(2, dtype=torch.int64)
    )
    logits = torch.ones(2, 2)
    logits[bad_index] = torch.tensor(bad_row)
    if with_positions:
        logits = logits[:, None].expand(-1, 3, -1)
    with pytest.raises(RuntimeError, match=message):
        algorithm_for(parameters)._probabilities(logits)


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("temperatures", [None, [0.0, 1.0, 0.5], [1.0, 0.5, 2.0]])
@pytest.mark.parametrize("with_positions", [False, True])
def test_probabilities_allow_masks_and_partial_negative_inf(
    bad_row, message, temperatures, with_positions
):
    parameters = None if temperatures is None else (
        torch.tensor(temperatures), torch.ones(3), torch.zeros(3, dtype=torch.int64)
    )
    logits = torch.tensor([[-torch.inf, 1.0], bad_row, [2.0, -torch.inf]])
    active = torch.tensor([True, False, True])
    if with_positions:
        logits = torch.stack((logits, torch.tensor([bad_row] * 3)), dim=1)
        active = torch.stack((active, torch.zeros(3, dtype=torch.bool)), dim=1)
    probs = algorithm_for(parameters)._probabilities(logits, active_mask=active)
    assert torch.isfinite(probs).all()
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
    assert torch.equal(probs[active], torch.tensor([[0.0, 1.0], [1.0, 0.0]]))


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("sampling", ["greedy", "stochastic"])
@pytest.mark.parametrize("with_positions", [False, True])
def test_sample_rejects_corrupt_draft_logits(bad_row, message, sampling, with_positions):
    logits = torch.tensor([bad_row])
    if with_positions:
        logits = logits[:, None]
    with pytest.raises(RuntimeError, match=message):
        algorithm_for(sampling=sampling)._sample(logits)


@pytest.mark.parametrize("sampling", ["greedy", "stochastic"])
@pytest.mark.parametrize("with_positions", [False, True])
def test_sample_allows_partial_negative_inf(sampling, with_positions):
    logits = torch.tensor([[-torch.inf, 1.0], [2.0, -torch.inf]])
    if with_positions:
        logits = logits[:, None]
    tokens, _ = algorithm_for(sampling=sampling)._sample(logits)
    assert torch.equal(tokens.reshape(-1), torch.tensor([1, 0]))


@pytest.mark.parametrize("sampling", ["greedy", "stochastic"])
@pytest.mark.parametrize("shape", [(0, 2), (0, 3, 2), (2, 0, 2)])
def test_sample_and_probabilities_handle_empty_batches(sampling, shape):
    algorithm = algorithm_for(sampling=sampling)
    algorithm.sampling_parameters = (
        torch.ones(shape[0]), torch.ones(shape[0]), torch.zeros(shape[0], dtype=torch.int64)
    )
    logits = torch.empty(shape)
    tokens, _ = algorithm._sample(logits)
    assert tokens.shape == shape[:-1]
    assert algorithm._probabilities(logits).shape == shape
    assert greedy_accept(torch.empty((0, 2, 2))).counts.shape == (0,)


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("mixed", [False, True])
def test_stochastic_accept_ignores_finished_and_budget_masked_logits(bad_row, message, mixed):
    parameters = (
        torch.tensor([0.0, 1.0, 0.0, 1.0]) if mixed else torch.ones(4),
        torch.ones(4), torch.zeros(4, dtype=torch.int64),
    )
    algorithm = algorithm_for(parameters)
    proposal = SpecDraftPlan(
        1, torch.zeros((4, 1), dtype=torch.int64),
        torch.tensor([[[1.0, 0.0]]] * 4),
    )
    logits = torch.tensor([
        [bad_row, bad_row], [bad_row, bad_row],
        [[2.0, -torch.inf], bad_row], [[2.0, -torch.inf], bad_row],
    ])
    view = SimpleNamespace(
        state=SimpleNamespace(row_finished_mask=torch.tensor([True, False, False, False]), eos_token_ids=()),
        write_widths=torch.tensor([2, 0, 1, 2]),
        plan=SimpleNamespace(step_advance_cap=1),
    )
    result = algorithm.accept(proposal, SpecVerifyResult(logits, {}), view)
    assert torch.equal(result.counts, torch.tensor([0, 0, 1, 1]))
    assert torch.equal(result.tokens, torch.tensor([[-1, -1], [-1, -1], [0, -1], [0, -1]]))


@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("mode,bad_index", [("greedy", 0), ("stochastic", 0), ("mixed", 0), ("mixed", 1)])
@pytest.mark.parametrize("position", [0, 1])
def test_launch_step_aborts_transaction_on_corrupt_target_logits(
    monkeypatch, bad_row, message, mode, bad_index, position
):
    algorithm, _ = build("mtp", sampling="greedy" if mode == "greedy" else "stochastic")
    if mode == "mixed":
        algorithm.sampling_parameters = (torch.tensor([0.0, 1.0]), torch.ones(2), torch.zeros(2, dtype=torch.int64))
    state = make_state(algorithm.cfg, b=2)
    prime(algorithm, state)
    transaction = Mock(spec=["abort", "commit"])

    def verify(view, proposal):
        result = verified(algorithm.cfg, proposal)
        result.logits[bad_index, position] = -torch.inf
        result.logits[bad_index, position, :2] = torch.tensor(bad_row)
        return SpecVerifyResult(result.logits, result.hidden_taps, transaction=transaction)

    accept = Mock(wraps=algorithm.accept)
    monkeypatch.setattr(algorithm, "accept", accept)
    on_commit = Mock(wraps=algorithm.on_commit)
    monkeypatch.setattr(algorithm, "on_commit", on_commit)
    observer = Mock()
    executor = create_decode_step_executor(
        algorithm=algorithm, state=state, verify_forward_fn=verify,
        compact_fn=compact, event_factory=events, model_name="test/target",
        has_linear_attention_state=False, commit_observer=observer,
    )
    assert isinstance(executor, SpeculativeDecodeStepExecutor)
    executor_commit = Mock(wraps=executor._on_commit)
    monkeypatch.setattr(executor, "_on_commit", executor_commit)
    plan = make_view(state, 1).plan
    prepared = executor.prepare_step(plan)
    with pytest.raises(RuntimeError, match=message):
        executor.launch_step(plan, prepared)
    accept.assert_called_once()
    transaction.abort.assert_called_once_with()
    transaction.commit.assert_not_called()
    on_commit.assert_not_called()
    executor_commit.assert_not_called()
    observer.assert_not_called()
    assert executor.state is state
    assert executor._verify_transaction is None
    with pytest.raises(RuntimeError, match="abandon the round"):
        executor.prepare_step(plan)
    transaction.abort.assert_called_once_with()


def test_sampling_and_validation_never_read_tensors_on_host(monkeypatch):
    parameters = (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.5]), torch.tensor([1, 0]))
    algorithm = algorithm_for(parameters)
    logits = torch.tensor([[[-torch.inf, 2.0], [1.0, 0.0]], [[0.0, 0.0], [1.0, 2.0]]])

    def forbidden(*args, **kwargs):
        raise AssertionError("speculative sampling attempted host tensor readback")

    with monkeypatch.context() as guard:
        for name in ("item", "tolist", "cpu", "numpy", "__bool__", "__int__", "__float__", "__index__"):
            guard.setattr(torch.Tensor, name, forbidden)
        algorithm._probabilities(logits, active_mask=torch.ones((2, 2), dtype=torch.bool))
        algorithm._sample(logits)
        algorithm.sampling = "greedy"
        algorithm._sample(logits)
        greedy_accept(logits)
