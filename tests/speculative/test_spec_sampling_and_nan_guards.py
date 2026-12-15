"""Vanilla distribution parity and fail-loud speculative logit validation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import batchgen.ops.sampling as sampling_module
from batchgen.worker.engine.composition_root import create_decode_step_executor
from batchgen.contracts.spec_algorithm import SpecDraftPlan, SpecVerifyResult
from batchgen.ops.sampling import SamplingHostDecisions, compute_filtered_sampling_probs, sample_tokens
from batchgen.speculative.accept import greedy_chain_accept, stochastic_chain_accept
from batchgen.speculative.algorithms.common import AlgorithmBase
from batchgen.speculative.algorithms.dflash import DFlash2CandidateSelector
from batchgen.speculative.algorithms.eagle3 import Eagle3DraftHead
from batchgen.speculative.algorithms.mtp import NativeMtpHead, TargetMtpHead
from batchgen.speculative.spec_adapter import SpeculativeDecodeStepExecutor
from batchgen.worker.sampling_residency import DecodeSamplingResidency, resolve_sampling_values
from tests.test_sampling_residency import FakeWorker, _plan_for, _sequences, _worker_methods
from tests.speculative.test_stage5_algorithms import (
    build,
    compact,
    config_for,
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


def test_selector_top32_trailing_zero_probability_proposal_is_accepted():
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=32, vocab_size=32, hidden_size=2, selector_rank=1,
    ))
    logits = torch.tensor([[[1.0, 0.0, -1.0] + [-1000.0] * 29]]).expand(2, 2, -1)
    with NoHostReadback():
        tokens, probs = selector(
            torch.ones(2, 2, 2), logits, torch.zeros(2, dtype=torch.int64),
            temperature=torch.ones(2), greedy=torch.zeros(2, dtype=torch.bool),
            uniform=lambda shape, **kw: torch.full(shape, 1.0 - 2 ** -24, **kw),
        )
    # The unscaled upper-endpoint draw used to skip the whole CDF and clamp
    # to a trailing candidate whose softmax probability underflowed to zero.
    assert (probs.cumsum(-1)[..., -1] < 1.0 - 2 ** -24).all()
    assert (probs[..., 3:] == 0).all()
    assert (probs.gather(-1, tokens[..., None]) > 0).all()
    result = stochastic_chain_accept(
        tokens, probs, torch.cat((probs, probs[:, -1:]), dim=1),
        uniform_samples=torch.full((2, 3), 0.5),
        row_finished_mask=torch.zeros(2, dtype=torch.bool),
        remaining_budget=torch.full((2,), 3, dtype=torch.int64),
    )
    assert torch.equal(result.tokens[:, :2], tokens)
    assert torch.equal(result.counts, torch.full((2,), 3))


@pytest.mark.parametrize("draw", [0.0, 1.0 - 2 ** -24])
@pytest.mark.parametrize("zero_logit", [-1000.0, -torch.inf], ids=["underflow", "masked"])
@pytest.mark.parametrize("with_positions", [False, True], ids=["BV", "BMV"])
@pytest.mark.parametrize("request_params", [False, True], ids=["scalar", "per-request"])
def test_sample_skips_zero_probability_candidates(draw, zero_logit, with_positions, request_params):
    logits = torch.tensor([[zero_logit, 1.0, zero_logit]]).expand(2, -1)
    if with_positions:
        logits = logits[:, None].expand(-1, 3, -1)
    params = (torch.ones(2), torch.ones(2), torch.zeros(2, dtype=torch.int64))
    algorithm = algorithm_for(params if request_params else None, vocab_size=3)
    algorithm.uniform = lambda shape, **kw: torch.full(shape, draw, **kw)
    with NoHostReadback():
        tokens, probs = algorithm._sample(logits)
    assert torch.equal(tokens, torch.ones_like(tokens))
    assert torch.isfinite(logits.gather(-1, tokens[..., None])).all()
    assert torch.equal(probs, F.one_hot(tokens, 3).float())


@pytest.mark.parametrize("draw", [0.0, 1.0 - 2 ** -24])
@pytest.mark.parametrize("zero_logit", [-1000.0, -torch.inf], ids=["underflow", "masked"])
def test_selector_skips_zero_probability_candidates(draw, zero_logit):
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=3, vocab_size=3, hidden_size=2, selector_rank=1,
    ))
    logits = torch.tensor([[[zero_logit, 1.0, zero_logit]]]).expand(2, 3, -1)
    with NoHostReadback():
        tokens, probs = selector(
            torch.ones(2, 3, 2), logits, torch.zeros(2, dtype=torch.int64),
            temperature=torch.ones(2), greedy=torch.zeros(2, dtype=torch.bool),
            uniform=lambda shape, **kw: torch.full(shape, draw, **kw),
        )
    assert torch.equal(tokens, torch.ones_like(tokens))
    assert torch.isfinite(logits.gather(-1, tokens[..., None])).all()
    assert torch.equal(probs, F.one_hot(tokens, 3).float())


@pytest.mark.parametrize("draw", [0.0, 1.0 - 2 ** -24])
def test_selector_skips_leading_zero_after_conditional_update(draw):
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=3, vocab_size=3, hidden_size=2, selector_rank=1,
    ))
    # Top-k retains IDs [0, 1, 2]. The learned update then makes the scores
    # [-1000, 1, -1000], so the leading zero remains first in CDF order.
    with torch.no_grad():
        selector.hidden_projection.weight.fill_(0.5)
        selector.predecessor_codebook.fill_(1.0)
        selector.successor_codebook.copy_(torch.tensor([[-1003.0], [-1.0], [-1001.0]]))
    with NoHostReadback():
        tokens, probs = selector(
            torch.ones(2, 3, 2), torch.tensor([[[3.0, 2.0, 1.0]]]).expand(2, 3, -1),
            torch.zeros(2, dtype=torch.int64),
            temperature=torch.ones(2), greedy=torch.zeros(2, dtype=torch.bool),
            uniform=lambda shape, **kw: torch.full(shape, draw, **kw),
        )
    assert torch.equal(tokens, torch.ones_like(tokens))
    assert torch.equal(probs, F.one_hot(tokens, 3).float())


@pytest.mark.parametrize("with_positions", [False, True], ids=["BV", "BMV"])
def test_sample_caps_draw_when_fp32_product_rounds_to_total(monkeypatch, with_positions):
    # A subnormal positive mass makes u * total round back up to total.
    # Supply it at the probability boundary to exercise the cap directly.
    tiny = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
    probs = torch.stack((torch.zeros_like(tiny), tiny, torch.zeros_like(tiny)))[None]
    if with_positions:
        probs = probs[:, None].expand(2, 3, -1)
    total = probs.sum(-1, keepdim=True)
    assert torch.equal((1.0 - 2 ** -24) * total, total)
    algorithm = algorithm_for(vocab_size=3)
    monkeypatch.setattr(algorithm, "_probabilities", lambda logits: probs)
    algorithm.uniform = lambda shape, **kw: torch.full(shape, 1.0 - 2 ** -24, **kw)
    with NoHostReadback():
        tokens, sampled_probs = algorithm._sample(torch.zeros_like(probs))
    assert torch.equal(tokens, torch.ones_like(tokens))
    assert (sampled_probs.gather(-1, tokens[..., None]) > 0).all()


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
    expected = torch.zeros_like(flat, dtype=torch.float32).scatter(-1, tokens, 1)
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
    softmax = F.softmax

    def checked_softmax(scores, *args, **kwargs):
        assert not torch.isnan(scores).any()
        assert not torch.isposinf(scores).any()
        assert torch.isfinite(scores).any(-1).all()
        return softmax(scores, *args, **kwargs)

    monkeypatch.setattr(F, "softmax", checked_softmax)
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


COUNTEREXAMPLES = [
    pytest.param((torch.arange(32) % 4)[None].float(), 16, 0.5,
                 [3, 7, 11, 15, 19, 23], id="fp32-top-k-ties"),
    pytest.param(torch.zeros(1, 4, dtype=torch.bfloat16), 0, 0.4995,
                 [0, 1], id="bf16-four-way-tie"),
    pytest.param(torch.zeros(1, 2, dtype=torch.bfloat16), 0, 0.4999,
                 [0], id="bf16-two-way-tie"),
    pytest.param(torch.zeros(1, 2, dtype=torch.float16), 0, 0.49999,
                 [0], id="fp16-two-way-tie"),
]


@pytest.mark.parametrize("logits,top_k,top_p,support", COUNTEREXAMPLES)
@pytest.mark.parametrize("with_positions", [False, True], ids=["BV", "BMV"])
@pytest.mark.parametrize("sync_free", [False, True])
@pytest.mark.parametrize("scalar_params", [False, True])
def test_pinned_counterexamples_have_bitwise_identical_distributions(
    monkeypatch, logits, top_k, top_p, support, with_positions, sync_free, scalar_params
):
    if with_positions:
        logits = logits[:, None].expand(-1, 3, -1)
    params = (torch.ones(1), torch.tensor([top_p]), torch.tensor([top_k]))
    expected = torch.zeros_like(logits, dtype=torch.float32)
    expected[..., support] = 1.0 / len(support)
    shared = compute_filtered_sampling_probs(logits, *params)
    speculative = algorithm_for(params, vocab_size=logits.shape[-1])._probabilities(logits)
    flat = logits.reshape(-1, logits.shape[-1])
    rows = flat.shape[0]
    captured = []

    def capture(probs, num_samples=1):
        assert num_samples == 1
        captured.append(probs.clone())
        return probs.argmax(-1, keepdim=True)

    decisions = SamplingHostDecisions(
        n=rows, any_greedy=False, any_sampling=True,
        max_top_k=top_k, needs_top_p=True, sampling_rows=tuple(range(rows)),
    ) if sync_free else None
    vanilla_params = (1.0, top_p, top_k) if scalar_params else tuple(p.repeat(rows) for p in params)
    with monkeypatch.context() as draw:
        draw.setattr(torch, "multinomial", capture)
        draw.setattr(sampling_module, "_draw_one_per_row", capture)
        sample_tokens(flat, *vanilla_params, host_decisions=decisions)
    assert len(captured) == 1
    for actual in (shared, speculative, captured[0].reshape_as(expected)):
        assert actual.dtype == torch.float32
        assert torch.equal(actual > 0, expected > 0)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("logits,top_k,top_p,support", COUNTEREXAMPLES)
def test_pinned_counterexamples_real_draw_distribution(logits, top_k, top_p, support):
    rows = 4096
    torch.manual_seed(932)
    tokens = sample_tokens(logits.expand(rows, -1), 1.0, top_p, top_k)
    empirical = torch.bincount(tokens.flatten(), minlength=logits.shape[-1]).float() / rows
    expected = torch.zeros(logits.shape[-1])
    expected[support] = 1.0 / len(support)
    assert torch.equal(empirical > 0, expected > 0)
    torch.testing.assert_close(empirical, expected, rtol=0, atol=0.03)


@pytest.mark.parametrize("apply_top_k,apply_top_p", [(False, False), (True, False), (False, True), (True, True)])
def test_shared_filter_sorts_once_and_does_not_mutate_inputs(monkeypatch, apply_top_k, apply_top_p):
    logits = torch.tensor([[[2.0, 0.0, 3.0, 1.0]], [[1.0, 2.0, 0.0, 3.0]]], dtype=torch.float16)
    params = (torch.tensor([0.7, 1.0]), torch.tensor([0.5, 1.0]), torch.tensor([2, 0]))
    originals = [t.clone() for t in (logits, *params)]
    sort = Mock(wraps=torch.sort)
    monkeypatch.setattr(torch, "sort", sort)
    actual = compute_filtered_sampling_probs(
        logits, *params, apply_top_k=apply_top_k, apply_top_p=apply_top_p,
    )
    assert sort.call_count == int(apply_top_k or apply_top_p)
    if sort.call_count:
        assert sort.call_args.args[0].dtype == torch.float32
        assert sort.call_args.kwargs == dict(dim=-1, descending=True, stable=True)
    else:
        # Subtracting before scaling changes FP32 rounding. Check the unfiltered
        # distribution against an independent FP64 reference, not the old order.
        torch.testing.assert_close(
            actual, F.softmax(logits.double() / params[0].double()[:, None, None], dim=-1).float(),
            rtol=1e-6, atol=1e-7,
        )
    for tensor, original in zip((logits, *params), originals):
        assert torch.equal(tensor, original)


def bind_sampling_parameters(tmp_path, monkeypatch, params):
    # Reuse the CPU serving fixture: the real worker stepper calls bind_rows,
    # with actual host history, draft weights and a target projection.
    from tests.integration.test_live_serving_worker_spec_wiring import live_runtime

    _, control, sequences, _, runtime, *_ = live_runtime(tmp_path, monkeypatch, rows=1)
    sequences[0].sampling_params = params
    control.bind(sequences, model_context_length=128)
    return runtime, control


@pytest.mark.parametrize("temperature", [0.0, 1.0])
@pytest.mark.parametrize("top_k", [-1, 0, None, 2])
def test_serving_admits_zero_top_p_and_samples_only_top_one(tmp_path, monkeypatch, temperature, top_k):
    runtime, control = bind_sampling_parameters(
        tmp_path, monkeypatch, dict(temperature=temperature, top_p=0.0, top_k=top_k),
    )
    algorithm = runtime.algorithm
    assert algorithm.sampling == ("greedy" if temperature == 0 else "stochastic")
    assert algorithm.sampling_parameters[2].tolist() == [max(0, top_k or 0)]
    logits = torch.zeros(1, 2, algorithm.cfg.vocab_size)
    logits[..., 5] = 2.0
    probs = algorithm._probabilities(logits)
    assert torch.equal(probs, F.one_hot(torch.full((1, 2), 5), logits.shape[-1]).float())
    tokens, _ = algorithm._sample(logits)
    assert torch.equal(tokens, torch.full((1, 2), 5))
    # Exercise proposal, target verification and acceptance after admission.
    outcome = control.execute(control.plan(0))
    assert (outcome.device_token_counts > 0).all()
    assert (outcome.device_tokens[:, 0] >= 0).all()


@pytest.mark.parametrize("name,value", [
    ("temperature", True), ("temperature", False), ("temperature", "1.0"),
    ("temperature", 10 ** 400), ("temperature", []),
    ("temperature", -1.0), ("temperature", float("nan")),
    ("temperature", float("inf")), ("temperature", float("-inf")),
    ("top_p", -0.01), ("top_p", 1.01), ("top_p", float("nan")),
    ("top_p", float("inf")), ("top_p", float("-inf")),
    ("top_p", True), ("top_p", False), ("top_p", "0.5"), ("top_p", []),
    ("top_p", 10 ** 400),
    ("top_k", True), ("top_k", False), ("top_k", 1.5), ("top_k", 1.0),
    ("top_k", float("nan")), ("top_k", float("inf")), ("top_k", float("-inf")),
    ("top_k", "2"), ("top_k", "invalid"),
])
def test_serving_rejects_invalid_sampling_parameters(tmp_path, monkeypatch, name, value):
    params = dict(temperature=1.0, top_p=1.0, top_k=0)
    params[name] = value
    sequences = _sequences([params])
    worker = FakeWorker(_worker_methods())
    for resolve in (worker._build_sampling_tensors, worker._decode_batch_all_greedy, resolve_sampling_values):
        with pytest.raises(ValueError, match="^invalid per-request sampling parameters$"):
            resolve(sequences)
    with pytest.raises(ValueError, match="^invalid per-request speculative sampling parameters$"):
        bind_sampling_parameters(tmp_path, monkeypatch, params)


TINY_TEMPERATURES = [1e-38, 1e-40, 1e-45, 1e-46]
TINY_LOGITS = [[9.0, 10.0], [-torch.inf, 9.0, 10.0]]
REQUEST_CASES = [
    pytest.param(1.0, 0.0, 0, [1.0, 0.0], id="zero-top-p"),
    pytest.param(0.0, 1.0, 2 ** 63, [1.0, 0.0], id="int64-overflow-greedy"),
    pytest.param(1.0, 1.0, 2 ** 63, [1.0, 0.0], id="int64-overflow-stochastic"),
] + [
    pytest.param(t, 1.0, 0, values, id=f"tiny-{t}-vocab-{len(values)}")
    for t in TINY_TEMPERATURES for values in TINY_LOGITS
]


@pytest.mark.parametrize("temperature,top_p,top_k,values", REQUEST_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_request_params_to_probabilities_match_all_three_paths(
    tmp_path, monkeypatch, temperature, top_p, top_k, values, dtype
):
    params = dict(temperature=temperature, top_p=top_p, top_k=top_k)
    runtime, _ = bind_sampling_parameters(tmp_path, monkeypatch, params)
    worker = FakeWorker(_worker_methods())
    sequences = _sequences([params])
    logits = torch.tensor([values], dtype=dtype)
    parameters = worker._build_sampling_tensors(sequences)
    assert parameters[0].dtype == parameters[1].dtype == torch.float32
    assert parameters[2].dtype == torch.int64
    assert parameters[1].tolist() == [top_p]
    assert parameters[2].tolist() == [min(top_k, (1 << 63) - 1)]
    for vanilla, speculative in zip(parameters, runtime.algorithm.sampling_parameters):
        assert torch.equal(vanilla, speculative)

    residency = DecodeSamplingResidency(1, "cpu")
    rows = [0]
    plan = _plan_for(residency, worker, sequences, rows, logits=logits)
    if not plan.all_greedy:
        for vanilla, resident in zip(parameters, (plan.temps, plan.top_ps, plan.top_ks)):
            assert torch.equal(vanilla, resident)
    captured = []

    def capture(probs, num_samples=1):
        assert num_samples == 1
        captured.append(probs.clone())
        return probs.argmax(-1, keepdim=True)

    def distribution(draw):
        captured.clear()
        tokens = draw()
        if captured:
            assert len(captured) == 1
            return captured[0]
        assert not (parameters[0] > 0).any()
        return torch.zeros_like(logits, dtype=torch.float32).scatter(-1, tokens, 1)

    with monkeypatch.context() as draws:
        draws.setattr(torch, "multinomial", capture)
        draws.setattr(sampling_module, "_draw_one_per_row", capture)
        vanilla = distribution(lambda: sample_tokens(logits, *parameters))
        resident = distribution(lambda: worker._select_tokens(
            logits, sequences, residency=residency, batch_rows=rows,
        ))
    expected = F.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    if top_k == 2 ** 63 and temperature > 0:
        expected = torch.softmax(logits.float(), dim=-1)
    for probs in (vanilla, resident, runtime.algorithm._probabilities(logits)):
        assert torch.isfinite(probs).all()
        assert torch.equal(probs, expected)
    assert residency.bad_row_counter.item() == 0


@pytest.mark.parametrize("temperature", TINY_TEMPERATURES)
@pytest.mark.parametrize("values", TINY_LOGITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("with_positions", [False, True], ids=["BV", "BMV"])
@pytest.mark.parametrize("request_params", [False, True], ids=["scalar", "per-request"])
def test_tiny_temperature_probabilities_sample_and_accept(
    monkeypatch, temperature, values, dtype, with_positions, request_params
):
    logits = torch.tensor([values], dtype=dtype).expand(2, -1)
    if with_positions:
        logits = logits[:, None].expand(-1, 3, -1)
    params = (torch.full((2,), temperature), torch.ones(2), torch.zeros(2, dtype=torch.int64))
    algorithm = algorithm_for(params if request_params else None, vocab_size=len(values))
    algorithm.temperature = temperature
    algorithm.uniform = lambda shape, **kw: torch.full(shape, 0.5, **kw)
    original_softmax = torch.softmax
    original_functional_softmax = F.softmax

    def checked(softmax):
        def call(scores, *args, **kwargs):
            assert not torch.isnan(scores).any()
            assert not torch.isposinf(scores).any()
            assert torch.isfinite(scores).any(-1).all()
            return softmax(scores, *args, **kwargs)
        return call

    monkeypatch.setattr(torch, "softmax", checked(original_softmax))
    monkeypatch.setattr(F, "softmax", checked(original_functional_softmax))
    expected = F.one_hot(logits.argmax(-1), len(values)).float()
    probs = algorithm._probabilities(logits)
    tokens, sampled_probs = algorithm._sample(logits)
    assert torch.equal(probs, expected)
    assert torch.equal(sampled_probs, expected)
    assert torch.equal(tokens, logits.argmax(-1))
    chain_probs = probs if with_positions else probs[:, None].expand(-1, 3, -1)
    result = stochastic_chain_accept(
        chain_probs[:, :-1].argmax(-1), chain_probs[:, :-1], chain_probs,
        uniform_samples=torch.full((2, 3), 0.5),
        row_finished_mask=torch.zeros(2, dtype=torch.bool),
        remaining_budget=torch.full((2,), 3, dtype=torch.int64),
    )
    assert torch.equal(result.tokens, torch.full((2, 3), len(values) - 1))
    assert torch.equal(result.counts, torch.full((2,), 3))


@pytest.mark.parametrize("temperature", [0.0, *TINY_TEMPERATURES])
@pytest.mark.parametrize("values", TINY_LOGITS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_selector_tiny_temperature_has_finite_exact_probabilities(monkeypatch, temperature, values, dtype):
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=len(values), vocab_size=len(values), hidden_size=2, selector_rank=1,
    ))
    logits = torch.tensor([[values]], dtype=dtype).expand(2, 3, -1)
    original_softmax = torch.Tensor.softmax

    def checked_softmax(scores, *args, **kwargs):
        assert not torch.isnan(scores).any()
        assert not torch.isposinf(scores).any()
        assert torch.isfinite(scores).any(-1).all()
        return original_softmax(scores, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "softmax", checked_softmax)
    tokens, probs = selector(
        torch.ones(2, 3, 2), logits, torch.zeros(2, dtype=torch.int64),
        temperature=torch.full((2,), temperature),
        # The host may still classify a positive value that rounds to FP32 zero
        # as stochastic. The selector must derive the effective greedy mask.
        greedy=torch.zeros(2, dtype=torch.bool), sampling="stochastic",
        uniform=lambda shape, **kw: torch.full(shape, 0.99, **kw),
    )
    assert torch.equal(tokens, logits.argmax(-1))
    assert torch.equal(probs, F.one_hot(tokens, len(values)).float())


@pytest.mark.parametrize("bad_values", [[-torch.inf, -torch.inf], [torch.nan, 1.0]])
@pytest.mark.parametrize("sync_free", [False, True])
def test_tiny_temperature_keeps_vanilla_invalid_row_fallback(bad_values, sync_free):
    logits = torch.tensor([bad_values, [9.0, 10.0]])
    params = (torch.full((2,), 1e-38), torch.ones(2), torch.zeros(2, dtype=torch.int64))
    probabilities = compute_filtered_sampling_probs(logits, *params)
    assert torch.isnan(probabilities[0]).all()
    assert torch.equal(probabilities[1], torch.tensor([0.0, 1.0]))
    decisions = SamplingHostDecisions(
        n=2, any_greedy=False, any_sampling=True, max_top_k=0,
        needs_top_p=False, sampling_rows=(0, 1),
    )
    counter = torch.zeros((), dtype=torch.int64)
    if sync_free:
        with NoHostReadback():
            tokens = sample_tokens(logits, *params, host_decisions=decisions, bad_row_counter=counter)
        assert counter.item() == 1
    else:
        tokens = sample_tokens(logits, *params)
    assert torch.equal(tokens, logits.argmax(-1, keepdim=True))


def test_tiny_request_temperatures_remain_sync_free_on_steady_decode():
    sequences = _sequences([
        dict(temperature=1e-45, top_p=0.0, top_k=2 ** 63),
        dict(temperature=1e-46, top_p=1.0, top_k=0),
    ])
    worker = FakeWorker(_worker_methods())
    residency = DecodeSamplingResidency(2, "cpu")
    logits = torch.tensor([[9.0, 10.0], [9.0, 10.0]])
    rows = [0, 1]
    plan = _plan_for(residency, worker, sequences, rows, logits=logits)
    algorithm = algorithm_for((plan.temps, plan.top_ps, plan.top_ks))
    scalar_algorithm = algorithm_for()
    scalar_algorithm.temperature = 1e-46
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=2, vocab_size=2, hidden_size=2, selector_rank=1,
    ))
    with NoHostReadback():
        for _ in range(2):
            actual = worker._select_tokens(logits, sequences, residency=residency, batch_rows=rows)
            algorithm._sample(logits)
            scalar_algorithm._sample(logits)
            selector(
                torch.ones(2, 1, 2), logits[:, None], torch.zeros(2, dtype=torch.int64),
                temperature=plan.temps, greedy=torch.zeros(2, dtype=torch.bool),
                uniform=lambda shape, **kw: torch.full(shape, 0.5, **kw),
            )
    assert residency.rebuild_count == 1
    assert torch.equal(actual, torch.ones(2, 1, dtype=torch.int64))


DRAFT_HEADS = ["eagle-target", "eagle-mapped", "mtp-native", "mtp-target"]


def draft_greedy_projection(kind, logits, monkeypatch):
    cfg = config_for("eagle3" if kind.startswith("eagle") else "mtp", vocab_size=7,
                     **({"draft_vocab_size": 3} if kind == "eagle-mapped" else {}))
    if kind.startswith("eagle"):
        head = Eagle3DraftHead(cfg)
        if kind == "eagle-mapped":
            head.d2t.copy_(torch.tensor([5, 1, 3]))
            monkeypatch.setattr(head.lm_head, "forward", lambda hidden: logits)
    elif kind == "mtp-native":
        head = NativeMtpHead(cfg, nn.Identity())
    else:
        head = TargetMtpHead(cfg, nn.Identity(), None)
    hidden = torch.ones(*logits.shape[:-1], cfg.hidden_size)
    return lambda: head.greedy_project(
        hidden, lambda hidden: logits.reshape(*hidden.shape[:-1], logits.shape[-1]),
    )


@pytest.mark.parametrize("kind", DRAFT_HEADS)
@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
def test_greedy_draft_heads_reject_corrupt_logits(monkeypatch, kind, bad_row, message):
    vocab = 3 if kind == "eagle-mapped" else 7
    logits = torch.zeros(2, 2, vocab)
    logits[1, 1] = -torch.inf
    logits[1, 1, :2] = torch.tensor(bad_row)
    project = draft_greedy_projection(kind, logits, monkeypatch)
    with pytest.raises(RuntimeError, match=message):
        project()


@pytest.mark.parametrize("kind", DRAFT_HEADS)
def test_greedy_draft_heads_allow_partial_negative_inf_and_target_id_ties(monkeypatch, kind):
    vocab = 3 if kind == "eagle-mapped" else 7
    logits = torch.full((2, 2, vocab), -torch.inf)
    logits[..., :2] = 2.0
    tokens = draft_greedy_projection(kind, logits, monkeypatch)()
    assert torch.equal(tokens, torch.full((2, 2), 1 if kind == "eagle-mapped" else 0))


SELECTOR_MODES = [
    pytest.param("greedy", [0.0, 0.0], id="greedy"),
    pytest.param("stochastic", [1.0, 0.5], id="stochastic"),
    pytest.param("stochastic", [0.0, 1.0], id="mixed"),
]


def selector_inputs(sampling, temperatures):
    selector = DFlash2CandidateSelector(SimpleNamespace(
        selector_top_k=2, vocab_size=3, hidden_size=2, selector_rank=1,
    ))
    hidden = torch.ones(2, 2, 2)
    logits = torch.tensor([[[3.0, 1.0, -torch.inf]]]).expand(2, 2, -1).clone()
    temperature = torch.tensor(temperatures)
    kwargs = dict(temperature=temperature, greedy=temperature <= 0, sampling=sampling,
                  uniform=lambda shape, **kw: torch.full(shape, 0.2, **kw))
    return selector, hidden, logits, torch.zeros(2, dtype=torch.int64), kwargs


@pytest.mark.parametrize("sampling,temperatures", SELECTOR_MODES)
@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("row", [0, 1])
def test_selector_rejects_raw_corrupt_logits_before_topk(
    monkeypatch, sampling, temperatures, bad_row, message, position, row
):
    selector, hidden, logits, anchors, kwargs = selector_inputs(sampling, temperatures)
    logits[row, position] = -torch.inf
    logits[row, position, :2] = torch.tensor(bad_row)
    topk = Mock(side_effect=AssertionError("raw corruption reached topk"))
    monkeypatch.setattr(torch.Tensor, "topk", topk)
    with pytest.raises(RuntimeError, match=message):
        selector(hidden, logits, anchors, **kwargs)
    topk.assert_not_called()


@pytest.mark.parametrize("sampling,temperatures", SELECTOR_MODES)
@pytest.mark.parametrize("bad_row,message", CORRUPT_ROWS)
@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize("row", [0, 1])
def test_selector_rejects_corrupt_conditional_scores(
    monkeypatch, sampling, temperatures, bad_row, message, position, row
):
    selector, hidden, logits, anchors, kwargs = selector_inputs(sampling, temperatures)
    # Valid raw logits become corrupt only in the learned conditional update.
    einsum = torch.einsum
    calls = 0

    def corrupt_update(*args, **kw):
        nonlocal calls
        update = einsum(*args, **kw)
        if calls == position:
            update[row] = torch.tensor(bad_row)
        calls += 1
        return update

    monkeypatch.setattr(torch, "einsum", corrupt_update)
    with pytest.raises(RuntimeError, match=message):
        selector(hidden, logits, anchors, **kwargs)
    assert calls == position + 1


@pytest.mark.parametrize("sampling,temperatures", SELECTOR_MODES)
def test_selector_allows_partial_negative_inf(monkeypatch, sampling, temperatures):
    selector, hidden, logits, anchors, kwargs = selector_inputs(sampling, temperatures)
    # Include -inf in the retained candidates, not only outside top-k.
    logits[..., 1] = -torch.inf
    tokens, probs = selector(hidden, logits, anchors, **kwargs)
    assert torch.equal(tokens, torch.zeros(2, 2, dtype=torch.int64))
    if sampling == "greedy":
        assert probs is None
    else:
        assert torch.equal(probs, F.one_hot(tokens, 3).float())


def test_selector_mixed_zero_temperature_never_overflows_softmax(monkeypatch):
    selector, hidden, logits, anchors, kwargs = selector_inputs("stochastic", [0.0, 1.0])
    logits[0, :, 0] = torch.finfo(torch.float32).max
    softmax = torch.Tensor.softmax
    calls = []

    def checked_softmax(scores, *args, **kw):
        assert not torch.isnan(scores).any()
        assert not torch.isposinf(scores).any()
        assert torch.isfinite(scores).any(-1).all()
        calls.append(scores)
        return softmax(scores, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "softmax", checked_softmax)
    tokens, probs = selector(hidden, logits, anchors, **kwargs)
    assert len(calls) == logits.shape[1]
    assert torch.equal(tokens[0], torch.zeros(2, dtype=torch.int64))
    assert torch.isfinite(probs).all()
    assert torch.equal(probs[0], F.one_hot(tokens[0], 3).float())


class NoHostReadback(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        assert func._schema.name not in {
            "aten::_local_scalar_dense", "aten::item", "aten::is_nonzero",
            "aten::nonzero", "aten::masked_select", "aten::multinomial",
        }, f"unexpected host readback: {func}"
        return func(*args, **(kwargs or {}))


def test_shared_filter_and_sync_free_sampler_do_not_read_back(monkeypatch):
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 3.0, 3.0]], dtype=torch.bfloat16)
    parameters = (torch.tensor([0.0, 1.0]), torch.tensor([0.0, 0.4999]), torch.tensor([0, 2]))
    decisions = SamplingHostDecisions(
        n=2, any_greedy=True, any_sampling=True, max_top_k=2, needs_top_p=True,
        greedy_rows=(0,), sampling_rows=(1,), greedy_index=torch.tensor([0]), sampling_index=torch.tensor([1]),
    )
    with NoHostReadback():
        compute_filtered_sampling_probs(logits, *parameters)
        algorithm_for(parameters, vocab_size=3)._probabilities(logits)
        actual = sample_tokens(logits, *parameters, host_decisions=decisions)
    assert torch.equal(actual, torch.tensor([[0], [1]]))


@pytest.mark.parametrize("kind", DRAFT_HEADS)
def test_draft_head_validation_does_not_read_back(monkeypatch, kind):
    vocab = 3 if kind == "eagle-mapped" else 7
    logits = torch.zeros(2, 2, vocab)
    project = draft_greedy_projection(kind, logits, monkeypatch)
    with NoHostReadback():
        project()


@pytest.mark.parametrize("sampling,temperatures", SELECTOR_MODES)
def test_selector_validation_does_not_read_back(sampling, temperatures):
    selector, hidden, logits, anchors, kwargs = selector_inputs(sampling, temperatures)
    with NoHostReadback():
        selector(hidden, logits, anchors, **kwargs)
