"""``gather_topk_scores`` returns each selected key's logit and -inf elsewhere.

CPU tests of the torch-only contract module: the scores the scorer now hands
out alongside its indices are an exact read-back of the logits at the selected
positions, dead slots (``-1`` padding, repair tails past a row's length,
graph-padding rows) are ``-inf``, and the indices are never modified.
"""

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub

install_triton_cpu_stub()

from batchgen_kernels.attention.dsa.paged_mqa_logits import (  # noqa: E402
    gather_topk_scores,
    topk_from_logits_reference,
)


def _assert_scores_match(logits, lengths, idx, out, valid_rows=None):
    batch, topk = idx.shape
    if valid_rows is None:
        valid_rows = batch
    for b in range(batch):
        n = int(lengths[b])
        for i in range(topk):
            j = int(idx[b, i])
            if b < valid_rows and 0 <= j < n:
                assert out[b, i] == logits[b, j], (b, i, j)
            else:
                assert out[b, i] == float("-inf"), (b, i, j)


def test_scores_are_the_logits_at_the_selected_positions():
    torch.manual_seed(0)
    batch, width, topk = 5, 97, 16
    logits = torch.randn(batch, width)
    lengths = torch.tensor([0, 3, 16, 50, 97], dtype=torch.int32)
    idx = topk_from_logits_reference(logits, lengths, topk)
    out = torch.empty(batch, topk, dtype=torch.float32)
    assert gather_topk_scores(logits, lengths, idx, out) is out
    _assert_scores_match(logits, lengths, idx, out)
    # Short rows: live slots are the dense prefix, the padding is -inf.
    assert (out[1, :3] > float("-inf")).all() and (out[1, 3:] == float("-inf")).all()
    assert (out[0] == float("-inf")).all()


def test_garbage_indices_past_a_rows_length_are_dead_not_read():
    """The Triton top-k's repair tail writes indices >= length (even >= the
    logits width); they must come back -inf without an out-of-bounds read."""
    logits = torch.arange(12.0).view(2, 6)
    lengths = torch.tensor([4, 6], dtype=torch.int32)
    idx = torch.tensor(
        [[1, 0, 4, 5, 300, -1], [5, 4, 3, 2, 1, 0]], dtype=torch.int64
    )
    out = torch.empty(2, 6, dtype=torch.float32)
    gather_topk_scores(logits, lengths, idx, out)
    _assert_scores_match(logits, lengths, idx, out)
    assert out[0].tolist()[2:] == [float("-inf")] * 4  # 4, 5, 300, -1 all dead


def test_rows_past_num_valid_tokens_are_entirely_dead():
    torch.manual_seed(1)
    logits = torch.randn(4, 8)
    lengths = torch.tensor([8, 8, 8, 8], dtype=torch.int32)
    idx = topk_from_logits_reference(logits, lengths, 4)
    out = torch.empty(4, 4, dtype=torch.float32)
    gather_topk_scores(
        logits, lengths, idx, out, num_valid_tokens=torch.tensor([2], dtype=torch.int32)
    )
    _assert_scores_match(logits, lengths, idx, out, valid_rows=2)
    assert (out[2:] == float("-inf")).all()


def test_indices_are_read_never_written():
    logits = torch.zeros(1, 4)
    lengths = torch.tensor([2], dtype=torch.int32)
    idx = torch.tensor([[-1, 3, 1, 0]], dtype=torch.int64)
    before = idx.clone()
    gather_topk_scores(logits, lengths, idx, torch.empty(1, 4))
    assert torch.equal(idx, before)


def test_topk_from_logits_threads_scores_through_the_fast_path(monkeypatch):
    """The scorer's `_topk_from_logits` fills the caller's scores buffer from
    the SAME logits the selection ranked, after the selection, bounded by the
    TRUE lengths -- against a reference stand-in for the CUDA top-k."""
    from batchgen_kernels.attention.dsa import paged_mqa_scorer
    from batchgen_kernels.attention.dsa.paged_mqa_logits import PagedMqaLogitsPlan

    topk = 2048
    batch, width = 3, 2304  # 256-aligned, > topk
    torch.manual_seed(2)
    logits = torch.randn(batch, width)
    lengths = torch.tensor([width, topk - 5, 0], dtype=torch.int32)

    def fake_fast_topk(score, lens, indices, num_valid_tokens=None):
        indices.copy_(topk_from_logits_reference(score, lens, topk))
        return indices

    monkeypatch.setattr(paged_mqa_scorer, "fast_topk_2048_out", fake_fast_topk)
    plan = PagedMqaLogitsPlan(
        batch=batch, next_n=1, num_heads=64, head_dim=128, num_pages=8,
        page_size=64, max_pages_per_seq=36, topk=topk, max_seqlen=width,
        max_context_len=width,
    )
    idx = torch.empty(batch, topk, dtype=torch.int32)
    scores = torch.empty(batch, topk, dtype=torch.float32)
    out = paged_mqa_scorer._topk_from_logits(
        logits, lengths.view(batch, 1), idx, plan, None, scores
    )
    assert out is idx
    assert torch.equal(idx, topk_from_logits_reference(logits, lengths, topk))
    _assert_scores_match(logits, lengths, idx, scores)


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda a: a.update(logits=torch.zeros(2, 4, dtype=torch.float64)), TypeError),
        (lambda a: a.update(lengths=torch.tensor([2.0, 2.0])), TypeError),
        (lambda a: a.update(idx=torch.zeros(2, 3, dtype=torch.float32)), TypeError),
        (lambda a: a.update(out=torch.empty(2, 3, dtype=torch.float64)), TypeError),
        (lambda a: a.update(out=torch.empty(2, 4)), ValueError),
        (lambda a: a.update(lengths=torch.tensor([2], dtype=torch.int32)), ValueError),
        (
            lambda a: a.update(
                nvt=torch.tensor([1, 1], dtype=torch.int32)
            ),
            ValueError,
        ),
    ],
)
def test_contract_violations_are_named_errors(mutate, error):
    args = dict(
        logits=torch.zeros(2, 4, dtype=torch.float32),
        lengths=torch.tensor([2, 4], dtype=torch.int32),
        idx=torch.zeros(2, 3, dtype=torch.int32),
        out=torch.empty(2, 3, dtype=torch.float32),
        nvt=None,
    )
    mutate(args)
    with pytest.raises(error):
        gather_topk_scores(
            args["logits"], args["lengths"], args["idx"], args["out"],
            num_valid_tokens=args["nvt"],
        )
