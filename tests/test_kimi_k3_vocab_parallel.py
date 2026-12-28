"""Vocab-parallel embed_tokens / lm_head (DECODE_CONCURRENCY_PLAN.md slice 2).

The collectives are stubbed (single process); the tests pin the shard
bookkeeping: masked lookup outside this rank's rows contributes zero (the TP
all_reduce then sums exactly one non-zero contribution per token), and the
gathered head slices reassemble into the full-vocab logits in rank order.
"""
import pytest

torch = pytest.importorskip("torch")

from batchgen.models.moonshotai.kimi_linear import vocab_parallel as vp


def test_shard_bounds():
    assert vp.vocab_shard_bounds(163840, 8, 3) == (3 * 20480, 4 * 20480)
    with pytest.raises(RuntimeError):
        vp.vocab_shard_bounds(163841, 8, 0)


def test_embedding_masks_foreign_rows_and_sum_over_ranks_is_the_full_lookup(monkeypatch):
    torch.manual_seed(0)
    V, H, G = 24, 5, 4
    full = torch.randn(V, H)
    ids = torch.tensor([[0], [7], [23], [12]])
    monkeypatch.setattr(vp.dist if hasattr(vp, "dist") else torch.distributed,
                        "all_reduce", lambda t, group=None: None)
    total = torch.zeros(ids.shape + (H,))
    for c in range(G):
        s, e = vp.vocab_shard_bounds(V, G, c)
        emb = vp.VocabParallelEmbedding(full[s:e].clone(), s, tp_group=None)
        out = emb(ids)
        # rows this rank does not own are exactly zero
        owned = (ids >= s) & (ids < e)
        assert torch.equal(out[~owned], torch.zeros_like(out[~owned]))
        total += out
    torch.testing.assert_close(total, torch.nn.functional.embedding(ids, full))


def test_gathered_logits_reassemble_in_rank_order():
    torch.manual_seed(0)
    V, G, rows = 16, 4, 3
    full = torch.randn(rows, 1, V)
    gathered = torch.stack([full[..., c * 4:(c + 1) * 4] for c in range(G)], dim=0)
    assert gathered.shape == (G, rows, 1, 4)
    out = vp.assemble_gathered_logits(gathered, V)
    torch.testing.assert_close(out, full)


def test_lm_head_keeps_the_linear_call_contract(monkeypatch):
    torch.manual_seed(0)
    V, H, G, rows = 16, 6, 4, 3
    W = torch.randn(V, H)
    h = torch.randn(rows, 1, H)
    ref = torch.nn.functional.linear(h, W)
    shards = [W[c * 4:(c + 1) * 4] for c in range(G)]

    def fake_all_gather(out, local, group=None):
        # every rank's slice, rank-major
        for c in range(G):
            out[c].copy_(torch.nn.functional.linear(h, shards[c]))
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", fake_all_gather)
    head = vp.VocabParallelLMHead(shards[1].clone(), V, G, tp_group=None)
    assert head.out_features == V and head.in_features == H and head.bias is None
    torch.testing.assert_close(head(h), ref)


@pytest.mark.parametrize("rows,packed", [(128, True), (360, True), (512, True), (614, True), (615, False)])
def test_lm_head_packed_gather_payload_boundary(monkeypatch, rows, packed):
    from unittest.mock import Mock

    cols = 20480
    local = torch.arange(cols, dtype=torch.float32).remainder(17).bfloat16().repeat(rows, 1)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(vp.F, "linear", lambda *args: local)
    # The local slab, including values crossing BF16 pairs, must be unchanged.
    def gather(out, value, group=None):
        out.view(8, rows, cols).copy_(value.view(rows, cols).unsqueeze(0).expand(8, -1, -1))

    ordinary = Mock(side_effect=gather)
    def packed_gather(value, out):
        gather(out.view(torch.bfloat16), value.view(torch.bfloat16))
    fast = Mock(side_effect=packed_gather)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", ordinary)
    head = vp.VocabParallelLMHead(torch.empty(cols, 1, dtype=torch.bfloat16), cols * 8, 8, None)
    head._decode_tp_all_gather_fp32 = fast
    result = head(torch.empty(rows, 1, dtype=torch.bfloat16))
    assert torch.equal(result, local.repeat(1, 8))
    assert fast.call_count == int(packed)
    assert ordinary.call_count == int(not packed)
