"""Merging partial attention by log-sum-exp equals attention over the union.

CPU, float64 reference: random logits and values, keys split over G shards by
an ownership map (some rows absent from some shards), each shard's softmax
output and natural-log LSE, then the merge against full softmax attention.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "_lse_merge_under_test", ROOT / "batchgen" / "ops" / "attention" / "mla" / "lse_merge.py")
lm = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = lm
SPEC.loader.exec_module(lm)


def _partials(logits, values, owner, groups):
    """Per shard (out, lse, present) from logits [B,H,N], values [B,N,D]."""
    outs, lses, present = [], [], []
    for g in range(groups):
        mine = owner == g  # [B, N]
        masked = logits.masked_fill(~mine.unsqueeze(1), float("-inf"))
        has = mine.any(dim=1)
        lse = torch.logsumexp(masked, dim=-1)
        probs = torch.softmax(masked, dim=-1).nan_to_num(0.0)
        outs.append(torch.einsum("bhn,bnd->bhd", probs, values))
        lses.append(torch.where(has.unsqueeze(-1), lse, torch.zeros_like(lse)))
        present.append(has)
    return torch.stack(outs), torch.stack(lses).float(), torch.stack(present)


@pytest.mark.parametrize("groups", [2, 3, 8])
def test_merge_equals_full_softmax_attention(groups):
    torch.manual_seed(groups)
    B, H, N, D = 5, 4, 97, 16
    logits = torch.randn(B, H, N, dtype=torch.float64) * 3
    values = torch.randn(B, N, D, dtype=torch.float64)
    owner = torch.randint(0, groups, (B, N))
    owner[0] = 0  # row 0 lives on shard 0 only: the others are absent
    full = torch.einsum("bhn,bnd->bhd", torch.softmax(logits, dim=-1), values)
    outs, lses, present = _partials(logits, values, owner, groups)
    merged = lm.merge_attention_states(outs, lses, present)
    torch.testing.assert_close(merged, full, atol=1e-5, rtol=1e-5)


def test_eight_page_shards_match_unsharded_attention():
    from batchgen.ops.attention.mla.context_parallel import KVOwnership

    rng = torch.Generator().manual_seed(512)
    lengths = torch.tensor([1, 65, 579])
    positions = torch.arange(579)
    ownership = KVOwnership(group_size=8, interleave=64)
    owners = torch.tensor([ownership.owner(int(pos)) for pos in positions])
    alive = positions < lengths[:, None]
    q = torch.randn(3, 4, 16, dtype=torch.float64, generator=rng)
    k = torch.randn(3, 579, 16, dtype=torch.float64, generator=rng)
    v = torch.randn(3, 579, 16, dtype=torch.float64, generator=rng)
    logits = (q @ k.transpose(1, 2)) * (16 ** -0.5)
    full = logits.masked_fill(~alive[:, None], -torch.inf).softmax(-1) @ v
    outs, lses, present = _partials(logits, v, torch.where(alive, owners, -1), 8)
    merged = lm.merge_attention_states(outs, lses, present)
    torch.testing.assert_close(merged, full, rtol=0, atol=1e-5)


def test_an_absent_shard_is_never_read():
    outs = torch.zeros(2, 1, 1, 3)
    outs[1] = float("nan")  # garbage an absent shard's kernel may leave
    lses = torch.tensor([[[0.5]], [[100.0]]])
    present = torch.tensor([[True], [False]])
    merged = lm.merge_attention_states(outs, lses, present)
    assert torch.equal(merged, torch.zeros(1, 1, 3))


def test_output_keeps_the_partial_dtype():
    outs = torch.ones(2, 1, 1, 4, dtype=torch.bfloat16)
    lses = torch.zeros(2, 1, 1)
    present = torch.ones(2, 1, dtype=torch.bool)
    assert lm.merge_attention_states(outs, lses, present).dtype == torch.bfloat16


def test_bad_inputs_are_refused():
    outs = torch.zeros(2, 1, 1, 4)
    lses = torch.zeros(2, 1, 1)
    with pytest.raises(lm.LseMergeError, match="float32"):
        lm.merge_attention_states(outs, lses.double(), torch.ones(2, 1, dtype=torch.bool))
    with pytest.raises(lm.LseMergeError, match="shapes disagree"):
        lm.merge_attention_states(outs, torch.zeros(3, 1, 1), torch.ones(3, 1, dtype=torch.bool))


def test_the_merge_does_no_host_synchronization():
    """Graph-capturable: no .item(), bool() or .tolist() on device data, and
    no tensor built from nothing (it would be a CPU tensor and need a
    host-to-device copy inside the capture; start 38 on B300 died on one)."""
    source = (ROOT / "batchgen" / "ops" / "attention" / "mla" / "lse_merge.py").read_text()
    body = source[source.index("def merge_attention_states"):]
    for call in (".item(", "bool(", ".tolist(", ".cpu(",
                 "torch.zeros(", "torch.ones(", "torch.full(", "torch.tensor("):
        assert call not in body, call
