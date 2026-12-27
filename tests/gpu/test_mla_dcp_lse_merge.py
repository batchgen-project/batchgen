"""DCP numeric spike (design v2 section 3), Blackwell only.

Decode context parallel stores each KV page on one rank of an 8-rank group
(``KVOwnership(8, 64)``), runs the trtllm-gen MLA decode over the rank's own
pages with ``return_lse``, and merges the 8 partial outputs by log-sum-exp.
This test checks that the merge reproduces the single call over the whole KV,
for dense block-table decode and for sparse top-k decode, at K3.1 geometry
(latent 512 + rope 64, 64-token pages). A rank that owns no token of a row
contributes nothing (its LSE is treated as minus infinity).
"""

import math

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="trtllm-gen MLA decode runs on Blackwell (SM10x) only",
)

from batchgen.ops.attention.mla import trtllm_gen_mla  # noqa: E402
from batchgen.ops.attention.mla.context_parallel import KVOwnership  # noqa: E402
from batchgen.ops.attention.mla.lse_merge import merge_attention_states  # noqa: E402

LORA, ROPE, PAGE, GROUP = 512, 64, 64, 8
WIDTH = LORA + ROPE
SCALE = 1.0 / math.sqrt(192)
LENGTHS = (37, 640, 2049, 4096, 7001)


def _decode(query, cache, tables, lengths, max_len, sparse_top_k=0):
    """The production launch, with natural-log LSE (head slices as needed)."""
    out, lse = trtllm_gen_mla.trtllm_gen_mla_decode(
        query, cache, tables, lengths, kv_lora_rank=LORA, max_seq_len=int(max_len),
        softmax_scale=SCALE, sparse_top_k=int(sparse_top_k), return_lse=True,
    )
    batch, _, heads, _ = query.shape
    return out.view(batch, heads, LORA).float(), lse.view(batch, heads).float()


def _merge(parts, owned):
    """The production merge over the 8 partial (out [B,H,L], lse [B,H])."""
    outs = torch.stack([out for out, _ in parts])
    lses = torch.stack([lse for _, lse in parts])
    return merge_attention_states(outs, lses, torch.stack(owned))


def _setup(heads, seed=0):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    pages_per_row = [(n + PAGE - 1) // PAGE for n in LENGTHS]
    total_pages = sum(pages_per_row)
    cache = (torch.randn(total_pages, PAGE, 1, WIDTH, device=device) * 0.5).bfloat16()
    perm = torch.randperm(total_pages, device=device)
    tables, start = [], 0
    for count in pages_per_row:
        tables.append(perm[start:start + count].tolist())
        start += count
    query = (torch.randn(len(LENGTHS), 1, heads, WIDTH, device=device) * 0.5).bfloat16()
    return device, cache, tables, query


@pytest.mark.parametrize("heads", [12, 96])
def test_dense_page_shards_merged_by_lse_equal_the_full_call(heads):
    device, cache, tables, query = _setup(heads)
    width = max(len(t) for t in tables)
    full_tables = torch.tensor([t + [0] * (width - len(t)) for t in tables],
                               dtype=torch.int32, device=device)
    lengths = torch.tensor(LENGTHS, dtype=torch.int32, device=device)
    ref, _ = _decode(query, cache, full_tables, lengths, max(LENGTHS))

    own = KVOwnership(GROUP, PAGE)
    parts, owned = [], []
    for rank in range(GROUP):
        local_tables, local_lengths = [], []
        for row, table in enumerate(tables):
            pages = [table[p] for p in own.owned_pages(len(table), PAGE, rank)]
            local_tables.append(pages)
            local_lengths.append(own.local_length(LENGTHS[row], rank))
        lw = max(1, max(len(t) for t in local_tables))
        local = torch.tensor([t + [0] * (lw - len(t)) for t in local_tables],
                             dtype=torch.int32, device=device)
        local_len = torch.tensor(local_lengths, dtype=torch.int32, device=device)
        parts.append(_decode(query, cache, local, local_len, lw * PAGE))
        owned.append(local_len > 0)
    merged = _merge(parts, owned)
    torch.testing.assert_close(merged, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("heads", [12, 96])
def test_sparse_top_k_shards_merged_by_lse_equal_the_full_call(heads):
    top_k = 2048
    device, cache, tables, query = _setup(heads, seed=1)
    own = KVOwnership(GROUP, PAGE)
    selected = []
    for row, n in enumerate(LENGTHS):
        k = min(top_k, n)
        positions = torch.randperm(n)[:k].sort().values.tolist()
        selected.append(positions)

    def rows_of(row, positions):
        table = tables[row]
        return [table[t // PAGE] * PAGE + t % PAGE for t in positions]

    def launch(per_row_positions):
        token_rows = torch.zeros(len(LENGTHS), 1, top_k, dtype=torch.int32, device=device)
        lens = []
        for row, positions in enumerate(per_row_positions):
            ids = rows_of(row, positions)
            if ids:
                token_rows[row, 0, :len(ids)] = torch.tensor(ids, dtype=torch.int32)
            lens.append(len(ids))
        lengths = torch.tensor(lens, dtype=torch.int32, device=device)
        return _decode(query, cache, token_rows, lengths, top_k, sparse_top_k=top_k), lengths

    (ref, _), _ = launch(selected)
    parts, owned = [], []
    for rank in range(GROUP):
        mine = [[t for t in positions if own.owner(t) == rank] for positions in selected]
        part, lengths = launch(mine)
        parts.append(part)
        owned.append(lengths > 0)
    merged = _merge(parts, owned)
    torch.testing.assert_close(merged, ref, atol=2e-2, rtol=2e-2)
