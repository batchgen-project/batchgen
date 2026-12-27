"""The dense NoPE-MLA decode step under context-parallel KV equals the step
under replicated KV (design v2 section 7, test (a)).

CPU processes over gloo play a TP attention group of G ranks. Each rank holds
its head slice of one attention module. The same full KV history is laid out
twice: replicated (every rank holds every token, the block table lists every
page) and context parallel (``KVOwnership(G, PAGE)``: a rank holds only the
pages it owns, its block table lists them in order, the step's new token is
written only by its owner at its local position). ``mla_decode_nope_core``
runs both, with a CPU reference standing in for the paged decode kernel; the
layer outputs (after the row-parallel ``o_proj`` all-reduce) must agree.
"""

import inspect
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

PAGE, NOPE, ROPE, LORA, VDIM, HIDDEN, HEADS_PER_RANK = 4, 8, 4, 16, 8, 32, 2
KV_DIM = LORA + ROPE


def _reference_decode(query, blocked_k, block_table, cache_seqlens, head_dim_v,
                      softmax_scale, schedule=None, return_lse=False):
    outs, lses = [], []
    for b in range(query.shape[0]):
        n = int(cache_seqlens[b])
        idx = torch.arange(n)
        keys = blocked_k[block_table[b, idx // PAGE].long(), idx % PAGE, 0, :].double()
        logits = query[b, 0].double() @ keys.T * softmax_scale  # [H, n]
        outs.append(torch.softmax(logits, dim=-1) @ keys[:, :head_dim_v])
        lses.append(torch.logsumexp(logits, dim=-1))
    out = torch.stack(outs).unsqueeze(1).to(query.dtype)
    lse = torch.stack(lses).unsqueeze(1).float()
    return (out, lse) if return_lse else out


class _Attn(nn.Module):
    """One rank's head slice of a NoPE MLA attention (no low-rank query, no
    output gate), cut from full weights every rank builds from one seed."""

    def __init__(self, rank, group_size, group, kv_shard):
        super().__init__()
        torch.manual_seed(3)
        heads = HEADS_PER_RANK * group_size
        q = torch.randn(heads * (NOPE + ROPE), HIDDEN) * 0.2
        kv_a = torch.randn(KV_DIM, HIDDEN) * 0.2
        kv_b = torch.randn(heads * (NOPE + VDIM), LORA) * 0.2
        o = torch.randn(HIDDEN, heads * VDIM) * 0.2
        h0, h1 = rank * HEADS_PER_RANK, (rank + 1) * HEADS_PER_RANK
        self.q_lora_rank = None
        self.num_heads = HEADS_PER_RANK
        self.qk_nope_head_dim, self.qk_rope_head_dim = NOPE, ROPE
        self.q_head_dim = NOPE + ROPE
        self.kv_lora_rank, self.v_head_dim = LORA, VDIM
        self.scaling = 0.09
        self.use_output_gate = False
        self.q_proj = nn.Linear(HIDDEN, HEADS_PER_RANK * (NOPE + ROPE), bias=False)
        self.q_proj.weight.data = q[h0 * (NOPE + ROPE):h1 * (NOPE + ROPE)].bfloat16()
        self.kv_a_proj_with_mqa = nn.Linear(HIDDEN, KV_DIM, bias=False)
        self.kv_a_proj_with_mqa.weight.data = kv_a.bfloat16()
        self.kv_a_layernorm = nn.Identity()
        self.kv_b_proj = nn.Linear(LORA, HEADS_PER_RANK * (NOPE + VDIM), bias=False)
        self.kv_b_proj.weight.data = kv_b[h0 * (NOPE + VDIM):h1 * (NOPE + VDIM)].bfloat16()
        self.o_proj = nn.Linear(HEADS_PER_RANK * VDIM, HIDDEN, bias=False)
        self.o_proj.weight.data = o[:, h0 * VDIM:h1 * VDIM].bfloat16()
        self.attn_tp_size, self.attn_tp_rank, self.attn_tp_group = group_size, rank, group
        self.kv_shard = kv_shard


def _layout(history, lengths, pages_of_row):
    """A paged cache holding ``history[b][pages_of_row[b]]`` row by row:
    (blocked_k [P, PAGE, 1, KV_DIM], block table [B, W])."""
    tables, chunks, next_page = [], [], 0
    for b, pages in enumerate(pages_of_row):
        row = []
        for p in pages:
            chunk = torch.zeros(PAGE, KV_DIM, dtype=torch.bfloat16)
            tokens = history[b][p * PAGE:(p + 1) * PAGE]
            chunk[:tokens.shape[0]] = tokens
            chunks.append(chunk)
            row.append(next_page)
            next_page += 1
        tables.append(row)
    chunks.append(torch.zeros(PAGE, KV_DIM, dtype=torch.bfloat16))  # page 0 of empty rows
    width = max(1, max(len(r) for r in tables))
    table = torch.tensor([r + [next_page] * (width - len(r)) for r in tables], dtype=torch.int32)
    return torch.stack(chunks).unsqueeze(2), table


def _worker(rank, group_size, init_file, lengths, out_path):
    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=group_size)
    try:
        from batchgen.ops.attention.mla import paged_decode
        from batchgen.ops.attention.mla.context_parallel import KVOwnership
        from batchgen.ops.attention.mla.kv_shard import ContextParallelKV, ReplicatedKV
        from batchgen.models.moonshotai.kimi_linear.serving_modules import mla_decode_nope_core

        paged_decode.mla_paged_decode = _reference_decode
        torch.manual_seed(11)
        batch = len(lengths)
        # lengths include the step's new token; history holds the n - 1 before it.
        history = [torch.randn(n, KV_DIM).bfloat16() for n in lengths]
        hidden = (torch.randn(batch, 1, HIDDEN) * 0.5).bfloat16()
        cache_seqlens = torch.tensor(lengths, dtype=torch.int32)
        own = KVOwnership(group_size, PAGE)
        group = dist.group.WORLD

        def run(kv_shard, pages_of_row, position_of):
            attn = _Attn(rank, group_size, group, kv_shard)
            blocked_k, table = _layout(history, lengths, pages_of_row)

            def bind(k_tensor):
                for b, n in enumerate(lengths):
                    where = position_of(n - 1)
                    if where is not None:  # this rank stores the new token
                        page = int(table[b, where // PAGE])
                        blocked_k[page, where % PAGE, 0] = k_tensor[b, 0, 0]
                return blocked_k, table, k_tensor

            with torch.no_grad():
                out, _ = mla_decode_nope_core(attn, hidden, cache_seqlens=cache_seqlens,
                                              bind_kv_write=bind)
            return out.double()

        full_pages = [list(range(-(-n // PAGE))) for n in lengths]
        replicated = run(ReplicatedKV(), full_pages, lambda t: t)
        owned_pages = [own.owned_pages(-(-n // PAGE), PAGE, rank) for n in lengths]
        cp = run(ContextParallelKV(own, rank, group), owned_pages,
                 lambda t: own.local_position(t) if own.owner(t) == rank else None)
        torch.save((cp, replicated), f"{out_path}.{rank}")
    finally:
        dist.destroy_process_group()


def _serving_supports_kv_shard() -> bool:
    from batchgen.models.moonshotai.kimi_linear.serving_modules import mla_decode_nope_core

    return "kv_shard" in inspect.getsource(mla_decode_nope_core)


@pytest.mark.skipif(
    not _serving_supports_kv_shard(),
    reason="requires kv_shard wiring in mla_decode_nope_core",
)
@pytest.mark.parametrize("group_size", [2, 4])
def test_dense_decode_step_under_context_parallel_equals_replicated(group_size):
    # Rows shorter than one page (absent from every rank but 0), a row ending
    # at a page boundary, rows of several cycles with a ragged tail.
    lengths = [1, PAGE, PAGE * group_size + 1, 3 * PAGE * group_size + 3, 2 * PAGE * group_size]
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "init"), os.path.join(tmp, "out")
        mp.spawn(_worker, args=(group_size, init_file, lengths, out_path),
                 nprocs=group_size, join=True)
        for rank in range(group_size):
            cp, replicated = torch.load(f"{out_path}.{rank}")
            torch.testing.assert_close(cp, replicated, atol=3e-2, rtol=3e-2)
