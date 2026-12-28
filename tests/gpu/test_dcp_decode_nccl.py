"""Decode context parallel on 8 Blackwell GPUs equals replicated KV (design
v2 section 7, test (c)).

Eight NCCL ranks play the TP8 decode attention group at K3.1 geometry
(96 heads, 12 per rank; latent 512 + rope 64; 64-token pages). One full KV
history is laid out twice: replicated (every rank holds every page) and
context parallel (``KVOwnership(8, 64)``: a rank holds its own pages, its
table lists them in order, a row it holds nothing of reads a pad page). Both
run the production launches and the production group ops:

- dense: ``serving_modules.mla_decode_nope_core`` (trtllm-gen decode, the
  query all-gather, the packed all-to-all merge, the o_proj all-reduce);
- sparse: ``dsa_decode.sparse_mla_attention`` over a selection made from one
  set of global scores, replicated as the global top-k, context parallel as
  each rank's local top-k through ``ContextParallelKV.select`` (the
  distributed top-k), with the r3 selected-position transform.

Each rank's output under context parallel must equal its replicated output
within the kernel-validation tolerance. Run on the node:
``python -m pytest -q tests/gpu/test_dcp_decode_nccl.py``.
"""

import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

GROUP = 8
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < GROUP
    or torch.cuda.get_device_capability()[0] != 10,
    reason="needs 8 Blackwell (SM10x) GPUs",
)

PAGE, NOPE, ROPE, LORA, VDIM, HIDDEN, HEADS = 64, 128, 64, 512, 128, 1024, 12
KV_DIM = LORA + ROPE
TOPK = 2048
LENGTHS = (1, 64, 65, 511, 513, 2047, 2048, 2049, 5000, 9001)


class _Attn(nn.Module):
    """One rank's 12-head slice of a NoPE MLA attention, cut from full
    weights every rank builds from one seed."""

    def __init__(self, rank, group, kv_shard, device):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(3)
        total = HEADS * GROUP
        q = torch.randn(total * (NOPE + ROPE), HIDDEN, generator=g) * 0.05
        kv_a = torch.randn(KV_DIM, HIDDEN, generator=g) * 0.05
        kv_b = torch.randn(total * (NOPE + VDIM), LORA, generator=g) * 0.05
        o = torch.randn(HIDDEN, total * VDIM, generator=g) * 0.05
        h0, h1 = rank * HEADS, (rank + 1) * HEADS
        self.q_lora_rank = None
        self.num_heads = HEADS
        self.qk_nope_head_dim, self.qk_rope_head_dim = NOPE, ROPE
        self.q_head_dim = NOPE + ROPE
        self.kv_lora_rank, self.v_head_dim = LORA, VDIM
        self.scaling = (NOPE + ROPE) ** -0.5
        self.use_output_gate = False
        self.q_proj = nn.Linear(HIDDEN, HEADS * (NOPE + ROPE), bias=False)
        self.q_proj.weight.data = q[h0 * (NOPE + ROPE):h1 * (NOPE + ROPE)]
        self.kv_a_proj_with_mqa = nn.Linear(HIDDEN, KV_DIM, bias=False)
        self.kv_a_proj_with_mqa.weight.data = kv_a
        self.kv_a_layernorm = nn.Identity()
        self.kv_b_proj = nn.Linear(LORA, HEADS * (NOPE + VDIM), bias=False)
        self.kv_b_proj.weight.data = kv_b[h0 * (NOPE + VDIM):h1 * (NOPE + VDIM)]
        self.o_proj = nn.Linear(HEADS * VDIM, HIDDEN, bias=False)
        self.o_proj.weight.data = o[:, h0 * VDIM:h1 * VDIM]
        self.to(device=device, dtype=torch.bfloat16)
        self.attn_tp_size, self.attn_tp_rank, self.attn_tp_group = GROUP, rank, group
        self.kv_shard = kv_shard


def _layout(history, pages_of_row, device):
    """A paged cache holding ``history[b]``'s listed pages row by row, plus
    one zero pad page every empty row's column 0 names."""
    chunks, tables = [], []
    for b, pages in enumerate(pages_of_row):
        row = []
        for p in pages:
            chunk = torch.zeros(PAGE, KV_DIM, dtype=torch.bfloat16)
            tokens = history[b][p * PAGE:(p + 1) * PAGE]
            chunk[:tokens.shape[0]] = tokens
            row.append(len(chunks))
            chunks.append(chunk)
        tables.append(row)
    pad = len(chunks)
    chunks.append(torch.zeros(PAGE, KV_DIM, dtype=torch.bfloat16))
    width = max(1, max(len(r) for r in tables))
    table = torch.tensor([r + [pad] * (width - len(r)) for r in tables], dtype=torch.int32)
    return torch.stack(chunks).unsqueeze(2).to(device), table.to(device)


def _worker(rank, init_file, out_path):
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}",
                            rank=rank, world_size=GROUP)
    try:
        from batchgen.ops.attention.mla.context_parallel import KVOwnership
        from batchgen.ops.attention.mla.kv_shard import (
            ContextParallelKV, ReplicatedKV, global_positions,
        )
        from batchgen.models.moonshotai.kimi_linear import dsa_decode
        from batchgen.models.moonshotai.kimi_linear.serving_modules import (
            mla_decode_nope_core,
        )

        group = dist.group.WORLD
        own = KVOwnership(GROUP, PAGE)
        g = torch.Generator(device="cpu").manual_seed(11)
        batch = len(LENGTHS)
        history = [(torch.randn(n, KV_DIM, generator=g) * 0.5).bfloat16() for n in LENGTHS]
        hidden = (torch.randn(batch, 1, HIDDEN, generator=g) * 0.5).bfloat16().to(device)
        scores = [torch.randperm(n, generator=g).float() for n in LENGTHS]  # distinct
        # The last rank owns keys in this long row but no global winners.
        scores[LENGTHS.index(5000)][torch.arange(5000) // PAGE % GROUP == GROUP - 1] -= 5000
        lengths = torch.tensor(LENGTHS, dtype=torch.int32, device=device)
        full_pages = [list(range(-(-n // PAGE))) for n in LENGTHS]
        mine_pages = [own.owned_pages(-(-n // PAGE), PAGE, rank) for n in LENGTHS]
        layouts = {"replicated": (ReplicatedKV(), full_pages),
                   "cp": (ContextParallelKV(own, rank, group), mine_pages)}
        results = {}

        # --- dense: the whole MLA decode step --------------------------------
        for name, (kv, pages) in layouts.items():
            attn = _Attn(rank, group, kv, device)
            blocked_k, table = _layout(history, pages, device)

            def bind(k_tensor, name=name, kv=kv, blocked_k=blocked_k, table=table):
                for b, n in enumerate(LENGTHS):
                    t = n - 1
                    if name == "cp" and own.owner(t) != rank:
                        continue
                    where = own.local_position(t) if name == "cp" else t
                    blocked_k[int(table[b, where // PAGE]), where % PAGE, 0] = k_tensor[b, 0, 0]
                return blocked_k, table, k_tensor

            with torch.no_grad():
                out, _ = mla_decode_nope_core(attn, hidden, cache_seqlens=lengths,
                                              bind_kv_write=bind)
            results[f"dense_{name}"] = out.float().cpu()

        # --- sparse: selection + attention over the selected keys ------------
        q = (torch.randn(batch, 1, HEADS * GROUP, KV_DIM, generator=g) * 0.5).bfloat16()
        q_mine = q[:, :, rank * HEADS:(rank + 1) * HEADS].to(device)
        selects_topk = lengths > TOPK
        for name, (kv, pages) in layouts.items():
            attn = _Attn(rank, group, kv, device)
            blocked_k, table = _layout(history, pages, device)
            step = kv.step(lengths)
            if name == "replicated":
                positions = torch.full((batch, TOPK), -1, dtype=torch.long)
                for b, n in enumerate(LENGTHS):
                    if n > TOPK:
                        positions[b] = torch.topk(scores[b], TOPK).indices
                selection = kv.select(positions.to(device), None, selects_topk, step, TOPK)
            else:
                width = min(TOPK, kv.local_max_length(max(LENGTHS)))
                positions = torch.full((batch, width), -1, dtype=torch.long)
                local_scores = torch.full((batch, width), float("-inf"))
                for b, n in enumerate(LENGTHS):
                    local_n = own.local_length(n, rank)
                    if n <= TOPK or local_n == 0:
                        continue
                    local = torch.arange(local_n)
                    glob = global_positions(own, local, rank)
                    top = torch.topk(scores[b][glob], min(width, local_n))
                    positions[b, :top.indices.numel()] = local[top.indices]
                    local_scores[b, :top.values.numel()] = top.values
                selection = kv.select(positions.to(device), local_scores.to(device),
                                      selects_topk, step, TOPK)
            with torch.no_grad():
                out = dsa_decode.sparse_mla_attention(
                    attn, q_mine[..., LORA:].contiguous(), q_mine[..., :LORA].contiguous(),
                    blocked_k, table, lengths, selection, PAGE, step,
                )
            results[f"sparse_{name}"] = out.float().cpu()
        torch.save(results, f"{out_path}.{rank}")
    finally:
        dist.destroy_process_group()


def test_context_parallel_decode_equals_replicated_on_eight_gpus():
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "init"), os.path.join(tmp, "out")
        mp.spawn(_worker, args=(init_file, out_path), nprocs=GROUP, join=True)
        for rank in range(GROUP):
            res = torch.load(f"{out_path}.{rank}")
            torch.testing.assert_close(res["dense_cp"], res["dense_replicated"],
                                       atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(res["sparse_cp"], res["sparse_replicated"],
                                       atol=2e-2, rtol=2e-2)


def _capture_worker(rank, init_file, out_path):
    """The DCP group ops captured in one CUDA graph and replayed, against the
    same ops run eagerly (a captured decode step is how the server runs them;
    start 38 died on a host-to-device copy inside capture)."""
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}",
                            rank=rank, world_size=GROUP)
    try:
        from batchgen.ops.attention.mla.context_parallel import KVOwnership
        from batchgen.ops.attention.mla.kv_shard import ContextParallelKV

        kv = ContextParallelKV(KVOwnership(GROUP, PAGE), rank, dist.group.WORLD)
        g = torch.Generator(device="cpu").manual_seed(5 + rank)
        batch, width = 6, 64
        lengths = torch.tensor([1, 70, 600, 2049, 3000, 9000], dtype=torch.int32, device=device)
        query = (torch.randn(batch, 1, HEADS, KV_DIM, generator=g) * 0.5).bfloat16().to(device)
        out = (torch.randn(batch, 1, HEADS * GROUP, LORA, generator=g) * 0.5).bfloat16().to(device)
        lse = torch.randn(batch, 1, HEADS * GROUP, generator=g).float().to(device)
        scores = torch.randn(batch, width, generator=g).float().to(device)
        positions = torch.randint(0, 900, (batch, width), generator=g).to(device)
        selects = lengths > TOPK

        def ops():
            step = kv.step(lengths)
            gathered = kv.gather_query(query)
            selection = kv.select(positions, scores, selects, step, TOPK)
            merged = kv.combine(out, lse, step, present=selection.present)
            return gathered, merged, selection.positions, selection.counts

        eager = [t.clone() for t in ops()]
        torch.cuda.synchronize()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            ops()  # warm-up on the side stream, as the server does
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = ops()
        graph.replay()
        torch.cuda.synchronize()
        same = all(torch.equal(a, b) for a, b in zip(eager, captured))
        torch.save(same, f"{out_path}.{rank}")
    finally:
        # No destroy_process_group here: with a captured graph still holding
        # the communicator's work, destroying the group hangs every rank (seen
        # on B300, all eight results already saved). Process exit releases it.
        pass


def test_context_parallel_group_ops_capture_in_a_cuda_graph():
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "init"), os.path.join(tmp, "out")
        mp.spawn(_capture_worker, args=(init_file, out_path), nprocs=GROUP, join=True)
        assert all(torch.load(f"{out_path}.{rank}") for rank in range(GROUP))


def _skip_worker(rank, init_file):
    from batchgen.ops.attention.mla.context_parallel import KVOwnership
    from batchgen.ops.attention.mla.kv_shard import ContextParallelKV, global_positions
    from batchgen_kernels.attention.dcp_nvlink import DcpNvlinkWorkspace
    from batchgen_kernels.attention.dsa.selected_page_table import transform_selected_positions_out

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}",
                            rank=rank, world_size=GROUP)
    try:
        group = dist.group.WORLD
        own = KVOwnership(GROUP, PAGE)
        kv = ContextParallelKV(own, rank, group)
        batch = 512  # More than the 256 CTA cap, with multiple visits per ring.
        width = kv.local_max_length(2049)
        lengths = torch.tensor([1, 2047, 2048, 2049] * (batch // 4),
                               dtype=torch.int32, device=device)
        local = torch.arange(width, dtype=torch.int32, device=device)
        global_ids = global_positions(own, local, rank)
        pages = (width + PAGE - 1) // PAGE
        table = torch.arange(1, 1 + batch * pages, dtype=torch.int32,
                             device=device).view(batch, -1)
        out = torch.full((batch, GROUP, LORA), rank + 1, dtype=torch.bfloat16, device=device)
        lse = torch.full((batch, GROUP), rank * 0.25, device=device)
        rank_lse = torch.arange(GROUP, dtype=torch.float32, device=device)[:, None] * 0.25
        valid = torch.tensor([batch - 1], dtype=torch.int32, device=device)
        with DcpNvlinkWorkspace(group, batch, GROUP, LORA, max_width=width) as ws:
            kv._nvlink_workspaces.update({False: ws, True: ws})

            def run(skip):
                step = kv.step(lengths)
                live = global_ids < lengths[:, None]
                positions = torch.where(live, local, -1)
                scores = torch.where(live, global_ids.float(), -torch.inf)
                selection = kv.select(positions, scores, lengths > TOPK, step, TOPK,
                                      total_seqlen=lengths if skip else None)
                ids = torch.empty_like(selection.positions)
                sizes = torch.empty_like(lengths)
                transform_selected_positions_out(
                    table, step.local_seqlens, selection.positions, ids, sizes,
                    page_size=PAGE, selection_seqlens=lengths,
                    selected_counts=selection.counts, num_valid_tokens=valid,
                )
                merged = ws.dcp_push_combine(out, lse, selection.present)
                # IPC returns only the output. Reconstruct the effective LSE
                # from the same rank-dependent partials and presence mask.
                combined_lse = rank_lse.masked_fill(~selection.present, -torch.inf).logsumexp(0)
                # Both calls borrow the same workspace outputs.
                return tuple(t.clone() for t in (
                    selection.positions, selection.counts, ws._holders.view(GROUP, batch),
                    selection.present, ids, sizes, merged, combined_lse,
                ))

            for invalid in (lengths.cpu(), lengths.long(), lengths[:, None],
                            lengths.repeat_interleave(2)[::2]):
                with pytest.raises(RuntimeError, match="total_seqlen"):
                    ws.dcp_topk_merge(out[:, 0, :width].float(), local.expand(batch, -1),
                                      TOPK, PAGE, total_seqlen=invalid)

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                run(True)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = run(True)
            checks = []
            for _ in range(8):
                lengths[:-1].copy_(lengths[:-1].roll(1))
                lengths[-1] = 1  # graph padding
                reference = run(False)
                graph.replay()
                short = lengths <= TOPK
                pos, counts, holders, present, ids, sizes, merged, combined_lse = captured
                local_lengths = kv.step(lengths).local_seqlens
                local_lengths[-1] = 0
                offsets = torch.arange(TOPK, device=device)
                expected_ids = torch.where(offsets < local_lengths[:, None],
                                           table[:, :1] * PAGE + offsets, -1)
                checks.extend([
                    (ids[short] == expected_ids[short]).all(),
                    (sizes[short] == local_lengths[short]).all(),
                    (pos[short] == -1).all(), (counts[short] == 0).all(),
                    (~holders[:, short]).all(),
                    (present[:, short] == kv.step(lengths).present[:, short]).all(),
                    (pos[~short] == reference[0][~short]).all(),
                    (counts[~short] == reference[1][~short]).all(),
                    (holders[:, ~short] == reference[2][:, ~short]).all(),
                    (present == reference[3]).all(), (ids == reference[4]).all(),
                    (sizes == reference[5]).all(), (merged == reference[6]).all(),
                    (combined_lse == reference[7]).all(),
                    (sizes[-1] == 0), (ids[-1] == -1).all(),
                ])
            del graph
        assert torch.stack(checks).all()
    finally:
        dist.destroy_process_group()


def test_ipc_skip_short_rows_across_graph_replays(tmp_path):
    mp.spawn(_skip_worker, args=(str(tmp_path / "init"),), nprocs=GROUP)
