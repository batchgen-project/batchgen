"""Decode attention under context-parallel KV equals attention over the whole KV.

The tensor ownership identities are checked exhaustively against
``KVOwnership``; the group path runs on CPU processes over gloo: each rank
holds only the tokens it owns, gathers the query heads of the group, computes
every head's attention over its own tokens with a float64 softmax, and
``ContextParallelKV.combine`` returns its own heads' attention over all
tokens, compared with the full attention.
"""

import math
import os
import tempfile

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen.ops.attention.mla.context_parallel import KVOwnership
from batchgen.ops.attention.mla import kv_shard as ks


@pytest.mark.parametrize("group, interleave", [(2, 1), (3, 4), (8, 64)])
def test_tensor_identities_match_the_scalar_ownership(group, interleave):
    own = KVOwnership(group, interleave)
    positions = torch.arange(0, 3 * group * interleave + 5, dtype=torch.int32)
    owners = ks.owner_of(own, positions)
    local = ks.local_positions(own, positions)
    for t in positions.tolist():
        assert owners[t] == own.owner(t)
        assert local[t] == own.local_position(t)
        assert ks.global_positions(own, local[t:t + 1], own.owner(t)).item() == t
    lengths = positions  # every length from 0 up
    ranks = torch.arange(group, dtype=torch.int32).unsqueeze(1)
    per_rank = ks.local_lengths(own, lengths, ranks)
    for n in lengths.tolist():
        for r in range(group):
            assert per_rank[r, n] == own.local_length(n, r)
        assert int(per_rank[:, n].sum()) == n


def test_replicated_kv_is_the_identity():
    kv = ks.ReplicatedKV()
    lengths = torch.tensor([1, 5, 300], dtype=torch.int32)
    step = kv.step(lengths)
    assert torch.equal(step.local_seqlens, lengths)
    assert step.present is None  # nothing is merged, so nothing is computed
    q = torch.randn(3, 1, 4, 8)
    assert kv.gather_query(q) is q
    assert kv.combine(q, None, step) is q
    assert kv.needs_lse is False


def _attention(query, keys, values, scale):
    """query [H, D], keys [L, D], values [L, Dv] -> (out [H, Dv], lse [H]) in float64."""
    logits = scale * query.double() @ keys.double().T
    lse = torch.logsumexp(logits, dim=-1)
    return torch.softmax(logits, dim=-1) @ values.double(), lse


def _worker(rank, group_size, interleave, init_file, heads, lengths, seed, out_path):
    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=group_size)
    try:
        torch.manual_seed(seed)  # every rank builds the same full problem
        width, value_width, scale = 24, 16, 0.3
        batch = len(lengths)
        all_heads = heads * group_size
        q_full = torch.randn(batch, all_heads, width)
        keys = [torch.randn(n, width) for n in lengths]
        values = [torch.randn(n, value_width) for n in lengths]

        own = KVOwnership(group_size, interleave)
        kv = ks.ContextParallelKV(own, rank, dist.group.WORLD)
        step = kv.step(torch.tensor(lengths, dtype=torch.int32))
        mine = q_full[:, rank * heads:(rank + 1) * heads].unsqueeze(1).bfloat16()
        gathered = kv.gather_query(mine)
        assert torch.equal(gathered.squeeze(1), q_full.bfloat16())

        out = torch.zeros(batch, 1, all_heads, value_width, dtype=torch.bfloat16)
        lse = torch.zeros(batch, 1, all_heads, dtype=torch.float32)
        for b, n in enumerate(lengths):
            owned = [t for t in range(n) if own.owner(t) == rank]
            assert len(owned) == int(step.local_seqlens[b])
            if not owned:
                out[b].fill_(float("nan"))  # an absent row's kernel output is garbage
                continue
            o, l = _attention(gathered[b, 0].float(), keys[b][owned], values[b][owned], scale)
            out[b, 0] = o.bfloat16()
            lse[b, 0] = l.float()
        result = kv.combine(out, lse, step)  # [B, 1, heads, Dv]

        ref = torch.stack([
            _attention(gathered[b, 0, rank * heads:(rank + 1) * heads].float(),
                       keys[b], values[b], scale)[0]
            for b in range(batch)
        ])
        torch.save((result.squeeze(1).double(), ref), f"{out_path}.{rank}")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("group_size, interleave, heads", [(2, 1, 3), (4, 8, 2), (8, 4, 2)])
def test_context_parallel_combine_equals_full_attention(group_size, interleave, heads):
    # Lengths cover rows absent from some ranks (shorter than one cycle) and
    # rows of several cycles with a ragged tail.
    lengths = [1, interleave + 1, 3 * group_size * interleave + 2, 2 * interleave * group_size]
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        out_path = os.path.join(tmp, "result")
        mp.spawn(_worker, args=(group_size, interleave, init_file, heads, lengths, 7, out_path),
                 nprocs=group_size, join=True)
        for rank in range(group_size):
            result, ref = torch.load(f"{out_path}.{rank}")
            torch.testing.assert_close(result, ref, atol=2e-2, rtol=2e-2)


def test_replicated_selection_is_the_scorers_top_k():
    kv = ks.ReplicatedKV()
    positions = torch.tensor([[5, 2, -1], [0, 1, 2]])
    selection = kv.select(positions, None, torch.tensor([True, False]),
                          kv.step(torch.tensor([9, 3])), 3)
    assert selection.positions is positions
    assert selection.counts is None and selection.present is None
    assert kv.local_max_length(4097) == 4097


def _select_worker(rank, group_size, init_file, out_path):
    dist.init_process_group("gloo", init_method=f"file://{init_file}",
                            rank=rank, world_size=group_size)
    try:
        own = KVOwnership(group_size, 4)
        kv = ks.ContextParallelKV(own, rank, dist.group.WORLD)
        # Row 0: long (selects by top-k), 40 tokens; row 1: short, 3 tokens
        # (only rank 0 holds any). Scores are a function of the global
        # position, so the global top-k is known: the k highest positions.
        lengths = torch.tensor([40, 3], dtype=torch.int32)
        step = kv.step(lengths)
        k = 6
        width = min(k, kv.local_max_length(40))
        positions = torch.full((2, width), -1, dtype=torch.int32)
        scores = torch.full((2, width), float("-inf"))
        local = [t for t in range(40) if own.owner(t) == rank]
        best = sorted(local, reverse=True)[:width]
        for j, t in enumerate(best):
            positions[0, j] = own.local_position(t)
            scores[0, j] = float(t)
        selection = kv.select(positions, scores, torch.tensor([True, False]), step, k)
        winners = set(range(40 - k, 40))
        mine = sorted((t for t in winners if own.owner(t) == rank), reverse=True)
        got = selection.positions[0, :int(selection.counts[0])].tolist()
        assert got == [own.local_position(t) for t in mine], (rank, got, mine)
        # Row 1 takes every local key: its contributors are the token holders.
        assert selection.present[:, 1].tolist() == [g == 0 for g in range(group_size)]
        assert selection.present[:, 0].tolist() == [
            any(own.owner(t) == g for t in winners) for g in range(group_size)]
        torch.save(True, f"{out_path}.{rank}")
    finally:
        dist.destroy_process_group()


def test_context_parallel_selection_keeps_this_ranks_winners():
    with tempfile.TemporaryDirectory() as tmp:
        init_file, out_path = os.path.join(tmp, "init"), os.path.join(tmp, "out")
        mp.spawn(_select_worker, args=(4, init_file, out_path), nprocs=4, join=True)
        assert all(torch.load(f"{out_path}.{r}") for r in range(4))


def test_prepared_masked_dcp_combine(monkeypatch):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    cp = 2
    batch, heads, width = 3, 2, 8
    group = object()
    comm = ModuleType("flashinfer.comm")
    ws = torch.empty(1, dtype=torch.uint8)
    graph_ws = torch.empty_like(ws)
    comm.decode_cp_a2a_lse_reduce_create_workspace = Mock(side_effect=[ws, graph_ws])
    calls = []
    mask = torch.tensor([[True, False, True], [True, False, False]])
    partials = torch.randn(cp, batch, 1, cp * heads, width).bfloat16()
    lses = torch.randn(cp, batch, 1, cp * heads)
    partials[1, 2] = torch.nan  # garbage from an absent source
    lses[:, 1] = -torch.inf
    lses[:, 0, :, 0] = -torch.inf  # all excluded even though the row has holders

    def fused(o, lse, workspace, rank, size, lse_mode, *, mask, layout):
        assert (rank, size, layout, lse_mode) == (0, cp, "dst_major", "basee")
        assert mask.data_ptr() == present[0].data_ptr()
        assert o.data_ptr() == partials[0].data_ptr() and lse.data_ptr() == lses[0].data_ptr()
        assert o.shape == (batch, cp, heads, width) and lse.shape == o.shape[:-1]
        calls.append(workspace)
        # Simulate the native contract over both sources for rank zero's head slice.
        scores = lses[:, :, 0, :heads].masked_fill(~present.unsqueeze(-1), -torch.inf)
        weights = scores.softmax(dim=0).nan_to_num()
        values = partials[:, :, 0, :heads].masked_fill(~scores.isfinite().unsqueeze(-1), 0)
        return (values.float() * weights.unsqueeze(-1)).sum(dim=0).bfloat16()

    comm.decode_cp_a2a_lse_reduce = fused
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", comm)
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda outputs, obj, group: outputs.__setitem__(slice(None), [obj] * cp))
    kv = ks.ContextParallelKV(KVOwnership(cp, 1), 0, group)
    kv.prepare_combine_workspace(8, cp * heads, width, torch.bfloat16)
    kv.prepare_combine_workspace(8, cp * heads, width, torch.bfloat16)
    comm.decode_cp_a2a_lse_reduce_create_workspace.assert_called_once_with(
        max_tokens=8, local_heads=heads, head_dim=width, cp_size=cp,
        dtype=torch.bfloat16, group=group,
    )
    # Capture uses another stream. Both rendezvous complete before any combine.
    kv.prepare_combine_workspace(8, cp * heads, width, torch.bfloat16, capture=True)
    assert comm.decode_cp_a2a_lse_reduce_create_workspace.call_count == 2
    present = mask
    step = ks.KVShardStep(torch.ones(batch), ~present)
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarRead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    with NoScalarRead():
        result = kv.combine(partials[0], lses[0], step, present=present)
        with monkeypatch.context() as capture:
            capture.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
            capture.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
            replay = kv.combine(partials[0], lses[0], step, present=present)
    assert len(calls) == 2 and calls[0] is ws and calls[1] is graph_ws
    assert comm.decode_cp_a2a_lse_reduce_create_workspace.call_count == 2
    torch.testing.assert_close(result, replay)
    assert result.shape == (batch, 1, heads, width)
    assert result.isfinite().all()
    assert not result[1].count_nonzero() and not result[0, 0, 0].count_nonzero()
    torch.testing.assert_close(result[2], partials[0, 2, :, :heads])
    w = lses[:, 0, 0, 1].softmax(dim=0)
    expected = (partials[:, 0, 0, 1].float() * w[:, None]).sum(0).bfloat16()
    torch.testing.assert_close(result[0, 0, 1], expected)
    # An oversized batch, another dtype, or another head width keeps the generic collective.
    def generic(*args, **kwargs):
        raise LookupError("generic combine")
    monkeypatch.setattr(dist, "all_to_all_single", generic)
    for b, h, d, dtype in [(9, 4, 8, torch.bfloat16), (1, 6, 8, torch.bfloat16),
                            (1, 4, 16, torch.bfloat16), (1, 4, 8, torch.float16)]:
        with pytest.raises(LookupError, match="generic"):
            kv.combine(torch.empty(b, 1, h, d, dtype=dtype), torch.zeros(b, 1, h),
                       ks.KVShardStep(torch.ones(b), torch.ones(cp, b, dtype=torch.bool)))


def test_missing_dcp_workspace_warning(monkeypatch, caplog):
    import sys
    from types import ModuleType

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", ModuleType("flashinfer.comm"))
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda outputs, obj, group: outputs.__setitem__(0, obj))
    kv = ks.ContextParallelKV(KVOwnership(2, 1), 1, object())
    kv.prepare_combine_workspace(8, 4, 8, torch.bfloat16)
    assert "decode_cp_a2a_lse_reduce" in caplog.text and kv._fused_combine is None


def test_dcp_refuses_workspace_creation_inside_capture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    kv = ks.ContextParallelKV(KVOwnership(2, 1), 0, object())
    with pytest.raises(ks.ContextParallelError, match="before CUDA graph capture"):
        kv.prepare_combine_workspace(8, 4, 8, torch.bfloat16)


def test_generic_combine_zeros_all_excluded_heads(monkeypatch):
    kv = ks.ContextParallelKV(KVOwnership(2, 1), 0, object())
    # Both ranks' inputs are identical, so this simulates rank zero's receive.
    def exchange(received, send, group):
        received.copy_(send[0].expand_as(received))
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    out = torch.ones(2, 1, 4, 8, dtype=torch.bfloat16)
    out[0] = torch.nan
    lse = torch.zeros(2, 1, 4)
    lse[1, :, 0] = -torch.inf
    present = torch.tensor([[False, True], [False, True]])
    result = kv.combine(out, lse, ks.KVShardStep(torch.ones(2), present))
    assert result.isfinite().all()
    assert not result[0].count_nonzero() and not result[1, 0, 0].count_nonzero()
    assert result[1, 0, 1].eq(1).all()


def _native_combine_worker(rank, init_file):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        kv = ks.ContextParallelKV(KVOwnership(2, 1), rank, dist.group.WORLD)
        for capture in (False, True):
            kv.prepare_combine_workspace(4, 4, 8, torch.bfloat16, capture=capture)
        assert all(kv._nvlink_workspaces.get(c) is not None or kv._combine_workspaces.get(c) is not None
                   for c in (False, True))
        device = torch.device("cuda", rank)
        heads = torch.arange(4, device=device, dtype=torch.bfloat16)
        out = (heads + 4 * rank).view(1, 1, 4, 1).expand(4, 1, 4, 8).contiguous()
        lse = torch.full((4, 1, 4), math.log(3.0) * rank, device=device)
        present = torch.tensor([[True, True, False, True], [True, False, False, True]],
                               device=device)
        out[2:] = torch.nan
        lse[3] = -torch.inf  # all absent by LSE even though nominal holders exist
        if rank == 1:
            out[1] = torch.nan
        step = ks.KVShardStep(present[rank].int(), present)
        eager = kv.combine(out, lse, step)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = kv.combine(out, lse, step)
        graph.replay()
        expected = torch.zeros_like(captured)
        local = heads[2 * rank:2 * rank + 2].view(2, 1)
        expected[0] = local + 3
        expected[1] = local
        torch.testing.assert_close(eager, expected)
        torch.testing.assert_close(captured, expected)
        present[:, 0] = False
        graph.replay()
        expected[0] = 0
        torch.testing.assert_close(captured, expected)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two peer-accessible CUDA devices")
def test_native_dcp_graph_replays_empty_rows():
    import inspect

    comm = pytest.importorskip("flashinfer.comm")
    op = getattr(comm, "decode_cp_a2a_lse_reduce", None)
    if op is None or "mask" not in inspect.signature(op).parameters:
        pytest.skip("requires masked FlashInfer DCP reduction")
    if not dist.is_nccl_available() or not torch.cuda.can_device_access_peer(0, 1):
        pytest.skip("requires NCCL peer access")
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_native_combine_worker, args=(os.path.join(tmp, "init"),), nprocs=2, join=True)


def test_replicated_query_geometry_preserves_masked_combine_guard(monkeypatch, caplog):
    import sys
    from types import ModuleType
    from unittest.mock import Mock

    comm = ModuleType("flashinfer.comm")
    # Older bindings expose both symbols but have no mask/layout arguments.
    comm.decode_cp_a2a_lse_reduce = lambda o, lse, workspace, rank, size: None
    comm.decode_cp_a2a_lse_reduce_create_workspace = Mock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", comm)
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda outputs, obj, group: outputs.__setitem__(slice(None), [obj] * 8))
    kv = ks.kv_shard_for(KVOwnership(8, 64), 2, object(), replicated_query_heads=96)
    kv.prepare_combine_workspace(8, 96, 512, torch.bfloat16)
    comm.decode_cp_a2a_lse_reduce_create_workspace.assert_not_called()
    assert kv._fused_combine is None and "lacks masked destination-major reduction" in caplog.text
    for invalid in (12, 24):
        with pytest.raises(ks.ContextParallelError, match="Replicated query"):
            kv.gather_query(torch.empty(1, 1, invalid, 576))
