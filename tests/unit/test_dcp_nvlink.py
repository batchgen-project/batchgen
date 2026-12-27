"""Decode IPC workspace setup, ordering contracts, and native graph parity."""

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from batchgen.ops.attention.mla.context_parallel import KVOwnership
from batchgen.ops.attention.mla.dcp_select import dcp_select_topk
from batchgen.ops.attention.mla.kv_shard import ContextParallelKV, KVShardStep
from batchgen_kernels.attention import dcp_nvlink as ipc


def test_aot_registration():
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels"
    setup = ast.parse((root / "setup.py").read_text())
    name = "batchgen_kernels.attention._C_dcp_nvlink"
    entries = [node for node in ast.walk(setup) if isinstance(node, ast.Call)
               and any(kw.arg == "name" and isinstance(kw.value, ast.Constant)
                       and kw.value.value == name for kw in node.keywords)]
    entry, = entries
    kw = {arg.arg: arg.value for arg in entry.keywords}
    source, = ast.literal_eval(kw["sources"])
    assert (root / source).is_file()
    assert "_sm80_flags" in ast.unparse(kw["extra_compile_args"])
    assert f'"{name}"' in (root / "_jit_registry.py").read_text()


def test_native_storage_and_normal_launch_contract():
    """The staging storage is cudaMalloc'd and exchanged by legacy CUDA IPC,
    never PyTorch storage: expandable segments are VMM allocations that
    cudaIpcGetMemHandle cannot export. Kernels use a normal launch."""
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels"
    source = (root / "src" / "attention" / "dcp_nvlink.cu").read_text()
    for call in ("cudaMalloc(&local_ptr_", "cudaIpcGetMemHandle", "cudaIpcOpenMemHandle",
                 "cudaIpcMemLazyEnablePeerAccess", "cudaIpcCloseMemHandle", "cudaFree(local_ptr_)"):
        assert call in source, call
    assert "cudaLaunchCooperativeKernel" not in source
    assert "kernel<<<blocks, Threads, 0, stream>>>" in source
    wrapper = (root / "attention" / "dcp_nvlink.py").read_text()
    assert "map_peer_storage" not in wrapper and "_share_cuda_" not in wrapper


def test_group_setup_reports_peer_failure(monkeypatch):
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)

    def exchange(result, local, group):
        result[:] = [local, ("GPU has no peer mapping", None)]

    monkeypatch.setattr(dist, "all_gather_object", exchange)
    with pytest.raises(ipc.NvlinkUnavailable, match="rank 1: GPU has no peer mapping"):
        ipc._collect(None, lambda: True)


def test_topology_uses_gpu_identity(monkeypatch):
    peers = [("node", "first", (8, 96)), ("node", "second", (8, 96))]
    can_access = Mock(return_value=True)
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", can_access)
    ipc._check_peers(peers, {"second": 0, "first": 1}, 0, 1)
    can_access.assert_called_once_with(1, 0)
    with pytest.raises(ipc.NvlinkUnavailable, match="peer access"):
        ipc._check_peers(peers, {"first": 1}, 0, 1)
    with pytest.raises(ipc.NvlinkUnavailable, match="one host"):
        ipc._check_peers([peers[0], ("elsewhere", *peers[1][1:])], {}, 0, 1)


def test_workspace_unavailable_is_logged(monkeypatch, caplog):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda dest, obj, group: dest.__setitem__(slice(None), [obj, obj]))
    layout = ContextParallelKV(KVOwnership(2, 4), 1, object())
    layout.prepare_combine_workspace(2, 8, 8, torch.bfloat16)
    assert "DCP NVLink unavailable on rank 0: requires CUDA" in caplog.text
    assert not layout._nvlink_workspaces


def test_wrapper_errors_and_idempotent_close(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 1)
    monkeypatch.setattr(dist, "all_gather_object",
                        lambda records, value, group: records.__setitem__(0, value))
    with pytest.raises(ipc.NvlinkUnavailable, match="geometry"):
        ipc.DcpNvlinkWorkspace(None, 0, 8, 3)
    workspace = ipc.DcpNvlinkWorkspace.__new__(ipc.DcpNvlinkWorkspace)
    workspace._native = None
    workspace.close()
    with pytest.raises(RuntimeError, match="closed"):
        workspace.dcp_push_combine(None, None)
    workspace.close()


class _FakeNative:
    """The native workspace's Python surface, recording the setup protocol."""

    def __init__(self, log, fail_connect):
        self.log, self.fail_connect = log, fail_connect

    def handle(self):
        self.log.append("handle")
        return b"h0"

    def connect(self, handles):
        self.log.append(("connect", list(handles)))
        if self.fail_connect:
            raise RuntimeError("cudaIpcOpenMemHandle failed")

    def disconnect(self):
        self.log.append("disconnect")


@pytest.mark.parametrize("fail_connect", [False, True])
def test_native_ipc_setup_and_teardown_protocol(monkeypatch, fail_connect):
    """Rank 0 of two: native storage per rank, handles exchanged once, every
    peer connected before any launch, and importers disconnected before the
    barrier that precedes any exporter's free."""
    log = []
    geometry = (3, 8, 512, 2048, 2048)

    def construct(*args):
        log.append(("Workspace", args))
        return _FakeNative(log, fail_connect)

    ops = SimpleNamespace(storage_geometry=lambda size, *g: (132, 4096), Workspace=construct)
    monkeypatch.setattr(ipc, "import_module", lambda name: ops)
    monkeypatch.setattr(dist, "get_rank", lambda _: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda _: 2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda i: SimpleNamespace(uuid=f"gpu{i}"))
    monkeypatch.setattr(torch.cuda, "can_device_access_peer", lambda a, b: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: log.append("sync"))
    monkeypatch.setattr(dist, "barrier", lambda group: log.append("barrier"))
    real_empty = torch.empty
    monkeypatch.setattr(torch, "empty", lambda n, device=None, dtype=None: real_empty(n, dtype=dtype))

    def peer_record(record):
        error, value = record
        if isinstance(value, tuple):  # identify: the peer's GPU
            value = (value[0], "gpu1", value[2])
        elif value == b"h0":
            value = b"h1"
        return error, value

    monkeypatch.setattr(dist, "all_gather_object",
                        lambda out, record, group: out.__setitem__(
                            slice(None), [record, peer_record(record)]))
    if fail_connect:
        with pytest.raises(ipc.NvlinkUnavailable, match="cudaIpcOpenMemHandle failed"):
            ipc.DcpNvlinkWorkspace(None, *geometry[:3])
        assert log == [("Workspace", (0, 2, *geometry)), "handle",
                       ("connect", [b"h0", b"h1"]), "disconnect", "barrier"]
        return
    ws = ipc.DcpNvlinkWorkspace(None, *geometry[:3])
    assert log == [("Workspace", (0, 2, *geometry)), "handle",
                   ("connect", [b"h0", b"h1"]), "sync"]
    assert isinstance(ws._native, _FakeNative) and not hasattr(ws, "_local")
    log.clear()
    ws.close()
    assert log == ["sync", "disconnect", "barrier"] and ws._native is None
    ws.close()
    assert log == ["sync", "disconnect", "barrier"]


def test_preallocated_views_and_teardown(monkeypatch):
    # Exercise the hot Python boundary with CPU backing storage. Only the two
    # device launches are replaced. Any later allocation or exchange is a bug.
    ws = ipc.DcpNvlinkWorkspace.__new__(ipc.DcpNvlinkWorkspace)
    ws.group = object()
    ws._native = native = Mock()
    ws._ops = Mock()
    ws.size, ws.max_batch, ws.num_heads, ws.head_dim = 2, 4, 6, 8
    ws.max_width, ws.max_k = 5, 9
    ws.device = torch.device("cpu")
    ws._combined = torch.empty(4 * 3 * 8, dtype=torch.bfloat16)
    ws._positions = torch.empty(4 * 9, dtype=torch.int64)
    ws._counts = torch.empty(4, dtype=torch.int32)
    ws._holders = torch.empty(2 * 4, dtype=torch.bool)
    ws._present = torch.empty_like(ws._holders)
    out = torch.empty(3, 6, 8, dtype=torch.bfloat16)
    lse = torch.empty(3, 6)
    scores = torch.empty(3, 5)
    pos = torch.empty(3, 5, dtype=torch.int32)
    forbidden = Mock(side_effect=AssertionError("unexpected allocation or exchange"))
    monkeypatch.setattr(torch, "empty", forbidden)
    monkeypatch.setattr(dist, "all_gather_object", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", Mock())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(dist, "barrier", Mock())
    with ws:
        merged = ws.dcp_push_combine(out, lse)
        packed, counts, holders = ws.dcp_topk_merge(scores, pos, 9, 64)
        assert merged.shape == (3, 3, 8) and merged.data_ptr() == ws._combined.data_ptr()
        assert packed.shape == (3, 9) and packed.data_ptr() == ws._positions.data_ptr()
        assert packed.dtype == pos.dtype and counts.data_ptr() == ws._counts.data_ptr()
        assert len(ws._ops.dcp_topk_merge.call_args.args) == 7
        lengths = torch.tensor([1, 9, 10], dtype=torch.int32)
        ws.dcp_topk_merge(scores, pos, 9, 64, total_seqlen=lengths)
        assert ws._ops.dcp_topk_merge.call_args.args[-1] is lengths
        assert holders.shape == (2, 3) and holders.data_ptr() == ws._holders.data_ptr()
        assert ws.dcp_push_combine(out[:0], lse[:0]).shape == (0, 3, 8)
        empty = ws.dcp_topk_merge(scores[:0], pos[:0], 0, 64)
        assert [t.shape for t in empty] == [(0, 0), (0,), (2, 0)]
        with pytest.raises(ValueError, match="prepared geometry"):
            ws.dcp_push_combine(out[:, :1].expand(-1, 8, -1), lse[:, :1].expand(-1, 8))
        with pytest.raises(ValueError, match="prepared geometry"):
            ws.dcp_topk_merge(scores[:1].expand(5, -1), pos[:1].expand(5, -1), 1, 64)
        with pytest.raises(ValueError, match="prepared geometry"):
            ws.dcp_topk_merge(scores[:, :1].expand(-1, 6), pos[:, :1].expand(-1, 6), 1, 64)
        with pytest.raises(ValueError, match="prepared geometry"):
            ws.dcp_topk_merge(scores, pos, 10, 64)
    ws.close()
    dist.barrier.assert_called_once_with(group=ws.group)
    torch.cuda.synchronize.assert_called_once_with(ws.device)
    native.disconnect.assert_called_once_with()
    forbidden.assert_not_called()


def test_layout_uses_prepared_collectives():
    group = object()
    ws = SimpleNamespace(rank=0, size=2, group=group, max_batch=3, num_heads=4, head_dim=5,
                         max_width=4, max_k=4, device=torch.device("cpu"))
    kv = ContextParallelKV(KVOwnership(2, 3), 0, group)
    kv._nvlink_workspaces[False] = ws
    mask = torch.ones(2, 3, dtype=torch.bool)
    step = KVShardStep(torch.ones(3), mask)
    out = torch.ones(3, 1, 4, 5, dtype=torch.bfloat16)
    lse = torch.randn(3, 1, 4)
    expected = out[:, 0, :2]
    ws.dcp_push_combine = Mock(return_value=expected)
    result = kv.combine(out, lse, step)
    assert result.data_ptr() == expected.data_ptr() and result.shape == (3, 1, 2, 5)
    o, l, present = ws.dcp_push_combine.call_args.args
    assert o.data_ptr() == out.data_ptr() and l.data_ptr() == lse.data_ptr() and present is mask
    scores = torch.zeros(3, 4)
    positions = scores.long()
    counts = torch.zeros(3, dtype=torch.int32)
    winners = torch.zeros_like(mask)
    ws.dcp_topk_merge = Mock(return_value=(positions, counts, winners))
    ws.selection_presence = lambda select, hits, full: torch.where(select, hits, full)
    which = torch.tensor([True, False, True])
    lengths = torch.tensor([5, 4, 6], dtype=torch.int32)
    choice = kv.select(positions, scores, which, step, 4, total_seqlen=lengths)
    ws.dcp_topk_merge.assert_called_once_with(scores, positions, 4, 3, total_seqlen=lengths)
    assert choice.positions is positions and choice.counts is counts
    assert torch.equal(choice.present, ~which.expand_as(mask))


def test_short_rows_keep_shard_presence_with_empty_ipc_results():
    ws = ipc.DcpNvlinkWorkspace.__new__(ipc.DcpNvlinkWorkspace)
    ws.group, ws.rank, ws.size = object(), 7, 8
    ws.device = torch.device("cpu")
    ws.max_batch, ws.max_width, ws.max_k = 5, 257, 2048
    kv = ContextParallelKV(KVOwnership(8, 64), ws.rank, ws.group)
    kv._nvlink_workspaces[False] = ws
    lengths = torch.tensor([1, 2047, 2048, 2049, 1], dtype=torch.int32)
    step = kv.step(lengths)
    holders = torch.zeros_like(step.present)
    holders[:7, 3] = True
    ws._present = torch.empty_like(holders).flatten()
    ws.dcp_topk_merge = Mock(return_value=(
        torch.full((5, 2048), -1), torch.zeros(5, dtype=torch.int32), holders,
    ))
    scores = torch.zeros(5, 257)
    selection = kv.select(scores.int(), scores, lengths > 2048, step, 2048,
                          total_seqlen=lengths)
    assert ws.dcp_topk_merge.call_args.kwargs["total_seqlen"] is lengths
    expected = step.present.clone()
    expected[:, 3] = holders[:, 3]
    assert torch.equal(selection.present, expected)
    assert selection.present[7].tolist() == [False, True, True, False, False]


def test_reference_bit_order(monkeypatch):
    def gather(out, key, group):
        out[0].copy_(key[0])
        out[1].fill_(torch.iinfo(torch.int64).min)
    monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
    bits = [0x7fc00000, -0x80000000, 0, 1, -0x7fffffff, 0x7f800000, -0x800000, -1]
    scores = torch.tensor([bits], dtype=torch.int32).view(torch.float32)
    positions = torch.tensor([[1, 4, 2, 7, 6, 8, 0, 3]])
    selection = dcp_select_topk(scores, positions, ownership=KVOwnership(2, 3),
                                rank=0, group=None, k=8)
    assert selection.local_positions.tolist() == [[8, 7, 2, 4, 6, -1, -1, -1]]
    assert selection.counts.tolist() == [5] and selection.holders.tolist() == [[True], [False]]


def _check_selection(actual, reference):
    for got, expected in zip(actual, reference, strict=True):
        assert got.dtype == expected.dtype and torch.equal(got, expected)


def _gpu_worker(rank, path):
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=f"file://{path}", rank=rank, world_size=2)
    group = dist.group.WORLD
    own = KVOwnership(2, 3)
    baseline = ContextParallelKV(own, rank, group)
    try:
        with ipc.DcpNvlinkWorkspace(group, 3, 8, 512) as vector_ws:
            out = torch.randn(3, 8, 512, device=dev, dtype=torch.bfloat16)
            lse = torch.randn(3, 8, device=dev)
            full = torch.ones(2, 3, device=dev, dtype=torch.bool)
            step = KVShardStep(full[rank].int(), full)
            ref = baseline.combine(out[:, None], lse[:, None], step)[:, 0]
            torch.testing.assert_close(vector_ws.dcp_push_combine(out, lse), ref,
                                       rtol=0.008, atol=0.001)
        with ipc.DcpNvlinkWorkspace(group, 4, 6, 9, max_width=35, max_k=99) as ws:
            torch.manual_seed(100 + rank)
            for width, k, dtype in [(0, 3, torch.int32), (11, 99, torch.int64),
                                    (35, 8, torch.int32), (35, 13, torch.int64)]:
                pos = torch.arange(width, dtype=dtype, device=dev).flip(0).repeat(4, 1)
                scores = torch.zeros(4, width, device=dev)
                if width:
                    patterns = torch.tensor([1, -0x80000000, 0, -0x7fffffff, -1,
                                             0x7f800000, -0x800000], dtype=torch.int32, device=dev)
                    scores[0] = patterns.repeat((width + 6) // 7)[:width].view(torch.float32)
                    scores[1].fill_(float("nan"))
                    scores[2].uniform_(-1, 1)
                    pos[2, ::5] = -1
                    pos[3, :16] = 1  # identical full keys at the cutoff
                ref = dcp_select_topk(scores, pos, ownership=own, rank=rank, group=group, k=k)
                _check_selection(ws.dcp_topk_merge(scores, pos, k, 3), ref)

            out = torch.randn(4, 6, 9, device=dev).bfloat16()
            lse = torch.randn(6, 4, device=dev).t()
            mask = torch.tensor([[True, True, False, True], [True, False, False, True]], device=dev)
            step = KVShardStep(mask[rank].int(), mask)
            out[~mask[rank]] = torch.nan
            lse[3] = -torch.inf
            def reference_combine():
                return baseline.combine(out[:, None], lse[:, None], step)[:, 0]

            expected = reference_combine()
            torch.testing.assert_close(ws.dcp_push_combine(out, lse, mask), expected)
            # Record all layers, alternate operations on one workspace, and
            # preserve every layer's output so stale generations stay observable.
            layers = 24
            combined = torch.empty((layers, *expected.shape), dtype=out.dtype, device=dev)
            packed = torch.empty((layers, 4, k), dtype=dtype, device=dev)
            counts = torch.empty((layers, 4), dtype=torch.int32, device=dev)
            holders = torch.empty((layers, 2, 4), dtype=torch.bool, device=dev)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(layers):
                    out.add_(1)
                    scores[2].add_(rank * 0.1)
                    if rank == i % 2:
                        torch.cuda._sleep(2000)
                    combined[i].copy_(ws.dcp_push_combine(out, lse, mask))
                    got = ws.dcp_topk_merge(scores, pos, k, 3)
                    for dest, value in zip((packed, counts, holders), got, strict=True):
                        dest[i].copy_(value)
            ref_out, ref_scores = out.clone(), scores.clone()
            for _ in range(3):
                graph.replay()
                for i in range(layers):
                    ref_out.add_(1)
                    ref_scores[2].add_(rank * 0.1)
                    expected = baseline.combine(ref_out[:, None], lse[:, None], step)[:, 0]
                    torch.testing.assert_close(combined[i], expected, rtol=0.008, atol=0.001)
                    ref = dcp_select_topk(ref_scores, pos, ownership=own, rank=rank, group=group, k=k)
                    _check_selection((packed[i], counts[i], holders[i]), ref)
            del graph
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2 or not dist.is_nccl_available(),
                    reason="requires two GPUs and NCCL")
def test_ipc_eager_and_graph_replay(tmp_path):
    if not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in (0, 1)):
        pytest.skip("requires bidirectional CUDA peer access")
    mp.spawn(_gpu_worker, args=(str(tmp_path / "init"),), nprocs=2, join=True)


def _varying_batch_worker(rank, path, size, heads):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"file://{path}", rank=rank, world_size=size)
    dev = torch.device("cuda", rank)
    group = dist.group.WORLD
    local_heads = heads // size
    try:
        # Exercise the DP8-constrained 4K cap as well as the 32K cap and
        # reuse the ring across shrinking and growing graph buckets.
        batches = (1, 512, 8, 360, 1)
        if (size, heads) == (8, 96):
            batches = (1, 768, 8, 480, 512, 360, 1)
        capacity = max(batches)
        with ipc.DcpNvlinkWorkspace(group, capacity, heads, 512) as ws:
            # Each row selects from exactly one rank. Vary its identity by
            # invocation and batch row, and include empty and nonfinite rows.
            width, k = 67, 69
            col = torch.arange(width, device=dev, dtype=torch.int32)
            positions = col.flip(0).expand(capacity, -1)
            values = torch.arange(heads, device=dev, dtype=torch.bfloat16)
            values = values.view(1, heads, 1).expand(capacity, heads, 512).contiguous()
            values.add_(rank)
            cases = []
            expected = []
            for i, batch in enumerate(batches):
                rows = torch.arange(batch, device=dev)
                owner = (rows + i) % size
                live = rows % 5 != 2
                finite = rows % 5 != 3
                scores = torch.where(((owner == rank) & live)[:, None],
                                     positions[:batch].float(), -torch.inf)
                lse = torch.zeros(batch, heads, device=dev)
                lse[~finite] = (torch.nan, torch.inf, -torch.inf)[i % 3]
                cases.append((batch, scores, lse))

                mask = (torch.arange(size, device=dev)[:, None] == owner) & live
                count = mask[rank].int() * width
                packed = torch.full((batch, k), -1, dtype=torch.int32, device=dev)
                packed[:, :width] = torch.where(mask[rank, :, None], positions[:batch], -1)
                local = torch.arange(rank * local_heads, (rank + 1) * local_heads, device=dev)
                merged = (owner[:, None] + local[None]).unsqueeze(-1)
                expected.append((packed, count, mask, merged, (live & finite)[:, None, None]))

            def sequence():
                snapshots = []
                for i, (batch, scores, lse) in enumerate(cases):
                    if rank == i % size:
                        torch.cuda._sleep(2000)
                    selected = ws.dcp_topk_merge(scores, positions[:batch], k, 64)
                    merged = ws.dcp_push_combine(values[:batch], lse, selected[2])
                    snapshots.append(tuple(x.clone() for x in (*selected, merged)))
                return snapshots

            def verify(snapshots, delta):
                for actual, (packed, count, mask, merged, present) in zip(snapshots, expected):
                    _check_selection(actual[:3], (packed, count, mask))
                    ref = torch.where(present, merged + delta, 0).to(torch.bfloat16)
                    torch.testing.assert_close(actual[3], ref.expand_as(actual[3]), rtol=0, atol=0)

            eager = sequence()
            replays = []
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = sequence()
            for _ in range(3):
                values.add_(1)
                graph.replay()
                replays.append([tuple(x.clone() for x in row) for row in captured])
            del graph

            # Mix finite and nonfinite LSEs with every source present. Use a
            # different log weight for each rank to exercise the weighted sum.
            ranks = torch.arange(size, device=dev, dtype=torch.float32)
            log_weights = ranks * 0.25
            log_weights[1::3] = torch.inf
            log_weights[2::3] = torch.nan
            weights = log_weights.masked_fill(~log_weights.isfinite(), -torch.inf).softmax(0)
            local_lse = log_weights[rank].expand(1, heads)
            weighted = ws.dcp_push_combine(values[:1], local_lse).clone()
            my_heads = torch.arange(rank * local_heads, (rank + 1) * local_heads, device=dev)
            weighted_ref = (my_heads + 3 + (ranks * weights).sum()).bfloat16()

            # Force each local winner-sort specialization with shuffled scores.
            torch.manual_seed(1729)
            pos = torch.randperm(2048, device=dev).view(1, -1)
            scores = pos.float() if rank == 0 else torch.full_like(pos, -torch.inf, dtype=torch.float)
            sorted_rows = {}
            for keep in (0, 256, 257, 513, 1025, 2048):
                selected = ws.dcp_topk_merge(scores, pos, keep, 64)
                sorted_rows[keep] = tuple(x.clone() for x in selected)
            empty = ws.dcp_topk_merge(scores[:0], pos[:0], 0, 64)
            empty_combine = ws.dcp_push_combine(values[:0], cases[0][2][:0])

        # All ranks have finished the collectives before rank-local assertions.
        torch.testing.assert_close(weighted, weighted_ref.view(1, -1, 1).expand_as(weighted),
                                   rtol=0.008, atol=0.001)
        verify(eager, 0)
        for delta, snapshot in enumerate(replays, 1):
            verify(snapshot, delta)
        assert [x.shape for x in empty] == [(0, 0), (0,), (size, 0)]
        assert empty_combine.shape == (0, local_heads, 512)
        for keep, (result, counts, holders) in sorted_rows.items():
            n = keep if rank == 0 else 0
            assert counts.item() == n
            assert holders[:, 0].tolist() == [bool(keep)] + [False] * (size - 1)
            ref = torch.full_like(result, -1)
            ref[0, :n] = torch.arange(2047, 2047 - n, -1, device=dev)
            assert torch.equal(result, ref)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(("size", "heads"), [(1, 64), (8, 64), (8, 96)])
def test_varying_batch_eager_and_graph(tmp_path, size, heads):
    if torch.cuda.device_count() < size or not dist.is_nccl_available():
        pytest.skip(f"requires {size} CUDA devices and NCCL")
    if not all(torch.cuda.can_device_access_peer(i, j)
               for i in range(size) for j in range(size) if i != j):
        pytest.skip("requires all-to-all CUDA peer access")
    mp.spawn(_varying_batch_worker, args=(str(tmp_path / "init"), size, heads), nprocs=size)
