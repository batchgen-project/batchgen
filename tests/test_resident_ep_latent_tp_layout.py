"""TP-sharded latent projections for the resident-EP MoE (DECODE_CONCURRENCY_PLAN.md).

Each rank of a TP group applies its column slice of ``routed_expert_down_proj``
to ALL of the group's rows in rank-padded order, so the EP all_gather of those
``[G*ntp, cols]`` slices assembles into the rank-major ``[world*ntp, K_latent]``
global latent the dispatch consumes today. The helpers must reproduce, bit for
bit, the unsharded gather of ``down_proj(local_rows)`` per rank.

The module imports the marlin extension, so the helpers are exec'd in
isolation together with ``balanced_row_split``.
"""
import ast
from collections import OrderedDict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "k3" / "fused_moe_mxfp4_resident.py"
RESHARD = ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "moe_tp_reshard.py"


def _load():
    ns = {"torch": torch, "List": list, "Tuple": tuple, "OrderedDict": OrderedDict}
    tree = ast.parse(RESHARD.read_text())
    for name in ("balanced_row_split", "scatter_rows"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([fn], []), str(RESHARD), "exec"), ns)
    tree = ast.parse(SRC.read_text())
    for node in tree.body:
        if (isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id.startswith("_RANK_PADDED_ROW_MAP_CACHE")
                        for t in node.targets)):
            exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)
    for name in ("rank_padded_row_map", "pad_rows_rank_major", "unpad_rows_rank_major",
                 "assemble_gathered_latent_slices"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        src = ast.get_source_segment(SRC.read_text(), fn)
        # the helper imports balanced_row_split from the reshard module; bind the
        # exec'd copy instead of importing the package
        src = src.replace(
            "from batchgen.models.moonshotai.kimi_linear.moe_tp_reshard import balanced_row_split",
            "balanced_row_split = _brs")
        ns["_brs"] = ns["balanced_row_split"]
        exec(src, ns)
    return ns


@pytest.mark.parametrize("rows_per_node", [(5, 5), (7, 3), (8, 8), (1, 6), (0, 6)])
def test_sharded_gather_assembles_the_unsharded_global_latent(rows_per_node):
    ns = _load()
    G, nodes, H, K = 4, 2, 12, 8
    cols = K // G
    world = G * nodes
    ntp = max(-(-r // G) for r in rows_per_node)  # ceil(max rows / G)
    torch.manual_seed(0)
    W = torch.randn(K, H)                       # full down_proj weight [K, H]
    x_nodes = [torch.randn(r, H) for r in rows_per_node]

    # reference: today's per-rank contribution down_proj(local rows) padded to ntp
    ref = torch.zeros(world * ntp, K)
    for n in range(nodes):
        for c in range(G):
            local = ns["scatter_rows"](x_nodes[n], G, c)
            r = n * G + c
            ref[r * ntp : r * ntp + local.shape[0]] = local @ W.t()

    # sharded: rank (n, c) applies W[c*cols:(c+1)*cols] to ALL group rows in rank-padded order
    contributions = []
    for n in range(nodes):
        _, g2p = ns["rank_padded_row_map"](x_nodes[n].shape[0], G, ntp, torch.device("cpu"))
        x_pad = ns["pad_rows_rank_major"](x_nodes[n], g2p, G * ntp)
        assert x_pad.shape == (G * ntp, H)
        assert torch.equal(ns["unpad_rows_rank_major"](x_pad, g2p), x_nodes[n])
        for c in range(G):
            contributions.append(x_pad @ W[c * cols:(c + 1) * cols].t())
    gathered = torch.cat(contributions, dim=0)   # ncclAllGather: rank-major
    assembled = ns["assemble_gathered_latent_slices"](gathered, world, G, ntp, cols)
    assert assembled.shape == ref.shape
    assert torch.allclose(assembled, ref, atol=1e-5, rtol=1e-5)


def test_row_map_rejects_rows_beyond_ntp():
    ns = _load()
    with pytest.raises(ValueError):
        ns["rank_padded_row_map"](9, 2, 4, torch.device("cpu"))


def test_forward_ep_sharded_contract_is_static():
    src = SRC.read_text()
    body = src[src.index("def _forward_ep("):src.index("def build_resident_ep_mxfp4_layers(")]
    assert "assemble_gathered_latent_slices(gathered, world, G, ntp, cols)" in body
    assert "all_gather_into_tensor" not in body
    # Combine the whole group in fp32, then normalize before projecting output columns.
    combine = "self._reduce_sharded_latent(y, ntp).to(torch.bfloat16)"
    assert body.count(combine) == 1
    assert body.index(combine) < body.index("self.norm(group_latent)") < body.index("self.up_proj(group_latent)")
    assert "unpad_rows_rank_major(part, group_to_padded)" in body
    tree = ast.parse(src)
    forward = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_forward_ep")
    calls = [n for n in ast.walk(forward) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == "pad_rows_rank_major"]
    assert len(calls) == 1
    assert len(calls[0].args) == 3 and ast.unparse(calls[0].args[1]) == "group_to_padded"


@pytest.mark.parametrize("rows,group_size,ntp", [(0, 4, 2), (1, 4, 1), (5, 4, 3),
                                               (8, 4, 2), (7, 2, 5), (3, 1, 4)])
def test_inverse_padding_has_no_boolean_compaction(rows, group_size, ntp):
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoBooleanIndex(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert "nonzero" not in str(func)
            if func in (torch.ops.aten.index.Tensor, torch.ops.aten.index_put_.default):
                assert not any(t is not None and t.dtype == torch.bool for t in args[1])
            return func(*args, **(kwargs or {}))

    ns = _load()
    maps = ns["rank_padded_row_map"](rows, group_size, ntp, "cpu")
    originals = tuple(t.clone() for t in maps)
    x = torch.arange(rows * 6).reshape(rows, 6)[:, ::2]
    padded_rows = group_size * ntp
    expected = torch.zeros((padded_rows, x.shape[1]), dtype=x.dtype)
    mask = maps[0] >= 0
    if mask.any():
        expected[mask] = x[maps[0][mask]]
    with NoBooleanIndex():
        actual = ns["pad_rows_rank_major"](x, maps[1], padded_rows)
        restored = ns["unpad_rows_rank_major"](actual, maps[1])
    assert torch.equal(actual, expected)
    assert torch.equal(restored, x)
    assert all(torch.equal(a, b) for a, b in zip(maps, originals))


def test_row_map_cache_reuses_and_evicts_least_recent_entry():
    ns = _load()
    row_map, cache = ns["rank_padded_row_map"], ns["_RANK_PADDED_ROW_MAP_CACHE"]
    first = row_map(1, 2, 1, "cpu")
    for ntp in range(2, 65):
        row_map(1, 2, ntp, "cpu")
    assert len(cache) == 64
    assert row_map(1, 2, 1, torch.device("cpu")) is first
    row_map(1, 2, 65, "cpu")
    assert len(cache) == 64
    assert (1, 2, 1, "cpu") in cache
    assert (1, 2, 2, "cpu") not in cache
    assert next(reversed(cache)) == (1, 2, 65, "cpu")


def test_graph_buffer_views_only_pass_declared_fields():
    """The per-bucket view constructor must name only dataclass fields; the
    first sharded run died at graph capture with an unexpected `latent_slice`
    keyword (the pool grew the buffers, the view type did not)."""
    seg = ROOT / "batchgen" / "models" / "moonshotai" / "kimi_linear" / "moe_cuda_graph_segments.py"
    tree = ast.parse(seg.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_K3MoEGraphBuffers")
    fields = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign)}
    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_K3MoEGraphBuffers"
    ]
    assert calls
    for call in calls:
        passed = {kw.arg for kw in call.keywords}
        required = {n.target.id for n in cls.body if isinstance(n, ast.AnnAssign) and n.value is None}
        assert passed <= fields and required <= passed, (passed - fields, required - passed)


@pytest.mark.parametrize("compact,capacity", [(False, None), (True, 32), (True, None)])
def test_expert_output_pointers_use_device_offsets(monkeypatch, compact, capacity):
    from types import SimpleNamespace
    from tests.triton_cpu_stub import install_triton_cpu_stub
    install_triton_cpu_stub()
    from batchgen.models.moonshotai.kimi_linear.k3 import fused_moe_mxfp4_resident as resident

    seen = []
    starts = torch.tensor([0, 2, 3], dtype=torch.int32)
    def s1(dispatched, intermediate, counts, offsets, gate, gs, up, us, pointers, *rest):
        expected = offsets.long() * intermediate.shape[1] * intermediate.element_size() + intermediate.data_ptr()
        assert torch.equal(pointers, expected)
        seen.append(offsets.clone())
    def s3(intermediate, down, pointers, scales, offsets, counts, *rest):
        assert pointers.dtype == torch.int64
        expected = offsets.long() * 256 * 2 + result_buffers[-1].data_ptr()
        assert torch.equal(pointers, expected)
        seen.append(offsets.clone())
    def scatter(x, routes, dispatched, first, e, mtp, counts, counters, positions):
        counts.fill_(1)
        return counts, positions
    final_offsets = torch.tensor([0, 2, 3, 5], dtype=torch.int32)
    def gather(x, routes, first, e, **kw):
        kw["expert_offsets"].copy_(final_offsets)
        return kw["dispatched_x"], kw["expert_counts"], kw["expert_offsets"], kw["topk_pos"]
    shard = SimpleNamespace(num_local=3, N=256, K_latent=256, s1_fn=s1, s3_fn=s3,
                            gate_B_ptrs=None, gate_scales_ptrs=None, up_B_ptrs=None,
                            up_scales_ptrs=None, down_B_ptrs=None, down_scales_ptrs=None)
    layer = SimpleNamespace(shard=shard, compact_dispatch=compact, expert_start=0)
    x, routes = torch.zeros(5, 256, dtype=torch.bfloat16), torch.zeros(5, 2, dtype=torch.int32)
    result_buffers = []
    empty = torch.empty
    def record_empty(*args, **kwargs):
        result = empty(*args, **kwargs)
        if result.ndim == 2 and result.shape[1] == 256:
            result_buffers.append(result)
        return result
    monkeypatch.setattr(resident, "dispatch_scatter_3d", scatter)
    monkeypatch.setattr(resident, "dispatch_count_gather_cuda", gather)
    monkeypatch.setattr(torch, "empty", record_empty)
    monkeypatch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("pageable host tensor construction"))
    result, _ = resident.ResidentEPMXFP4MoELayer._expert_path(
        layer, x, routes, 5, dispatch_capacity=capacity,
        packed_capacity=5 if compact and capacity is None else None,
        packed_max_rows=2 if compact and capacity is None else None)
    expected = starts if compact and capacity is None else torch.arange(3) * (32 if capacity else 16)
    assert len(seen) == 2 and all(torch.equal(offsets, expected) for offsets in seen)
    assert result is result_buffers[-1]
