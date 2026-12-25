"""Decode stride, routing-bit transport, shared-store and collective contracts."""

import ast
import importlib.util
import inspect
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4 import fused_ops
from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
from batchgen.models.hy.hy_v4.model import HyV4MoEGate, HyV4RMSNorm
from tests import test_hy4_wave1_optimizations as wave1
from tests.test_hy4_wave1_optimizations import (
    _CollectiveGroup,
    _CpuPointer,
    _install_cpu_tl,
    _KernelLaunch,
    _RankComm,
    _small_config,
)

pytest_plugins = ["tests.test_hy4_wave1_optimizations"]

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("top_k", [1, 3, 8, 31])
@pytest.mark.parametrize("m", [0, 1, 12])
def test_pack_unpack_preserves_bits_and_zero_copy_cpu(top_k, m):
    _check_packing(top_k, m, "cpu")


def _check_packing(top_k, m, device):
    x = torch.randn(m, 72, device=device, dtype=torch.bfloat16)[:, 8:]
    # Includes signed zero, subnormals, infinity and NaN payloads in FP32.
    raw = torch.tensor([0, -2147483648, 1, 0x7F800000, 0x7FC00001, 0x3F7F8001],
                       dtype=torch.int32, device=device)
    bits = raw.repeat((m * top_k + 5) // 6)[:m * top_k].reshape(m, top_k)
    weights = bits.view(torch.float32)
    ids = (torch.arange(m * top_k, device=device, dtype=torch.int32) % 257 - 1).reshape(m, top_k)
    packed = fused_ops.pack_router_tokens(x, weights, ids)
    h = x.shape[1]
    assert packed.is_contiguous() and packed.stride(0) * 2 % 16 == 0
    assert torch.equal(packed[:, :h].view(torch.int16), x.view(torch.int16))
    assert torch.equal(packed[:, h:h + 2 * top_k].view(torch.int32), bits)
    assert torch.equal(packed[:, h + 2 * top_k:h + 4 * top_k].view(torch.int32), ids)
    assert torch.count_nonzero(packed[:, h + 4 * top_k:].view(torch.int16)) == 0
    for start in (0, 8, 248):
        tokens, actual_w, actual_ids = fused_ops.unpack_router_tokens(
            packed, h, top_k, expert_start=start, num_local_experts=8,
        )
        local = ids - start
        selected = (local >= 0) & (local < 8)
        assert tokens.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
        assert tokens.stride() == (packed.shape[1], 1)
        assert torch.equal(actual_ids, torch.where(selected, local, -1))
        assert torch.equal(actual_w.view(torch.int32), torch.where(selected, bits, 0))


@CUDA
@pytest.mark.parametrize("top_k", [1, 3, 8, 31])
def test_pack_unpack_bits_cuda(top_k):
    _check_packing(top_k, 12, "cuda")


@pytest.mark.parametrize("bad", ["dtype", "shape", "alignment", "columns", "range"])
def test_packing_validation_cpu(bad):
    x, weights, ids = torch.zeros(2, 64, dtype=torch.bfloat16), torch.ones(2, 8), torch.zeros(2, 8, dtype=torch.int32)
    if bad == "dtype":
        weights = weights.to(torch.bfloat16)
    elif bad == "shape":
        ids = ids[:1]
    elif bad == "alignment":
        x = x[:, :63]
    elif bad == "columns":
        x = x[:, ::2]
    else:
        packed = fused_ops.pack_router_tokens(x, weights, ids)
        with pytest.raises(ValueError, match="expert range"):
            fused_ops.unpack_router_tokens(packed, 64, 8, expert_start=-1, num_local_experts=8)
        return
    with pytest.raises(ValueError):
        fused_ops.pack_router_tokens(x, weights, ids)


@pytest.mark.parametrize("norm", [False, True])
def test_global_selection_then_local_filter_exact_cpu(norm):
    torch.manual_seed(12)
    gate = HyV4MoEGate(_small_config(hidden_size=64, n_routed_experts=256,
                                   num_experts_per_tok=8, norm_topk_prob=norm)).to(torch.bfloat16)
    gate.weight.data.normal_(std=0.1)
    gate.e_score_correction_bias.data.normal_(std=0.03)
    x = torch.randn(12, 64, dtype=torch.bfloat16)
    valid = (torch.arange(12) % 3 != 0).int()
    weights, ids = gate.route_local_ep(x, expert_start=0, num_local_experts=256, valid_mask=valid)
    packed = fused_ops.pack_router_tokens(x, weights, ids)
    for start in range(0, 256, 8):
        _, actual_w, actual_ids = fused_ops.unpack_router_tokens(
            packed, 64, 8, expert_start=start, num_local_experts=8,
        )
        expected_w, expected_ids = gate.route_local_ep(
            x, expert_start=start, num_local_experts=8, valid_mask=valid,
        )
        assert torch.equal(actual_w, expected_w)
        assert torch.equal(actual_ids, expected_ids)
        assert torch.all(actual_ids[valid == 0] == -1)


def _physical_pointer(tensor):
    """Expose physical storage, so a bad stride cannot be hidden by reshape."""
    size = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
    return _CpuPointer(tensor.as_strided((size,), (1,)))


def _cpu_launch(body, tl, grid, args, kw):
    options = {k: (_physical_pointer(v) if isinstance(v, torch.Tensor) else v)
               for k, v in kw.items() if k not in ("num_warps", "num_stages", "enable_fp_fusion")}
    pointers = [_physical_pointer(v) if isinstance(v, torch.Tensor) else v for v in args]
    for i in range(grid[0]):
        for j in range(grid[1] if len(grid) > 1 else 1):
            for k in range(grid[2] if len(grid) > 2 else 1):
                pids = (i, j, k)
                tl.program_id = lambda axis, pids=pids: torch.tensor(pids[axis])
                body(*pointers, **options)


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("origin", [0, 3, 7])
def test_shared_weighted_store_rounding_and_groups_cpu(compact, origin, cpu_triton_loader):
    kernel, tl = cpu_triton_loader("fused_moe_bf16")
    _install_cpu_tl(tl)
    torch.manual_seed(30)
    m, h, top_k = 4, 13, 3
    values = torch.randn(m * top_k, h, dtype=torch.bfloat16)
    weights = torch.rand(m, top_k)
    weights[0] = 0
    dst = torch.arange(m * top_k, dtype=torch.int32).view(m, top_k)
    dst[0] = -1
    # Deliberately sensitive to the required intermediate BF16 rounding.
    shared = torch.randn(4, h + 3, dtype=torch.bfloat16)[:, :h]
    args = kernel._validate_shared_add(shared, torch.empty(12, h, dtype=values.dtype), h,
                                       None, 2, 2, 6)
    args["ROW_ORIGIN"] = origin
    out = torch.empty(m, h, dtype=values.dtype)
    _cpu_launch(kernel._compact_weighted_sum_kernel, tl, (m, 1),
                (values, dst, weights, out, m),
                dict(H=h, TOP_K=top_k, BLOCK_H=16, COMPACT=compact, **args))
    acc = torch.zeros(m, h)
    for k in range(top_k):
        acc += values.view(m, top_k, h)[:, k].float() * weights[:, k:k + 1]
    expected = acc.to(out.dtype)
    for sr in range(4):
        row = 2 + sr // 2 * 6 + sr % 2 - origin
        if 0 <= row < m:
            expected[row].add_(shared[sr])
    assert torch.equal(out, expected)


@pytest.mark.parametrize("bad", ["shape", "dtype", "stride", "group", "range", "alias", "missing"])
def test_shared_add_validation_cpu(bad, cpu_triton_loader):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    x = torch.empty(8, 64, dtype=torch.bfloat16)
    shared = torch.empty(4, 64, dtype=x.dtype)
    offset, rows, stride, out = 0, 2, 4, None
    if bad == "shape":
        shared = shared[:, :63]
    elif bad == "dtype":
        shared = shared.float()
    elif bad == "stride":
        shared = torch.empty(4, 128, dtype=x.dtype)[:, ::2]
    elif bad == "group":
        rows = 3
    elif bad == "range":
        offset = 5
    elif bad == "alias":
        shared, out = x[:4], x
    else:
        shared = None
    with pytest.raises(ValueError):
        kernel._validate_shared_add(shared, x, 64, out, offset, rows, stride)


def test_strided_chunk_dispatch_keeps_shared_global_rows_cpu(cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    monkeypatch.setattr(kernel, "_MAX_CHUNK_TOKENS", 3)
    x = torch.arange(11 * 24, dtype=torch.float32).reshape(11, 24)[:, :16]
    shared = torch.ones(4, 16)
    seen = []
    def chunk(chunk_x, *args, shared_args, **kwargs):
        origin = shared_args["ROW_ORIGIN"]
        seen.append(origin)
        assert chunk_x.stride() == (24, 1)
        assert chunk_x.data_ptr() == x[origin:].data_ptr()
        result = chunk_x.clone()
        for sr in range(4):
            row = 1 + sr // 2 * 6 + sr % 2 - origin
            if 0 <= row < len(result):
                result[row].add_(shared[sr])
        return result
    monkeypatch.setattr(kernel, "_fused_moe_bf16_chunk", chunk)
    out = kernel.fused_moe_bf16(
        x, torch.empty(1, 32, 16), torch.empty(1, 16, 16),
        torch.ones(11, 1), torch.zeros(11, 1, dtype=torch.int32),
        shared_add=shared, shared_add_row_offset=1,
        shared_add_rows_per_group=2, shared_add_group_stride=6,
    )
    ref = x.clone()
    ref[[1, 2, 7, 8]] += 1
    assert torch.equal(out, ref) and seen == [0, 3, 6, 9]


@pytest.mark.parametrize("mode", ["dual", "persistent", "noncompact"])
def test_strided_moe_kernel_bodies_cpu(mode, cpu_triton_loader, monkeypatch):
    kernel, tl = cpu_triton_loader("fused_moe_bf16")
    _install_cpu_tl(tl)
    if mode == "dual":
        class PhysicalPointer(_CpuPointer):
            def __init__(self, tensor, offset=0, reads=None):
                size = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
                super().__init__(tensor.as_strided((size,), (1,)), offset, reads)
        monkeypatch.setattr(wave1, "_CpuPointer", PhysicalPointer)
        wave1._install_dual_moe_cpu(kernel, tl, monkeypatch)
        m, k, n, h, e = 384, 64, 128, 128, 8
    else:
        for name in ("_align_compact_kernel", "_moe_align_block_size_small_kernel",
                     "_persistent_moe_stage1_swiglu_kernel",
                     "_persistent_moe_stage2_kernel", "_fused_moe_gemm",
                     "_silu_and_mul_kernel", "_compact_weighted_sum_kernel"):
            body = getattr(kernel, name)
            monkeypatch.setattr(kernel, name, _KernelLaunch(
                lambda grid, args, kw, body=body: _cpu_launch(body, tl, grid, args, kw)))
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=2))
        m, k, n, h, e = (4, 64, 64, 96, 2) if mode == "persistent" else (4, 65, 33, 17, 33)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    torch.manual_seed(93)
    x = torch.randn(m, k + 32, dtype=torch.bfloat16)[:, 16:16 + k]
    w13 = torch.randn(e, 2 * n, k, dtype=x.dtype) * 0.05
    w2 = torch.randn(e, h, n, dtype=x.dtype) * 0.05
    ids = torch.full((m, 2), -1, dtype=torch.int32)
    if mode == "dual":
        ids.view(-1)[:33] = 0
        ids.view(-1)[33:65] = 1
    else:
        ids[:, 0] = 0
        ids[1:3, 1] = 1
    weights = torch.full((m, 2), 0.5).masked_fill(ids < 0, 0)
    shared = torch.randn(2, h + 8, dtype=x.dtype)[:, :h]
    expected = wave1._moe_reference(x, w13, w2, weights, ids, None)
    expected[1:3].add_(shared)
    out = kernel.fused_moe_bf16(x, w13, w2, weights, ids,
                              shared_add=shared, shared_add_row_offset=1)
    torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=1e-2)


def test_case4_reassociation_is_not_a_bitwise_float_identity():
    # Exact row ownership does not imply equality after intermediate BF16
    # collectives. This counterexample prevents claiming universal bit parity.
    partial = torch.tensor([[256.0, 1.0], [-256.0, 1.0]], dtype=torch.bfloat16)
    dp_then_tp = partial.sum(0).sum(0)
    tp_then_dp = partial.sum(1).sum(0)
    assert dp_then_tp != tp_then_dp
    assert partial.double().sum(0).sum(0) == partial.double().sum(1).sum(0)


def test_attention_hot_wrappers_keep_strided_views_cpu(monkeypatch):
    x = torch.randn(7, 1600, dtype=torch.bfloat16)[:, 32:1568]
    norm = HyV4RMSNorm(1536).to(torch.bfloat16)
    expected = norm(x)
    backend = types.ModuleType("batchgen_kernels.common.mgn")
    def rms(inp, weight, eps):
        assert inp.data_ptr() == x.data_ptr() and inp.stride(0) == 1600
        return (inp.float() * torch.rsqrt(inp.float().square().mean(-1, keepdim=True) + eps)
                * weight.float()).to(inp.dtype)
    backend.fused_rmsnorm = rms
    monkeypatch.setitem(sys.modules, backend.__name__, backend)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    assert torch.equal(norm(x), expected)


def test_no_attention_slice_copy_contract():
    for name in ("fused_interleaved_rope_q_and_kv", "fused_sink_sigmoid_gate"):
        tree = ast.parse(inspect.getsource(getattr(fused_ops, name)))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "contiguous":
                assert ast.unparse(node.func.value) in ("kv_norm_weight", "sink")
    assert ".contiguous()" not in inspect.getsource(HyV4RMSNorm.forward)
    native = (ROOT / "batchgen_kernels/src/moe/mgn/rmsnorm.cu").read_text()
    assert "batch_idx * input_row_stride" in native
    assert "input.stride(0)" in native
    graph = inspect.getsource(HyV4DecodeStepGraph._run_resident_ep_moe_graph)
    assert ".add_(shared_part)" not in graph
    assert "local_valid_mask=local_valid_mask" in inspect.getsource(HyV4DecodeStepGraph._forward_body)


def test_strided_attention_kernel_bodies_cpu(cpu_triton_loader, monkeypatch):
    _, tl = cpu_triton_loader("fused_moe_bf16")
    _install_cpu_tl(tl)
    tl.sigmoid, tl.rsqrt = torch.sigmoid, torch.rsqrt
    spec = importlib.util.spec_from_file_location("_wave4_fused_ops", Path(fused_ops.__file__))
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    for name in ("_interleaved_rope_q_and_kv_kernel", "_sink_sigmoid_gate_kernel", "_sigmoid_gate_kernel"):
        body = getattr(ops, name)
        monkeypatch.setattr(ops, name, _KernelLaunch(
            lambda grid, args, kw, body=body: _cpu_launch(body, tl, grid, args, kw)))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    torch.manual_seed(5)
    q = torch.randn(7, 3, 24, dtype=torch.bfloat16)[:, :, 8:]
    packed = torch.randn(7, 112, dtype=torch.bfloat16)
    kv, gate = packed[:, 16:48], packed[:, 48:96]
    norm_weight = torch.randn(16, dtype=torch.bfloat16)
    angle = torch.randn(7, 8)
    actual = ops.fused_interleaved_rope_q_and_kv(q, kv, norm_weight, angle.cos(), angle.sin(), 1e-5)
    expected = ops.fused_interleaved_rope_q_and_kv(q.contiguous(), kv.contiguous(), norm_weight,
                                                angle.cos(), angle.sin(), 1e-5)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    ov = torch.randn(3, 7, 16, dtype=torch.bfloat16).transpose(0, 1)
    lse, sink = torch.randn(3, 7).T, torch.randn(3)
    lse[0] = -torch.inf
    actual = ops.fused_sink_sigmoid_gate(ov, lse, sink, gate)
    expected = ops.fused_sink_sigmoid_gate(ov.contiguous(), lse.contiguous(), sink, gate.contiguous())
    assert torch.equal(actual, expected)
    ref = (ov.float() * torch.sigmoid(lse.unsqueeze(-1) - sink[None, :, None])
           * torch.sigmoid(gate.float().reshape(7, 3, 16))).to(ov.dtype).reshape(7, 48)
    assert torch.equal(actual, ref)
    gated = ops.fused_sigmoid_gate(ov, gate)
    assert torch.equal(gated, (ov.float().flatten(1) * torch.sigmoid(gate.float())).to(ov.dtype))


def test_router_fixed_tile_reduction_cpu(cpu_triton_loader, monkeypatch):
    _, tl = cpu_triton_loader("fused_moe_bf16")
    _install_cpu_tl(tl)
    spec = importlib.util.spec_from_file_location("_wave4_router_ops", Path(fused_ops.__file__))
    ops = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ops)
    body = ops._router_logits_kernel
    monkeypatch.setattr(ops, "_router_logits_kernel", _KernelLaunch(
        lambda grid, args, kw: _cpu_launch(body, tl, grid, args, kw)))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    torch.manual_seed(6)
    x = torch.randn(19, 80, dtype=torch.bfloat16)[:, 8:73]
    weights = torch.randn(35, 65, dtype=torch.bfloat16) * 0.05
    complete = ops.hy4_router_logits(x, weights)
    for rows in (1, 3, 12):
        sharded = torch.cat([ops.hy4_router_logits(part, weights) for part in x.split(rows)])
        assert torch.equal(sharded, complete)
    torch.testing.assert_close(complete, x.float() @ weights.float().T, rtol=0, atol=1e-5)


def test_shared_stream_orders_router_gather_and_fused_store_cpu(monkeypatch):
    trace, current = [], ["main"]
    class Stream:
        def __init__(self, name):
            self.name = name
        def wait_event(self, event):
            trace.append((self.name, "wait", event.name))
    class Event:
        def __init__(self, name):
            self.name = name
        def record(self, stream):
            assert stream.name == current[0]
            trace.append((stream.name, "record", self.name))
    main, shared = Stream("main"), Stream("shared")
    @contextmanager
    def stream_context(stream):
        old, current[0] = current[0], stream.name
        try:
            yield
        finally:
            current[0] = old
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    owner = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
    owner.world_size, owner.dp_size, owner.tp_size = 32, 4, 8
    owner.dp_rank, owner.tp_rank, owner.hidden_size = 2, 3, 64
    owner.device = torch.device("cpu")
    owner._shared_stream, owner._ev_moe_in, owner._ev_shared_done = shared, Event("input"), Event("done")
    owner._shared_expert_packed = {1: (torch.ones(32, 64), torch.ones(64, 16))}
    # The production CPU SiLU wrapper computes the shared projection here.
    owner._symm_h2d_ready = True
    owner._symm_rs_buf = torch.empty(64, 64, dtype=torch.bfloat16)
    owner._shared_expert_packed = {k: tuple(v.to(torch.bfloat16) for v in weights)
                                   for k, weights in owner._shared_expert_packed.items()}
    def gather(packed):
        trace.append(("main", "gather", packed.shape[0]))
        return packed.repeat(32, 1)
    owner._h2d_gather = gather
    owner._h2d_reduce = lambda partial, *, bucket: partial[:bucket]
    def route(tokens, **kwargs):
        trace.append(("main", "route", tokens.shape[0]))
        assert kwargs["expert_start"] == 0 and kwargs["num_local_experts"] == 256
        return torch.ones(len(tokens), 8) / 8, torch.zeros(len(tokens), 8, dtype=torch.int32)
    gate = SimpleNamespace(route_local_ep=route, weight=torch.empty(256, 64), num_experts_per_tok=8)
    resident = SimpleNamespace(w13=None, w2=None, expert_start=128, num_local_experts=8, swiglu_limit=None)
    module = types.ModuleType("batchgen_kernels.triton.fused_moe_bf16")
    def moe(tokens, *args, out, shared_add, **kwargs):
        trace.append(("main", "moe", tokens.stride(0)))
        assert shared_add.shape == (16, 64)
        assert kwargs["shared_add_row_offset"] == 4
        assert kwargs["shared_add_rows_per_group"] == 2
        assert kwargs["shared_add_group_stride"] == 8
        return out.zero_()
    module.fused_moe_bf16 = moe
    monkeypatch.setitem(sys.modules, module.__name__, module)
    owner._run_resident_ep_moe_graph(
        1, SimpleNamespace(gate=gate, _resident_ep_moe=resident),
        torch.zeros(16, 64, dtype=torch.bfloat16), bucket=16,
        all_valid_mask=None, local_valid_mask=torch.ones(2, dtype=torch.int32),
    )
    assert trace == [("main", "record", "input"), ("shared", "wait", "input"),
                     ("shared", "record", "done"), ("main", "route", 2),
                     ("main", "gather", 2), ("main", "wait", "done"), ("main", "moe", 96)]


class _GroupWithAllreduce(_CollectiveGroup):
    def run(self, rank, kind, out, inp):
        if kind != "AR":
            return super().run(rank, kind, out, inp)
        self.inputs[rank], self.outputs[rank], self.kinds[rank] = inp.clone(), out, kind
        self.barrier.wait()
        if rank == 0:
            assert self.kinds == [kind] * self.size
            reduced = torch.stack(self.inputs).sum(0)
            for dst in self.outputs:
                dst.copy_(reduced)
        self.barrier.wait()


@pytest.mark.parametrize("bucket,symm,hidden", [(1, True, 64), (2, True, 64), (4, True, 64), (8, True, 64),
                                               (4, False, 64), (16, True, 64),
                                               (96, True, 64), (16, False, 64), (16, True, 32)])
def test_full_decode_moe_collective_mapping_cpu(bucket, symm, hidden, monkeypatch):
    """Execute all ranks through the production graph method, including fallback.

    Dyadic inputs isolate layout/algebra from finite-precision reassociation.
    """
    dp, tp, top_k = 4, 8, 8
    width = hidden + (fused_ops.router_metadata_columns(top_k) if hidden % 64 == 0 else 0)
    x = (torch.arange(dp * bucket * hidden).reshape(dp, bucket, hidden) // hidden % 2).to(torch.bfloat16)
    valid = torch.arange(bucket)[None, :] < torch.tensor([0, 1, max(1, bucket - 2), bucket])[:, None]
    x *= valid[..., None]
    dp_groups = [_GroupWithAllreduce(dp) for _ in range(tp)]
    tp_groups = [_GroupWithAllreduce(tp) for _ in range(dp)]
    groups, traces = {}, [[] for _ in range(dp * tp)]
    for rank in range(dp * tp):
        d, t = divmod(rank, tp)
        groups[str(rank)] = (tp_groups[d], t, rank)

    def ar(buf, op, name):
        group, rank, global_rank = groups[name]
        traces[global_rank].append(("TP_AR", tuple(buf.shape)))
        group.run(rank, "AR", buf, buf)
    def ag(inp, name, out):
        group, rank, global_rank = groups[name]
        traces[global_rank].append(("TP_AG", tuple(inp.shape)))
        group.run(rank, "AG", out, inp)
    def rs(inp, name, split, out):
        group, rank, global_rank = groups[name]
        traces[global_rank].append(("TP_RS", tuple(inp.shape)))
        group.run(rank, "RS", out, inp)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", ar, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_gather_out", ag, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "reduce_scatter_out", rs, raising=False)
    monkeypatch.setattr(fused_ops, "fused_silu_mul_packed", lambda gu: gu)
    mod = types.ModuleType("batchgen_kernels.triton.fused_moe_bf16")
    def moe(tokens, rank, w2, weights, ids, *, out=None, shared_add, shared_add_row_offset=0,
            shared_add_rows_per_group=None, shared_add_group_stride=None, **kw):
        # Each selected expert returns its token, so all EP ranks sum to x.
        traces[rank].append(("MOE", tuple(tokens.stride())))
        result = (tokens.float() * weights.sum(-1, keepdim=True)).to(tokens.dtype)
        r = shared_add.shape[0] if shared_add_rows_per_group is None else shared_add_rows_per_group
        stride = r if shared_add_group_stride is None else shared_add_group_stride
        for s in range(len(shared_add)):
            result[shared_add_row_offset + s // r * stride + s % r].add_(shared_add[s])
        if out is not None:
            traces[rank].append(("DIRECT_OUT", tuple(out.shape)))
            out.copy_(result)
            return out
        return result
    mod.fused_moe_bf16 = moe
    monkeypatch.setitem(sys.modules, mod.__name__, mod)

    def run(rank):
        d, t = divmod(rank, tp)
        owner = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
        owner.dp_size, owner.tp_size, owner.world_size = dp, tp, dp * tp
        owner.dp_rank, owner.tp_rank = d, t
        owner.hidden_size, owner.device = hidden, torch.device("cpu")
        owner._shared_stream = None
        owner.tp_group = SimpleNamespace(group_name=str(rank))
        owner._dp_comm = _RankComm(dp_groups[t], d)
        owner._tp_comm = _RankComm(tp_groups[d], t)
        owner._tp_comm.all_reduce = lambda buf, **kw: ar(buf, "sum", str(rank))
        original_rs = owner._dp_comm.reduce_scatter
        def dp_rs(out, inp, **kw):
            traces[rank].append(("DP_RS", tuple(inp.shape)))
            original_rs(out, inp, **kw)
        owner._dp_comm.reduce_scatter = dp_rs
        owner._symm_h2d_ready = symm
        owner._symm_rs_buf = torch.empty(dp * bucket, hidden, dtype=x.dtype) if symm else None
        owner._symm_ar_buf = torch.empty(bucket, hidden, dtype=x.dtype) if symm else None
        owner._symm_ag_buf = torch.empty(dp * bucket, width, dtype=x.dtype) if symm else None
        owner._shared_expert_packed = {1: (torch.eye(hidden, dtype=x.dtype), torch.eye(hidden, dtype=x.dtype) / 32)}
        def route(tokens, *, expert_start, num_local_experts, valid_mask):
            traces[rank].append(("ROUTE", tokens.shape[0]))
            ids = tokens[:, :1].int() * 31 + torch.arange(top_k, dtype=torch.int32)
            local = ids - expert_start
            mask = (local >= 0) & (local < num_local_experts) & valid_mask.bool()[:, None]
            return mask.float() / top_k, torch.where(mask, local, -1)
        gate = SimpleNamespace(route_local_ep=route, weight=torch.empty(256, hidden), num_experts_per_tok=top_k)
        resident = SimpleNamespace(w13=rank, w2=None, expert_start=rank * 8, num_local_experts=8, swiglu_limit=None)
        if bucket > 8:
            local = bucket // tp
            local_mask = valid[d, t * local:(t + 1) * local].int()
            all_valid = valid.view(dp, tp, local).transpose(0, 1).reshape(-1).int()
        else:
            local_mask, all_valid = None, valid.reshape(-1).int()
        return owner._run_resident_ep_moe_graph(
            1, SimpleNamespace(gate=gate, _resident_ep_moe=resident), x[d], bucket=bucket,
            all_valid_mask=all_valid, local_valid_mask=local_mask,
        )
    with ThreadPoolExecutor(max_workers=dp * tp) as pool:
        actual = list(pool.map(run, range(dp * tp)))
    for rank, output in enumerate(actual):
        assert torch.equal(output, x[rank // tp] * 1.25)
        trace = traces[rank]
        if bucket <= 8:
            names = [v[0] for v in trace]
            assert names.count("DP_RS") == 1 and names.count("TP_AR") == 1
            assert names.index("DP_RS") < names.index("TP_AR")
            assert ("TP_AR", (bucket, hidden)) in trace
        elif symm and hidden % 64 == 0:
            assert ("ROUTE", bucket // tp) in trace
            assert ("MOE", (width, 1)) in trace
            assert sum(name == "ROUTE" for name, _ in trace) == 1
        else:
            assert ("ROUTE", dp * bucket) in trace


@pytest.mark.parametrize("capability,dp", [((9, 0), 4), ((12, 0), 2)])
def test_symmetric_readiness_consensus_across_nodes_cpu(monkeypatch, capability, dp):
    """A single failing node disables payload/order changes on every rank."""
    import batchgen.distributed.device_communicators.pynccl as pynccl

    class MinGroup(_CollectiveGroup):
        def reduce(self, rank, tensor):
            self.inputs[rank], self.outputs[rank] = tensor.clone(), tensor
            self.barrier.wait()
            if rank == 0:
                minimum = torch.stack(self.inputs).amin(0)
                for out in self.outputs:
                    out.copy_(minimum)
            self.barrier.wait()
    tp_groups = [MinGroup(8) for _ in range(dp)]
    dp_groups = [MinGroup(dp) for _ in range(8)]
    context = threading.local()
    original_empty, original_ones, original_tensor = torch.empty, torch.ones, torch.tensor
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    allocations = []
    symm = types.ModuleType("torch.distributed._symmetric_memory")
    def allocate(shape, **kwargs):
        allocations.append(shape)
        if context.rank // 8 == 1 and shape == (16, 64):
            raise RuntimeError("injected symmetric allocation failure")
        return original_empty(shape, **{**kwargs, "device": "cpu"})
    symm.empty, symm.rendezvous = allocate, lambda *args: object()
    monkeypatch.setitem(sys.modules, symm.__name__, symm)
    monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_process_group_ranks", lambda grp: list(grp.ranks))
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda buf, *, group, op:
                        group.collective.reduce(group.rank, buf))
    monkeypatch.setattr(
        pynccl, "NCCLLibrary", lambda *a, **kw: SimpleNamespace(ncclGetUniqueId=lambda: b"")
    )
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", lambda *a, **kw: SimpleNamespace(available=True))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: original_empty(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda *a, **kw: original_ones(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw: original_tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", lambda *a: None, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_gather_out",
                        lambda inp, name, out: out.copy_(inp.expand_as(out)), raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "reduce_scatter_out",
                        lambda inp, name, split, out: out.copy_(inp.view(8, 64).sum(0)), raising=False)
    def initialize(rank):
        context.rank = rank
        d, t = divmod(rank, 8)
        return HyV4DecodeStepGraph(
            torch.nn.Module(), _small_config(hidden_size=64, num_experts_per_tok=8),
            device=torch.device("cuda"), rank=rank, world_size=8 * dp, tp_size=8, tp_rank=t,
            tp_group=SimpleNamespace(
                collective=tp_groups[d], rank=t, group_name=f"tp{d}",
                ranks=[d * 8 + i for i in range(8)],
            ),
            dp_group=SimpleNamespace(
                collective=dp_groups[t], rank=d, group_name=f"dp{t}",
                ranks=[i * 8 + t for i in range(dp)],
            ),
            max_context_length=32, shared_expert_weights={}, buckets=[8, 16],
        )
    with ThreadPoolExecutor(max_workers=8 * dp) as pool:
        owners = list(pool.map(initialize, range(8 * dp)))
    assert all(not owner._symm_h2d_ready for owner in owners)
    if capability == (12, 0):
        assert not allocations
        assert all(owner._symm_ar_buf is None for owner in owners)
        return
    assert all(owner._symm_ag_buf is not None for i, owner in enumerate(owners) if i // 8 != 1)
    assert all(owner._symm_ar_buf is None for owner in owners[8:16])


@CUDA
@pytest.mark.parametrize("m", [1, 4, 12, 48, 384])
@torch.no_grad()
def test_strided_attention_cuda(m):
    torch.manual_seed(51)
    x = torch.randn(m, 1600, device="cuda", dtype=torch.bfloat16)[:, 32:1568]
    norm = HyV4RMSNorm(1536).cuda().to(torch.bfloat16)
    torch.testing.assert_close(norm(x), norm(x.contiguous()), rtol=0, atol=1e-6)
    q = torch.randn(m, 8, 256, device="cuda", dtype=torch.bfloat16)[:, :, 192:]
    raw = torch.randn(m, 1536 + 576 + 2048, device="cuda", dtype=torch.bfloat16)
    kv, gate = raw[:, 1536:2112], raw[:, 2112:]
    angle = torch.randn(m, 32, device="cuda")
    nw = torch.ones(512, device="cuda", dtype=torch.bfloat16)
    args = (nw, angle.cos(), angle.sin(), 1e-5)
    actual = fused_ops.fused_interleaved_rope_q_and_kv(q, kv, *args)
    expected = fused_ops.fused_interleaved_rope_q_and_kv(q.contiguous(), kv.contiguous(), *args)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    ov = torch.randn(8, m, 256, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    lse = torch.randn(8, m, device="cuda").T
    sink = torch.randn(8, device="cuda")
    actual = fused_ops.fused_sink_sigmoid_gate(ov, lse, sink, gate)
    expected = fused_ops.fused_sink_sigmoid_gate(ov.contiguous(), lse.contiguous(), sink, gate.contiguous())
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)


@CUDA
@torch.no_grad()
def test_router_before_gather_exact_cuda():
    torch.manual_seed(32)
    gate = HyV4MoEGate(_small_config(hidden_size=6144, n_routed_experts=256,
                                   num_experts_per_tok=8)).cuda().to(torch.bfloat16)
    gate.weight.data.normal_(std=0.02)
    gate.e_score_correction_bias.data.normal_(std=0.01)
    x = torch.randn(384, 6144, device="cuda", dtype=torch.bfloat16)
    valid = (torch.arange(384, device="cuda") % 7 != 0).int()
    reference_logits = gate._router_logits_fp32(x)
    legacy_logits = torch.mm(x, gate.weight.T, out_dtype=torch.float32)
    torch.testing.assert_close(reference_logits, legacy_logits, rtol=0, atol=1e-2)
    # Include non-tile-aligned shards and single rows, plus the decode shard.
    for shard in (1, 3, 12, 16):
        local_logits = torch.cat([gate._router_logits_fp32(c) for c in x.split(shard)])
        assert torch.equal(local_logits, reference_logits)
    pieces = []
    for t, mask in zip(x.split(12), valid.split(12)):
        w, ids = gate.route_local_ep(t, expert_start=0, num_local_experts=256, valid_mask=mask)
        pieces.append(fused_ops.pack_router_tokens(t, w, ids))
    gathered = torch.cat(pieces)
    for start in range(0, 256, 8):
        tokens, w, ids = fused_ops.unpack_router_tokens(gathered, 6144, 8,
                                                      expert_start=start, num_local_experts=8)
        ref_w, ref_ids = gate.route_local_ep(tokens, expert_start=start,
                                           num_local_experts=8, valid_mask=valid)
        assert torch.equal(w, ref_w) and torch.equal(ids, ref_ids)


@CUDA
@pytest.mark.parametrize("m,k,n,e", [(4, 128, 128, 8), (384, 128, 128, 8), (17, 65, 33, 33)])
@torch.no_grad()
def test_strided_moe_shared_cuda(m, k, n, e, monkeypatch):
    import importlib

    kernel = importlib.import_module("batchgen_kernels.triton.fused_moe_bf16")
    if e > 32:
        monkeypatch.setattr(kernel, "_MAX_CHUNK_TOKENS", 2)
    torch.manual_seed(9)
    h, top_k = 128, 8
    x = torch.randn(m, k + 32, device="cuda", dtype=torch.bfloat16)[:, :k]
    w13 = torch.randn(e, 2 * n, k, device="cuda", dtype=x.dtype) * 0.05
    w2 = torch.randn(e, h, n, device="cuda", dtype=x.dtype) * 0.05
    ids = torch.randint(e, (m, top_k), device="cuda", dtype=torch.int32)
    weights = torch.rand(m, top_k, device="cuda") / top_k
    if m == 384:
        ids.fill_(-1)
        ids.view(-1)[8:41] = 0
        ids.view(-1)[41:73] = 1
        ids.view(-1)[73:138] = 2
        weights.masked_fill_(ids < 0, 0)
    ids[0] = -1
    weights[0] = 0
    shared = torch.randn(2, h + 8, device="cuda", dtype=x.dtype)[:, :h]
    baseline = kernel.fused_moe_bf16(x.contiguous(), w13, w2, weights, ids)
    expected = baseline.clone()
    expected[1:3].add_(shared)
    actual = kernel.fused_moe_bf16(x, w13, w2, weights, ids, shared_add=shared, shared_add_row_offset=1)
    assert torch.equal(actual, expected)
    for _ in range(2):
        kernel.fused_moe_bf16(x, w13, w2, weights, ids, shared_add=shared, shared_add_row_offset=1)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = kernel.fused_moe_bf16(x, w13, w2, weights, ids,
                                       shared_add=shared, shared_add_row_offset=1)
    graph.replay()
    assert torch.equal(replayed, expected)


def test_router_splitk_selection_is_batch_independent():
    assert fused_ops._router_split_k(6144) == 8
    assert fused_ops._router_split_k(1024) == 8
    assert fused_ops._router_split_k(128) == 1
    assert fused_ops._router_split_k(768) == 1


@pytest.mark.skipif(not torch.cuda.is_available() or not fused_ops.HAS_TRITON, reason="CUDA Triton required")
def test_router_splitk_fused_gemm_topk_parity_and_invariance_cuda():
    torch.manual_seed(42)
    e, k, top_k = 256, 6144, 8
    x_full = torch.randn(96, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(e, k, device="cuda", dtype=torch.bfloat16) * 0.02
    bias = torch.randn(e, device="cuda", dtype=torch.float32) * 0.01
    full_logits = fused_ops.hy4_router_logits(x_full, w)
    for m in (1, 2, 12, 32):
        sub_logits = fused_ops.hy4_router_logits(x_full[:m], w)
        assert torch.equal(sub_logits, full_logits[:m])

    ref_w, ref_i = fused_ops.fused_hy4_router_topk(
        full_logits, bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.5, expert_start=24, num_local_experts=8,
    )
    got_w, got_i = fused_ops.fused_hy4_router_gemm_topk(
        x_full, w, bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.5, expert_start=24, num_local_experts=8,
    )
    assert torch.equal(got_w, ref_w)
    assert torch.equal(got_i, ref_i)

    valid_mask = torch.ones(12, device="cuda", dtype=torch.int32)
    valid_mask[9:] = 0
    ref_mw, ref_mi = fused_ops.fused_hy4_router_topk(
        full_logits[:12], bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.0, expert_start=0, num_local_experts=256,
        valid_mask=valid_mask,
    )
    got_mw, got_mi = fused_ops.fused_hy4_router_gemm_topk(
        x_full[:12], w, bias, top_k=top_k, norm_topk_prob=True,
        routed_scaling_factor=1.0, expert_start=0, num_local_experts=256,
        valid_mask=valid_mask,
    )
    assert torch.equal(got_mw, ref_mw)
    assert torch.equal(got_mi, ref_mi)
