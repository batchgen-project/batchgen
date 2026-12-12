"""HY4 numerical, collective-layout and CUDA replay regressions (Waves 1–3)."""

import importlib.util
import logging
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
from batchgen.models.hy.hy_v4.fused_ops import fused_ihc_pre_rmsnorm
from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4MLA,
    HyV4RMSNorm,
    project_lm_head,
)
from batchgen.models.hy.hy_v4.serving_attn import (
    bind_packed_qkv_gate_weight,
    finish_absorbed_with_sink,
    project_mla_2d,
    project_mla_2d_with_gate,
)
from batchgen.models.hy.hy_v4.tp_weight_sharding import shard_hy4_vocab_tensor

BUCKETS = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128)
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


class _CollectiveGroup:
    """Blocking CPU collectives with the same rank-order contract as NCCL."""

    def __init__(self, size):
        self.size = size
        self.barrier = Barrier(size, timeout=30)
        self.inputs = [None] * size
        self.outputs = [None] * size
        self.kinds = [None] * size

    def run(self, rank, kind, out, inp):
        self.inputs[rank] = inp.clone()
        self.outputs[rank] = out
        self.kinds[rank] = kind
        self.barrier.wait()
        if rank == 0:
            assert self.kinds == [kind] * self.size
            if kind == "AG":
                gathered = torch.cat(self.inputs, dim=0)
                for dst in self.outputs:
                    dst.copy_(gathered)
            else:
                reduced = torch.stack(self.inputs).sum(dim=0)
                for dst, chunk in zip(self.outputs, reduced.chunk(self.size, dim=0)):
                    dst.copy_(chunk)
        self.barrier.wait()


class _RankComm:
    def __init__(self, group, rank):
        self.group, self.rank = group, rank
        self.calls = []

    def change_state(self, enable=True):
        return nullcontext()

    def all_gather(self, out, inp):
        self.calls.append("AG")
        self.group.run(self.rank, "AG", out, inp)

    def reduce_scatter(self, out, inp, op=None):
        self.calls.append("RS")
        self.group.run(self.rank, "RS", out, inp)


@pytest.mark.parametrize("bucket", [16, 24, 48, 128])
def test_hierarchical_ep_matches_global_reference(bucket):
    dp, tp, hidden, top_k = 4, 8, 3, 8
    local = bucket // tp
    # Exact dyadic arithmetic isolates layout errors from reduction rounding.
    x = torch.arange(dp * bucket * hidden, dtype=torch.float64).view(dp, bucket, hidden) % 17
    valid = torch.arange(bucket)[None, :] < torch.tensor([0, 1, bucket - 3, bucket])[:, None]
    x *= valid[..., None]
    dp_groups = [_CollectiveGroup(dp) for _ in range(tp)]
    tp_groups = [_CollectiveGroup(tp) for _ in range(dp)]
    shared_weights = [torch.eye(hidden, dtype=torch.float64) * (t + 1) / 8 for t in range(tp)]

    def routed(tokens, mask, rank):
        # Eight selected experts per row, eight resident experts per rank.
        chosen = (tokens[:, :1].long() * 11 + torch.arange(top_k) * 31) % 256
        owned = (chosen >= rank * 8) & (chosen < (rank + 1) * 8)
        weighted = (owned * (chosen + 1)).sum(-1, keepdim=True).to(tokens.dtype) / 256
        return (tokens + 1) * weighted * mask[:, None]

    def run(rank):
        d, t = divmod(rank, tp)
        owner = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
        owner.dp_size, owner.tp_size, owner.dp_rank, owner.tp_rank = dp, tp, d, t
        owner.hidden_size = hidden
        owner._symm_h2d_ready = False
        owner._dp_comm = _RankComm(dp_groups[t], d)
        owner._tp_comm = _RankComm(tp_groups[d], t)
        gathered = owner._h2d_gather(x[d, t * local:(t + 1) * local].contiguous())
        all_valid = owner._h2d_gather(valid[d, t * local:(t + 1) * local].to(torch.int32))
        expected_tokens = x.view(dp, tp, local, hidden).transpose(0, 1).reshape(-1, hidden)
        expected_mask = valid.view(dp, tp, local).transpose(0, 1).reshape(-1).int()
        assert torch.equal(gathered, expected_tokens)
        assert torch.equal(all_valid, expected_mask)
        shared = x[d] @ shared_weights[t]
        partial = routed(gathered, all_valid, rank)
        partial.view(tp, dp, local, hidden)[:, d].add_(shared.view(tp, local, hidden))
        out = owner._h2d_reduce(partial, bucket=bucket)
        assert owner._dp_comm.calls == ["AG", "AG", "RS"]
        assert owner._tp_comm.calls == ["AG", "AG", "RS", "AG"]
        return out

    with ThreadPoolExecutor(max_workers=dp * tp) as pool:
        actual = list(pool.map(run, range(dp * tp)))
    flat = x.reshape(-1, hidden)
    global_ep = sum(routed(flat, valid.reshape(-1), rank) for rank in range(dp * tp))
    reference = global_ep.view(dp, bucket, hidden) + sum(x @ w for w in shared_weights)
    for rank, out in enumerate(actual):
        assert torch.equal(out, reference[rank // tp])
        assert torch.count_nonzero(out[~valid[rank // tp]]) == 0


def _small_config(**kwargs):
    values = dict(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        q_lora_rank=16, kv_lora_rank=16, qk_nope_head_dim=8,
        qk_rope_head_dim=8, v_head_dim=8, indexer_types=["full"],
        hc_mult=4, rms_norm_eps=1e-5,
    )
    values.update(kwargs)
    return HyV4Config(**values)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bound", [False, True])
@torch.no_grad()
def test_packed_projection_and_direct_output_match_original(dtype, bound, monkeypatch, caplog):
    torch.manual_seed(71)
    module = HyV4MLA(_small_config(), layer_idx=0).to(dtype=dtype)
    module.learnable_sink_param.data = torch.randn(module.num_heads, dtype=torch.float32)
    hidden = torch.randn(4, 32, dtype=dtype)
    angle = torch.randn(4, 4)
    cos, sin = angle.cos().to(dtype), angle.sin().to(dtype)
    original = project_mla_2d(module, hidden, cos, sin)
    gate = F.linear(hidden, module.linear_gate.weight)
    if bound:
        bind_packed_qkv_gate_weight(module)
        assert module._w_qkv_gate.is_contiguous()
    result = project_mla_2d_with_gate(module, hidden, cos, sin)
    for actual, expected in zip(result, (*original, gate)):
        if bound and dtype == torch.float32:
            assert torch.allclose(actual, expected, rtol=1e-6, atol=1e-6)
        else:
            assert torch.equal(actual, expected)
    if not bound:
        assert "not bound" in caplog.text

    latent = torch.randn(4, 1, 4, 16, dtype=dtype)
    lse = torch.randn(4, 4, 1, dtype=torch.float32)
    lse[0] = -torch.inf
    reference = finish_absorbed_with_sink(module, latent, lse, hidden)
    storage = torch.empty(8, 32, dtype=dtype)
    out_buf = storage[:4]
    seen = []
    original_matmul = torch.matmul

    def matmul(a, b, *, out=None):
        assert out is out_buf
        seen.append("matmul")
        return original_matmul(a, b, out=out)

    def reduce(tensor):
        assert tensor.data_ptr() == out_buf.data_ptr()
        seen.append("reduce")
        tensor.mul_(2)
        return tensor

    def unexpected(*args, **kwargs):
        raise AssertionError("Precomputed gate and custom reduction must skip these calls")

    monkeypatch.setattr(F, "linear", unexpected)
    monkeypatch.setattr(torch, "matmul", matmul)
    monkeypatch.setattr("batchgen.models.hy.hy_v4.serving_attn._reduce_tp", unexpected)
    actual = finish_absorbed_with_sink(
        module, latent, lse, hidden, gate_logits=result[-1],
        tp_allreduce_fn=reduce, out_buf=out_buf,
    )
    assert actual is out_buf
    assert seen == ["matmul", "reduce"]
    if bound and dtype == torch.float32:
        assert torch.allclose(actual, reference * 2, rtol=1e-6, atol=1e-6)
    else:
        assert torch.equal(actual, reference * 2)
    assert torch.isfinite(actual).all()


def test_missing_attention_gate_fails_explicitly():
    module = HyV4MLA(_small_config(), layer_idx=0)
    module.linear_gate = None
    with pytest.raises(ValueError, match="requires linear_gate"):
        bind_packed_qkv_gate_weight(module)
    with pytest.raises(ValueError, match="requires linear_gate"):
        project_mla_2d_with_gate(module, torch.zeros(1, 32), torch.ones(1, 4), torch.zeros(1, 4))


def test_bind_packed_qkv_gate_weight_is_idempotent_across_parameter_rebinding():
    module = HyV4MLA(_small_config(), layer_idx=0)
    bind_packed_qkv_gate_weight(module)
    storage_id = module._w_qkv_gate.untyped_storage()._cdata
    expected = module._w_qkv_gate.clone()

    # Re-binding the same module (as decode_cuda_graph._bind_kv_caches does) must
    # reuse the exact underlying storage with zero extra allocation.
    bind_packed_qkv_gate_weight(module)
    assert module._w_qkv_gate.untyped_storage()._cdata == storage_id

    # Re-binding a second phase module sharing cached nn.Parameter views (as
    # Parallel_Strategy_Manager does across prefill/decode) must also reuse it.
    module2 = HyV4MLA(_small_config(), layer_idx=0)
    module2.q_a_proj.weight = torch.nn.Parameter(module.q_a_proj.weight.data, requires_grad=False)
    module2.kv_a_proj_with_mqa.weight = torch.nn.Parameter(
        module.kv_a_proj_with_mqa.weight.data, requires_grad=False
    )
    module2.linear_gate.weight = torch.nn.Parameter(
        module.linear_gate.weight.data, requires_grad=False
    )
    bind_packed_qkv_gate_weight(module2)
    assert module2._w_qkv_gate.untyped_storage()._cdata == storage_id
    assert torch.equal(module2._w_qkv_gate, expected)


@pytest.mark.parametrize("failure", [None, "allocate", "rendezvous", "smoke"])
def test_symmetric_reduction_init_and_release(failure, monkeypatch, caplog):
    symm = types.ModuleType("torch.distributed._symmetric_memory")
    group = SimpleNamespace(group_name="test_tp")
    calls = []

    def empty(shape, *, dtype, device):
        calls.append("allocate")
        if failure == "allocate":
            raise RuntimeError("allocation unavailable")
        assert shape == (16, 32) and dtype == torch.bfloat16
        return torch.empty(shape, dtype=dtype)

    def rendezvous(buf, process_group):
        calls.append("rendezvous")
        assert process_group is group
        if failure == "rendezvous":
            raise RuntimeError("rendezvous unavailable")
        return object()

    def reduce(buf, op, group_name):
        calls.append("reduce")
        assert op == "sum" and group_name == "test_tp"
        if failure == "smoke":
            raise RuntimeError("multimem unavailable")
        buf.mul_(8)

    symm.empty, symm.rendezvous = empty, rendezvous
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", symm)
    monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", reduce, raising=False)
    owner = HyV4DecodeStepGraph(
        torch.nn.Module(), _small_config(), device=torch.device("cuda"),
        rank=0, world_size=8, tp_size=8, tp_rank=0, tp_group=group,
        max_context_length=32, shared_expert_weights={}, buckets=[8, 16],
    )
    if failure is None:
        assert calls == ["allocate", "rendezvous", "reduce"]
        assert torch.count_nonzero(owner._symm_ar_buf[:1]) == 0
        buf = owner._symm_ar_buf[:8].fill_(1)
        assert owner._tp_allreduce_symm(buf) is buf
        assert torch.equal(buf, torch.full_like(buf, 8))
        with pytest.raises(ValueError, match="registered output buffer"):
            owner._tp_allreduce_symm(buf.clone())
    else:
        assert owner._symm_ar_buf is None and owner._symm_ar_handle is None
        assert caplog.text.count("symmetric-memory TP all-reduce unavailable") == 1
    owner.release()
    assert owner._symm_ar_buf is None and owner._symm_ar_handle is None


def test_hierarchical_bucket_divisibility_guard():
    with pytest.raises(ValueError, match="divisible"):
        HyV4DecodeStepGraph(
            torch.nn.Module(), _small_config(), device=torch.device("cpu"),
            rank=0, world_size=32, tp_size=8, tp_rank=0, tp_group=None,
            max_context_length=32, shared_expert_weights={}, buckets=[8, 12],
        )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(1, 4, 32), (8, 4, 6144), (3, 3, 37)])
@torch.no_grad()
def test_ihc_rmsnorm_eager_exact(dtype, shape):
    torch.manual_seed(13)
    m, hc, hidden = shape
    pre = HyV4HCPre(_small_config(hidden_size=hidden, hc_mult=hc))
    pre.magnitude, pre.hc_eps, pre.layernorm_epsilon = 1.7, 3e-6, 2e-5
    pre.hc_fn.weight.normal_(0, 0.02)
    pre.hc_scale.copy_(torch.tensor([0.03, 0.07]))
    pre.hc_base.normal_(0, 0.1)
    norm = HyV4RMSNorm(hidden, eps=7e-5).to(dtype)
    norm.weight.uniform_(0.8, 1.2)
    x = torch.randn(m, hc, hidden * 2, dtype=dtype)[..., ::2]
    x[0].zero_()
    reduced, expected_post = pre(x)
    actual, post = fused_ihc_pre_rmsnorm(
        x, pre.hc_fn.weight, pre.hc_scale, pre.hc_base, norm.weight,
        magnitude=pre.magnitude, hc_eps=pre.hc_eps,
        ihc_norm_eps=pre.layernorm_epsilon, rms_eps=norm.variance_epsilon,
    )
    assert torch.equal(actual, norm(reduced))
    assert torch.equal(post, expected_post)
    assert actual.dtype == dtype and post.dtype == torch.float32


def _capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    graph.replay()
    return graph, result


@CUDA
@pytest.mark.parametrize("heads,page_size,layout", [(1, 16, 3), (8, 64, 4), (16, 64, 4)])
@torch.no_grad()
def test_mla_split_kv_cuda(heads, page_size, layout):
    from batchgen_kernels.triton.mla_h8_decode import triton_mla_h8_decode

    torch.manual_seed(91)
    b, max_len = 8, 257
    pages_per_row = (max_len + page_size - 1) // page_size
    pages = b * pages_per_row
    q = torch.randn(heads, b, 512, device="cuda", dtype=torch.bfloat16).transpose(0, 1)
    qr = torch.randn(b, heads, 64, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(pages, page_size, 576, device="cuda", dtype=torch.bfloat16)
    blocked = kv.unsqueeze(2) if layout == 4 else kv
    table = torch.randperm(pages, device="cuda").int().view(b, pages_per_row)
    lengths = torch.tensor([0, 1, 15, 33, 63, 65, 129, max_len], dtype=torch.int32, device="cuda")
    scale = 1 / 16

    def check(out, lse):
        assert out.shape == (b, 1, heads, 512) and out.dtype == torch.bfloat16
        assert lse.shape == (b, heads, 1) and lse.dtype == torch.float32
        assert torch.isfinite(out).all() and not torch.isnan(lse).any()
        for row, length in enumerate(lengths.cpu().tolist()):
            if length == 0:
                assert torch.count_nonzero(out[row]) == 0
                assert torch.isneginf(lse[row]).all()
                continue
            keys = kv[table[row].long()].reshape(-1, 576)[:length].float()
            scores = (q[row].float() @ keys[:, :512].t() + qr[row].float() @ keys[:, 512:].t()) * scale
            expected = scores.softmax(-1) @ keys[:, :512]
            torch.testing.assert_close(out[row, 0].float(), expected, rtol=2e-2, atol=1e-2)
            torch.testing.assert_close(lse[row, :, 0], scores.logsumexp(-1), rtol=1e-5, atol=2e-5)

    graph, (out, lse) = _capture(lambda: triton_mla_h8_decode(q, qr, blocked, table, lengths, scale))
    check(out, lse)
    lengths.zero_()
    graph.replay()
    check(out, lse)


@CUDA
@pytest.mark.parametrize("m", BUCKETS)
@torch.no_grad()
def test_ihc_rmsnorm_cuda(m):
    torch.manual_seed(23)
    pre = HyV4HCPre(_small_config(hidden_size=6144)).cuda()
    pre.hc_fn.weight.normal_(0, 0.02)
    pre.hc_base.normal_(0, 0.1)
    norm = HyV4RMSNorm(6144).to(device="cuda", dtype=torch.bfloat16)
    norm.weight.uniform_(0.8, 1.2)
    x = torch.randn(m, 4, 6144, dtype=torch.bfloat16, device="cuda")

    def run():
        return fused_ihc_pre_rmsnorm(
            x, pre.hc_fn.weight, pre.hc_scale, pre.hc_base, norm.weight,
            magnitude=pre.magnitude, hc_eps=pre.hc_eps,
            ihc_norm_eps=pre.layernorm_epsilon, rms_eps=norm.variance_epsilon,
        )

    graph, (out, post) = _capture(run)
    for zero in (False, True):
        if zero:
            x.zero_()
            graph.replay()
        reduced, expected_post = pre(x)
        torch.testing.assert_close(out, norm(reduced), rtol=1e-2, atol=1.6e-2)
        torch.testing.assert_close(post, expected_post, rtol=2e-6, atol=2e-6)
        assert out.dtype == torch.bfloat16 and post.dtype == torch.float32


def _moe_reference(x, w13, w2, weights, ids, limit):
    m, top_k = ids.shape
    slots = torch.zeros(m, top_k, w2.shape[1], dtype=torch.float32, device=x.device)
    for expert in range(w13.shape[0]):
        rows, choices = torch.where(ids == expert)
        gu = F.linear(x[rows], w13[expert]).float()
        gate, up = gu.chunk(2, -1)
        if limit is not None:
            gate = gate.clamp(max=limit)
            up = up.clamp(min=-limit, max=limit)
        activated = (F.silu(gate) * up).to(x.dtype)
        slots[rows, choices] = F.linear(activated, w2[expert]).float()
    return (slots * weights[..., None]).sum(1).to(x.dtype)


@CUDA
@pytest.mark.parametrize("limit", [None, 10.0])
@pytest.mark.parametrize("shape", [(1, 8, 64, 64, 65, 8), (16, 8, 6144, 2048, 6144, 8), (1024, 32, 64, 64, 64, 8)])
@torch.no_grad()
def test_persistent_moe_cuda(shape, limit, monkeypatch):
    import importlib

    kernel = importlib.import_module("batchgen_kernels.triton.fused_moe_bf16")
    m, e, k, n, h, top_k = shape
    torch.manual_seed(51)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w13 = torch.randn(e, 2 * n, k, device="cuda", dtype=torch.bfloat16) * 0.25
    w2 = torch.randn(e, h, n, device="cuda", dtype=torch.bfloat16) * 0.02
    ids = torch.randint(-1, e, (m, top_k), device="cuda", dtype=torch.int32)
    ids[:, 0] = -1
    ids[:, -1] = e + 2
    weights = torch.rand(m, top_k, device="cuda", dtype=torch.float32) / top_k
    weights.masked_fill_((ids < 0) | (ids >= e), 0)

    def forbidden(*args, **kwargs):
        raise AssertionError("Resident small-E shapes must use the persistent path")

    monkeypatch.setattr(kernel, "_fused_moe_bf16_chunk", forbidden)
    graph, out = _capture(lambda: kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=limit))
    reference = _moe_reference(x, w13, w2, weights, ids, limit)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=2e-2)
    ids.fill_(-1)
    weights.zero_()
    graph.replay()
    assert torch.count_nonzero(out) == 0


@CUDA
@pytest.mark.parametrize("e,m,k,n,dtype", [
    (33, 4, 64, 64, torch.bfloat16),
    (8, 1025, 64, 64, torch.bfloat16),
    (8, 4, 65, 63, torch.bfloat16),
    (8, 4, 64, 64, torch.float16),
])
@torch.no_grad()
def test_nonpersistent_moe_contract(e, m, k, n, dtype, monkeypatch):
    import importlib

    kernel = importlib.import_module("batchgen_kernels.triton.fused_moe_bf16")
    torch.manual_seed(61)
    x = torch.randn(m, k, device="cuda", dtype=dtype)
    w13 = torch.randn(e, 2 * n, k, device="cuda", dtype=dtype) * 0.1
    w2 = torch.randn(e, 64, n, device="cuda", dtype=dtype) * 0.1
    ids = torch.randint(0, e, (m, 8), device="cuda", dtype=torch.int32)
    weights = torch.full((m, 8), 1 / 8, device="cuda")

    def forbidden(*args, **kwargs):
        raise AssertionError("This shape requires the existing non-persistent path")

    monkeypatch.setattr(kernel, "_fused_moe_bf16_persistent", forbidden)
    out = kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=10.0)
    reference = _moe_reference(x, w13, w2, weights, ids, 10.0)
    torch.testing.assert_close(out, reference, rtol=2e-2, atol=1e-2)


@pytest.mark.parametrize("failure", [None, "ag_alloc", "ag_rendezvous", "rs_alloc", "rs_rendezvous", "ag_smoke", "rs_smoke"])
def test_symmetric_h2d_init_failure_cleanup(failure, monkeypatch, caplog):
    symm = types.ModuleType("torch.distributed._symmetric_memory")
    group = SimpleNamespace(group_name="tp8")
    allocated, handles, smoke = [], [], []
    cpu_empty, cpu_ones = torch.empty, torch.ones

    def empty(shape, *, dtype, device):
        index = len(allocated)
        if failure is not None and failure == {1: "ag_alloc", 2: "rs_alloc"}.get(index):
            raise RuntimeError(failure)
        assert shape == ((16, 32) if index == 0 else (64, 32))
        buf = cpu_empty(shape, dtype=dtype)
        allocated.append(buf)
        return buf

    def rendezvous(buf, pg):
        assert pg is group
        index = len(handles)
        if failure is not None and failure == {1: "ag_rendezvous", 2: "rs_rendezvous"}.get(index):
            raise RuntimeError(failure)
        handle = object()
        handles.append(handle)
        return handle

    def ag(inp, name, out):
        smoke.append("ag")
        assert name == "tp8" and inp.shape == (1, 32) and out.shape == (8, 32)
        if failure == "ag_smoke":
            raise RuntimeError(failure)
        out.copy_(inp.expand_as(out))

    def rs(inp, name, split_last_dim, out):
        smoke.append("rs")
        assert name == "tp8" and split_last_dim is False
        assert inp.ndim == 1 and out.ndim == 1
        assert inp.shape == (8 * 32,) and out.shape == (32,)
        assert torch.equal(inp, torch.ones_like(inp))
        if failure == "rs_smoke":
            raise RuntimeError(failure)
        out.copy_(inp.view(8, 32).sum(0))

    symm.empty, symm.rendezvous = empty, rendezvous
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", symm)
    monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: cpu_empty(shape, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda shape, **kw: cpu_ones(shape, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", lambda *args: None, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_gather_out", ag, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "reduce_scatter_out", rs, raising=False)
    owner = HyV4DecodeStepGraph(
        torch.nn.Module(), _small_config(), device=torch.device("cuda"),
        rank=0, world_size=32, tp_size=8, tp_rank=0, tp_group=group,
        max_context_length=32, shared_expert_weights={}, buckets=[8, 16],
    )
    assert owner._symm_ar_buf is allocated[0]
    assert owner._symm_h2d_ready == (failure is None)
    if failure is None:
        assert smoke == ["ag", "rs"]
        assert owner._symm_ag_buf is allocated[1] and owner._symm_rs_buf is allocated[2]
        assert owner._symm_ag_handle is handles[1] and owner._symm_rs_handle is handles[2]
        assert not caplog.records
    else:
        assert owner._symm_ag_buf is owner._symm_ag_handle is None
        assert owner._symm_rs_buf is owner._symm_rs_handle is None
        assert len(caplog.records) == 1 and caplog.records[0].levelno == logging.WARNING
        assert "using existing TP collectives" in caplog.text and failure in caplog.text
        # Exercise the actual fallback after the failed initializer.
        owner._dp_comm = SimpleNamespace(change_state=lambda **kw: nullcontext(),
                                        all_gather=lambda out, inp: out.copy_(inp.repeat(4, 1)))
        tp_calls = []
        def tp_ag(out, inp):
            tp_calls.append("ag")
            out.copy_(inp.repeat(8, 1))
        owner._tp_comm = SimpleNamespace(change_state=lambda **kw: nullcontext(), all_gather=tp_ag)
        assert torch.equal(owner._h2d_gather(cpu_ones((2, 32), dtype=torch.bfloat16)),
                           cpu_ones((64, 32), dtype=torch.bfloat16))
        assert tp_calls == ["ag"]
        owner._dp_comm = owner._tp_comm = None
    owner.release()
    owner.release()
    assert owner._symm_ag_buf is owner._symm_ag_handle is None
    assert owner._symm_rs_buf is owner._symm_rs_handle is None
    assert not owner._symm_h2d_ready


@pytest.mark.parametrize("bucket", [16, 24, 48, 128])
@pytest.mark.parametrize("backend", ["symm", "symm_dist_dp", "tp_comm", "dist", "non_symm", "offset", "non_bf16"])
def test_h2d_symmetric_collectives_exact(bucket, backend, monkeypatch):
    dp, tp, hidden = 4, 8, 3
    local = bucket // tp
    dtype = torch.float32 if backend == "non_bf16" else torch.bfloat16
    x = (torch.arange(dp * bucket * hidden).reshape(dp, bucket, hidden) % 5).to(dtype)
    dp_groups = [_CollectiveGroup(dp) for _ in range(tp)]
    tp_groups = [_CollectiveGroup(tp) for _ in range(dp)]
    groups = {}
    calls = [[] for _ in range(dp * tp)]
    for rank in range(dp * tp):
        d, t = divmod(rank, tp)
        groups[f"tp{rank}"] = (tp_groups[d], t, rank)
        groups[f"dp{rank}"] = (dp_groups[t], d, rank)

    def ag(inp, name, out):
        group, t, rank = groups[name]
        calls[rank].append("symm_ag")
        group.run(t, "AG", out, inp)

    def rs(inp, name, split, out):
        assert split is False
        assert inp.ndim == 1 and out.ndim == 1
        group, t, rank = groups[name]
        calls[rank].append("symm_rs")
        group.run(t, "RS", out, inp)

    def dist_run(kind, out, inp, *, group, **kw):
        coll, r, rank = groups[group.group_name]
        calls[rank].append(f"dist_{group.group_name[:2]}_{kind}")
        coll.run(r, kind, out, inp)

    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_gather_out", ag, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "reduce_scatter_out", rs, raising=False)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", lambda out, inp, **kw: dist_run("AG", out, inp, **kw))
    monkeypatch.setattr(torch.distributed, "reduce_scatter_tensor", lambda out, inp, **kw: dist_run("RS", out, inp, **kw))

    def run(rank):
        d, t = divmod(rank, tp)
        owner = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
        owner.dp_size, owner.tp_size, owner.dp_rank, owner.tp_rank = dp, tp, d, t
        owner.hidden_size = hidden
        owner.dp_group, owner.tp_group = (SimpleNamespace(group_name=f"{g}{rank}") for g in ("dp", "tp"))
        owner._dp_comm = None if backend in ("dist", "symm_dist_dp") else _RankComm(dp_groups[t], d)
        owner._tp_comm = None if backend == "dist" else _RankComm(tp_groups[d], t)
        owner._symm_h2d_ready = backend not in ("dist", "tp_comm")
        owner._symm_ag_buf = torch.empty(dp * bucket, hidden, dtype=torch.bfloat16)
        owner._symm_rs_buf = torch.empty(dp * bucket + (backend == "offset"), hidden, dtype=torch.bfloat16)
        owner._symm_ar_buf = torch.empty(bucket, hidden, dtype=torch.bfloat16)
        # A strided input also exercises the contiguous collective boundary.
        storage = torch.zeros(local, hidden * 2, dtype=dtype)
        storage[:, ::2] = x[d, t * local:(t + 1) * local]
        gathered = owner._h2d_gather(storage[:, ::2])
        expected = x.view(dp, tp, local, hidden).transpose(0, 1).reshape(-1, hidden)
        assert torch.equal(gathered, expected)
        if backend in ("non_symm", "non_bf16", "dist", "tp_comm"):
            partial = gathered.clone()
        elif backend == "offset":
            partial = owner._symm_rs_buf[1:]
            partial.copy_(gathered)
        else:
            partial = owner._symm_rs_buf[:dp * bucket] if bucket != 16 else owner._symm_rs_buf
            partial.copy_(gathered)
        partial.view(tp, dp, local, hidden)[:, d].add_(1)
        out = owner._h2d_reduce(partial, bucket=bucket)
        assert torch.equal(out, x[d] * (dp * tp) + tp)
        assert out.dtype == dtype
        if owner._tp_comm is not None:
            expected_calls = (["AG", "RS", "AG"] if backend in ("tp_comm", "non_bf16") else
                              ["RS"] if backend in ("non_symm", "offset") else [])
            assert owner._tp_comm.calls == expected_calls
        if backend in ("symm", "symm_dist_dp"):
            assert [c for c in calls[rank] if c.startswith("symm")] == ["symm_ag", "symm_rs", "symm_ag"]
        # Validity masks always use the original TP collective.
        mask = owner._h2d_gather(torch.full((local,), rank, dtype=torch.int32))
        expected_mask = torch.tensor([d0 * tp + t0 for t0 in range(tp) for d0 in range(dp)]).repeat_interleave(local).int()
        assert torch.equal(mask, expected_mask)
        if owner._tp_comm is not None:
            assert owner._tp_comm.calls[-1] == "AG"

    with ThreadPoolExecutor(max_workers=dp * tp) as pool:
        list(pool.map(run, range(dp * tp)))


@pytest.mark.parametrize("vocab,tp,align", [(137, 8, 64), (128167, 8, 64), (512, 8, 64), (17, 1, 64), (13, 3, 4)])
def test_vocab_shards_padding_and_identity(vocab, tp, align):
    weight = torch.arange(vocab * 2).reshape(vocab, 2).float()
    original = weight.clone()
    shards = [shard_hy4_vocab_tensor(weight, tp, rank, align) for rank in range(tp)]
    assert all(size == vocab for _, size in shards)
    combined = torch.cat([shard for shard, _ in shards])
    assert torch.equal(combined[:vocab], weight) and torch.equal(original, weight)
    assert torch.count_nonzero(combined[vocab:]) == 0
    if tp == 1:
        assert shards[0][0] is weight
    else:
        assert len({shard.shape for shard, _ in shards}) == 1
        assert shards[0][0].shape[0] % align == 0
        assert all(shard.is_contiguous() for shard, _ in shards)


@pytest.mark.parametrize("tp,rank,align", [(0, 0, 64), (-1, 0, 64), (8, -1, 64), (8, 8, 64), (1, 1, 64), (8, 0, 0)])
def test_vocab_shard_invalid_arguments(tp, rank, align):
    with pytest.raises(ValueError):
        shard_hy4_vocab_tensor(torch.ones(137, 4), tp, rank, align)


@pytest.mark.parametrize("shape", [(3, 4), (2, 3, 4), (0, 4), (2, 0, 4)])
@pytest.mark.parametrize("fp32", [False, True])
@pytest.mark.parametrize("use_comm", [False, True])
@torch.no_grad()
def test_tp_vocab_projection_exact(shape, fp32, use_comm, monkeypatch):
    # Dyadic inputs give exact GEMM comparison even when the shard changes tiling.
    weight = ((torch.arange(137 * 4).reshape(137, 4) % 9) - 4).to(torch.bfloat16) / 8
    hidden = (torch.arange(torch.Size(shape).numel()).reshape(shape) % 7).to(torch.bfloat16) / 4
    hidden = hidden.transpose(0, 1) if len(shape) == 3 else hidden
    expected = F.linear(hidden.float(), weight.float()) if fp32 else F.linear(hidden, weight)
    parts = [shard_hy4_vocab_tensor(weight, 8, rank)[0] for rank in range(8)]
    group = object()
    calls = []

    def gather(out, inp, *, group):
        assert group is pg
        calls.append(1)
        flat = hidden.reshape(-1, 4)
        logits = [F.linear(flat.float(), w.float()) if fp32 else F.linear(flat, w) for w in parts]
        assert torch.equal(inp, logits[current_rank])
        assert out.shape == (8 * flat.shape[0], 64) and inp.is_contiguous()
        out.copy_(torch.cat(logits))

    pg = group
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    comm = SimpleNamespace(change_state=lambda **kw: nullcontext(),
                           all_gather=lambda out, inp: gather(out, inp, group=pg)) if use_comm else None
    for current_rank in range(8):
        head = torch.nn.Linear(4, 64, bias=False).to(torch.bfloat16)
        head.weight = torch.nn.Parameter(parts[current_rank], requires_grad=False)
        head._tp_size, head._tp_vocab_size, head._tp_group = 8, 137, pg
        actual = project_lm_head(head, hidden, enable_fp32=fp32, tp_comm=comm)
        assert torch.equal(actual, expected) and actual.dtype == expected.dtype and actual.is_contiguous()
    assert len(calls) == (8 if hidden.numel() else 0)
    full_head = torch.nn.Linear(4, 137, bias=False).to(torch.bfloat16)
    full_head.weight = torch.nn.Parameter(weight, requires_grad=False)
    assert torch.equal(project_lm_head(full_head, hidden, enable_fp32=fp32), expected)


def test_lm_head_materialization_reuses_shards_across_phases(monkeypatch):
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager,
    )
    manager = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    manager.global_rank = 3
    manager.parameter_server = SimpleNamespace(load_dfly=False)
    manager._cuda_device = lambda phase: torch.device("cpu")
    group = object()
    manager._bind_active_attn_tp = lambda tp: group if tp > 1 else None
    weight = torch.randn(137, 32, dtype=torch.bfloat16)
    manager._device_skeleton = {"lm_head.weight": weight}
    manager._shared_indexer_gpu = None
    manager._shared_dense_mlp_gpu, manager._shared_lm_head_gpu = {}, {}
    manager._shared_attn_gpu = {}
    models = []
    for phase, tp in [("prefill", 8), ("decode", 8), ("prefill", 1)]:
        model = torch.nn.Module()
        model.config = _small_config(vocab_size=137)
        model.lm_head = torch.nn.Linear(32, 137, bias=False)
        model.model = SimpleNamespace(layers=[])
        cfg = SimpleNamespace(layout=SimpleNamespace(attention=SimpleNamespace(group_size=tp), phase=phase),
                              indexer_types=[], first_k_dense_replace=0)
        instance = SimpleNamespace(model=model, config=cfg, weights=SimpleNamespace(host={}, resident_experts={}))
        manager._materialize_phase(instance)
        assert model.lm_head._tp_size == tp and model.lm_head._tp_vocab_size == 137
        assert model.lm_head._tp_group is (group if tp > 1 else None)
        assert model.lm_head.out_features == model.lm_head.weight.shape[0] == (64 if tp > 1 else 137)
        models.append(model)
    assert models[0].lm_head.weight.untyped_storage()._cdata == models[1].lm_head.weight.untyped_storage()._cdata
    assert len(manager._shared_lm_head_gpu) == 1
    assert torch.equal(models[2].lm_head.weight, weight)


@pytest.fixture
def cpu_triton_loader(monkeypatch):
    """Load production wrappers/JIT bodies without importing a CUDA runtime."""
    triton = types.ModuleType("triton")
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.next_power_of_2 = lambda value: 1 << (value - 1).bit_length()
    triton.language = tl
    weighted = types.ModuleType("batchgen_kernels.triton.moe_weighted_sum")
    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected GPU kernel call in a CPU wrapper test")
    weighted.moe_weighted_sum_triton = unexpected
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    monkeypatch.setitem(sys.modules, weighted.__name__, weighted)

    def load(name):
        path = Path(__file__).resolve().parents[1] / "batchgen_kernels" / "triton" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"_hy4_cpu_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, tl
    return load


@pytest.mark.parametrize("entry", ["fused_moe_bf16", "_fused_moe_bf16_persistent"])
@pytest.mark.parametrize("bad", ["shape", "dtype", "device", "contiguous"])
def test_moe_out_validation_cpu(entry, bad, cpu_triton_loader):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    x, w13, w2 = torch.ones(2, 64, dtype=torch.bfloat16), torch.ones(8, 128, 64), torch.ones(8, 64, 64)
    buffers = {
        "shape": torch.empty(3, 64, dtype=x.dtype),
        "dtype": torch.empty(2, 64, dtype=torch.float32),
        "device": torch.empty(2, 64, dtype=x.dtype, device="meta"),
        "contiguous": torch.empty(2, 128, dtype=x.dtype)[:, ::2],
    }
    with pytest.raises(ValueError, match=bad):
        getattr(kernel, entry)(x, w13, w2, torch.ones(2, 8), torch.zeros(2, 8, dtype=torch.int32),
                               swiglu_limit=7.0, out=buffers[bad])


@pytest.mark.parametrize("m", [0, 1, 5])
@pytest.mark.parametrize("provided", [False, True])
def test_moe_out_nonpersistent_cpu(m, provided, cpu_triton_loader, monkeypatch, caplog):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    monkeypatch.setattr(kernel, "_MAX_CHUNK_TOKENS", 2)
    torch.manual_seed(5)
    x = torch.randn(m, 4, dtype=torch.bfloat16)
    w13, w2 = torch.randn(2, 8, 4, dtype=x.dtype), torch.randn(2, 4, 4, dtype=x.dtype)
    ids = torch.arange(2).expand(m, 2).int()
    weights = torch.full((m, 2), 0.5)
    calls = []
    def chunk(x, w13, w2, weights, ids, *, swiglu_limit):
        calls.append(x.shape[0])
        return _moe_reference(x, w13, w2, weights, ids, swiglu_limit)
    monkeypatch.setattr(kernel, "_fused_moe_bf16_chunk", chunk)
    storage = torch.full((m + 1, 4), -19.0, dtype=x.dtype)
    out = storage[:m] if provided else None
    result = kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=7.0, out=out)
    assert torch.equal(result, _moe_reference(x, w13, w2, weights, ids, 7.0))
    if provided:
        assert result is out
        assert torch.equal(storage[m], torch.full((4,), -19.0, dtype=x.dtype))
    assert sum(calls) == m
    if m:
        assert "non-persistent path" in caplog.text


class _KernelLaunch:
    def __init__(self, run):
        self.run = run

    def __getitem__(self, grid):
        return lambda *args, **kw: self.run(grid, args, kw)


@pytest.mark.parametrize("m", [1, 32, 33, 129])
@pytest.mark.parametrize("provided", [False, True])
def test_persistent_moe_out_and_alignment_launch_cpu(m, provided, cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    torch.manual_seed(8)
    x = torch.randn(m, 64, dtype=torch.bfloat16)
    w13 = torch.randn(8, 128, 64, dtype=x.dtype) / 8
    w2 = torch.randn(8, 64, 64, dtype=x.dtype) / 8
    weights = torch.full((m, 8), 1 / 8)
    ids = torch.arange(8).expand(m, 8).int()
    expected = _moe_reference(x, w13, w2, weights, ids, 7.0)
    calls = []
    storage = torch.full((m + 1, 64), -19.0, dtype=x.dtype)
    out = storage[:m] if provided else None
    def align(grid, args, kw):
        assert grid == (1,)  # The kernel loops over all slots in one CTA.
        assert (kw["BLOCK_T"], kw["num_warps"]) == ((512, 8) if m * 8 > 256 else (256, 4))
        assert args[-1] == m * 8
        calls.append("align")
    def weighted(grid, args, kw):
        if provided:
            assert args[3] is out
        args[3].copy_(expected)
        calls.append("weighted")
    monkeypatch.setattr(kernel, "_align_compact_kernel", _KernelLaunch(align))
    monkeypatch.setattr(kernel, "_persistent_moe_stage1_swiglu_kernel", _KernelLaunch(lambda *args: calls.append("stage1")))
    monkeypatch.setattr(kernel, "_persistent_moe_stage2_kernel", _KernelLaunch(lambda *args: calls.append("stage2")))
    monkeypatch.setattr(kernel, "_compact_weighted_sum_kernel", _KernelLaunch(weighted))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=8))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    result = kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=7.0, out=out)
    assert calls == ["align", "stage1", "stage2", "weighted"]
    assert torch.equal(result, expected)
    if provided:
        assert result is out
        assert torch.equal(storage[m], torch.full((64,), -19.0, dtype=x.dtype))


class _CpuPointer:
    """Bounds-checked pointer operations for executing the real Triton math on CPU."""
    def __init__(self, tensor, offset=0, reads=None):
        self.tensor, self.offset, self.reads = tensor, offset, reads
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return _CpuPointer(self.tensor, self.offset + offset, self.reads)


def _install_cpu_tl(tl):
    def load(ptr, mask=None, other=0, eviction_policy=None):
        _ = eviction_policy
        indices = torch.as_tensor(ptr.offset).long()
        valid = torch.ones_like(indices, dtype=torch.bool) if mask is None else torch.broadcast_to(mask, indices.shape)
        selected = indices[valid]
        assert torch.all((selected >= 0) & (selected < ptr.tensor.numel()))
        if ptr.reads is not None:
            ptr.reads.append(selected.clone())
        out = torch.full(indices.shape, other, dtype=ptr.tensor.dtype)
        out[valid] = ptr.tensor.reshape(-1)[selected]
        return out
    def store(ptr, value, mask=None):
        indices, value = torch.broadcast_tensors(torch.as_tensor(ptr.offset).long(), torch.as_tensor(value))
        valid = torch.ones_like(indices, dtype=torch.bool) if mask is None else torch.broadcast_to(mask, indices.shape)
        assert torch.all((indices[valid] >= 0) & (indices[valid] < ptr.tensor.numel()))
        ptr.tensor.reshape(-1)[indices[valid]] = value[valid].to(ptr.tensor.dtype)
    for name in ("int64", "int32", "float32", "arange", "full", "zeros", "where", "exp", "exp2", "log", "maximum", "minimum"):
        setattr(tl, name, getattr(torch, name))
    tl.load, tl.store = load, store
    tl.cdiv = lambda a, b: (a + b - 1) // b
    tl.max = lambda x, axis: x.max(dim=axis).values
    tl.sum = lambda x, axis: x.sum(dim=axis)
    tl.trans = lambda x: x.T
    tl.dot = lambda a, b, acc=0: a.float() @ b.float() + acc
    tl.cumsum = lambda x, axis: x.cumsum(dim=axis)
    tl.minimum = lambda a, b: torch.minimum(torch.as_tensor(a), torch.as_tensor(b))
    tl.maximum = lambda a, b: torch.maximum(torch.as_tensor(a), torch.as_tensor(b))
    tl.static_range = range


def _run_cpu_mla_stage1(kernel, tl, q, qr, kv, table, length, sparse, splits=4):
    heads, page_size = q.shape[1], kv.shape[1]
    mid = torch.empty(1, splits, heads, 512)
    lses = torch.empty(1, splits, heads)
    seq = torch.tensor([length], dtype=torch.int32)
    reads = []
    for split in range(splits):
        tl.program_id = lambda axis, s=split: torch.tensor(0 if axis == 0 else s)
        if sparse:
            phys = (table.long().view(-1, 1) * page_size + torch.arange(page_size)).reshape(1, -1).int()
            kernel._mla_h8_sparse_decode_stage1(
                _CpuPointer(q), _CpuPointer(qr), _CpuPointer(kv), _CpuPointer(phys, reads=reads),
                _CpuPointer(seq), _CpuPointer(mid), _CpuPointer(lses), 0.25,
                *q.stride()[:2], *qr.stride()[:2], 576, phys.stride(0),
                *mid.stride()[:3], *lses.stride()[:2],
                H=heads, D_NOPE=512, D_ROPE=64, NUM_SPLITS=splits, BLOCK_N=32,
            )
        else:
            kernel._mla_h8_decode_stage1(
                _CpuPointer(q), _CpuPointer(qr), _CpuPointer(kv), _CpuPointer(table, reads=reads),
                _CpuPointer(seq), _CpuPointer(mid), _CpuPointer(lses), 0.25,
                *q.stride(), *qr.stride(), *kv.stride(), *table.stride(), *mid.stride(), *lses.stride(),
                H=heads, D_NOPE=512, D_ROPE=64, PAGE_SIZE=page_size, NUM_SPLITS=splits, BLOCK_N=32,
            )
    output, lse = torch.empty(1, 1, heads, 512, dtype=q.dtype), torch.empty(1, heads, 1)
    for head in range(heads):
        tl.program_id = lambda axis, h=head: torch.tensor(0 if axis == 0 else h)
        kernel._mla_h8_decode_stage2(
            _CpuPointer(mid), _CpuPointer(lses), _CpuPointer(output), _CpuPointer(lse),
            *mid.stride(), *lses.stride(), *output.stride(), *lse.stride()[:2],
            H=heads, D_NOPE=512, NUM_SPLITS=splits,
        )
    return output, lse, reads


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("page_size,length", [(64, 0), (64, 1), (64, 33), (64, 64), (64, 65), (64, 193), (16, 65), (48, 97), (96, 127)])
@torch.no_grad()
def test_mla_exp2_natural_lse_page_indexing_and_sink_cpu(sparse, page_size, length, cpu_triton_loader):
    kernel, tl = cpu_triton_loader("mla_h8_decode")
    _install_cpu_tl(tl)
    dots = []
    def dot(a, b, acc=None):
        assert a.dtype == b.dtype == torch.bfloat16
        assert acc is None or acc.dtype == torch.float32
        dots.append((tuple(a.shape), tuple(b.shape), acc is not None))
        return a.float() @ b.float() + (0 if acc is None else acc)
    tl.dot = dot
    torch.manual_seed(34)
    heads = 4
    pages = max(1, (length + page_size - 1) // page_size)
    table = torch.randperm(pages).reshape(1, -1).int()
    kv = (torch.randn(pages, page_size, 576) / 32).to(torch.bfloat16)
    q, qr = torch.randn(1, heads, 512).to(torch.bfloat16), torch.randn(1, heads, 64).to(torch.bfloat16)
    out, lse, reads = _run_cpu_mla_stage1(kernel, tl, q, qr, kv, table, length, sparse)
    block_dots = [((16, 128), (128, 32), False)]
    block_dots += [((16, 128), (128, 32), True)] * 3
    block_dots += [((16, 64), (64, 32), True)]
    block_dots += [((16, 32), (32, 128), True)] * 4
    assert dots == block_dots * ((length + 31) // 32)
    if not length:
        assert torch.count_nonzero(out) == 0 and torch.isneginf(lse).all() and reads == []
        expected, expected_lse = torch.zeros_like(out), torch.full_like(lse, -torch.inf)
    else:
        keys = kv[table[0].long()].reshape(-1, 576)[:length].float()
        scores = (q[0].float() @ keys[:, :512].T + qr[0].float() @ keys[:, 512:].T) * 0.25
        expected = (scores.softmax(-1) @ keys[:, :512]).reshape_as(out).to(q.dtype)
        expected_lse = scores.logsumexp(-1).reshape_as(lse)
        torch.testing.assert_close(out.float(), expected.float(), rtol=0, atol=1e-3)
        torch.testing.assert_close(lse, expected_lse, rtol=0, atol=1e-5)
        if not sparse and page_size % 32 == 0:
            assert len(reads) == (length + 31) // 32 and all(indices.numel() == 1 for indices in reads)
            assert torch.equal(torch.cat(reads), torch.arange(0, length, 32) // page_size)
        elif not sparse:
            assert torch.equal(torch.cat(reads), torch.arange(length) // page_size)
    config = _small_config(kv_lora_rank=512)
    attn = HyV4MLA(config, layer_idx=0).to(torch.bfloat16)
    attn.learnable_sink_param.data = torch.tensor([-4.0, 0.0, 3.0, 9.0])
    hidden = torch.randn(1, config.hidden_size, dtype=torch.bfloat16)
    actual = finish_absorbed_with_sink(attn, out, lse, hidden)
    reference = finish_absorbed_with_sink(attn, expected, expected_lse, hidden)
    torch.testing.assert_close(actual.float(), reference.float(), rtol=0, atol=1e-3)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("reordered", [False, True])
def test_aligned_page_table_slice_cpu(dtype, reordered, monkeypatch):
    from batchgen.models.wrappers import AttnWrapperBase
    table = torch.arange(12, dtype=dtype).reshape(3, 4)
    ptm = SimpleNamespace(slot_to_seq_id=[10, 20, 30], seq_id_to_slot={10: 0, 20: 1, 30: 2})
    manager = SimpleNamespace(_gpu_page_table_manager=ptm, get_layer_kv_with_page_table=lambda layer: (None, None, table))
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", lambda: SimpleNamespace(gpu_paged_kv_manager=manager))
    owner = HyV4DecodeStepGraph.__new__(HyV4DecodeStepGraph)
    ids = [30, 10] if reordered else [10, 20, 30]
    result = owner._aligned_page_table_slice(manager, ids, 2)
    expected = table[[2, 0], :2] if reordered else table[:, :2]
    assert result.dtype == torch.int32 and torch.equal(result, expected.int())
    if dtype == torch.int32 and not reordered:
        assert result.untyped_storage()._cdata == table.untyped_storage()._cdata


@pytest.mark.parametrize("case", ["small", "boundary", "hopper", "blackwell", "pre_hopper", "w13", "w2", "n", "k", "h", "descriptor"])
def test_dual_tile_dispatch_cpu(case, cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    m = 1 if case == "small" else 256 if case == "boundary" else 257
    e, n, k, h = 8, 64 if case == "n" else 128, 65 if case == "k" else 64, 129 if case == "h" else 128
    x = torch.empty(m, k, dtype=torch.bfloat16)
    w13 = torch.empty(e, 2 * n, k, dtype=x.dtype)
    w2 = torch.empty(e, h, n, dtype=x.dtype)
    if case == "w13":
        w13 = torch.empty(e, 2 * n, 2 * k, dtype=x.dtype)[:, :, ::2]
    if case == "w2":
        w2 = torch.empty(e, h, 2 * n, dtype=x.dtype)[:, :, ::2]
    weights, ids = torch.ones(m, 8), torch.zeros(m, 8, dtype=torch.int32)
    out = torch.empty(m, h, dtype=x.dtype)
    calls = []
    def capability(device):
        assert case not in ("small", "boundary"), "Small M must skip capability queries"
        return (8, 0) if case == "pre_hopper" else (10, 0) if case == "blackwell" else (9, 0)
    def descriptor():
        assert case not in ("small", "boundary", "pre_hopper")
        return None if case == "descriptor" else object
    def dual(*args, **kw):
        calls.append("dual")
        assert kw == {"swiglu_limit": None, "out": out, "shared_args": None}
        out.fill_(3)
        return out
    def stage(grid, args, kw):
        assert kw["BLOCK_M"] == 16 and kw["GROUP_M"] == 32
        calls.append("single")
    def weighted(grid, args, kw):
        assert args[3] is out
        out.fill_(5)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=8))
    monkeypatch.setattr(kernel, "_get_tensor_descriptor_cls", descriptor)
    monkeypatch.setattr(kernel, "_fused_moe_bf16_dual_tile_tma", dual)
    monkeypatch.setattr(kernel, "_align_compact_kernel", _KernelLaunch(lambda *args: None))
    for name in ("_persistent_moe_stage1_swiglu_kernel", "_persistent_moe_stage2_kernel"):
        monkeypatch.setattr(kernel, name, _KernelLaunch(stage))
    monkeypatch.setattr(kernel, "_compact_weighted_sum_kernel", _KernelLaunch(weighted))
    result = kernel._fused_moe_bf16_persistent(x, w13, w2, weights, ids, swiglu_limit=None, out=out)
    is_dual = case in ("hopper", "blackwell")
    assert calls == (["dual"] if is_dual else ["single", "single"])
    assert result is out and torch.all(out == (3 if is_dual else 5))


@pytest.mark.parametrize("available", [False, True])
def test_tensor_descriptor_lazy_cached_cpu(available, cpu_triton_loader, monkeypatch, caplog):
    import builtins
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    original_import = builtins.__import__
    imports = []
    descriptor = object()
    def importing(name, *args, **kwargs):
        if name == "triton.tools.tensor_descriptor":
            imports.append(name)
            if available:
                return SimpleNamespace(TensorDescriptor=descriptor)
            raise ImportError("TensorDescriptor unavailable")
        return original_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", importing)
    expected = descriptor if available else None
    assert kernel._get_tensor_descriptor_cls() is expected
    assert kernel._get_tensor_descriptor_cls() is expected
    assert len(imports) == 1
    assert available or "TensorDescriptor unavailable" in caplog.text


def _install_dual_moe_cpu(kernel, tl, monkeypatch):
    """Execute production JIT bodies and trace the stream fork/join on CPU."""
    _install_cpu_tl(tl)
    trace, launches, descriptors, recorded = [], [], [], []
    class Stream:
        def __init__(self, name):
            self.name = name
        def wait_event(self, event):
            trace.append((self.name, "wait", event.name))
    main, aux = Stream("main"), Stream("aux")
    active = [main]
    events = []
    class Event:
        def __init__(self):
            self.name = "align" if not events else "cold"
            events.append(self)
        def record(self, stream):
            assert active[0] is stream
            trace.append((stream.name, "record", self.name))
    @contextmanager
    def stream_context(stream):
        previous, active[0] = active[0], stream
        try:
            yield
        finally:
            active[0] = previous
    def stream_factory(device):
        trace.append(("allocate_stream", device))
        return aux
    class Descriptor:
        def __init__(self, tensor, block):
            self.tensor, self.block = tensor, block
        @classmethod
        def from_tensor(cls, tensor, block):
            descriptors.append((tuple(tensor.shape), block))
            return cls(tensor, block)
        def load(self, offsets):
            row, col = map(int, offsets)
            nr, nc = self.block
            assert row >= 0 and col >= 0
            assert row + nr <= self.tensor.shape[0] and col + nc <= self.tensor.shape[1]
            return self.tensor[row:row + nr, col:col + nc]
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: active[0])
    monkeypatch.setattr(torch.cuda, "stream", stream_context)
    monkeypatch.setattr(torch.cuda, "Stream", stream_factory)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: SimpleNamespace(multi_processor_count=4))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: recorded.append((tensor, stream)))
    monkeypatch.setattr(kernel, "_get_tensor_descriptor_cls", lambda: Descriptor)
    names = ("_align_dual_tile_kernel", "_tma_moe_stage1_swiglu_dual", "_hot64_moe_stage1_tma",
             "_hot64_swiglu_kernel", "_tma_moe_stage2_dual", "_compact_weighted_sum_kernel")
    for name in names:
        body = getattr(kernel, name)
        def launch(grid, args, kw, name=name, body=body):
            trace.append((active[0].name, name, kw.get("BLOCK_M")))
            launches.append((name, grid, args, kw))
            options = {key: (_CpuPointer(value) if isinstance(value, torch.Tensor) else value)
                       for key, value in kw.items() if key not in ("num_warps", "num_stages")}
            pointers = tuple(_CpuPointer(arg) if isinstance(arg, torch.Tensor) else arg for arg in args)
            for pid0 in range(grid[0]):
                for pid1 in range(grid[1] if len(grid) > 1 else 1):
                    tl.program_id = lambda axis, p0=pid0, p1=pid1: torch.tensor(p0 if axis == 0 else p1)
                    body(*pointers, **options)
        monkeypatch.setattr(kernel, name, _KernelLaunch(launch))
    return SimpleNamespace(trace=trace, launches=launches, descriptors=descriptors, recorded=recorded,
                           main=main, aux=aux, events=events)


@pytest.mark.parametrize("routing", ["mixed", "cold", "hot", "empty"])
@pytest.mark.parametrize("limit", [None, 1.0])
@torch.no_grad()
def test_dual_tile_math_streams_and_out_cpu(routing, limit, cpu_triton_loader, monkeypatch):
    kernel, tl = cpu_triton_loader("fused_moe_bf16")
    state = _install_dual_moe_cpu(kernel, tl, monkeypatch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    torch.manual_seed(93)
    m, e, n, k, h, top_k = 128, 8, 128, 128, 128, 2
    numel = m * top_k
    x = torch.randn(m, k, dtype=torch.bfloat16)
    w13 = torch.randn(e, 2 * n, k, dtype=x.dtype) * 0.2
    w2 = torch.randn(e, h, n, dtype=x.dtype) * 0.05
    counts = {"mixed": [33, 32, 0, 17, 1, 0, 65, 0], "cold": [32] * e,
              "hot": [64, 64, 0, 0, 0, 0, 64, 64], "empty": [0] * e}[routing]
    flat = torch.cat([torch.full((count,), expert, dtype=torch.int32) for expert, count in enumerate(counts)])
    invalid = torch.tensor([-1, e + 2], dtype=torch.int32).repeat(numel)
    flat = torch.cat((flat, invalid[:numel - flat.numel()]))
    ids = flat[torch.randperm(numel)].reshape(m, top_k)
    weights = torch.rand(m, top_k).masked_fill((ids < 0) | (ids >= e), 0)
    storage = torch.full((m + 1, h), -19.0, dtype=x.dtype)
    out = storage[:m]
    monkeypatch.setattr(kernel, "_DUAL_TILE_MIN_TOKENS", 33)
    result = kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=limit, out=out)
    assert result is out
    reference = _moe_reference(x, w13, w2, weights, ids, limit)
    torch.testing.assert_close(result.float(), reference.float(), rtol=2e-2, atol=2e-2)
    assert torch.all(storage[m] == -19)
    align = state.launches[0]
    _, grid, args, kw = align
    assert grid == (1,) and (kw["BLOCK_T"], kw["num_warps"]) == (256, 4)
    _, s64, s16, e64, e16, n64, n16, dst, _ = args
    assert s16.numel() == e * 32 and e16.numel() == e * 2
    assert s64.numel() == numel + e * 64 and e64.numel() == s64.numel() // 64
    expected64 = sum((c + 63) // 64 * 64 for c in counts if c >= 33)
    expected16 = sum((c + 15) // 16 * 16 for c in counts if 0 < c < 33)
    assert (n64.item(), n16.item()) == (expected64, expected16)
    flat = ids.reshape(-1)
    assert torch.all(dst[(flat < 0) | (flat >= e)] == -1)
    for hot, sorted_ids, exp_ids, total, block in ((True, s64, e64, expected64, 64), (False, s16, e16, expected16, 16)):
        offset = 0
        for expert, count in enumerate(counts):
            if not count or (count >= 33) != hot:
                continue
            slots = torch.where(flat == expert)[0].int()
            padded = (count + block - 1) // block * block
            assert torch.equal(sorted_ids[offset:offset + count], slots)
            assert torch.all(sorted_ids[offset + count:offset + padded] == numel)
            assert torch.all(exp_ids[offset // block:(offset + padded) // block] == expert)
            assert torch.equal(dst[slots.long()], torch.arange(offset, offset + count) + (0 if hot else expected64))
            offset += padded
        assert offset == total
    assert state.descriptors == [((e * 2 * n, k), [64, 64]), ((e * h, n), [64, 64]),
                                 ((e * 2 * n, k), [64, 64]), ((e * h, n), [128, 64])]
    assert state.trace[:11] == [
        ("allocate_stream", 2), ("main", "_align_dual_tile_kernel", None), ("main", "record", "align"),
        ("aux", "wait", "align"), ("aux", "_tma_moe_stage1_swiglu_dual", 16),
        ("aux", "_tma_moe_stage2_dual", 16), ("aux", "record", "cold"),
        ("main", "_hot64_moe_stage1_tma", 64), ("main", "_hot64_swiglu_kernel", None),
        ("main", "_tma_moe_stage2_dual", 64), ("main", "wait", "cold"),
    ]
    assert state.trace[11] == ("main", "_compact_weighted_sum_kernel", None)
    for name, grid, args, kw in state.launches[1:-1]:
        assert grid == (kw["NUM_CTAS"],) and kw["num_warps"] == 4
        if name == "_hot64_swiglu_kernel":
            assert kw["BLOCK_N"] == 1024 and kw["NUM_CTAS"] == 8
        else:
            cold = kw["BLOCK_M"] == 16
            assert kw["GROUP_M"] == 8 and kw["BLOCK_K"] == 64
            assert kw["num_stages"] == (5 if name == "_tma_moe_stage1_swiglu_dual" else 4)
            assert kw["NUM_CTAS"] == 8
            assert kw["BLOCK_N"] == (128 if cold and name == "_tma_moe_stage2_dual" else 64)
        if "CLAMP_SWIGLU" in kw:
            assert kw["CLAMP_SWIGLU"] == (limit is not None)
        if "USE_BASE_OFFSET" in kw:
            assert kw["USE_BASE_OFFSET"] == (kw["BLOCK_M"] == 16)
    # ms.wait_event(ev_cold) already joins aux_stream before scratch frees;
    # record_stream(aux_stream) must NOT be called (breaks graph-pool reuse).
    assert not state.recorded
    # Repeated invocation reuses events/stream and recomputes counts after routing changes.
    ids.fill_(-1)
    result = kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=limit)
    assert torch.count_nonzero(result) == 0
    assert len(state.events) == 2 and state.trace.count(("allocate_stream", 2)) == 1


@pytest.mark.parametrize("sparse", [False, True])
def test_mla_pipeline_stages_cpu(sparse, cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("mla_h8_decode")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    calls = []
    def stage1(grid, args, kw):
        expected_stages = 2 if sparse else 3
        assert kw["num_stages"] == expected_stages and kw["BLOCK_N"] == 32
        calls.append("stage1")
    name = "_mla_h8_sparse_decode_stage1" if sparse else "_mla_h8_decode_stage1"
    monkeypatch.setattr(kernel, name, _KernelLaunch(stage1))
    monkeypatch.setattr(kernel, "_mla_h8_decode_stage2", _KernelLaunch(lambda *args: calls.append("stage2")))
    q, qr = torch.empty(1, 8, 512, dtype=torch.bfloat16), torch.empty(1, 8, 64, dtype=torch.bfloat16)
    kv = torch.empty(2, 64, 576, dtype=torch.bfloat16)
    table, lengths = torch.zeros(1, 2, dtype=torch.int32), torch.tensor([1], dtype=torch.int32)
    entry = kernel.triton_mla_h8_sparse_decode if sparse else kernel.triton_mla_h8_decode
    out, lse = entry(q, qr, kv, table, lengths, 0.25, num_splits=4)
    assert out.shape == (1, 1, 8, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (1, 8, 1) and lse.dtype == torch.float32
    assert calls == ["stage1", "stage2"]


@pytest.mark.parametrize("e,numel", [(1, 33), (3, 513), (8, 8192)])
def test_dual_tile_alignment_multichunk_cpu(e, numel, cpu_triton_loader):
    kernel, tl = cpu_triton_loader("fused_moe_bf16")
    _install_cpu_tl(tl)
    torch.manual_seed(18)
    ids = torch.full((numel,), -1, dtype=torch.int32)
    ids[:33] = 0
    if e > 1:
        ids[33:65] = e - 1
        ids[65:82] = 1
    ids = ids[torch.randperm(numel)]
    s64 = torch.full((numel + e * 64,), -77, dtype=torch.int32)
    s16 = torch.full((e * 32,), -77, dtype=torch.int32)
    e64, e16 = torch.full((s64.numel() // 64,), -77, dtype=torch.int32), torch.full((e * 2,), -77, dtype=torch.int32)
    n64, n16 = torch.empty(1, dtype=torch.int32), torch.empty(1, dtype=torch.int32)
    dst = torch.full((numel,), -77, dtype=torch.int32)
    kernel._align_dual_tile_kernel(
        *map(_CpuPointer, (ids, s64, s16, e64, e16, n64, n16, dst)), numel,
        E=e, HOT_THRESH=33, BLOCK_E=max(2, 1 << (e - 1).bit_length()), BLOCK_T=512 if numel > 256 else 256,
    )
    assert n64.item() == 64 and n16.item() == (0 if e == 1 else 64)
    assert torch.all(s64[n64.item():] == -77) and torch.all(s16[n16.item():] == -77)
    assert torch.all(e64[n64.item() // 64:] == -77) and torch.all(e16[n16.item() // 16:] == -77)
    assert torch.equal(s64[:33], torch.where(ids == 0)[0].int()) and torch.all(s64[33:64] == numel)
    combined = torch.cat((s64[:n64.item()], s16[:n16.item()]))
    valid_slots = torch.where(ids >= 0)[0]
    assert torch.equal(combined[dst[valid_slots].long()], valid_slots.int())
    assert torch.all(dst[ids < 0] == -1)


def test_dual_tile_resources_cached_per_device_cpu(cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("fused_moe_bf16")
    allocated = []
    def stream(device):
        allocated.append(device)
        return object()
    monkeypatch.setattr(torch.cuda, "Stream", stream)
    monkeypatch.setattr(torch.cuda, "Event", object)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    first = kernel._get_moe_aux_resources(torch.device("cuda"))
    assert kernel._get_moe_aux_resources(torch.device("cuda", 2)) is first
    second = kernel._get_moe_aux_resources(torch.device("cuda", 3))
    assert all(a is not b for a, b in zip(first, second))
    assert allocated == [2, 3] and set(kernel._MOE_AUX_RESOURCES) == {2, 3}


@pytest.mark.parametrize("peer_fail_phase", ["ar_alloc", "ar_probe", "h2d_alloc", "h2d_probe"])
def test_symmetric_init_tp_group_consensus(peer_fail_phase, monkeypatch, caplog):
    """When any peer TP rank fails symm_mem alloc/probe, healthy ranks disable symm_mem too."""
    symm = types.ModuleType("torch.distributed._symmetric_memory")
    group = SimpleNamespace(group_name="tp8")
    cpu_empty, cpu_ones, cpu_tensor = torch.empty, torch.ones, torch.tensor
    rendezvous_calls = []
    reduce_step = {"n": 0}
    # Steps 1-2 are the coordinated PyNccl NCCLLibrary + availability consensus on tp_group.
    fail_on_step = {"ar_alloc": 3, "ar_probe": 4, "h2d_alloc": 5, "h2d_probe": 6}[peer_fail_phase]

    def fake_all_reduce(flag, *, op=None, group=None):
        reduce_step["n"] += 1
        assert op == torch.distributed.ReduceOp.MIN
        if reduce_step["n"] == fail_on_step:
            flag.zero_()

    symm.empty = lambda shape, *, dtype, device: cpu_empty(shape, dtype=dtype)
    symm.rendezvous = lambda buf, pg: (rendezvous_calls.append(buf.shape), object())[1]
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", symm)
    monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    import batchgen.distributed.device_communicators.pynccl as pynccl_mod
    monkeypatch.setattr(
        pynccl_mod, "NCCLLibrary", lambda *a, **kw: SimpleNamespace(ncclGetUniqueId=lambda: b"")
    )
    monkeypatch.setattr(pynccl_mod, "PyNcclCommunicator", lambda *a, **kw: SimpleNamespace(available=True))
    monkeypatch.setattr(torch, "empty", lambda shape, **kw: cpu_empty(shape, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "ones", lambda shape, **kw: cpu_ones(shape, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch, "tensor", lambda data, **kw: cpu_tensor(data, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", lambda *args: None, raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_gather_out", lambda inp, name, out: out.copy_(inp.expand_as(out)), raising=False)
    monkeypatch.setattr(torch.ops.symm_mem, "reduce_scatter_out", lambda inp, name, split, out: out.copy_(inp.view(8, 32).sum(0)), raising=False)

    with caplog.at_level(logging.WARNING):
        owner = HyV4DecodeStepGraph(
            torch.nn.Module(), _small_config(), device=torch.device("cuda"),
            rank=0, world_size=32, tp_size=8, tp_rank=0, tp_group=group,
            max_context_length=32, shared_expert_weights={}, buckets=[8, 16],
        )
    if peer_fail_phase == "ar_alloc":
        assert rendezvous_calls == []
        assert owner._symm_ar_buf is None and not owner._symm_h2d_ready
        assert "peer TP rank failed allocation" in caplog.text
    elif peer_fail_phase == "ar_probe":
        assert len(rendezvous_calls) == 1
        assert owner._symm_ar_buf is None and not owner._symm_h2d_ready
        assert "peer TP rank failed probe" in caplog.text
    elif peer_fail_phase == "h2d_alloc":
        assert len(rendezvous_calls) == 1
        assert owner._symm_ar_buf is not None and not owner._symm_h2d_ready
        assert "peer TP rank failed allocation" in caplog.text
    else:
        assert len(rendezvous_calls) == 3
        assert owner._symm_ar_buf is not None and not owner._symm_h2d_ready
        assert owner._symm_ag_buf is None and owner._symm_rs_buf is None
        assert "peer TP rank failed probe" in caplog.text
    owner.release()


def test_sparse_mla_input_validation_cpu(cpu_triton_loader, monkeypatch):
    kernel, _ = cpu_triton_loader("mla_h8_decode")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    q = torch.empty(2, 8, 512, dtype=torch.bfloat16)
    qr = torch.empty(2, 8, 64, dtype=torch.bfloat16)
    kv = torch.empty(4, 64, 576, dtype=torch.bfloat16)
    phys = torch.zeros(2, 32, dtype=torch.int32)
    vlens = torch.tensor([16, 16], dtype=torch.int32)
    with pytest.raises(ValueError, match="Incompatible sparse MLA"):
        kernel.triton_mla_h8_sparse_decode(q, qr[:1], kv, phys, vlens, 0.25)
    with pytest.raises(ValueError, match="BF16"):
        kernel.triton_mla_h8_sparse_decode(q.float(), qr, kv, phys, vlens, 0.25)
    with pytest.raises(ValueError, match="power of two"):
        kernel.triton_mla_h8_sparse_decode(q, qr, kv, phys, vlens, 0.25, num_splits=3)
    with pytest.raises(ValueError, match="Incompatible sparse MLA"):
        kernel.triton_mla_h8_sparse_decode(q, qr, kv, phys, vlens[:1], 0.25)


@CUDA
@pytest.mark.parametrize("routing", ["mixed", "hot", "cold", "empty"])
@torch.no_grad()
def test_dual_tile_moe_cuda(routing):
    import importlib

    kernel = importlib.import_module("batchgen_kernels.triton.fused_moe_bf16")
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Hopper TMA dual-tile requires SM90+")
    torch.manual_seed(101)
    m, e, k, n, h, top_k = 384, 8, 128, 128, 128, 8
    numel = m * top_k
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w13 = torch.randn(e, 2 * n, k, device="cuda", dtype=torch.bfloat16) * 0.2
    w2 = torch.randn(e, h, n, device="cuda", dtype=torch.bfloat16) * 0.05
    counts = {
        "mixed": [180, 120, 33, 32, 17, 1, 0, 0],
        "hot": [256, 256, 128, 64, 0, 0, 0, 0],
        "cold": [32, 31, 16, 15, 8, 4, 2, 1],
        "empty": [0] * e,
    }[routing]
    flat = torch.cat([torch.full((c,), idx, dtype=torch.int32) for idx, c in enumerate(counts)])
    pad = torch.full((numel - flat.numel(),), -1, dtype=torch.int32)
    ids = torch.cat((flat, pad))[torch.randperm(numel)].reshape(m, top_k).cuda()
    weights = (torch.rand(m, top_k, device="cuda") / top_k).masked_fill((ids < 0) | (ids >= e), 0)

    graph, out = _capture(lambda: kernel.fused_moe_bf16(x, w13, w2, weights, ids, swiglu_limit=None))
    ref = _moe_reference(x, w13, w2, weights, ids, None)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
    ids.fill_(-1)
    weights.zero_()
    graph.replay()
    assert torch.count_nonzero(out) == 0
