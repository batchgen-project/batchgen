"""Wave 1 HY4 numerical, collective-layout and CUDA replay regressions."""

import sys
import types
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Barrier
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
from batchgen.models.hy.hy_v4.fused_ops import fused_ihc_pre_rmsnorm
from batchgen.models.hy.hy_v4.model import HyV4HCPre, HyV4MLA, HyV4RMSNorm
from batchgen.models.hy.hy_v4.serving_attn import (
    bind_packed_qkv_gate_weight,
    finish_absorbed_with_sink,
    project_mla_2d,
    project_mla_2d_with_gate,
)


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
        owner._dp_comm = _RankComm(dp_groups[t], d)
        owner._tp_comm = _RankComm(tp_groups[d], t)
        gathered = owner._h2d_gather(x[d, t * local:(t + 1) * local].contiguous())
        all_valid = owner._h2d_gather(valid[d, t * local:(t + 1) * local].to(torch.int32))
        expected_tokens = x.view(dp, tp, local, hidden).transpose(0, 1).reshape(-1, hidden)
        expected_mask = valid.view(dp, tp, local).transpose(0, 1).reshape(-1).int()
        assert torch.equal(gathered, expected_tokens)
        assert torch.equal(all_valid, expected_mask)
        shared = x[d] @ shared_weights[t]
        out = owner._h2d_reduce(routed(gathered, all_valid, rank), shared)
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
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.ops.symm_mem, "multimem_all_reduce_", reduce, raising=False)
    owner = HyV4DecodeStepGraph(
        torch.nn.Module(), _small_config(), device=torch.device("cuda"),
        rank=0, world_size=32, tp_size=8, tp_rank=0, tp_group=group,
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
