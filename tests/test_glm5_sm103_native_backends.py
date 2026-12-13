"""CPU execution of architecture contracts; no CUDA kernel runs in this suite."""
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from tests.triton_cpu_stub import install_triton_cpu_stub
install_triton_cpu_stub()
from batchgen_kernels.attention.dsa import indexer_projection as projection
from batchgen.models.glm.glm5 import moe_backend
from batchgen.ops.moe import grouped_fp8_deepgemm_moe as grouped


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("CPU audit must not initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", fail)


@pytest.mark.parametrize("rows,query", [(1,False), (4,False), (7,True), (67,True)])
def test_blackwell_indexer_eager_and_static_projection_use_native_checkpoint_bytes(monkeypatch, rows, query):
    calls = []
    def gemm(lhs, rhs, out, **kwargs):
        calls.append((lhs, rhs, kwargs))
        out.copy_(lhs[0].float() @ rhs[0].float().t())
    monkeypatch.setitem(sys.modules, "deep_gemm", NS(fp8_gemm_nt=gemm))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10,3))
    backend = projection.build_backend("cuda:0")
    w = torch.full((128,128), 0.25).to(torch.float8_e4m3fn)
    scales = torch.ones(1,1)
    weights = backend.weights(w, scales, query=query)
    assert weights.w_fp8.data_ptr() == w.data_ptr()
    assert weights.w_scale.data_ptr() == scales.data_ptr()
    class Quant:
        def __getitem__(self, grid):
            def run(hidden, scales, data, valid, *args, **kwargs):
                data.copy_(hidden.to(data.dtype))
                scales.fill_(1)
                if kwargs['HAS_VALID_TOKENS']:
                    mask = torch.arange(hidden.shape[0]) >= valid
                    data.copy_(data.float().masked_fill(mask[:,None],0).to(data.dtype))
            return run
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.fp8_quantize",
                        NS(_per_token_blocked_quantize_1d_kernel=Quant()))
    x = torch.full((rows,128), 0.5, dtype=torch.bfloat16)
    eager = projection.project(x, weights, backend)
    torch.testing.assert_close(eager, (x.float() @ w.float().t()).bfloat16())
    scratch = projection.make_fp8_activation_scratch(rows,128,backend,device="cpu")
    assert scratch[2] is None  # No Hopper TMA descriptor.
    assert scratch[1].stride() == (1,(rows+3)//4*4)
    out = torch.empty_like(eager)
    projection.project_out(x,weights,backend,*scratch,out,torch.tensor([rows-1],dtype=torch.int32))
    torch.testing.assert_close(out[:-1], eager[:-1])
    assert torch.count_nonzero(out[-1]) == 0
    assert all(not kw.get("disable_ue8m0_cast", False) for _,_,kw in calls)
    assert weights.release() > 0
    assert weights.release() == 0 and (weights.N,weights.K) == (128,128)
    with pytest.raises(RuntimeError,match="released"):
        projection.project(x,weights,backend)


def test_indexer_missing_native_backend_fails_before_weight_loading(monkeypatch):
    monkeypatch.setitem(sys.modules, "deep_gemm", NS())
    monkeypatch.setattr(torch.cuda,"get_device_capability",lambda *a: (10,3))
    with pytest.raises(RuntimeError,match="requires deep_gemm"):
        projection.build_backend("cuda:0")


def test_hopper_indexer_still_loads_wgmma(monkeypatch):
    marker = object()
    monkeypatch.setitem(sys.modules,"batchgen_kernels.attention.dsa.fused_indexer_kv_proj_cuda",
                        NS(build_module=lambda: marker))
    monkeypatch.setattr(torch.cuda,"get_device_capability",lambda *a: (9,0))
    assert projection.build_backend("cuda:0").module is marker


@pytest.mark.parametrize("fused", [False,True])
def test_blackwell_grouped_moe_handles_empty_skewed_and_padding_rows(monkeypatch,fused):
    counts = torch.tensor([0,193,1,11],dtype=torch.int32)
    cu = torch.tensor([0,0,256,384,512],dtype=torch.int32)
    rows, dim, experts = 1024,128,4
    calls=[]
    def native(lhs,rhs,out,layout):
        calls.append(layout.clone())
        weight=rhs[0].float().index_select(0,layout.clamp(min=0).long())
        answer=torch.bmm(weight,lhs[0].float().unsqueeze(-1)).squeeze(-1)
        out.copy_(answer.masked_fill((layout<0)[:,None],0))
    monkeypatch.setattr(grouped,"_deepgemm",(native,128))
    def quant(x,counts,cu,out,scale,*,row_align):
        assert row_align==128
        out.view(torch.float8_e4m3fn).copy_(x.to(torch.float8_e4m3fn))
        scale.fill_(1)
    monkeypatch.setattr(moe_backend,"act_quant_ragged",quant)
    x=torch.full((rows,dim),0.125,dtype=torch.bfloat16)
    buf=NS(dispatched_x=x, intermediate=torch.empty_like(x), expert_out=torch.empty_like(x),
           x_fp8=torch.empty((rows,dim),dtype=torch.uint8),x_scale=torch.ones(1,rows),
           inter_fp8=torch.empty((rows,dim),dtype=torch.uint8),inter_scale=torch.ones(1,rows))
    w=torch.stack([torch.eye(dim)*(i+1)/4 for i in range(experts)]).to(torch.float8_e4m3fn)
    scale=torch.ones(experts,1,1)
    moe=NS(fp8_gate_up_fused=fused,fp8_gate_w3d=w,fp8_up_w3d=w,
           fp8_gate_ws3d=scale,fp8_up_ws3d=scale,fp8_down_w3d=w,fp8_down_ws3d=scale,
           fp8_gate_up_w3d=torch.cat([w.float(),w.float()],1).to(w.dtype),
           fp8_gate_up_ws3d=torch.ones(experts,2,1))
    # All data-dependent work must remain on the device, including layout.
    with monkeypatch.context() as guard:
        def forbidden(*a,**kw): raise AssertionError("host extraction")
        for name in ('item','tolist','cpu','numpy','__bool__','__int__'):
            guard.setattr(torch.Tensor,name,forbidden)
        moe_backend.native_grouped_decode(moe,buf,counts,cu)
    layout=calls[0]
    assert len(calls)==(2 if fused else 3)
    assert all(torch.equal(layout,c) for c in calls)
    for expert,start,count in zip(range(experts),cu[:-1].tolist(),counts.tolist()):
        if count:
            h=(x[start:start+count].float() @ w[expert].float().t()).bfloat16()
            intermediate=(torch.nn.functional.silu(h)*h).to(torch.float8_e4m3fn).float()
            expected=(intermediate @ w[expert].float().t()).bfloat16()
            torch.testing.assert_close(buf.expert_out[start:start+count],expected)
    assert torch.all(layout[512:]==-1)


def test_grouped_layout_has_no_data_dependent_index_shape(monkeypatch):
    original=torch.Tensor.__getitem__
    def fixed(self,key):
        assert not isinstance(key,torch.Tensor) or key.dtype!=torch.bool
        return original(self,key)
    monkeypatch.setattr(torch.Tensor,"__getitem__",fixed)
    counts=torch.tensor([0,2,1],dtype=torch.int32)
    cu=torch.tensor([0,0,128,256],dtype=torch.int32)
    layout=grouped.build_grouped_layout(counts,cu,384,128,validate=False)
    assert layout[:3].tolist()==[1,1,-1] and layout[128]==2


def test_blackwell_router_selects_fp32_native_path_without_probing_wgmma(monkeypatch):
    from batchgen.ops.moe.routing import cuda_routing as routing
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *a: (10,3))
    monkeypatch.setattr(routing,'_get_ext',lambda: object())
    def forbidden(): raise AssertionError('must not load a Hopper extension')
    monkeypatch.setattr(routing,'_get_fused_gate_ext',forbidden)
    weight=torch.randn(8,128).bfloat16()
    context=routing.FusedGateContext(weight,None,topk=4)
    hidden=torch.randn(7,128).bfloat16()
    out=torch.empty(7,8,dtype=torch.float32)
    assert context.router_forward(hidden,logits=out) is out
    torch.testing.assert_close(out,torch.nn.functional.linear(hidden.float(),weight.float()))


def test_hopper_missing_router_kernel_fails_at_initialization(monkeypatch):
    from batchgen.ops.moe.routing import cuda_routing as routing
    monkeypatch.setattr(torch.cuda,'get_device_capability',lambda *a: (9,0))
    def missing(): raise ImportError('routing_wgmma missing')
    monkeypatch.setattr(routing,'_get_fused_gate_ext',missing)
    with pytest.raises(ImportError,match='routing_wgmma'):
        routing.FusedGateContext(torch.ones(8,128).bfloat16(),None)


def test_native_grouped_missing_alignment_fails_before_dispatch(monkeypatch):
    monkeypatch.setattr(grouped, "_deepgemm", None)
    monkeypatch.setitem(sys.modules, "deep_gemm",
                        NS(m_grouped_fp8_gemm_nt_contiguous=lambda *a: None))
    with pytest.raises(RuntimeError, match="get_m_alignment"):
        grouped.deepgemm_m_alignment()


def test_blackwell_sparse_prefill_uses_cached_absorb_and_legacy_head_padding(monkeypatch):
    from batchgen.ops.attention.mla import sparse_dispatch
    from batchgen.models.glm.glm5 import sparse_prefill

    torch.manual_seed(17)
    tokens, heads, nope, rope, lora, value = 5, 2, 8, 64, 512, 4
    q = torch.randn(tokens, heads, nope + rope).bfloat16() * 0.02
    kv = torch.randn(tokens, lora + rope).bfloat16() * 0.02
    q_weight = torch.randn(heads, nope, lora).bfloat16() * 0.01
    v_weight = torch.randn(heads, lora, value).bfloat16() * 0.01
    hidden = torch.zeros(tokens, heads * value, dtype=torch.bfloat16)
    projections = {
        "q_a": torch.zeros(tokens, 16, dtype=torch.bfloat16),
        "q_b": q.reshape(tokens, -1), "kv_a": kv,
    }
    monkeypatch.setattr(sparse_prefill, "_fp8_linear_from_quantized",
                        lambda weight, *args: projections[weight])
    monkeypatch.setitem(sys.modules, "batchgen.ops.attention.mla.fa3_backend", NS(
        act_quant=lambda x: (x, torch.ones(x.shape[0], 1)),
        w8a16_gemm=lambda w, s, x: x))
    monkeypatch.setitem(sys.modules, "batchgen.ops.attention.mla.rotary_embedding", NS(
        rotary_pos_emb_interleaved_native=lambda x, *args: x))
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "blackwell")
    calls = []

    def sparse_kernel(query, keys, indices, scale, *, d_v, topk_length,
                      use_legacy, return_log2_lse):
        assert query.shape == (tokens, 64, lora + rope)
        assert use_legacy and return_log2_lse is False and d_v == lora
        torch.testing.assert_close(topk_length, torch.arange(1, tokens + 1, dtype=torch.int32))
        calls.append(True)
        rows = indices[:, 0].clamp(min=0).long()
        selected = keys[:, 0][rows].float()
        scores = torch.einsum("thd,tkd->thk", query.float(), selected) * scale
        valid = torch.arange(rows.shape[1])[None, :] < topk_length[:, None]
        probs = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        out = torch.einsum("thk,tkd->thd", probs, selected[:, :, :d_v])
        return out.bfloat16(), None, None

    monkeypatch.setitem(sys.modules, "flash_mla", NS(flash_mla_sparse_fwd=sparse_kernel))
    def project(name):
        return NS(weight=NS(data=name))
    attn = NS(layer_idx=0, q_a_proj=project("q_a"), q_b_proj=project("q_b"),
              kv_a_proj_with_mqa=project("kv_a"), o_proj=project("o"),
              q_a_layernorm=lambda x: x, kv_a_layernorm=lambda x: x,
              rotary_emb=lambda *a, **kw: (None, None),
              kv_lora_rank=lora, qk_rope_head_dim=rope, qk_nope_head_dim=nope,
              q_head_dim=nope + rope, num_heads=heads, v_head_dim=value,
              hidden_size=heads * value, softmax_scale=0.0625, config=NS(index_topk=2048))
    indices = torch.full((tokens, 2048), -1, dtype=torch.int32)
    for row in range(tokens):
        indices[row, :row + 1] = torch.arange(row + 1)
    scales = {name + ".weight_scale_inv": None for name in
              ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj")}
    args = dict(attn=attn, hidden_states=hidden, position_ids=torch.arange(tokens),
                max_seqlen=tokens, weight_scale=scales, indexer=None,
                indexer_applies_hadamard=False, carried_topk_indices=indices,
                reusable_topk_indices=None, causal_starts=None, causal_ends=None)
    # No kv_b_proj or dequantizer exists: the resident absorb pair is authoritative.
    with pytest.raises(RuntimeError, match="startup-built"):
        sparse_prefill.glm52_sparse_prefill_prepacked(**args)
    result = sparse_prefill.glm52_sparse_prefill_prepacked(
        **args, absorb_weights=NS(q_absorb_knn=q_weight, out_absorb_knn=v_weight))
    keys = torch.einsum("tc,hnc->thn", kv[:, :lora].float(), q_weight.float())
    values = torch.einsum("tc,hcv->thv", kv[:, :lora].float(), v_weight.float())
    keys = torch.cat((keys, kv[:, None, lora:].expand(-1, heads, -1).float()), -1)
    scores = torch.einsum("thd,khd->thk", q.float(), keys) * attn.softmax_scale
    causal = torch.arange(tokens)[:, None] >= torch.arange(tokens)[None, :]
    probs = scores.masked_fill(~causal[:, None, :], -torch.inf).softmax(-1)
    expected = torch.einsum("thk,khv->thv", probs, values).reshape(tokens, -1)
    assert calls == [True] and result.topk_indices is indices
    torch.testing.assert_close(result.attn_output.float(), expected, atol=8e-5, rtol=0.03)
