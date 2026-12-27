# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU contracts for Kimi's packed BF16 sparse MLA prefill."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.attention.mla import sparse_dispatch as dispatch
from batchgen.ops.attention.mla import sparse_dispatch as mla
from batchgen.ops.attention.mla import trtllm_gen_mla as backend
from batchgen.models.moonshotai.kimi_linear import dsa_sparse_prefill as dsa


@pytest.fixture
def blackwell(monkeypatch):
    monkeypatch.setattr(mla, "_BACKEND", None)
    monkeypatch.setattr(mla, "_ANNOUNCED", set())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(mla, "_TRTLLM_PREFILL_ROW_CHUNK", 2)
    monkeypatch.setattr(backend, "_FI_WORKSPACES", {})
    monkeypatch.setattr(backend, "_FI_WORKSPACE_BYTES", 64)
    pkg = ModuleType("flashinfer")
    pkg.mla = ModuleType("flashinfer.mla")
    monkeypatch.setitem(sys.modules, "flashinfer", pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", pkg.mla)
    return pkg.mla


@pytest.mark.parametrize("heads,launch_heads", [
    (12, 12), (64, 64), (65, 128), (96, 128), (127, 128), (128, 128),
])
def test_one_launch_per_chunk_and_exact_slice(monkeypatch, blackwell, heads, launch_heads):
    tokens, rank, rope, topk = 5, 512, 64, 2048
    rng = torch.Generator().manual_seed(37)
    latent = torch.randn(tokens, 1, heads, rank, generator=rng).bfloat16()
    pe = torch.randn(tokens, 1, heads, 192, generator=rng).bfloat16()[..., 128:]
    kv = torch.randn(65, rank + rope, generator=rng).bfloat16()
    rows = torch.full((tokens, topk), -1, dtype=torch.int32)
    rows[:, :5] = torch.arange(5)
    lengths = torch.arange(1, tokens + 1, dtype=torch.int32)
    expected = latent + pe[..., :1]
    pointers = []
    offset = 0

    def launch(**kwargs):
        nonlocal offset
        q = kwargs["query"]
        count = min(2, tokens - offset)
        # Inspect the buffer at launch time. Its contents are reused.
        assert q.shape == (count, 1, launch_heads, rank + rope)
        assert q.dtype == torch.bfloat16 and q.is_contiguous()
        pointers.append(q.data_ptr())
        hi = offset + count
        assert torch.equal(q[:, :, :heads, :rank], latent[offset:hi])
        assert torch.equal(q[:, :, :heads, rank:], pe[offset:hi])
        assert not torch.count_nonzero(q[:, :, heads:])
        assert kwargs["block_tables"].data_ptr() == rows[offset:].data_ptr()
        assert torch.equal(kwargs["seq_lens"], lengths[offset:hi])
        assert kwargs["sparse_mla_top_k"] == kwargs["max_seq_len"] == topk
        assert kwargs["backend"] == "trtllm-gen" and kwargs["bmm1_scale"] == 0.125
        cache = kwargs["kv_cache"]
        assert cache.dtype == torch.bfloat16 and cache.shape == (2, 64, 576)
        assert torch.equal(cache.view(-1, 576)[:65], kv)
        assert not torch.count_nonzero(cache.view(-1, 576)[65:])
        offset = hi
        result = q[..., :rank] + q[..., rank:rank + 1]
        result[:, :, heads:] = float("nan")
        return result

    flashinfer = Mock(side_effect=launch)
    blackwell.trtllm_batch_decode_with_kv_cache_mla = flashinfer
    adapt = Mock(wraps=backend.trtllm_gen_mla_decode)
    monkeypatch.setattr(backend, "trtllm_gen_mla_decode", adapt)

    def forbidden(*args, **kwargs):
        pytest.fail("causal prefill must pack directly without cat or masked_fill")

    monkeypatch.setattr(torch.Tensor, "masked_fill", forbidden)
    monkeypatch.setattr(torch, "cat", forbidden)
    out = dispatch.sparse_mla_prefill(pe, latent, kv, rows, lengths, 0.125)
    assert flashinfer.call_count == adapt.call_count == 3
    assert all(call.kwargs["lengths_are_safe"] for call in adapt.call_args_list)
    assert len(set(pointers)) == 1
    assert offset == tokens and out.is_contiguous()
    assert torch.equal(out, expected)


@pytest.mark.parametrize("bad", ["latent", "pe", "kv"])
def test_prefill_refuses_mixed_precision(blackwell, bad):
    latent = torch.zeros(1, 1, 96, 512, dtype=torch.bfloat16)
    pe = torch.zeros(1, 1, 96, 64, dtype=torch.bfloat16)
    kv = torch.zeros(64, 576, dtype=torch.bfloat16)
    inputs = {"latent": latent, "pe": pe, "kv": kv}
    inputs[bad] = inputs[bad].to(torch.float8_e4m3fn)
    with pytest.raises(backend.MlaShapeError, match="BF16"):
        dispatch.sparse_mla_prefill(
            inputs["pe"], inputs["latent"], inputs["kv"],
            torch.zeros(1, 2048, dtype=torch.int32), torch.ones(1, dtype=torch.int32), 1.0,
        )


_requires_dsa_prefill_opt = pytest.mark.skipif(
    not hasattr(dsa, "_absorb") or not hasattr(dsa, "_gate_output"),
    reason="requires chunked DSA sparse prefill helpers in dsa_sparse_prefill",
)


@_requires_dsa_prefill_opt
@pytest.mark.parametrize("heads", [12, 96])
def test_bmm_absorbs_are_exact_and_write_through_views(monkeypatch, heads):
    gen = torch.Generator().manual_seed(41)
    q = torch.randn(3, heads, 192, generator=gen).bfloat16()[..., :128]
    kv_b = torch.randn(heads, 256, 512, generator=gen).bfloat16()
    qw, ow = kv_b.split(128, dim=1)
    q_ref = torch.einsum("thd,hdc->thc", q, qw)
    out_ref = torch.einsum("thc,hdc->thd", q_ref, ow)
    bmm = Mock(wraps=torch.bmm)
    monkeypatch.setattr(torch, "bmm", bmm)
    latent = dsa._absorb(q, qw)
    out = dsa._absorb(latent, ow.transpose(1, 2))
    assert torch.equal(latent, q_ref) and torch.equal(out, out_ref)
    assert bmm.call_count == 2
    for call, src, w, dst in zip(bmm.call_args_list, (q, latent), (qw, ow), (latent, out)):
        assert call.args[0].data_ptr() == src.data_ptr()
        assert call.args[1].data_ptr() == w.data_ptr()
        assert call.kwargs["out"].data_ptr() == dst.data_ptr()
        assert dst.is_contiguous()


@_requires_dsa_prefill_opt
def test_gate_applies_sigmoid_in_fp32_and_reuses_output(monkeypatch):
    x = torch.randn(5, 1536).bfloat16()
    gate = torch.randn(5, 3072).bfloat16()[:, :1536]
    expected = (x.float() * gate.float().sigmoid()).bfloat16()
    assert torch.equal(dsa._gate_output(x, gate), expected)

    def fused(src, raw, *, out):
        assert out is src is x and raw is gate
        return out.copy_(src.float() * torch.sigmoid(raw.float()))

    mock = Mock(side_effect=fused)
    monkeypatch.setattr(dsa, "fused_sigmoid_mul_triton", mock)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    assert torch.equal(dsa._gate_output(x, gate), expected)
    mock.assert_called_once()


@_requires_dsa_prefill_opt
@pytest.mark.parametrize("bad", ["hidden", "kv_b", "keys", "latent_pool", "indexer_pool"])
def test_prefill_rejects_quantized_inputs_before_pool_write(monkeypatch, bad):
    values = {
        name: torch.ones(1, width, dtype=torch.bfloat16)
        for name, width in (("hidden", 16), ("kv_b", 512), ("keys", 128),
                            ("latent_pool", 576), ("indexer_pool", 128))
    }
    values[bad] = values[bad].to(torch.float8_e4m3fn)
    module = SimpleNamespace(indexer=SimpleNamespace(index_head_dim=128),
                             kv_b_proj=SimpleNamespace(weight=values["kv_b"]))
    pool = SimpleNamespace(slots=torch.tensor([0]))
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    with pytest.raises(mla.SparseMlaShapeError, match="BF16"):
        dsa.dsa_sparse_prefill(module, values["hidden"], values["keys"], torch.tensor([0, 1]),
                               1, pool, values["latent_pool"], values["indexer_pool"])
    for name in ("latent_pool", "indexer_pool"):
        assert values[name].float().eq(1).all()


@_requires_dsa_prefill_opt
@torch.no_grad()
def test_packed_dsa_projection_through_output_gate(monkeypatch, blackwell):
    """Run both absorbs, paging, attention and gating across a packed boundary."""
    t, h, rank, rope, dim, topk = 3, 96, 512, 64, 128, 2048
    gen = torch.Generator().manual_seed(65)

    def rows(*shape):
        return torch.randint(-4, 5, shape, generator=gen).bfloat16() / 16

    hidden, q, kv = rows(t, 16), rows(t, h, dim + rope), rows(t, rank + rope)
    weight, gate = rows(h, 2 * dim, rank), rows(t, h * dim)
    indexer = SimpleNamespace(
        index_head_dim=128, index_n_heads=1, index_topk=topk,
        wq_b=SimpleNamespace(weight=rows(128, 16)),
        weights_proj=SimpleNamespace(weight=rows(1, 16)),
    )
    module = SimpleNamespace(
        indexer=indexer, num_heads=h, q_head_dim=dim + rope, kv_lora_rank=rank,
        qk_nope_head_dim=dim, qk_rope_head_dim=rope, v_head_dim=dim,
        scaling=0.125, use_output_gate=True,
        q_a_proj=torch.nn.Identity(), q_a_layernorm=torch.nn.Identity(),
        q_b_proj=lambda x: q, kv_a_proj_with_mqa=lambda x: kv,
        kv_a_layernorm=torch.nn.Identity(), kv_b_proj=SimpleNamespace(weight=weight),
        g_proj=lambda x: gate, o_proj=torch.nn.Identity(),
    )
    selected = torch.full((t, topk), -1, dtype=torch.int32)
    selected[:, 0] = torch.tensor([0, 0, 2])
    selected[1, 1] = 1
    monkeypatch.setattr(dsa, "_prefill_index_topk", lambda: lambda **kw: selected)
    monkeypatch.setattr(dsa, "_head_gates", lambda: lambda *args: torch.ones(t, 1))
    monkeypatch.setattr(dsa, "index_q_rows", lambda x: x)
    launches = []

    def attend(query, cache):
        p = (query.float() @ cache.float().T * module.scaling).softmax(dim=-1)
        return (p @ cache[:, :rank].float()).bfloat16()

    def launch(query, kv_cache, block_tables, seq_lens, **kw):
        assert query.shape[2] == 128
        launches.append(seq_lens.tolist())
        cache = kv_cache.view(-1, rank + rope)
        return torch.stack([
            attend(q_row, cache[ids[0, :n].long()])
            for q_row, ids, n in zip(query, block_tables, seq_lens)
        ])

    blackwell.trtllm_batch_decode_with_kv_cache_mla = launch
    out, offload = dsa.dsa_sparse_prefill(
        module, hidden, rows(t, 128), torch.tensor([0, 2, 3], dtype=torch.int32), 2,
    )
    qw, ow = weight.split(dim, dim=1)
    latent = torch.einsum("thd,hdc->thc", q[..., :dim], qw)
    joined = torch.cat([latent, q[..., dim:]], dim=-1)
    reference = torch.stack([attend(joined[i], kv[lo:i + 1]) for i, lo in enumerate((0, 0, 2))])
    heads = torch.einsum("thc,hdc->thd", reference, ow).flatten(1)
    expected = (heads.float() * gate.float().sigmoid()).bfloat16()
    assert launches == [[1, 2], [1]]
    assert torch.equal(out, expected) and torch.equal(offload, kv)
