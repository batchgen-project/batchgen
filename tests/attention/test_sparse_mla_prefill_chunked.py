# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU unit tests for FlashMLA SM100f sparse prefill dispatch,
zero-copy chunked q_absorb -> sparse_mla -> out_absorb pipeline, and KDA
projection parity."""

from __future__ import annotations

import builtins
import inspect
import logging
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from batchgen.ops.attention.mla import sparse_dispatch as sd
from batchgen.ops.attention.mla import trtllm_gen_mla
from batchgen.models.moonshotai.kimi_linear import dsa_sparse_prefill as dsa
from batchgen.models.moonshotai.kimi_linear import serving_modules as serving


@pytest.fixture(autouse=True)
def _reset_sparse_dispatch(monkeypatch):
    monkeypatch.setattr(sd, "_BACKEND", None)
    monkeypatch.setattr(sd, "_BACKEND_MAJOR", None)
    monkeypatch.setattr(sd, "_ANNOUNCED", set())
    monkeypatch.setattr(sd, "_FLASH_MLA_SPARSE_FWD", None)
    monkeypatch.setattr(sd, "_FLASH_MLA_CHECKED", False)
    monkeypatch.setattr(sd, "_FLASH_MLA_FALLBACK_WARNED", False)
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)


def _reference_sparse_attn(q_tile: torch.Tensor, kv_flat: torch.Tensor,
                           indices: torch.Tensor, topk_length: torch.Tensor,
                           sm_scale: float, d_v: int = 512) -> torch.Tensor:
    """Exact FP32 softmax sparse attention matching FlashMLA sparse_fwd.h."""
    m, h_pad, _ = q_tile.shape
    s_kv = kv_flat.shape[0]
    out = torch.zeros((m, h_pad, d_v), dtype=q_tile.dtype, device=q_tile.device)
    kv_2d = kv_flat[:, 0, :].float()
    for i in range(m):
        lim = int(topk_length[i])
        row_ids = indices[i, 0, :lim]
        valid = row_ids[(row_ids >= 0) & (row_ids < s_kv)].long()
        if valid.numel() == 0:
            continue
        k = kv_2d[valid]
        scores = (q_tile[i].float() @ k.T) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[i] = (probs @ k[:, :d_v]).to(q_tile.dtype)
    return out


def _install_mock_flash_mla(monkeypatch, calls):
    mod = types.ModuleType("flash_mla")

    def flash_mla_sparse_fwd(q, kv, indices, sm_scale, d_v=512,
                             attn_sink=None, topk_length=None):
        assert q.ndim == 3 and q.dtype == torch.bfloat16
        assert kv.ndim == 3 and kv.shape[1] == 1 and kv.dtype == torch.bfloat16
        assert indices.ndim == 3 and indices.shape[1] == 1 and indices.dtype == torch.int32
        assert d_v == 512
        assert topk_length is not None and topk_length.dtype == torch.int32
        calls.append({
            "q_shape": tuple(q.shape),
            "q_ptr": q.data_ptr(),
            "q": q.clone(),
            "kv_shape": tuple(kv.shape),
            "kv_ptr": kv.data_ptr(),
            "indices_shape": tuple(indices.shape),
            "indices": indices.clone(),
            "sm_scale": sm_scale,
            "d_v": d_v,
            "topk_length": topk_length.clone(),
        })
        out = _reference_sparse_attn(q, kv, indices, topk_length, sm_scale, d_v=d_v)
        max_logits = torch.zeros(q.shape[0], q.shape[1], dtype=torch.float32)
        lse = torch.zeros(q.shape[0], q.shape[1], dtype=torch.float32)
        return out, max_logits, lse

    mod.flash_mla_sparse_fwd = flash_mla_sparse_fwd
    monkeypatch.setitem(sys.modules, "flash_mla", mod)
    return mod


def _install_mock_flashinfer(monkeypatch, calls):
    mla = types.ModuleType("flashinfer.mla")

    def trtllm(**kwargs):
        q = kwargs["query"]
        calls.append({**kwargs, "query": q.clone(), "query_ptr": q.data_ptr()})
        return q[..., : kwargs["kv_lora_rank"]].clone()

    mla.trtllm_batch_decode_with_kv_cache_mla = trtllm
    pkg = types.ModuleType("flashinfer")
    pkg.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)


def _block_flash_mla_import(monkeypatch):
    monkeypatch.delitem(sys.modules, "flash_mla", raising=False)
    real_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "flash_mla" or name.startswith("flash_mla."):
            raise ImportError("No module named 'flash_mla'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize("heads,expected_h_pad", [(12, 64), (64, 64), (96, 128), (128, 128)])
def test_flash_mla_sparse_fwd_dispatch_contract_no_page_pad(
    monkeypatch, capability, heads, expected_h_pad
):
    """On SM100/SM103a, FlashMLA sparse prefill uses flat [R, 1, 576] KV with
    zero page-64 padding, 64/128 head padding, topk_length, and 16384 chunks."""
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: capability)
    calls = []
    _install_mock_flash_mla(monkeypatch, calls)

    assert sd.flash_mla_sparse_prefill_available() is True
    chunk_rows, h_pad, kernel = sd.sparse_mla_prefill_plan(heads, 512, 576, 2048)
    assert (chunk_rows, h_pad, kernel) == (16384, expected_h_pad, "flash_mla")

    # Non-multiple-of-64 KV length verifies zero page-64 F.pad.
    t, r, topk = 5, 37, 2048
    monkeypatch.setattr(sd, "_FLASH_MLA_PREFILL_ROW_CHUNK", 3)
    gen = torch.Generator().manual_seed(11 + heads)
    q_latent = torch.randn(t, 1, heads, 512, generator=gen, dtype=torch.bfloat16)
    q_pe = torch.randn(t, 1, heads, 64, generator=gen, dtype=torch.bfloat16)
    kv_rows = torch.randn(r, 576, generator=gen, dtype=torch.bfloat16)
    indices = torch.full((t, topk), -1, dtype=torch.int32)
    # Include both valid ids, -1 sentinels, and >= R invalid ids.
    indices[:, 0] = torch.tensor([0, 2, 5, 10, 36], dtype=torch.int32)
    indices[:, 1] = torch.tensor([1, 99, 3, -1, 12], dtype=torch.int32)
    lengths = torch.tensor([2, 2, 2, 2, 2], dtype=torch.int32)

    out = sd.sparse_mla_prefill(q_pe, q_latent, kv_rows, indices, lengths, 0.125)
    assert out.shape == (t, 1, heads, 512)
    assert out.dtype == torch.bfloat16
    assert len(calls) == 2
    assert [c["q_shape"] for c in calls] == [(3, expected_h_pad, 576), (2, expected_h_pad, 576)]
    # Same reusable query tile across chunks; flat zero-copy KV with NO 64-page pad.
    assert calls[0]["q_ptr"] == calls[1]["q_ptr"]
    for c in calls:
        assert c["kv_shape"] == (r, 1, 576)
        assert c["kv_ptr"] == kv_rows.data_ptr()
        assert c["indices_shape"][1:] == (1, topk)
        assert c["d_v"] == 512
        if heads < expected_h_pad:
            assert not torch.count_nonzero(c["q"][:, heads:, :])

    expected = _reference_sparse_attn(
        torch.cat([q_latent[:, 0], q_pe[:, 0]], dim=-1),
        kv_rows.unsqueeze(1),
        indices.unsqueeze(1),
        lengths,
        0.125,
        d_v=512,
    ).unsqueeze(1)
    assert torch.equal(out, expected)


def test_missing_flash_mla_logs_once_warning_and_falls_back_to_trtllm(monkeypatch, caplog):
    """When flash_mla is absent on SM100/SM103a, log a single WARNING and fall
    back to trtllm-gen sparse prefill (8192 chunk)."""
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: (10, 3))
    _block_flash_mla_import(monkeypatch)
    fi_calls = []
    _install_mock_flashinfer(monkeypatch, fi_calls)

    assert sd.flash_mla_sparse_prefill_available() is False
    with caplog.at_level(logging.WARNING):
        plan1 = sd.sparse_mla_prefill_plan(96, 512, 576, 2048)
        plan2 = sd.sparse_mla_prefill_plan(96, 512, 576, 2048)
        q_tile = torch.zeros(2, 128, 576, dtype=torch.bfloat16)
        kv_rows = torch.randn(37, 576, dtype=torch.bfloat16)
        rows = torch.zeros(2, 2048, dtype=torch.int32)
        lengths = torch.ones(2, dtype=torch.int32)
        out = sd.sparse_mla_prefill_chunk(
            q_tile, kv_rows, rows, lengths, 0.125, num_heads=96, kv_lora_rank=512
        )
    assert plan1 == (8192, 128, "trtllm_gen")
    assert plan2 == (8192, 128, "trtllm_gen")
    assert out.shape == (2, 128, 512)
    assert len(fi_calls) == 1
    warn_msgs = [
        r.getMessage() for r in caplog.records
        if r.levelno == logging.WARNING and "flash_mla_sparse_fwd" in r.getMessage()
    ]
    assert len(warn_msgs) == 1


@pytest.mark.parametrize("capability,expected_kernel", [((9, 0), "fa3"), ((12, 0), "sm120")])
def test_non_sm100_does_not_probe_flash_mla_or_warn(monkeypatch, caplog, capability, expected_kernel):
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: capability)
    _block_flash_mla_import(monkeypatch)
    with caplog.at_level(logging.WARNING):
        assert sd.flash_mla_sparse_prefill_available() is False
        _, _, kernel = sd.sparse_mla_prefill_plan(96, 512, 576, 2048)
    assert kernel == expected_kernel
    assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.skipif(
    "sparse_mla_prefill_chunk" not in inspect.getsource(dsa.dsa_sparse_prefill),
    reason="requires chunked sparse prefill wiring in dsa_sparse_prefill",
)
@pytest.mark.parametrize("heads,expected_h_pad", [(12, 64), (96, 128)])
@pytest.mark.parametrize("use_fused_qa_slab", [False, True])
@torch.no_grad()
def test_zero_copy_chunked_dsa_sparse_prefill_matches_reference(
    monkeypatch, heads, expected_h_pad, use_fused_qa_slab
):
    """End-to-end zero-copy chunked q_absorb -> flash_mla_sparse_fwd ->
    out_absorb pipeline matches full-sequence einsum + reference softmax
    bit-for-bit, reuses a single q_tile, and keeps padded heads zero."""
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: (10, 3))
    monkeypatch.setattr(sd, "_FLASH_MLA_PREFILL_ROW_CHUNK", 3)
    calls = []
    _install_mock_flash_mla(monkeypatch, calls)

    t, rank, rope, dim, topk = 7, 512, 64, 128, 2048
    gen = torch.Generator().manual_seed(2026 + heads)

    def rand(*shape):
        return (torch.randint(-4, 5, shape, generator=gen).bfloat16()) / 16.0

    hidden = rand(t, 32)
    q_full = rand(t, heads, dim + rope)
    kv = rand(t, rank + rope)
    kv_b_weight = rand(heads, 2 * dim, rank)
    gate = rand(t, heads * dim)
    wq_b_w = rand(128, 32)

    indexer = SimpleNamespace(
        index_head_dim=128,
        index_n_heads=1,
        index_topk=topk,
        wq_b=SimpleNamespace(weight=wq_b_w),
        weights_proj=SimpleNamespace(weight=rand(1, 32)),
    )
    module = SimpleNamespace(
        indexer=indexer,
        num_heads=heads,
        q_head_dim=dim + rope,
        kv_lora_rank=rank,
        qk_nope_head_dim=dim,
        qk_rope_head_dim=rope,
        v_head_dim=dim,
        scaling=0.125,
        use_output_gate=True,
        q_a_proj=nn.Identity(),
        q_a_layernorm=nn.Identity(),
        q_b_proj=lambda x: q_full,
        kv_a_proj_with_mqa=lambda x: kv,
        kv_a_layernorm=nn.Identity(),
        kv_b_proj=SimpleNamespace(weight=kv_b_weight),
        g_proj=lambda x: gate,
        o_proj=nn.Identity(),
    )
    if use_fused_qa_slab:
        # Exercise strided q_nope/q_pe views carved out of a fused [q_b | wq_b] slab.
        q_b_w = rand(heads * (dim + rope), 32)
        qa_slab = torch.cat([q_b_w, wq_b_w], dim=0).contiguous()
        module._dsa_prefill_qa_weight = qa_slab
        module._dsa_prefill_qa_sizes = (q_b_w.shape[0], wq_b_w.shape[0])
        q_full = torch.nn.functional.linear(hidden, q_b_w).view(t, heads, dim + rope)

    # Packed sequences: [0..4) and [4..7)
    cu = torch.tensor([0, 4, 7], dtype=torch.int32)
    selected = torch.full((t, topk), -1, dtype=torch.int32)
    for i in range(4):
        selected[i, : i + 1] = torch.arange(0, i + 1, dtype=torch.int32)
    for i in range(4, 7):
        selected[i, : i - 3] = torch.arange(4, i + 1, dtype=torch.int32)

    monkeypatch.setattr(dsa, "_prefill_index_topk", lambda: lambda **kw: selected)
    monkeypatch.setattr(dsa, "_head_gates", lambda: lambda *args: torch.ones(t, 1))
    monkeypatch.setattr(dsa, "index_q_rows", lambda x: x)

    out, offload = dsa.dsa_sparse_prefill(module, hidden, rand(t, 128), cu, 4)

    # 7 tokens / chunk 3 => chunks [3, 3, 1], all sharing one q_tile pointer.
    assert [c["q_shape"] for c in calls] == [
        (3, expected_h_pad, 576),
        (3, expected_h_pad, 576),
        (1, expected_h_pad, 576),
    ]
    assert len({c["q_ptr"] for c in calls}) == 1
    for c in calls:
        assert c["kv_shape"] == (t, 1, 576)
        assert c["kv_ptr"] == offload.data_ptr()
        assert not torch.count_nonzero(c["q"][:, heads:, :])

    # Full-sequence reference math: q_absorb -> sparse attention -> out_absorb -> gate.
    qw, ow = kv_b_weight.split(dim, dim=1)
    q_latent_ref = torch.einsum("thd,hdc->thc", q_full[..., :dim], qw)
    q_joined_ref = torch.cat([q_latent_ref, q_full[..., dim:]], dim=-1)
    lengths_ref = torch.tensor([1, 2, 3, 4, 1, 2, 3], dtype=torch.int32)
    attn_ref = _reference_sparse_attn(
        q_joined_ref, kv.unsqueeze(1), selected.unsqueeze(1), lengths_ref, 0.125, d_v=rank
    )
    heads_ref = torch.einsum("thc,hdc->thd", attn_ref, ow).reshape(t, heads * dim)
    expected_out = (heads_ref.float() * gate.float().sigmoid()).bfloat16()

    assert torch.equal(offload, kv)
    assert torch.equal(out, expected_out)


@pytest.mark.parametrize("m", [1, 3, 17])
@pytest.mark.parametrize("heads,h_pad", [(12, 64), (64, 64), (96, 128), (128, 128)])
def test_bmm_out_stride_compatibility_into_q_tile_and_attn_output(m, heads, h_pad):
    """Verify torch.bmm writes directly into strided q_tile and attn_output
    slices without copies across live/padded head counts."""
    lora, rope, nope_d, v_d = 512, 64, 128, 128
    gen = torch.Generator().manual_seed(m * 100 + heads)
    qa_slab = torch.randn(m, heads * (nope_d + rope) + 256, generator=gen, dtype=torch.bfloat16)
    q = qa_slab[:, : heads * (nope_d + rope)].unflatten(-1, (heads, nope_d + rope))
    q_nope, q_pe = torch.split(q, [nope_d, rope], dim=-1)
    kv_b = torch.randn(heads, nope_d + v_d, lora, generator=gen, dtype=torch.bfloat16)
    q_absorb, out_absorb = kv_b[:, :nope_d, :], kv_b[:, nope_d:, :]

    q_tile = torch.zeros((m + 2, h_pad, lora + rope), dtype=torch.bfloat16)
    torch.bmm(q_nope.transpose(0, 1), q_absorb, out=q_tile[:m, :heads, :lora].transpose(0, 1))
    q_tile[:m, :heads, lora:].copy_(q_pe)

    ref_latent = torch.bmm(q_nope.transpose(0, 1), q_absorb).transpose(0, 1)
    assert torch.equal(q_tile[:m, :heads, :lora], ref_latent)
    assert torch.equal(q_tile[:m, :heads, lora:], q_pe)
    assert not torch.count_nonzero(q_tile[:m, heads:, :])
    assert not torch.count_nonzero(q_tile[m:])

    chunk_latent = torch.randn(m, h_pad, lora, generator=gen, dtype=torch.bfloat16)
    attn_out = torch.empty((m + 2, heads, v_d), dtype=torch.bfloat16)
    torch.bmm(
        chunk_latent[:, :heads, :].transpose(0, 1),
        out_absorb.transpose(1, 2),
        out=attn_out[:m].transpose(0, 1),
    )
    ref_out = torch.bmm(
        chunk_latent[:, :heads, :].contiguous().transpose(0, 1),
        out_absorb.transpose(1, 2),
    ).transpose(0, 1)
    assert torch.equal(attn_out[:m], ref_out)


@torch.no_grad()
def test_kda_project_prefill_parity_sync_baseline():
    """Sanity check KDA fused vs unfused prefill projection numerical parity."""
    layer = nn.Module()
    layer.num_heads, layer.head_dim = 8, 128
    channels = layer.num_heads * layer.head_dim
    layer.use_full_rank_gate = True
    gen = torch.Generator().manual_seed(99)
    for name in ("q", "k", "v", "g", "b", "f_a"):
        width = {"b": layer.num_heads, "f_a": 128}.get(name, channels)
        lin = nn.Linear(32, width, bias=False, dtype=torch.bfloat16)
        lin.weight.copy_(torch.randn(width, 32, generator=gen, dtype=torch.bfloat16))
        setattr(layer, name + "_proj", lin)
    layer.f_b_proj = nn.Linear(128, channels, bias=False, dtype=torch.bfloat16)
    layer.f_b_proj.weight.copy_(torch.randn(channels, 128, generator=gen, dtype=torch.bfloat16))

    x = torch.randn(11, 32, generator=gen, dtype=torch.bfloat16)
    ref = serving._kda_project(layer, x)
    assert serving.fuse_kda_decode_projections(layer)
    got = serving._kda_project(layer, x)
    for a, b in zip(got, ref):
        torch.testing.assert_close(a, b)
