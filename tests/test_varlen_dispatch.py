"""Tests for batchgen.ops.attention.varlen_dispatch (Blackwell MLA prefill shim).

The dispatch table is exercised with mocked capabilities; the explicit SDPA reference
is checked against a naive float32 reference on CPU. flashinfer and
flash_attn_interface are not installed in the CPU test venv, so their
branches are covered through injected fakes.
"""

from __future__ import annotations

import math
import sys
import types

import pytest
import torch

from batchgen.ops.attention import varlen_dispatch


@pytest.fixture(autouse=True)
def _reset_backend_cache(monkeypatch):
    monkeypatch.setattr(varlen_dispatch, "_BACKEND_CACHE", None)
    monkeypatch.setattr(varlen_dispatch, "_BACKEND_CAPABILITY", None)
    monkeypatch.setattr(varlen_dispatch, "_FLASHINFER_PLAN", None)


def _naive_varlen(q, k, v, cu_q, cu_k, scale, causal):
    outs = []
    for qs, qe, ks, ke in zip(cu_q[:-1], cu_q[1:], cu_k[:-1], cu_k[1:]):
        qq, kk, vv = q[qs:qe].float(), k[ks:ke].float(), v[ks:ke].float()
        # [len, heads, dim] -> per-head attention
        scores = torch.einsum("qhd,khd->hqk", qq, kk) * scale
        if causal:
            q_len, k_len = qq.shape[0], kk.shape[0]
            mask = torch.ones(q_len, k_len, dtype=torch.bool).tril(
                diagonal=k_len - q_len
            )
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = scores.softmax(dim=-1)
        outs.append(torch.einsum("hqk,khd->qhd", probs, vv))
    return torch.cat(outs, dim=0)


def test_explicit_sdpa_reference_matches_naive():
    torch.manual_seed(0)
    heads, dim = 4, 32
    lens = [5, 1, 9]
    total = sum(lens)
    q = torch.randn(total, heads, dim)
    k = torch.randn(total, heads, dim)
    v = torch.randn(total, heads, dim)
    cu = torch.tensor([0, 5, 6, 15], dtype=torch.int32)
    scale = 1.0 / math.sqrt(dim)

    out = varlen_dispatch._sdpa_varlen_prefill(
        q, k, v,
        cu_seqlens_q=cu, cu_seqlens_k=cu,
        max_seqlen_q=max(lens), max_seqlen_k=max(lens),
        softmax_scale=scale, causal=True,
    )
    ref = _naive_varlen(q, k, v, cu.tolist(), cu.tolist(), scale, True)
    torch.testing.assert_close(out.float(), ref, rtol=2e-4, atol=2e-4)


def test_dispatch_hopper_selects_fa3(monkeypatch):
    sentinel = object()
    fake = types.ModuleType("flash_attn_interface")
    fake.flash_attn_varlen_func = lambda *a, **kw: sentinel
    monkeypatch.setitem(sys.modules, "flash_attn_interface", fake)
    backend = varlen_dispatch._select_backend((9, 0))
    assert backend is fake.flash_attn_varlen_func


def test_dispatch_blackwell_selects_flashinfer():
    backend = varlen_dispatch._select_backend((10, 3))
    assert backend is varlen_dispatch._flashinfer_varlen_prefill


def test_dispatch_unknown_capability_fails_fast():
    with pytest.raises(RuntimeError, match="unsupported"):
        varlen_dispatch._select_backend((8, 0))


def test_hopper_missing_fa3_fails_fast(monkeypatch):
    monkeypatch.setitem(sys.modules, "flash_attn_interface", None)
    with pytest.raises(RuntimeError, match="requires FlashAttention-3"):
        varlen_dispatch._select_backend((9, 0))


def test_blackwell_missing_flashinfer_fails_fast(monkeypatch):
    monkeypatch.setattr(varlen_dispatch, "_detect_capability", lambda: (10, 3))
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    q = torch.randn(4, 2, 64)
    cu = torch.tensor([0, 4], dtype=torch.int32)
    with pytest.raises(ImportError):
        varlen_dispatch.varlen_attention_func(
            q, q, q, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=4, max_seqlen_k=4, causal=True,
            sequence_lengths_q=(4,), sequence_lengths_k=(4,),
        )
    assert varlen_dispatch._BACKEND_CACHE is varlen_dispatch._flashinfer_varlen_prefill


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_native_ragged_plan_cpu_lengths_and_reuse(monkeypatch, capability):
    from batchgen.ops.attention import flashinfer_plan
    plans, runs = [], []
    class Wrapper:
        def __init__(self, workspace, **kw):
            assert kw == dict(kv_layout="NHD", backend="fa2")
        def plan(self, qo, kv, hq, hk, dq, **kw):
            assert qo.device.type == kv.device.type == "cpu"
            assert kw["non_blocking"] is True
            self.qo, self.kv, self.kw = qo, kv, kw
            assert (hq, hk, dq, kw['head_dim_vo']) == (2, 2, 192, 128)
            plans.append(self)
        def run(self, q, k, v):
            runs.append(self)
            return _naive_varlen(q, k, v, self.qo, self.kv,
                                 self.kw['sm_scale'], self.kw['causal'])
    monkeypatch.setitem(sys.modules, "flashinfer", types.SimpleNamespace(
        BatchPrefillWithRaggedKVCacheWrapper=Wrapper))
    monkeypatch.setattr(flashinfer_plan, "workspace", lambda device: object())
    monkeypatch.setattr(varlen_dispatch, "_detect_capability", lambda: capability)
    # Any scalar/list read would fail: the dispatch may inspect only shapes.
    monkeypatch.setattr(torch.Tensor, "tolist", lambda *a: pytest.fail("device bounds read"))
    monkeypatch.setattr(torch.Tensor, "item", lambda *a: pytest.fail("device scalar read"))
    q, k = torch.randn(5, 2, 192), torch.randn(5, 2, 192)
    v = torch.randn(5, 2, 128)
    cu = torch.tensor([0, 2, 5], dtype=torch.int32)
    kwargs = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=3,
                  max_seqlen_k=3, causal=True, sequence_lengths_q=(2, 3),
                  sequence_lengths_k=(2, 3))
    expected = _naive_varlen(q, k, v, (0, 2, 5), (0, 2, 5), 192 ** -0.5, True)
    for _ in range(2):
        torch.testing.assert_close(varlen_dispatch.varlen_attention_func(q, k, v, **kwargs), expected)
    assert len(plans) == 1 and len(runs) == 2
    with pytest.raises(ValueError, match="host-owned"):
        varlen_dispatch.varlen_attention_func(q, k, v, **dict(kwargs, sequence_lengths_q=None))
    with pytest.raises(ValueError, match="packed geometry"):
        varlen_dispatch.varlen_attention_func(q, k, v, **dict(kwargs, sequence_lengths_q=(1, 3)))
    changed_bounds = torch.tensor([0, 3, 5], dtype=torch.int32)
    varlen_dispatch.varlen_attention_func(q, k, v, **dict(
        kwargs, sequence_lengths_q=(3, 2), cu_seqlens_q=changed_bounds))
    assert len(plans) == 2


@pytest.mark.parametrize(
    "psm_path",
    [
        "batchgen/models/deepseek/deepseekv3/Parallel_Strategy_Manager.py",
        "batchgen/models/moonshotai/kimi_k25/Parallel_Strategy_Manager.py",
    ],
)
def test_non_k3_psms_fail_loud_on_blackwell(psm_path):
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / psm_path).read_text()
    assert 'gpu_arch == "blackwell"' in text
    assert "NotImplementedError" in text
