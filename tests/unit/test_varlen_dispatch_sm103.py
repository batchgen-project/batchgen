"""CPU contract tests for batched ragged prefill on Blackwell."""

import sys
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F

from batchgen.ops.attention import flashinfer_plan
from batchgen.ops.attention import varlen_dispatch as dispatch


@pytest.fixture
def fake(monkeypatch):
    instances = []
    shared_ws = torch.empty(64, dtype=torch.uint8)

    class Wrapper:
        def __init__(self, workspace, *, kv_layout, backend):
            assert kv_layout == "NHD" and backend == "fa2"
            assert workspace is shared_ws
            self.workspace = workspace
            self.plans = []
            self.runs = 0
            instances.append(self)

        def plan(self, qo, kv, num_qo_heads, num_kv_heads, head_dim_qk, **kwargs):
            self.plans.append(
                {
                    "qo_indptr": qo,
                    "kv_indptr": kv,
                    "num_qo_heads": num_qo_heads,
                    "num_kv_heads": num_kv_heads,
                    "head_dim_qk": head_dim_qk,
                    **kwargs,
                }
            )

        def run(self, q, k, v):
            self.runs += 1
            assert all(t.is_contiguous() for t in (q, k, v))
            plan = self.plans[-1]
            qo, kv = plan["qo_indptr"], plan["kv_indptr"]
            outputs = []
            for a, b, c, d in zip(qo, qo[1:], kv, kv[1:]):
                mask = None
                if plan["causal"]:
                    mask = torch.ones(b - a, d - c, dtype=torch.bool).tril(
                        diagonal=int(d - c - (b - a))
                    )
                out = F.scaled_dot_product_attention(
                    q[a:b].transpose(0, 1).float(),
                    k[c:d].transpose(0, 1).float(),
                    v[c:d].transpose(0, 1).float(),
                    attn_mask=mask,
                    scale=plan["sm_scale"],
                )
                outputs.append(out.transpose(0, 1))
            return torch.cat(outputs).to(q.dtype)

    module = ModuleType("flashinfer")
    module.BatchPrefillWithRaggedKVCacheWrapper = Wrapper
    monkeypatch.setitem(sys.modules, "flashinfer", module)
    monkeypatch.setattr(flashinfer_plan, "workspace", lambda device: shared_ws)
    monkeypatch.setattr(dispatch, "_detect_capability", lambda: (10, 3))
    monkeypatch.setattr(dispatch, "_BACKEND_CACHE", None)
    monkeypatch.setattr(dispatch, "_BACKEND_CAPABILITY", None)
    monkeypatch.setattr(dispatch, "_FLASHINFER_PLAN", None)
    yield instances


def _call(q, k, v, qo, kv, causal=False, scale=None, seq_q=None, seq_k=None):
    if seq_q is None and qo.ndim == 1 and qo.numel() >= 1 and qo.dtype in (torch.int32, torch.int64):
        seq_q = tuple(int(x) for x in (qo[1:] - qo[:-1]).tolist())
    if seq_k is None and kv.ndim == 1 and kv.numel() >= 1 and kv.dtype in (torch.int32, torch.int64):
        seq_k = tuple(int(x) for x in (kv[1:] - kv[:-1]).tolist())
    max_q = max(seq_q, default=0) if seq_q is not None else 3
    max_k = max(seq_k, default=0) if seq_k is not None else 4
    return dispatch.varlen_attention_func(
        q,
        k,
        v,
        cu_seqlens_q=qo,
        cu_seqlens_k=kv,
        max_seqlen_q=max_q,
        max_seqlen_k=max_k,
        causal=causal,
        softmax_scale=scale,
        sequence_lengths_q=seq_q,
        sequence_lengths_k=seq_k,
    )


@pytest.mark.parametrize(
    "batch,heads,dq,dv,causal,scale",
    [
        (1, 96, 192, 128, True, 0.13),
        (8, 12, 192, 128, False, None),
        (64, 2, 128, 128, True, 0.05),
        (8, 2, 576, 512, False, 0.02),
    ],
)
def test_ragged(fake, batch, heads, dq, dv, causal, scale):
    generator = torch.Generator().manual_seed(31)

    def data(n, dim):
        return torch.randn(n, heads, 2 * dim, generator=generator)[..., ::2]

    lengths = torch.arange(batch) % 3 + 1
    qo = F.pad(lengths.cumsum(0), (1, 0))
    kv = F.pad((lengths + 1).cumsum(0), (1, 0))
    q, k, v = data(qo[-1], dq), data(kv[-1], dq), data(kv[-1], dv)
    out = _call(q, k, v, qo, kv.int().repeat_interleave(2)[::2], causal, scale)
    assert out.shape == (q.size(0), heads, dv)
    (wrapper,) = fake
    (plan,) = wrapper.plans
    assert wrapper.runs == 1
    for name, expected in (("qo_indptr", qo), ("kv_indptr", kv)):
        assert plan[name].is_contiguous()
        torch.testing.assert_close(plan[name], expected.int())
    assert plan["num_qo_heads"] == plan["num_kv_heads"] == heads
    assert (plan["head_dim_qk"], plan["head_dim_vo"]) == (dq, dv)
    assert plan["q_data_type"] == plan["kv_data_type"] == q.dtype
    assert plan["causal"] is causal
    assert plan["sm_scale"] == (dq**-0.5 if scale is None else scale)

    expected = []
    for a, b, c, d in zip(qo, qo[1:], kv, kv[1:]):
        scores = torch.einsum("qhd,khd->hqk", q[a:b], k[c:d])
        scores *= dq**-0.5 if scale is None else scale
        if causal:
            scores.masked_fill_(
                torch.arange(d - c) > torch.arange(b - a)[:, None] + 1,
                -torch.inf,
            )
        expected.append(
            torch.einsum("hqk,khd->qhd", scores.softmax(-1), v[c:d])
        )
    torch.testing.assert_close(out, torch.cat(expected), atol=2e-5, rtol=2e-5)


def test_reuse_and_prefill_import(fake, monkeypatch):
    module = sys.modules["flashinfer"]
    prefill = ModuleType("flashinfer.prefill")
    prefill.BatchPrefillWithRaggedKVCacheWrapper = (
        module.BatchPrefillWithRaggedKVCacheWrapper
    )
    del module.BatchPrefillWithRaggedKVCacheWrapper
    monkeypatch.setitem(sys.modules, "flashinfer.prefill", prefill)
    q = torch.randn(3, 4, 16, dtype=torch.bfloat16)
    k = q[:, :1]
    cu = torch.tensor([0, 3], dtype=torch.int32)
    _call(q, k, k, cu, cu)
    _call(q, k, k, cu, cu)
    (wrapper,) = fake
    assert len(wrapper.plans) == 1 and wrapper.runs == 2
    assert wrapper.plans[-1]["num_kv_heads"] == 1
    assert wrapper.plans[-1]["q_data_type"] == torch.bfloat16


@pytest.mark.parametrize("bounds", [[0], [0, 0, 0]])
def test_empty(fake, bounds):
    cu = torch.tensor(bounds)
    q = torch.empty(0, 12, 192)
    assert _call(q, q, q[..., :128], cu, cu).shape == (0, 12, 128)
    assert not fake


@pytest.mark.parametrize(
    "index,bad,error",
    [
        (0, torch.empty(2, 4), ValueError),
        (1, torch.empty(2, 4, 1, 8), ValueError),
        (2, torch.empty(2), ValueError),
        (0, torch.empty(2, 4, 9), ValueError),
        (0, torch.empty(2, 5, 8), ValueError),
        (2, torch.empty(3, 4, 8), ValueError),
        (2, torch.empty(2, 2, 8), ValueError),
        (3, torch.tensor([[0, 2]]), ValueError),
        (4, torch.tensor([0, 1, 2]), ValueError),
        (4, torch.tensor([0.0, 2.0]), TypeError),
        (1, torch.empty(2, 4, 8, dtype=torch.float16), TypeError),
        (2, torch.empty(2, 4, 8, device="meta"), ValueError),
        (3, torch.empty(2, dtype=torch.int32, device="meta"), ValueError),
    ],
)
def test_invalid(fake, index, bad, error):
    args = [torch.empty(2, 4, 8)] * 3 + [torch.tensor([0, 2])] * 2
    args[index] = bad
    with pytest.raises(error):
        _call(*args, seq_q=(2,), seq_k=(2,))
    assert not fake


def test_rejected_shape_propagates(fake, monkeypatch):
    def reject(self, *args, **kwargs):
        raise ValueError("unsupported head_dim_vo")

    cls = sys.modules["flashinfer"].BatchPrefillWithRaggedKVCacheWrapper
    monkeypatch.setattr(cls, "plan", reject)
    q = torch.empty(2, 12, 192)
    cu = torch.tensor([0, 2])
    with pytest.raises(ValueError, match="unsupported head_dim_vo"):
        _call(q, q, q[..., :128], cu, cu)
    assert fake[0].runs == 0


def test_backend_import_error_does_not_switch_to_sdpa(fake, monkeypatch):
    def fail(self, q, k, v):
        raise ImportError("missing kernel dependency")

    cls = sys.modules["flashinfer"].BatchPrefillWithRaggedKVCacheWrapper
    monkeypatch.setattr(cls, "run", fail)
    q = torch.empty(2, 4, 8)
    cu = torch.tensor([0, 2])
    with pytest.raises(ImportError, match="missing kernel dependency"):
        _call(q, q, q, cu, cu)
    assert dispatch._BACKEND_CACHE is dispatch._flashinfer_varlen_prefill
