"""CPU contracts and SM120 parity for the shared open kernels."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen_kernels.attention.dsa import paged_mqa_scorer as scorer
from batchgen_kernels.triton import mla_h8_decode as paged
from batchgen_kernels.triton import sm120_fp8_moe as moe
from batchgen_kernels.triton import sm120_mqa_logits as mqa
from batchgen_kernels.triton import sm120_sparse_mla as sparse

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16
I32 = torch.int32
sm120 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12,
    reason="Requires SM120",
)


@pytest.mark.parametrize("major", [9, 10, 12])
def test_warm_dispatch(monkeypatch, major):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (major, 0))
    monkeypatch.setattr(scorer, "_WARMED", set())
    cache = torch.zeros((2, 64, 1, 132), dtype=FP8)
    out = torch.empty(2, 256)
    dg = Mock()
    dg.fp8_paged_mqa_logits.return_value = out
    loader = Mock(return_value=dg)
    native = Mock(return_value=out)
    if major == 12:
        loader.side_effect = AssertionError("unexpected DeepGEMM import")
    else:
        native.side_effect = AssertionError("unexpected Triton dispatch")
    monkeypatch.setattr(scorer, "_deep_gemm", loader)
    monkeypatch.setattr(mqa, "sm120_paged_mqa_logits", native)
    scorer.warm_paged_mqa_logits(
        aux_blocked_k=cache, batch=2, num_heads=32, index_head_dim=128,
        max_pages_per_seq=1, max_seqlen=64, page_size=64,
    )
    if major == 12:
        meta = scorer.paged_mqa_logits_schedule_meta(torch.ones(2, 1, dtype=I32))
        assert meta.shape == (0,) and meta.dtype == I32 and meta.device == cache.device
        native.assert_called_once()
        assert native.call_args.kwargs == {"max_context_len": 256}
        loader.assert_not_called()
        native.return_value = out.t()
        with pytest.raises((RuntimeError, ValueError)):
            scorer.deep_gemm_paged_mqa_logits(
                *native.call_args.args, scorer.PagedMqaLogitsPlan(2, 1, 32, 128, 2, 64, 1, 1, 64, 256), meta,
            )
    else:
        dg.get_paged_mqa_logits_metadata.assert_called_once()
        dg.fp8_paged_mqa_logits.assert_called_once()
        assert dg.fp8_paged_mqa_logits.call_args.args[1].dtype == torch.uint8
        loader.side_effect = RuntimeError("missing DeepGEMM")
        with pytest.raises(RuntimeError, match="missing DeepGEMM"):
            scorer.paged_mqa_logits_schedule_meta(torch.ones(2, 1, dtype=I32))


@pytest.mark.parametrize("limit", [True, False, 0, -1, float("nan"), float("inf"), -float("inf"), "1"])
def test_invalid_limit(limit):
    with pytest.raises(ValueError, match="swiglu_limit"):
        moe.sm120_grouped_fp8_moe(None, None, None, None, swiglu_limit=limit)


@pytest.mark.parametrize("m", [1, 257, 1025, 4097])
@pytest.mark.parametrize("kwargs,expected", [({}, 10.0), ({"swiglu_limit": None}, None),
                                             ({"swiglu_limit": 2.5}, 2.5)])
def test_limit_forwarding(monkeypatch, m, kwargs, expected):
    experts = SimpleNamespace(gate_up_proj=torch.empty(1, 256, 128, dtype=FP8),
                              down_proj=torch.empty(1, 128, 128, dtype=FP8))
    chunk = Mock(side_effect=lambda x, *args: x)
    monkeypatch.setattr(moe, "_run_chunk", chunk)
    moe.sm120_grouped_fp8_moe(torch.empty(m, 128, dtype=BF16), torch.ones(m, 1),
                              torch.zeros(m, 1, dtype=I32), experts, **kwargs)
    assert chunk.call_count == (m + 4095) // 4096
    assert all(call.args[-1] == expected for call in chunk.call_args_list)


@pytest.mark.parametrize("h", [1, 8, 12, 16, 17, 64, 128])
def test_mla_contract(h):
    q = torch.empty(0, 1, h, 512, dtype=BF16)
    r = torch.empty(0, 1, h, 64, dtype=BF16)
    kv = torch.empty(1, 64, 1, 576, dtype=BF16)
    table, lengths = torch.empty(0, 1, dtype=I32), torch.empty(0, dtype=I32)
    args = (q, r, kv, table, lengths, 0.125)
    out, lse = paged.triton_mla_paged_decode(*args)
    assert out.shape == q.shape and lse.shape == (0, h, 1)
    assert out.dtype == BF16 and lse.dtype == torch.float32
    if h > 16:
        with pytest.raises(ValueError, match="16"):
            paged.triton_mla_h8_decode(*args)
    with pytest.raises(ValueError, match="power"):
        paged.triton_mla_paged_decode(*args, num_splits=3)
    with pytest.raises(ValueError, match="int32"):
        paged.triton_mla_paged_decode(q, r, kv, table.long(), lengths, 0.125)
    out, lse = sparse.sm120_sparse_mla_forward(r, q, kv, table, lengths, 0.125, kv_format="bf16")
    assert out.shape == q.shape and lse.shape == (0, h)
    assert out.dtype == BF16 and lse.dtype == torch.float32
    assert sparse._num_splits(110, h, 2048, 32) == (2 if h <= 16 else 1)


def test_mqa_contracts():
    q = torch.empty(2, 32, 128, dtype=FP8)
    k = torch.empty(64, 128, dtype=FP8)
    scales, gates = torch.ones(64), torch.ones(2, 32)
    lens, table = torch.ones(2, dtype=I32), torch.zeros(2, 2, dtype=I32)
    cache = torch.empty(1, 64, 1, 132, dtype=torch.uint8)
    unaligned = torch.empty(cache.numel() + 1, dtype=torch.uint8)[1:].view_as(cache)
    for fn, args, kwargs, bad in [
        (mqa.sm120_paged_mqa_logits, [q[:, None], cache, gates, lens[:, None], table],
         dict(max_context_len=256),
         [(0, q.float()), (0, q[:, :12]), (0, q[..., :96]), (1, cache.float()),
          (1, unaligned), (1, cache[:, :32]), (2, gates.t()), (2, gates.half()),
          (3, lens.long()), (3, table), (4, table.t()), (4, table.long())]),
        (mqa.sm120_causal_mqa_logits, [q, (k, scales), gates, lens, lens],
         dict(max_seqlen_k=256),
         [(0, q[:, None]), (1, k), (1, (k.float(), scales)), (1, (k, scales.half())),
          (1, (k, scales[:-1])), (2, gates[:, ::2]), (3, lens.long()), (4, lens[:, None])]),
    ]:
        with pytest.raises(ValueError, match="CUDA"):
            fn(*args, **kwargs)
        with pytest.raises(ValueError, match="width"):
            fn(*args, **dict.fromkeys(kwargs, 0))
        for idx, value in bad:
            with pytest.raises((ValueError, TypeError)) as exc:
                fn(*args[:idx], value, *args[idx+1:], **kwargs)
            assert "CUDA" not in str(exc.value)


@sm120
@pytest.mark.parametrize("h,d", [(8, 32), (16, 64), (32, 128), (64, 128)])
def test_mqa_graph(h, d):
    torch.manual_seed(31)
    q = torch.randn(3, h, d, device="cuda").to(FP8)
    k = torch.randn(128, d, device="cuda").to(FP8)
    scales = torch.rand(128, device="cuda")
    gates = torch.randn(3, h, device="cuda")
    cache = torch.cat([k.view(torch.uint8).view(2, -1),
                       scales.view(torch.uint8).view(2, -1)], 1).view(2, 64, 1, d + 4)
    table = torch.tensor([[1, 0, 0], [-1, 2, 0], [0, 1, 0]], device="cuda", dtype=I32)[:, :2]
    lengths = torch.tensor([77, 70, 0], device="cuda", dtype=I32)
    starts = torch.tensor([3, 7, 99], device="cuda", dtype=I32)
    ends = torch.tensor([80, 128, 99], device="cuda", dtype=I32)

    def run():
        p = mqa.sm120_paged_mqa_logits(q[:, None], cache.view(FP8), gates, lengths[:, None],
                                       table, max_context_len=256)
        return p, *(mqa.sm120_causal_mqa_logits(q, (k, scales), gates, starts, ends,
                                                max_seqlen_k=83, clean_logits=clean)
                    for clean in (True, False))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p, c, raw = run()
    gates.mul_(0.5)
    graph.replay()
    ref = ((q.float() @ k.float().T).relu() * gates[..., None]).sum(1) * scales
    assert p.shape == (3, 256) and c.shape == raw.shape == (3, 83)
    assert all(t.is_contiguous() and t.dtype == torch.float32 for t in (p, c, raw))
    torch.testing.assert_close(p[0, :77], ref[0].roll(64)[:77], atol=2e-3, rtol=1e-4)
    assert (p[1, :70] == 0).all()
    for i, (start, n) in enumerate([(3, 77), (7, 83), (99, 0)]):
        for result in (raw, c):
            torch.testing.assert_close(result[i, :n], ref[i, start:start+n], atol=2e-3, rtol=1e-4)
        assert torch.isneginf(c[i, n:]).all()


@sm120
@pytest.mark.parametrize("h", [8, 12, 16, 17, 64, 128])
def test_mla_parity(h):
    torch.manual_seed(42)
    q = torch.randn(2, h, 512, device="cuda", dtype=BF16)
    r = torch.randn(2, h, 64, device="cuda", dtype=BF16)
    kv = torch.randn(2, 64, 576, device="cuda", dtype=BF16)
    table = torch.tensor([[1, 0], [0, 1]], device="cuda", dtype=I32)
    lens = torch.tensor([103, 0], device="cuda", dtype=I32)
    slots = torch.arange(128, device="cuda", dtype=I32).roll(64).repeat(2, 1)
    scale = 576 ** -0.5
    keys = kv.flip(0).flatten(0, 1)[:103].float()
    scores = torch.cat([q[0], r[0]], 1).float() @ keys.T * scale
    expected = scores.softmax(1) @ keys[:, :512]
    for out, lse in (
        paged.triton_mla_paged_decode(q, r, kv, table, lens, scale, num_splits=4),
        sparse.sm120_sparse_mla_forward(r[:, None], q[:, None], kv, slots, lens, scale, kv_format="bf16"),
    ):
        torch.testing.assert_close(out[0, 0].float(), expected, atol=0.006, rtol=0.015)
        torch.testing.assert_close(lse[0].reshape(h), scores.logsumexp(1), atol=1e-4, rtol=1e-4)
        assert (out[1] == 0).all() and torch.isneginf(lse[1]).all()


@sm120
@pytest.mark.parametrize("limit", [None, 10.0, 3.5])
def test_swiglu_quant(limit):
    pair = torch.full((16, 256), 12.0, device="cuda", dtype=BF16)
    pair[:, 128::2] = -14
    layout = torch.zeros(16, device="cuda", dtype=I32)
    q = torch.empty(16, 128, device="cuda", dtype=FP8)
    s = torch.empty(16, 1, device="cuda")
    moe._clamped_swiglu_fp8_quant_kernel[(16,)](
        pair, layout, q, s, N=128, GROUPS=1, LIMIT=limit, HAS_LIMIT=limit is not None,
        TILE=16, num_warps=2,
    )
    gate, up = pair.float().chunk(2, dim=1)
    if limit is not None:
        gate, up = gate.clamp_max(limit), up.clamp(-limit, limit)
    act = torch.nn.functional.silu(gate) * up
    ref_scale = act.abs().amax(1, keepdim=True) / 448
    torch.testing.assert_close(s, ref_scale)
    torch.testing.assert_close(q.float(), (act / ref_scale).to(FP8).float())


@sm120
@pytest.mark.parametrize("h", [8, 12, 17])
def test_sparse_fp8_partial_tile(h):
    torch.manual_seed(11)
    q = torch.randn(2, 1, h, 512, device="cuda", dtype=BF16)
    r = torch.randn(2, 1, h, 64, device="cuda", dtype=BF16)
    kv = torch.randn(67, 576, device="cuda", dtype=BF16)
    cache = sparse.pack_fp8_ds_mla(kv)
    slots = torch.arange(67, dtype=I32, device="cuda").repeat(2, 1)
    lens = torch.tensor([67, 39], dtype=I32, device="cuda")
    out, lse = sparse.sm120_sparse_mla_forward(r, q, cache, slots, lens, 0.04)
    scales = cache[:, 512:528].view(torch.float32)
    keys = cache[:, :512].view(FP8).float() * scales.repeat_interleave(128, dim=1)
    for i, n in enumerate([67, 39]):
        scores = (q[i, 0].float() @ keys[:n].T + r[i, 0].float() @ kv[:n, 512:].float().T) * 0.04
        torch.testing.assert_close(lse[i], scores.logsumexp(1), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(out[i, 0].float(), scores.softmax(1) @ keys[:n], atol=0.008, rtol=0.02)


@sm120
@pytest.mark.parametrize("limit", [None, 10.0])
def test_grouped_moe_parity(limit):
    # Identity projections and constant groups make both FP8 quantizations exact.
    eye = torch.eye(128, device="cuda")
    experts = SimpleNamespace(
        gate_up_proj=eye.repeat(2, 2, 1).to(FP8),
        gate_up_proj_scale_inv=torch.ones(2, 2, 1, device="cuda"),
        down_proj=eye.repeat(2, 1, 1).to(FP8),
        down_proj_scale_inv=torch.ones(2, 1, 1, device="cuda"),
    )
    x = torch.full((3, 128), 16.0, device="cuda", dtype=BF16)
    ids = torch.tensor([[0, 1], [1, 0], [0, 1]], device="cuda", dtype=I32)
    weights = torch.tensor([[0.25, 0.75]], device="cuda").repeat(3, 1)
    out = moe.sm120_grouped_fp8_moe(x, weights, ids, experts, swiglu_limit=limit)
    value = x.float() if limit is None else x.float().clamp_max(limit)
    torch.testing.assert_close(out, (torch.nn.functional.silu(value) * value).to(BF16))
