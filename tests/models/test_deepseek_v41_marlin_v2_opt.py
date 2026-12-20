"""Marlin v2 tile contracts, grouped split reductions and V4.1 EP8 parity."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import serving_fp4_moe as moe
from batchgen.ops.moe import marlin_grouped_moe as marlin


@pytest.mark.parametrize(
    "variant,tile,plain,fused",
    [
        (0, (1, 16), (5, 107520), (4, 94464)),
        (1, (2, 16), (4, 102400), (3, 93696)),
        (2, (2, 8), (6, 101376), (6, 110080)),
        (3, (1, 8), (8, 102400), (8, 106752)),
        (4, (1, 4), (6, 50688), (6, 52992)),
        (5, (1, 8), (4, 51200), (4, 55552)),
    ],
)
def test_layout(variant, tile, plain, fused):
    assert marlin.MXFP4_V2_VARIANTS[variant] == tile
    for flag, expected in enumerate((plain, fused)):
        assert marlin.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected
        if marlin.is_marlin_mxfp4_available(2):
            assert marlin._module.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected


@pytest.mark.parametrize("variant", [-1, 6, 1.5, True])
def test_invalid_variant(variant):
    with pytest.raises(ValueError, match="variant"):
        marlin.marlin_mxfp4_v2_launch_config(variant)
    with pytest.raises(ValueError, match="multiple"):
        marlin._check_v2_variant(4, 96)


@pytest.mark.parametrize("tokens", [1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128])
def test_policy_and_workspace(tokens):
    for experts, lanes in ((48, 6), (16, 3)):
        routes = tokens * lanes
        if routes <= 24:
            expected = (4, 4, 1)
        elif routes <= 192:
            expected = (4, 2, 1)
        else:
            expected = (0, 1, 1)
        assert moe._sm90_launch_policy(tokens, experts) == expected
        for splits, n, k in ((expected[1], 4608, 5120), (expected[2], 5120, 2304)):
            a = torch.empty(tokens * lanes, k, dtype=torch.bfloat16)
            p = torch.empty(splits, len(a), n) if splits > 1 else None
            marlin._check_v2_split(a, splits, p, n, k, experts, experts)
    for experts in (384, 128):
        assert moe._sm90_launch_policy(tokens, experts) == (2 if tokens <= 4 else 0, 1, 1)


def test_active_contract():
    a = torch.empty(1, 512, dtype=torch.bfloat16)
    ids = torch.arange(16, dtype=torch.int32)
    count = ids[:1]
    marlin._check_v2_active(a, 16, 32, None, None)
    marlin._check_v2_active(a, 16, 16, ids, count)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.marlin_v2_compact_active_experts(ids)
    with pytest.raises(ValueError, match="active"):
        marlin._check_v2_active(a, 16, 32, ids, count)
    for bad_ids, bad_count in (
        (None, count), (ids, None), (ids.long(), count), (ids, count.long()),
        (ids[:-1], count), (ids, ids[:2]), (ids[:, None], count), (ids, count[0]),
        (ids.repeat(2)[::2], count), (ids.to("meta"), count), (ids, count.to("meta")),
    ):
        with pytest.raises(ValueError, match="active"):
            marlin._check_v2_active(a, 16, 16, bad_ids, bad_count)


def test_invalid_workspace():
    a = torch.empty(6, 512, dtype=torch.bfloat16)
    p = torch.empty(2, 6, 256)
    for splits, invalid in ((0, None), (5, None), (1, p), (2, None), (2, p.half()),
                            (2, p[:, :3]), (2, p.transpose(1, 2)), (2.0, p)):
        with pytest.raises(ValueError):
            marlin._check_v2_split(a, splits, invalid, 256, 512, 16, 16)
    with pytest.raises(ValueError):
        marlin._check_v2_split(a, 2, p, 256, 512, 16, 32)


def test_grouped_weights_and_foreign_tail():
    ids = torch.tensor([[5, -1, 0], [16, 2, 5]])
    routes = torch.tensor([[1., 2., 3.], [4., 0., 6.]])
    live = (ids >= 0) & (ids < 16) & (routes != 0)
    ptr, slots, _, capacity, _ = moe._route_layout(ids, 16, False, live=live)
    assert capacity == 6 and ptr[-1] == 3
    grouped = torch.zeros(capacity).scatter_(0, slots, routes.flatten())
    assert grouped[:3].tolist() == [3., 1., 6.]
    assert torch.equal(slots.view_as(ids) < ptr[-1], live)


def test_humming_detection(monkeypatch):
    def fused(*, use_wfp4afp8_humming):
        pass

    name = "flashinfer.fused_moe"
    monkeypatch.setitem(sys.modules, name, None)
    assert moe._sm90_humming_ops() is None
    activation = SimpleNamespace(Swiglu=1)
    module = SimpleNamespace(cutlass_fused_moe=fused, ActivationType=activation)
    monkeypatch.setitem(sys.modules, name, module)
    assert moe._sm90_humming_ops() is None
    module.preprocess_moe_weights_for_sm90_mixed_gemm_humming = prep = Mock()
    assert moe._sm90_humming_ops() == (fused, prep, activation)
    module.cutlass_fused_moe = lambda input: None
    assert moe._sm90_humming_ops() is None
    module.cutlass_fused_moe = fused
    del module.ActivationType
    assert moe._sm90_humming_ops() is None


@pytest.fixture
def humming_layer(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    cls = moe.DeepSeekV41FP4MoEBackend
    layer = cls.__new__(cls)
    layer.device = torch.device("cpu")
    layer._native_mx = layer._sm120 = False
    layer.experts, layer.top_k = 16, 3
    layer._humming_ops = Mock(), Mock(), SimpleNamespace(Swiglu=7)
    layer._humming = tuple(torch.tensor(i) for i in range(8))
    return layer


def test_humming_owned_order(monkeypatch, humming_layer):
    monkeypatch.setattr(moe, "_sm90_deepgemm_grouped_fp8", lambda: None)
    events = []

    def preprocess(w, s):
        events.append("humming")
        return w.clone(), s.clone(), s.float()

    def pack(self, w, s, owned):
        assert owned
        events.append("marlin")
        return w.zero_(), s.zero_()

    cls = type(humming_layer)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda _: 4096)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(moe, "_fp4_backend", Mock())
    monkeypatch.setattr(moe, "_sm90_humming_ops", lambda: humming_layer._humming_ops)
    humming_layer._humming_ops[1].side_effect = preprocess
    monkeypatch.setattr(cls, "_pack_projection", pack)
    shapes = [(4608, 2560), (4608, 160), (5120, 1152), (5120, 72)]
    with torch.device("meta"):
        layer = cls.from_packed(*(torch.empty(16, *s, dtype=torch.uint8) for s in shapes))
    assert layer._humming is not None
    assert events == ["humming", "humming", "marlin", "marlin"]
    events.clear()
    with torch.device("meta"):
        streamed = cls.from_packed(
            *(torch.empty(384, *s, dtype=torch.uint8) for s in shapes),
            prepare_humming=False,
        )
    assert streamed._humming is None
    assert events == ["marlin", "marlin"]


def test_deepgemm_probe(monkeypatch):
    probe = moe._sm90_deepgemm_grouped_fp8
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    assert probe() is None
    op = Mock()
    module = SimpleNamespace(m_grouped_fp8_gemm_nt_contiguous=op)
    monkeypatch.setitem(sys.modules, "deep_gemm", module)
    assert probe() is op
    module.m_grouped_fp8_gemm_nt_contiguous = None
    assert probe() is None


@pytest.fixture
def fp8_ops(monkeypatch):
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (9, 0))
    monkeypatch.setattr(moe, "_fp4_backend", Mock())
    monkeypatch.setattr(moe, "_sm90_humming_ops", lambda: None)
    gemm = Mock()
    monkeypatch.setattr(moe, "_sm90_deepgemm_grouped_fp8", lambda: gemm)
    ops = SimpleNamespace(
        dsv41_mxfp4_to_fp8_128x128=Mock(side_effect=lambda w, s: (w, s)),
        dsv41_moe_gather_quant_fp8_1x128=Mock(),
        dsv41_moe_swiglu_clamp_quant_fp8_1x128=Mock(),
        dsv41_moe_reduce=Mock(),
    )
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8", ops)
    return ops, gemm


def _bind_mock(monkeypatch, experts=384, owned=True, humming=False):
    cls = moe.DeepSeekV41FP4MoEBackend
    layer = cls.__new__(cls)
    layer._pack_projection = Mock(side_effect=lambda w, s, owned: (w, s))
    shapes = [(4608, 2560), (4608, 160), (5120, 1152), (5120, 72)]
    with monkeypatch.context() as patch, torch.device("meta"):
        patch.setattr(torch.Tensor, "is_cuda", True)
        patch.setattr(torch.Tensor, "data_ptr", lambda _: 4096)
        raw = [torch.empty(experts, *s, dtype=torch.uint8) for s in shapes]
        layer._bind(*raw, owned=owned, prepare_humming=humming)
    return layer


@pytest.mark.parametrize("major,experts,owned,humming", [
    (10, 384, True, False), (9, 384, False, False),
    (9, 384, True, True), (9, 48, True, False), (9, 128, True, False),
])
def test_deepgemm_exclusions(monkeypatch, fp8_ops, major, experts, owned, humming):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (major, 0))
    layer = _bind_mock(monkeypatch, experts, owned, humming)
    assert layer._raw_prefill is None
    assert layer._pack_projection.call_count == 2


def test_deepgemm_streamed(monkeypatch, fp8_ops):
    ops, gemm = fp8_ops
    layer = _bind_mock(monkeypatch)
    layer._pack_projection.assert_not_called()
    assert layer._raw_prefill is not None
    layer.device = torch.device("cpu")
    raw = tuple(torch.full((1, 2, 1), i, dtype=torch.uint8) for i in range(4))
    layer._raw_prefill = raw
    layer._project = Mock(return_value=torch.zeros(6, 5120, dtype=torch.bfloat16))
    x = torch.zeros(256, 5120, dtype=torch.bfloat16)
    ids = torch.arange(6).expand(256, 6)
    weights = torch.rand(256, 6)
    for _ in range(2):
        layer(x[:1], ids[:1], weights[:1], return_lanes=True)
    assert layer._pack_projection.call_count == 2
    assert all(not c.args[2] for c in layer._pack_projection.call_args_list)
    ops.dsv41_mxfp4_to_fp8_128x128.assert_not_called()
    for _ in range(2):
        assert layer(x, ids, weights) is ops.dsv41_moe_reduce.return_value
    assert ops.dsv41_mxfp4_to_fp8_128x128.call_count == 2
    assert all((v == i).all() for i, v in enumerate(raw))
    assert gemm.call_count == 4
    dst = ops.dsv41_moe_gather_quant_fp8_1x128.call_args.args[1]
    indices = gemm.call_args.args[3]
    assert indices.dtype == torch.int32 and (indices >= 0).sum() == ids.numel()
    assert torch.equal(indices[dst], ids.flatten())
    grouped = ops.dsv41_moe_swiglu_clamp_quant_fp8_1x128.call_args.kwargs["grouped_weights"]
    assert torch.equal(grouped[dst], weights.flatten())
    layer.restore_layout()
    assert layer._gate_up is layer._down is layer._fp8_prefill is None
    layer(x, ids, weights)
    assert ops.dsv41_mxfp4_to_fp8_128x128.call_count == 4


def test_deepgemm_prewarm(fp8_ops):
    ops, gemm = fp8_ops
    moe.prewarm_sm90_prefill_deepgemm("meta")
    assert ops.dsv41_mxfp4_to_fp8_128x128.call_count == 2
    ops.dsv41_moe_gather_quant_fp8_1x128.assert_called_once()
    ops.dsv41_moe_swiglu_clamp_quant_fp8_1x128.assert_called_once()
    assert [c.args[1][0].shape for c in gemm.call_args_list] == [
        (1, 4608, 2560), (1, 5120, 1152),
    ]
    assert all(c.kwargs == {"recipe": (1, 128, 128)} for c in gemm.call_args_list)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_deepgemm_quant_layout():
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    from batchgen_kernels.triton.dsv41_mxfp8 import (
        dsv41_moe_gather_quant_fp8_1x128,
        dsv41_moe_swiglu_clamp_quant_fp8_1x128,
        dsv41_mxfp4_to_fp8_128x128,
    )

    w = torch.full((2, 128, 128), 0xF2, dtype=torch.uint8, device="cuda")
    s = w.new_full((2, 128, 8), 127)
    s[1, :, 4:] = 128
    s[0, :, :4] = 255
    q, sf = dsv41_mxfp4_to_fp8_128x128(w, s)
    assert sf.shape == (2, 1, 2) and sf.is_contiguous()
    assert torch.isfinite(sf).all() and not q[0, :, :128].float().any()
    torch.testing.assert_close(sf[1, 0], torch.tensor([6., 12.], device="cuda") / 448)
    assert q[1, 0, :2].float().tolist() == [72., -448.]
    x = torch.ones((1, 256), device="cuda", dtype=torch.bfloat16)
    dst = torch.tensor([128], device="cuda")
    q, sf = dsv41_moe_gather_quant_fp8_1x128(x, dst, x.new_ones(1), 256, 256, 1)
    assert sf.stride() == (1, 256)
    assert not sf[:128].any() and not q[:128].float().any()
    assert (q[128].float() == 448).all()
    indices = w.new_full((256,), -1, dtype=torch.int32)
    indices[128] = 1
    pair = x.new_full((256, 512), float("nan"))
    pair[128, :256] = 15
    pair[128, 256:] = -20
    q, sf = dsv41_moe_swiglu_clamp_quant_fp8_1x128(pair, indices)
    assert sf.stride() == (1, 256)
    assert not sf[:128].any() and not q[:128].float().any()
    torch.testing.assert_close(sf[128], sf.new_full((2,), 100 / 448))
    assert (q[128].float() == -448).all()


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="requires SM90",
)
def test_deepgemm_reference():
    if moe._sm90_deepgemm_grouped_fp8() is None:
        pytest.skip("DeepGEMM unavailable")
    rng = torch.Generator().manual_seed(41)
    w1, w2, w3 = [torch.randint(256, (3, 256, 128), dtype=torch.uint8, generator=rng)
                  for _ in range(3)]
    s1, s2, s3 = [torch.randint(121, 125, (3, 256, 8), dtype=torch.uint8, generator=rng)
                  for _ in range(3)]
    x = torch.randn(256, 256, generator=rng).bfloat16()
    ids = torch.rand(256, 3, generator=rng).topk(2).indices
    weights = torch.rand(256, 2, generator=rng)
    expected = moe.reference_eager_fp4_moe(x, ids, weights, w1, s1, w2, s2, w3, s3)
    layer = moe.DeepSeekV41FP4MoEBackend.__new__(moe.DeepSeekV41FP4MoEBackend)
    layer.experts, layer.top_k = 3, 2
    raw = (torch.cat((w1, w3), 1), torch.cat((s1, s3), 1), w2, s2)
    layer._raw_prefill = tuple(t.cuda() for t in raw)
    actual = layer._forward_sm90_deepgemm(x.cuda(), ids.cuda(), weights.cuda()).cpu()
    assert all(torch.equal(t.cpu(), orig) for t, orig in zip(layer._raw_prefill, raw))
    assert F.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0) > .98
    assert (actual.float() - expected.float()).norm() < .2 * expected.float().norm()


def test_humming_restore(humming_layer):
    layer = humming_layer
    layer._humming = None
    layer._humming_ops[1].side_effect = lambda w, s: (w.clone(), s.clone(), s.float())
    raw = [torch.arange(16, dtype=torch.uint8).view(1, 4, 4) + i for i in range(4)]
    layer._gate_up, layer._down = raw[:2], raw[2:]
    layer._prepare_sm90_humming(*raw)
    original = layer._humming
    pointers = [t.data_ptr() for t in original]

    def check():
        w, s, r, a, w2, s2, r2, limit = layer._humming
        assert torch.equal(w, raw[0].roll(2, 1)) and torch.equal(w2, raw[2])
        assert s.dtype == s2.dtype == torch.int32
        assert torch.equal(s.view(torch.uint8), raw[1].roll(2, 1))
        assert torch.equal(s2.view(torch.uint8), raw[3])
        assert torch.equal(r, raw[1].roll(2, 1).float() * 64)
        assert torch.equal(r2, raw[3].float() * 64)
        assert a.shape == () and a == 1
        assert torch.equal(limit, torch.full((16,), 10.0))

    check()
    layer._humming_ops[1].reset_mock()
    layer._pack_projection = Mock(side_effect=lambda w, s, owned: (w.zero_(), s.zero_()))
    raw = [t.clone() for t in raw]
    layer.restore_layout()
    layer._humming_ops[1].assert_not_called()
    assert layer._pack_projection.call_count == 2
    assert layer._humming is original
    assert [t.data_ptr() for t in layer._humming] == pointers
    check()


@pytest.mark.parametrize("experts,k,ep", [(16, 3, 8), (48, 6, 8), (128, 3, 1), (384, 6, 1)])
def test_humming_dispatch(humming_layer, experts, k, ep):
    layer = humming_layer
    layer.experts, layer.top_k = experts, k
    x = torch.empty(17, 5120, dtype=torch.bfloat16)
    ids = torch.arange(k).repeat(17, 1)
    weights = torch.ones(17, k)
    weights[0, 0] = 0
    expected = ids.int()
    if ep == 8:
        ids[0, 1:3] = torch.tensor([-1, experts + 2])
        expected[0, :3] = experts
    out = layer(x, ids, weights)
    # Callers running under torch.no_grad() (e.g. routed_tp_ep8) update out in-place.
    out.zero_()
    args = layer._humming_ops[0].call_args.kwargs
    assert args["output"] is out and args["input"] is x
    assert (args["ep_size"], args["ep_rank"]) == (ep, 0)
    selected = args["token_selected_experts"]
    assert selected.dtype == torch.int32 and selected.is_contiguous()
    assert torch.equal(selected, expected)
    assert args["token_final_scales"] is weights
    assert args["use_wfp4afp8_humming"] and args["use_fused_finalize"]
    assert args["use_w4_group_scaling"] and args["activation_type"] == 7
    assert args["tune_max_num_tokens"] == 128
    assert args["quant_scales"] == [layer._humming[i] for i in (1, 2, 3, 5, 6)]
    assert args["swiglu_limit"] is layer._humming[7]


def test_humming_premasked_output(humming_layer):
    x = torch.zeros(16, 5120, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 0]], dtype=torch.int32).repeat(16, 1)
    weights = torch.tensor([[1., 1., 0.]]).repeat(16, 1)
    out = torch.empty_like(x)
    assert humming_layer(x, ids, weights, out=out, premasked=True) is out
    args = humming_layer._humming_ops[0].call_args.kwargs
    assert args["output"] is out
    assert torch.equal(args["token_selected_experts"], ids.masked_fill(weights == 0, 16))
    for invalid in (x, out.float(), out[:-1], out.to("meta")):
        with pytest.raises(ValueError, match="output"):
            humming_layer(x, ids, weights, out=invalid)
    with pytest.raises(ValueError, match="output"):
        humming_layer(x, ids, weights, out=out, return_lanes=True)


def test_resume_synchronizes_after_restore(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash.wrappers import (
        ResidentExperts,
    )

    events = []
    store = ResidentExperts.__new__(ResidentExperts)
    store.device = torch.device("cuda:0")
    store.arena = SimpleNamespace(is_mapped=False, map=lambda: events.append("map"))
    store.copies = []
    store.backends = [SimpleNamespace(restore_layout=lambda: events.append("restore"))] * 2
    monkeypatch.setattr(torch.cuda, "synchronize", events.append)
    store.resume()
    store.arena.is_mapped = True
    store.resume()
    assert events == ["map", "restore", "restore", store.device]


@pytest.mark.parametrize("batch,lanes", [(1, False), (15, False), (16, True), (128, True)])
def test_humming_keeps_marlin(monkeypatch, humming_layer, batch, lanes):
    layer = humming_layer
    layer.experts = 128
    layer._gate_up = layer._down = None
    layer._project = Mock(return_value=torch.zeros(batch * 3, 5120, dtype=torch.bfloat16))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8",
                        SimpleNamespace(dsv41_moe_reduce_kernel=MagicMock()))
    x = torch.empty(batch, 5120, dtype=torch.bfloat16)
    layer(x, torch.arange(3).repeat(batch, 1), torch.ones(batch, 3), return_lanes=lanes)
    assert layer._project.call_count == 2
    layer._humming_ops[0].assert_not_called()


def test_humming_prewarm(monkeypatch, humming_layer):
    from copy import copy

    monkeypatch.setattr(moe, "_HUMMING_TUNED_KEYS", set())
    tune = MagicMock()
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", SimpleNamespace(autotune=tune))
    first = humming_layer
    second = copy(first)
    skipped = copy(first)
    skipped._humming = None
    skipped.prewarm_humming(64)
    tune.assert_not_called()
    first.prewarm_humming(64)
    second.prewarm_humming(64)
    assert first._humming_tune_max == second._humming_tune_max == 64
    tune.assert_called_once_with(True)
    tune.return_value.__enter__.assert_called_once()
    fused = first._humming_ops[0]
    fused.assert_called_once()
    args = fused.call_args.kwargs
    assert args["input"].shape == (64, 5120) and args["input"].dtype == torch.bfloat16
    assert args["tune_max_num_tokens"] == 64 and args["ep_size"] == 8
    assert moe._HUMMING_TUNED_KEYS == {(first.device, 16, 3, 64)}
    first.prewarm_humming()
    assert fused.call_count == 2


sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9
    or not marlin.is_marlin_mxfp4_available(2),
    reason="requires SM90 and the Marlin v2 extension",
)


def test_sm90_wrapper_validation():
    a = torch.empty(3, 32, dtype=torch.float8_e4m3fn)
    s = torch.empty(3, 1, dtype=torch.uint8)
    w = torch.empty(32, 32, dtype=a.dtype)
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.dsv41_sm90_mxfp8_gemv(a, s, w, s[:1])
    with pytest.raises(ValueError, match="scales"):
        marlin.dsv41_sm90_mxfp8_gemv(a, s, w, s)
    with pytest.raises(TypeError, match="E4M3FN"):
        marlin.dsv41_sm90_mxfp8_gemv(x, s[:1], w, s[:1])


def test_direct_output_validation():
    a = torch.empty(6, 512, dtype=torch.bfloat16)
    out = a.new_empty(6, 256)
    empty = torch.empty(0, dtype=torch.int64)
    args = (a, empty, empty, empty, empty, empty, 16, 256, 512, empty, 16, 1, 1)
    unaligned = a.new_empty(out.numel() + 1)[1:].view_as(out)
    for bad in (out.float(), out[:5], out[:, :128].contiguous(), out.flatten(),
                a[:, ::2], unaligned, out.to("meta")):
        with pytest.raises(ValueError, match="output"):
            marlin.marlin_grouped_m16_mxfp4_v2(*args, output=bad)
    for splits in (1, 2):
        with pytest.raises(ValueError, match="output"):
            marlin.marlin_grouped_m16_mxfp4_v2(
                *args, output=out, partials=torch.empty(2, 6, 256), split_k=splits,
            )


def test_premasked_tp(monkeypatch):
    from batchgen.models.deepseek.deepseekv41_flash import serving_ep8 as ep

    x = torch.zeros(1, 5120, dtype=torch.bfloat16)
    ids = torch.tensor([[15, 18, 32]])
    weights = torch.ones(1, 3)
    backend = Mock(experts=16, supports_premasked=True, return_value=x)
    monkeypatch.setattr(ep, "all_reduce_tp", Mock(return_value=x))
    ep.routed_tp_ep8(x, ids, weights, backend, SimpleNamespace(rank=1))
    _, local, masked = backend.call_args.args
    assert backend.call_args.kwargs == {"return_lanes": False, "premasked": True}
    assert local.tolist() == [[0, 2, 0]]
    assert masked.tolist() == [[0., 1., 0.]]

    layer = moe.DeepSeekV41FP4MoEBackend.__new__(moe.DeepSeekV41FP4MoEBackend)
    layer.device, layer.experts, layer.top_k = x.device, 16, 3
    layer._sm120 = True
    layer._gate_up = layer._down = layer._gemm = None
    project = Mock(return_value=x)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    monkeypatch.setattr(moe, "_run_sm120_once", project)
    layer(x, local, masked, premasked=True)
    assert project.call_args.args[3] is masked
    layer(x, ids - 16, weights)
    assert torch.equal(project.call_args.args[3], masked)



@sm90
@pytest.mark.parametrize("experts", [16, 48, 384, 417])
def test_compaction(experts):
    counts = torch.arange(experts, dtype=torch.int32, device="cuda") % 5 - 1
    for values in (counts, torch.zeros_like(counts)):
        ids, count = marlin.marlin_v2_compact_active_experts(values)
        expected = torch.where(values > 0)[0].int()
        assert ids.shape == (experts,) and count.shape == (1,)
        assert ids.dtype == count.dtype == torch.int32
        assert count.item() == len(expected)
        assert torch.equal(ids[:len(expected)], expected)


@sm90
@pytest.mark.parametrize("batch", [1, 4, 8, 16, 32])
def test_split_gemm_and_reductions(batch):
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_moe_quantize_kernel

    torch.manual_seed(batch)
    e, n, k = 16, 256, 18 * 128
    ids = torch.tensor([[7, 0, -1]], device="cuda").repeat(batch, 1)
    routes = torch.rand(ids.shape, device="cuda")
    ptr, slots, _, capacity, _ = moe._route_layout(ids, e, False, live=ids >= 0)
    counts = ptr.diff()
    a = torch.randint(-2, 3, (capacity, k), device="cuda").bfloat16()
    w, scales = pack_marlin(
        torch.randint(256, (e, n, k // 2), device="cuda", dtype=torch.uint8),
        torch.randint(121, 128, (e, n, k // 32), device="cuda", dtype=torch.uint8),
    )
    wp, sp = moe._expert_ptrs(w), moe._expert_ptrs(scales)

    active = marlin.marlin_v2_compact_active_experts(counts)

    def run(variant, splits, schedule=(None, None)):
        out = a.new_empty((capacity, n))
        cp = ptr[:-1].long() * (2 * n) + out.data_ptr()
        p = a.new_empty((splits, capacity, n), dtype=torch.float32) if splits > 1 else None
        marlin.marlin_grouped_m16_mxfp4_v2(
            a, wp, cp, sp, ptr[:-1], counts, e, n, k, ptr.new_empty(0), e, 1,
            (batch + 15) // 16, variant=variant, split_k=splits, partials=p,
            active_experts=schedule[0], active_count=schedule[1],
        )
        if p is not None:
            out = marlin.marlin_v2_splitk_reduce_bf16(p, ptr[-1])
        return out[:2 * batch], p

    baseline, _ = run(0, 1)
    gate, up = baseline.float().chunk(2, dim=1)
    weights = routes.flatten()[slots.argsort()[:2 * batch]]
    expected = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10) * weights[:, None]
    for variant in (3, 4, 5, 6, 7):
        for splits in (1, 2, 4):
            actual, p = run(variant, splits, active)
            assert torch.equal(actual, baseline)
            assert torch.equal(run(variant, splits)[0], actual)
            if p is not None:
                fused = marlin.marlin_v2_splitk_reduce_swiglu_clamp(p, ptr[-1], slots, routes)
                torch.testing.assert_close(fused[:2 * batch], expected.bfloat16())
                rounded = marlin.marlin_v2_splitk_reduce_swiglu_clamp(
                    p, ptr[-1], slots, routes, round_fp8=True)
                reference = torch.empty_like(fused)
                dsv41_moe_quantize_kernel[(capacity, 1)](
                    fused, torch.arange(capacity, device="cuda"), None, routes, reference,
                    None, ptr[-1], n // 2, 1, 4, False, False,
                )
                assert torch.equal(rounded[:2 * batch], reference[:2 * batch])


@sm90
def test_persistent_grid_reuses_shared_memory():
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin

    # 288 live experts x 2 N tiles exceeds the 528-CTA grid even without splits.
    e, n, k = 384, 256, 512
    counts = (torch.arange(e, device="cuda") % 4 != 0).int()
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    ids, count = marlin.marlin_v2_compact_active_experts(counts)
    a = torch.randint(-2, 3, (288, k), device="cuda").bfloat16()
    w, s = pack_marlin(
        torch.randint(256, (e, n, k // 2), device="cuda", dtype=torch.uint8),
        torch.full((e, n, k // 32), 127, device="cuda", dtype=torch.uint8),
    )
    wp, sp = moe._expert_ptrs(w), moe._expert_ptrs(s)
    for splits in (1, 2, 4):
        results = []
        for active, size in ((None, None), (ids, count)):
            out = a.new_empty((len(a), n))
            cp = starts.long() * (2 * n) + out.data_ptr()
            p = torch.empty(splits, len(a), n, device="cuda") if splits > 1 else None
            marlin.marlin_grouped_m16_mxfp4_v2(
                a, wp, cp, sp, starts, counts, e, n, k, starts.new_empty(0), e, 1, 1,
                variant=5, split_k=splits, partials=p, active_experts=active, active_count=size,
            )
            results.append(out if p is None else p)
            if splits == 1:
                direct = torch.empty_like(out)
                marlin.marlin_grouped_m16_mxfp4_v2(
                    a, wp, cp[:0], sp, starts, counts, e, n, k, starts.new_empty(0), e, 1, 1,
                    variant=5, active_experts=active, active_count=size, output=direct,
                )
                assert torch.equal(direct, out)
        assert torch.equal(*results)


@sm90
@pytest.mark.parametrize("experts,top_k", [(16, 3), (48, 6)])
def test_serving_ep8(monkeypatch, experts, top_k):
    # Exact lane sums exercise Marlin even when FlashInfer is installed.
    monkeypatch.setattr(moe, "_sm90_humming_ops", lambda: None)
    # Embed a 32-channel oracle in the final group of each full-size projection.
    # All other channels are zero, so independent group quantization is unchanged.
    torch.manual_seed(experts)
    small, full = [], []
    for n, k in ((2304, 5120), (5120, 2304), (2304, 5120)):
        w = torch.randint(256, (experts, 32, 16), dtype=torch.uint8)
        s = torch.randint(124, 128, (experts, 32, 1), dtype=torch.uint8)
        small.extend((w, s))
        padded = torch.zeros(experts, n, k // 2, device="cuda", dtype=torch.uint8)
        scale = torch.full((experts, n, k // 32), 127, device="cuda", dtype=torch.uint8)
        padded[:, -32:, -16:] = w.cuda()
        scale[:, -32:, -1:] = s.cuda()
        full.extend((padded, scale))
    layer = moe.DeepSeekV41FP4MoEBackend(*full)
    assert len(layer._gate_up) == len(layer._down) == 4
    # Simulate a fresh checkpoint DMA before restoring the captured layout.
    for matrix, raw in ((layer._gate_up, (torch.cat(full[::4], 1), torch.cat(full[1::4], 1))),
                        (layer._down, full[2:4])):
        for dst, src in zip(matrix[:2], raw, strict=True):
            dst.copy_(src)
    layer.restore_layout()
    batches = (1, 4, 5, 6, 7, 8, 16, 32, 64, 128)
    for batch in batches + ((768,) if experts == 16 else ()):
        x = torch.randint(-2, 3, (batch, 32)).bfloat16()
        ids = torch.full((batch, top_k), experts, dtype=torch.long)
        ids[:, :3] = torch.tensor([7, -1, 0])
        routes = torch.rand(batch, top_k)
        routes[1::2, 0] = 0
        expected = moe.reference_eager_fp4_moe(x, ids, routes, *small)
        args = F.pad(x.cuda(), (5088, 0)), ids.cuda(), routes.cuda()
        actual = layer(*args)
        foreign = (args[1] < 0) | (args[1] >= experts)
        masked = layer(args[0], args[1].masked_fill(foreign, 0),
                       args[2].masked_fill(foreign, 0), premasked=True)
        assert torch.equal(actual, masked)
        lanes = layer(*args, return_lanes=True)
        torch.testing.assert_close(actual.cpu(), F.pad(expected, (5088, 0)), atol=3e-2, rtol=3e-2)
        assert torch.equal(lanes.float().sum(1).bfloat16(), actual)
        assert not lanes.cpu()[(ids < 0) | (ids >= experts) | (routes == 0)].any()

        # Capture after warmup. Replay must consume new device counts even
        # when no expert writes output and the workspace holds old data.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = layer(*args, return_lanes=True)
        graph.replay()
        assert torch.equal(replayed, lanes)
        args[2].zero_()
        graph.replay()
        assert not replayed.any()
        args[2].copy_(routes)
        graph.replay()
        assert torch.equal(replayed, lanes)
