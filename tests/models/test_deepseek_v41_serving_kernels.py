"""CPU numerical oracles and CUDA launch contracts for V4.1 Flash."""

import ast
import re
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import (
    serving_engram as engram,
)
from batchgen.models.deepseek.deepseekv41_flash import (
    serving_fp4_moe as moe,
)
from batchgen.models.deepseek.deepseekv41_flash import (
    serving_hc as hc,
)
from batchgen.models.deepseek.deepseekv41_flash import (
    serving_mxfp8 as mx,
)
from tests.unit.test_ue8m0_quantization import (
    Kernel,
    Language,
    Value,
    functions,
)

_E4 = torch.float8_e4m3fn
_E8 = torch.float8_e8m0fnu
_FP4 = torch.float4_e2m1fn_x2
_BF = torch.bfloat16
_TRITON = "batchgen_kernels.triton.dsv41_mxfp8"
_MARLIN = "batchgen.ops.moe.marlin_grouped_moe"
_SM120 = moe.__package__ + ".serving_sm120"
_KERNELS = Path(__file__).resolve().parents[2] / "batchgen_kernels" / "triton"


@pytest.fixture
def cpu_mx():
    """Run actual Triton expressions on the existing CPU pointer simulator."""
    tl = Language()
    tl.float8e4nv, tl.int32 = _E4, np.int32
    tl.cdiv = lambda x, y: (x + y - 1) // y
    tl.trans = lambda x: x.T
    tl.dot = lambda a, b, out_dtype: Value(a @ b).to(out_dtype)
    tl.sigmoid = lambda x: Value(1 / (1 + np.exp(-x)))
    tl.static_range = range
    ns = {"tl": tl}
    functions(_KERNELS / "ue8m0.py", ["ue8m0_scale"], ns)
    names = [f"dsv41_{name}_kernel" for name in _SIGNATURES["mxfp8"]]
    functions(
        _KERNELS / "dsv41_mxfp8.py",
        ["_quantize_groups", "decode_ue8m0_bytes", *names],
        ns,
    )
    return {name: Kernel(ns[name], tl) for name in names}


def _quantize(x):
    blocks = x.float().unflatten(-1, (-1, 32))
    peak = blocks.abs().amax(-1).clamp_min(1e-4)
    scale = torch.exp2(torch.log2(peak / 448.0).ceil())
    data = (blocks / scale[..., None]).clamp(-448, 448).to(_E4)
    return data.flatten(-2), scale


def test_quantizer_exponents_at_floor_and_power_boundaries():
    peak = torch.tensor(
        [0, 1e-9, -1e-4, 448 * 2**-22, 224, 448, -452, 896, -904, 1792]
    )
    x = torch.zeros(2, 5, 32)
    x[:, :, -1] = peak.reshape(2, 5)
    x = x.flatten(1).bfloat16()
    q, scale = mx.reference_act_quant_fp8_ue8m0(x)
    assert q.dtype == _E4 and scale.dtype == _E8
    assert scale.view(torch.uint8).tolist() == [
        [105, 105, 105, 105, 126],
        [127, 128, 128, 129, 129],
    ]
    # A float32 neighbor distinguishes an exact power from a rounded log2.
    x = torch.zeros(2, 32)
    x[:, 0] = torch.tensor(
        [448.0, torch.nextafter(torch.tensor(448.0), torch.tensor(449.0))]
    )
    _, scale = mx.reference_act_quant_fp8_ue8m0(x)
    assert scale.float().flatten().tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="divisible"):
        mx.reference_act_quant_fp8_ue8m0(torch.zeros(1, 33))
    with pytest.raises(RuntimeError, match="finite"):
        mx.reference_act_quant_fp8_ue8m0(torch.full((1, 32), torch.nan))


def test_fp8_block_gemm_scales_both_axes_before_accumulating():
    torch.manual_seed(41)
    x = torch.randn(2, 3, 96).bfloat16()
    x[..., 32:64] *= 32
    weight = torch.randn(96, 96).to(_E4)
    ws = torch.tensor(
        [[126, 125, 130], [129, 126, 123], [120, 128, 124]], dtype=torch.uint8
    )
    q, sa = mx.reference_act_quant_fp8_ue8m0(x)
    gold_q, gold_s = _quantize(x)
    assert torch.equal(q.view(torch.uint8), gold_q.view(torch.uint8))
    assert torch.equal(sa.float(), gold_s)
    a = gold_q.float() * gold_s.repeat_interleave(32, -1)
    scales = (
        torch.exp2(ws.float() - 127)
        .repeat_interleave(32, 0)
        .repeat_interleave(32, 1)
    )
    expected = F.linear(a, weight.float() * scales).bfloat16()
    got = mx.reference_fp8_block32_gemm(q, sa, weight, ws.view(_E8))
    assert got.dtype == _BF and torch.equal(got, expected)
    assert torch.equal(mx.reference_mxfp8_linear(x, weight, ws), expected)
    with pytest.raises(ValueError, match="32x32"):
        mx.reference_fp8_block32_gemm(q, sa, weight, ws[:1])
    with pytest.raises(TypeError, match="UE8M0"):
        mx.reference_fp8_block32_gemm(q, sa.float(), weight, ws)
    with pytest.raises(TypeError, match="E4M3FN"):
        mx.reference_fp8_block32_gemm(q, sa, weight.bfloat16(), ws)


@pytest.mark.parametrize("limit", [None, 10.0])
def test_fp8_cpu_swizzle_and_clamp(cpu_mx, limit):
    gen = torch.Generator().manual_seed(71)
    x = torch.randint(-12, 13, (35, 576 if limit else 288), generator=gen).bfloat16()
    if limit:
        gate, up = x.float().chunk(2, -1)
        act = (F.silu(gate.clamp_max(limit)) * up.clamp(-limit, limit)).bfloat16()
    else:
        act = x
    ref, scales = mx.reference_act_quant_fp8_ue8m0(act)
    expected = mx.interleave_mx_scales(scales)
    packed = torch.full_like(expected, 255)
    q = torch.empty_like(ref)
    cpu_mx["dsv41_act_quant_fp8_ue8m0_kernel"][(packed.numel() // 32,)](
        x, q, packed, 35, 9, limit, True, 32
    )
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
    assert torch.equal(packed, expected)


def test_fp8_kernel_payload_and_masked_partial_tiles(cpu_mx):
    torch.manual_seed(5120)
    x = torch.randn(35, 96).bfloat16()
    x[0, :32], x[1, :32] = 0, 1e-9
    x[2, 0], x[3, 0] = 448, -452
    q = torch.empty_like(x, dtype=_E4)
    s = torch.empty(35, 3, dtype=torch.uint8)
    cpu_mx["dsv41_act_quant_fp8_ue8m0_kernel"][(4,)](x, q, s, 35, 3, None, False, 32)
    q_ref, s_ref = mx.reference_act_quant_fp8_ue8m0(x)
    assert torch.equal(q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(s, s_ref.view(torch.uint8))
    w = torch.randn(160, 96).to(_E4)
    sw = torch.randint(120, 132, (5, 3), dtype=torch.uint8)
    y = torch.empty(35, 160, dtype=_BF)
    cpu_mx["dsv41_fp8_block32_gemm_kernel"][(4,)](
        q, s, w, sw, y, 35, 160, 96, 32, 128
    )
    assert torch.equal(y, mx.reference_fp8_block32_gemm(q, s, w, sw))


def _unpack_scales(packed, rows, groups):
    """Index the 128x4 layout by its byte address, independently of the packer."""
    r = torch.arange(rows)[:, None]
    g = torch.arange(groups)[None, :]
    tile = (r // 128) * ((groups + 3) // 4) + g // 4
    return packed.flatten()[
        512 * tile + 16 * (r % 32) + 4 * ((r // 32) % 4) + g % 4
    ]


@pytest.mark.parametrize("major", [9, 10, 12])
def test_fp8_dispatch_and_native_scale_layout(monkeypatch, major):
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    a = torch.zeros(2, 67, 256, dtype=_E4)
    sa = torch.randint(90, 140, (2, 67, 8), dtype=torch.uint8)
    w = torch.zeros(256, 256, dtype=_E4)
    sw = torch.arange(64, dtype=torch.uint8).view(8, 8)
    out = torch.randn(134, 256).bfloat16()
    hopper, native = Mock(return_value=out), Mock(return_value=out)
    monkeypatch.setitem(
        sys.modules, _TRITON, SimpleNamespace(dsv41_fp8_block32_gemm=hopper)
    )
    monkeypatch.setitem(
        sys.modules, "flashinfer.gemm", SimpleNamespace(mm_mxfp8=native)
    )
    monkeypatch.setattr(mx, "_cuda_major", lambda _: major)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    got = mx.fp8_block32_gemm(a, sa.view(_E8), w, sw.view(_E8))
    assert torch.equal(got, out.view(2, 67, 256))
    if major == 9:
        native.assert_not_called()
        hopper.assert_called_once()
        q, s, b, bs = hopper.call_args.args
        assert q.shape == (134, 256) and s.shape == (134, 8)
        assert b is w and bs.data_ptr() == sw.data_ptr()
    else:
        hopper.assert_not_called()
        native.assert_called_once()
        q, b, s, bs = native.call_args.args
        assert q.dtype == b.dtype == _E4
        assert b.stride() == (1, 256) and b.data_ptr() == w.data_ptr()
        assert s.shape == bs.shape == (256 * 8,)
        assert torch.equal(_unpack_scales(s, 134, 8), sa.flatten(0, 1))
        assert torch.equal(
            _unpack_scales(bs, 256, 8), sw.repeat_interleave(32, 0)
        )
        assert native.call_args.kwargs == {
            "out_dtype": _BF,
            "use_8x4_sf_layout": False,
            "backend": "auto",
        }
        mx.fp8_block32_gemm(a, sa, w, bs)
        assert native.call_args.args[3] is bs
        with pytest.raises(ValueError, match="weight blocks"):
            mx.fp8_block32_gemm(a, sa, w, bs[:-1])
        native.side_effect = RuntimeError("native MXFP8 launch failed")
        with pytest.raises(RuntimeError, match="native MXFP8 launch failed"):
            mx.fp8_block32_gemm(a, sa, w, sw)
        hopper.assert_not_called()


def test_fp8_no_fallback(monkeypatch):
    with pytest.raises(RuntimeError, match="unsupported"):
        mx._fp8_backend(8)
    with pytest.raises(RuntimeError, match="CUDA"):
        mx.act_quant_fp8_ue8m0(torch.zeros(1, 32, dtype=_BF))
    # An ordinary FP8 matmul cannot consume MXFP8 block scales.
    ordinary = Mock()
    monkeypatch.setitem(
        sys.modules, "flashinfer.gemm", SimpleNamespace(mm_fp8=ordinary)
    )
    with pytest.raises(RuntimeError, match="mm_mxfp8"):
        mx._fp8_backend(12)(None, None, None, None)
    ordinary.assert_not_called()


def _weight_fp4(packed, scales):
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.empty(
        *packed.shape[:-1], packed.size(-1) * 2, dtype=torch.long
    )
    codes[..., ::2], codes[..., 1::2] = packed % 16, packed // 16
    signed = levels[codes % 8] * (1 - 2 * (codes // 8))
    return signed * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)


def _round_act(x):
    q, s = _quantize(x)
    return q.float() * s.repeat_interleave(32, -1)


def test_fp4_independent_k_blocks_preserve_small_partial_dot():
    # Group zero contributes 1. The two terms in group one cancel before
    # scaling. A single dot over the dequantized matrix can lose the 1.
    x = torch.ones(1, 64, dtype=_BF)
    w = torch.zeros(32, 32, dtype=torch.uint8)
    w[:, 0], w[:, 16] = 0x02, 0xA2
    s = torch.tensor([[127, 157]], dtype=torch.uint8).repeat(32, 1)
    assert torch.equal(moe.reference_fp4_linear(x, w, s), x[:, :32])


def test_mxfp4_experts_have_independent_swizzled_scales():
    raw = torch.randint(100, 140, (3, 256, 72), dtype=torch.uint8)
    packed = mx.interleave_mx_scales(raw.view(_E8)).view_as(raw)
    for actual, expected in zip(packed, raw, strict=True):
        assert torch.equal(_unpack_scales(actual, 256, 72), expected)


def test_fp4_e2m1_routing_clamps_and_quantization_order():
    torch.manual_seed(14)
    x = torch.randn(4, 64).bfloat16()
    ids = torch.tensor([[2, 1], [1, 0], [2, 0], [0, 1]])
    scores = torch.tensor([[0.33, 1.17], [0.46, 1.04], [0.77, 0.73], [1.5, 0]])
    matrices, args = [], []
    for n, k in ((32, 64), (64, 32), (32, 64)):
        packed = torch.randint(256, (3, n, k // 2), dtype=torch.uint8)
        scale = torch.randint(125, 129, (3, n, k // 32), dtype=torch.uint8)
        matrices.append(_weight_fp4(packed, scale))
        args.extend((packed.view(_FP4), scale.view(_E8)))
    w1, w2, w3 = matrices
    xq = _round_act(x)[:, None, :, None]
    gate = (w1[ids] @ xq).squeeze(-1).bfloat16().float()
    up = (w3[ids] @ xq).squeeze(-1).bfloat16().float()
    assert (
        gate.min() < -10
        and gate.max() > 10
        and up.min() < -10
        and up.max() > 10
    )
    act = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
    mid = _round_act((act * scores[..., None]).bfloat16())
    down = (w2[ids] @ mid.unsqueeze(-1)).squeeze(-1).bfloat16()
    expected = down.float().sum(1).bfloat16()
    got = moe.reference_eager_fp4_moe(x, ids, scores, *args)
    assert got.dtype == _BF and torch.equal(got, expected)
    assert torch.equal(
        got,
        moe.reference_eager_fp4_moe(
            x, ids.int(), scores, *(v.view(torch.uint8) for v in args)
        ),
    )
    late = (w2[ids] @ _round_act(act.bfloat16()).unsqueeze(-1)).squeeze(-1)
    assert not torch.equal(
        expected, (late * scores[..., None]).sum(1).bfloat16()
    )
    with pytest.raises(RuntimeError, match="invalid expert"):
        moe.reference_eager_fp4_moe(x, ids - 1, scores, *args)


def test_fp4_gate_has_no_lower_clamp():
    # Low nibble 0xa is -1, 0x2 is +1. A single live channel isolates
    # the tiny negative SiLU tail from all other products.
    x = torch.zeros(1, 32, dtype=_BF)
    x[0, 0] = 16
    w = torch.zeros(1, 32, 16, dtype=torch.uint8)
    w[0, 0, 0] = 2
    s = torch.full((1, 32, 1), 127, dtype=torch.uint8)
    got = moe.reference_eager_fp4_moe(
        x, torch.tensor([[0]]), torch.ones(1, 1), w * 5, s, w, s, w, s
    )
    expected = _round_act((F.silu(-x.float()) * 10).bfloat16()).bfloat16()
    assert got[0, 0] < 0 and torch.equal(got, expected)


@pytest.mark.parametrize("experts, top_k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("tokens", [1, 133])
def test_expert_rows_and_scale_alignment(experts, top_k, tokens):
    # Concentrate tokens on the first and last experts. Include empty experts.
    ids = torch.arange(tokens * top_k, dtype=torch.int32).reshape(tokens, top_k)
    ids %= 2 * top_k
    ids[:, 0], ids[:, -1] = 0, experts - 1
    for native in (False, True):
        ptr, rows, sf_rows, capacity, sf_capacity = moe._route_layout(
            ids, experts, native
        )
        assert ptr.dtype == torch.int32 and ptr.shape == (experts + 1,)
        assert ptr[0] == 0 and ptr[-1] <= capacity
        assert rows.unique().numel() == ids.numel()
        flat = ids.flatten()
        assert ((ptr[flat] <= rows) & (rows < ptr[flat + 1])).all()
        counts = torch.bincount(flat, minlength=experts)
        if native:
            assert torch.equal(ptr.diff(), (counts + 3) // 4 * 4)
            assert sf_rows.unique().numel() == ids.numel()
            assert sf_rows.max() < sf_capacity and sf_capacity % 128 == 0
            base = sf_rows - (rows - ptr[flat])
            assert torch.equal(base, ((ptr[flat] + 127 * flat) // 128) * 128)
        else:
            assert torch.equal(ptr.diff(), counts)
            assert sf_rows is None and capacity == ids.numel()


@pytest.mark.parametrize("native", [False, True])
def test_grouped_swiglu_quantization_and_reduce_kernels(cpu_mx, native):
    ids = torch.tensor([[4, 1, 3], [3, 4, 0]])
    scores = torch.tensor([[0.5, 0.2, 0.0], [0.7, 0.35, 0.5]])
    _, rows, sf_rows, m, sm = moe._route_layout(ids, 5, native)
    torch.manual_seed(2304)
    pair = (torch.randn(m, 512) * 12).bfloat16()
    a = torch.zeros(m, 256, dtype=_E4 if native else _BF)
    sa = torch.zeros(sm, 8, dtype=torch.uint8) if native else None
    cpu_mx["dsv41_moe_quantize_kernel"][(6, 1)](
        pair, rows, sf_rows, scores, a, sa, torch.tensor(m), 256, 3, 8, True, native
    )
    gate, up = pair[rows].float().chunk(2, -1)
    h = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10)
    q, s = _quantize((h * scores.reshape(-1, 1)).bfloat16())
    if native:
        assert torch.equal(a.view(torch.uint8)[rows], q.view(torch.uint8))
        raw = _unpack_scales(sa, sm, 8)[sf_rows]
        assert torch.equal(raw, s.to(_E8).view(torch.uint8))
    else:
        assert torch.equal(a[rows], q.float() * s.repeat_interleave(32, -1))
    y = torch.empty(2, 256, dtype=_BF)
    down = pair[:, :256].contiguous()
    cpu_mx["dsv41_moe_reduce_kernel"][(2, 1)](down, rows, y, torch.tensor(m), 256, 3, 256)
    assert torch.equal(y, down[rows.view(2, 3)].float().sum(1).bfloat16())


def test_marlin_scale_bounds(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.triton.dsv41_marlin",
        SimpleNamespace(pack_marlin=lambda w, s: (w, s)),
    )
    backend = moe.DeepSeekV41FP4MoEBackend.__new__(moe.DeepSeekV41FP4MoEBackend)
    backend._native_mx = False
    weight = torch.empty(2, dtype=torch.uint8)
    scale = torch.tensor([1, 128], dtype=torch.uint8)
    backend._pack_projection(weight, scale, owned=False)
    for invalid in (0, 129):
        scale[0] = invalid
        with pytest.raises(RuntimeError, match="unsupported Marlin"):
            backend._pack_projection(weight, scale, owned=False)


def test_idle_peer_skips_uninitialized_rows(cpu_mx):
    rows = torch.arange(3)
    live = torch.tensor(0, dtype=torch.int32)
    pair = torch.full((3, 512), torch.nan, dtype=_BF)
    a = torch.ones(3, 256, dtype=_BF)
    cpu_mx["dsv41_moe_quantize_kernel"][(3, 1)](
        pair, rows, None, torch.zeros(3), a, None, live, 256, 3, 8, True, False
    )
    assert torch.all(a == 1)
    y = torch.empty(1, 256, dtype=_BF)
    cpu_mx["dsv41_moe_reduce_kernel"][(1, 1)](pair, rows, y, live, 256, 3, 256)
    assert torch.all(y == 0)


class _Launch:
    """Record kernel[grid] calls without importing Triton on the host."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.calls.append((grid, args, kwargs))


@pytest.mark.parametrize(
    "major, experts, top_k", [(9, 384, 6), (12, 128, 3), (10, 384, 6)]
)
def test_moe_serving_dispatch_with_full_checkpoint_shapes(
    monkeypatch, major, experts, top_k
):
    # Run the actual constructor and forward on metadata only. Neither
    # architecture may call a Python expert or expand any FP4 weight.
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "data_ptr", lambda _: 4096)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _: (major, 0)
    )
    monkeypatch.setattr(
        moe, "reference_fp4_linear", Mock(side_effect=AssertionError)
    )
    monkeypatch.setattr(
        moe, "reference_eager_fp4_moe", Mock(side_effect=AssertionError)
    )
    quant, quant_scatter, reduce = _Launch(), _Launch(), _Launch()
    monkeypatch.setitem(
        sys.modules,
        _TRITON,
        SimpleNamespace(
            dsv41_moe_quantize_kernel=quant,
            dsv41_moe_quantize_scatter_kernel=quant_scatter,
            dsv41_moe_reduce_kernel=reduce,
        ),
    )
    hopper, hopper_v1 = Mock(), Mock()
    humming = Mock(return_value=None)
    monkeypatch.setattr(moe, "_sm90_humming_ops", humming)
    fused = Mock(side_effect=lambda ops, x, *args, **kw: torch.empty_like(x))
    monkeypatch.setattr(moe, "_sm120_ops", lambda: ("sm120_ops",))
    monkeypatch.setattr(moe, "_run_sm120_once", fused)
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.triton.dsv41_marlin",
        SimpleNamespace(pack_marlin=lambda w, s: (w, s)),
    )
    native = Mock(
        side_effect=lambda a, w, s, ws, ptr, out_dtype: a.new_empty(
            (len(a), w.size(1)), dtype=out_dtype
        )
    )
    monkeypatch.setitem(
        sys.modules,
        _MARLIN,
        SimpleNamespace(
            _require_mxfp4_kernels=lambda version: None,
            marlin_grouped_m16_mxfp4=hopper_v1,
            marlin_grouped_m16_mxfp4_v2=hopper,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm",
        SimpleNamespace(group_gemm_mxfp8_mxfp4_nt_groupwise=native),
    )
    with torch.device("meta"):
        gate = torch.empty(experts, 2304, 2560, dtype=_FP4)
        gs = torch.empty(experts, 2304, 160, dtype=_E8)
        down = torch.empty(experts, 5120, 1152, dtype=_FP4)
        ds = torch.empty(experts, 5120, 72, dtype=_E8)
        layer = moe.DeepSeekV41FP4MoEBackend(gate, gs, down, ds, gate, gs)
        assert humming.call_count == int(major == 9)
        assert layer._humming is None
        x = torch.empty(2, 5120, dtype=_BF)
        ids = torch.empty(2, top_k, dtype=torch.int32)
        scores = torch.empty(2, top_k, dtype=torch.float32)
        out = layer(x, ids, scores)
        assert out.shape == x.shape and out.dtype == _BF
        with pytest.raises(ValueError, match="top_k"):
            layer(x, ids[:, :1], scores[:, :1])
        with pytest.raises(TypeError, match="packed"):
            moe.DeepSeekV41FP4MoEBackend(
                gate.bfloat16(), gs, down, ds, gate, gs
            )
    if major == 12:
        fused.assert_called_once()
        assert not quant.calls and not quant_scatter.calls and not reduce.calls
        hopper.assert_not_called()
        native.assert_not_called()
        return
    if major == 9:
        assert [grid for grid, _, _ in quant_scatter.calls] == [(2, 20)]
        assert [args[-2] for _, args, _ in quant.calls] == [True]
        assert [args[-1] for _, args, _ in quant.calls] == [False]
        assert [grid for grid, _, _ in quant.calls] == [(2 * top_k, 9)]
    else:
        assert not quant_scatter.calls
        assert [args[-2] for _, args, _ in quant.calls] == [False, True]
        assert [args[-1] for _, args, _ in quant.calls] == [True] * 2
        assert [grid for grid, _, _ in quant.calls] == [
            (2 * top_k, 20),
            (2 * top_k, 9),
        ]
    assert len(reduce.calls) == 1 and reduce.calls[0][0] == (2, 20)
    if major == 9:
        native.assert_not_called()
        assert [c.args[7:9] for c in hopper.call_args_list] == [
            (4608, 5120), (5120, 2304),
        ]
        for call in hopper.call_args_list:
            a, w, out_ptr, scales, starts, counts = call.args[:6]
            assert a.dtype == _BF and len(a) == 2 * top_k
            assert w.dtype == scales.dtype == out_ptr.dtype == torch.int64
            assert starts.shape == counts.shape == (experts,)
            assert call.args[-1] == 1
        hopper_v1.assert_not_called()
        with torch.device("meta"):
            for tokens in (4, 5, 17):
                layer(x[:1].repeat(tokens, 1), ids[:1].repeat(tokens, 1),
                      scores[:1].repeat(tokens, 1))
        assert [c.args[-1] for c in hopper.call_args_list] == [1] * 6 + [2, 2]
        assert [c.kwargs["variant"] for c in hopper.call_args_list] == [2] * 4 + [0] * 4
        hopper_v1.assert_not_called()
    else:
        hopper.assert_not_called()
        assert native.call_count == 2
        for call, (n, k) in zip(
            native.call_args_list, [(4608, 5120), (5120, 2304)], strict=True
        ):
            a, w, s, ws, ptr = call.args
            assert a.dtype == _E4 and a.size(1) == k
            assert w.dtype == s.dtype == ws.dtype == torch.uint8
            assert w.shape == (experts, n, k // 2) and ws.shape == (
                experts,
                n,
                k // 32,
            )
            assert s.size(0) % 128 == 0 and s.size(1) == k // 32
            assert ptr.dtype == torch.int32 and call.kwargs["out_dtype"] == _BF
    backend = hopper if major == 9 else native
    backend.side_effect = RuntimeError("grouped GEMM launch failed")
    with (
        torch.device("meta"),
        pytest.raises(RuntimeError, match="launch failed"),
    ):
        layer(x, ids, scores)
    assert len(reduce.calls) == (4 if major == 9 else 1)
    (native if major == 9 else hopper).assert_not_called()


def test_experts_refuse_missing_or_incompatible_backends(monkeypatch):
    with pytest.raises(RuntimeError, match="unsupported"):
        moe._fp4_backend(8)
    wrong = Mock(side_effect=AssertionError)
    monkeypatch.setitem(
        sys.modules,
        _MARLIN,
        SimpleNamespace(
            _require_mxfp4_kernels=Mock(side_effect=RuntimeError),
            marlin_grouped_m16_mxfp4=wrong,
            marlin_grouped_m16_mxfp4_v2=wrong,
        ),
    )
    with pytest.raises(RuntimeError, match="Marlin"):
        moe._fp4_backend(9)
    # NVFP4 and weight-only dequantizing GEMMs cannot replace native MXFP4.
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gemm",
        SimpleNamespace(group_gemm_nvfp4_nt_groupwise=wrong, mm_bf16_fp4=wrong),
    )
    with pytest.raises(RuntimeError, match="native FlashInfer MXFP4"):
        moe._fp4_backend(10)
    wrong.assert_not_called()
    w = torch.zeros(2, 32, 16, dtype=torch.uint8)
    s = torch.zeros(2, 32, 1, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="CUDA"):
        moe.DeepSeekV41FP4MoEBackend(w, s, w, s, w, s)
    with pytest.raises(TypeError, match="UE8M0"):
        moe.DeepSeekV41FP4MoEBackend(w, s.float(), w, s, w, s)
    with pytest.raises(ValueError, match="group-32"):
        moe.DeepSeekV41FP4MoEBackend(w, s, w, s[:, :16], w, s)
    with pytest.raises(ValueError, match="launch grid"):
        moe._route_layout(torch.empty(65536 * 64, device="meta"), 384, False)


def _table():
    weight = torch.arange(4 * 256).reshape(4, 256).remainder(13).to(_E4)
    scales = torch.arange(111, 143, dtype=torch.uint8).view(4, 8)
    return weight, scales


@pytest.mark.parametrize("start", [384006168 - 4, 384016682 - 4])
def test_engram_lookup_mask_and_shard_offsets(start):
    w, s = _table()
    ids = torch.arange(48, dtype=torch.int32).view(24, 2).t() % 4 + start
    ids[0, 0], ids[0, 3], ids[1, -1] = -1, start - 1, start + 4
    dense = (
        w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, -1)
    ).bfloat16()
    expected = torch.zeros(2, 24, 256, dtype=_BF)
    valid = (ids >= start) & (ids < start + 4)
    expected[valid] = dense[ids[valid] - start]
    with engram.MappedFP8UE8M0EngramTable(
        w, s.view(_E8), "cpu", row_start=start
    ) as table:
        got = table.reference_lookup(ids)
        assert got.shape == (2, 6144) and got.dtype == _BF
        assert torch.equal(got, expected.flatten(1))
        assert table.reference_lookup(ids[:0]).shape == (0, 6144)
        left = engram.reference_engram_lookup(
            w[:2], s[:2], ids.long(), row_start=start
        )
        right = engram.reference_engram_lookup(
            w[2:], s[2:], ids.long(), row_start=start + 2
        )
        assert torch.equal(left + right, got)
        with pytest.raises(RuntimeError, match="mapped CUDA"):
            table.lookup(ids)
    assert table.closed and table.weight is table.scale is None
    with pytest.raises(RuntimeError, match="closed"):
        table.reference_lookup(ids)
    table.close()


def test_engram_rejects_malformed_or_unpinned_tables(monkeypatch):
    w, s = _table()
    make = engram.MappedFP8UE8M0EngramTable
    for bad_w, bad_s in (
        (w.float(), s),
        (w, s.float()),
        (w, s[:, :-1]),
        (w, s.t().contiguous().t()),
        (w[:, :128], s),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            make(bad_w, bad_s, "cpu")
    with pytest.raises(ValueError, match="row_start"):
        make(w, s, "cpu", row_start=-1)
    with pytest.raises(ValueError, match="24"):
        engram.reference_engram_lookup(
            w, s, torch.zeros(1, 23, dtype=torch.int64)
        )
    with pytest.raises(ValueError, match="pinned"):
        make(w, s)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda t: t is w)
    with pytest.raises(ValueError, match="pinned"):
        make(w, s)


def test_engram_mapped_pointers_and_lifetime(monkeypatch):
    w, s = _table()
    addresses = (2**40, 2**40 + 4096)
    get_ptr = Mock(side_effect=[(0, a) for a in addresses])
    runtime = SimpleNamespace(cudaHostGetDevicePointer=get_ptr)
    monkeypatch.setitem(
        sys.modules, "cuda.bindings", SimpleNamespace(runtime=runtime)
    )
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda _: True)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    lookup = _Launch()
    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.dsv41_engram",
        SimpleNamespace(dsv41_engram_lookup_fp8_ue8m0_kernel=lookup),
    )
    with engram.MappedFP8UE8M0EngramTable(w, s) as table:
        assert table.weight is w and table.scale is s
        assert get_ptr.call_args_list == [
            call(w.data_ptr(), 0),
            call(s.data_ptr(), 0),
        ]
        assert (table.weight_address, table.scale_address) == addresses
        ids = MagicMock(
            device=torch.device("cuda:2"),
            dtype=torch.int64,
            shape=(1, 24),
            ndim=2,
        )
        ids.__len__.return_value = 1
        ids.numel.return_value = 24
        ids.stride.return_value = (24, 1)
        table.lookup(ids)
        ids.new_empty.assert_called_once_with((1, 6144), dtype=_BF)
        grid, args, _ = lookup.calls[0]
        assert (
            grid == (24,)
            and args[:2] == addresses
            and args[4:] == (0, 4, 24, 1, 24, 256)
        )
        sync.assert_not_called()
    table.close()
    sync.assert_called_once_with(torch.device("cuda:2"))
    assert table.weight_address is table.scale_address is None
    with pytest.raises(RuntimeError, match="closed"):
        table.lookup(ids)
    get_ptr.side_effect = [(0, addresses[0]), (1, 0)]
    with pytest.raises(RuntimeError, match="cudaHostGetDevicePointer"):
        engram.MappedFP8UE8M0EngramTable(w, s)


def test_engram_gate_normalization_and_image_mask():
    torch.manual_seed(1214)
    x = torch.randn(3, 4, 5120)
    x[0, 0] = 0
    x[1] *= 1e-10
    projected = torch.randn(3, 5, 5120)
    key, value = projected[:, :4], projected[:, 4]
    q, k = torch.randn(2, 4, 5120)
    mask = torch.tensor([False, False, True])
    query = x * q / (x.square().mean(-1, True) + 1e-20).sqrt()
    keys = key * k / (key.square().mean(-1, True) + 1e-20).sqrt()
    dot = (query * keys).sum(-1) / (5120**0.5)
    gate = torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot).sigmoid()
    expected = (
        x + gate.masked_fill(mask[:, None], 0)[..., None] * value[:, None]
    )
    got = engram.reference_engram_gate_residual(x, key, value, q, k, mask)
    torch.testing.assert_close(got, expected, atol=2e-6, rtol=2e-6)
    assert torch.equal(got[2], x[2])
    assert torch.equal(got[0, 0], torch.sigmoid(torch.tensor(0.001)) * value[0])
    with pytest.raises(ValueError, match="boolean"):
        engram.reference_engram_gate_residual(x, key, value, q, k, mask.int())
    with pytest.raises(ValueError, match="CUDA"):
        engram.engram_gate_residual(x.bfloat16(), key, value, q, k, mask)


def test_engram_tiny_signed_dot():
    x = torch.ones(1, 4, 32)
    key = x.clone()
    q = torch.tensor([-1e-10, 1e-10, -1, 1])[:, None].expand(4, 32)
    value = torch.ones(1, 32)
    got = engram.reference_engram_gate_residual(
        x, key, value, q, torch.ones_like(q)
    )
    assert got[0, 2, 0] < got[0, 0, 0] < 1.5 < got[0, 1, 0] < got[0, 3, 0]
    torch.testing.assert_close(
        got[0, :2, 0], 1 + torch.tensor([-0.001, 0.001]).sigmoid()
    )


def _sinkhorn(logits, iterations):
    matrix = logits.unflatten(-1, (4, 4))
    for step in range(iterations):
        if not step:
            matrix = matrix.softmax(-1) + 1e-6
        else:
            matrix = matrix / (matrix.sum(-1, True) + 1e-6)
        matrix = matrix / (matrix.sum(-2, True) + 1e-6)
    return matrix


def test_shifted_hc_full_projection_and_twenty_iterations():
    torch.manual_seed(24)
    x = torch.randn(2, 2, 4, 5120).bfloat16()
    x[0, 0] = 0
    x[0, 1] *= 1e-10
    fn = torch.randn(24, 20480) * 0.01
    scale = torch.tensor([0.7, -0.4, 2.0])
    base = torch.randn(24)
    base[8::5] += 6
    flat = x.float().flatten(2)
    raw = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, True) + 1e-20)
    pre, post, comb = hc.reference_hc_mixes(x, fn, scale, base)
    assert pre.dtype == post.dtype == comb.dtype == torch.float32
    torch.testing.assert_close(
        pre, (raw[..., :4] * scale[0] + base[:4]).sigmoid() + 1e-6
    )
    torch.testing.assert_close(
        post, 2 * (raw[..., 4:8] * scale[1] + base[4:8]).sigmoid()
    )
    logits = raw[..., 8:] * scale[2] + base[8:]
    assert torch.equal(comb, _sinkhorn(logits, 20))
    assert not torch.allclose(comb, _sinkhorn(logits, 19))
    # The incoming pre-mix, not the new projection, feeds this sublayer.
    incoming = torch.zeros_like(pre)
    incoming[..., 1] = 1
    assert torch.equal(hc.reference_hc_pre(x, incoming), x[:, :, 1])
    branch = hc.reference_hc_pre(x, pre)
    expected = torch.einsum("...i,...id->...d", pre, x.float())
    torch.testing.assert_close(branch, expected.bfloat16())
    got = hc.reference_hc_post(branch, x, post, comb)
    mixed = (comb[..., None] * x.float().unsqueeze(-2)).sum(-3)
    assert torch.equal(
        got, (mixed + post[..., None] * branch.float().unsqueeze(-2)).bfloat16()
    )


def test_hc_comb_input_output_direction_and_no_cpu_fallback():
    x = torch.arange(4, dtype=_BF).reshape(1, 4, 1).expand(-1, -1, 32)
    perm = torch.eye(4).roll(1, 1)[None]
    branch = torch.ones(1, 32, dtype=_BF)
    post = torch.tensor([[0.0, 0.5, 1.0, 1.5]])
    got = hc.reference_hc_post(branch, x, post, perm)
    assert got.dtype == _BF
    assert torch.equal(got, x.roll(1, 1) + post[..., None])
    with pytest.raises(RuntimeError, match="CUDA"):
        hc.hc_mixes(x, None, None, None)
    with pytest.raises(RuntimeError, match="CUDA"):
        hc.hc_pre(x, post)
    with pytest.raises(RuntimeError, match="CUDA"):
        hc.hc_post(branch, x, post, perm)


_SIGNATURES = {
    "mxfp8": {
        "act_quant_fp8_ue8m0": (4, "GROUPS LIMIT SWIZZLE BLOCK"),
        "fp8_block32_gemm": (6, "N K BLOCK_M BLOCK_N"),
        "moe_quantize": (7, "K TOP_K GROUPS SWIGLU NATIVE_MX"),
        "moe_reduce": (4, "H TOP_K BLOCK"),
    },
    "engram": {
        "engram_lookup_fp8_ue8m0": (8, "HASH_COLS HEAD_DIM"),
        "engram_gate_residual": (11, "HC DIM BLOCK HAS_MASK"),
    },
    "hc": {
        "hc_mixes_splitk_partial": (6, "D SPLIT_K BLOCK_K BLOCK_M"),
        "hc_mixes_splitk_sinkhorn": (8, "SPLIT_PAD D SPLIT_K NORM_EPS HC_EPS ITERS"),
        "hc_pre_rms": (7, "D BLOCK"),
        "hc_pre": (5, "D BLOCK"),
        "hc_post": (7, "D BLOCK"),
        "hc_post_pre_rms_mixes_stage1": (12, "D SPLIT_K BLOCK_M"),
        "hc_rms_apply": (4, "D BLOCK"),
    },
}


@pytest.mark.parametrize("module", _SIGNATURES)
def test_triton_signatures_and_import_direction(module):
    path = _KERNELS / f"dsv41_{module}.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for name, (runtime_args, constants) in _SIGNATURES[module].items():
        fn = functions[f"dsv41_{name}_kernel"]
        assert [ast.unparse(d) for d in fn.decorator_list] == ["triton.jit"]
        assert not (
            fn.args.vararg
            or fn.args.kwarg
            or fn.args.kwonlyargs
            or fn.args.defaults
        )
        args = fn.args.args
        assert all(a.annotation is None for a in args[:runtime_args])
        assert [a.arg for a in args[runtime_args:]] == constants.split()
        assert all(
            ast.unparse(a.annotation) == "tl.constexpr"
            for a in args[runtime_args:]
        )
        for node in ast.walk(fn):
            assert not isinstance(
                node,
                (
                    ast.Try,
                    ast.With,
                    ast.Lambda,
                    ast.comprehension,
                    ast.Import,
                    ast.ImportFrom,
                    ast.Yield,
                    ast.Await,
                ),
            )
            if isinstance(node, ast.Slice):
                assert node.step is None, (
                    "Triton cannot lower strided Python slices"
                )
            if isinstance(node, ast.Call):
                assert not ast.unparse(node.func).startswith(
                    ("torch.", "math.")
                )
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or "").split(".")[0] != "batchgen"
        elif isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] != "batchgen" for alias in node.names
            )


def test_only_public_operators():
    files = [Path(m.__file__) for m in (mx, moe, hc, engram)]
    files.extend(_KERNELS / f"dsv41_{name}.py" for name in _SIGNATURES)
    files.append(Path(__file__))
    private = "hp" + "c"
    pattern = re.compile(rf"(?<![a-z0-9]){private}(?![a-z0-9])", re.I)
    for path in files:
        source = path.read_text()
        assert not pattern.search(source), path
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Attribute):
                assert node.attr.lower() != private
            if isinstance(node, ast.Name):
                assert node.id.lower() != private
