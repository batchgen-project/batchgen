"""Check dense activation scales and the shared expert's BF16 rounding."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_mxfp8 as mx
from tests.unit.test_ue8m0_quantization import Kernel, Language, functions

MODULE_CONTRACT = {
    "purpose": "Verify dense activation packing and fused shared quantization.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
        "batchgen.ops.moe.marlin_grouped_moe",
        "batchgen_kernels.triton.dsv41_mxfp8",
    ),
}


def test_packed_activation_validation():
    x = torch.empty(3, 43, 288, dtype=torch.float8_e4m3fn)
    w = torch.empty(32, 288, dtype=x.dtype)
    sa = torch.empty(2 * 3 * 512, dtype=torch.uint8)
    sw = torch.empty(1, 9, dtype=torch.uint8)
    mx._check_fp8(x, sa, w, sw, allow_packed=True)
    for invalid in (sa[:-1], sa.view(2, -1), sa.view(torch.float8_e8m0fnu)):
        with pytest.raises(ValueError):
            mx._check_fp8(x, invalid, w, sw, allow_packed=True)
    with pytest.raises(ValueError):
        mx._check_fp8(x, sa, w, sw)


def test_mn_fp32_validation():
    a = torch.empty(2, 3, 96, dtype=torch.float8_e4m3fn)
    w = torch.empty(32, 96, dtype=a.dtype)
    sw = torch.empty(1, 3, dtype=torch.uint8)
    sa = torch.empty(3, 8).t()[:6]
    mx._check_fp8(a, sa, w, sw, allow_mn_fp32=True)
    with pytest.raises(TypeError, match="UE8M0"):
        mx._check_fp8(a.flatten(0, 1), sa, w, sw)
    for bad in (
        sa.contiguous(), sa[:5], sa.unsqueeze(0), torch.empty(3, 6).t(),
        sa.as_strided((6, 3), (1, 4)), torch.empty_strided((6, 3), (1, 8), device="meta"),
    ):
        with pytest.raises(ValueError, match="MN-major"):
            mx._check_fp8(a, bad, w, sw, allow_mn_fp32=True)
    with pytest.raises(TypeError, match="UE8M0"):
        mx._check_fp8(a, sa, w, sw.float(), allow_mn_fp32=True)


@pytest.mark.parametrize("m", [0, 5, 8, 129])
@pytest.mark.parametrize("fused", [False, True])
def test_mn_fp32_cpu_kernel(monkeypatch, m, fused):
    root = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton"
    tl = Language()
    tl.float8e4nv = torch.float8_e4m3fn
    tl.sigmoid = lambda x: 1 / (1 + tl.exp(-x))
    ns = dict(tl=tl, torch=torch, triton=SimpleNamespace(cdiv=lambda x, y: -(-x // y)))
    functions(root / "ue8m0.py", ["ue8m0_scale"], ns)
    name = "dsv41_act_quant_fp8_mn_fp32_kernel"
    ops = functions(root / "dsv41_mxfp8.py", [
        "_quantize_groups", name, "_quantize", "dsv41_act_quant_fp8_mn_fp32",
        "dsv41_swiglu_clamp_quant_fp8_mn_fp32",
    ], ns)
    launch = ns[name] = Kernel(ns[name], tl)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    gen = torch.Generator().manual_seed(41)
    x = torch.randint(-12, 13, (1, m, 192 if fused else 96), generator=gen).bfloat16()
    if fused:
        q, sa = ops.dsv41_swiglu_clamp_quant_fp8_mn_fp32(x, 10)
        gate, up = x.float().chunk(2, -1)
        x = (torch.nn.functional.silu(gate.clamp_max(10)) * up.clamp(-10, 10)).bfloat16()
    else:
        q, sa = ops.dsv41_act_quant_fp8_mn_fp32(x)
    assert len(launch.calls) == int(m > 0)
    assert q.shape == x.shape and q.dtype == torch.float8_e4m3fn
    assert sa.shape == (m, 3) and sa.dtype == torch.float32
    assert sa.stride() == (1, (m + 3) // 4 * 4)
    if m:
        ref, scales = mx.reference_act_quant_fp8_ue8m0(x)
        assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(sa, mx.decode_ue8m0(scales).reshape(m, 3))


@pytest.fixture
def kernel():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("requires SM90 or newer")
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_mxfp8

    return dsv41_mxfp8


@pytest.mark.parametrize("m,k", [(1, 5120), (8, 288), (128, 1024), (129, 32)])
def test_direct_swizzle(kernel, m, k):
    x = torch.randn(m, 1, k, device="cuda", dtype=torch.bfloat16)
    x[..., :32] = 0
    ref, scales = kernel.dsv41_act_quant_fp8_ue8m0(x)
    q, packed = kernel.dsv41_act_quant_fp8_ue8m0_swizzled(x)
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
    assert packed.dtype == torch.uint8
    assert torch.equal(packed, mx.interleave_mx_scales(scales.flatten(0, -2)))


@pytest.mark.parametrize("swizzle", [True, False])
def test_fused_swiglu(kernel, swizzle):
    gen = torch.Generator(device="cuda").manual_seed(710)
    x = torch.randint(-48, 49, (3, 43, 576), generator=gen, device="cuda").bfloat16() / 4
    g, u = x.float().chunk(2, -1)
    act = torch.nn.functional.silu(g.clamp_max(10)) * u.clamp(-10, 10)
    ref, scales = kernel.dsv41_act_quant_fp8_ue8m0(act.bfloat16())
    if swizzle:
        scales = mx.interleave_mx_scales(scales.flatten(0, -2))
    q, sa = kernel.dsv41_swiglu_clamp_quant_fp8_ue8m0(x, 10, swizzle=swizzle)
    assert torch.equal(q.view(torch.uint8), ref.view(torch.uint8))
    assert sa.dtype == scales.dtype
    assert torch.equal(sa.view(torch.uint8), scales.view(torch.uint8))


_SHAPES = [
    (1792, 5120), (2048, 1280), (5120, 1024), (4608, 5120),
    (5120, 2304), (576, 5120), (512, 5120), (25600, 6144),
]


@pytest.mark.parametrize("major", [9, 12])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 8, 16, 17, 32, 64, 128])
def test_block32_dispatch(monkeypatch, major, m):
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    monkeypatch.setattr(mx, "_cuda_major", lambda _: major)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    gemv, triton, native = (
        Mock(return_value=torch.empty(m, 32, dtype=torch.bfloat16)) for _ in range(3)
    )
    monkeypatch.setitem(
        sys.modules, "batchgen.ops.moe.marlin_grouped_moe",
        SimpleNamespace(dsv41_sm90_mxfp8_gemv=gemv),
    )
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.triton.dsv41_mxfp8",
        SimpleNamespace(dsv41_fp8_block32_gemm=triton),
    )
    monkeypatch.setattr(mx, "_flashinfer_gemm", native)
    a = torch.empty(1, m, 288, dtype=torch.float8_e4m3fn)
    sa = torch.empty(1, m, 9, dtype=torch.float8_e8m0fnu)
    w = torch.empty(32, 288, dtype=a.dtype)
    sw = torch.empty(1, 9, dtype=sa.dtype)
    out = mx.fp8_block32_gemm(a, sa, w, sw)
    expected = native if major == 12 else gemv if m <= 2 else triton
    for backend in (gemv, triton, native):
        assert backend.call_count == int(backend is expected)
    aq, scales, weight, ws = expected.call_args.args
    assert aq.shape == (m, 288) and scales.shape == (m, 9)
    assert aq.data_ptr() == a.data_ptr() and scales.data_ptr() == sa.data_ptr()
    assert weight is w and ws is sw
    assert out.shape == (1, m, 32) and out.data_ptr() == expected.return_value.data_ptr()
    dest = torch.empty_like(out)
    assert mx.fp8_block32_gemm(a, sa, w, sw, out=dest) is dest
    if expected is gemv:
        assert gemv.call_args.kwargs["out"].data_ptr() == dest.data_ptr()
    with pytest.raises(ValueError, match="BF16"):
        mx.fp8_block32_gemm(a, sa, w, sw, out=dest.float())


def test_sm90_deepgemm_layout_and_scale_lifetime(monkeypatch):
    monkeypatch.setattr(mx, "_cuda_major", lambda _: 9)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    gemm = Mock()
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=gemm))
    a = torch.empty(2, 10, 64, dtype=torch.float8_e4m3fn)
    w = torch.empty(32, 64, dtype=a.dtype)
    sa = torch.arange(40, dtype=torch.uint8).reshape(2, 10, 2) + 120
    sw = torch.full((1, 2), 127, dtype=torch.uint8)
    out = mx.fp8_block32_gemm(a, sa, w, sw)
    (_, scales), (_, blocks), dst = gemm.call_args.args
    assert gemm.call_args.kwargs == {"recipe": (1, 32, 32)}
    assert out.shape == (2, 10, 32) and dst.data_ptr() == out.data_ptr()
    assert out.dtype == torch.bfloat16 and scales.stride() == (1, 20)
    torch.testing.assert_close(scales, mx.decode_ue8m0(sa).reshape(20, 2))
    torch.testing.assert_close(blocks, torch.ones(1, 2))
    mx.fp8_block32_gemm(a, sa, w, sw)
    assert gemm.call_args.args[1][1] is blocks
    mx.fp8_block32_gemm(a.flatten(0, 1)[:17], sa.flatten(0, 1)[:17], w, sw)
    narrow = gemm.call_args.args[0][1]
    assert narrow.shape == (17, 2) and narrow.stride() == (1, 20)
    sw.fill_(128)
    mx.fp8_block32_gemm(a, sa, w, sw)
    torch.testing.assert_close(gemm.call_args.args[1][1], torch.full((1, 2), 2.0))
    gemm.side_effect = RuntimeError("kernel failure")
    with pytest.raises(RuntimeError, match="kernel failure"):
        mx.fp8_block32_gemm(a, sa, w, sw)


def test_sm90_mn_fp32_zero_copy(monkeypatch):
    monkeypatch.setattr(mx, "_cuda_major", lambda _: 9)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    gemm = Mock()
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=gemm))
    decode = Mock(wraps=mx.decode_ue8m0)
    monkeypatch.setattr(mx, "decode_ue8m0", decode)
    a = torch.empty(2, 3, 64, dtype=torch.float8_e4m3fn)
    sa = torch.empty(2, 8).t()[:6]
    w = torch.empty(32, 64, dtype=a.dtype)
    sw = torch.full((1, 2), 127, dtype=torch.uint8)
    for _ in range(2):
        dest = torch.empty(2, 3, 32, dtype=torch.bfloat16)
        out = mx.fp8_block32_gemm(a, sa, w, sw, out=dest)
        assert out is dest and gemm.call_args.args[2].data_ptr() == dest.data_ptr()
        assert out.shape == (2, 3, 32) and out.dtype == torch.bfloat16
        assert gemm.call_args.args[0][1] is sa
        assert gemm.call_args.kwargs == {"recipe": (1, 32, 32)}
    decode.assert_called_once_with(sw)
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    with pytest.raises(RuntimeError, match="DeepGEMM"):
        mx.fp8_block32_gemm(a, sa, w, sw)


@pytest.mark.parametrize("major,m,available,mn", [
    (9, 17, True, True), (9, 17, False, False), (12, 8, True, False),
])
def test_projection_quant_layout(monkeypatch, major, m, available, mn):
    monkeypatch.setattr(mx, "_cuda_major", lambda _: major)
    deep = SimpleNamespace(fp8_gemm_nt=Mock()) if available else None
    monkeypatch.setitem(sys.modules, "deep_gemm", deep)
    ops = Mock()
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8", ops)
    x = torch.empty(1, m, 64, dtype=torch.bfloat16)
    quant = (ops.dsv41_act_quant_fp8_mn_fp32 if mn else
             ops.dsv41_act_quant_fp8_ue8m0_swizzled if major == 12 else
             ops.dsv41_act_quant_fp8_ue8m0)
    assert mx.act_quant_for_linear(x) is quant.return_value
    quant.assert_called_once_with(x)
    fused = (ops.dsv41_swiglu_clamp_quant_fp8_mn_fp32 if mn else
             ops.dsv41_swiglu_clamp_quant_fp8_ue8m0)
    fused.return_value = (object(), object())
    gemm = Mock(return_value=torch.empty(m, 32))
    monkeypatch.setattr(mx, "fp8_block32_gemm", gemm)
    w, sw = torch.empty(32, 32), object()
    out = mx.swiglu_clamp_mxfp8_linear(x, 10.0, w, sw)
    fused.assert_called_once_with(x, 10.0, **({} if mn else {"swizzle": major == 12}))
    gemm.assert_called_once_with(*fused.return_value, w, sw)
    assert out.shape == (1, m, 32)


def test_gemv_grid():
    path = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton/dsv41_mxfp8.py"
    config = functions(path, ["_select_fp8_gemm_config"], {})._select_fp8_gemm_config
    for n, k in _SHAPES:
        mode, _, bn, split, _, _ = config(1, n, k)
        assert mode == "gemv"
        assert ((n + bn - 1) // bn) * split >= 128
    assert config(1, 25600, 6144)[3] == 1


@pytest.mark.parametrize("major,m", [(9, 17), (9, 32), (9, 33), (12, 1), (12, 16)])
def test_linear_dispatch(monkeypatch, major, m):
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    x = torch.empty(1, m, 32, dtype=torch.bfloat16)
    weight, scale = torch.empty(32, 32), object()
    fused = Mock(return_value=object())
    swizzled = Mock(return_value=(object(), object()))
    quant = Mock(return_value=(object(), object()))
    gemm = Mock(return_value=object())
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8", SimpleNamespace(
        dsv41_fp8_block32_linear_bf16=fused,
        dsv41_act_quant_fp8_ue8m0_swizzled=swizzled,
    ))
    monkeypatch.setattr(mx, "_cuda_major", lambda _: major)
    monkeypatch.setattr(mx, "act_quant_fp8_ue8m0", quant)
    monkeypatch.setattr(mx, "fp8_block32_gemm", gemm)
    out = mx.mxfp8_linear(x, weight, scale)
    used, unused = (swizzled, quant) if major == 12 else (quant, swizzled)
    used.assert_called_once_with(x)
    gemm.assert_called_once_with(*used.return_value, weight, scale, out=None)
    assert out is gemm.return_value and not (unused.called or fused.called)


@pytest.mark.parametrize("m,n", [(1, 576), (1, 5120), (2, 1792), (2, 25600)])
@pytest.mark.parametrize("limit", [10.0])
def test_smallm_skips_quantization(monkeypatch, m, n, limit):
    monkeypatch.setattr(mx, "_cuda_major", lambda _: 9)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=Mock()))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8", None)
    monkeypatch.setitem(sys.modules, "batchgen.ops.moe.marlin_grouped_moe",
                        SimpleNamespace(_sm90_module=Mock()))
    op = Mock(side_effect=lambda x, w, sw, dest, limit: dest)
    monkeypatch.setattr(torch.ops.batchgen, "dsv41_sm90_mxfp8_smallm", op, raising=False)
    x = torch.empty(1, m, 32 if limit is None else 64, dtype=torch.bfloat16)
    w = torch.empty(n, 32, dtype=torch.float8_e4m3fn)
    sw = torch.empty(n // 32, 1, dtype=torch.uint8)
    out = torch.empty(1, m, n, dtype=torch.bfloat16)
    if limit is None:
        assert mx.mxfp8_linear(x, w, sw, out=out) is out
    else:
        assert mx.swiglu_clamp_mxfp8_linear(x, limit, w, sw, out=out) is out
    op.assert_called_once()
    a, weight, scales, dest, clamp = op.call_args.args
    assert a.shape == (m, x.size(-1)) and a.data_ptr() == x.data_ptr()
    assert weight is w and scales is sw and clamp == limit
    assert dest.shape == (m, n) and dest.data_ptr() == out.data_ptr()


@pytest.mark.parametrize("m,n", [(3, 576), (4, 1792), (8, 5120), (16, 25600)])
def test_sm90_large_projection_uses_deepgemm(monkeypatch, m, n):
    monkeypatch.setattr(mx, "_cuda_major", lambda _: 9)
    monkeypatch.setattr(torch.cuda, "device", MagicMock())
    gemm = Mock()
    monkeypatch.setitem(sys.modules, "deep_gemm", SimpleNamespace(fp8_gemm_nt=gemm))
    x = torch.empty(m, 64, dtype=torch.bfloat16)
    w = torch.empty(n, 64, dtype=torch.float8_e4m3fn)
    sw = torch.full((n // 32, 2), 127, dtype=torch.uint8)
    sa = torch.empty(2, (m + 3) // 4 * 4).t()[:m]
    quant = Mock(return_value=(torch.empty_like(x, dtype=torch.float8_e4m3fn), sa))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8",
                        SimpleNamespace(dsv41_act_quant_fp8_mn_fp32=quant))
    if n == 8224:
        # The shared activation can be prepared before the projection width is known.
        a, scales = mx.act_quant_for_linear(x)
        assert a is x and scales is None
        out = mx.fp8_block32_gemm(a, scales, w, sw)
    else:
        out = mx.mxfp8_linear(x, w, sw)
    quant.assert_called_once_with(x)
    gemm.assert_called_once()
    assert gemm.call_args.args[2].data_ptr() == out.data_ptr()


@pytest.mark.parametrize("n,k", _SHAPES)
@pytest.mark.parametrize("m", [1, 4, 8, 16])
def test_sm90_fused_linear(kernel, monkeypatch, m, n, k):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires Hopper")
    gen = torch.Generator(device="cuda").manual_seed(711)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
    x[:, :32] = 0
    x[:, 32:64] = 448
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=gen).to(torch.float8_e4m3fn)
    sw = torch.randint(119, 128, (n // 32, k // 32), device="cuda", dtype=torch.uint8, generator=gen)
    a, sa = kernel.dsv41_act_quant_fp8_ue8m0(x)
    expected = kernel.dsv41_fp8_block32_gemm(a, sa, w, sw)
    target = (kernel.dsv41_fp8_block32_gemv_bf16_splitk_kernel if m == 1
              else kernel.dsv41_fp8_block32_gemm_bf16_splitk_kernel)
    run = target.run
    compiled = []

    def observe(*args, **kwargs):
        binary = run(*args, **kwargs)
        compiled.append(binary)
        return binary

    monkeypatch.setattr(target, "run", observe)
    if kernel._select_fp8_gemm_config(m, n, k)[3] == 1:
        monkeypatch.setattr(kernel.dsv41_fp8_splitk_reduce_kernel, "run",
                            Mock(side_effect=AssertionError("unexpected split reduction")))
    actual = kernel.dsv41_fp8_block32_linear_bf16(x[:, None], w, sw)
    assert actual.shape == (m, 1, n)
    assert torch.equal(actual[:, 0], expected)
    assert len(compiled) == 1 and compiled[0].n_spills == 0
    if m == 1 and n <= 2048:
        # Compare the narrower tile without changing the reduction order.
        select = kernel._select_fp8_gemm_config
        mode, bm, _, split, warps, stages = select(m, n, k)
        monkeypatch.setattr(kernel, "_select_fp8_gemm_config",
                            lambda *_: (mode, bm, 32, split, warps, stages))
        narrow = kernel.dsv41_fp8_block32_linear_bf16(x, w, sw)
        assert torch.equal(narrow, expected)
        assert compiled[-1].n_spills == 0


@pytest.fixture
def sm90_gemv():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires Hopper")
    from batchgen.ops.moe import marlin_grouped_moe as marlin

    if not marlin.is_marlin_available():
        pytest.skip("requires the Marlin extension")
    return marlin.dsv41_sm90_mxfp8_gemv


@pytest.mark.parametrize("n,k", [*_SHAPES, (5120, 288), (1280, 5120), (4096, 1280)])
@pytest.mark.parametrize("m", [1, 2, 4, 8, 16, 32, 64, 128])
def test_sm90_dense_dispatch(kernel, sm90_gemv, m, n, k):
    torch.manual_seed(712)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    sw = torch.randint(119, 128, (n // 32, k // 32), device="cuda", dtype=torch.uint8)
    a, sa = kernel.dsv41_act_quant_fp8_ue8m0(x)
    expected = mx.reference_fp8_block32_gemm(a, sa, w, sw)
    actual = mx.fp8_block32_gemm(a, sa, w, sw)
    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
    if m <= 2:
        dest = torch.empty_like(actual)
        assert sm90_gemv(a, sa, w, sw, out=dest).data_ptr() == dest.data_ptr()
        assert torch.equal(actual, dest)
    assert torch.equal(mx.mxfp8_linear(x[:, None], w, sw)[:, 0], actual)
    dest = torch.empty_like(actual)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = mx.mxfp8_linear(x, w, sw, out=dest)
    assert replay is dest
    graph.replay()
    assert torch.equal(replay, actual)
    x.zero_()
    graph.replay()
    assert not replay.any()


@pytest.mark.parametrize("m", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("n,k", [(576, 5120), (1792, 5120), (4096, 1280),
                                 (5120, 1024), (5120, 288)])
def test_smallm_triton_parity(kernel, sm90_gemv, m, n, k):
    # Keep all partial sums exactly representable across different reduction trees.
    gen = torch.Generator(device="cuda").manual_seed(713)
    x = torch.randint(-8, 9, (m, k), device="cuda", generator=gen).bfloat16()
    x[:, :32] = 0
    x[:, 32:64] = 448
    w = torch.randint(-4, 5, (n, k), device="cuda", generator=gen).to(torch.float8_e4m3fn)
    sw = torch.randint(124, 128, (n // 32, k // 32), device="cuda", dtype=torch.uint8, generator=gen)
    a, sa = kernel.dsv41_act_quant_fp8_ue8m0(x)
    expected = kernel.dsv41_fp8_block32_gemm(a, sa, w, sw)
    assert torch.equal(sm90_gemv(a, sa, w, sw), expected)
    assert torch.equal(mx.mxfp8_linear(x, w, sw), expected)


@pytest.mark.parametrize("m", [1, 3, 7, 9, 15, 16])
def test_smallm_shared_w2(kernel, sm90_gemv, m):
    gen = torch.Generator(device="cuda").manual_seed(714)
    x = torch.randint(-48, 49, (m, 576), device="cuda", generator=gen).bfloat16() / 4
    w = torch.randn(5120, 288, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    sw = torch.randint(119, 128, (160, 9), device="cuda", dtype=torch.uint8, generator=gen)
    a, sa = kernel.dsv41_swiglu_clamp_quant_fp8_ue8m0(x, 10)
    expected = sm90_gemv(a, sa, w, sw)
    dest = torch.empty_like(expected)
    assert mx.swiglu_clamp_mxfp8_linear(x, 10, w, sw, out=dest) is dest
    if m <= 2:
        assert torch.equal(dest, expected)
    else:
        # DeepGEMM WGMMA FP8 accumulation can differ by up to 1 BF16 ULP from FP32 GEMV.
        torch.testing.assert_close(dest, expected, atol=0.125, rtol=2e-2)


@pytest.mark.parametrize("groups", [16, 17])
def test_sm90_gemv_width_boundary(sm90_gemv, groups):
    a = torch.ones(2, groups * 32, device="cuda").to(torch.float8_e4m3fn)
    w = torch.arange(1, 33, device="cuda")[:, None].expand(32, a.size(1))
    w = w.contiguous().to(a.dtype)
    scales = torch.full((2, groups), 127, device="cuda", dtype=torch.uint8)
    dest = torch.empty(2, 32, device="cuda", dtype=torch.bfloat16)
    result = sm90_gemv(a, scales, w, scales[:1], out=dest)
    assert result.data_ptr() == dest.data_ptr()
    assert torch.equal(dest, (w.float().sum(1).bfloat16()).expand_as(dest))
    with pytest.raises(RuntimeError, match="output"):
        sm90_gemv(a, scales, w, scales[:1], out=dest.float())


def test_sm90_dense_bytes_and_empty(sm90_gemv):
    gemv = sm90_gemv
    a = torch.ones(33, 32, device="cuda").to(torch.float8_e4m3fn)
    s = torch.full((33, 1), 127, device="cuda", dtype=torch.uint8)
    w = a[:32].view(torch.uint8)
    assert gemv(a[:0], s[:0], w, s[:1]).shape == (0, 32)
    s[-1] = 255
    out = gemv(a.view(torch.uint8), s, w, s[:1].view(torch.float8_e8m0fnu))
    assert out[:-1].eq(32).all() and out[-1].isnan().all()
    # A zero exponent byte is 2**-127, even with fast math enabled.
    s[0] = 0
    s[1] = 254
    assert gemv(a[:1], s[:1], w, s[1:2]).eq(32).all()
