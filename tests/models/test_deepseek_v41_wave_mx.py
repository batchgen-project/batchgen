"""Check dense activation scales and the shared expert's BF16 rounding."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_mxfp8 as mx
from tests.unit.test_ue8m0_quantization import functions

MODULE_CONTRACT = {
    "purpose": "Verify dense activation packing and fused shared quantization.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_mxfp8",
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


def test_gemv_grid():
    path = Path(__file__).resolve().parents[2] / "batchgen_kernels/triton/dsv41_mxfp8.py"
    config = functions(path, ["_select_fp8_gemm_config"], {})._select_fp8_gemm_config
    for n, k in _SHAPES:
        mode, _, bn, split, _, _ = config(1, n, k)
        assert mode == "gemv"
        assert ((n + bn - 1) // bn) * split >= 128
    assert config(1, 25600, 6144)[3] == 1


@pytest.mark.parametrize("major,m", [(9, 1), (9, 16), (9, 17), (12, 1), (12, 16)])
def test_linear_dispatch(monkeypatch, major, m):
    x = torch.empty(1, m, 32, dtype=torch.bfloat16)
    weight, scale = object(), object()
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
    if major == 9 and m <= 16:
        assert out is fused.return_value
        fused.assert_called_once_with(x, weight, scale)
        assert not (quant.called or swizzled.called or gemm.called)
    else:
        used, unused = (swizzled, quant) if major == 12 else (quant, swizzled)
        used.assert_called_once_with(x)
        gemm.assert_called_once_with(*used.return_value, weight, scale)
        assert out is gemm.return_value and not (unused.called or fused.called)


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
    actual = mx.mxfp8_linear(x[:, None], w, sw)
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
