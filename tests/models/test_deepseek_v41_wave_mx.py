"""Check dense activation scales and the shared expert's BF16 rounding."""

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_mxfp8 as mx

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
