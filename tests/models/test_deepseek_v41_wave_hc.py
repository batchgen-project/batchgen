"""Compare shifted HC decode kernels with independent FP32 operations."""

from unittest.mock import patch

import pytest
import torch

MODULE_CONTRACT = {
    "purpose": "Verify HC projection, collapse and residual on CUDA.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_hc",
        "batchgen_kernels.triton.dsv41_hc",
    ),
}


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90 or newer",
)
@pytest.mark.parametrize("m", [1, 4, 5, 8, 9, 16, 17, 32, 33, 64, 65, 128])
def test_shifted_hc(m):
    pytest.importorskip("triton")
    from batchgen.models.deepseek.deepseekv41_flash import serving_hc as hc
    from batchgen_kernels.triton import dsv41_hc as kernels

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        gen = torch.Generator(device="cuda").manual_seed(4107)

        def rand(*shape):
            return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float32)

        x = rand(m, 1, 4, 5120).bfloat16()
        args = (x, rand(24, 20480) / 20480**0.5, rand(3), rand(24))
        assert kernels._hc_mixes_split_k(m) == (128 if m <= 4 else 32)
        mixes = hc.hc_mixes(*args)
        torch.testing.assert_close(mixes, hc.reference_hc_mixes(*args), atol=1e-4, rtol=0)

        pre, post, comb = mixes
        weight = rand(5120)
        y = hc.reference_hc_pre(x, pre).float()
        inv = torch.rsqrt(y.square().mean(-1, keepdim=True) + 1e-6)
        expected = (y * inv * weight).bfloat16()
        actual = kernels.dsv41_hc_pre_rms(x, pre, weight, 1e-6)
        assert torch.equal(torch.nextafter(expected, actual), actual)

        branch = rand(m, 1, 5120).bfloat16()
        actual = kernels.dsv41_hc_post(branch, x, post, comb)
        expected = hc.reference_hc_post(branch, x, post, comb)
        assert torch.equal(torch.nextafter(expected, actual), actual)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="requires SM90 or newer",
)
@pytest.mark.parametrize("m", [0, 1, 8, 9, 16, 17, 32, 33, 63, 64, 65, 128])
def test_hc_post_pre_rms(m):
    pytest.importorskip("triton")
    from batchgen.models.deepseek.deepseekv41_flash import serving_hc as hc
    from batchgen_kernels.triton import dsv41_hc as kernels

    gen = torch.Generator(device="cuda").manual_seed(4110)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=gen, dtype=torch.float32)

    x = rand(m, 5120).bfloat16()
    residual = rand(m, 1 if m % 2 else 4, 5120).bfloat16().expand(-1, 4, -1)
    post, comb, pre, weight = rand(m, 4), rand(m, 4, 4), rand(m, 4), rand(5120)
    h = kernels.dsv41_hc_post(x, residual, post, comb)
    expected = kernels.dsv41_hc_pre_rms(h, pre, weight, 1e-6)

    def check(h_out, x_out):
        assert torch.equal(torch.nextafter(h, h_out), h_out)
        assert torch.equal(torch.nextafter(expected, x_out), x_out)

    with patch.object(kernels, "dsv41_hc_post", wraps=kernels.dsv41_hc_post) as tiled:
        check(*hc.hc_post_pre_rms(x, residual, post, comb, pre, weight, 1e-6))
        assert tiled.call_count == int(0 < m < 64)

    if m:
        h_out, x_out = torch.empty_like(h), torch.empty_like(expected)
        kernels.dsv41_hc_post_pre_rms_kernel[(m,)](
            x, residual, post, comb, pre, weight, h_out, x_out,
            residual.stride(0), residual.stride(1), 1e-6,
            D=5120, BLOCK=1024, num_warps=8, enable_fp_fusion=False,
        )
        check(h_out, x_out)


def test_hc_post_pre_rms_cpu():
    from batchgen.models.deepseek.deepseekv41_flash import serving_hc as hc

    x = torch.randn(8, 5120).bfloat16()
    residual = x[:, None].expand(-1, 4, -1)
    post, comb = torch.randn(8, 4), torch.randn(8, 4, 4)
    pre, weight = torch.randn(8, 4), torch.randn(5120)
    h = hc.reference_hc_post(x, residual, post, comb)
    actual = hc.hc_post_pre_rms(x, residual, post, comb, pre, weight, 1e-6)
    torch.testing.assert_close(actual, (h, hc.hc_pre_rms(h, pre, weight, 1e-6)), atol=0, rtol=0)
