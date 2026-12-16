"""Compare shifted HC decode kernels with independent FP32 operations."""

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
@pytest.mark.parametrize("m", [1, 8, 9, 16, 17, 32, 33, 64, 65, 128])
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
        mixes = kernels.dsv41_hc_mixes(*args)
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
