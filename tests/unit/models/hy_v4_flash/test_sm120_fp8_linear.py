"""Check the SM120 projection backend boundary and scale layout on CPU."""
import sys
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import serving_attn
from batchgen_kernels.triton import sm120_fp8_gemm as gemm


@pytest.mark.parametrize("rows,k", [(3, 16384), (511, 384), (512, 384), (513, 16384)])
def test_sm120_projection_dispatch(monkeypatch, rows, k):
    weight = torch.empty((256, k), dtype=torch.float8_e4m3fn)
    scales = torch.arange(2 * (k // 128)).reshape(2, -1).bfloat16()
    linear = serving_attn.BlockFP8Linear(weight, scales)
    padded = 516 if rows == 513 else rows
    x_scales = torch.arange(padded * (k // 128), dtype=torch.float32).view(padded, -1)
    calls = []

    def quant(x):
        assert x.shape == (padded, k)
        return torch.empty_like(x, dtype=weight.dtype), x_scales.view(len(x), -1)

    def flashinfer_gemm(a, b, sa, sb, *, scale_major_mode, out_dtype):
        calls.append("flashinfer")
        assert a.shape == (padded, k) and b is linear.weight
        assert scale_major_mode == "K" and out_dtype == torch.bfloat16
        assert sa.is_contiguous() and sb.is_contiguous()
        torch.testing.assert_close(sa, x_scales)
        torch.testing.assert_close(sb, scales.float())
        return torch.ones((padded, 256), dtype=out_dtype)

    def small_gemm(a, sa, b, sb):
        calls.append("triton")
        assert a.shape == (rows, k) and b is linear.weight
        torch.testing.assert_close(sa, x_scales)
        torch.testing.assert_close(sb, scales.float())
        return torch.ones((rows, 256), dtype=torch.bfloat16)

    monkeypatch.setattr(serving_attn, "_is_sm120", lambda device: True)
    monkeypatch.setattr(gemm, "per_token_group128_fp8_quant", quant)
    monkeypatch.setattr(gemm, "sm120_block_fp8_gemm_small_m", small_gemm)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", SimpleNamespace(
        gemm_fp8_nt_groupwise=flashinfer_gemm,
    ))
    x = torch.zeros((2, 256, k) if rows == 512 else (rows, k), dtype=torch.bfloat16)
    out = linear(x)
    assert calls == (["triton"] if rows < 512 else ["flashinfer"])
    assert out.shape == (*x.shape[:-1], 256)
    assert out.dtype == torch.bfloat16 and torch.all(out == 1)
