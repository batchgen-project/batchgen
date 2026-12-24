"""CPU dispatch tests for SM120 block-scaled FP8 projections."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen_kernels.triton import sm120_fp8_gemm as gemm


@pytest.mark.parametrize("m, n, backend, rows", [
    (512, 576, "triton", 512),
    (513, 576, "triton", 513),
    (2048, 576, "triton", 2048),
    (511, 2048, "triton", 511),
    (512, 2048, "flashinfer", 512),
    (513, 2048, "flashinfer", 516),
])
def test_block_fp8_linear_dispatch(monkeypatch, m, n, backend, rows):
    k = 6144
    x = torch.empty((m, k), dtype=torch.bfloat16)
    w = torch.empty((n, k), dtype=torch.float8_e4m3fn)
    ws = torch.empty(((n + 127) // 128, k // 128), dtype=torch.float32)

    def quant(flat):
        q = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
        return q, flat.new_empty((len(flat), k // 128), dtype=torch.float32)

    out = x.new_empty((rows, n))
    triton = Mock(return_value=out)
    flashinfer = Mock(return_value=out)
    monkeypatch.setattr(gemm, "per_token_group128_fp8_quant", quant)
    monkeypatch.setattr(gemm, "sm120_block_fp8_gemm_small_m", triton)
    monkeypatch.setitem(sys.modules, "flashinfer.gemm", SimpleNamespace(gemm_fp8_nt_groupwise=flashinfer))

    result = gemm.sm120_block_fp8_linear(x, w, ws)
    assert result.shape == (m, n)
    if backend == "triton":
        flashinfer.assert_not_called()
        triton.assert_called_once()
        q, scales, _, _ = triton.call_args.args
    else:
        triton.assert_not_called()
        flashinfer.assert_called_once()
        q, _, scales, _ = flashinfer.call_args.args
    assert q.shape == (rows, k)
    assert scales.shape == (rows, k // 128)


@pytest.mark.parametrize("m", [1, 16, 17, 32, 160, 161, 512, 2048])
def test_select_single_cfg_block_width(m):
    assert gemm._select_single_cfg(m, 576, 16384)[1] == 64
    assert gemm._select_single_cfg(m, 2048, 16384)[1] == (128 if 16 < m <= 160 else 64)
