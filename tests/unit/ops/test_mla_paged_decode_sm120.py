"""CPU-only dispatch and tensor contract tests for SM120 dense paged MLA."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.attention.mla import paged_decode


@pytest.fixture(autouse=True)
def reset_backend(monkeypatch):
    monkeypatch.setattr(paged_decode, "_BACKEND", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))


@pytest.mark.parametrize("major, expected", [
    (9, "flashmla"), (10, "flashinfer-trtllm-gen"), (12, "triton-sm120"),
])
def test_backend(monkeypatch, major, expected):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 0))
    assert paged_decode._backend() == expected


@pytest.mark.parametrize("major", [8, 11])
def test_unsupported_backend(monkeypatch, major):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (major, 0))
    with pytest.raises(RuntimeError, match=rf"compute capability {major}\.x"):
        paged_decode._backend()


def test_sm120_graph_inputs():
    lengths = torch.tensor([1, 130], dtype=torch.int32)
    assert paged_decode.graph_capturable()
    assert paged_decode.block_table_width(3, 64) == 3
    assert paged_decode.decode_schedule(lengths, 12) == paged_decode.DecodeSchedule()


@pytest.fixture
def kernels(monkeypatch):
    module = ModuleType("batchgen_kernels.triton.mla_h8_decode")
    module.triton_mla_h8_decode = Mock()
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def inputs(heads):
    query = torch.randn(2, 1, heads, 576, dtype=torch.bfloat16)
    cache = torch.empty(4, 64, 1, 576, dtype=torch.bfloat16)
    table = torch.tensor([[0, -1, -1], [1, 2, 3]], dtype=torch.int32)
    lengths = torch.tensor([1, 130], dtype=torch.int32)
    return query, cache, table, lengths


@pytest.mark.parametrize("heads", [8, 12, 16, 64])
@pytest.mark.parametrize("return_lse", [False, True])
def test_sm120_decode(kernels, heads, return_lse):
    query, cache, table, lengths = inputs(heads)
    out = torch.empty(2, 1, heads, 512, dtype=torch.bfloat16)
    lse = torch.empty(2, heads, 1, dtype=torch.float32)
    if heads == 64:
        kernels.triton_mla_paged_decode = Mock()
        decode = kernels.triton_mla_paged_decode
    else:
        decode = kernels.triton_mla_h8_decode
    decode.return_value = (out, lse)

    result = paged_decode.mla_paged_decode(
        query, cache, table, lengths, 512, 0.125, return_lse=return_lse
    )

    decode.assert_called_once()
    if heads == 64:
        kernels.triton_mla_h8_decode.assert_not_called()
    nope, rope, kv, pages, seqlens, scale = decode.call_args.args
    assert nope.shape == (2, 1, heads, 512) and nope.is_contiguous()
    assert rope.shape == (2, 1, heads, 64) and rope.is_contiguous()
    assert nope.dtype == rope.dtype == torch.bfloat16
    assert torch.equal(nope, query[..., :512])
    assert torch.equal(rope, query[..., 512:])
    assert kv is cache and pages is table and seqlens is lengths
    assert scale == 0.125
    if return_lse:
        assert isinstance(result, tuple)
        result, actual_lse = result
        assert actual_lse is lse
        assert actual_lse.shape == (2, heads, 1) and actual_lse.dtype == torch.float32
    assert result is out
    assert result.shape == (2, 1, heads, 512) and result.dtype == torch.bfloat16


@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_missing_wide_kernel(kernels, return_lse, explicit_none):
    if explicit_none:
        kernels.triton_mla_paged_decode = None
    with pytest.raises(RuntimeError, match="triton_mla_paged_decode"):
        paged_decode.mla_paged_decode(*inputs(64), 512, 0.125, return_lse=return_lse)
    kernels.triton_mla_h8_decode.assert_not_called()
