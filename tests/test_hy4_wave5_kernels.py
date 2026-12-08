"""Wave 5 kernel contracts, runnable without CUDA or a Triton installation.

The CPU JIT-body interpreter checks indexing/math; it does not certify GPU
compilation or performance. CUDA parity tests also run when CUDA is available.
"""

import importlib.util
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4 import fused_ops
from batchgen.models.hy.hy_v4.model import hy4_hc_post


ROOT = Path(__file__).resolve().parents[1]
PARAMS = dict(magnitude=2.0, hc_eps=1e-6, ihc_norm_eps=1e-5, rms_eps=1e-5)


def _inputs(m=9, hc=4, hidden=64, dtype=torch.bfloat16, device="cpu"):
    generator = torch.Generator(device=device).manual_seed(51)

    def rand(*shape, dtype=torch.float32):
        return torch.randn(*shape, dtype=dtype, device=device, generator=generator)

    return dict(
        sub_out=rand(m, hidden, dtype=dtype), x=rand(m, hc, hidden, dtype=dtype),
        post_prev=rand(m, hc), hc_weight=rand(2 * hc, hc * hidden) * 0.03,
        hc_scale=rand(2), hc_base=rand(2 * hc), norm_weight=rand(hidden, dtype=dtype),
    )


def _sequential(inputs, num_valid):
    x = inputs["x"].clone()
    hy4_hc_post(inputs["sub_out"], x, inputs["post_prev"],
                inplace=True, num_valid_tokens=num_valid)
    normed, post = fused_ops.fused_ihc_pre_rmsnorm(
        x, inputs["hc_weight"], inputs["hc_scale"], inputs["hc_base"],
        inputs["norm_weight"], **PARAMS,
    )
    return x, normed, post


@pytest.mark.parametrize("m,hidden", [(0, 64), (1, 7), (8, 64), (9, 384), (17, 64), (2, 6144)])
@pytest.mark.parametrize("valid_kind", ["none", "zero", "partial", "full"])
@pytest.mark.parametrize("scalar,dtype", [(True, torch.int32), (False, torch.int64)])
def test_fused_ihc_eager_exact_parity(m, hidden, valid_kind, scalar, dtype):
    inputs = _inputs(m=m, hidden=hidden)
    n = {"none": m, "zero": 0, "partial": m // 2, "full": m}[valid_kind]
    nv = None if valid_kind == "none" else torch.tensor(n if scalar else [n], dtype=dtype)
    original = inputs["x"].clone()
    expected_x, expected_normed, expected_post = _sequential(inputs, nv)
    storage = inputs["x"].data_ptr()
    normed, post = fused_ops.fused_ihc_post_and_pre_rmsnorm(**inputs, **PARAMS, num_valid_tokens=nv)
    assert inputs["x"].data_ptr() == storage
    assert torch.equal(inputs["x"], expected_x)
    assert torch.equal(inputs["x"][n:], original[n:])
    assert torch.equal(normed, expected_normed)
    assert torch.equal(post, expected_post)
    assert normed.dtype == inputs["x"].dtype and post.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_fused_ihc_strided_inputs_and_carrier_rounding(dtype):
    inputs = _inputs(dtype=dtype)
    for name, value in inputs.items():
        backing = torch.empty((*value.shape[:-1], value.shape[-1] * 2), dtype=value.dtype)
        backing[..., ::2].copy_(value)
        inputs[name] = backing[..., ::2]
    nv = torch.tensor([4], dtype=torch.int64)
    expected_x, expected_normed, expected_post = _sequential(inputs, nv)
    actual_normed, actual_post = fused_ops.fused_ihc_post_and_pre_rmsnorm(
        **inputs, **PARAMS, num_valid_tokens=nv,
    )
    assert torch.equal(inputs["x"], expected_x)
    assert torch.equal(actual_normed, expected_normed)
    assert torch.equal(actual_post, expected_post)


@pytest.mark.parametrize("has_triton,reason", [(False, "Triton unavailable"), (True, "non-CUDA input")])
def test_fused_ihc_eager_warning(monkeypatch, caplog, has_triton, reason):
    monkeypatch.setattr(fused_ops, "HAS_TRITON", has_triton)
    fused_ops._warn_ihc_eager.cache_clear()
    with caplog.at_level(logging.WARNING):
        fused_ops.fused_ihc_post_and_pre_rmsnorm(**_inputs(), **PARAMS)
    assert f"uses eager execution: {reason}" in caplog.text
    fused_ops._warn_ihc_eager.cache_clear()


@pytest.mark.parametrize("name", ["x", "sub_out", "post_prev", "hc_weight", "hc_scale", "hc_base", "norm_weight"])
@pytest.mark.parametrize("bad", ["shape", "dtype", "device"])
def test_fused_ihc_rejects_invalid_inputs_before_mutation(name, bad):
    inputs = _inputs()
    if bad == "shape":
        inputs[name] = inputs[name][..., :-1] if name != "x" else inputs[name].flatten(1)
    elif bad == "dtype":
        inputs[name] = inputs[name].to(torch.int32)
    else:
        inputs[name] = inputs[name].to("meta")
    before = inputs["x"].clone() if inputs["x"].device.type == "cpu" else None
    with pytest.raises(ValueError):
        fused_ops.fused_ihc_post_and_pre_rmsnorm(**inputs, **PARAMS)
    if before is not None:
        assert torch.equal(inputs["x"], before)


@pytest.mark.parametrize("hc,hidden", [(0, 64), (4, 0)])
def test_fused_ihc_rejects_empty_reduction(hc, hidden):
    with pytest.raises(ValueError, match="positive"):
        fused_ops.fused_ihc_post_and_pre_rmsnorm(**_inputs(hc=hc, hidden=hidden), **PARAMS)


@pytest.mark.parametrize("nv", [2, True, [2], torch.tensor(2.0), torch.tensor(True),
                                torch.tensor(2, dtype=torch.int16), torch.tensor([]),
                                torch.tensor([1, 2]), torch.tensor([[2]]),
                                torch.empty((), dtype=torch.int64, device="meta")])
def test_fused_ihc_invalid_valid_tokens(nv):
    inputs = _inputs()
    before = inputs["x"].clone()
    with pytest.raises(ValueError, match="num_valid_tokens"):
        fused_ops.fused_ihc_post_and_pre_rmsnorm(**inputs, **PARAMS, num_valid_tokens=nv)
    assert torch.equal(inputs["x"], before)


@pytest.fixture
def cpu_module(monkeypatch):
    """Load only the requested module, with real JIT bodies and launch spies."""
    triton = types.ModuleType("triton")
    tl = types.ModuleType("triton.language")
    tl.constexpr = object
    triton.jit = lambda fn: fn
    triton.cdiv = lambda a, b: (a + b - 1) // b
    triton.next_power_of_2 = lambda n: 1 << (n - 1).bit_length()
    triton.language = tl
    monkeypatch.setitem(sys.modules, "triton", triton)
    monkeypatch.setitem(sys.modules, "triton.language", tl)
    weighted = types.ModuleType("batchgen_kernels.triton.moe_weighted_sum")

    def unexpected(*args, **kwargs):
        raise AssertionError("Unexpected GPU kernel in CPU test")

    weighted.moe_weighted_sum_triton = unexpected
    monkeypatch.setitem(sys.modules, weighted.__name__, weighted)

    def load(path):
        spec = importlib.util.spec_from_file_location("_wave5_" + Path(path).stem, ROOT / path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module, tl

    return load


class _Launch:
    def __init__(self, run):
        self.run = run

    def __getitem__(self, grid):
        return lambda *args, **kw: self.run(grid, args, kw)


class _Pointer:
    def __init__(self, tensor, offset=0, writes=None):
        size = tensor.untyped_storage().nbytes() // tensor.element_size() - tensor.storage_offset()
        self.data = tensor.as_strided((size,), (1,))
        self.offset, self.writes = offset, writes
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset, self.writes)


def _install_tl(tl):
    def load(ptr, mask=None, other=0):
        offsets = torch.as_tensor(ptr.offset).long()
        valid = torch.ones_like(offsets, dtype=torch.bool) if mask is None else torch.broadcast_to(mask, offsets.shape)
        selected = offsets[valid]
        assert torch.all((selected >= 0) & (selected < ptr.data.numel()))
        out = torch.full(offsets.shape, other, dtype=ptr.data.dtype)
        out[valid] = ptr.data[selected]
        return out

    def store(ptr, value, mask=None):
        offsets, value = torch.broadcast_tensors(torch.as_tensor(ptr.offset).long(), torch.as_tensor(value))
        valid = torch.ones_like(offsets, dtype=torch.bool) if mask is None else torch.broadcast_to(mask, offsets.shape)
        assert torch.all((offsets[valid] >= 0) & (offsets[valid] < ptr.data.numel()))
        ptr.data[offsets[valid]] = value[valid].to(ptr.data.dtype)
        if ptr.writes is not None:
            ptr.writes.extend(offsets[valid].tolist())

    def static_assert(condition):
        assert condition

    for name in ("int64", "float32", "arange", "zeros", "where", "rsqrt", "sigmoid"):
        setattr(tl, name, getattr(torch, name))
    tl.load, tl.store = load, store
    tl.sum = lambda value, axis: value.sum(dim=axis)
    tl.static_range, tl.static_assert = range, static_assert


def _run_body(body, tl, grid, args, kwargs, writes=None, carrier=None):
    def pointer(value):
        if isinstance(value, torch.Tensor):
            return _Pointer(value, writes=writes if value is carrier else None)
        return value

    options = {k: pointer(v) for k, v in kwargs.items()
               if k not in ("num_warps", "num_stages", "enable_fp_fusion")}
    for i in range(grid[0]):
        for j in range(grid[1] if len(grid) > 1 else 1):
            tl.program_id = lambda axis, i=i, j=j: torch.tensor((i, j)[axis])
            body(*(pointer(v) for v in args), **options)


@pytest.mark.parametrize("m,hc,hidden", [(0, 4, 64), (1, 3, 7), (8, 4, 256), (9, 3, 384), (17, 4, 64), (2, 4, 6144)])
@pytest.mark.parametrize("valid_kind", ["none", "zero", "partial", "full", "negative", "overfull"])
def test_ihc_real_jit_bodies_on_cpu(cpu_module, monkeypatch, m, hc, hidden, valid_kind):
    kernel, tl = cpu_module("batchgen/models/hy/hy_v4/fused_ops.py")
    _install_tl(tl)
    inputs = _inputs(m=m, hc=hc, hidden=hidden)
    # Exercise real strides and a non-zero offset in the mutable carrier.
    backing = torch.empty(m + 1, hc, hidden * 2, dtype=torch.bfloat16)
    carrier = backing[1:, :, ::2]
    carrier.copy_(inputs["x"])
    inputs["x"] = carrier
    n = {"none": m, "zero": 0, "partial": m // 2, "full": m, "negative": -1, "overfull": m + 1}[valid_kind]
    nv = None if valid_kind == "none" else torch.tensor([n], dtype=torch.int64)
    inputs["sub_out"][max(0, n):] = float("nan")
    expected_x, expected_normed, expected_post = _sequential(inputs, nv)
    body1, body2 = kernel._ihc_post_and_pre_stage1_tiled, kernel._ihc_pre_stage2_rmsnorm
    calls, writes = [], []

    def stage1(grid, args, kw):
        calls.append("stage1")
        assert kw["BLOCK_M"] == (8 if m <= 8 else 16)
        assert kw["BLOCK_K"] == min(256, hidden & -hidden)
        assert kw["num_warps"] == 4 and kw["enable_fp_fusion"] is False
        if hidden == 6144:
            assert kw["NUM_SPLITS"] == 96
        _run_body(body1, tl, grid, args, kw, writes, carrier)
        assert torch.equal(carrier, expected_x)
        # Each valid element is stored exactly once; padded elements are never stored.
        expected_offsets = {
            row * carrier.stride(0) + ch * carrier.stride(1) + d * carrier.stride(2)
            for row in range(min(m, max(0, n))) for ch in range(hc) for d in range(hidden)
        }
        assert len(writes) == len(expected_offsets) and set(writes) == expected_offsets
        partial = args[4]
        tiles = expected_x.float().reshape(m, kw["NUM_SPLITS"], kw["BLOCK_K"])
        torch.testing.assert_close(partial[:, :, 0], tiles.square().sum(-1), rtol=0, atol=0)
        weights = inputs["hc_weight"].reshape(2 * hc, kw["NUM_SPLITS"], kw["BLOCK_K"])
        for c in range(2 * hc):
            column = 1 + c if c < hc else 1 + kw["HC_POW2"] + c - hc
            torch.testing.assert_close(partial[:, :, column], (tiles * weights[c]).sum(-1), rtol=0, atol=0)

    def stage2(grid, args, kw):
        calls.append("stage2")
        assert kw["enable_fp_fusion"] is False
        _run_body(body2, tl, grid, args, kw)

    monkeypatch.setattr(kernel, "_ihc_post_and_pre_stage1_tiled", _Launch(stage1))
    monkeypatch.setattr(kernel, "_ihc_pre_stage2_rmsnorm", _Launch(stage2))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    normed, post = kernel.fused_ihc_post_and_pre_rmsnorm(**inputs, **PARAMS, num_valid_tokens=nv)
    assert calls == (["stage1", "stage2"] if m else [])
    assert torch.equal(carrier, expected_x)
    torch.testing.assert_close(normed.float(), expected_normed.float(), rtol=1e-2, atol=1.6e-2)
    torch.testing.assert_close(post, expected_post, rtol=2e-6, atol=2e-6)


def _mla_inputs(batch):
    return [torch.empty(batch, 1, 8, 512, dtype=torch.bfloat16),
            torch.empty(batch, 1, 8, 64, dtype=torch.bfloat16),
            torch.empty(2, 64, 1, 576, dtype=torch.bfloat16),
            torch.zeros(batch, 2, dtype=torch.int32), torch.ones(batch, dtype=torch.int32)]


@pytest.mark.parametrize("batch,splits", [(0, 16), (4, 16), (5, 8), (16, 8), (32, 4), (96, 4), (97, 2), (128, 2)])
@pytest.mark.parametrize("override", [None, 2, 16])
def test_mla_default_splits_and_pipeline(cpu_module, monkeypatch, batch, splits, override):
    kernel, _ = cpu_module("batchgen_kernels/triton/mla_h8_decode.py")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    calls = []
    expected = splits if override is None else override

    def stage1(grid, args, kw):
        assert grid == (batch, expected)
        assert kw["NUM_SPLITS"] == expected
        assert (kw["BLOCK_N"], kw["num_warps"], kw["num_stages"]) == (32, 4, 3)
        calls.append("stage1")

    monkeypatch.setattr(kernel, "_mla_h8_decode_stage1", _Launch(stage1))
    monkeypatch.setattr(kernel, "_mla_h8_decode_stage2", _Launch(lambda *args: calls.append("stage2")))
    out, lse = kernel.triton_mla_h8_decode(*_mla_inputs(batch), 0.125, num_splits=override)
    assert calls == ["stage1", "stage2"]
    assert out.shape == (batch, 1, 8, 512) and lse.shape == (batch, 8, 1)


@pytest.mark.parametrize("bad", ["heads", "rope", "dtype", "device", "lengths", "splits", "stride"])
def test_mla_validation_unchanged(cpu_module, monkeypatch, bad):
    kernel, _ = cpu_module("batchgen_kernels/triton/mla_h8_decode.py")
    inputs, splits = _mla_inputs(4), None
    if bad != "device":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    if bad == "heads":
        inputs[0] = torch.empty(4, 17, 512, dtype=torch.bfloat16)
    elif bad == "rope":
        inputs[1] = inputs[1][:1]
    elif bad == "dtype":
        inputs[0] = inputs[0].float()
    elif bad == "lengths":
        inputs[4] = torch.ones(8, dtype=torch.int32)[::2]
    elif bad == "splits":
        splits = 3
    elif bad == "stride":
        inputs[0] = torch.empty(4, 8, 1024, dtype=torch.bfloat16)[..., ::2]
    with pytest.raises((ValueError, AssertionError)):
        kernel.triton_mla_h8_decode(*inputs, 0.125, num_splits=splits)


def test_sparse_mla_pipeline_unchanged(cpu_module, monkeypatch):
    kernel, _ = cpu_module("batchgen_kernels/triton/mla_h8_decode.py")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    calls = []

    def stage1(grid, args, kw):
        assert kw["num_stages"] == 2 and kw["BLOCK_N"] == 32
        calls.append("stage1")

    monkeypatch.setattr(kernel, "_mla_h8_sparse_decode_stage1", _Launch(stage1))
    monkeypatch.setattr(kernel, "_mla_h8_decode_stage2", _Launch(lambda *args: calls.append("stage2")))
    kernel.triton_mla_h8_sparse_decode(*_mla_inputs(4), 0.125, num_splits=4)
    assert calls == ["stage1", "stage2"]


@pytest.mark.parametrize("numel,block_t,warps", [(256, 256, 4), (512, 512, 8), (1016, 512, 8), (1024, 1024, 8), (2048, 1024, 8)])
def test_dual_tile_alignment_launch(cpu_module, monkeypatch, numel, block_t, warps):
    kernel, _ = cpu_module("batchgen_kernels/triton/fused_moe_bf16.py")
    descriptor = SimpleNamespace(from_tensor=lambda *args: object())
    monkeypatch.setattr(kernel, "_get_tensor_descriptor_cls", lambda: descriptor)
    monkeypatch.setattr(kernel, "_get_moe_aux_resources", lambda dev: (None, None, None))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(multi_processor_count=8))
    calls = []

    class AlignmentReached(Exception):
        pass

    def align(grid, args, kw):
        calls.append(kw)
        assert grid == (1,) and args[-1] == numel
        assert (kw["BLOCK_T"], kw["num_warps"]) == (block_t, warps)
        raise AlignmentReached

    monkeypatch.setattr(kernel, "_align_dual_tile_kernel", _Launch(align))
    m = numel // 8
    with pytest.raises(AlignmentReached):
        kernel._fused_moe_bf16_dual_tile_tma(
            torch.empty(m, 64, dtype=torch.bfloat16), torch.empty(8, 128, 64, dtype=torch.bfloat16),
            torch.empty(8, 64, 64, dtype=torch.bfloat16), torch.ones(m, 8),
            torch.zeros(m, 8, dtype=torch.int32), swiglu_limit=7.0,
        )
    assert len(calls) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for compiled Triton parity")
@pytest.mark.parametrize("m,hidden", [(8, 6144), (9, 384), (96, 6144)])
@pytest.mark.parametrize("valid_kind", ["none", "zero", "partial", "full"])
def test_fused_ihc_cuda_parity(m, hidden, valid_kind):
    inputs = _inputs(m=m, hidden=hidden, device="cuda")
    n = {"none": m, "zero": 0, "partial": m // 2, "full": m}[valid_kind]
    nv = None if valid_kind == "none" else torch.tensor(n, device="cuda", dtype=torch.int32)
    expected_x, expected_normed, expected_post = _sequential(inputs, nv)
    normed, post = fused_ops.fused_ihc_post_and_pre_rmsnorm(**inputs, **PARAMS, num_valid_tokens=nv)
    assert torch.equal(inputs["x"], expected_x)
    torch.testing.assert_close(normed.float(), expected_normed.float(), rtol=1e-2, atol=1.6e-2)
    torch.testing.assert_close(post, expected_post, rtol=2e-6, atol=2e-6)
