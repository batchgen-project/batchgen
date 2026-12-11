"""Unit tests for HY4-required kernel primitives (CPU-safe, GPU-verified on H20).

Covers:
  - ``mla_paged_decode(..., return_lse=True)`` on FlashMLA and Blackwell
  - ``sparse_mla_decode`` / ``sparse_mla_prefill(..., return_lse=True)`` on FA3 and
    Blackwell with natural-log LSE
  - ``ResidentEPMoELayer`` non-local ``-1`` masking, ``swiglu_limit`` forwarding,
    and custom ``weight_keys`` in ``build_layer_shard``
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from batchgen.attention.mla import paged_decode, sparse_dispatch


class _DummyComm:
    def __init__(self):
        self.calls = []

    def change_state(self, enable=True):
        import contextlib

        @contextlib.contextmanager
        def _cm():
            yield

        return _cm()

    def all_gather(self, out, inp):
        world = out.shape[0] // inp.shape[0]
        out.copy_(inp.repeat(world, 1))

    def all_reduce(self, tensor, op=None):
        pass

    def reduce_scatter(self, out, inp, op=None):
        self.calls.append(("reduce_scatter", tuple(out.shape), tuple(inp.shape)))
        out.copy_(inp[: out.shape[0]])


def _load_resident_with_stub():
    mod_path = (
        Path(__file__).resolve().parents[1]
        / "batchgen"
        / "moe"
        / "fused_moe_bf16_resident.py"
    )
    pkg = types.ModuleType("batchgen_kernels")
    triton_pkg = types.ModuleType("batchgen_kernels.triton")
    kernel_mod = types.ModuleType("batchgen_kernels.triton.fused_moe_bf16")
    kernel_mod.fused_moe_bf16 = lambda *a, **kw: None
    triton_pkg.fused_moe_bf16 = kernel_mod
    pkg.triton = triton_pkg
    names = (
        "batchgen_kernels",
        "batchgen_kernels.triton",
        "batchgen_kernels.triton.fused_moe_bf16",
    )
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules["batchgen_kernels"] = pkg
    sys.modules["batchgen_kernels.triton"] = triton_pkg
    sys.modules["batchgen_kernels.triton.fused_moe_bf16"] = kernel_mod
    try:
        spec = importlib.util.spec_from_file_location("_resident_hy4_test", mod_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for n, prev in saved.items():
            if prev is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev


def test_mla_paged_decode_return_lse_flashmla(monkeypatch):
    monkeypatch.setattr(paged_decode, "_BACKEND", "flashmla")
    monkeypatch.setattr(paged_decode, "_FLASHMLA_DENSE_KWARGS", {})
    fake_out = torch.randn(2, 1, 8, 512, dtype=torch.bfloat16)
    fake_lse = torch.randn(2, 8, 1, dtype=torch.float32)

    fake_fm = types.ModuleType("flash_mla")
    fake_fm.flash_mla_with_kvcache = lambda *a, **kw: (fake_out, fake_lse)
    fake_fm.get_mla_metadata = lambda *a, **kw: (torch.empty(1), torch.empty(1))
    monkeypatch.setitem(sys.modules, "flash_mla", fake_fm)

    q = torch.zeros(2, 1, 8, 576, dtype=torch.bfloat16)
    k = torch.zeros(4, 64, 1, 576, dtype=torch.bfloat16)
    bt = torch.zeros(2, 4, dtype=torch.int32)
    sl = torch.tensor([10, 20], dtype=torch.int32)

    out_only = paged_decode.mla_paged_decode(q, k, bt, sl, 512, 0.0625)
    assert out_only is fake_out

    out, lse = paged_decode.mla_paged_decode(
        q, k, bt, sl, 512, 0.0625, return_lse=True
    )
    assert out is fake_out
    assert lse is fake_lse


def test_mla_paged_decode_return_lse_blackwell(monkeypatch):
    import math
    from batchgen.attention.mla.flashinfer_decode import FlashInferMLAPlan

    monkeypatch.setattr(paged_decode, "_BACKEND", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    q = torch.zeros(2, 1, 8, 576, dtype=torch.bfloat16)
    k = torch.zeros(4, 64, 1, 576, dtype=torch.bfloat16)
    bt = torch.zeros(2, 4, dtype=torch.int32)
    sl = torch.tensor([10, 20], dtype=torch.int32)
    def run(q_nope, q_pe, ckv, kpe, *, return_lse):
        assert return_lse
        assert ckv.data_ptr() == k.data_ptr()
        assert ckv.stride() == (64 * 576, 576, 1)
        assert kpe.data_ptr() == k.data_ptr() + 512 * k.element_size()
        assert q_nope.shape == (2, 8, 512) and q_pe.shape == (2, 8, 64)
        return torch.ones(2, 8, 512, dtype=q.dtype), torch.full((2, 8), 1.25)
    plan = FlashInferMLAPlan(types.SimpleNamespace(run=run),
        (2, 8, 512, 64, 64, q.dtype, q.device, 0.0625), torch.tensor([True, False]))
    out, lse = paged_decode.mla_paged_decode(q, k, bt, sl, 512, 0.0625,
        return_lse=True, flashinfer_plan=plan)
    assert out.shape == (2, 1, 8, 512) and lse.shape == (2, 8, 1)
    torch.testing.assert_close(lse[0], torch.full((8, 1), 1.25 * math.log(2.0)))
    assert not out[1].count_nonzero() and torch.isneginf(lse[1]).all()
    with pytest.raises(ValueError, match="requires a flashinfer_plan"):
        paged_decode.mla_paged_decode(q, k, bt, sl, 512, 0.0625, return_lse=True)


def test_sparse_mla_return_lse_fa3_and_blackwell(monkeypatch):
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "fa3")
    monkeypatch.setattr(sparse_dispatch, "_fa3_num_splits", lambda: 1)
    seen = []

    def _fake_fa3(**kwargs):
        seen.append(kwargs["return_softmax_lse"])
        out = torch.zeros(2, 1, 8, 512, dtype=torch.bfloat16)
        lse = torch.zeros(2, 8, 1, dtype=torch.float32)
        return (out, lse) if kwargs["return_softmax_lse"] else out

    monkeypatch.setattr(sparse_dispatch, "_fa3_with_kvcache", lambda: _fake_fa3)
    q_pe = torch.zeros(2, 1, 8, 64, dtype=torch.bfloat16)
    q_lat = torch.zeros(2, 1, 8, 512, dtype=torch.bfloat16)
    bk = torch.zeros(4, 64, 1, 576, dtype=torch.bfloat16)
    rows = torch.zeros(2, 16, dtype=torch.int32)
    lens = torch.tensor([8, 8], dtype=torch.int32)

    out_d, lse_d = sparse_dispatch.sparse_mla_decode(
        q_pe, q_lat, bk, rows, lens, 0.0625, return_lse=True
    )
    assert out_d.shape == (2, 1, 8, 512) and lse_d.shape == (2, 8, 1)
    out_p, lse_p = sparse_dispatch.sparse_mla_prefill(
        q_pe, q_lat, bk.view(-1, 576), rows, lens, 0.0625, return_lse=True
    )
    assert out_p.shape == (2, 1, 8, 512) and lse_p.shape == (2, 8, 1)
    assert seen == [True, True]

    monkeypatch.setattr(sparse_dispatch, "_BACKEND", "blackwell")
    def sparse(q, kv, indices, scale, **kwargs):
        assert kv.data_ptr() == bk.data_ptr()  # KV remains a view, never copied.
        assert kwargs["return_log2_lse"] is None
        assert kwargs["use_legacy"] is True
        return (torch.ones(2, 64, 512, dtype=torch.bfloat16), None, torch.full((2, 64), 1.25))
    monkeypatch.setitem(sys.modules, "flash_mla", types.SimpleNamespace(flash_mla_sparse_fwd=sparse))
    rows = torch.zeros(2, 128, dtype=torch.int32)
    lens = torch.tensor([8, 0], dtype=torch.int32)
    for op, kv in ((sparse_dispatch.sparse_mla_decode, bk),
                   (sparse_dispatch.sparse_mla_prefill, bk.view(-1, 576))):
        out, lse = op(q_pe, q_lat, kv, rows, lens, 0.0625, return_lse=True)
        assert out.shape == (2, 1, 8, 512) and lse.shape == (2, 8, 1)
        torch.testing.assert_close(lse[0], torch.full((8, 1), 1.25))
        assert torch.isneginf(lse[1]).all()
        assert not out[1].count_nonzero()


def test_resident_ep_nonlocal_sentinel_and_swiglu_limit(monkeypatch):
    mod = _load_resident_with_stub()
    captured = {}

    def _spy_kernel(all_tokens, w13, w2, masked_weight, local_ids, **kwargs):
        captured["masked_weight"] = masked_weight.clone()
        captured["local_ids"] = local_ids.clone()
        captured["kwargs"] = dict(kwargs)
        return all_tokens.clone()

    monkeypatch.setattr(mod, "fused_moe_bf16", _spy_kernel)
    mod.ResidentEPMoELayer.set_num_tokens_per_rank(2)
    try:
        # Rank 1 owns experts [8, 16).
        w13 = torch.zeros(8, 16, 4)
        w2 = torch.zeros(8, 4, 8)
        layer = mod.ResidentEPMoELayer(
            layer_idx=1, w13=w13, w2=w2, comm=_DummyComm(),
            world_size=2, rank=1, expert_start=8, swiglu_limit=10.0,
        )

        def _gate(x):
            n = x.shape[0]
            # Slot 0 is non-local (expert 3), slot 1 is local (expert 10 -> local 2).
            idx = torch.tensor([[3, 10]] * n, dtype=torch.int64)
            w = torch.tensor([[0.4, 0.6]] * n, dtype=torch.float32)
            return idx, w

        x = torch.ones(2, 4)
        out = layer.forward(x, _gate)
        assert out.shape == (2, 4)
        assert (captured["local_ids"][:, 0] == -1).all()
        assert (captured["local_ids"][:, 1] == 2).all()
        assert (captured["masked_weight"][:, 0] == 0.0).all()
        assert torch.allclose(captured["masked_weight"][:, 1], torch.full((4,), 0.6))
        assert captured["kwargs"] == {"swiglu_limit": 10.0}
    finally:
        mod.ResidentEPMoELayer.num_tokens_per_rank = None


def test_resident_ep_chunks_large_global_batches(monkeypatch):
    mod = _load_resident_with_stub()
    chunk_sizes = []

    def _spy_kernel(all_tokens, w13, w2, masked_weight, local_ids, **kwargs):
        chunk_sizes.append(int(all_tokens.shape[0]))
        return all_tokens * 2.0

    monkeypatch.setattr(mod, "fused_moe_bf16", _spy_kernel)
    monkeypatch.setattr(mod, "_MAX_GLOBAL_TOKENS", 8)
    mod.ResidentEPMoELayer.set_num_tokens_per_rank(5)
    try:
        comm = _DummyComm()
        layer = mod.ResidentEPMoELayer(
            layer_idx=1,
            w13=torch.zeros(4, 8, 4),
            w2=torch.zeros(4, 4, 4),
            comm=comm,
            world_size=4,
            rank=0,
            expert_start=0,
        )

        def _gate(x):
            n = x.shape[0]
            return torch.zeros((n, 2), dtype=torch.int64), torch.ones((n, 2))

        x = torch.arange(1, 21, dtype=torch.float32).view(5, 4)
        out = layer.forward(x, _gate)
        # chunk_ntp = 8 // 4 = 2 -> chunks of 2, 2, 1 local rows -> 8, 8, 4 global.
        assert chunk_sizes == [8, 8, 4]
        assert torch.equal(out, x * 2.0)
    finally:
        mod.ResidentEPMoELayer.num_tokens_per_rank = None


def test_build_layer_shard_custom_weight_keys():
    mod = _load_resident_with_stub()

    def _get(key):
        idx = int(key.rsplit("_", 1)[-1])
        return {
            "gate_proj.weight": torch.full((6, 4), float(idx + 1), dtype=torch.bfloat16),
            "up_proj.weight": torch.full((6, 4), float(idx + 101), dtype=torch.bfloat16),
            "down_proj.weight": torch.full((4, 6), float(idx + 201), dtype=torch.bfloat16),
        }

    w13, w2 = mod.build_layer_shard(
        _get, layer_idx=2, expert_start=8, num_local=2,
        hidden_size=4, intermediate_size=6, device="cpu",
        weight_keys=("gate_proj.weight", "up_proj.weight", "down_proj.weight"),
    )
    assert torch.equal(w13[0, :6], torch.full((6, 4), 9.0, dtype=torch.bfloat16))
    assert torch.equal(w13[0, 6:], torch.full((6, 4), 109.0, dtype=torch.bfloat16))
    assert torch.equal(w2[1], torch.full((4, 6), 210.0, dtype=torch.bfloat16))
