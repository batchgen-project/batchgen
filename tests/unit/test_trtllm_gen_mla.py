"""Empty-row masking contract of the shared trtllm-gen MLA decode launch (CPU).

``lengths_are_safe`` + ``mask_empty_lse=False`` is the decode-context-parallel
hot path: the selection transform already gave every empty row resident token
zero and length one, and the shard merge drops those rows through its exact
presence mask, so the launch must add no masking op before or after the
kernel. Every other combination keeps the original masking.
"""

from __future__ import annotations

import sys
import types

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from batchgen.ops.attention.mla import sparse_dispatch as sd
from batchgen.ops.attention.mla import trtllm_gen_mla

H, LORA, ROPE, PAGE, TOPK = 12, 512, 64, 64, 256
MASK_OPS = ("aten.eq.Scalar", "aten.masked_fill.Scalar", "aten.clamp.default")


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.setattr(sd, "_BACKEND", None)
    monkeypatch.setattr(sd, "_ANNOUNCED", set())
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_FI_WORKSPACE_BYTES", 64)
    monkeypatch.setattr(trtllm_gen_mla, "_DECODE_QUERY_TILES", {})
    monkeypatch.setattr(trtllm_gen_mla, "_CAPTURED_QUERY_TILES", set())


@pytest.fixture
def launches(monkeypatch):
    calls = []
    mla = types.ModuleType("flashinfer.mla")

    def trtllm(**kwargs):
        calls.append(kwargs)
        q = kwargs["query"]
        out = torch.ones(*q.shape[:3], kwargs["kv_lora_rank"], dtype=torch.bfloat16)
        if kwargs.get("return_lse"):
            return out, torch.full((q.shape[0] * q.shape[1], q.shape[2]), 2.0)
        return out

    mla.trtllm_batch_decode_with_kv_cache_mla = trtllm
    pkg = types.ModuleType("flashinfer")
    pkg.mla = mla
    monkeypatch.setitem(sys.modules, "flashinfer", pkg)
    monkeypatch.setitem(sys.modules, "flashinfer.mla", mla)
    return calls


def _inputs(safe):
    query = torch.randn(3, 1, H, LORA + ROPE).bfloat16()
    cache = torch.randn(4, PAGE, 1, LORA + ROPE).bfloat16()
    rows = torch.full((3, 1, TOPK), -1, dtype=torch.int32)
    rows[:, 0, :5] = torch.arange(5, dtype=torch.int32)
    lengths = torch.tensor([5, 0, 3], dtype=torch.int32)
    if safe:  # The selection transform's safe_empty form of row 1.
        rows[1, 0, 0], lengths[1] = 0, 1
    return query, cache, rows, lengths


def _decode(query, cache, rows, lengths, **kwargs):
    operations = []

    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            operations.append(str(func))
            return func(*args, **(kwargs or {}))

    with Observe():
        result = trtllm_gen_mla.trtllm_gen_mla_decode(
            query, cache, rows, lengths, kv_lora_rank=LORA, max_seq_len=TOPK,
            softmax_scale=0.07, sparse_top_k=TOPK, return_lse=True, **kwargs,
        )
    return result, operations


def test_safe_lengths_without_lse_masking_add_no_launches(launches):
    query, cache, rows, lengths = _inputs(safe=True)
    (out, lse), operations = _decode(
        query, cache, rows, lengths, lengths_are_safe=True, mask_empty_lse=False,
    )
    assert not any(op in operations for op in MASK_OPS), operations
    (call,) = launches
    assert call["block_tables"] is rows and call["seq_lens"] is lengths
    assert call["return_lse"] is True and call["return_lse_base"] == "basee"
    # The safe empty row is returned as computed; the merge's presence mask
    # (not the launch) excludes it.
    assert (out == 1).all() and lse.dtype == torch.float32 and (lse == 2).all()
    assert out.shape == (3, 1, H, LORA) and lse.shape == (3, 1, H)


def test_default_keeps_lse_masking_with_safe_lengths(launches):
    query, cache, rows, lengths = _inputs(safe=False)
    (out, lse), operations = _decode(query, cache, rows, lengths, lengths_are_safe=True)
    assert all(op in operations for op in MASK_OPS)
    (call,) = launches
    assert call["seq_lens"].tolist() == [5, 1, 3] and (call["block_tables"][1] == 0).all()
    assert (out[1] == 0).all() and torch.isneginf(lse[1]).all()
    assert (out[[0, 2]] == 1).all() and (lse[[0, 2]] == 2).all()


def test_unsafe_lengths_are_always_prepared_and_masked(launches):
    """``mask_empty_lse=False`` alone cannot skip masking: a zero-length row
    still needs a resident address and its garbage partial must not merge."""
    query, cache, rows, lengths = _inputs(safe=False)
    (out, lse), operations = _decode(query, cache, rows, lengths, mask_empty_lse=False)
    assert all(op in operations for op in MASK_OPS)
    (call,) = launches
    assert call["seq_lens"].tolist() == [5, 1, 3] and (call["block_tables"][1] == 0).all()
    assert (out[1] == 0).all() and torch.isneginf(lse[1]).all()


def test_sparse_decode_forwards_the_masking_choice(monkeypatch):
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: (10, 3))
    seen = []
    monkeypatch.setattr(trtllm_gen_mla, "trtllm_gen_mla_decode",
                        lambda *args, **kwargs: seen.append(kwargs) or "out")
    q_pe = torch.zeros(3, 1, H, ROPE).bfloat16()
    q_latent = torch.zeros(3, 1, H, LORA).bfloat16()
    cache = torch.zeros(4, PAGE, 1, LORA + ROPE).bfloat16()
    rows = torch.zeros(3, TOPK, dtype=torch.int32)
    lengths = torch.ones(3, dtype=torch.int32)
    sd.sparse_mla_decode(q_pe, q_latent, cache, rows, lengths, 0.07, return_lse=True,
                         lengths_are_safe=True, mask_empty_lse=False)
    sd.sparse_mla_decode(q_pe, q_latent, cache, rows, lengths, 0.07, return_lse=True)
    assert [(k["lengths_are_safe"], k["mask_empty_lse"]) for k in seen] == [
        (True, False), (False, True)]


def test_fa3_rejects_unmasked_lse(monkeypatch):
    monkeypatch.setattr(sd.torch.cuda, "get_device_capability", lambda *a: (9, 0))
    q_pe = torch.zeros(3, 1, H, ROPE).bfloat16()
    q_latent = torch.zeros(3, 1, H, LORA).bfloat16()
    cache = torch.zeros(4, PAGE, 1, LORA + ROPE).bfloat16()
    rows = torch.zeros(3, TOPK, dtype=torch.int32)
    with pytest.raises(sd.SparseMlaShapeError, match="require trtllm-gen"):
        sd.sparse_mla_decode(q_pe, q_latent, cache, rows, torch.ones(3, dtype=torch.int32),
                             0.07, mask_empty_lse=False)


def test_workspace_grows_for_lse_softmax_stats_and_refuses_capture_growth(monkeypatch, launches):
    # Large DCP8 batch (B=696, H=96 -> padded 128) needs >175 MiB for softmax stats
    # plus the base multi-CTA KV scratch.
    required = trtllm_gen_mla._required_workspace_bytes(696, 1, 128, return_lse=True)
    assert required > 183_500_800 + trtllm_gen_mla._FI_WORKSPACE_BYTES

    # Eager call with return_lse=True grows workspace from base size and reuses it
    # for subsequent smaller batches.
    small = trtllm_gen_mla.workspace(torch.device("cpu"))
    assert small.numel() == 64
    q = torch.zeros(4, 1, 96, LORA + ROPE).bfloat16()
    cache = torch.zeros(4, PAGE, 1, LORA + ROPE).bfloat16()
    rows = torch.zeros(4, 1, TOPK, dtype=torch.int32)
    lengths = torch.ones(4, dtype=torch.int32)
    trtllm_gen_mla.trtllm_gen_mla_decode(
        q, cache, rows, lengths, kv_lora_rank=LORA, max_seq_len=TOPK,
        softmax_scale=0.07, sparse_top_k=TOPK, return_lse=True,
    )
    grown = trtllm_gen_mla._FI_WORKSPACES[("cpu", None)]
    assert grown.numel() == trtllm_gen_mla._required_workspace_bytes(4, 1, 128, return_lse=True)
    assert launches[-1]["workspace_buffer"] is grown

    # Smaller subsequent call reuses the exact same tensor.
    trtllm_gen_mla.trtllm_gen_mla_decode(
        q[:2], cache, rows[:2], lengths[:2], kv_lora_rank=LORA, max_seq_len=TOPK,
        softmax_scale=0.07, sparse_top_k=TOPK, return_lse=True,
    )
    assert launches[-1]["workspace_buffer"] is grown

    # Growth during CUDA graph capture fails loud instead of silently reallocating.
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(trtllm_gen_mla.MlaShapeError, match="before capture"):
        trtllm_gen_mla.workspace(torch.device("cuda", 0), min_bytes=grown.numel() + 1024)
