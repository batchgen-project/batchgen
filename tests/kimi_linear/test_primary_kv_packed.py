"""Torch-only checks for the Kimi-K3.1 packed primary KV record and reader."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import primary_kv_decode
from batchgen.models.moonshotai.kimi_linear.kv_layout import (
    MLA_KV_FP8_NUM_SCALES,
    MLA_KV_FP8_ROPE_OFFSET,
    MLA_KV_FP8_TILE_SIZE,
    MLA_KV_LORA_RANK,
    MLA_KV_ROPE_HEAD_DIM,
    MLA_LATENT_DIM,
    fp8_decode_padded_heads,
    pack_primary_kv_fp8_packed,
    require_primary_kv_decode,
)
from batchgen.models.moonshotai.kimi_linear.primary_kv_decode import (
    clear_packed_sched_meta_cache,
    decode_packed_primary_kv,
)


def test_packed_primary_kv_round_trip_and_record_order():
    rng = torch.Generator().manual_seed(31)
    latent = (torch.randn((3, 2, MLA_LATENT_DIM), generator=rng) * 0.1).bfloat16()
    latent[..., :MLA_KV_FP8_TILE_SIZE] = 0
    latent[..., 2 * MLA_KV_FP8_TILE_SIZE:3 * MLA_KV_FP8_TILE_SIZE] *= 3
    packed = pack_primary_kv_fp8_packed(latent)
    assert packed.dtype == torch.uint8
    assert packed.shape == (3, 2, 656)

    reference, rope = latent.split((MLA_KV_LORA_RANK, MLA_KV_ROPE_HEAD_DIM), dim=-1)
    reference = reference.float().unflatten(-1, (MLA_KV_FP8_NUM_SCALES, MLA_KV_FP8_TILE_SIZE))
    actual_scales = packed[..., MLA_KV_LORA_RANK:MLA_KV_FP8_ROPE_OFFSET].view(torch.float32)
    torch.testing.assert_close(actual_scales, reference.abs().amax(-1) / 448, atol=0, rtol=0)
    values = packed[..., :MLA_KV_LORA_RANK].view(torch.float8_e4m3fn).float()
    tiles = values.unflatten(-1, (MLA_KV_FP8_NUM_SCALES, MLA_KV_FP8_TILE_SIZE))
    actual = (tiles * actual_scales.unsqueeze(-1)).double()
    reference = reference.double()
    # DeepGEMM calc_diff from the repository's FP8 validation rules.
    diff = 1 - 2 * (actual * reference).sum() / (actual.square() + reference.square()).sum()
    assert diff < 1e-3
    assert torch.equal(packed[..., MLA_KV_FP8_ROPE_OFFSET:].view(torch.bfloat16), rope)


@pytest.mark.parametrize("heads", [12, 96])
def test_fp8_decode_refuses_unpadded_head_counts_by_name(heads):
    with pytest.raises(ValueError, match=rf"fp8_e4m3.*{heads} padded.*\{{64, 128\}}"):
        require_primary_kv_decode("fp8_e4m3", heads)
    assert require_primary_kv_decode("bf16", heads) == "bfloat16"


@pytest.mark.parametrize("heads", [64, 128])
def test_fp8_decode_accepts_padded_head_counts(heads):
    assert require_primary_kv_decode("fp8_e4m3", heads) == "float8_e4m3fn"


@pytest.mark.parametrize("heads", [8, 12, 64, 128])
def test_fp8_decode_accepts_unpadded_heads_on_sm100(heads):
    assert require_primary_kv_decode("fp8_e4m3", heads, sm_major=10) == "float8_e4m3fn"
    assert fp8_decode_padded_heads(heads, sm_major=10) == heads


def test_fp8_decode_refuses_out_of_range_heads_on_sm100():
    with pytest.raises(ValueError, match="129.*SM100"):
        require_primary_kv_decode("fp8_e4m3", 129, sm_major=10)


@pytest.mark.parametrize(("heads", "padded_heads"), [(12, 64), (96, 128)])
def test_flash_mla_reads_resident_packed_cache(monkeypatch, heads, padded_heads):
    clear_packed_sched_meta_cache()
    query = torch.ones(2, 1, heads, MLA_LATENT_DIM, dtype=torch.bfloat16)
    packed = pack_primary_kv_fp8_packed(torch.zeros(3, 64, 1, MLA_LATENT_DIM))
    page_table = torch.tensor([[2, 1], [0, 0]], dtype=torch.int32)
    physical = torch.tensor([[129, 64, -1], [-1, -1, -1]], dtype=torch.int32)
    lengths = torch.tensor([2, 0], dtype=torch.int32)
    metadata = SimpleNamespace(have_initialized=False)
    flash_mla = ModuleType("flash_mla")

    def get_mla_metadata(cache_seqlens, q_per_k, heads_k, **kwargs):
        assert cache_seqlens is lengths
        assert (q_per_k, heads_k) == (padded_heads, 1)
        assert kwargs == {"num_heads_q": padded_heads, "is_fp8_kvcache": True, "topk": 64}
        return metadata, None

    def flash_mla_with_kvcache(
        q, k, table, lens, head_dim_v, schedule, num_splits, *,
        softmax_scale, causal, is_fp8_kvcache, indices,
        use_legacy=False, kv_format=None, heads_per_group=0,
    ):
        assert (use_legacy, kv_format, heads_per_group) == (True, "V32", 0)
        assert k is packed
        assert k.shape == (3, 64, 1, 656)
        assert k.dtype == torch.uint8
        assert k.stride(1) == 656
        assert table is page_table and lens is lengths
        assert schedule is metadata and num_splits is None
        assert is_fp8_kvcache and not causal and softmax_scale == 0.125
        assert head_dim_v == 512
        assert q.shape == (2, 1, padded_heads, 576)
        assert q.dtype == torch.bfloat16
        assert torch.equal(q[..., :heads, :], query)
        assert torch.count_nonzero(q[..., heads:, :]) == 0
        assert indices.shape == (2, 1, 64)
        assert indices.dtype == torch.int32
        assert torch.equal(indices[:, 0, :3], physical)
        assert (indices[:, 0, 3:] == -1).all()
        schedule.have_initialized = True
        out = torch.ones(2, 1, padded_heads, head_dim_v, dtype=q.dtype)
        lse = torch.ones(2, padded_heads, 1, dtype=torch.float32)
        out[1] = torch.nan
        lse[1] = torch.inf
        return out, lse

    flash_mla.get_mla_metadata = get_mla_metadata
    flash_mla.flash_mla_with_kvcache = flash_mla_with_kvcache
    monkeypatch.setitem(sys.modules, "flash_mla", flash_mla)
    out, lse = decode_packed_primary_kv(query, packed, page_table, physical, lengths, 0.125)
    assert out.shape == (2, 1, heads, MLA_KV_LORA_RANK)
    assert lse.shape == (2, 1, heads)
    assert (out[0] == 1).all() and (out[1] == 0).all()
    assert (lse[0] == 1).all() and torch.isneginf(lse[1]).all()
    clear_packed_sched_meta_cache()


def test_sm100_unpadded_heads_and_sched_meta_cache(monkeypatch):
    clear_packed_sched_meta_cache()
    monkeypatch.setattr(primary_kv_decode, "_device_sm_major", lambda _dev: 10)
    query = torch.ones(2, 1, 8, MLA_LATENT_DIM, dtype=torch.bfloat16)
    packed = pack_primary_kv_fp8_packed(torch.zeros(3, 64, 1, MLA_LATENT_DIM))
    page_table = torch.tensor([[2, 1], [0, 0]], dtype=torch.int32)
    physical = torch.tensor([[129, 64, -1], [-1, -1, -1]], dtype=torch.int32)
    lengths = torch.tensor([2, 0], dtype=torch.int32)
    meta_calls = 0
    seen_meta = []
    flash_mla = ModuleType("flash_mla")

    def get_mla_metadata(*_args, **_kwargs):
        nonlocal meta_calls
        meta_calls += 1
        return SimpleNamespace(have_initialized=False), None

    def flash_mla_with_kvcache(q, *_args, **kwargs):
        assert q.shape == (2, 1, 8, MLA_LATENT_DIM)
        sched = _args[4]
        sched.have_initialized = True
        seen_meta.append(sched)
        out = torch.ones(2, 1, 8, MLA_KV_LORA_RANK, dtype=q.dtype)
        out[1] = 0
        lse = torch.ones(2, 8, 1, dtype=torch.float32)
        lse[1] = torch.inf
        return out, lse

    flash_mla.get_mla_metadata = get_mla_metadata
    flash_mla.flash_mla_with_kvcache = flash_mla_with_kvcache
    monkeypatch.setitem(sys.modules, "flash_mla", flash_mla)

    # First call (eager warmup) initializes & caches sched_meta
    out1, lse1 = decode_packed_primary_kv(
        query, packed, page_table, physical, lengths, 0.125, return_lse=False
    )
    assert out1.shape == (2, 1, 8, MLA_KV_LORA_RANK)
    assert lse1 is None
    assert meta_calls == 1

    # Subsequent calls (including during CUDA graph capture) reuse cached sched_meta
    monkeypatch.setattr(primary_kv_decode, "_is_capturing", lambda _dev: True)
    out2, lse2 = decode_packed_primary_kv(
        query, packed, page_table, physical, lengths, 0.125, return_lse=False
    )
    assert meta_calls == 1
    assert seen_meta[0] is seen_meta[1]
    assert out2.shape == (2, 1, 8, MLA_KV_LORA_RANK)
    assert lse2 is None
    clear_packed_sched_meta_cache()
