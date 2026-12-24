"""CPU unit tests for HY4 Flash on Hopper and SM120."""

import sys
from types import SimpleNamespace

import pytest
import torch

from batchgen.runtime import runtime_preflight
from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.ops.attention.mla import sparse_dispatch
from batchgen.config.config import detect_gpu_arch
from batchgen.models.hy.hy_v4 import serving_attn as hy4_attn
from batchgen.models.hy.hy_v4_flash import serving_attn as flash_attn
from batchgen.models.hy.hy_v4_flash import (
    serving_compressed_indexer as flash_idx,
)
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import plan_layout
from batchgen.models.hy.hy_v4_flash.serving_arch import is_sm120, layout_arch
from batchgen.ops.attention import flashinfer_plan


def test_detect_gpu_arch_sm120(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 0))
    assert detect_gpu_arch() == "sm120"
    assert flashinfer_plan.is_blackwell() is True


def test_runtime_preflight_sm120_contract_and_backend():
    contract = runtime_preflight._contract_for_capability("hy_v4_flash", (12, 0))
    assert "batchgen_kernels.triton.sm120_fp8_gemm" in contract.modules
    assert "batchgen_kernels.triton.sm120_fp8_moe" in contract.modules
    assert "batchgen_kernels.triton.sm120_sparse_mla" in contract.modules
    assert "batchgen_kernels.triton.sm120_compressed_indexer" in contract.modules
    assert "flashinfer" in contract.modules
    assert "libucx" in contract.modules
    assert "batchgen.models.hy.hy_v4_flash.config" in contract.modules
    assert contract.require_deepgemm is False
    assert "batchgen_kernels.attention._C_gqa_mha_decode_bf16" not in contract.extensions
    assert runtime_preflight._decode_backend_for_capability((12, 0), 140) == "sm120"

    with pytest.raises(runtime_preflight.RuntimePreflightError, match="no declared sm_120"):
        runtime_preflight._contract_for_capability("glm_moe_dsa", (12, 0))


@pytest.mark.parametrize("field,value,arch", [
    ("gpu_arch", "hopper", "hopper"), ("gpu_arch", "sm90", "hopper"),
    ("gpu_arch", "sm90a", "hopper"), ("gpu_arch", "sm120", "sm120"),
    ("machine_family", "Hopper", "hopper"), ("machine_family", "SM120", "sm120"),
    ("compute_capability", (9, 0), "hopper"), ("compute_capability", (12, 0), "sm120"),
])
def test_plan_layout_accepts_serving_arch(field, value, arch):
    args = SimpleNamespace(
        **{field: value},
        world_size=8,
        nnodes=1,
        prefill_moe_mode="resident_ep",
        prefill_attention_tp=1,
        decode_attention_tp=1,
    )
    layout = plan_layout(args)
    assert layout_arch(args) == arch
    assert layout.prefill.attention.group_size == 1
    assert layout.decode.moe.group_size == 8


@pytest.mark.parametrize("field,value,refused", [
    ("gpu_arch", "blackwell", "sm100/sm103"),
    ("gpu_arch", "sm100", "sm100"), ("gpu_arch", "sm103", "sm103"),
    ("machine_family", "blackwell_sm100", "sm100/sm103"),
    ("machine_family", "blackwell_sm103", "sm100/sm103"),
    ("compute_capability", (10, 0), "sm100"), ("compute_capability", (10, 3), "sm103"),
    ("compute_capability", (10, 1), "sm101"), ("compute_capability", (12, 1), "sm121"),
])
def test_plan_layout_refuses_unsupported_arch(field, value, refused):
    args = SimpleNamespace(**{"world_size": 8, "gpu_arch": "hopper", field: value})
    reason = f"hy_v4_flash support for {refused} is not yet implemented"
    with pytest.raises(UnsupportedLayoutError, match=reason) as exc:
        plan_layout(args)
    assert str(value) in str(exc.value)


def test_plan_layout_requires_consistent_architecture():
    with pytest.raises(UnsupportedLayoutError, match="requires gpu_arch"):
        plan_layout(SimpleNamespace(world_size=8))
    with pytest.raises(UnsupportedLayoutError, match="conflicting"):
        plan_layout(SimpleNamespace(world_size=8, gpu_arch="hopper", compute_capability=(12, 0)))


@pytest.mark.parametrize("capability", [(9, 0), (12, 0), (10, 0), (10, 3), (12, 1)])
def test_serving_device_dispatch(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    if capability in ((9, 0), (12, 0)):
        assert is_sm120(torch.device("cuda")) == (capability == (12, 0))
    else:
        with pytest.raises(UnsupportedLayoutError, match=f"sm{capability[0]}{capability[1]}"):
            is_sm120(torch.device("cuda"))


def test_project_calls_block_fp8_linear(monkeypatch):
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    s = torch.ones((1, 1), dtype=torch.bfloat16)
    lin = flash_attn.BlockFP8Linear(w, s)

    from batchgen_kernels.triton import sm120_fp8_gemm

    def project(x, weight, scale):
        assert weight is lin.weight and scale is lin.scale_inv
        return torch.full_like(x, 2.0)

    monkeypatch.setattr(sm120_fp8_gemm, "sm120_block_fp8_linear", project)
    monkeypatch.setattr(flash_attn, "_is_sm120", lambda _dev: True)
    out = hy4_attn._project(torch.ones((4, 128), dtype=torch.bfloat16), lin)
    assert out.shape == (4, 128)
    assert torch.all(out == 2.0)


def test_finish_absorbed_with_sink_applied_skips_double_sink():
    n, h, lora, v_dim, hidden_dim = 2, 4, 8, 8, 32
    module = SimpleNamespace(
        num_heads=h,
        v_head_dim=v_dim,
        attn_tp_size=1,
        _w_uv_t=torch.eye(lora, v_dim, dtype=torch.bfloat16).unsqueeze(0).expand(h, -1, -1).contiguous(),
        linear_gate=torch.nn.Linear(hidden_dim, h * v_dim, bias=False, dtype=torch.bfloat16),
        o_proj=torch.nn.Linear(h * v_dim, hidden_dim, bias=False, dtype=torch.bfloat16),
        learnable_sink_param=torch.full((h,), 10.0, dtype=torch.float32),
    )
    torch.nn.init.zeros_(module.linear_gate.weight)
    torch.nn.init.eye_(module.o_proj.weight)
    o_latent = torch.ones((n, 1, h, lora), dtype=torch.bfloat16)
    hidden = torch.ones((n, hidden_dim), dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="requires LSE"):
        hy4_attn.finish_absorbed_with_sink(module, o_latent, None, hidden, sink_applied=False)

    out = hy4_attn.finish_absorbed_with_sink(module, o_latent, None, hidden, sink_applied=True)
    # sigmoid(0) = 0.5, o_proj = I -> every element is 0.5 (no sink_param=10 attenuation).
    assert torch.allclose(out.float(), torch.full_like(out.float(), 0.5), atol=1e-2)


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("fmt,width,dtype", [("bf16", 576, torch.bfloat16), ("fp8_ds_mla", 656, torch.uint8)])
def test_sparse_dispatch_sm120(monkeypatch, decode, fmt, width, dtype):
    monkeypatch.setattr(sparse_dispatch, "_BACKEND", None)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a, **_kw: (12, 0))
    assert sparse_dispatch._backend() == "sm120"
    assert sparse_dispatch.graph_capturable()
    q_pe = torch.zeros((3, 1, 32, 64), dtype=torch.bfloat16)
    q_lat = torch.zeros((3, 1, 32, 512), dtype=torch.bfloat16)
    kv = torch.zeros((2, 64, 1, width) if decode else (128, width), dtype=dtype)
    rows = torch.zeros((3, 128), dtype=torch.int32)
    lens = torch.full((3,), 128, dtype=torch.int32)
    lse = torch.full((3, 32, 1), 0.75)

    def fake_sparse(pe, latent, cache, ids, lengths, scale, *, kv_format):
        assert kv_format == fmt and cache is kv
        assert pe is q_pe and latent is q_lat and ids is rows and lengths is lens and scale == 0.1
        return q_lat, lse

    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.sm120_sparse_mla",
                        SimpleNamespace(sm120_sparse_mla_forward=fake_sparse))
    run = sparse_dispatch.sparse_mla_decode if decode else sparse_dispatch.sparse_mla_prefill
    out, stats = run(q_pe, q_lat, kv, rows, lens, 0.1, return_lse=True)
    assert out is q_lat and stats is lse
    assert run(q_pe, q_lat, kv, rows, lens, 0.1) is q_lat


def test_prepare_decode_index_sm120(monkeypatch):
    monkeypatch.setattr(flash_idx, "_is_sm120", lambda _dev: True)
    positions = torch.tensor([100, -1], dtype=torch.int32)
    slots = torch.tensor([0, -1], dtype=torch.int32)
    page_table = torch.tensor([[3, 7], [1, 2]], dtype=torch.int32)
    dense_rows, scorer = flash_idx.prepare_decode_index("sparse", positions, slots, page_table)
    assert dense_rows is None
    tag, cu_q, row_num_groups, table, max_pools = scorer
    assert tag == "sm120"
    assert cu_q.tolist() == [0, 1, 2]
    assert row_num_groups.tolist() == [25, 0]
    assert table.shape == (2, 2)
    assert max_pools == 128


def test_score_sm120_multipage_planar_pack(monkeypatch):
    captured = {}

    def fake_coarse(q, w, cu_q, row_num_groups, block_table, pool_cache, max_pools):
        captured["pool_cache_shape"] = tuple(pool_cache.shape)
        captured["block_table"] = block_table.tolist()
        captured["max_pools"] = max_pools
        flat = pool_cache.view(pool_cache.shape[0], 64 * 132)
        captured["k_page2_g0"] = flat[2, :128].clone()
        captured["s_page2_g0"] = flat[2, 64 * 128 : 64 * 128 + 4].view(torch.float32).clone()
        return torch.zeros((q.shape[0], max_pools), dtype=torch.float32)

    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.sm120_compressed_indexer",
        SimpleNamespace(sm120_compressed_indexer_coarse_logits=fake_coarse),
    )
    monkeypatch.setattr(flash_idx, "_is_sm120", lambda _dev: True)
    monkeypatch.setattr(
        flash_idx,
        "transform",
        lambda q, pos, rope: (
            torch.zeros_like(q, dtype=torch.float8_e4m3fn),
            torch.ones((q.shape[0], q.shape[1], 1), dtype=torch.float32),
        ),
    )

    indexer = SimpleNamespace(
        query_projection=lambda x: torch.zeros((len(x), 16 * 128), dtype=torch.bfloat16),
        head_weight_projection=lambda x: torch.ones((len(x), 16), dtype=torch.bfloat16),
        rope=None,
    )
    groups = 150  # 3 pages of 64 groups (width=192)
    width = 192
    keys = torch.arange(groups * 128, dtype=torch.uint8).reshape(groups, 128).view(torch.float8_e4m3fn)
    scales = torch.arange(groups, dtype=torch.float32) + 1.0
    hidden = torch.zeros((4, 32), dtype=torch.bfloat16)
    latent = torch.zeros((4, 32), dtype=torch.bfloat16)
    positions = torch.tensor([600, 601, 602, 603], dtype=torch.int32)
    ends = torch.tensor([150, 150, 150, 150], dtype=torch.int32)

    selected = flash_idx.score(indexer, hidden, latent, positions, keys, scales, None, ends, width)
    assert selected.shape == (4, 2048)
    assert captured["pool_cache_shape"] == (3, 64, 132)
    assert captured["block_table"] == [[0, 1, 2]]
    assert captured["max_pools"] == 192
    assert torch.equal(captured["k_page2_g0"], keys.view(torch.uint8)[128])
    assert captured["s_page2_g0"].item() == pytest.approx(129.0)
