"""Blackwell (SM100/SM103) layout, UE8M0 weight prep, MoE routing, and FlashInfer plan tests for hy_v4_flash."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import FlashPhase
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
    HyV4FlashInitializer,
    plan_layout,
)
from batchgen.models.hy.hy_v4_flash import serving_attn, serving_moe
from batchgen.models.hy.hy_v4_flash.serving_attn import (
    BlockFP8Linear,
    requantize_block_fp8_to_ue8m0,
)
from batchgen_kernels.ue8m0 import ceil_to_ue8m0, validate_ue8m0_scales

_HF_CONFIG_DIR = Path(__file__).parent / "hf_config_tencent_hy4_flash.json"


def _make_args(**overrides):
    defaults = dict(
        gpu_arch="blackwell",
        world_size=8,
        nnodes=1,
        prefill_moe_mode="resident_ep",
        prefill_attention_tp=1,
        decode_attention_tp=1,
        enable_ep_with_offloading=False,
        ep_offloading_ratio=0.0,
        kv_dtype="bfloat16",
        debug_num_layers=None,
        rank=0,
        device=0,
        max_prompt_length=4096,
        max_decoding_length=128,
        cache_dir=str(_HF_CONFIG_DIR.parent),
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize("gpu_arch", ["hopper", "blackwell"])
def test_plan_layout_accepts_hopper_and_blackwell(gpu_arch):
    layout = plan_layout(_make_args(gpu_arch=gpu_arch))
    assert layout.prefill.attention.group_size == 1
    assert layout.prefill.moe.group_size == 8
    assert layout.decode.attention.group_size == 1
    assert layout.decode.moe.group_size == 8


@pytest.mark.parametrize("bad_arch", ["ampere", "ada", "sm80", "invalid"])
def test_plan_layout_rejects_unsupported_gpu_arch(bad_arch):
    with pytest.raises(UnsupportedLayoutError, match="requires Hopper or Blackwell"):
        plan_layout(_make_args(gpu_arch=bad_arch))


def test_initializer_preserves_blackwell_gpu_arch(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(_HF_CONFIG_DIR.read_text())
    init = HyV4FlashInitializer(_make_args(gpu_arch="blackwell", cache_dir=str(tmp_path)))
    assert init.engine_config.Basic_Config.gpu_arch == "blackwell"


def test_requantize_block_fp8_to_ue8m0_2d_and_3d():
    torch.manual_seed(0)
    for shape in ((256, 256), (130, 192), (4, 256, 128)):
        raw = torch.randn(shape, dtype=torch.float32) * 0.5
        scale_shape = (*shape[:-2], (shape[-2] + 127) // 128, (shape[-1] + 127) // 128)
        # Non-power-of-two positive scales
        old_scale = (torch.rand(scale_shape, dtype=torch.float32) * 0.3 + 0.15).to(torch.bfloat16)
        old_rep = old_scale.float().repeat_interleave(128, -2).repeat_interleave(128, -1)[
            ..., : shape[-2], : shape[-1]
        ]
        w_fp8 = (raw / old_rep).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        expected_deq = w_fp8.float() * old_rep

        w_new, s_new = requantize_block_fp8_to_ue8m0(w_fp8, old_scale)
        assert w_new.dtype == torch.float8_e4m3fn
        assert s_new.dtype == torch.float32
        validate_ue8m0_scales(s_new, "s_new")
        assert torch.equal(s_new, ceil_to_ue8m0(old_scale.float()))

        new_rep = s_new.repeat_interleave(128, -2).repeat_interleave(128, -1)[
            ..., : shape[-2], : shape[-1]
        ]
        actual_deq = w_new.float() * new_rep
        max_rel_err = (actual_deq - expected_deq).abs().max() / (expected_deq.abs().max() + 1e-6)
        assert max_rel_err < 0.08

        # Already-UE8M0 weights remain bit-identical on a second pass.
        w_again, s_again = requantize_block_fp8_to_ue8m0(w_new, s_new)
        assert torch.equal(w_again.view(torch.uint8), w_new.view(torch.uint8))
        assert torch.equal(s_again, s_new)


def test_requantize_block_fp8_rejects_nonfinite():
    w = torch.zeros((128, 128), dtype=torch.float8_e4m3fn)
    w[0, 0] = float("nan")
    s = torch.full((1, 1), 0.3, dtype=torch.float32)
    with pytest.raises(ValueError, match="non-finite FP8 weight"):
        requantize_block_fp8_to_ue8m0(w, s)


def test_block_fp8_linear_applies_ue8m0_only_when_required(monkeypatch):
    w = torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn)
    s = torch.full((1, 1), 0.3, dtype=torch.bfloat16)

    monkeypatch.setattr(serving_attn, "uses_ue8m0", lambda _dev: False)
    hopper_lin = BlockFP8Linear(w, s)
    assert torch.equal(hopper_lin.scale_inv, s.float())
    assert torch.equal(hopper_lin.weight.view(torch.uint8), w.view(torch.uint8))

    monkeypatch.setattr(serving_attn, "uses_ue8m0", lambda _dev: True)
    bw_lin = BlockFP8Linear(w, s)
    validate_ue8m0_scales(bw_lin.scale_inv, "bw_scale")
    assert torch.equal(bw_lin.scale_inv, ceil_to_ue8m0(s.float()))


def test_prepare_fp8_experts_ue8m0_rescales_gate_up_and_down():
    w13 = torch.full((2, 256, 128), 1.0, dtype=torch.float8_e4m3fn)
    s13 = torch.full((2, 2, 1), 0.3, dtype=torch.float32)
    w2 = torch.full((2, 128, 128), 1.0, dtype=torch.float8_e4m3fn)
    s2 = torch.full((2, 1, 1), 0.6, dtype=torch.float32)
    tensors = {
        "gate_up_proj": w13,
        "gate_up_proj_scale_inv": s13,
        "down_proj": w2,
        "down_proj_scale_inv": s2,
    }
    FlashPhase._prepare_fp8_experts_ue8m0(tensors)
    validate_ue8m0_scales(tensors["gate_up_proj_scale_inv"], "s13")
    validate_ue8m0_scales(tensors["down_proj_scale_inv"], "s2")


def test_grouped_fp8_routes_ue8m0_to_contiguous_and_refuses_masked(monkeypatch):
    calls = []
    monkeypatch.setattr(serving_moe, "uses_ue8m0", lambda _dev: True)
    monkeypatch.setattr(
        serving_moe,
        "_grouped_fp8_contiguous",
        lambda x, w, ids, exp: (calls.append("contiguous"), x)[1],
    )
    monkeypatch.setattr(
        serving_moe,
        "_grouped_fp8_masked",
        lambda x, w, ids, exp: (calls.append("masked"), x)[1],
    )
    experts = SimpleNamespace(
        down_proj=torch.zeros((2, 128, 128), dtype=torch.float8_e4m3fn),
        gate_up_proj_scale_inv=torch.ones((2, 2, 1), dtype=torch.float32),
        down_proj_scale_inv=torch.ones((2, 1, 1), dtype=torch.float32),
    )
    x = torch.zeros((4, 128), dtype=torch.bfloat16)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    w = torch.ones((4, 2), dtype=torch.float32)
    serving_moe._grouped_fp8(x, w, ids, experts)
    assert calls == ["contiguous"]


def test_attention_forwards_dense_flashinfer_plan(monkeypatch):
    seen = {}

    def fake_project(module, hidden, cos, sin):
        t = hidden.size(0)
        return (
            torch.zeros((t, 8), dtype=hidden.dtype),
            torch.zeros((t, 2, 8), dtype=hidden.dtype),
            torch.zeros((t, 2, 4), dtype=hidden.dtype),
            torch.zeros((t, 576), dtype=hidden.dtype),
        )

    def fake_prefill(module, hidden, nope, rope, new_kv, cu, max_len, *, flashinfer_plan=None):
        seen["plan"] = flashinfer_plan
        return hidden

    monkeypatch.setattr(serving_attn, "project_mla_2d", fake_project)
    monkeypatch.setattr(serving_attn, "prefill_dense_varlen_mla", fake_prefill)

    sentinel_plan = object()
    module = SimpleNamespace(
        rotary_emb=lambda pos: (None, None),
        compressed_indexer=None,
        post_proj_norm=lambda out: out,
    )
    hidden = torch.zeros((4, 16), dtype=torch.bfloat16)
    positions = torch.arange(4, dtype=torch.int32)
    slots = torch.zeros(4, dtype=torch.int32)
    block_table = torch.zeros((1, 1), dtype=torch.int32)
    kv_slots = torch.arange(4, dtype=torch.int32)
    kv_store = torch.zeros((1, 8, 1, 576), dtype=torch.bfloat16)
    cu = torch.tensor([0, 4], dtype=torch.int32)

    serving_attn.attention(
        module,
        hidden,
        positions,
        slots,
        block_table,
        kv_slots,
        kv_store,
        decode=False,
        dense_cu_seqlens=cu,
        max_fresh_length=4,
        dense_flashinfer_plan=sentinel_plan,
    )
    assert seen["plan"] is sentinel_plan


_SM10X = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires Blackwell SM100/SM103 GPU",
)


@_SM10X
def test_sm10x_block_fp8_linear_ue8m0_parity():
    torch.manual_seed(42)
    device = torch.device("cuda")
    raw_w = torch.randn((256, 256), dtype=torch.float32, device=device) * 0.25
    old_scale = (torch.rand((2, 2), dtype=torch.float32, device=device) * 0.2 + 0.1).to(torch.bfloat16)
    old_rep = old_scale.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
    w_fp8 = (raw_w / old_rep).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    lin = BlockFP8Linear(w_fp8, old_scale)
    validate_ue8m0_scales(lin.scale_inv, "lin.scale_inv")

    x = torch.randn((16, 256), dtype=torch.bfloat16, device=device)
    out = lin(x)
    ref = (x.float() @ (w_fp8.float() * old_rep).T).to(torch.bfloat16)
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0)
    assert cos > 0.99
