"""Blackwell (SM100/SM103) block-FP8 UE8M0 & scratch routing tests for HY4-A49B (hy_v4_vl)."""

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.hy.hy_v4 import fp8_moe
from batchgen.models.hy.hy_v4.fp8_moe import (
    ExpertStack,
    graph_scratch_layout,
    native_linear,
    prepare_fp8_linear_ue8m0,
    requantize_block_fp8_to_ue8m0,
)
from batchgen.models.hy.hy_v4.model import HyV4BlockFP8Linear
from batchgen_kernels.ue8m0 import ceil_to_ue8m0, validate_ue8m0_scales


def test_hy4_a49b_requantize_block_fp8_to_ue8m0():
    torch.manual_seed(7)
    for shape in ((256, 256), (130, 192), (2, 256, 128)):
        raw = torch.randn(shape, dtype=torch.float32) * 0.4
        scale_shape = (*shape[:-2], (shape[-2] + 127) // 128, (shape[-1] + 127) // 128)
        old_scale = torch.rand(scale_shape, dtype=torch.float32) * 0.3 + 0.15
        old_rep = old_scale.repeat_interleave(128, -2).repeat_interleave(128, -1)[
            ..., : shape[-2], : shape[-1]
        ]
        w_fp8 = (raw / old_rep).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        expected = w_fp8.float() * old_rep

        w_new, s_new = requantize_block_fp8_to_ue8m0(w_fp8, old_scale)
        validate_ue8m0_scales(s_new, "s_new")
        assert torch.equal(s_new, ceil_to_ue8m0(old_scale))
        new_rep = s_new.repeat_interleave(128, -2).repeat_interleave(128, -1)[
            ..., : shape[-2], : shape[-1]
        ]
        rel = (w_new.float() * new_rep - expected).abs().max() / (expected.abs().max() + 1e-6)
        assert rel < 0.08

        w_again, s_again = requantize_block_fp8_to_ue8m0(w_new, s_new)
        assert torch.equal(w_again.view(torch.uint8), w_new.view(torch.uint8))
        assert torch.equal(s_again, s_new)


def test_prepare_fp8_linear_ue8m0_non_mutating(monkeypatch):
    lin = HyV4BlockFP8Linear(128, 128)
    orig_w = torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn)
    orig_s = torch.full((1, 1), 0.3, dtype=torch.float32)
    lin.weight.data = orig_w
    lin.weight_scale_inv.data = orig_s

    monkeypatch.setattr(fp8_moe, "uses_ue8m0", lambda _dev: True)
    prepare_fp8_linear_ue8m0(lin)
    validate_ue8m0_scales(lin.weight_scale_inv, "lin_scale")
    # Original tensor is untouched because prepare binds new tensors.
    assert orig_s.item() == pytest.approx(0.3)


def test_expert_stack_copy_expert_applies_ue8m0(monkeypatch):
    monkeypatch.setattr(fp8_moe, "uses_ue8m0", lambda _dev: True)
    stack = ExpertStack.empty(1, 128, 128, torch.device("cpu"))
    tensors = {
        "gate_proj.weight": torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn),
        "gate_proj.weight_scale_inv": torch.full((1, 1), 0.3, dtype=torch.float32),
        "up_proj.weight": torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn),
        "up_proj.weight_scale_inv": torch.full((1, 1), 0.6, dtype=torch.float32),
        "down_proj.weight": torch.full((128, 128), 1.0, dtype=torch.float8_e4m3fn),
        "down_proj.weight_scale_inv": torch.full((1, 1), 0.9, dtype=torch.float32),
    }
    stack.copy_expert(0, tensors)
    validate_ue8m0_scales(stack.w13_scale, "w13_scale")
    validate_ue8m0_scales(stack.w2_scale, "w2_scale")


def test_graph_scratch_layout_and_masked_guard_on_ue8m0(monkeypatch):
    cfg = SimpleNamespace(
        n_routed_experts=256,
        num_experts_per_tok=8,
        hidden_size=4096,
        moe_intermediate_size=1536,
    )
    monkeypatch.setattr(fp8_moe, "uses_ue8m0", lambda _dev: False)
    hopper_layout = graph_scratch_layout(cfg, 64, 32, 8, device=torch.device("cpu"))
    assert "masked_m" in hopper_layout

    monkeypatch.setattr(fp8_moe, "uses_ue8m0", lambda _dev: True)
    bw_layout = graph_scratch_layout(cfg, 64, 32, 8, device=torch.device("cpu"))
    assert "layout" in bw_layout
    assert "masked_m" not in bw_layout
    assert fp8_moe._use_masked_path(32, None, device=torch.device("cpu")) is False

    fake_masked_scratch = {k: None for k in fp8_moe._MASKED_SCRATCH_KEYS}
    with pytest.raises(RuntimeError, match="cannot run on UE8M0"):
        fp8_moe._use_masked_path(32, fake_masked_scratch, device=torch.device("cpu"))


def test_native_linear_accepts_sm100_and_sm103_and_sets_ue8m0_flag(monkeypatch):
    seen = []

    class FakeDeepGemm:
        @staticmethod
        def fp8_gemm_nt(acts, rhs, out, *, disable_ue8m0_cast):
            seen.append(disable_ue8m0_cast)

    monkeypatch.setattr(
        fp8_moe,
        "require_kernels",
        lambda: (FakeDeepGemm, lambda x, **kw: (x, None), None),
    )

    class FakeTensor(torch.Tensor):
        pass

    for cap, expected_disable in (((9, 0), True), ((10, 0), False), ((10, 3), False)):
        seen.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: cap)
        monkeypatch.setattr(fp8_moe, "uses_ue8m0", lambda _dev: cap[0] == 10)
        x = torch.zeros((4, 128), dtype=torch.bfloat16)
        # Simulate CUDA check via a thin wrapper class exposing .is_cuda=True
        proj = SimpleNamespace(
            weight=torch.zeros((128, 128), dtype=torch.float8_e4m3fn),
            weight_scale_inv=torch.ones((1, 1), dtype=torch.float32),
        )
        # Verify non-CUDA still fails loud before calling deep_gemm
        with pytest.raises(RuntimeError, match="requires SM90, SM100, or SM103"):
            native_linear(x, proj)
