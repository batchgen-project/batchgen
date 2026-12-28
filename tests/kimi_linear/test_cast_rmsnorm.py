"""FP32 reduce-scatter must round to BF16 before RMSNorm."""
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import rmsnorm_triton as rms


def _reference(x, weight, eps):
    inv = 1.0 / torch.sqrt((x * x).mean(dim=1, keepdim=True) + eps)
    return (x * inv * weight.float()).bfloat16()


def test_cast_rmsnorm_launch_and_rounding(monkeypatch):
    class Kernel:
        def __getitem__(self, grid):
            assert grid == (3,)
            return self.run

        def run(self, x, weight, out, hidden, eps, sx, sy, **kwargs):
            assert (hidden, sx, sy) == (3584, 3600, 3616)
            assert kwargs == dict(BLOCK=4096, ROUND_INPUT=True, num_warps=8)
            out.copy_(_reference(x.bfloat16().float(), weight, eps))

    monkeypatch.setattr(rms, "_rmsnorm_row_kernel", Kernel(), raising=False)
    monkeypatch.setattr(rms, "triton", SimpleNamespace(
        next_power_of_2=lambda n: 1 << (n - 1).bit_length()), raising=False)
    x = torch.linspace(-2, 2, 3 * 3600).view(3, 3600)[:, :3584]
    w = torch.linspace(0.5, 1.5, 3584).bfloat16()
    slab = torch.zeros((3, 3616), dtype=torch.bfloat16)
    out = slab[:, :3584]
    assert rms.triton_cast_rmsnorm_bf16(x, w, 1e-6, out=out) is out
    assert torch.equal(out, _reference(x.bfloat16().float(), w, 1e-6))
    assert not torch.equal(out, _reference(x, w, 1e-6))
    assert not slab[:, 3584:].any()
    empty = rms.triton_cast_rmsnorm_bf16(x[:0], w, 1e-6)
    assert empty.shape == (0, 3584) and empty.dtype == torch.bfloat16


@pytest.mark.skipif(not torch.cuda.is_available() or not rms.triton_rmsnorm_available(),
                    reason="requires CUDA and Triton")
def test_cast_rmsnorm_gpu_bitwise():
    x = torch.randn(33, 3584, device="cuda", dtype=torch.float32)
    w = torch.randn(3584, device="cuda", dtype=torch.bfloat16)
    expected = rms.triton_rmsnorm(x.bfloat16(), w, 1e-6)
    actual = rms.triton_cast_rmsnorm_bf16(x, w, 1e-6)
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


def test_cast_norm_startup_entry(monkeypatch):
    from unittest.mock import Mock, patch

    from batchgen.models.moonshotai.kimi_linear import triton_prewarm as warm
    with patch.dict("sys.modules", {"fla.modules": Mock(), "fla.ops.kda": Mock()}):
        from batchgen.models.moonshotai.kimi_linear.model import KimiRMSNorm

        norm = KimiRMSNorm(3584).bfloat16()
        launch = Mock()
        monkeypatch.setattr(rms, "triton_cast_rmsnorm_bf16", launch)
        entries = warm.row_kernel_entries(
            norm, SimpleNamespace(routed_expert_hidden_size=3584), torch.bfloat16, "cpu"
        )
        next(entry for entry in entries if entry.name == "cast_rmsnorm/h3584").run()
        assert launch.call_count == len(warm.ROW_COUNTS)
        for call in launch.call_args_list:
            x, weight, eps = call.args
            assert x.dtype == torch.float32 and x.shape[1] == 3584
            assert weight is norm.weight and eps == norm.variance_epsilon
