"""CPU dispatch and arithmetic checks, plus native SM120 numerical comparisons."""
import ast
import inspect
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.hy.hy_v4_flash import serving_attn, serving_moe
from batchgen_kernels.triton import sm120_fp8_gemm as gemm
from batchgen_kernels.triton import sm120_fp8_moe as moe

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


@pytest.mark.parametrize("module", [serving_attn, serving_moe, gemm, moe])
def test_imports(module):
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""]
        else:
            continue
        roots = {name.split(".")[0] for name in names}
        if module in (gemm, moe):
            assert "batchgen" not in roots


def test_shapes_and_validation():
    q, scales = gemm.per_token_group128_fp8_quant(torch.empty(2, 0, 256, dtype=BF16))
    assert q.shape == (2, 0, 256) and q.dtype == FP8
    assert scales.shape == (2, 0, 2) and scales.dtype == torch.float32
    w = torch.empty(192, 256, dtype=FP8)
    y = gemm.sm120_block_fp8_gemm_small_m(q[0], scales[0], w, torch.ones(2, 2))
    assert y.shape == (0, 192) and y.dtype == BF16
    with pytest.raises(ValueError, match="128"):
        gemm.per_token_group128_fp8_quant(torch.empty(2, 127, dtype=BF16))
    with pytest.raises(ValueError, match="scales"):
        gemm.sm120_block_fp8_gemm_small_m(q[0], scales[0], w, torch.ones(1, 2))


class _Pointer:
    """Flat CPU buffer for running one program of the elementwise kernels."""
    def __init__(self, tensor, offset=0):
        self.data = tensor
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)
        self.offset = offset

    def __add__(self, offset):
        return _Pointer(self.data, self.offset + offset)


def test_elementwise_formulas(monkeypatch):
    def load(ptr, mask=None, other=0.0):
        if mask is None:
            return ptr.data[ptr.offset]
        idx = torch.where(mask, ptr.offset, 0)
        return torch.where(mask, ptr.data[idx], other)

    def store(ptr, value, mask=None):
        if mask is None:
            ptr.data[ptr.offset] = value
        else:
            m = mask.expand_as(ptr.offset)
            if ptr.data.dtype == FP8:
                ptr.data.view(torch.uint8)[ptr.offset[m]] = value.view(torch.uint8)[m]
            else:
                ptr.data[ptr.offset[m]] = value[m]

    tl = SimpleNamespace(
        program_id=lambda axis: torch.tensor(0), int64=torch.int64, float32=torch.float32,
        load=load, store=store, arange=torch.arange,
        maximum=lambda x, y: torch.maximum(torch.as_tensor(x), torch.as_tensor(y)),
        minimum=lambda x, y: torch.minimum(torch.as_tensor(x), torch.as_tensor(y)),
        max=torch.amax, abs=torch.abs, clamp=torch.clamp, sigmoid=torch.sigmoid,
        zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        static_range=range,
    )
    monkeypatch.setattr(gemm, "tl", tl)
    monkeypatch.setattr(moe, "tl", tl)
    quant = getattr(gemm._quant_kernel, "fn", gemm._quant_kernel)
    swiglu_q = getattr(moe._clamped_swiglu_fp8_quant_kernel, "fn", moe._clamped_swiglu_fp8_quant_kernel)
    gate = torch.tensor([-15, 15, 2, 2] * 32, dtype=BF16)
    up = torch.tensor([3, 3, -20, 20] * 32, dtype=BF16)
    q_act = torch.empty(128, dtype=FP8)
    s_act = torch.empty(1, dtype=torch.float32)
    swiglu_q(
        _Pointer(torch.cat((gate, up))), _Pointer(torch.tensor([0])),
        _Pointer(q_act), _Pointer(s_act), 128, 1, 10.0, True, 16,
    )
    expected = torch.nn.functional.silu(gate.float().clamp_max(10)) * up.float().clamp(-10, 10)
    ref_s = expected.abs().max().clamp_min(1e-10) / 448.0
    assert s_act[0] == pytest.approx(ref_s.item())
    torch.testing.assert_close(q_act.float(), (expected / ref_s).clamp(-448, 448).to(FP8).float())
    for x in (expected.bfloat16(), -expected.bfloat16(), torch.zeros_like(gate)):
        q = torch.empty_like(x, dtype=FP8)
        scale = torch.empty(1)
        quant(_Pointer(x), _Pointer(q), _Pointer(scale), 1, 8)
        ref_scale = x.float().abs().max().clamp_min(1e-10) / 448
        assert scale[0] == ref_scale
        torch.testing.assert_close(q.float(), (x.float() / ref_scale).clamp(-448, 448).to(FP8).float())


def test_block_scale_accumulation(monkeypatch):
    def load(ptr, mask=None, other=0.0):
        if mask is None:
            return ptr.data[ptr.offset]
        return torch.where(mask, ptr.data[torch.where(mask, ptr.offset, 0)], other)

    def store(ptr, value, mask):
        ptr.data[ptr.offset[mask]] = value[mask]

    tl = SimpleNamespace(
        program_id=lambda axis: (0, tile)[axis], arange=torch.arange,
        int64=torch.int64, float32=torch.float32, bfloat16=BF16,
        load=load, store=store, zeros=lambda shape, dtype: torch.zeros(shape, dtype=dtype),
        dot=lambda a, b, out_dtype: a.float() @ b.float(),
    )
    monkeypatch.setattr(gemm, "tl", tl)
    kernel = getattr(gemm._block_nt_kernel, "fn", gemm._block_nt_kernel)
    x = torch.ones(2, 256)
    x[:, 128:] = -2
    w = torch.ones(160, 256)
    xs = torch.tensor([[1., 2.], [3., 4.]])
    ws = torch.tensor([[.5, 1.], [2., .25]])
    y = torch.empty(2, 160, dtype=BF16)
    for tile in range(3):
        kernel(*[_Pointer(t.flatten()) for t in (x, xs, w, ws, y)], None, 2, 160, 256, 16, 64, False)
    ref = (x * xs.repeat_interleave(128, 1)) @ (
        w * ws.repeat_interleave(128, 0)[:160].repeat_interleave(128, 1)
    ).T
    torch.testing.assert_close(y, ref.bfloat16())


def _experts(device):
    return SimpleNamespace(
        gate_up_proj=torch.empty(2, 256, 128, dtype=FP8, device=device),
        gate_up_proj_scale_inv=torch.ones(2, 2, 1, device=device),
        down_proj=torch.empty(2, 128, 128, dtype=FP8, device=device),
        down_proj_scale_inv=torch.ones(2, 1, 1, device=device),
    )


@pytest.mark.parametrize("m,tile,masked", [(2, 16, True), (512, 32, True), (1025, 64, False)])
def test_moe_dispatch(monkeypatch, m, tile, masked):
    monkeypatch.setattr(serving_moe, "_is_sm120", lambda _: True)
    experts = _experts("cpu")
    x = torch.zeros(m, 128, dtype=BF16)
    ids = torch.tensor([[1, -1], [2, -1]], dtype=torch.int32).repeat((m + 1) // 2, 1)[:m]
    weights = torch.ones_like(ids, dtype=torch.float32)
    layout = torch.full((tile,), -1, dtype=torch.int32)
    layout[0] = 1
    positions = torch.full_like(ids, -1)
    positions[0, 0] = 0
    monkeypatch.setattr(
        moe, "per_token_group128_fp8_quant",
        lambda a: (a.to(FP8), torch.ones(len(a), 1)),
    )
    route = Mock(return_value=(
        torch.zeros(tile, 128, dtype=FP8), torch.ones(tile, 1), positions, layout,
    ))
    monkeypatch.setattr(moe, "_route_fp8", route)
    calls = []

    class Launch:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            return self.fn

    def block(q, xs, w, ws, out, routing, rows, n, k, bm, bn, mask, **_kwargs):
        assert routing is layout and rows == bm == tile and mask is masked
        assert out.shape == (tile, n) and out.dtype == BF16
        calls.append((w, ws))

    def activate_q(pair, routing, q_out, s_out, **kwargs):
        assert routing is layout and kwargs["LIMIT"] == 10.0
        q_out.zero_()
        s_out.fill_(1.0)

    def combine(values, pos, scores, out, rows, **kwargs):
        assert pos is positions and scores is weights and rows == m
        out.zero_()

    monkeypatch.setattr(gemm, "_block_nt_kernel", Launch(block))
    monkeypatch.setattr(moe, "_clamped_swiglu_fp8_quant_kernel", Launch(activate_q))
    monkeypatch.setattr(moe, "_compact_weighted_sum_kernel", Launch(combine))
    y = serving_moe.routed_shard(x, weights, ids, experts)
    assert route.call_count == 1
    assert calls == [(experts.gate_up_proj, experts.gate_up_proj_scale_inv),
                     (experts.down_proj, experts.down_proj_scale_inv)]
    assert y.shape == x.shape and y.dtype == BF16


@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
                    reason="requires SM120")
@pytest.mark.parametrize("m", [3, 512, 1025])
def test_native_experts(m):
    experts = _experts("cuda")
    eye = torch.eye(128, device="cuda")
    experts.gate_up_proj.copy_(torch.cat((eye, -eye)))
    experts.down_proj.copy_(eye)
    experts.down_proj_scale_inv[1] = 2
    ids = torch.tensor([[0, 1], [1, -1], [2, -1]], device="cuda", dtype=torch.int32)
    ids = ids.repeat((m + 2) // 3, 1)[:m]
    x = torch.full((m, 128), 16., device="cuda", dtype=BF16)
    y = moe.sm120_grouped_fp8_moe(x, torch.full_like(ids, .25, dtype=torch.float32), ids, experts)
    expected = torch.tensor([-75., -50., 0.], device="cuda", dtype=BF16).repeat((m + 2) // 3)[:m]
    torch.testing.assert_close(y, expected[:, None].expand_as(x))
