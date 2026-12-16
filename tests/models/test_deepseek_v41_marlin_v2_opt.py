"""Marlin v2 tile contracts, grouped split reductions and V4.1 EP8 parity."""

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import serving_fp4_moe as moe
from batchgen.ops.moe import marlin_grouped_moe as marlin


@pytest.mark.parametrize(
    "variant,tile,plain,fused",
    [
        (0, (1, 16), (5, 107520), (4, 94464)),
        (1, (2, 16), (4, 102400), (3, 93696)),
        (2, (2, 8), (6, 101376), (6, 110080)),
        (3, (1, 8), (8, 102400), (8, 106752)),
        (4, (1, 4), (6, 50688), (6, 52992)),
    ],
)
def test_layout(variant, tile, plain, fused):
    assert marlin.MXFP4_V2_VARIANTS[variant] == tile
    for flag, expected in enumerate((plain, fused)):
        assert marlin.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected
        if marlin.is_marlin_mxfp4_available(2):
            assert marlin._module.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected


@pytest.mark.parametrize("variant", [-1, 5, 1.5, True])
def test_invalid_variant(variant):
    with pytest.raises(ValueError, match="variant"):
        marlin.marlin_mxfp4_v2_launch_config(variant)
    with pytest.raises(ValueError, match="multiple"):
        marlin._check_v2_variant(4, 96)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32, 64, 128])
def test_policy_and_workspace(tokens):
    expected = (4, 4, 2) if tokens <= 4 else (4, 2, 2) if tokens <= 16 else (0, 1, 1)
    for experts, lanes in ((48, 6), (16, 3)):
        assert moe._sm90_launch_policy(tokens, experts) == expected
        for splits, n, k in ((expected[1], 4608, 5120), (expected[2], 5120, 2304)):
            a = torch.empty(tokens * lanes, k, dtype=torch.bfloat16)
            p = torch.empty(splits, len(a), n) if splits > 1 else None
            marlin._check_v2_split(a, splits, p, n, k, experts, experts)
    for experts in (384, 128):
        assert moe._sm90_launch_policy(tokens, experts) == (2 if tokens <= 4 else 0, 1, 1)


def test_invalid_workspace():
    a = torch.empty(6, 512, dtype=torch.bfloat16)
    p = torch.empty(2, 6, 256)
    for splits, invalid in ((0, None), (5, None), (1, p), (2, None), (2, p.half()),
                            (2, p[:, :3]), (2, p.transpose(1, 2)), (2.0, p)):
        with pytest.raises(ValueError):
            marlin._check_v2_split(a, splits, invalid, 256, 512, 16, 16)
    with pytest.raises(ValueError):
        marlin._check_v2_split(a, 2, p, 256, 512, 16, 32)


def test_grouped_weights_and_foreign_tail():
    ids = torch.tensor([[5, -1, 0], [16, 2, 5]])
    routes = torch.tensor([[1., 2., 3.], [4., 0., 6.]])
    live = (ids >= 0) & (ids < 16) & (routes != 0)
    ptr, slots, _, capacity, _ = moe._route_layout(ids, 16, False, live=live)
    assert capacity == 6 and ptr[-1] == 3
    grouped = torch.zeros(capacity).scatter_(0, slots, routes.flatten())
    assert grouped[:3].tolist() == [3., 1., 6.]
    assert torch.equal(slots.view_as(ids) < ptr[-1], live)


sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9
    or not marlin.is_marlin_mxfp4_available(2),
    reason="requires SM90 and the Marlin v2 extension",
)


@sm90
@pytest.mark.parametrize("batch", [1, 4, 8, 16, 32])
def test_split_gemm_and_reductions(batch):
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin

    torch.manual_seed(batch)
    e, n, k = 16, 256, 18 * 128
    ids = torch.tensor([[7, 0, -1]], device="cuda").repeat(batch, 1)
    routes = torch.rand(ids.shape, device="cuda")
    ptr, slots, _, capacity, _ = moe._route_layout(ids, e, False, live=ids >= 0)
    counts = ptr.diff()
    a = torch.randint(-2, 3, (capacity, k), device="cuda").bfloat16()
    w, scales = pack_marlin(
        torch.randint(256, (e, n, k // 2), device="cuda", dtype=torch.uint8),
        torch.randint(121, 128, (e, n, k // 32), device="cuda", dtype=torch.uint8),
    )
    wp, sp = moe._expert_ptrs(w), moe._expert_ptrs(scales)

    def run(variant, splits):
        out = a.new_empty((capacity, n))
        cp = ptr[:-1].long() * (2 * n) + out.data_ptr()
        p = a.new_empty((splits, capacity, n), dtype=torch.float32) if splits > 1 else None
        marlin.marlin_grouped_m16_mxfp4_v2(
            a, wp, cp, sp, ptr[:-1], counts, e, n, k, ptr.new_empty(0), e, 1,
            (batch + 15) // 16, variant=variant, split_k=splits, partials=p,
        )
        if p is not None:
            out = marlin.marlin_v2_splitk_reduce_bf16(p, ptr[-1])
        return out[:2 * batch], p

    baseline, _ = run(0, 1)
    gate, up = baseline.float().chunk(2, dim=1)
    weights = routes.flatten()[slots.argsort()[:2 * batch]]
    expected = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10) * weights[:, None]
    for variant in (3, 4):
        for splits in (1, 2, 4):
            actual, p = run(variant, splits)
            assert torch.equal(actual, baseline)
            if p is not None:
                fused = marlin.marlin_v2_splitk_reduce_swiglu_clamp(p, ptr[-1], slots, routes)
                torch.testing.assert_close(fused[:2 * batch], expected.bfloat16())


@sm90
@pytest.mark.parametrize("experts,top_k", [(16, 3), (48, 6)])
def test_serving_ep8(experts, top_k, monkeypatch):
    # Embed a 32-channel oracle in the final group of each full-size projection.
    # All other channels are zero, so independent group quantization is unchanged.
    torch.manual_seed(experts)
    small, full = [], []
    for n, k in ((2304, 5120), (5120, 2304), (2304, 5120)):
        w = torch.randint(256, (experts, 32, 16), dtype=torch.uint8)
        s = torch.randint(124, 128, (experts, 32, 1), dtype=torch.uint8)
        small.extend((w, s))
        padded = torch.zeros(experts, n, k // 2, device="cuda", dtype=torch.uint8)
        scale = torch.full((experts, n, k // 32), 127, device="cuda", dtype=torch.uint8)
        padded[:, -32:, -16:] = w.cuda()
        scale[:, -32:, -1:] = s.cuda()
        full.extend((padded, scale))
    layer = moe.DeepSeekV41FP4MoEBackend(*full)
    for batch in (1, 4, 8, 16, 32):
        x = torch.randint(-2, 3, (batch, 32)).bfloat16()
        ids = torch.full((batch, top_k), experts, dtype=torch.long)
        ids[:, :3] = torch.tensor([7, -1, 0])
        routes = torch.rand(batch, top_k)
        routes[1::2, 0] = 0
        expected = moe.reference_eager_fp4_moe(x, ids, routes, *small)
        args = F.pad(x.cuda(), (5088, 0)), ids.cuda(), routes.cuda()
        actual = layer(*args)
        lanes = layer(*args, return_lanes=True)
        with monkeypatch.context() as patch:
            patch.setattr(moe, "_sm90_launch_policy", lambda *_: (0, 1, 1))
            baseline = layer(*args)
        torch.testing.assert_close(actual, baseline)
        torch.testing.assert_close(actual.cpu(), F.pad(expected, (5088, 0)))
        assert torch.equal(lanes.float().sum(1).bfloat16(), actual)
        assert not lanes.cpu()[(ids < 0) | (ids >= experts) | (routes == 0)].any()

        if batch == 4:
            # Capture after warmup. Replay must consume new device counts even
            # when no GEMM writes any partials and the workspace holds old data.
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replayed = layer(*args, return_lanes=True)
            graph.replay()
            assert torch.equal(replayed, lanes)
            args[2].zero_()
            graph.replay()
            assert not replayed.any()
