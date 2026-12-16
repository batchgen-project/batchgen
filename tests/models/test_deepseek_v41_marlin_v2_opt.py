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
        (5, (1, 8), (4, 51200), (4, 55552)),
    ],
)
def test_layout(variant, tile, plain, fused):
    assert marlin.MXFP4_V2_VARIANTS[variant] == tile
    for flag, expected in enumerate((plain, fused)):
        assert marlin.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected
        if marlin.is_marlin_mxfp4_available(2):
            assert marlin._module.marlin_mxfp4_v2_launch_config(variant, bool(flag)) == expected


@pytest.mark.parametrize("variant", [-1, 6, 1.5, True])
def test_invalid_variant(variant):
    with pytest.raises(ValueError, match="variant"):
        marlin.marlin_mxfp4_v2_launch_config(variant)
    with pytest.raises(ValueError, match="multiple"):
        marlin._check_v2_variant(4, 96)


@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32, 64, 128])
def test_policy_and_workspace(tokens):
    expected = {1: (4, 4, 2), 4: (4, 4, 2), 8: (4, 2, 2), 16: (4, 2, 2)}.get(
        tokens, (0, 1, 1))
    for experts, lanes in ((48, 6), (16, 3)):
        assert moe._sm90_launch_policy(tokens, experts) == expected
        for splits, n, k in ((expected[1], 4608, 5120), (expected[2], 5120, 2304)):
            a = torch.empty(tokens * lanes, k, dtype=torch.bfloat16)
            p = torch.empty(splits, len(a), n) if splits > 1 else None
            marlin._check_v2_split(a, splits, p, n, k, experts, experts)
    for experts in (384, 128):
        assert moe._sm90_launch_policy(tokens, experts) == (2 if tokens <= 4 else 0, 1, 1)


def test_active_contract():
    a = torch.empty(1, 512, dtype=torch.bfloat16)
    ids = torch.arange(16, dtype=torch.int32)
    count = ids[:1]
    marlin._check_v2_active(a, 16, 32, None, None)
    marlin._check_v2_active(a, 16, 16, ids, count)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.marlin_v2_compact_active_experts(ids)
    with pytest.raises(ValueError, match="active"):
        marlin._check_v2_active(a, 16, 32, ids, count)
    for bad_ids, bad_count in (
        (None, count), (ids, None), (ids.long(), count), (ids, count.long()),
        (ids[:-1], count), (ids, ids[:2]), (ids[:, None], count), (ids, count[0]),
        (ids.repeat(2)[::2], count), (ids.to("meta"), count), (ids, count.to("meta")),
    ):
        with pytest.raises(ValueError, match="active"):
            marlin._check_v2_active(a, 16, 16, bad_ids, bad_count)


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


def test_sm90_wrapper_validation():
    a = torch.empty(3, 32, dtype=torch.float8_e4m3fn)
    s = torch.empty(3, 1, dtype=torch.uint8)
    w = torch.empty(32, 32, dtype=a.dtype)
    raw = torch.empty(16, 32, 16, dtype=torch.uint8)
    ws = torch.empty(16, 32, 1, dtype=torch.uint8)
    ids = torch.arange(16, dtype=torch.int32)
    count = ids[:1]
    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    slots = torch.arange(3)
    routes = torch.ones(1, 3)
    ep = (a, s, raw, ws, ids, ids, ids, count)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.dsv41_sm90_mxfp8_gemv(a, s, w, s[:1])
    with pytest.raises(ValueError, match="CUDA"):
        marlin.dsv41_sm90_mxfp4_ep8_gemv(*ep)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.dsv41_sm90_gather_quant_fp8(x, slots, routes, count, 3)
    with pytest.raises(ValueError, match="CUDA"):
        marlin.dsv41_sm90_quant_fp8_live(x, count)
    with pytest.raises(ValueError, match="scales"):
        marlin.dsv41_sm90_mxfp8_gemv(a, s, w, s)
    with pytest.raises(TypeError, match="E4M3FN"):
        marlin.dsv41_sm90_mxfp8_gemv(x, s[:1], w, s[:1])
    with pytest.raises(ValueError, match="grouped routes"):
        marlin.dsv41_sm90_mxfp4_ep8_gemv(*ep, fused_swiglu=True)
    with pytest.raises(ValueError, match="slots"):
        marlin.dsv41_sm90_gather_quant_fp8(x, slots.int(), routes, count, 3)
    with pytest.raises(ValueError, match="count"):
        marlin.dsv41_sm90_quant_fp8_live(x, count.long())


@sm90
def test_sm90_quantizers():
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_act_quant_fp8_ue8m0

    x = torch.randn(3, 288, dtype=torch.bfloat16, device="cuda")
    x[:, :32] = 0
    x[:, 32:64] = 448
    slots = torch.tensor([2, -1, 4, 0, 1, 5], device="cuda")
    routes = torch.rand(3, 2, device="cuda")
    live = torch.tensor(3, dtype=torch.int32, device="cuda")
    q, s, grouped = marlin.dsv41_sm90_gather_quant_fp8(x, slots, routes, live, 2)
    assert torch.equal(grouped[:3], routes.flatten()[[3, 4, 0]])
    assert (q.dtype, s.dtype, grouped.dtype) == (torch.float8_e4m3fn, torch.uint8, torch.float32)
    rows = x[[1, 2, 0]]
    ref, scales = dsv41_act_quant_fp8_ue8m0(rows)
    padded = F.pad(rows, (0, 0, 0, 2), value=float("nan"))
    for data, exp in ((q, s), marlin.dsv41_sm90_quant_fp8_live(padded, live)):
        assert torch.equal(data[:3].view(torch.uint8), ref.view(torch.uint8))
        assert torch.equal(exp[:3], scales.view(torch.uint8))


@sm90
@pytest.mark.parametrize("experts", [16, 48])
def test_sm90_expert_tiles(experts):
    torch.manual_seed(713)
    x = torch.randn(19, 288).bfloat16()
    w = torch.randint(256, (experts, 64, 144), dtype=torch.uint8)
    s = torch.randint(118, 124, (experts, 64, 9), dtype=torch.uint8)
    r = torch.rand(19)
    counts = torch.zeros(experts, dtype=torch.int32)
    counts[[0, 3, experts - 1]] = torch.tensor([5, 6, 7], dtype=torch.int32)
    counts = counts.cuda()
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    active = marlin.marlin_v2_compact_active_experts(counts)
    q, sa = marlin.dsv41_sm90_quant_fp8_live(x.cuda(), counts.sum(dtype=torch.int32))
    args = q, sa, w.cuda(), s.cuda(), starts, counts, *active
    pair = marlin.dsv41_sm90_mxfp4_ep8_gemv(*args)
    act = marlin.dsv41_sm90_mxfp4_ep8_gemv(*args, grouped_routes=r.cuda(), fused_swiglu=True)
    ref = torch.cat([
        moe.reference_fp4_linear(x[lo:hi], w[e], s[e])
        for e, lo, hi in ((0, 0, 5), (3, 5, 11), (experts - 1, 11, 18))
    ])
    gate, up = ref.float().chunk(2, dim=1)
    expected = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10) * r[:18, None]
    torch.testing.assert_close(pair[:18].cpu(), ref, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(act[:18].cpu(), expected.bfloat16(), atol=3e-2, rtol=3e-2)


@sm90
@pytest.mark.parametrize("experts", [16, 48, 384, 417])
def test_compaction(experts):
    counts = torch.arange(experts, dtype=torch.int32, device="cuda") % 5 - 1
    for values in (counts, torch.zeros_like(counts)):
        ids, count = marlin.marlin_v2_compact_active_experts(values)
        expected = torch.where(values > 0)[0].int()
        assert ids.shape == (experts,) and count.shape == (1,)
        assert ids.dtype == count.dtype == torch.int32
        assert count.item() == len(expected)
        assert torch.equal(ids[:len(expected)], expected)


@sm90
@pytest.mark.parametrize("batch", [1, 4, 8, 16, 32])
def test_split_gemm_and_reductions(batch):
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin
    from batchgen_kernels.triton.dsv41_mxfp8 import dsv41_moe_quantize_kernel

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

    active = marlin.marlin_v2_compact_active_experts(counts)

    def run(variant, splits, schedule=(None, None)):
        out = a.new_empty((capacity, n))
        cp = ptr[:-1].long() * (2 * n) + out.data_ptr()
        p = a.new_empty((splits, capacity, n), dtype=torch.float32) if splits > 1 else None
        marlin.marlin_grouped_m16_mxfp4_v2(
            a, wp, cp, sp, ptr[:-1], counts, e, n, k, ptr.new_empty(0), e, 1,
            (batch + 15) // 16, variant=variant, split_k=splits, partials=p,
            active_experts=schedule[0], active_count=schedule[1],
        )
        if p is not None:
            out = marlin.marlin_v2_splitk_reduce_bf16(p, ptr[-1])
        return out[:2 * batch], p

    baseline, _ = run(0, 1)
    gate, up = baseline.float().chunk(2, dim=1)
    weights = routes.flatten()[slots.argsort()[:2 * batch]]
    expected = F.silu(gate.clamp_max(10)) * up.clamp(-10, 10) * weights[:, None]
    for variant in (3, 4, 5):
        for splits in (1, 2, 4):
            actual, p = run(variant, splits, active)
            assert torch.equal(actual, baseline)
            assert torch.equal(run(variant, splits)[0], actual)
            if p is not None:
                fused = marlin.marlin_v2_splitk_reduce_swiglu_clamp(p, ptr[-1], slots, routes)
                torch.testing.assert_close(fused[:2 * batch], expected.bfloat16())
                rounded = marlin.marlin_v2_splitk_reduce_swiglu_clamp(
                    p, ptr[-1], slots, routes, round_fp8=True)
                reference = torch.empty_like(fused)
                dsv41_moe_quantize_kernel[(capacity, 1)](
                    fused, torch.arange(capacity, device="cuda"), None, routes, reference,
                    None, ptr[-1], n // 2, 1, 4, False, False,
                )
                assert torch.equal(rounded[:2 * batch], reference[:2 * batch])


@sm90
def test_persistent_grid_reuses_shared_memory():
    from batchgen_kernels.triton.dsv41_marlin import pack_marlin

    # 288 live experts x 2 N tiles exceeds the 528-CTA grid even without splits.
    e, n, k = 384, 256, 512
    counts = (torch.arange(e, device="cuda") % 4 != 0).int()
    starts = counts.cumsum(0, dtype=torch.int32) - counts
    ids, count = marlin.marlin_v2_compact_active_experts(counts)
    a = torch.randint(-2, 3, (288, k), device="cuda").bfloat16()
    w, s = pack_marlin(
        torch.randint(256, (e, n, k // 2), device="cuda", dtype=torch.uint8),
        torch.full((e, n, k // 32), 127, device="cuda", dtype=torch.uint8),
    )
    wp, sp = moe._expert_ptrs(w), moe._expert_ptrs(s)
    for splits in (1, 2, 4):
        results = []
        for active, size in ((None, None), (ids, count)):
            out = a.new_empty((len(a), n))
            cp = starts.long() * (2 * n) + out.data_ptr()
            p = torch.empty(splits, len(a), n, device="cuda") if splits > 1 else None
            marlin.marlin_grouped_m16_mxfp4_v2(
                a, wp, cp, sp, starts, counts, e, n, k, starts.new_empty(0), e, 1, 1,
                variant=5, split_k=splits, partials=p, active_experts=active, active_count=size,
            )
            results.append(out if p is None else p)
        assert torch.equal(*results)


@sm90
@pytest.mark.parametrize("experts,top_k", [(16, 3), (48, 6)])
def test_serving_ep8(experts, top_k):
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
    layer.restore_layout()
    assert len(layer._gate_up) == len(layer._down) == 2
    assert layer._down[0].data_ptr() == full[2].data_ptr()
    batches = (1, 4, 5, 6, 7, 8, 16, 32, 64, 128)
    for batch in batches + ((768,) if experts == 16 else ()):
        x = torch.randint(-2, 3, (batch, 32)).bfloat16()
        ids = torch.full((batch, top_k), experts, dtype=torch.long)
        ids[:, :3] = torch.tensor([7, -1, 0])
        routes = torch.rand(batch, top_k)
        routes[1::2, 0] = 0
        expected = moe.reference_eager_fp4_moe(x, ids, routes, *small)
        args = F.pad(x.cuda(), (5088, 0)), ids.cuda(), routes.cuda()
        actual = layer(*args)
        lanes = layer(*args, return_lanes=True)
        torch.testing.assert_close(actual.cpu(), F.pad(expected, (5088, 0)), atol=3e-2, rtol=3e-2)
        assert torch.equal(lanes.float().sum(1).bfloat16(), actual)
        assert not lanes.cpu()[(ids < 0) | (ids >= experts) | (routes == 0)].any()

        # Capture after warmup. Replay must consume new device counts even
        # when no expert writes output and the workspace holds old data.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replayed = layer(*args, return_lanes=True)
        graph.replay()
        assert torch.equal(replayed, lanes)
        args[2].zero_()
        graph.replay()
        assert not replayed.any()
        args[2].copy_(routes)
        graph.replay()
        assert torch.equal(replayed, lanes)
