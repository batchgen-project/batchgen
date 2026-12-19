"""Wave 3 SM12x FlashInfer MXFP8xMXFP4 weight layout, masking and GPU parity."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import serving_fp4_moe as fp4

_SM120 = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 12,
    reason="requires SM120 CUDA device",
)


def test_sm120_pack_layout_and_restore_idempotence():
    e = 4
    w1 = torch.randint(0, 256, (e, 2304, 2560), dtype=torch.uint8)
    w3 = torch.randint(0, 256, (e, 2304, 2560), dtype=torch.uint8)
    s1 = torch.randint(114, 125, (e, 2304, 160), dtype=torch.uint8)
    s3 = torch.randint(114, 125, (e, 2304, 160), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (e, 5120, 1152), dtype=torch.uint8)
    s2 = torch.randint(114, 125, (e, 5120, 72), dtype=torch.uint8)

    raw_gu = torch.cat((w1, w3), dim=1)
    raw_gs = torch.cat((s1, s3), dim=1)

    # Non-owned copy path
    gu_w, gu_sf, _ = fp4._pack_sm120_projection(
        raw_gu, raw_gs, swap_halves=True, owned=False
    )
    assert torch.equal(gu_w[:, :2304], w3)
    assert torch.equal(gu_w[:, 2304:], w1)
    assert gu_sf.shape == (e, 40, 4 * 4608)

    dn_w, dn_sf, _ = fp4._pack_sm120_projection(
        w2, s2, swap_halves=False, owned=False
    )
    assert torch.equal(dn_w, w2)
    assert dn_sf.shape == (e, 18, 4 * 5120)

    # Owned in-place path preserves pointers and matches after DMA refill
    owned_gu = raw_gu.clone()
    owned_gs = raw_gs.clone()
    owned_dn = w2.clone()
    owned_ds = s2.clone()
    ptr_gu, ptr_gs = owned_gu.data_ptr(), owned_gs.data_ptr()
    w_out, sf_view, raw_ref = fp4._pack_sm120_projection(
        owned_gu, owned_gs, swap_halves=True, owned=True
    )
    assert w_out.data_ptr() == ptr_gu
    assert sf_view.data_ptr() == ptr_gs
    assert raw_ref.data_ptr() == ptr_gs
    assert torch.equal(w_out, gu_w)
    assert torch.equal(sf_view, gu_sf)

    # Simulate ResidentExperts.resume() DMA overwrite then restore_layout()
    owned_gu.copy_(raw_gu)
    owned_gs.copy_(raw_gs)
    owned_dn.copy_(w2)
    owned_ds.copy_(s2)
    fp4._pack_sm120_projection(w_out, raw_ref, swap_halves=True, owned=True)
    _, dn_view, _ = fp4._pack_sm120_projection(
        owned_dn, owned_ds, swap_halves=False, owned=True
    )
    assert torch.equal(w_out, gu_w)
    assert torch.equal(sf_view, gu_sf)
    assert torch.equal(dn_view, dn_sf)


def test_sm120_foreign_routes_masked_to_minus_one():
    seen = {}

    def make_ws(x, ids, experts):
        seen["ws_ids"] = ids.clone()
        return SimpleNamespace()

    def route_q0(x, ids, weights, experts, *, workspace, enable_pdl):
        seen["route_ids"] = ids.clone()
        seen["pdl_r"] = enable_pdl
        return (
            torch.zeros(experts + 1, dtype=torch.int32),
            torch.zeros(ids.numel(), dtype=torch.int32),
            weights.flatten(),
            torch.zeros(ids.numel(), x.size(1), dtype=torch.float8_e4m3fn),
            torch.zeros(ids.numel(), x.size(1) // 32, dtype=torch.uint8),
        )

    def out_sf_shape(total_pairs, inter, experts):
        return (total_pairs, inter // 32)

    def fc1(a_q, a_scale, w1, w1_sf, offsets, **kw):
        seen["fc1_limit"] = kw["swiglu_limit"]
        seen["fc1_act"] = kw["activation"]

    def fc2(q1, sf1, w2, w2_sf, offsets, token_map, pair_scales, n_tok, **kw):
        kw["out"].fill_(1.25)

    ops = (make_ws, route_q0, out_sf_shape, fc1, fc2, "SWIGLU")
    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 3, 7], [1, 0, 4]])
    weights = torch.tensor([[0.0, 0.5, 0.0], [0.25, 0.0, 0.75]])
    gate_up = (torch.empty(48, 4608, 2560, dtype=torch.uint8), torch.empty(48, 40, 18432, dtype=torch.uint8))
    down = (torch.empty(48, 5120, 1152, dtype=torch.uint8), torch.empty(48, 18, 20480, dtype=torch.uint8))

    out = fp4._run_sm120_once(ops, x, ids, weights, gate_up, down, 48)
    expected_ids = torch.tensor([[-1, 3, -1], [1, -1, 4]], dtype=torch.int32)
    assert torch.equal(seen["ws_ids"], expected_ids)
    assert torch.equal(seen["route_ids"], expected_ids)
    assert seen["fc1_limit"] == 10.0
    assert seen["fc1_act"] == "SWIGLU"
    assert torch.equal(out, torch.full_like(x, 1.25))


def test_sm120_q1_buffer_is_zero_initialized():
    """SM12x fc2 leaks FP8 NaN bytes past offsets[-1] if q1 is uninitialized."""
    seen = {}

    def make_ws(x, ids, experts):
        return object()

    def route_q0(x, ids, route_w, experts, *, workspace, enable_pdl):
        return (
            torch.zeros(experts + 1, dtype=torch.int32),
            torch.zeros(x.shape[0] * ids.shape[1], dtype=torch.int32),
            torch.zeros(x.shape[0] * ids.shape[1], dtype=torch.float32),
            torch.zeros(x.shape[0] * ids.shape[1], x.shape[1], dtype=torch.float8_e4m3fn),
            torch.zeros((1, 4), dtype=torch.int32),
        )

    def out_sf_shape(total_pairs, inter, experts):
        return (1, 4)

    def fc1(a_q, a_scale, w, s, offsets, **kwargs):
        seen["q1_nonzero"] = int((kwargs["out_q"].view(torch.uint8) != 0).sum().item())

    def fc2(q1, sf1, w, s, offsets, token_map, pair_scales, num_tokens, **kwargs):
        return kwargs["out"]

    ops = (make_ws, route_q0, out_sf_shape, fc1, fc2, "SWIGLU")
    x = torch.ones(4, 5120, dtype=torch.bfloat16)
    ids = torch.zeros((4, 3), dtype=torch.long)
    weights = torch.zeros((4, 3), dtype=torch.float32)
    gate_up = (torch.empty(16, 4608, 2560, dtype=torch.uint8), torch.empty(16, 40, 18432, dtype=torch.uint8))
    down = (torch.empty(16, 5120, 1152, dtype=torch.uint8), torch.empty(16, 18, 20480, dtype=torch.uint8))
    fp4._run_sm120_once(ops, x, ids, weights, gate_up, down, 16)
    assert seen["q1_nonzero"] == 0


@_SM120
def test_sm120_gpu_parity_and_graph_replay():
    gen = torch.Generator(device="cpu").manual_seed(7)
    experts = 16
    w1 = torch.randint(0, 256, (experts, 2304, 2560), dtype=torch.uint8, generator=gen)
    w3 = torch.randint(0, 256, (experts, 2304, 2560), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (experts, 5120, 1152), dtype=torch.uint8, generator=gen)
    s1 = torch.randint(116, 123, (experts, 2304, 160), dtype=torch.uint8, generator=gen)
    s3 = torch.randint(116, 123, (experts, 2304, 160), dtype=torch.uint8, generator=gen)
    s2 = torch.randint(116, 123, (experts, 5120, 72), dtype=torch.uint8, generator=gen)

    x = torch.randn(4, 5120, dtype=torch.bfloat16, generator=gen)
    ids = torch.tensor([[0, 3, 9], [1, 4, 12], [2, 5, 15], [0, 7, 11]], dtype=torch.long)
    weights = torch.tensor(
        [[0.0, 0.6, 0.0], [0.4, 0.3, 0.2], [0.0, 0.0, 0.0], [0.5, 0.0, 0.4]],
        dtype=torch.float32,
    )

    ref = fp4.reference_eager_fp4_moe(x, ids, weights, w1, s1, w2, s2, w3, s3)
    backend = fp4.DeepSeekV41FP4MoEBackend(
        w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda(), w3.cuda(), s3.cuda()
    )
    actual = backend(x.cuda(), ids.cuda(), weights.cuda()).cpu()
    # Idle row (all-zero weights) must remain exact zero.
    assert torch.equal(actual[2], torch.zeros_like(actual[2]))
    live_rows = [0, 1, 3]
    cos = F.cosine_similarity(
        actual[live_rows].float().flatten(), ref[live_rows].float().flatten(), dim=0
    ).item()
    assert cos >= 0.998, f"SM120 MoE parity cos={cos:.6f} < 0.998"

    # CUDA graph capture and replay
    gx = x.cuda().clone()
    gids = ids.cuda().clone()
    gw = weights.cuda().clone()
    _ = backend(gx, gids, gw)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        gout = backend(gx, gids, gw)
    gx.copy_(x.cuda())
    graph.replay()
    torch.cuda.synchronize()
    # WG_SCATTER uses non-deterministic BF16 atomicAdd across experts on the
    # same token, so graph replay can differ by up to 1 BF16 ULP (0.015625).
    gcos = F.cosine_similarity(
        gout[live_rows].cpu().float().flatten(),
        actual[live_rows].float().flatten(),
        dim=0,
    ).item()
    assert gcos >= 0.99999, f"SM120 graph replay cos={gcos:.6f}"
    torch.testing.assert_close(gout.cpu(), actual, atol=2e-2, rtol=2e-2)
