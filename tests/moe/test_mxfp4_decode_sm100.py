"""Native shuffled MXFP4 decode, from prepared store bytes to finalized BF16."""

import pytest
import torch

from ._loader import load_moe_modules

load_moe_modules()
from batchgen.ops.moe.fused_moe_mxfp4_backends import BatchGenSm100Mxfp4RoutedRunner


def test_device_gate_precedes_extension_load():
    w = torch.empty(1, dtype=torch.uint8)
    with pytest.raises(NotImplementedError, match="SM100 or SM103"):
        BatchGenSm100Mxfp4RoutedRunner(w, w, w, w, num_experts=1, top_k=1)


blackwell = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="requires SM100 or SM103",
)


@blackwell
@pytest.mark.parametrize(
    "tokens,inter,start",
    [
        (1, 384, 5),
        (8, 384, 0),
        (16, 384, 5),
        (19, 3072, 5),
        (32, 384, 0),
        (64, 384, 0),
        (128, 384, 0),
        (256, 384, 5),
        (360, 384, 0),
        (512, 3072, 5),
    ],
)
def test_shuffled_store_eager_and_graph(tokens, inter, start):
    from batchgen.ops.moe.expert_store_shuffle import _shuffle_one_expert
    from batchgen.ops.moe.marlin_weight_prep import _mxfp4_dequant_via_unpack

    torch.manual_seed(42)
    device = torch.device("cuda", torch.cuda.current_device())
    h, local, top_k = 3584, 3, 4
    w1_raw, w3_raw, w2_raw = [], [], []
    blocks_lists = ([], [], [], [])
    cache = {}
    for _ in range(local):
        g1 = torch.randint(0, 256, (inter, h // 2), dtype=torch.uint8, device=device)
        s1 = torch.randint(120, 125, (inter, h // 32), dtype=torch.uint8, device=device)
        g3 = torch.randint(0, 256, (inter, h // 2), dtype=torch.uint8, device=device)
        s3 = torch.randint(120, 125, (inter, h // 32), dtype=torch.uint8, device=device)
        g2 = torch.randint(0, 256, (inter // 2, h), dtype=torch.uint8, device=device)
        s2 = torch.randint(120, 125, (inter // 32, h), dtype=torch.uint8, device=device)
        w1_raw.append(_mxfp4_dequant_via_unpack(g1.cpu(), s1.cpu()).to(device))
        w3_raw.append(_mxfp4_dequant_via_unpack(g3.cpu(), s3.cpu()).to(device))
        w2_raw.append(_mxfp4_dequant_via_unpack(g2.t().contiguous().cpu(), s2.t().contiguous().cpu()).to(device))
        src = {"w1": (g1, s1), "w3": (g3, s3), "w2": (g2, s2)}
        *shuffled, _ = _shuffle_one_expert(src, device, 1, cache)
        for lst, t in zip(blocks_lists, shuffled):
            lst.append(t)
    blocks = tuple(torch.stack(lst) for lst in blocks_lists)
    w_gate = torch.stack(w1_raw)
    w_up = torch.stack(w3_raw)
    w_down = torch.stack(w2_raw)
    runner = BatchGenSm100Mxfp4RoutedRunner(
        *blocks,
        num_experts=start + local + 2,
        top_k=top_k,
        expert_start=start,
        max_tokens=tokens,
    )
    x = torch.randn(tokens, h, device=device).to(torch.float8_e4m3fn)
    sf = torch.randint(
        125, 130, (tokens, h // 32), dtype=torch.uint8, device=device
    )
    ids = torch.tensor(
        [start, start + 1, start + local, -1], device=device, dtype=torch.int32
    ).repeat(tokens, 1)
    ids[1::3, 1] = start + 2
    ids[2::7] = -1
    scores = torch.rand(tokens, top_k, device=device).softmax(-1)
    out = torch.empty(tokens, h, dtype=torch.bfloat16, device=device)
    inputs = (x, sf, ids, scores)

    def bf16_reference():
        scales = torch.pow(2.0, sf.float() - 127.0).repeat_interleave(32, dim=-1)
        x_f = x.float() * scales
        acc = torch.zeros(tokens, h, dtype=torch.float32, device=device)
        local_ids = ids - start
        for e in range(local):
            mask = local_ids == e
            if not mask.any():
                continue
            tok, slot = torch.nonzero(mask, as_tuple=True)
            xi = x_f[tok]
            g = xi @ w_gate[e].float().T
            u = xi @ w_up[e].float().T
            act = 4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g) * (25.0 * torch.tanh(u / 25.0))
            proj = (act.bfloat16().float() @ w_down[e].float().T).bfloat16().float()
            acc.index_add_(0, tok, proj * scores[tok, slot].unsqueeze(-1))
        return acc.to(torch.bfloat16)

    def check_result():
        expected = bf16_reference()
        denom = expected.float().norm().clamp_min(1e-6)
        err_ratio = ((out.float() - expected.float()).norm() / denom).item()
        assert err_ratio < 0.05
        masked = ((ids < start) | (ids >= start + local)).all(dim=1)
        assert torch.count_nonzero(out[masked]).item() == 0

    assert runner(*inputs, out) is out
    check_result()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        before = torch.cuda.memory_stats(device)["allocation.all.allocated"]
        runner(*inputs, out)
        after = torch.cuda.memory_stats(device)["allocation.all.allocated"]
    assert after == before
    # Replay the original hot assignments before mutating captured inputs.
    graph.replay()
    check_result()
    for inactive in (True, False):
        if inactive:
            ids.fill_(-1)
        else:
            ids[:, 0] = start + 2
            scores[:, 0] = 0.5
            sf.fill_(127)
        out.fill_(float("nan"))
        graph.replay()
        check_result()
        first = out.clone()
        graph.replay()
        assert torch.equal(out, first)


@blackwell
def test_native_input_contract():
    device = torch.device("cuda")
    w = lambda *s: torch.empty(s, device=device, dtype=torch.uint8)
    blocks = w(2, 256, 64), w(2, 1024), w(2, 128, 64), w(2, 512)
    with pytest.raises(RuntimeError, match="capacity"):
        BatchGenSm100Mxfp4RoutedRunner(
            *blocks, num_experts=2, top_k=1, max_tokens=513
        )
    runner = BatchGenSm100Mxfp4RoutedRunner(
        *blocks, num_experts=2, top_k=1, max_tokens=1
    )
    for t, error in [(2, "capacity"), (1, "topk_ids")]:
        with pytest.raises(RuntimeError, match=error):
            runner(
                w(t, 128).view(torch.float8_e4m3fn),
                w(t, 4),
                w(t, 1),
                w(t, 1).float(),
                w(t, 128).bfloat16(),
            )


@blackwell
@pytest.mark.parametrize("tokens,h,inter", [(1, 128, 384), (65, 1152, 3840)])
def test_down_keeps_small_contributions_across_k_tiles(tokens, h, inter):
    """Cancellation and weighted rounding across full-K and multi-panel chunks."""
    from batchgen.ops.moe.expert_store_shuffle import _shuffle_one_expert

    device = torch.device("cuda")
    # E2M1 code 2 is +1. Select x[0] for every up and gate channel.
    g = torch.zeros(inter, h // 2, device=device, dtype=torch.uint8)
    g[:, 0] = 2
    gs = torch.full((inter, h // 32), 127, device=device, dtype=torch.uint8)
    down = torch.zeros(h, inter // 2, device=device, dtype=torch.uint8)
    down[:, :128] = 0x22
    down[::2, -64:] = 0xAA
    ds = torch.full((h, inter // 32), 127, device=device, dtype=torch.uint8)
    ds[::2, 4:8] -= 12
    ds[1::2, 4:8] -= 8
    src = {
        "w1": (g, gs),
        "w3": (g.clone(), gs.clone()),
        "w2": (down.T.contiguous(), ds.T.contiguous()),
    }
    *shuffled, _ = _shuffle_one_expert(src, device, 1, {})
    runner = BatchGenSm100Mxfp4RoutedRunner(
        *(a.unsqueeze(0) for a in shuffled),
        num_experts=40,
        top_k=33,
        expert_start=5,
        max_tokens=tokens,
    )
    x = torch.ones(tokens, h, device=device).to(torch.float8_e4m3fn)
    sf = torch.full((tokens, h // 32), 127, device=device, dtype=torch.uint8)
    ids = torch.full((tokens, 33), -1, device=device, dtype=torch.int32)
    scores = torch.zeros(tokens, 33, device=device)
    # A duplicate expert straddles a warp of slots in the single-token route.
    ids[:, 1] = ids[:, 32] = 5
    scores[:, 1], scores[:, 32] = 0.1, 0.3
    out = torch.empty(tokens, h, device=device, dtype=torch.bfloat16)
    runner(x, sf, ids, scores, out)
    one = torch.tensor(1.0)
    situ = (
        4 * (one / 4).tanh() * one.sigmoid() * (25 * (one / 25).tanh())
    ).bfloat16()
    # MXFP8 requantization preserves this value up to E4M3 rounding.
    a = situ.to(torch.float8_e4m3fn).float().item()
    expected = torch.empty_like(out)
    expected[:, ::2] = a * 128 * 2**-12 * 0.4
    # Each projected row rounds to BF16 before the FP32 weighted sum.
    expected[:, 1::2] = torch.tensor(a * 128 * (1 + 2**-8)).bfloat16().float() * 0.4
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@blackwell
@pytest.mark.parametrize("tokens", [1, 8, 16, 32, 64, 128, 256, 512])
@pytest.mark.parametrize("local,start", [(384, 0), (48, 97)])
def test_fused_gate_route_bit_exact_eager_and_graph(tokens, local, start):
    _check_fused_gate_route(tokens, 384, local, start)


@blackwell
@pytest.mark.parametrize("experts", [16, 17, 31, 33, 511, 512, 513, 896, 1024])
def test_fused_gate_route_expert_boundaries(experts):
    _check_fused_gate_route(8, experts, experts, 0)


def _gate_route_plans(tokens, experts, local, start, top_k=16):
    from batchgen_kernels.moe import mxfp4_decode

    device = torch.device("cuda", torch.cuda.current_device())
    w = lambda *shape: torch.zeros(shape, dtype=torch.uint8, device=device)
    # Routing does not read expert weights; small legal maps bound test memory.
    blocks = w(local, 256, 64), w(local, 1024), w(local, 128, 64), w(local, 512)
    workspaces = [
        mxfp4_decode.create_workspace(
            device, num_experts=experts, top_k=top_k, hidden=128, inter=128,
            max_tokens=tokens,
        ) for _ in range(2)
    ]
    plans = [
        mxfp4_decode.prepare(
            *blocks, num_experts=experts, top_k=top_k, expert_start=start,
            max_tokens=tokens, workspace=workspace,
        ) for workspace in workspaces
    ]
    return device, workspaces, plans


def _check_fused_gate_route(tokens, experts, local, start):
    from batchgen.ops.moe.routing import gate_sigmoid_topk_bf16_bitonic_cuda

    device, (reference_ws, fused_ws), (reference, fused) = _gate_route_plans(
        tokens, experts, local, start,
    )
    torch.manual_seed(42)
    # A sliced front projection includes unrelated trailing columns and an offset.
    storage = torch.randn(tokens, experts + 97, device=device, dtype=torch.bfloat16)
    logits = storage[:, 1:experts + 1]
    bias = torch.randn(experts, device=device, dtype=torch.float32) * 0.1
    valid = torch.tensor([tokens], device=device, dtype=torch.int32)
    ref_ids = torch.empty(tokens, 16, device=device, dtype=torch.int32)
    ids = torch.empty_like(ref_ids)
    ref_weights = torch.empty(tokens, 16, device=device, dtype=torch.float32)
    weights = torch.empty_like(ref_weights)
    scale = 1.375
    words = 2 if tokens <= 64 else 4 if tokens <= 128 else 8 if tokens <= 256 else 16
    tile = 16 if tokens <= 64 else 32
    active = min(local, tokens * 16)
    max_groups = active + (tokens * 16 - active) // tile

    def separate(live):
        gate_sigmoid_topk_bf16_bitonic_cuda(
            logits, bias, k=16, routed_scaling_factor=scale,
            num_valid_tokens=live, topk_indices=ref_ids, topk_weights=ref_weights,
        )
        reference.route(ref_ids)

    def combined(live):
        fused.gate_and_route(logits, bias, scale, live, ids, weights)

    def poison():
        for workspace in (reference_ws, fused_ws):
            workspace.state.fill_(-1)
        ids.fill_(-99)
        weights.fill_(float("nan"))

    def check(live):
        # Compare bits, including NaN payloads and signed zeros.
        assert torch.equal(ids, ref_ids)
        assert torch.equal(weights.view(torch.int32), ref_weights.view(torch.int32))
        assert torch.equal(fused_ws.state[:1], reference_ws.state[:1])
        groups = int(reference_ws.state[0].item())
        assert torch.equal(fused_ws.vinfo[:groups], reference_ws.vinfo[:groups])
        assert torch.equal(fused_ws.token_bits[:groups * words], reference_ws.token_bits[:groups * words])
        assert torch.equal(fused_ws.expanded_idx, reference_ws.expanded_idx)
        assert torch.count_nonzero(fused_ws.state[1:3 + max_groups]).item() == 0
        if live is not None:
            count = int(live.item())
            assert torch.all(ids[count:] == -1)
            assert torch.count_nonzero(weights[count:]).item() == 0
            assert torch.all(fused_ws.expanded_idx.view(tokens, 16)[count:] == -1)

    for live in (None, valid):
        poison()
        separate(live)
        combined(live)
        check(live)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        separate(valid)
        combined(valid)

    # Replay with changing data/counts proves no stale routes or host-read count.
    for case, count in (("random", tokens), ("ties", tokens),
                        ("edge", tokens), ("padded", tokens // 2), ("empty", 0),
                        ("refilled", tokens)):
        valid.fill_(count)
        if case == "ties":
            logits.zero_()
            bias.zero_()
        elif case == "edge":
            values = torch.tensor(
                [float("nan"), -float("nan"), float("inf"), -float("inf"),
                 0.0, -0.0, 88.0, -88.0], device=device, dtype=torch.bfloat16,
            )
            logits.copy_(values.repeat((experts + 7) // 8)[:experts])
            bias.zero_()
            bias[::7] = float("nan")
            bias[1::7] = -float("nan")
            bias[2::7] = float("inf")
            bias[3::7] = -float("inf")
            bias[4::7] = torch.finfo(torch.float32).tiny / 2
        elif case == "refilled":
            logits.normal_()
            bias.normal_()
        poison()
        graph.replay()
        check(valid)
        if case == "ties":
            assert torch.equal(ids, torch.arange(16, device=device, dtype=torch.int32).expand_as(ids))
        graph.replay()
        check(valid)


@blackwell
@pytest.mark.parametrize("bad", [
    "logit_dtype", "logit_rank", "logit_width", "column_stride", "row_stride",
    "capacity", "empty", "bias_dtype", "bias_shape", "bias_stride",
    "ids_dtype", "ids_shape", "ids_stride", "weights_dtype", "weights_shape",
    "weights_stride", "valid_dtype", "valid_shape", "device",
])
def test_fused_gate_route_rejects_invalid_inputs(bad):
    device, _, (_, plan) = _gate_route_plans(8, 384, 3, 1)
    logits = torch.zeros(8, 384, device=device, dtype=torch.bfloat16)
    bias = torch.zeros(384, device=device)
    ids = torch.empty(8, 16, device=device, dtype=torch.int32)
    weights = torch.empty(8, 16, device=device)
    valid = torch.tensor([8], device=device, dtype=torch.int32)
    args = dict(front_logits=logits, bias=bias, routed_scaling_factor=1.0,
                num_valid_tokens=valid, topk_indices=ids, topk_weights=weights)
    name, value = {
        "logit_dtype": ("front_logits", logits.float()),
        "logit_rank": ("front_logits", logits.flatten()),
        "logit_width": ("front_logits", logits[:, :383]),
        "column_stride": ("front_logits", logits.t().contiguous().t()),
        "row_stride": ("front_logits", logits[:1].expand(8, -1)),
        "capacity": ("front_logits", torch.empty(9, 384, device=device, dtype=torch.bfloat16)),
        "empty": ("front_logits", logits[:0]),
        "bias_dtype": ("bias", bias.bfloat16()),
        "bias_shape": ("bias", bias.view(1, -1)),
        "bias_stride": ("bias", torch.empty(768, device=device)[::2]),
        "ids_dtype": ("topk_indices", ids.long()),
        "ids_shape": ("topk_indices", ids[:, :15]),
        "ids_stride": ("topk_indices", ids.t().contiguous().t()),
        "weights_dtype": ("topk_weights", weights.bfloat16()),
        "weights_shape": ("topk_weights", weights[:, :15]),
        "weights_stride": ("topk_weights", weights.t().contiguous().t()),
        "valid_dtype": ("num_valid_tokens", valid.long()),
        "valid_shape": ("num_valid_tokens", valid.repeat(2)),
        "device": ("bias", bias.cpu()),
    }[bad]
    args[name] = value
    with pytest.raises(RuntimeError):
        plan.gate_and_route(**args)


@blackwell
@pytest.mark.parametrize("experts,top_k", [(384, 8), (1025, 16)])
def test_fused_gate_route_rejects_unsupported_geometry(experts, top_k):
    device, _, (_, plan) = _gate_route_plans(1, experts, 1, 0, top_k)
    with pytest.raises(RuntimeError, match="top_k == 16 and 16 <= num_experts <= 1024"):
        plan.gate_and_route(
            torch.empty(1, experts, dtype=torch.bfloat16, device=device),
            torch.empty(experts, device=device), 1.0, None,
            torch.empty(1, top_k, dtype=torch.int32, device=device),
            torch.empty(1, top_k, device=device),
        )
