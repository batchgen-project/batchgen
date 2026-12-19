"""V4.1 CUDA routing parity and graph replay."""

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("experts,k,vision", [(384, 6, True), (128, 3, False), (7, 1, True)])
@requires_cuda
def test_router_replay(experts, k, vision):
    from batchgen_kernels.triton.dsv41_router import dsv41_router

    torch.manual_seed(91)
    logits = torch.randn(19, experts, device="cuda")
    bias = torch.randn(experts, device="cuda")
    mask = torch.arange(19, device="cuda") % 2 == 0 if vision else None
    vl = -bias if vision else None
    args = (logits, bias, k, 1.5, mask, vl)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsv41_router(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            ids, weights = dsv41_router(*args)
        for magnitude in (1., 40.):
            logits.normal_(std=magnitude)
            graph.replay()
            score = torch.nn.functional.softplus(logits).sqrt()
            correction = torch.where(mask[:, None], vl, bias) if vision else bias
            selected = (score + correction).topk(k).indices
            expected, order = selected.sort(1)
            raw = score.gather(1, selected)
            if k > 1:
                raw = raw / (raw.sum(1, keepdim=True) + 1.e-20)
            torch.testing.assert_close(ids, expected)
            torch.testing.assert_close(weights, (raw * 1.5).gather(1, order))
    torch.cuda.current_stream().wait_stream(stream)


@requires_cuda
def test_router_ties_and_empty_rows():
    from batchgen_kernels.triton.dsv41_router import dsv41_router

    logits = torch.zeros(1, 384, device="cuda")
    bias = torch.zeros_like(logits[0])
    ids, weights = dsv41_router(logits, bias, 6, 1.5)
    torch.testing.assert_close(ids, torch.arange(6, device="cuda")[None])
    torch.testing.assert_close(weights, torch.full_like(weights, .25))
    empty = dsv41_router(logits[:0], bias, 6, 1.5)
    assert all(t.shape == (0, 6) for t in empty)
    with pytest.raises(ValueError, match="vision bias"):
        dsv41_router(logits, bias, 6, 1.5, bias[:1].bool())


@requires_cuda
@pytest.mark.parametrize("rows", [0, 1, 2, 4, 8, 16, 32, 64, 128, 129])
@pytest.mark.parametrize("experts,k", [
    (384, 6), (384, 3), (256, 8), (128, 6), (128, 3), (48, 6), (16, 3),
])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vision", [False, True])
def test_router_linear_replay(rows, experts, k, dtype, vision):
    from batchgen.models.deepseek.deepseekv41_flash.serving_moe import route
    from batchgen_kernels.triton import dsv41_router as kernels

    torch.manual_seed(4112)
    # Direct projection keeps FP32 logits, including for BF16 gates.
    gate = (torch.randn(experts, 5120) / 5120**0.5).to(dtype)
    bias = torch.randn(experts) * 0.1
    params = {"gate.weight": gate, "gate.bias": bias, "gate.bias_vl": -bias}
    mask = torch.arange(rows) % 2 == 0 if vision else None
    gpu = {name: value.cuda() for name, value in params.items()}
    image = mask.cuda() if vision else None
    x = torch.randn(rows, 5120).bfloat16()
    buf = x.cuda()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = kernels.dsv41_router_linear(
            buf, gpu["gate.weight"], gpu["gate.bias"], k, 1.5, image, gpu["gate.bias_vl"]
        )

        def check(pair, *, serving=False):
            if serving and rows >= 2 and dtype == torch.bfloat16:
                # Match cuBLAS rounding at the BF16 output boundary.
                logits = torch.nn.functional.linear(buf, gpu["gate.weight"]).float().cpu()
            else:
                logits = torch.nn.functional.linear(x.float(), gate.float())
            scores = torch.nn.functional.softplus(logits).sqrt()
            correction = torch.where(mask[:, None], -bias, bias) if vision else bias
            selected = (scores + correction).topk(k).indices
            raw = scores.gather(1, selected)
            ids, order = selected.sort(1)
            weights = (raw / (raw.sum(1, keepdim=True) + 1e-20) * 1.5).gather(1, order)
            torch.testing.assert_close(pair[0].cpu(), ids, atol=0, rtol=0)
            torch.testing.assert_close(pair[1].cpu(), weights, atol=1e-5, rtol=0)

        check(actual)
        with (
            patch.object(kernels, "dsv41_router_linear", wraps=kernels.dsv41_router_linear) as gemv,
            patch.object(kernels, "dsv41_router", wraps=kernels.dsv41_router) as router,
        ):
            check(route(buf, gpu, k, 1.5, image), serving=True)
            use_linear = (
                (rows == 1 and dtype == torch.bfloat16)
                or (1 <= rows <= 64 and dtype == torch.float32)
            )
            assert (gemv.call_count, router.call_count) == (
                (1, 0) if use_linear else (0, 1)
            )
        if not rows:
            return
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            direct = kernels.dsv41_router_linear(
                buf, gpu["gate.weight"], gpu["gate.bias"], k, 1.5, image, gpu["gate.bias_vl"]
            )
            captured = route(buf, gpu, k, 1.5, image)
        for _ in range(2):
            x.normal_()
            buf.copy_(x)
            graph.replay()
            check(direct)
            check(captured, serving=True)
    torch.cuda.current_stream().wait_stream(stream)


def test_router_cpu_modality():
    from batchgen.models.deepseek.deepseekv41_flash.serving_moe import route

    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    bias = torch.arange(16, dtype=torch.float32)
    params = {"gate.weight": torch.zeros(16, 5120), "gate.bias": bias, "gate.bias_vl": -bias}
    ids, weights = route(x, params, 3, 1.5, torch.tensor([True, False]))
    torch.testing.assert_close(ids, torch.tensor([[0, 1, 2], [13, 14, 15]]))
    torch.testing.assert_close(weights, torch.full((2, 3), 0.5))
    empty = route(x[:0], params, 3, 1.5, None)
    assert all(t.shape == (0, 3) for t in empty)


@requires_cuda
@pytest.mark.parametrize("experts,k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("rank", [0, 3, 7])
@pytest.mark.parametrize("sentinel", [False, True])
@pytest.mark.parametrize("dtype", [torch.long, torch.int32])
def test_router_ep_replay(experts, k, rank, sentinel, dtype):
    from batchgen_kernels.triton.dsv41_router import (
        dsv41_router,
        dsv41_router_linear,
    )

    size = experts // 8
    foreign = size if sentinel else 0
    options = dict(ep_rank=rank, ep_experts=size, foreign_id=foreign, ids_dtype=dtype)
    # Identity projection makes both entry points see the same logits.
    x = torch.zeros(5, 5120, device="cuda", dtype=torch.bfloat16)
    gate = torch.eye(experts, 5120, device="cuda")
    bias = torch.zeros(experts, device="cuda")
    logits = torch.zeros(5, experts, device="cuda")

    def run():
        return (dsv41_router(logits, bias, k, 1.5, **options),
                dsv41_router_linear(x, gate, bias, k, 1.5, **options))

    def check(pairs):
        ids, weights = dsv41_router(logits, bias, k, 1.5)
        local = ids - rank * size
        owned = (local >= 0) & (local < size)
        for out_ids, out_weights in pairs:
            torch.testing.assert_close(out_ids, torch.where(owned, local, foreign).to(dtype))
            torch.testing.assert_close(out_weights, torch.where(owned, weights, 0.), atol=0, rtol=0)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        check(run())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            pairs = run()
        for endpoint in (0, size - 1):
            x.zero_()
            x[:, rank * size + endpoint] = 4
            x[:, ((rank + 1) % 8) * size] = 8
            logits.copy_(x[:, :experts])
            graph.replay()
            check(pairs)
    torch.cuda.current_stream().wait_stream(stream)


@requires_cuda
@pytest.mark.parametrize("options", [
    dict(ep_rank=0), dict(ep_experts=48), dict(ep_rank=-1, ep_experts=48),
    dict(ep_rank=0, ep_experts=0), dict(ep_rank=0, ep_experts=-1), dict(ids_dtype=torch.int16),
])
def test_router_invalid_options(options):
    from batchgen_kernels.triton.dsv41_router import (
        dsv41_router,
        dsv41_router_linear,
    )

    bias = torch.zeros(384, device="cuda")
    with pytest.raises(ValueError, match="ep_|ids_dtype"):
        dsv41_router(bias[None], bias, 6, 1.5, **options)
    with pytest.raises(ValueError, match="ep_|ids_dtype"):
        x = torch.zeros(1, 5120, device="cuda", dtype=torch.bfloat16)
        dsv41_router_linear(x, torch.zeros(384, 5120, device="cuda"), bias, 6, 1.5, **options)


@requires_cuda
@pytest.mark.parametrize("hidden", [128, 384, 1024])
def test_router_short_hidden(hidden):
    from batchgen_kernels.triton.dsv41_router import dsv41_router_linear

    x = torch.ones(3, hidden, device="cuda", dtype=torch.bfloat16)
    gate = torch.zeros(17, hidden, device="cuda")
    gate[:, -1] = torch.arange(17, device="cuda")
    ids, weights = dsv41_router_linear(x, gate, gate[:, 0].contiguous(), 8, 1.)
    expected = torch.arange(9, 17, device="cuda").expand(3, -1)
    torch.testing.assert_close(ids, expected)
    scores = torch.nn.functional.softplus(expected.float()).sqrt()
    torch.testing.assert_close(weights, scores / scores.sum(1, keepdim=True), atol=1e-5, rtol=0)


@requires_cuda
@pytest.mark.parametrize("rows,step", [
    (1, 1), (7, 2), (64, 3), (65, 2), (128, 1), (128, 3), (129, 1), (129, 2),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("experts", [256, 512])
def test_sm90_router_strides(rows, step, dtype, experts):
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("requires SM90")
    pytest.importorskip("triton")
    from batchgen_kernels.triton import dsv41_router as kernels

    native = kernels._native_op("dsv41_sm90_router_linear")
    if native is None:
        pytest.skip("requires native router")
    # Include an unaligned contiguous row and split widths of 128 elements.
    x = torch.zeros(rows, 384 * step + 1, dtype=torch.bfloat16, device="cuda")[:, 1::step]
    x[:, -1] = 1
    gate = torch.zeros(experts, 384, device="cuda", dtype=dtype)
    gate[::experts // 8, -1] = 4
    bias = torch.zeros(experts, device="cuda")
    args = (x, gate, bias, 8, 1.5)
    with patch.object(kernels, "_native_op", return_value=None):
        expected = kernels.dsv41_router_linear(*args)
    with patch.object(kernels, "_native_op", return_value=native) as lookup:
        actual = kernels.dsv41_router_linear(*args)
        assert lookup.call_count == int(32 <= rows <= 128)
    torch.testing.assert_close(actual[0], expected[0], atol=0, rtol=0)
    torch.testing.assert_close(actual[1], expected[1], atol=1e-5, rtol=0)
