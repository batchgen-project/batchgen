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
@pytest.mark.parametrize("rows", [0, 1, 2, 8, 16, 32, 64, 128])
@pytest.mark.parametrize("experts,k", [(384, 6), (128, 3), (48, 6), (16, 3)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("vision", [False, True])
def test_router_linear_replay(rows, experts, k, dtype, vision):
    from batchgen.models.deepseek.deepseekv41_flash.serving_moe import route
    from batchgen_kernels.triton import dsv41_router as kernels

    torch.manual_seed(4112)
    # Direct split-K always accumulates into FP32, including for BF16 gates.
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
            if serving and rows != 1 and dtype == torch.bfloat16:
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
            torch.testing.assert_close(pair[1].cpu(), weights, atol=1e-4, rtol=1e-4)

        check(actual)
        with (
            patch.object(kernels, "dsv41_router_linear", wraps=kernels.dsv41_router_linear) as gemv,
            patch.object(kernels, "dsv41_router", wraps=kernels.dsv41_router) as router,
        ):
            check(route(buf, gpu, k, 1.5, image), serving=True)
            assert (gemv.call_count, router.call_count) == ((1, 0) if rows == 1 else (0, 1))
        if not rows:
            return
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = route(buf, gpu, k, 1.5, image)
        for _ in range(2):
            x.normal_()
            buf.copy_(x)
            graph.replay()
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
