"""V4.1 CUDA routing parity and graph replay."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("experts,k,vision", [(384, 6, True), (128, 3, False), (7, 1, True)])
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
