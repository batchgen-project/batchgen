"""Check the payload and local expert ownership without an eight-GPU host."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.deepseek.deepseekv41_flash import serving_ep8 as ep
from batchgen.models.deepseek.deepseekv41_flash import serving_fp4_moe as moe

MODULE_CONTRACT = {
    "purpose": "Check V4.1 EP8 packets, exchange and Marlin routing.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.serving_ep8",
        "batchgen.models.deepseek.deepseekv41_flash.serving_fp4_moe",
        "batchgen_kernels.triton.dsv41_marlin",
    ),
}


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@pytest.mark.parametrize("experts,k", [(16, 3), (48, 6)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_packet_bits_and_local_routes(device, experts, k, dtype):
    x = torch.randn(9, 5120, dtype=torch.bfloat16)
    ids = torch.arange(9 * k, dtype=dtype).view(k, 9).T + experts - 2
    scales = torch.randn(k, 9).T
    scales[2, 0] = -0.
    packet = ep._pack(x.to(device), ids.to(device), scales.to(device))
    meta = torch.zeros(9, (ep._columns(5120, k) - 5120) // 2)
    meta[:, :k] = ids
    meta[:, k:2*k] = scales
    expected = torch.cat((x, meta.view(torch.bfloat16)), 1)
    assert torch.equal(packet.cpu().view(torch.int16), expected.view(torch.int16))
    rows, local, weights = ep._local(packet, 5120, k, 1, experts)
    owned = ids // experts == 1
    assert rows.is_contiguous() and torch.equal(rows.cpu(), x)
    assert local.dtype == torch.int64 and torch.equal(local.cpu(), torch.where(owned, ids % experts, 0))
    assert torch.equal(weights.cpu().view(torch.int32), torch.where(owned, scales, 0.).view(torch.int32))


def test_marlin_decode_layout_dispatch(monkeypatch):
    import sys
    from unittest.mock import Mock

    ids = torch.tensor([[9, 0, 1], [1, 9, 3]])
    live = torch.tensor([[True, False, True], [True, True, False]])
    ptr, slots, *_ = moe._route_layout(ids, 16, False, live=live)
    assert slots.tolist() == [2, 4, 0, 1, 3, 5]
    counts = ptr.diff()
    ordered = slots.view_as(ids).sort(1).values
    fused = Mock(return_value=(ptr, counts, slots, ordered))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_marlin",
                        SimpleNamespace(dsv41_marlin_route_layout=fused))
    reduce = Mock()
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton.dsv41_mxfp8",
                        SimpleNamespace(dsv41_moe_reduce_kernel={(2, 20): reduce}))
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    x = torch.empty(2, 5120, dtype=torch.bfloat16)
    backend = moe.DeepSeekV41FP4MoEBackend.__new__(moe.DeepSeekV41FP4MoEBackend)
    backend.device, backend.experts, backend.top_k = x.device, 16, 3
    backend._native_mx = backend._sm120 = False
    backend._gate_up = backend._down = None
    backend._project = Mock(return_value=x)
    routes = live.float() * -0.25
    backend(x, ids, routes, premasked=True)
    fused.assert_called_once()
    assert fused.call_args.args[1] is routes
    assert backend._project.call_count == 2
    assert all(call.kwargs["counts"] is counts for call in backend._project.call_args_list)
    assert reduce.call_args.args[1] is ordered


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("experts,k", [(16, 3), (48, 6)])
def test_marlin_fp32_routes(experts, k):
    from batchgen_kernels.triton.dsv41_marlin import dsv41_marlin_route_layout

    for tokens in range(1, 16):
        ids = torch.randint(experts, (tokens, k), device="cuda")
        routes = torch.randn(tokens, k, device="cuda")
        routes[:, 0] = -0.
        routes[0, 1] = -0.125
        routes[0, 2] = float("nan")
        expected = dsv41_marlin_route_layout(ids, routes != 0, experts)
        actual = dsv41_marlin_route_layout(ids, routes, experts)
        for a, b in zip(actual, expected, strict=True):
            assert a.dtype == b.dtype and torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("experts,k,tokens", [(16, 3, 1), (48, 6, 170), (64, 8, 128)])
def test_marlin_route_graph(experts, k, tokens):
    from batchgen_kernels.triton.dsv41_marlin import dsv41_marlin_route_layout

    ids = torch.randint(experts, (tokens, k), device="cuda")
    live = torch.ones_like(ids, dtype=torch.bool)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsv41_marlin_route_layout(ids, live, experts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = dsv41_marlin_route_layout(ids, live, experts)
    for fraction in (0., .65, 1.):
        ids.random_(experts)
        live.copy_(torch.rand(ids.shape, device="cuda") < fraction)
        graph.replay()
        ptr, rows, *_ = moe._route_layout(ids, experts, False, live=live)
        expected = ptr, ptr.diff(), rows, rows.view_as(ids).sort(1).values
        for actual, ref in zip(result, expected, strict=True):
            assert actual.dtype == ref.dtype and torch.equal(actual, ref)


@pytest.mark.parametrize("experts,k", [(48, 6), (16, 3)])
def test_rank_major_exchange(monkeypatch, experts, k):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (12, 0))
    rows = torch.arange(16 * 8).view(16, 8).bfloat16()
    ids = torch.arange(16)[:, None] * experts // 2 + torch.arange(k)
    ids[:, -1] = 8 * experts - 1
    scales = torch.arange(16 * k).reshape(16, k).float() / 37
    packet = ep._pack(rows, ids, scales)
    assert packet.stride(0) % 8 == 0
    partials = []

    def gather(out, local):
        assert torch.equal(local.view(torch.int16), packet[2*rank:2*rank+2].view(torch.int16))
        out.copy_(packet)

    def backend(x, local, weights, *, return_lanes):
        assert not return_lanes
        assert torch.equal(x, rows) and x.is_contiguous()
        owned = ids // experts == rank
        assert torch.equal(local, torch.where(owned, ids % experts, 0))
        assert torch.equal(weights, torch.where(owned, scales, 0))
        return (x.float() * weights.sum(dim=1, keepdim=True)).bfloat16()

    def scatter(out, partial):
        assert partial.dtype == out.dtype == torch.bfloat16
        partials.append(partial)
        out.copy_(partial.chunk(8)[rank])

    backend.experts = experts
    for rank in range(8):
        comm = SimpleNamespace(
            rank=rank, world_size=8, available=True, change_state=lambda enable: nullcontext(),
            all_gather=gather, reduce_scatter=scatter,
        )
        batch = slice(2*rank, 2*rank+2)
        result = ep.routed_ep8(rows[batch], ids[batch], scales[batch], backend, comm)
        assert torch.equal(result, partials[-1][batch])
    expected = rows.float() * scales.sum(1, keepdim=True)
    torch.testing.assert_close(sum(p.float() for p in partials), expected, rtol=0.004, atol=0)


def test_capture_requires_prewarmed_symmetric_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    comm = SimpleNamespace(world_size=8, available=True)
    with pytest.raises(RuntimeError, match="before graph capture"):
        ep.prewarm_ep8(comm, "cuda", 2, 5120, 6)
    ep.release_ep8(comm)
    assert not hasattr(comm, "_v41_ep8")


def test_sm90_reuses_symmetric_buffers_for_smaller_draft(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    ag = torch.empty(32, ep._columns(8, 6), dtype=torch.bfloat16)
    rs = torch.empty(32, 8, dtype=torch.bfloat16)
    comm = SimpleNamespace(
        world_size=8, rank=0, available=True,
        _v41_ep8=(ag, rs, "ep", None, None),
    )

    def gather(packet, group, out):
        assert group == "ep" and out.data_ptr() == ag.data_ptr()
        assert out.shape == (16, ep._columns(8, 3))
        out.copy_(packet.repeat(8, 1))

    def scatter(partial, group, split, out):
        assert group == "ep" and not split
        assert partial.data_ptr() == rs.data_ptr()
        assert partial.shape == (128,) and out.shape == (16,)
        out.copy_(partial[:16])

    def backend(x, ids, scales, *, return_lanes):
        return x

    backend.experts = 16
    monkeypatch.setattr(torch.ops, "symm_mem", SimpleNamespace(
        multimem_all_gather_out=gather, reduce_scatter_out=scatter,
    ))
    x = torch.arange(16).view(2, 8).bfloat16()
    ids = torch.arange(6).view(2, 3)
    result = ep.routed_ep8(x, ids, ids.float(), backend, comm)
    torch.testing.assert_close(result, x)
    ep.release_ep8(comm)
    with pytest.raises(RuntimeError, match="prewarmed"):
        ep.routed_ep8(x, ids, ids.float(), backend, comm)


def test_tp8_symmetric_vocab_and_routed_output(monkeypatch):
    import sys
    from unittest.mock import Mock

    group = SimpleNamespace(group_name="tp", size=lambda: 8, rank=lambda: 0)
    comm = SimpleNamespace(world_size=8, rank=0, available=True)
    symm = SimpleNamespace(empty=torch.empty, rendezvous=Mock())
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", symm)
    monkeypatch.setattr(torch.distributed, "_symmetric_memory", symm, raising=False)
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=group))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ep.prewarm_ep8(comm, "cpu", 4, 8, 3, tp_size=8, vocab_size=64)
    assert symm.rendezvous.call_count == 2
    arena, vocab = comm._v41_tp8[1], comm._v41_tp8[4]

    def gather(rows, name, out):
        assert name == "tp" and out.data_ptr() == vocab.data_ptr()
        out.copy_(torch.cat([rows + rank for rank in range(8)]))

    def reduce(buf, op, name):
        assert op == "sum" and name == "tp"
        assert buf.data_ptr() == arena.data_ptr()
        # Even a redundant self-copy would increment the version counter.
        assert buf._version == version + 1
        buf.mul_(8)

    monkeypatch.setattr(torch.ops, "symm_mem", SimpleNamespace(
        multimem_all_gather_out=gather, multimem_all_reduce_=reduce,
    ))
    x = torch.arange(16).view(2, 8).bfloat16()
    logits = ep.all_gather_tp_vocab(x[None], comm)
    vocab.zero_()
    torch.testing.assert_close(logits, torch.cat([x + r for r in range(8)], 1)[None].float())

    def backend(x, ids, scales, *, return_lanes, premasked, out):
        assert premasked and not return_lanes
        assert out.data_ptr() == arena.data_ptr()
        return out.copy_(x)

    backend.experts, backend.supports_out, backend.supports_premasked = 16, True, True
    ids = torch.arange(6).view(2, 3)
    version = arena._version
    result = ep.routed_tp_ep8(x, ids, ids.float(), backend, comm)
    torch.testing.assert_close(result, x * 8)
    assert result.data_ptr() == arena.data_ptr()
    ep.release_ep8(comm)
    assert not hasattr(comm, "_v41_tp8")
