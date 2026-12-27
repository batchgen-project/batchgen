"""CPU execution of hybrid TP8 graph setup, stream ordering and finalization.

CUDA kernels/streams are mocked; the production pool, segment, shard dispatch,
DA context cache and tensor views execute against real CPU torch storage.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

from batchgen.ops.gemm import small_m_bf16
from batchgen.models.moonshotai.kimi_linear import (
    moe_cuda_graph_segments as graph,
)
from batchgen.models.moonshotai.kimi_linear.whole_model_cuda_graph_segments import (
    KimiLinearWholeModelSegment,
)
from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
from tests.moe.test_mxfp4_bucket_dispatch import BUCKETS
from tests.moe.test_mxfp4_bucket_dispatch import hybrid as hybrid
from tests.test_trtllm_routing_metadata import backend as backend


class _StreamTrace(list):
    """Track transitive GPU dependencies, independently of host enqueue order."""

    def __init__(self):
        super().__init__()
        self.tails, self.events, self.predecessors = {}, {}, {}

    def append(self, item):
        name, stream = item
        before = self.tails.get(stream, set()).copy()
        self.predecessors[name] = before
        self.tails[stream] = before | {name}
        super().append(item)

    def clear(self):
        super().clear()
        self.tails.clear()
        self.events.clear()
        self.predecessors.clear()

    def record(self, event, stream, name):
        self.append((name, stream))
        self.events[event] = self.tails[stream].copy()

    def wait_event(self, stream, event, name):
        self.tails[stream] = self.tails.get(stream, set()) | self.events[event]
        self.append((name, stream))

    def wait_stream(self, stream, other):
        self.tails[stream] = self.tails.get(stream, set()) | self.tails.get(other, set())

    def precedes(self, first, second):
        return first in self.predecessors[second]


@pytest.fixture
def harness(hybrid, backend, monkeypatch, request):
    hidden, latent, experts, rank = 64, 3584, getattr(request, "param", 896), 5
    hybrid.num_local = experts
    hybrid._moe_layer.config.experts.local_num_experts = experts
    cols = latent // 8
    current, router, shared_stream = Mock(), Mock(), Mock()
    active, trace = current, _StreamTrace()
    monkeypatch.setattr(torch.cuda, "Stream", Mock(side_effect=[shared_stream, router]))
    monkeypatch.setattr(torch.cuda, "Event", Mock(side_effect=lambda: Mock()))
    empty = torch.empty

    def cpu_empty(*args, **kwargs):
        if "device" in kwargs:
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", cpu_empty)
    pool = graph.K3MoEGraphBufferPool(
        world_size=8, tp_size=8, num_local_experts=experts,
        intermediate_size=128, latent_size=latent, hidden_size=hidden,
        top_k=16, expert_buckets=BUCKETS, device=torch.device("cuda"),
        decode_impl="bg_sm100", replicated_single_node=True,
        shared_intermediate_size=hidden,
    )
    assert torch.cuda.Stream.call_args_list == [
        call(device=torch.device("cuda")),
        call(device=torch.device("cuda")),
    ]
    ipc = Mock(rank=rank, has_nvls_multicast=True)
    monkeypatch.setattr(pool, "prepare_moe_ipc", Mock(return_value=ipc))
    tp_group = object()
    moe = SimpleNamespace(
        hidden_dim=hidden, top_k=16, attn_tp_size=8, attn_tp_rank=rank,
        attn_tp_group=tp_group,
        gate=SimpleNamespace(weight=torch.empty(experts, hidden),
                             routed_scaling_factor=1.0,
                             e_score_correction_bias=torch.zeros(experts)),
        shared_experts=SimpleNamespace(
            _tp_size=8, _tp_group=tp_group, _ffn=Mock(), act_fn=lambda x: x,
            down_proj=SimpleNamespace(weight=torch.eye(hidden, dtype=torch.bfloat16)),
        ),
    )

    def normalize(value):
        trace.append(("norm", active))
        value = value.float()
        return (value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()

    norm = Mock(side_effect=normalize, weight=torch.ones(latent, dtype=torch.bfloat16),
                variance_epsilon=1e-6)
    resident = SimpleNamespace(
        shard=hybrid, decode_impl="bg_sm100", world_size=8, rank=rank,
        expert_start=0, comm=object(), latent_tp_size=8, norm=norm,
        down_proj=SimpleNamespace(weight=torch.empty(cols, hidden)),
        up_proj=SimpleNamespace(weight=torch.ones(hidden // 8, latent, dtype=torch.bfloat16)),
    )
    segment = graph.K3MoEGraphSegment(moe, resident, pool, layer_idx=1, device=torch.device("cpu"))
    front = torch.empty(experts + cols + hidden, hidden, dtype=torch.bfloat16)
    monkeypatch.setattr(graph, "_supports_mm_out_fp32", lambda _: True)
    monkeypatch.setattr(graph, "fuse_router_down_and_shared_gate_up", lambda *args: front)
    monkeypatch.setattr(graph, "fused_gate_kernel_eligible", lambda *a, **kw: True)
    monkeypatch.setattr(graph, "has_gate_sigmoid_topk_mxfp8_bf16", lambda: True)
    monkeypatch.setattr(graph, "has_fast_moe_decode_ops", lambda: True)
    def linear(a, w, out):
        if w is front:
            return out.zero_()
        if w is moe.shared_experts.down_proj.weight:
            trace.append(("shared_compute", active))
            return out.fill_(3)
        trace.append(("up", active))
        return torch.mm(a, w.t(), out=out)

    monkeypatch.setattr(small_m_bf16, "small_m_bf16_linear", linear)

    @contextmanager
    def on_stream(stream):
        nonlocal active
        previous, active = active, stream if stream is not None else active
        try:
            yield
        finally:
            active = previous

    monkeypatch.setattr(torch.cuda, "stream", on_stream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    current.wait_event.side_effect = lambda e: trace.wait_event(
        current, e, "wait_front" if e is segment._front_done_event else "wait_router"
    )
    router.wait_stream.side_effect = lambda s: trace.wait_stream(router, s)
    shared_stream.wait_stream.side_effect = lambda s: trace.wait_stream(shared_stream, s)

    def wait_shared(stream):
        trace.wait_stream(current, stream)
        trace.append(("wait_shared", current))

    current.wait_stream.side_effect = wait_shared
    shared_stream.wait_event.side_effect = lambda e: trace.wait_event(
        shared_stream, e, "shared_wait_router" if e is segment._router_done_event else "shared_wait_front"
    )

    def gate(*args, **kwargs):
        trace.append(("gate", active))
        kwargs["topk_indices"].zero_()
        kwargs["topk_weights"].fill_(1 / 16)

    monkeypatch.setattr(graph, "gate_sigmoid_topk_bf16_bitonic_cuda", gate)
    hybrid._bg_sm100_runner.route.side_effect = lambda ids: trace.append(("route", active))

    def gate_route(logits, bias, scale, live, ids, weights):
        bufs = pool.get(ids.shape[0])
        assert logits.data_ptr() == bufs.front_out.data_ptr()
        assert logits.shape == (ids.shape[0], experts)
        assert logits.stride() == (front.shape[0], 1)
        assert bias is moe.gate.e_score_correction_bias and scale == 1.0
        assert ids is bufs.all_indices and weights is bufs.all_weights
        trace.append(("gate_route", active))
        ids.zero_()
        weights.fill_(1 / 16)

    hybrid._bg_sm100_runner.gate_and_route_native.side_effect = gate_route

    def native_gemm(q, sf, ids, scores, reserve_sms=0):
        bufs = pool.get(q.shape[0])
        assert q is bufs.latent_q and sf is bufs.latent_sf
        assert ids is bufs.all_indices and scores is bufs.all_weights
        trace.append(("run_routed_gemm", active))

    def native_finalize(ids, scores, out, **kwargs):
        bufs = pool.get(ids.shape[0])
        assert ids is bufs.all_indices and scores is bufs.all_weights
        assert out is bufs.all_latent
        trigger = kwargs.pop("trigger_after_push")
        assert isinstance(trigger, bool)
        assert not trigger or (ipc.has_nvls_multicast and ids.shape[0] <= 256)
        assert kwargs == dict(ipc=ipc, norm=norm.weight, eps=1e-6)
        trace.append(("finalize_routed", active))
        value = (torch.arange(latent).remainder(17).add(1) * 8).float()
        out.copy_((value * torch.rsqrt(value.square().mean() + 1e-6)).bfloat16())

    hybrid._bg_sm100_runner.run_routed_gemm.side_effect = native_gemm
    hybrid._bg_sm100_runner.finalize_routed.side_effect = native_finalize

    def front_gather(columns, live, q, sf):
        bufs = pool.get(q.shape[0])
        assert q is bufs.latent_q and sf is bufs.latent_sf
        assert columns.shape == (q.shape[0], cols)
        trace.append(("front", active))
        q.zero_()
        sf.fill_(127)

    ipc.front_mxfp8_quant_allgather.side_effect = front_gather
    original_pack = backend.runner.pack_inputs

    def pack_inputs(pack, weights):
        bufs = pool.get(pack.num_tokens)
        assert pack.hidden_states_q is bufs.latent_q
        assert pack.hidden_states_scale.data_ptr() == bufs.latent_sf.data_ptr()
        assert weights is hybrid._weight_pack
        return [torch.empty(pack.num_tokens, latent, dtype=torch.bfloat16), weights]

    original_pack.side_effect = pack_inputs
    body_forward = backend.runner._inner.forward.side_effect

    def body(inputs, **kwargs):
        if kwargs.get("do_preparation"):
            assert not backend.capture()
            trace.append(("prepare", active))
            return body_forward(inputs, **kwargs)
        trace.append(("trtllm_body", active))
        bufs = pool.get(inputs[0].shape[0])
        assert inputs[0].data_ptr() == bufs.combined_ar_buf.data_ptr()
        assert inputs[0].shape[1] == latent and inputs[0].dtype == torch.bfloat16
        inputs[0].copy_(torch.arange(latent).remainder(17).add(1))
        return [inputs[0]]

    backend.runner._inner.forward.side_effect = body

    def tune(shard, latent_bf16, ids, weights, iters=8):
        assert not backend.capture()
        assert torch.all(latent_bf16 == 0)
        assert torch.all((ids >= 0) & (ids < experts)) and torch.all(weights == 1 / 16)
        trace.append(("tune", active))
        bufs = pool.get(latent_bf16.shape[0])
        # The real autotuner is covered at the shard boundary. Discover a
        # winner here through the real dispatch and fake FlashInfer layer.
        shard.run_fused_prequantized(bufs.latent_q, bufs.latent_sf, ids, weights)

    tuner = Mock(side_effect=tune)
    monkeypatch.setattr(flash, "autotune_fused_shard", tuner)
    metadata = Mock(side_effect=lambda *a, **kw: trace.append(("metadata", active)))
    monkeypatch.setattr(graph, "build_trtllm_moe_routing_metadata_pdl_cuda", metadata)

    pooled = torch.empty(max(BUCKETS) * max(hidden, latent), dtype=torch.bfloat16)

    def gather_add(local, addend, out):
        trace.append(("gather_add", active))
        bufs = pool.get(local.shape[0])
        assert local is bufs.up_local and addend is bufs.shared_ar_out and out is bufs.moe_out
        out.copy_(local.repeat(1, 8) + addend)
        return out

    ipc.allgather_add_bf16.side_effect = gather_add
    pull_slots = torch.empty(2, max(BUCKETS), hidden // 8, dtype=torch.bfloat16)

    def pull_buffer(slot, rows, cols):
        assert slot in (0, 1) and cols == hidden // 8
        return pull_slots[slot, :rows]

    def gather_pull(slot, addend, out, cols):
        trace.append(("gather_add", active))
        local = pull_buffer(slot, out.shape[0], cols)
        bufs = pool.get(out.shape[0])
        assert addend is bufs.shared_ar_out and out is bufs.moe_out
        out.copy_(local.repeat(1, 8) + addend)
        return out

    ipc.up_pull_buffer.side_effect = pull_buffer
    ipc.allgather_add_pull_bf16.side_effect = gather_pull

    def up_gather_add(x, weight, addend, out):
        assert 1 <= x.shape[0] <= 32 and x.shape[1] % 64 == 0
        assert weight.shape == (hidden // 8, latent)
        trace.append(("up_gather_add", active))
        out.copy_(torch.mm(x, weight.t()).repeat(1, 8) + addend)
        return out

    pushed_up = {}

    def up_gemv_push(x, weight):
        assert 1 <= x.shape[0] <= 8 and x.shape[1] == 3584
        assert weight.shape == (hidden // 8, latent)
        trace.append(("up_gemv_push", active))
        pushed_up["local"] = torch.mm(x, weight.t())

    def ag_recv(addend, out, cols):
        assert cols == hidden // 8
        bufs = pool.get(addend.shape[0])
        assert addend is bufs.shared_ar_out and out is bufs.moe_out
        trace.append(("ag_recv", active))
        local = pushed_up.pop("local")
        out.copy_(local.repeat(1, 8) + addend)
        return out

    ipc.up_proj_allgather_add_bf16.side_effect = up_gather_add
    ipc.up_proj_gemv_allgather_add_bf16.side_effect = up_gather_add
    ipc.up_proj_gemv_push_bf16.side_effect = up_gemv_push
    ipc.allgather_add_bf16_recv.side_effect = ag_recv

    def shared_sum(value, out, max_ctas=0):
        assert out is pool.get(value.shape[0]).shared_ar_out
        assert value.dtype == torch.bfloat16
        trace.append(("reduce_shared", active))
        out.copy_((value.float() * 8).bfloat16())
        return out

    ipc.all_reduce_bf16.side_effect = shared_sum

    def reduce(moe_arg, value, group):
        assert moe_arg is moe and group is tp_group
        routed = value.shape[1] == latent
        trace.append(("reduce_routed" if routed else "reduce_shared", active))
        result = pooled[:value.numel()].view_as(value)
        result.copy_(value * 8)
        return result

    monkeypatch.setattr(graph, "_reduce_fused_moe_tp_output", reduce)
    return SimpleNamespace(segment=segment, pool=pool, shard=hybrid, backend=backend,
                           trace=trace, current=current, router=router, ipc=ipc,
                           tuner=tuner, metadata=metadata, norm=norm, cols=cols,
                           shared_stream=shared_stream, pooled=pooled)


@pytest.mark.parametrize("harness", [384, 896], indirect=True)
@pytest.mark.parametrize("nvls", [False, True])
@pytest.mark.parametrize("bucket", BUCKETS)
@pytest.mark.parametrize("native_limit", [64, 512])
def test_bucket_graph_front_dispatch_and_finalize(harness, monkeypatch, bucket, nvls, native_limit):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", native_limit)
    h = harness
    h.ipc.has_nvls_multicast = nvls
    # setup uses CUDA eligibility but all allocations and operations stay on CPU.
    h.segment.device = torch.device("cuda")
    # Setup seeds routing on this device; use the CPU equivalent for this test.
    arange = torch.arange
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "arange", lambda *a, **kw: arange(*a, **{**kw, "device": "cpu"}))
        h.segment.setup_static_buffers(bucket)
    h.segment.device = torch.device("cpu")
    bufs = h.pool.get(bucket)
    assert bufs.latent_q.shape == (bucket, 3584)
    assert bufs.latent_sf.shape == (bucket, 112)
    assert bufs.up_local.shape == (bucket, 8)
    assert bufs.shared_ar_out.shape == bufs.moe_out.shape == (bucket, 64)
    assert bufs.combined_ar_buf.numel() == bucket * (3584 + 64)
    if bucket <= native_limit:
        h.tuner.assert_not_called()
        h.backend.allocate.assert_not_called()
    else:
        assert [name for name, _ in h.trace] == ["tune", "prepare"]
        h.backend.allocate.assert_called_once()
        h.segment._prepare_hybrid_bucket(bucket)
        h.tuner.assert_called_once()
        h.backend.allocate.assert_called_once()
    h.trace.clear()
    h.backend.capture.return_value = True
    h.segment._router_done_event.record.side_effect = lambda s: h.trace.record(h.segment._router_done_event, s, "router_done")
    h.segment._front_done_event.record.side_effect = lambda s: h.trace.record(h.segment._front_done_event, s, "front_done")
    result = h.segment.forward(padded=torch.zeros(bucket, h.segment.hidden_size), local=None,
                               num_valid_tokens=torch.tensor([bucket], dtype=torch.int32))
    native = bucket <= native_limit
    # Small-to-mid batches hide front quant+gather on the router stream.
    front_on_router = native and bucket <= 128
    route_stream = h.current if front_on_router else h.router
    front_stream = h.router if front_on_router else h.current
    routing = [("gate", route_stream), ("route" if native else "metadata", route_stream)]
    use_nvls_shared = nvls
    shared_ops = [
        ("shared_compute", h.shared_stream),
        *([] if nvls else [("shared_wait_front", h.shared_stream)]),
        ("reduce_shared", h.shared_stream),
    ]
    prefix = routing + ([] if front_on_router else [("router_done", h.router)]) + [
        ("front", front_stream), ("front_done", front_stream),
    ] + shared_ops + [
        ("wait_front" if front_on_router else "wait_router", h.current),
    ]
    h.shard._bg_sm100_runner.gate_and_route_native.assert_not_called()
    fused_up = nvls and bucket <= 2 and native_limit >= bucket
    projection = ([("up_gemv_push", h.current), ("ag_recv", h.current)] if fused_up else
                  [("up", h.current), ("gather_add", h.current)])
    if bucket <= native_limit:
        overlap = use_nvls_shared and 1 <= bucket <= 256
        join = [] if overlap else [("wait_shared", h.current)]
        join.append(("finalize_routed", h.current))
        if overlap:
            projection.insert(1, ("wait_shared", h.current))
        assert h.trace == prefix + [("run_routed_gemm", h.current)] + join + projection
        if overlap:
            first_up = "up_gemv_push" if fused_up else "up"
            assert not h.trace.precedes("reduce_shared", first_up)
            assert h.trace.precedes("finalize_routed", first_up)
        h.norm.assert_not_called()
        reduction = "finalize_routed"
        # Inspect transitive GPU edges, including independent NVLS buffers.
        assert not h.trace.precedes("reduce_shared", "run_routed_gemm")
        assert not h.trace.precedes("run_routed_gemm", "reduce_shared")
    else:
        assert h.trace == prefix + [("trtllm_body", h.current), ("wait_shared", h.current),
                                   ("reduce_routed", h.current), ("norm", h.current)] + projection
        h.shard._bg_sm100_runner.route.assert_not_called()
        h.shard._bg_sm100_runner.run_routed_gemm.assert_not_called()
        h.shard._bg_sm100_runner.finalize_routed.assert_not_called()
        h.metadata.assert_called_once()
        assert h.metadata.call_args.args[0] is bufs.all_indices
        assert h.metadata.call_args.args[1] is bufs.all_weights
        h.backend.allocate.assert_called_once()
        reduction = "reduce_routed"
    gather = "ag_recv" if fused_up else "gather_add"
    overlap = use_nvls_shared and 1 <= bucket <= 256 and bucket <= native_limit
    assert h.trace.precedes("reduce_shared", reduction) is (not overlap)
    # NVLS uses independent front and shared AR workspaces.
    assert h.trace.precedes("front", "reduce_shared") is (not nvls)
    for first, second in (("front", reduction), (reduction, gather), ("reduce_shared", gather)):
        assert h.trace.precedes(first, second), (first, second)
    if fused_up:
        assert h.trace.precedes("up_gemv_push", "ag_recv")
        call_names = [name for name, _ in h.trace]
        push_index = call_names.index("up_gemv_push")
        assert call_names[push_index:push_index + 3] == [
            "up_gemv_push", "wait_shared", "ag_recv",
        ]
    assert not h.trace.precedes(routing[-1][0], "shared_compute")
    assert not h.trace.precedes("front", "shared_compute")
    h.shard._bg_sm100_runner.run_routed.assert_not_called()
    assert h.ipc.all_reduce_bf16.call_count == int(use_nvls_shared)
    if use_nvls_shared and bucket <= native_limit:
        if bucket > 256:
            co_res_ctas, shared_ar_max_ctas = 6, 6
        elif bucket <= 4:
            co_res_ctas, shared_ar_max_ctas = 16, 16
        elif bucket <= 24:
            co_res_ctas, shared_ar_max_ctas = 0, 12
        elif bucket <= 32:
            co_res_ctas, shared_ar_max_ctas = 0, 4
        elif bucket <= 128:
            co_res_ctas, shared_ar_max_ctas = 0, 8
        else:
            co_res_ctas, shared_ar_max_ctas = 0, 16
    else:
        co_res_ctas = 0
        shared_ar_max_ctas = 0
    if use_nvls_shared:
        assert h.ipc.all_reduce_bf16.call_args.kwargs == {"max_ctas": shared_ar_max_ctas}
    if bucket <= native_limit:
        assert h.shard._bg_sm100_runner.run_routed_gemm.call_args.kwargs == {"reserve_sms": co_res_ctas}
        assert h.shard._bg_sm100_runner.finalize_routed.call_args.kwargs["trigger_after_push"] is (nvls and bucket <= 256)
    value = (torch.arange(3584).remainder(17).add(1) * 8).float()
    normalized = (value * torch.rsqrt(value.square().mean() + 1e-6)).bfloat16()
    expected = normalized.sum() + torch.tensor(24, dtype=torch.bfloat16)
    assert torch.all(result["moe_output"] == expected)
    assert torch.all(bufs.shared_ar_out == 24)
    assert bufs.shared_ar_out.data_ptr() != h.pooled.data_ptr()
    h.ipc.front_mxfp8_quant_allgather.assert_called_once()
    assert h.ipc.allgather_add_bf16.call_count == int(not fused_up)
    h.ipc.allgather_add_pull_bf16.assert_not_called()
    assert h.ipc.up_proj_gemv_push_bf16.call_count == int(fused_up)
    assert h.ipc.allgather_add_bf16_recv.call_count == int(fused_up)
    h.ipc.up_proj_gemv_allgather_add_bf16.assert_not_called()
    h.ipc.up_proj_allgather_add_bf16.assert_not_called()


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("ipc_enabled", [False, True])
@pytest.mark.parametrize("router_enabled", [False, True])
@pytest.mark.parametrize("shared_enabled", [False, True])
@pytest.mark.parametrize("dispatch_comm", [False, True])
def test_collective_dependencies_across_front_branches(
    harness, monkeypatch, fast, ipc_enabled, router_enabled, shared_enabled, dispatch_comm,
):
    h = harness
    h.segment.device = torch.device("cuda")
    h.segment.setup_static_buffers(1)
    h.segment.device = torch.device("cpu")
    h.segment.fast_moe_decode_ops = fast
    if not router_enabled:
        h.segment.router_stream = None
    if not shared_enabled:
        h.segment.shared_stream = None
    if not ipc_enabled:
        h.segment.moe_ipc = None
    h.segment._router_done_event.record.side_effect = lambda s: h.trace.record(h.segment._router_done_event, s, "router_done")
    h.segment._front_done_event.record.side_effect = lambda s: h.trace.record(h.segment._front_done_event, s, "front_done")
    bufs = h.pool.get(1)

    def gather(out, value, group=None):
        name = "front" if out.numel() == 3584 else "gather_add"
        h.trace.append((name, h.current))
        out.zero_()

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    if dispatch_comm:
        h.segment.resident._decode_dispatch_comm = SimpleNamespace(
            supports_moe_dispatch_gather=True,
            all_gather_fp32=lambda value, out: gather(out.view(torch.bfloat16), value),
        )

    def local_body(*args, **kwargs):
        h.trace.append(("local_body", h.current))
        kwargs["out"].fill_(1)

    h.shard.run_fused_prequantized = Mock(side_effect=local_body)
    if not ipc_enabled:
        h.shard._bg_sm100_runner.run_routed.side_effect = lambda q, sf, ids, scores, out: local_body(out=out)

    def quant(*args, **kwargs):
        kwargs["latent_q_out"].zero_()
        kwargs["latent_sf_out"].fill_(127)
        bufs.all_indices.zero_()
        bufs.all_weights.fill_(1 / 16)

    monkeypatch.setattr(graph, "mxfp8_quant_gathered_bf16_cuda", quant)
    monkeypatch.setattr(graph, "gate_sigmoid_topk_mxfp8_bf16_cuda", quant)
    h.trace.clear()
    h.segment.forward(padded=torch.zeros(1, h.segment.hidden_size), local=None,
                      num_valid_tokens=torch.tensor([1], dtype=torch.int32))
    reduction = "finalize_routed" if fast and ipc_enabled else "reduce_routed"
    gather = "ag_recv" if ipc_enabled else "gather_add"
    overlap = fast and ipc_enabled and shared_enabled
    assert h.trace.precedes("reduce_shared", reduction) is (not overlap)
    # NVLS uses independent front and shared AR workspaces.
    assert h.trace.precedes("front", "reduce_shared") is (not (ipc_enabled and shared_enabled))
    for first, second in (("front", reduction), (reduction, gather), ("reduce_shared", gather)):
        assert h.trace.precedes(first, second), (first, second, h.trace)
    if ipc_enabled:
        assert h.trace.precedes("up_gemv_push", "ag_recv")
        call_names = [name for name, _ in h.trace]
        push_index = call_names.index("up_gemv_push")
        if overlap:
            assert call_names[push_index:push_index + 3] == ["up_gemv_push", "wait_shared", "ag_recv"]
            assert not h.trace.precedes("reduce_shared", "up_gemv_push")
        else:
            assert call_names[push_index:push_index + 2] == ["up_gemv_push", "ag_recv"]
    if fast and router_enabled and shared_enabled:
        assert not h.trace.precedes("route", "shared_compute")
        assert not h.trace.precedes("front", "shared_compute")
    assert h.ipc.all_reduce_bf16.call_count == int(ipc_enabled)
    co_res_ctas = 16 if shared_enabled and ipc_enabled else 0
    if ipc_enabled:
        assert h.ipc.all_reduce_bf16.call_args.kwargs == {"max_ctas": co_res_ctas}
    if fast and ipc_enabled:
        assert h.shard._bg_sm100_runner.run_routed_gemm.call_args.kwargs == {"reserve_sms": co_res_ctas}


def test_missing_large_bucket_context_fails_before_capture(harness, monkeypatch):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", 64)
    h = harness
    h.pool.setup()
    h.shard.get_or_prepare_da_routing_context = Mock(return_value=None)
    with pytest.raises(RuntimeError, match="bucket 128 requires prepared TRTLLM DA routing"):
        h.segment._prepare_hybrid_bucket(128)
    assert not hasattr(h.shard._moe_layer, "_batchgen_prepared_decode_buckets")


@pytest.mark.parametrize("static_front", [False, True])
def test_native_front_stream_lifetime_and_dependency_edges(harness, monkeypatch, static_front):
    # B=4 is a native bucket whose front quant+gather shares the router stream.
    h = harness
    h.segment.device = torch.device("cuda")
    h.segment.setup_static_buffers(4)
    h.segment.device = torch.device("cpu")
    h.trace.clear()
    h.segment._front_done_event.record.side_effect = lambda stream: h.trace.record(
        h.segment._front_done_event, stream, "front_done"
    )
    original_linear = small_m_bf16.small_m_bf16_linear
    front = None
    lifetimes = []

    def linear(x, weight, out):
        nonlocal front
        result = original_linear(x, weight, out=out)
        if weight is h.segment.fused_front:
            front = result if static_front else result.clone()
            h.trace.append(("front_gemm", h.current))
            return front
        return result

    monkeypatch.setattr(small_m_bf16, "small_m_bf16_linear", linear)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, stream: lifetimes.append((tensor, stream)))
    h.segment.forward(padded=torch.zeros(4, h.segment.hidden_size), local=None,
                      num_valid_tokens=torch.tensor([4], dtype=torch.int32))
    assert [stream for tensor, stream in lifetimes if tensor is front] == (
        [] if static_front else [h.shared_stream, h.router]
    )
    assert ("gate", h.current) in h.trace and ("route", h.current) in h.trace
    assert ("front", h.router) in h.trace and ("front_done", h.router) in h.trace
    assert h.trace.precedes("front_gemm", "front")
    assert h.trace.precedes("front_gemm", "shared_compute")
    assert not h.trace.precedes("route", "front")
    assert not h.trace.precedes("route", "shared_compute")
    assert h.trace.precedes("front_done", "run_routed_gemm")
    assert not h.trace.precedes("front_done", "reduce_shared")
    assert not h.trace.precedes("reduce_shared", "finalize_routed")
    h.segment._router_done_event.record.assert_not_called()


def test_whole_model_setup_prepares_moe_children_before_forward():
    # Exercise the actual whole-model setup hook with its unrelated attention
    # state stubbed; it must invoke the same MoE setup used by per-layer graphs.
    segment = object.__new__(KimiLinearWholeModelSegment)
    segment.max_bucket_size = 512
    child = Mock(fused_front=None)
    segment.moe_segments = {1: child}
    segment.layer_segments = []
    segment._bucket_maps = {}
    segment._make_bucket_maps = Mock(return_value=object())
    segment._get_kda_cu_seqlens = Mock()
    segment._kv_key_buffer = None
    segment._primary_kv_dim = 0
    segment.index_key_layers = []
    segment.setup_static_buffers(128)
    child.setup_static_buffers.assert_called_once_with(128)
    child.forward.assert_not_called()


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("rows", [0, 1, 3, 8, 96])
def test_eager_and_resident_prefill_gather_output_columns(monkeypatch, prefill, rows):
    from batchgen.models.moonshotai.kimi_linear import (
        serving_modules as serving,
    )
    from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

    tp, hidden, latent, rank = 8, 32, 16, 5
    torch.manual_seed(72)
    normalized = torch.randn(rows, latent, dtype=torch.bfloat16)
    full_weight = torch.randn(hidden, latent, dtype=torch.bfloat16)
    shared_parts = [torch.randn(rows, hidden, dtype=torch.bfloat16) for _ in range(tp)]
    shared_total = torch.stack(shared_parts).float().sum(0).bfloat16()
    slices = [torch.nn.functional.linear(normalized, w) for w in full_weight.chunk(tp)]
    resident = object.__new__(ResidentEPMXFP4MoELayer)
    resident.latent_tp_size = tp
    resident.forward = Mock(return_value=slices[rank])
    group = object()
    moe = SimpleNamespace(
        use_latent_moe=True, hidden_dim=hidden, attn_tp_size=tp, attn_tp_rank=rank,
        attn_tp_group=group, gate=object(), _resident_ep_prefill_enabled=prefill,
        shared_experts=SimpleNamespace(_ffn=lambda x: shared_parts[rank]),
    )

    def gather(out, value, group):
        assert value is slices[rank]
        out.copy_(torch.cat(slices))

    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    monkeypatch.setattr(serving, "_reduce_fused_moe_tp_output", lambda *args: shared_total)
    x = torch.randn(rows, 1, hidden, dtype=torch.bfloat16)
    result = serving.moe_forward_resident_ep_decode(moe, x, resident)
    expected = torch.cat(slices, dim=-1) + shared_total
    assert torch.equal(result.reshape(rows, hidden), expected)
    assert resident.forward.call_args.kwargs["x_group"].shape == (rows, hidden)


@pytest.mark.parametrize("rows", [1, 8, 64, 96, 512])
def test_column_gather_preserves_token_and_rank_order(monkeypatch, rows):
    from batchgen.models.moonshotai.kimi_linear.moe_tp_reshard import (
        all_gather_columns,
    )

    slices = [torch.arange(rows * 8).view(rows, 8).add(rank * 4096).bfloat16() for rank in range(8)]
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor",
                        lambda out, value, group: out.copy_(torch.cat(slices)))
    output = torch.empty(rows, 64, dtype=torch.bfloat16)
    scratch = torch.empty_like(output)
    assert all_gather_columns(slices[3], 8, None, out=output, gathered=scratch) is output
    assert torch.equal(output, torch.cat(slices, dim=-1))


@pytest.mark.parametrize("bucket", [8, 96])
def test_multinode_graph_column_projection_parity(monkeypatch, bucket):
    tp, hidden, latent = 8, 32, 16
    torch.manual_seed(19)
    pool = graph.K3MoEGraphBufferPool(
        world_size=16, tp_size=tp, num_local_experts=2, intermediate_size=32,
        latent_size=latent, hidden_size=hidden, top_k=16, expert_buckets=[bucket],
        device=torch.device("cpu"), decode_impl="marlin",
    )
    segment = object.__new__(graph.K3MoEGraphSegment)
    segment.pool, segment.device = pool, torch.device("cpu")
    segment.tp_size, segment.tp_rank, segment.tp_group = tp, 5, object()
    segment.world_size, segment.hidden_size, segment.latent_size = 16, hidden, latent
    segment.latent_sharded, segment.latent_cols = True, latent // tp
    segment.shared_stream = segment.fused_front = None
    segment.fused_gate_kernel = False
    segment.top_k, segment.num_experts = 16, 32
    routed = torch.randn(bucket, latent, dtype=torch.bfloat16)
    weight = torch.randn(hidden, latent, dtype=torch.bfloat16)
    normalized = (routed.float() * torch.rsqrt(routed.float().square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
    columns = [torch.nn.functional.linear(normalized, w) for w in weight.chunk(tp)]
    shared_total = torch.randn(bucket, hidden, dtype=torch.bfloat16)
    segment.moe = SimpleNamespace(
        gate=lambda x: (torch.zeros(bucket // tp, 16, dtype=torch.int64), torch.ones(bucket // tp, 16)),
        shared_experts=SimpleNamespace(_ffn=lambda x: torch.zeros_like(x)),
    )
    segment.resident = SimpleNamespace(
        down_proj=lambda x: x[:, :latent // tp].contiguous(),
        norm=lambda x: normalized,
        up_proj=lambda x: torch.nn.functional.linear(x, weight.chunk(tp)[5]),
    )
    segment._exchange_nccl = Mock(return_value=routed)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor",
                        lambda out, value, group: out.copy_(torch.cat(columns)))
    monkeypatch.setattr(graph, "_reduce_fused_moe_tp_output", lambda *a: shared_total)
    padded = torch.zeros(bucket, hidden, dtype=torch.bfloat16)
    result = segment.forward(padded=padded, local=padded[:bucket // tp],
                             num_valid_tokens=torch.tensor([bucket // tp]))
    assert torch.equal(result["moe_output"], torch.cat(columns, dim=-1) + shared_total)
    segment._exchange_nccl.assert_called_once()


@pytest.mark.parametrize("bucket", [1, 64, 96, 512])
@torch.inference_mode()
def test_no_ipc_orders_shared_before_dispatch_and_routed_reduction(monkeypatch, bucket):
    tp, hidden, latent = 8, 32, 16
    pool = graph.K3MoEGraphBufferPool(
        world_size=tp, tp_size=tp, num_local_experts=2, intermediate_size=32,
        latent_size=latent, hidden_size=hidden, top_k=16, expert_buckets=[bucket],
        device=torch.device("cpu"), decode_impl="flashinfer_trtllm", replicated_single_node=True,
    )
    current, shared = Mock(), Mock()
    trace, active = [], current

    @contextmanager
    def stream(value):
        nonlocal active
        old, active = active, value
        try:
            yield
        finally:
            active = old

    pool.shared_stream = shared
    group = object()
    moe = SimpleNamespace(
        hidden_dim=hidden, top_k=16, attn_tp_size=tp, attn_tp_rank=3, attn_tp_group=group,
        gate=lambda x: (torch.zeros(bucket, 16, dtype=torch.int32), torch.ones(bucket, 16)),
        shared_experts=SimpleNamespace(_tp_size=tp, _tp_group=group, _ffn=lambda x: torch.ones_like(x)),
    )
    moe.gate.weight = torch.empty(16, hidden)
    resident = SimpleNamespace(
        world_size=tp, rank=3, expert_start=0, latent_tp_size=tp, comm=object(),
        decode_impl="flashinfer_trtllm", down_proj=torch.nn.Linear(hidden, latent // tp, bias=False, dtype=torch.bfloat16),
        up_proj=torch.nn.Linear(latent, hidden // tp, bias=False, dtype=torch.bfloat16),
        norm=lambda x: x,
        shard=SimpleNamespace(K_latent=latent, N=32, num_local=2,
                              run_fused=lambda x, ids, scores, out: out.fill_(2)),
    )
    segment = graph.K3MoEGraphSegment(moe, resident, pool, layer_idx=1, device=torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: current)
    monkeypatch.setattr(torch.cuda, "stream", stream)
    current.wait_stream.side_effect = lambda value: trace.append("wait_shared")
    pooled = torch.empty(bucket * hidden, dtype=torch.bfloat16)

    def reduce(module, value, group):
        trace.append("shared_sum" if active is shared else "routed_sum")
        output = pooled[:value.numel()].view_as(value)
        return output.copy_(value * tp)

    def gather(out, value, group):
        trace.append("gather")
        out.copy_(value.repeat(tp, 1))

    monkeypatch.setattr(graph, "_reduce_fused_moe_tp_output", reduce)
    monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
    padded = torch.zeros(bucket, hidden, dtype=torch.bfloat16)
    result = segment.forward(padded=padded, local=None, num_valid_tokens=torch.tensor([bucket]))
    assert trace == ["shared_sum", "wait_shared", "gather", "routed_sum", "gather"]
    expected = resident.up_proj(torch.full((bucket, latent), 16, dtype=torch.bfloat16)).repeat(1, tp) + 8
    assert torch.equal(result["moe_output"], expected)


@pytest.mark.parametrize("bucket", [1, 8, 32, 64, 128, 256, 512])
def test_deferred_output_gather_retires_shared_stream(harness, monkeypatch, bucket):
    h = harness
    h.segment.device = torch.device("cuda")
    arange = torch.arange
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "arange", lambda *a, **kw: arange(*a, **{**kw, "device": "cpu"}))
        h.segment.setup_static_buffers(bucket)
    h.segment.device = torch.device("cpu")
    h.trace.clear()
    h.segment._router_done_event.record.side_effect = lambda s: h.trace.record(h.segment._router_done_event, s, "router_done")
    h.segment._front_done_event.record.side_effect = lambda s: h.trace.record(h.segment._front_done_event, s, "front_done")
    result = h.segment.forward(
        padded=torch.zeros(bucket, h.segment.hidden_size), local=None,
        num_valid_tokens=torch.tensor([bucket], dtype=torch.int32),
        defer_output_gather=True,
    )
    bufs = h.pool.get(bucket)
    assert result == {"up_local": bufs.up_local, "shared_ar_out": bufs.shared_ar_out}
    h.ipc.allgather_add_bf16.assert_not_called()
    h.ipc.up_proj_allgather_add_bf16.assert_not_called()
    h.ipc.up_proj_gemv_push_bf16.assert_not_called()
    h.ipc.allgather_add_bf16_recv.assert_not_called()
    h.ipc.up_proj_gemv_allgather_add_bf16.assert_not_called()
    assert h.shard._bg_sm100_runner.finalize_routed.call_args.kwargs["trigger_after_push"] is (bucket <= 256)
    assert torch.all(result["shared_ar_out"] == 24)
    assert "reduce_shared" in h.trace.tails[h.current]
    names = [name for name, _ in h.trace]
    assert names.count("up") == 1 and names.count("wait_shared") == 1
    assert h.trace.precedes("reduce_shared", "up") is (bucket > 256)
    ordered = ("run_routed_gemm", "finalize_routed", "up", "wait_shared") if 1 <= bucket <= 256 else (
        "run_routed_gemm", "wait_shared", "finalize_routed", "up",
    )
    assert [names.index(name) for name in ordered] == sorted(names.index(name) for name in ordered)


@pytest.mark.parametrize("missing", ["replicated_single_node", "latent_sharded", "multicast"])
def test_deferred_gather_refuses_incompatible_layout(harness, missing):
    h = harness
    if missing == "multicast":
        h.ipc.has_nvls_multicast = False
    else:
        setattr(h.segment, missing, False)
    with pytest.raises(ValueError, match="latent-sharded NVLS"):
        h.segment.forward(padded=torch.zeros(1, h.segment.hidden_size), local=None,
                          num_valid_tokens=torch.tensor([1]), defer_output_gather=True)


@pytest.mark.parametrize("layer_idx", [0, 1, 2, 91, 92])
@pytest.mark.parametrize("defer", [False, True])
@pytest.mark.parametrize("pull_available", [False, True])
def test_local_up_projection_and_deferred_gather(harness, layer_idx, defer, pull_available):
    h = harness
    h.segment.layer_idx = layer_idx
    if not pull_available:
        del h.ipc.up_pull_buffer
    h.segment.device = torch.device("cuda")
    h.segment.setup_static_buffers(16)
    h.segment.device = torch.device("cpu")
    bufs = h.pool.get(16)
    h.trace.clear()
    h.segment._router_done_event.record.side_effect = lambda s: h.trace.record(h.segment._router_done_event, s, "router_done")
    h.segment._front_done_event.record.side_effect = lambda s: h.trace.record(h.segment._front_done_event, s, "front_done")
    result = h.segment.forward(
        padded=torch.zeros(16, h.segment.hidden_size), local=None,
        num_valid_tokens=torch.tensor([16], dtype=torch.int32), defer_output_gather=defer,
    )
    if defer:
        assert result["up_local"] is bufs.up_local
        assert result["shared_ar_out"] is bufs.shared_ar_out
        h.ipc.allgather_add_pull_bf16.assert_not_called()
        h.ipc.allgather_add_bf16.assert_not_called()
    else:
        h.ipc.allgather_add_bf16.assert_called_once_with(
            bufs.up_local, bufs.shared_ar_out, bufs.moe_out,
        )
        assert result["moe_output"] is bufs.moe_out
    if pull_available:
        h.ipc.up_pull_buffer.assert_not_called()
    h.ipc.allgather_add_pull_bf16.assert_not_called()
