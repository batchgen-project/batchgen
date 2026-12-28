"""CPU checks of the streamed SP8 buffer layout and ring leases."""

import inspect
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")

from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import StreamedSP8LayerBuffer


def _buffer(device, *, n=3072, k=3584, slots=224, arena=None):
    return StreamedSP8LayerBuffer(
        core_engine=Mock(), device=device, tp_group=None, tp_rank=0, tp_size=8,
        num_experts=896, intermediate_size=n, latent_size=k,
        acquire_batch_size=slots, expert_weight_layout="shuffled",
        moe_top_k=16, moe_tune_max_tokens=8192, arena=arena,
    )


@pytest.mark.parametrize("device", ["cpu", "meta"])
def test_non_cuda_construction_needs_no_cuda(monkeypatch, device):
    for name in ("Stream", "Event"):
        monkeypatch.setattr(torch.cuda, name, Mock(side_effect=AssertionError))
    buf = _buffer(device)
    assert buf.local is buf.compute is None
    buf.close()


def test_arena_owns_both_streamed_weight_buffers():
    arena = Mock()
    arena.carve.side_effect = lambda shape, dtype: torch.empty(shape, dtype=dtype)
    buf = _buffer("cpu", n=64, k=32, arena=arena)
    buf._allocate()
    buf._allocate()
    assert arena.carve.call_count == 2 * len(buf.buffer_shapes)
    for key in buf.buffer_shapes:
        assert buf.local[key].data_ptr() != buf.compute[key].data_ptr()
    buf.close()


def test_cuda_allocation_is_eager_and_exact(monkeypatch):
    # Redirect the CUDA allocations to meta storage, retaining real shapes.
    def on_meta(factory):
        def allocate(*args, device, **kwargs):
            assert str(device) in {"cuda:0", "meta"}
            return factory(*args, device="meta", **kwargs)
        return allocate

    for name in ("empty", "arange"):
        monkeypatch.setattr(torch, name, on_meta(getattr(torch, name)))
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    with torch.inference_mode():
        buf = _buffer("cuda:0")
    for tensors in (buf.local, buf.compute):
        assert all(not t.is_inference() for t in tensors.values())
        assert sum(t.nbytes for t in tensors.values()) == (
            112 * 3 * 3072 * 3584 // 32 * 17
        )


@pytest.mark.parametrize("slots", [112, 224])
def test_full_layer_ingress_and_lease_lifetime(monkeypatch, slots):
    buf = _buffer("cpu", n=64, k=32, slots=slots)
    ingress = buf._prefetch_stream = Mock()
    compute = Mock()
    buf._local_free = Mock()
    copied = Mock()
    monkeypatch.setattr(torch.cuda, "Event", lambda: copied)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    active = []

    @contextmanager
    def stream(s):
        active.append(s)
        yield
        active.pop()

    monkeypatch.setattr(torch.cuda, "stream", stream)

    def get_weights(name):
        assert active == [ingress]
        return {
            key: torch.full(shape, int(key[1]), dtype=torch.uint8)
            for key, shape in buf.shapes.items()
        }

    engine = buf.core_engine
    engine.get_weights.side_effect = get_weights
    buf._load_layer_bytes(5)
    assert engine.get_weights.call_count == 112
    ingress.synchronize.assert_not_called()
    copied.record.assert_called_once_with(ingress)
    buf._local_free.record.assert_called_once_with(ingress)
    compute.wait_stream.assert_called_once_with(ingress)
    engine.free_weights_buffer.assert_not_called()
    for key in ("g13_packed", "g13_scale"):
        up, gate = buf.compute[key].chunk(2, dim=1)
        assert (up == 3).all() and (gate == 1).all()
    assert "torch.cat" not in inspect.getsource(buf._make_shard_shuffled)
    engine.free_weights_buffer.side_effect = lambda name: copied.synchronize.assert_called_once()
    buf.close()
    assert engine.free_weights_buffer.call_args_list == engine.get_weights.call_args_list


def test_partial_layer_failure_drains_before_releasing_slots(monkeypatch):
    from contextlib import nullcontext

    buf = _buffer("cpu", n=64, k=32)
    ingress = Mock()
    monkeypatch.setattr(torch.cuda, "stream", nullcontext)
    engine = buf.core_engine
    engine.get_weights.side_effect = [
        {key: torch.zeros(shape, dtype=torch.uint8) for key, shape in buf.shapes.items()},
        RuntimeError("copy engine failed"),
    ]
    engine.free_weights_buffer.side_effect = lambda name: ingress.synchronize.assert_called_once()
    with pytest.raises(RuntimeError, match="copy engine failed"):
        buf._acquire_local_shard(2, stream=ingress)
    engine.free_weights_buffer.assert_called_once_with("routed_expert_2_0")
    assert buf._held_slots is None


def test_b300_forward_stripes_at_padded_threshold(monkeypatch):
    from batchgen.hardware.machine_family import MachineFamily
    from batchgen.models.moonshotai.kimi_linear.machine_profile import k3_engine_profile
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    row = k3_engine_profile(MachineFamily.B300, 8)
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())
    buffer = Mock(tp_size=8, expert_start=0, experts_per_rank=112)
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=1, buffer=buffer, down_proj=None, norm=None, up_proj=None,
        collective_stripe_threshold_rows=row.prefill_collective_stripe_threshold_rows,
    )
    layer._forward_striped = Mock()
    layer._prepare_routes = Mock(side_effect=RuntimeError("wide path"))
    with pytest.raises(RuntimeError, match="wide path"):
        layer.forward(torch.empty(1023, 16), None, 8184)
    layer._forward_striped.assert_not_called()
    layer.forward(torch.empty(1024, 16), None, 8185)
    layer._forward_striped.assert_called_once()


@pytest.mark.parametrize("striped", [False, True])
def test_fused_forward_skips_compact_route_stats_host_sync(monkeypatch, striped, streams):
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    trace, _ = streams
    stats_mock = Mock(side_effect=AssertionError("fused path must not call route stats"))
    monkeypatch.setattr(sp8, "compact_dispatch_route_stats_by_chunk", stats_mock)
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())
    monkeypatch.setattr(sp8.dist, "all_gather_into_tensor", lambda out, inp, **kwargs: out.copy_(inp))
    monkeypatch.setattr(sp8.dist, "reduce_scatter_tensor", lambda out, inp, **kwargs: out.copy_(inp))

    combined_ids = []

    def run_fused(lat, idx, wt):
        combined = lat.to(torch.float32)
        combined_ids.append(id(combined))
        return combined

    shard = Mock(K_latent=4)
    shard.run_fused = Mock(side_effect=run_fused)
    buffer = Mock(tp_size=1, tp_group=None, expert_start=0, experts_per_rank=4)
    buffer.load.return_value = shard
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=1,
        buffer=buffer,
        down_proj=lambda t: torch.ones((t.shape[0], 4), dtype=torch.bfloat16),
        norm=lambda t: t,
        up_proj=lambda t: torch.ones((t.shape[0], 8), dtype=torch.bfloat16),
        chunk_rows=4,
        collective_stripe_threshold_rows=2 if striped else 16,
    )
    x = torch.zeros((4, 8), dtype=torch.bfloat16)
    gate = lambda t: (
        torch.zeros((t.shape[0], 2), dtype=torch.int32),
        torch.ones((t.shape[0], 2), dtype=torch.float32),
    )

    out = layer.forward(x, gate, 4)

    assert out.shape == (4, 8)
    assert shard.run_fused.call_count >= 1
    assert not any(event[0] == "cast" for event in trace)
    if striped:
        assert all(("use", "comm", ident) in trace for ident in combined_ids)
    stats_mock.assert_not_called()


@pytest.fixture
def streams(monkeypatch):
    trace = []
    active = ["compute"]

    class Stream:
        def __init__(self, name, device):
            self.name = name
            self.device = device

        def record_event(self):
            assert active[0] == self.name
            event = len(trace)
            trace.append(("record", self.name, event))
            return event

        def wait_event(self, event):
            assert active[0] == self.name
            trace.append(("wait", self.name, event))

    @contextmanager
    def use(stream):
        active[0] = stream.name
        try:
            yield
        finally:
            active[0] = "compute"

    compute = Stream("compute", torch.device("cpu"))
    copy = torch.Tensor.copy_

    def track_cast(dst, src, *args, **kwargs):
        if dst.dtype == torch.float32 and src.dtype == torch.bfloat16:
            # The GEMM result is allocated on compute. The comm stream must
            # own a reference before the cast, even when the stripe is empty.
            if active[0] == "comm":
                assert trace[-1] == ("use", "comm", id(src))
            trace.append(("cast", active[0]))
        return copy(dst, src, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "copy_", track_cast)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device, priority=0: Stream("comm", device))
    monkeypatch.setattr(torch.cuda, "stream", use)
    monkeypatch.setattr(torch.Tensor, "record_stream",
                        lambda t, stream: trace.append(("use", stream.name, id(t))))
    return trace, active


@pytest.mark.parametrize("valid", [0, 2, 3, 4, 5])
@pytest.mark.parametrize("striped", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_uneven_ep(monkeypatch, streams, valid, striped, fused):
    from types import SimpleNamespace
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    trace, active = streams
    overlap = fused and striped
    group = object()
    wire = []
    sizes = []
    calls = []
    rank_rows = []
    live = set()
    gathered_ptrs = []
    local_ptrs = []
    combined_ptrs = []

    def prepare(x, gate, count, latent_size):
        # With no padding each stripe has exactly one post projection; the
        # 3-slot pipeline keeps at most 3 stripes live (AG(i+1), GEMM/RS(i),
        # and draining RS(i-1)).
        if valid == 5:
            live.add(len(sizes))
            assert len(live) <= 3
        trace.append(("prep",))
        return prepare_routes(x, gate, count, latent_size)

    def up(t):
        assert t.dtype == torch.bfloat16
        if overlap:
            if valid == 5:
                live.remove(min(live))
            trace.append(("post",))
        return project(t)

    def gather(out, src, *, group):
        assert group is buffer.tp_group
        assert active[0] == ("comm" if overlap else "compute")
        gathered_ptrs.append(out.data_ptr())
        trace.append(("ag",))
        wire.extend([("comm", id(src)), ("compute", id(out))])
        # Rank zero may be empty while all peers still have real tokens.
        out[:len(src)].copy_(src)
        out[len(src):].fill_(0 if src.dtype == torch.int32 else 1)
        if src.dtype == torch.int32:
            sizes.append(len(src))
            rank_rows.append(src.clone())

    def scatter(out, src, *, op, group):
        assert active[0] == ("comm" if overlap else "compute")
        assert group is buffer.tp_group and op == sp8.dist.ReduceOp.SUM
        assert src.dtype == out.dtype == torch.float32
        wire.append(("compute", id(out)))
        combined_ptrs.append(src.data_ptr())
        local_ptrs.append(out.data_ptr())
        trace.append(("rs",))
        out.copy_(src[:len(out)] * 8)

    def run(latent, ids, weights):
        assert active[0] == "compute" and len(ids) <= 16
        assert latent.dtype == torch.bfloat16
        assert weights.dtype == torch.float32
        assert torch.equal(weights, (ids >= 0).float())
        assert torch.any(ids >= 0)
        assert torch.all(latent[ids[:, 0] < 0] == 0)
        trace.append(("gemm",))
        combined = latent * 2
        wire.append(("comm", id(combined)))
        return combined

    def gate(t):
        assert len(t)
        calls.append(len(t))
        return torch.zeros(len(t), 2, dtype=torch.int32), torch.ones(len(t), 2)

    def project(t):
        assert len(t) and active[0] == "compute"
        return t + 1

    shard = SimpleNamespace(K_latent=4, run_fused=run if fused else None)
    buffer = Mock(tp_size=8, tp_group=group, expert_start=0,
                  experts_per_rank=112, moe_top_k=2)
    buffer.load.return_value = shard
    buffer.allow_full_overwrite.side_effect = lambda: trace.append(("release",))
    helper = Mock()
    helper._expert_path.side_effect = lambda x, ids, *a, **kw: (x, ids)
    helper._combine_fp32.side_effect = lambda x, ids, w, *a: run(x, ids, w).float()
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", lambda *a, **kw: helper)
    monkeypatch.setattr(sp8, "compact_dispatch_route_stats_by_chunk",
                        lambda *a: [(1, 1)] * 3)
    monkeypatch.setattr(sp8.StreamedSP8MXFP4MoELayer, "prefill_dequant_once",
                        staticmethod(lambda *a: None))
    monkeypatch.setattr(sp8.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(sp8.dist, "reduce_scatter_tensor", scatter)
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=1, buffer=buffer, down_proj=project, norm=project,
        up_proj=up, chunk_rows=16, collective_chunk_rows=1,
        collective_stripe_threshold_rows=8 if striped else 64,
    )
    if overlap:
        prepare_routes = layer._prepare_routes
        monkeypatch.setattr(layer, "_prepare_routes", prepare)
    x = torch.arange(valid * 4, dtype=torch.bfloat16).reshape(valid, 4)
    out = layer.forward(x, gate, valid, local_rows_pad=5)
    torch.testing.assert_close(out, (x + 1) * 16 + 2)
    assert sum(calls) == valid
    assert sizes == ([2, 2, 1] if overlap else [1] * 5 if striped else [5])
    ids = torch.cat(rank_rows)
    assert torch.all(ids[:valid] == 0) and torch.all(ids[valid:] == -1)
    buffer.allow_full_overwrite.assert_called_once()
    if overlap:
        assert sorted(e[1:] for e in trace if e[0] == "use") == sorted(wire)
        # 3 distinct gather/local slots + 2 double-buffered combine slots.
        assert len({tuple(gathered_ptrs[i:i + 3]) for i in (0, 3, 6)}) == 3
        assert len(set(local_ptrs)) == 3
        assert len(set(combined_ptrs)) == 2
        if valid == 5:
            assert not live
        events = [e[2] for e in trace if e[0] == "record"]
        assert len(events) == 12

        def record(i):
            return ("record", "comm" if i % 2 else "compute", events[i])

        def wait(i):
            return ("wait", "compute" if i % 2 else "comm", events[i])

        def ag(i):
            return [("prep",), record(i), wait(i), *[("ag",)] * 3, record(i + 1)]

        def post(start):
            return [("post",)] if valid > start else []

        # RS(i) overlaps GEMM(i+1): post(0) drains after GEMM(1), post(1) after GEMM(2).
        assert [e for e in trace if e[0] != "use"] == [
            *ag(0), *ag(2),
            wait(1), ("gemm",), record(4), wait(4), ("cast", "comm"), ("rs",), record(5),
            *ag(6),
            wait(3), ("gemm",), record(8), wait(8), ("cast", "comm"), ("rs",), record(9),
            wait(5), *post(0),
            wait(7), ("gemm",), ("release",), record(10), wait(10),
            ("cast", "comm"), ("rs",), record(11),
            wait(9), *post(2),
            wait(11), *post(4),
        ]
        # Verify 4-stripe run reuses gather/local slot 0 on stripe 3 and combine slot 0 on stripe 2.
        if valid == 5:
            gathered_ptrs.clear()
            local_ptrs.clear()
            combined_ptrs.clear()
            x7 = torch.arange(7 * 4, dtype=torch.bfloat16).reshape(7, 4)
            out7 = layer.forward(x7, gate, 7, local_rows_pad=7)
            torch.testing.assert_close(out7, (x7 + 1) * 16 + 2)
            assert gathered_ptrs[9:12] == gathered_ptrs[:3]
            assert local_ptrs[3] == local_ptrs[0]
            assert combined_ptrs[2] == combined_ptrs[0]
            assert not live
    trace.clear()
    assert layer.forward(x[:0], gate, 0, local_rows_pad=0).shape == (0, 4)
    assert trace == [("release",)]
    with pytest.raises(ValueError, match="stride"):
        layer.forward(x, gate, valid, local_rows_pad=valid - 1)


@pytest.mark.parametrize("valid,pad", [(0, 7), (5, 7), (7, 7), (1, 1)])
@torch.inference_mode()
def test_single_mxfp8_gather(monkeypatch, streams, valid, pad):
    from types import SimpleNamespace
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    trace, _ = streams
    gathers = []
    routed = []
    seen = []
    x = torch.arange(valid * 4, dtype=torch.bfloat16).view(valid, 4)
    down = torch.nn.Linear(4, 32, bias=False, dtype=x.dtype)
    up = torch.nn.Linear(32, 4, bias=False, dtype=x.dtype)
    gate = SimpleNamespace(
        weight=torch.ones(8, 4, dtype=torch.float32),
        e_score_correction_bias=torch.arange(8).float(),
        moe_router_activation_func="sigmoid", moe_renormalize=True,
        num_expert_group=1, topk_group=1, top_k=2, routed_scaling_factor=2.,
    )

    def route(logits, bias, **kw):
        assert logits.dtype == torch.bfloat16 and logits.stride() == (40, 1)
        assert kw["latent_offset"] == 8 and kw["routed_scaling_factor"] == 2.
        assert bias is gate.e_score_correction_bias
        routed.append(logits.as_strided((len(logits), 40), (40, 1)))
        kw["latent_q_out"].fill_(1)
        kw["latent_sf_out"].fill_(127)
        kw["topk_indices"].fill_(3)
        kw["topk_weights"].fill_(0.5)

    def gather(out, src, **kwargs):
        assert src.dtype == torch.uint8 and src.is_contiguous()
        assert src.size(1) in (32, 1 + 16)
        gathers.append((src.size(1), out.data_ptr()))
        out.copy_(src.repeat(2, 1))

    def run(q, sf, ids, weights):
        assert all(t.is_contiguous() for t in (q, sf, ids, weights))
        assert q.dtype == torch.float8_e4m3fn and sf.dtype == torch.uint8
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        mask = ids[:, 0] >= 0
        assert torch.equal(q.float(), mask[:, None].expand_as(q).float())
        assert torch.equal(sf, mask[:, None] * 127)
        assert torch.equal(weights, mask[:, None].expand_as(ids) * 0.5)
        assert torch.equal(ids, (mask[:, None] * 4 - 1).expand_as(ids))
        seen.extend(mask[:len(mask) // 2].tolist())
        return q.bfloat16()

    def scatter(out, src, **kwargs):
        assert src.dtype == out.dtype == torch.float32
        out.copy_(src.chunk(2)[0])

    monkeypatch.setattr(sp8, "gate_sigmoid_topk_mxfp8_bf16_cuda", route)
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())
    monkeypatch.setattr(sp8.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(sp8.dist, "reduce_scatter_tensor", scatter)
    buffer = Mock(tp_size=2, expert_start=0, experts_per_rank=4, moe_comm_stream=None)
    buffer.load.return_value = SimpleNamespace(
        K_latent=32, run_fused=Mock(side_effect=AssertionError),
        run_fused_prequantized=run,
    )
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=1, buffer=buffer, down_proj=down, norm=None, up_proj=up,
        chunk_rows=4, collective_stripe_threshold_rows=4,
    )
    expected = up(torch.ones(valid, 32, dtype=x.dtype))
    monkeypatch.setattr(up, "forward", Mock(side_effect=AssertionError))
    result = layer.forward(x, gate, valid, local_rows_pad=pad)
    torch.testing.assert_close(result, expected)
    if valid:
        torch.testing.assert_close(torch.cat(routed), torch.cat(
            [x @ gate.weight.bfloat16().T, down(x)], dim=1
        ))
    assert seen == [True] * valid + [False] * (pad - valid)
    n_stripes = (pad + 1) // 2
    assert len(gathers) == 2 * n_stripes
    assert trace.count(("cast", "comm")) == n_stripes
    if pad == 7:
        q_ptrs = [ptr for width, ptr in gathers if width == 32]
        assert len(set(q_ptrs)) == 3 and q_ptrs[3] == q_ptrs[0]


@pytest.mark.parametrize("activation", ["silu", "situ"])
@torch.inference_mode()
def test_shared_addmm_accumulates_into_routed(activation):
    from types import SimpleNamespace
    from unittest.mock import patch

    # The attention dependencies are unavailable on CPU and unused by KimiMLP.
    with patch.dict("sys.modules", {"fla.modules": Mock(), "fla.ops.kda": Mock()}):
        from batchgen.models.moonshotai.kimi_linear.model import KimiMLP

    mlp = KimiMLP(SimpleNamespace(hidden_size=4, intermediate_size=8, hidden_act=activation))
    x = torch.randn(7, 4)
    out = torch.randn_like(x)
    expected = out + mlp._ffn(x)
    assert mlp.forward_into(x, out, accumulate=True) is out
    torch.testing.assert_close(out, expected)
    mlp._tp_size = 2
    with pytest.raises(ValueError, match="TP"):
        mlp.forward_into(x, out, accumulate=True)
