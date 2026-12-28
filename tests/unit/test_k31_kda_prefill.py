# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU coverage for K3 prefill projection and token-major conv dispatch."""

import importlib
import itertools
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.models.moonshotai.kimi_linear import serving_modules as serving


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("heads,tokens", [(12, 3), (12, 137), (96, 7)])
@torch.no_grad()
def test_prefill_projects_dense_beta_and_forget_input(monkeypatch, dtype, heads, tokens):
    layer = nn.Module()
    layer.num_heads, layer.head_dim = heads, 128
    channels = heads * layer.head_dim
    layer.use_full_rank_gate = True
    for name in ("q", "k", "v", "g", "b", "f_a"):
        width = {"b": heads, "f_a": 128}.get(name, channels)
        setattr(layer, name + "_proj", nn.Linear(32, width, bias=False, dtype=dtype))
    layer.f_b_proj = nn.Linear(128, channels, bias=False, dtype=dtype)
    x = torch.randn(tokens, 32, dtype=dtype)
    expected = serving._kda_project(layer, x)
    assert serving.fuse_kda_decode_projections(layer)
    outputs = {}
    native_linear = serving.F.linear

    def linear(rows, weight, bias=None):
        assert rows is x
        result = native_linear(rows, weight, bias)
        outputs[weight.data_ptr()] = result
        return result

    mm = Mock(wraps=torch.mm)
    monkeypatch.setattr(serving.F, "linear", linear)
    monkeypatch.setattr(torch, "mm", mm)
    actual = serving._kda_project(layer, x)
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got, ref)
    q, k, v, f, beta, z = actual
    # The inputs reach both consumers directly from independent GEMMs.
    assert len(outputs) == 3
    mm.assert_called_once()
    f_a = mm.call_args.args[0]
    assert f_a is outputs[layer.f_a_proj.weight.data_ptr()]
    assert beta is outputs[layer.b_proj.weight.data_ptr()]
    assert f_a.shape == (tokens, 128) and f_a.is_contiguous()
    assert beta.shape == (tokens, heads) and beta.is_contiguous()
    assert len({t.untyped_storage().data_ptr() for t in (q, beta, f_a)}) == 3
    assert f.is_contiguous()
    for view in (q, k, v, z):
        assert not view.is_contiguous()
        assert view.stride(0) == 4 * channels and view.stride(-1) == 1
    assert z.stride(1) == 128
    assert z.storage_offset() == 3 * channels


def test_channel_major_conv_accepts_slab_views(monkeypatch):
    from batchgen_kernels import conv1d

    kernel = Mock()
    monkeypatch.setattr(conv1d, "_get_ext", lambda: kernel)
    slab = torch.randn(5, 128, dtype=torch.bfloat16)
    x = slab[:, :64]
    args = (x.new_ones(64, 4), None, x.new_zeros(1, 64, 3),
            torch.tensor([0, 5]), torch.tensor([0]), None)
    result = serving._kda_prefill_conv(x, *args)
    kernel.causal_conv1d_fwd.assert_called_once()
    assert result.data_ptr() != x.data_ptr()
    torch.testing.assert_close(result, x)
    dense = x.contiguous()
    assert serving._kda_prefill_conv(dense, *args) is dense


@pytest.mark.parametrize("heads,cap", [(12, 65536), (48, 65536), (96, 65536), (192, 32768)])
def test_workspace_cap(heads, cap):
    assert serving._kda_chunk_segment_tokens(heads, 128) == cap
    assert cap % 1024 == 0
    assert 12 * cap * heads * 128 * 2 <= 18 << 30


@pytest.mark.parametrize("inference", [True, False])
def test_cast_filters_are_cached_until_weights_change(inference):
    with torch.inference_mode(inference), torch.no_grad():
        conv = nn.Conv1d(8, 8, 4, groups=8, bias=True)
        w, b = serving._conv_weights(conv, torch.bfloat16)
        assert w.dtype == b.dtype == torch.bfloat16
        assert torch.equal(w, conv.weight.bfloat16())
        again = serving._conv_weights(conv, torch.bfloat16)
        assert w is again[0] and b is again[1]
        conv.weight = nn.Parameter(torch.zeros_like(conv.weight))
        assert not serving._conv_weights(conv, torch.bfloat16)[0].count_nonzero()
        if not inference:
            conv.weight.fill_(1)
            conv.bias.fill_(2)
            new_w, new_b = serving._conv_weights(conv, torch.bfloat16)
            assert new_w.eq(1).all() and new_b.eq(2).all()


class _Pointer:
    """Address a CPU tensor's storage using the kernel's element offsets."""

    def __init__(self, tensor, offset=None):
        self.tensor = tensor
        self.dtype = SimpleNamespace(element_ty=tensor.dtype)
        self.offset = tensor.storage_offset() if offset is None else offset
        size = tensor.untyped_storage().nbytes() // tensor.element_size()
        self.flat = tensor.as_strided((size,), (1,), storage_offset=0)

    def __add__(self, delta):
        return _Pointer(self.tensor, self.offset + delta)


@pytest.fixture
def cpu_triton(monkeypatch):
    """Execute JIT bodies with CPU tensor primitives in reverse grid order."""
    triton = ModuleType("triton")
    tl = triton.language = ModuleType("triton.language")
    tl.extra = ModuleType("triton.language.extra")
    tl.extra.libdevice = SimpleNamespace(exp=torch.exp)
    tl.int32, tl.int64, tl.float32, tl.constexpr = torch.int32, torch.int64, torch.float32, int
    tl.full = lambda shape, value, dtype: torch.full(shape, value, dtype=dtype)
    tl.zeros = lambda shape, dtype: torch.zeros(shape, dtype=dtype)
    tl.arange, tl.where = torch.arange, torch.where
    tl.minimum = lambda x, y: x.clamp_max(y)
    tl.range = lambda start, end, **kwargs: range(start, end)
    tl.math = SimpleNamespace(fma=lambda a, b, c: a * b + c, div_rn=torch.div)
    tl.sigmoid, tl.sqrt, tl.sum = torch.sigmoid, torch.sqrt, torch.sum

    def load(ptr, mask=None, other=None):
        if mask is None:
            return ptr.flat[ptr.offset]
        result = torch.full(mask.shape, other, dtype=ptr.tensor.dtype)
        result[mask] = ptr.flat[ptr.offset[mask]]
        return result

    def store(ptr, value, mask):
        ptr.flat[ptr.offset[mask]] = value[mask].to(ptr.tensor.dtype)

    tl.load, tl.store = load, store
    launches = []

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def run(*args, num_warps, **kwargs):
                launches.append((self.fn.__name__, grid))
                args = [_Pointer(a) if torch.is_tensor(a) else a for a in args]
                for pid in itertools.product(*(reversed(range(n)) for n in grid)):
                    tl.program_id = lambda axis, ids=pid: torch.tensor(ids[axis], dtype=torch.int32)
                    self.fn(*args, **kwargs)
            return run

    triton.jit = lambda fn=None, **kwargs: Kernel if fn is None else Kernel(fn)
    triton.cdiv = lambda a, b: (a + b - 1) // b
    for mod in (triton, tl, tl.extra):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    name = serving.__package__ + ".kda_conv_triton"
    spec = importlib.util.spec_from_file_location(name, serving.__file__.replace(
        "serving_modules.py", "kda_conv_triton.py"))
    conv = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, conv)
    spec.loader.exec_module(conv)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    serving._get_strided_gated_rmsnorm_kernel.cache_clear()
    yield launches
    serving._get_strided_gated_rmsnorm_kernel.cache_clear()


def _conv_reference(x, weights, pool, bounds, slots, init):
    weight, bias = weights
    result = x.clone()
    for i, slot in enumerate(slots):
        if slot == -1:
            continue
        lo, hi = bounds[i:i + 2]
        history = pool[slot] if init is not None and init[i] else torch.zeros_like(pool[slot])
        rows = torch.cat((history.T, x[lo:hi])).float()
        acc = torch.zeros_like(rows[3:]) if bias is None else bias.float()
        for tap in range(4):
            acc = acc + rows[tap:tap + hi - lo] * weight[:, 0, tap].float()
        result[lo:hi] = acc / (1 + torch.exp(-acc))
        pool[slot] = rows[-3:].T
    return result


@pytest.mark.parametrize("layout", ["kv", "vk"])
@pytest.mark.parametrize("resume,bias", [(False, False), (True, False), (True, True)])
def test_qkv_single_launch_varlen_tail_and_halo(cpu_triton, layout, resume, bias):
    gen = torch.Generator().manual_seed(213)
    bounds = [0, 1, 3, 67, 132, 198, 327, 329]
    slots = [3, 0, 5, 2, 6, 1, -1]
    init = torch.tensor([True, True, False, True, False, True, False]) if resume else None
    channels = 272

    def rand(*shape):
        return torch.randn(*shape, generator=gen).bfloat16()

    slab = rand(bounds[-1], 4 * channels + 144)
    raw = slab.clone()
    inputs = slab[:, :3 * channels].chunk(3, dim=1)
    filters = tuple((rand(channels, 1, 4), rand(channels) if bias else None) for _ in inputs)
    storage = rand(8, 3, 3 * channels).transpose(1, 2)
    if layout == "kv":
        storage = storage.contiguous()
    expected_pool = storage.clone()
    pools = storage.chunk(3, dim=1)
    state = SimpleNamespace(conv_q=pools[0], conv_k=pools[1], conv_v=pools[2])
    outputs = serving._kda_prefill_qkv(
        *inputs, filters, state, torch.tensor(bounds, dtype=torch.int32),
        torch.tensor(slots, dtype=torch.int32), init,
    )
    assert len(cpu_triton) == 1 and cpu_triton[0][1][-1] == 3
    assert torch.equal(slab, raw)
    for actual, x, pair, pool in zip(outputs, inputs, filters, expected_pool.chunk(3, dim=1)):
        ref = _conv_reference(x, pair, pool, bounds, slots, init)
        assert actual.is_contiguous() and torch.equal(actual, ref)
    assert torch.equal(storage, expected_pool)


@pytest.mark.parametrize("heads,stride", [(3, 1664), (12, 6144), (96, 49152)])
@pytest.mark.parametrize("gain_dtype", [torch.bfloat16, torch.float32])
def test_gated_norm_reads_strided_slab_once(cpu_triton, heads, stride, gain_dtype):
    gen = torch.Generator().manual_seed(578)
    tokens, dim = 5, 128
    x = torch.randn(tokens, heads, dim, generator=gen).bfloat16()
    slab = torch.randn(tokens, stride, generator=gen).bfloat16()
    z = slab[:, 3 * heads * dim:4 * heads * dim].view_as(x)
    norm = SimpleNamespace(
        weight=torch.randn(dim, generator=gen, dtype=gain_dtype),
        eps=1e-5, activation="sigmoid", norm_before_gate=True,
    )
    y = x.float() / torch.sqrt(x.float().square().mean(-1, keepdim=True) + norm.eps)
    expected = (y * norm.weight.float() * torch.sigmoid(z.float())).bfloat16()
    out = serving._strided_gated_rmsnorm(SimpleNamespace(o_norm=norm), x, z, out=x)
    assert out is x and torch.equal(x, expected)
    assert cpu_triton == [("_strided_gated_rmsnorm_kernel", (tokens * ((heads + 3) // 4),))]


@pytest.mark.parametrize("heads", [12, 96])
def test_dsa_prefill_gate_executes_strided_sigmoid_mul(cpu_triton, monkeypatch, heads):
    from batchgen.models.moonshotai.kimi_linear import (
        dsa_sparse_prefill,
        kv_layout,
    )

    monkeypatch.setattr(kv_layout, "_TRITON_SIGMOID_MUL_KERNEL", None)
    gen = torch.Generator().manual_seed(902)
    width = heads * 128
    x = torch.randn(3, width, generator=gen).bfloat16()
    gate = torch.randn(3, width + 32, generator=gen).bfloat16()[:, 16:-16]
    expected = (x.float() * gate.float().sigmoid()).bfloat16()
    out = dsa_sparse_prefill._gate_output(x, gate)
    assert out is x and torch.equal(x, expected)
    assert cpu_triton == [("_fused_sigmoid_mul_kernel", (3, (width + 1023) // 1024))]


@pytest.mark.parametrize("flashinfer", [False, True])
@pytest.mark.parametrize("pooled,fail_conv", [(False, False), (True, False), (False, True)])
@torch.no_grad()
def test_f_b_overlaps_conv_and_joins_before_first_chunk(monkeypatch, cpu_triton, pooled, fail_conv, flashinfer):
    timeline = []
    main, aux = Mock(), Mock()
    start_ev, done_ev = Mock(), Mock()
    events_created = [start_ev, done_ev]
    event_iter = iter(events_created)
    start_ev.record.side_effect = lambda stream: timeline.append(("record_start", stream))
    aux.wait_event.side_effect = lambda event: timeline.append(("fork", event))
    done_ev.record.side_effect = lambda stream: timeline.append(("record_done", stream))
    main.wait_event.side_effect = lambda event: timeline.append(("join", event))

    @contextmanager
    def stream(selected):
        assert selected is aux
        timeline.append("enter")
        yield
        timeline.append("leave")

    recorded = []
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda tensor, s: recorded.append((tensor.data_ptr(), s)))
    monkeypatch.setattr(torch.cuda, "stream", stream)
    monkeypatch.setattr(torch.cuda, "Event", lambda: next(event_iter))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: main)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(serving, "_KDA_PREFILL_AUX_EVENTS", {})
    monkeypatch.setattr(serving, "_kda_aux_stream", lambda x: aux)
    layer = nn.Module()
    layer.num_heads, layer.head_dim = 2, 8
    layer.use_full_rank_gate, layer.gate_lower_bound = True, -5.0
    layer.A_log, layer.dt_bias = torch.zeros(2), torch.zeros(16)
    for name, width in (("q", 16), ("k", 16), ("v", 16), ("g", 16), ("b", 2), ("f_a", 8)):
        setattr(layer, name + "_proj", nn.Linear(4, width, bias=False, dtype=torch.bfloat16))
    layer.f_b_proj = nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    layer.o_proj = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    layer.o_norm = SimpleNamespace(weight=torch.ones(8), eps=1e-5)
    for name in ("q", "k", "v"):
        setattr(layer, name + "_conv1d", nn.Conv1d(16, 16, 4, groups=16, bias=False))
    assert serving.fuse_kda_decode_projections(layer)
    state = SimpleNamespace(
        recurrent_pool=torch.zeros(2, 2, 8, 8), recurrent_layout="vk",
        conv_q=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
        conv_k=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
        conv_v=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
    )
    tokens = serving.KDA_PREFILL_GATE_OVERLAP_MIN_TOKENS
    x = torch.randn(tokens, 4).bfloat16()
    expected_beta = layer.b_proj(x)
    expected_f = layer.f_b_proj(layer.f_a_proj(x)).view(tokens, 2, 8)
    cu = torch.tensor([0, 128, tokens], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)
    init = torch.tensor([True, False])
    levels = None
    if pooled:
        levels = tuple(SimpleNamespace(
            fork_children=None, token_start=lo, token_end=hi,
            bounds=cu[i:i + 2] - lo, slots=slots[i:i + 1], has_initial_state=init[i:i + 1],
        ) for i, (lo, hi) in enumerate(((0, 128), (128, tokens))))

    original_linear, original_mm, original_conv = serving.F.linear, torch.mm, serving._kda_prefill_qkv

    def tracked_linear(a, w, b=None):
        if w.data_ptr() == layer.f_a_proj.weight.data_ptr():
            timeline.append("f_a")
        elif w.data_ptr() == layer.b_proj.weight.data_ptr():
            timeline.append("b_proj")
        return original_linear(a, w, b)

    def mm(a, b, **kw):
        if b.data_ptr() == layer.f_b_proj.weight.data_ptr():
            assert a.is_contiguous()
            timeline.append("f_b")
        return original_mm(a, b, **kw)

    def conv(*args):
        timeline.append("conv")
        if fail_conv:
            raise ValueError("invalid convolution state")
        return original_conv(*args)

    consumed = []
    logits = []

    def chunk(**kwargs):
        timeline.append("chunk")
        assert kwargs["beta"].is_contiguous()
        logits.append(kwargs["beta"][0])
        if flashinfer:
            assert kwargs["backend"] == "cute-dsl-persistent"
            assert kwargs["beta_is_logit"] is True
            assert "use_beta_sigmoid_in_kernel" not in kwargs
            assert kwargs["lower_bound"] == -5.0
            assert kwargs["use_gate_in_kernel"] and kwargs["use_qk_l2norm_in_kernel"]
            assert kwargs["output_final_state"]
            assert all(kwargs[key].dtype == torch.bfloat16 for key in ("q", "k", "v", "g", "beta"))
            assert kwargs["A_log"].dtype == kwargs["dt_bias"].dtype == torch.float32
        else:
            assert kwargs["use_beta_sigmoid_in_kernel"]
        if pooled:
            assert kwargs["cu_seqlens"] is None
        else:
            torch.testing.assert_close(kwargs["cu_seqlens"], cu if flashinfer else cu.long())
        assert kwargs["initial_state"].dtype == torch.float32
        assert not kwargs.get("transpose_state_layout") and not kwargs.get("state_v_first")
        consumed.append(kwargs["g"][0])
        return kwargs["q"].clone(), kwargs["initial_state"]

    monkeypatch.setattr(serving.F, "linear", tracked_linear)
    monkeypatch.setattr(serving, "_kda_prefill_qkv", conv)
    monkeypatch.setattr(torch, "mm", mm)
    fake = ModuleType("fla.ops.kda")
    if flashinfer:
        monkeypatch.setattr(serving, "_flashinfer_kda_prefill_backend", lambda device: chunk)
        if levels:
            levels[1].fork_children = slots[1:].long()
            levels[1].fork_parents = slots[:1].long()
            state.recurrent_pool[0].fill_(3)
    fake.chunk_kda = Mock(side_effect=AssertionError("unexpected FLA")) if flashinfer else chunk
    monkeypatch.setitem(sys.modules, "fla.ops.kda", fake)
    def run():
        return serving.kda_prefill_serving(
            layer, x, cu, slots, init, state, pool_levels=levels, reduce_output=False,
        )

    if fail_conv:
        with pytest.raises(ValueError, match="invalid convolution state"):
            run()
        assert timeline[-2:] == ["conv", ("join", done_ev)]
        assert not consumed
        return
    result = run()
    assert result is x
    assert torch.equal(torch.cat(consumed), expected_f)
    assert torch.equal(torch.cat(logits), expected_beta)
    if pooled and flashinfer:
        assert torch.all(state.recurrent_pool[1] == 3)
    assert timeline == [
        ("record_start", main), ("fork", start_ev), "enter", "f_a", "f_b", "b_proj",
        ("record_done", aux), "leave", "conv", ("join", done_ev), "chunk",
    ] + (["conv", "chunk"] if pooled else [])
    assert recorded[0] == (x.data_ptr(), aux)
    assert len(recorded) == 3
    assert recorded[1][1] is main and recorded[2][1] is main
    assert [name for name, _ in cpu_triton] == (
        ["_kda_qkv_conv_kernel"] * (2 if pooled else 1) + ["_strided_gated_rmsnorm_kernel"]
    )


@pytest.mark.parametrize("layout", ["kv", "vk"])
@pytest.mark.parametrize("has_bounds", [True, False])
def test_full_width_segment_keeps_state_axes_and_returns_fla_storage(monkeypatch, layout, has_bounds):
    tokens = 64147
    # Meta tensors exercise the actual DP8 shape without allocating GiB on CPU.
    q = torch.empty(1, tokens, 96, 128, device="meta", dtype=torch.bfloat16)
    beta = q.new_empty(q.shape[:-1])
    bounds = torch.tensor([0, tokens], dtype=torch.int32) if has_bounds else None
    monkeypatch.setattr(beta, "contiguous", Mock(side_effect=AssertionError("beta repacked")))
    monkeypatch.setattr(serving, "_kda_long_bounds", Mock(side_effect=AssertionError("varlen cast")))
    state = torch.arange(2 * 3 * 3, dtype=torch.float32).reshape(1, 2, 3, 3)
    pool = (state if layout == "kv" else state.mT).clone()
    result = torch.empty_like(q)

    def chunk(*, initial_state, beta, cu_seqlens, **kw):
        assert cu_seqlens is None
        assert beta.is_contiguous()
        assert torch.equal(initial_state, state)
        return result, initial_state + 1

    out = serving._kda_chunk_segments(
        chunk, q, q, q, q, beta, bounds, torch.tensor([0]), pool,
        {}, serving._kda_chunk_segment_tokens(96, 128), recurrent_layout=layout,
    )
    assert out is result
    assert torch.equal(pool if layout == "kv" else pool.mT, state + 1)


def test_persistent_backend_device_cache(monkeypatch):
    backend = serving._flashinfer_kda_prefill_backend
    backend.cache_clear()
    capability = Mock(side_effect=lambda device: [(9, 0), (10, 0), (10, 3), (10, 1)][device.index])
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    available = Mock(return_value=True)
    kernel = Mock()
    monkeypatch.setitem(sys.modules, "flashinfer.kda", SimpleNamespace(recurrent_kda=kernel))
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl.availability",
                        SimpleNamespace(is_cute_dsl_available=available))
    try:
        assert backend(torch.device("cpu")) is None
        for i, expected in enumerate((None, kernel, kernel, None)):
            for _ in range(2):
                selected = backend(torch.device("cuda", i))
                assert (selected.args[0] if selected else None) is expected
        assert capability.call_count == 4 and available.call_count == 2
        backend.cache_clear()
        available.return_value = False
        assert backend(torch.device("cuda", 1)) is None
        backend.cache_clear()
        available.return_value = True
        monkeypatch.setitem(sys.modules, "flashinfer.kda", ModuleType("flashinfer.kda"))
        assert backend(torch.device("cuda", 2)) is None
    finally:
        backend.cache_clear()


@pytest.mark.parametrize("layout", ["vk", "kv"])
def test_persistent_segment_handoff(monkeypatch, layout):
    x = torch.zeros(1, 383, 1, 2, dtype=torch.bfloat16)
    cu = torch.tensor([0, 191, 383])
    slots = torch.tensor([2, 0])
    vk = torch.arange(12.).reshape(3, 1, 2, 2)
    pool = vk.clone() if layout == "vk" else vk.mT.contiguous()
    expected = [vk[2:], vk[slots] + torch.tensor([1., 0.])[:, None, None, None], vk[:1] + 1]
    calls = []

    def kernel(*, initial_state, cu_seqlens, q, **kwargs):
        torch.testing.assert_close(initial_state, expected[len(calls)], check_stride=True)
        if len(calls) == 1:
            torch.testing.assert_close(cu_seqlens, torch.tensor([0, 63, 127], dtype=torch.int32))
        else:
            assert cu_seqlens is None
        calls.append(q.size(1))
        return q + len(calls), initial_state + 1

    if layout == "vk":
        monkeypatch.setattr(torch.Tensor, "transpose", Mock(side_effect=AssertionError("VK copy")))
    args = (x, x, x, x, x[..., 0], cu, slots, pool, {"backend": "cute-dsl-persistent"}, 128)
    out = serving._kda_chunk_segments(kernel, *args, recurrent_layout=layout)
    assert calls == [128, 127, 128]
    assert all(torch.all(part == i) for i, part in enumerate(out.split(calls, 1), 1))
    vk[slots] += 2
    assert torch.equal(pool, vk if layout == "vk" else vk.mT)
    with pytest.raises(RuntimeError, match="persistent failed"):
        serving._kda_chunk_segments(Mock(side_effect=RuntimeError("persistent failed")),
                                    *args, recurrent_layout=layout)


@pytest.mark.parametrize("heads,batch", [(12, 10), (96, 2)])
def test_required_persistent_prewarm(monkeypatch, heads, batch):
    from batchgen.models.moonshotai.kimi_linear import triton_prewarm as warm

    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=148))
    layer = SimpleNamespace(num_heads=heads, q_proj=nn.Linear(4, 4, dtype=torch.bfloat16),
                            kda_prefill_serving=Mock())
    monkeypatch.setattr(serving, "_flashinfer_kda_prefill_backend", lambda device: Mock())
    monkeypatch.setattr(warm, "_scratch_kda_state", lambda template, slots: template)
    entries = warm.kda_prefill_entries(layer, object(), 1024, shapes=())
    for entry in entries:
        if entry.name.startswith("kda_prefill/"):
            assert entry.required
            entry.run()
    calls = layer.kda_prefill_serving.call_args_list
    assert [call.args[1].diff().tolist() for call in calls] == [
        [17], [1, 2], [32], [32, 32], [1024] * batch, [1023] * batch,
    ]
    assert all(call.kwargs["segment_tokens"] >= len(call.args[0]) for call in calls)
    assert all(call.args[1].dtype == torch.int32 and not call.kwargs["reduce_output"]
               for call in calls)


@pytest.mark.parametrize("heads,tokens", [(96, 3), (96, 1), (12, 1), (12, 3)])
def test_persistent_shape_contract(heads, tokens):
    x = torch.randn(1, tokens, heads, 4).bfloat16()
    beta = torch.randn(1, tokens, heads).bfloat16()
    state = torch.randn(1, heads, 4, 4)
    a, bias = torch.randn(heads), torch.randn(heads * 4)

    def kernel(q, k, v, g, beta, initial_state, A_log, dt_bias):
        h = 16 if heads == 12 else heads
        assert q.shape == k.shape == v.shape == g.shape == (1, max(tokens, 2), h, 4)
        assert beta.shape == q.shape[:-1]
        assert initial_state.shape == (1, h, 4, 4)
        assert A_log.shape == (h,) and dt_bias.shape == (h * 4,)
        if tokens == 1:
            assert not k[:, 0].count_nonzero()
            assert not torch.sigmoid(g[:, 0].float() + dt_bias.view(h, 4)).count_nonzero()
        if heads == 96:
            assert initial_state is state
            if tokens > 1:
                assert q is x
        return v, initial_state

    out, final = serving._persistent_kda(kernel, q=x, k=x, v=x, g=x, beta=beta,
                                         initial_state=state, A_log=a, dt_bias=bias)
    assert out.is_contiguous() and torch.equal(out, x)
    assert torch.equal(final, state)
