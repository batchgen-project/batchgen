# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Unit tests for KDA prefill gate overlap & strided gated RMSNorm."""

from __future__ import annotations

import pathlib
import sys
from contextlib import contextmanager
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from batchgen_kernels.attention import strided_gated_rmsnorm as sgr_mod

ROOT = pathlib.Path(__file__).resolve().parents[2]
SGR_CU = ROOT / "batchgen_kernels" / "src" / "attention" / "strided_gated_rmsnorm.cu"


def _make_kda_layer(*, fused: bool = True, f_b_bias: bool = False):
    layer = nn.Module()
    layer.num_heads, layer.head_dim = 2, 8
    layer.use_full_rank_gate, layer.gate_lower_bound = True, -5.0
    layer.A_log, layer.dt_bias = torch.zeros(2), torch.zeros(16)
    for name, width in (("q", 16), ("k", 16), ("v", 16), ("g", 16), ("b", 2), ("f_a", 8)):
        setattr(layer, name + "_proj", nn.Linear(4, width, bias=False, dtype=torch.bfloat16))
    layer.f_b_proj = nn.Linear(8, 16, bias=f_b_bias, dtype=torch.bfloat16)
    layer.o_proj = nn.Linear(16, 4, bias=False, dtype=torch.bfloat16)
    layer.o_norm = SimpleNamespace(weight=torch.ones(8), eps=1e-5)
    for name in ("q", "k", "v"):
        setattr(layer, name + "_conv1d", nn.Conv1d(16, 16, 4, groups=16, bias=False))
    if fused:
        assert serving.fuse_kda_decode_projections(layer)
    return layer


def _make_kda_state():
    return SimpleNamespace(
        recurrent_pool=torch.zeros(2, 2, 8, 8),
        recurrent_layout="kv",
        conv_q=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
        conv_k=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
        conv_v=torch.zeros(2, 16, 3, dtype=torch.bfloat16),
    )


def _install_stub_prefill_ops(monkeypatch, *, on_conv=None, on_chunk=None):
    def fake_conv(q, k, v, *args):
        if on_conv is not None:
            on_conv()
        return q.contiguous(), k.contiguous(), v.contiguous()

    def fake_chunk(**kwargs):
        if on_chunk is not None:
            on_chunk(kwargs)
        return kwargs["q"].clone(), kwargs["initial_state"]

    monkeypatch.setattr(serving, "_kda_prefill_qkv", fake_conv)
    monkeypatch.setattr(serving, "_strided_gated_rmsnorm", lambda mod, o, z, *, out: out)
    monkeypatch.setattr(serving, "_flashinfer_kda_prefill_backend", lambda device: None)
    fake_fla = ModuleType("fla.ops.kda")
    fake_fla.chunk_kda = fake_chunk
    monkeypatch.setitem(sys.modules, "fla.ops.kda", fake_fla)


# ============================================================================
#  1. KDA prefill gate overlap gating, caching, stream safety, and profiling
# ============================================================================

_requires_kda_gate_overlap = pytest.mark.skipif(
    not hasattr(serving, "_KDA_PREFILL_AUX_EVENTS"),
    reason="requires KDA prefill gate overlap wiring in serving_modules",
)


@_requires_kda_gate_overlap
@pytest.mark.parametrize("tokens", [1, 17, 255])
@torch.no_grad()
def test_kda_prefill_gate_overlap_skipped_below_threshold(monkeypatch, tokens):
    layer = _make_kda_layer(fused=True)
    state = _make_kda_state()
    _install_stub_prefill_ops(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    aux_mock = Mock(side_effect=AssertionError("aux stream must not be used for T < 256"))
    event_mock = Mock(side_effect=AssertionError("Event must not be allocated for T < 256"))
    record_mock = Mock(side_effect=AssertionError("record_stream must not run for T < 256"))
    monkeypatch.setattr(serving, "_kda_aux_stream", aux_mock)
    monkeypatch.setattr(torch.cuda, "Event", event_mock)
    monkeypatch.setattr(torch.Tensor, "record_stream", record_mock)

    x = torch.randn(tokens, 4, dtype=torch.bfloat16)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    out = serving.kda_prefill_serving(layer, x, cu, slots, None, state, reduce_output=False)
    assert out is x


@_requires_kda_gate_overlap
@torch.no_grad()
def test_kda_prefill_gate_overlap_skipped_during_cuda_graph_capture(monkeypatch):
    layer = _make_kda_layer(fused=True)
    state = _make_kda_state()
    _install_stub_prefill_ops(monkeypatch)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(
        serving, "_kda_aux_stream",
        Mock(side_effect=AssertionError("prefill gate overlap must not run during capture")),
    )
    monkeypatch.setattr(
        torch.Tensor, "record_stream",
        Mock(side_effect=AssertionError("record_stream must not run during capture")),
    )

    tokens = 256
    x = torch.randn(tokens, 4, dtype=torch.bfloat16)
    cu = torch.tensor([0, tokens], dtype=torch.int32)
    slots = torch.tensor([0], dtype=torch.int32)
    out = serving.kda_prefill_serving(layer, x, cu, slots, None, state, reduce_output=False)
    assert out is x


@_requires_kda_gate_overlap
@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("f_b_bias", [False, True])
@torch.no_grad()
def test_kda_prefill_gate_overlap_caches_events_and_records_lifetimes(
    monkeypatch, fused, f_b_bias
):
    layer = _make_kda_layer(fused=fused, f_b_bias=f_b_bias)
    state = _make_kda_state()

    main, aux = Mock(), Mock()
    created_events = []
    timeline = []

    def make_event():
        idx = len(created_events)
        ev = Mock(name=f"event_{idx}")
        ev.record.side_effect = lambda s, i=idx: timeline.append((f"record_{i}", s))
        created_events.append(ev)
        return ev

    aux.wait_event.side_effect = lambda ev: timeline.append(("aux_wait", ev))
    main.wait_event.side_effect = lambda ev: timeline.append(("main_wait", ev))

    @contextmanager
    def stream_ctx(selected):
        assert selected is aux
        timeline.append("enter_aux")
        yield
        timeline.append("leave_aux")

    recorded = []
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: recorded.append((t.data_ptr(), s)))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", make_event)
    monkeypatch.setattr(serving, "_KDA_PREFILL_AUX_EVENTS", {})
    monkeypatch.setattr(serving, "_kda_aux_stream", lambda ref: aux)

    seen_gates = []
    _install_stub_prefill_ops(
        monkeypatch,
        on_conv=lambda: timeline.append("conv"),
        on_chunk=lambda kw: (
            timeline.append("chunk"),
            seen_gates.append((kw["g"][0].clone(), kw["beta"][0].clone())),
        ),
    )

    tokens = 256
    cu = torch.tensor([0, 128, tokens], dtype=torch.int32)
    slots = torch.tensor([0, 1], dtype=torch.int32)

    # Run two forwards back-to-back to verify zero per-call Event allocation.
    for _ in range(2):
        x = torch.randn(tokens, 4, dtype=torch.bfloat16)
        ref_f = layer.f_b_proj(layer.f_a_proj(x)).view(tokens, 2, 8)
        ref_beta = layer.b_proj(x)
        x_ptr = x.data_ptr()
        recorded.clear()
        timeline.clear()

        out = serving.kda_prefill_serving(layer, x, cu, slots, None, state, reduce_output=False)
        assert out is x
        got_f, got_beta = seen_gates[-1]
        torch.testing.assert_close(got_f, ref_f)
        torch.testing.assert_close(got_beta, ref_beta)
        assert timeline == [
            ("record_0", main),
            ("aux_wait", created_events[0]),
            "enter_aux",
            ("record_1", aux),
            "leave_aux",
            "conv",
            ("main_wait", created_events[1]),
            "chunk",
        ]
        # hidden_states recorded on aux; f and beta recorded on compute stream.
        assert recorded[0] == (x_ptr, aux)
        assert len(recorded) == 3
        assert recorded[1][1] is main and recorded[2][1] is main

    assert len(created_events) == 2, "start/done events must be cached per device"


@_requires_kda_gate_overlap
@torch.no_grad()
def test_kda_prefill_gate_overlap_drains_on_aux_exception(monkeypatch):
    layer = _make_kda_layer(fused=True)
    state = _make_kda_state()
    _install_stub_prefill_ops(monkeypatch)

    main, aux = Mock(), Mock()
    start_ev, done_ev = Mock(), Mock()
    ev_iter = iter([start_ev, done_ev])
    events = []
    start_ev.record.side_effect = lambda s: events.append(("record_start", s))
    aux.wait_event.side_effect = lambda e: events.append(("aux_wait", e))
    done_ev.record.side_effect = lambda s: events.append(("record_done", s))
    main.wait_event.side_effect = lambda e: events.append(("main_wait", e))

    @contextmanager
    def stream_ctx(selected):
        yield

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", lambda: next(ev_iter))
    monkeypatch.setattr(serving, "_KDA_PREFILL_AUX_EVENTS", {})
    monkeypatch.setattr(serving, "_kda_aux_stream", lambda ref: aux)
    monkeypatch.setattr(layer.b_proj, "forward", Mock(side_effect=RuntimeError("boom in b_proj")))

    x = torch.randn(256, 4, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="boom in b_proj"):
        serving.kda_prefill_serving(
            layer, x, torch.tensor([0, 256], dtype=torch.int32),
            torch.tensor([0], dtype=torch.int32), None, state, reduce_output=False,
        )
    assert events == [
        ("record_start", main),
        ("aux_wait", start_ev),
        ("record_done", aux),
        ("main_wait", done_ev),
    ]


@_requires_kda_gate_overlap
@torch.no_grad()
def test_kda_prefill_profile_spans_intact_with_gate_overlap(monkeypatch):
    layer = _make_kda_layer(fused=True)
    state = _make_kda_state()
    _install_stub_prefill_ops(monkeypatch)

    spans = []

    class FakeProfiler:
        _prefill_profile_enabled = True

        @staticmethod
        def begin_profile_span():
            token = len(spans)
            spans.append(("begin", token))
            return token

        @staticmethod
        def end_profile_span(name, start):
            spans.append(("end", name, start))

    layer._streamed_sp8_profiler = FakeProfiler
    main, aux = Mock(), Mock()

    @contextmanager
    def stream_ctx(selected):
        yield

    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda t, s: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: main)
    monkeypatch.setattr(torch.cuda, "stream", stream_ctx)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(serving, "_KDA_PREFILL_AUX_EVENTS", {})
    monkeypatch.setattr(serving, "_kda_aux_stream", lambda ref: aux)

    x = torch.randn(256, 4, dtype=torch.bfloat16)
    serving.kda_prefill_serving(
        layer, x, torch.tensor([0, 256], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32), None, state, reduce_output=False,
    )
    ended = [entry[1] for entry in spans if entry[0] == "end"]
    assert ended == ["kda_project", "kda_conv", "kda_chunk", "kda_output"]


@_requires_kda_gate_overlap
@pytest.mark.parametrize("rows", [1, 32, 64, 128, 360])
@torch.no_grad()
def test_kda_decode_never_touches_prefill_gate_overlap(monkeypatch, rows):
    layer = _make_kda_layer(fused=True)
    monkeypatch.setattr(
        serving, "_kda_async_gate_projections",
        Mock(side_effect=AssertionError("decode must not call prefill gate overlap")),
    )
    monkeypatch.setattr(
        serving, "_kda_prefill_aux_events",
        Mock(side_effect=AssertionError("decode must not allocate prefill overlap events")),
    )
    x = torch.randn(rows, 4, dtype=torch.bfloat16)
    q, k, v, f, beta, z, mixed = serving._kda_project(
        layer, x, decode=True, return_mixed_qkv=True
    )
    assert q.shape == (rows, 16)
    assert f.shape == (rows, 2, 8)
    assert beta.shape == (rows, 2)
    assert z.shape == (rows, 2, 8)
    assert mixed.shape == (rows, 48)


@_requires_kda_gate_overlap
def test_kda_prefill_aux_events_cached_per_device(monkeypatch):
    monkeypatch.setattr(serving, "_KDA_PREFILL_AUX_EVENTS", {})
    created = []
    monkeypatch.setattr(torch.cuda, "Event", lambda: created.append(Mock()) or created[-1])

    @contextmanager
    def fake_device_ctx(dev):
        yield

    monkeypatch.setattr(torch.cuda, "device", fake_device_ctx)
    ref0 = SimpleNamespace(device=torch.device("cuda", 0))
    ref1 = SimpleNamespace(device=torch.device("cuda", 1))
    pair0 = serving._kda_prefill_aux_events(ref0)
    assert serving._kda_prefill_aux_events(ref0) is pair0
    assert len(created) == 2
    pair1 = serving._kda_prefill_aux_events(ref1)
    assert pair1 is not pair0
    assert serving._kda_prefill_aux_events(ref1) is pair1
    assert len(created) == 4


# ============================================================================
#  2. strided_gated_rmsnorm.cu micro-opt source contract & wrapper tests
# ============================================================================


def test_strided_gated_rmsnorm_cu_micro_opt_contract():
    cu_text = SGR_CU.read_text()
    # 1. rsqrtf replaces 1 / sqrtf in both kernels.
    assert "rsqrtf(" in cu_text
    assert "__fdiv_rn(1.0f, sqrtf(" not in cu_text
    assert "1.0f / sqrtf(" not in cu_text
    # 2. __frcp_rn(1.0f + expf(-...)) preserves IEEE expf (never __expf).
    assert "__frcp_rn(1.0f + expf(-" in cu_text
    assert "__fdiv_rn(1.0f, 1.0f + expf(" not in cu_text
    assert "__expf(" not in cu_text
    # 3. 128-bit streaming load helper guarded for SM80+ and NEVER L2::evict_first.
    assert "ld.global.cs.v4.u32" in cu_text
    assert "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800" in cu_text
    assert "evict_first" not in cu_text
    assert "L2::" not in cu_text
    # 4. Vectorized streaming path guards D % 8 == 0 and 16-byte alignment.
    assert "(D % 8 == 0)" in cu_text
    assert "(stride_z_t % 8 == 0)" in cu_text
    assert "is_aligned_16(zp)" in cu_text
    # 5. Balanced syntax and universal SM80+ compatibility.
    assert cu_text.count("{") == cu_text.count("}")
    assert cu_text.count("(") == cu_text.count(")")
    assert "tcgen05" not in cu_text
    assert "wgmma" not in cu_text


@pytest.mark.parametrize("weight_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("per_head", [False, True])
def test_strided_gated_rmsnorm_wrapper_validation(monkeypatch, weight_dtype, per_head):
    fake_ext = Mock()
    monkeypatch.setattr(sgr_mod, "_get_ext", lambda: fake_ext)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)

    tokens, heads, dim = 8, 96, 128
    o = torch.randn(tokens, heads, dim, dtype=torch.bfloat16)
    slab = torch.randn(tokens, 4 * heads * dim, dtype=torch.bfloat16)
    z = slab[:, 3 * heads * dim :].view(tokens, heads, dim)
    w = torch.randn((heads, dim) if per_head else (dim,), dtype=weight_dtype)

    assert sgr_mod.supports_strided_gated_rmsnorm_cuda(o, z, w, o)
    out = sgr_mod.strided_gated_rmsnorm_cuda(o, z, w, o, 1e-5)
    assert out is o
    fake_ext.strided_gated_rmsnorm_forward.assert_called_once_with(o, z, w, o, 1e-5)

    # Reject non-BF16 activations, bad z inner stride, and non-contiguous output.
    assert not sgr_mod.supports_strided_gated_rmsnorm_cuda(o.float(), z, w, o)
    assert not sgr_mod.supports_strided_gated_rmsnorm_cuda(o, z.transpose(1, 2), w, o)
    assert not sgr_mod.supports_strided_gated_rmsnorm_cuda(o, z, w, slab[:, : heads * dim].view_as(o))


def test_strided_gated_rmsnorm_rsqrt_frcp_bf16_ulp_parity():
    """Verify rsqrtf + rcp(1 + exp(-g)) matches FP64 reference within <= 1 ULP BF16."""
    gen = torch.Generator().manual_seed(2026)
    tokens, heads, dim = 64, 16, 128
    x = torch.randn(tokens, heads, dim, generator=gen, dtype=torch.bfloat16) * 3.0
    # Exercise extreme and typical gate logits.
    z = torch.randn(tokens, heads, dim, generator=gen, dtype=torch.bfloat16) * 8.0
    w = torch.randn(dim, generator=gen, dtype=torch.float32)
    eps = 1e-5

    # Reference in FP64 -> BF16
    x64, z64, w64 = x.double(), z.double(), w.double()
    inv64 = 1.0 / torch.sqrt(x64.square().mean(dim=-1, keepdim=True) + eps)
    sig64 = 1.0 / (1.0 + torch.exp(-z64))
    ref_bf16 = ((x64 * inv64) * w64 * sig64).to(torch.bfloat16)

    # Kernel formula in FP32 (rsqrt + reciprocal of (1 + exp(-g))) -> BF16
    x32, z32, w32 = x.float(), z.float(), w.float()
    inv32 = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + eps)
    sig32 = torch.reciprocal(1.0 + torch.exp(-z32))
    got_bf16 = ((x32 * inv32) * w32 * sig32).to(torch.bfloat16)

    # Measure BF16 ULP distance using int16 sign-magnitude ordering.
    def bf16_ordered_bits(t: torch.Tensor) -> torch.Tensor:
        bits = t.view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, (0x8000 - (bits & 0xFFFF)), bits + 0x8000)

    ulp_diff = (bf16_ordered_bits(got_bf16) - bf16_ordered_bits(ref_bf16)).abs()
    assert int(ulp_diff.max().item()) <= 1
