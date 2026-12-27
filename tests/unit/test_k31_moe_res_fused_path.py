"""Unit tests for Kimi-K3.1 MoE residual and collective overlap paths:
- Separate contiguous q AllGather + compact meta_wire unpack (zero copy on q)
- Dual high-priority streams (ag_stream, rs_stream) + persistent slot ring + out= reuse + release()
- Hoisted _make_shard_shuffled() caching on StreamedSP8LayerBuffer
- 131K DP8 MoE stripe sizing (planner + PSM + _overlap_fused)
- profiler_active=True keeping fused attn_res_rmsnorm_cuda active with single span
- pending_add=ffn_out threading across prefill layers, block boundaries, and final layer
"""

from __future__ import annotations

import gc
import sys
import types
import weakref
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.config.config import EngineConfig
from batchgen.hardware.machine_family import DeviceFacts, MachineFamily
from batchgen.models.moonshotai.kimi_linear import block_residual as br_mod
from batchgen.models.moonshotai.kimi_linear.block_residual import (
    BlockResidualBuffer,
    BlockResidualCarrier,
    apply_attn_res,
    apply_attn_res_rmsnorm,
    apply_attn_res_rmsnorm_add,
    apply_attn_res_rmsnorm_gathered_add,
    decoder_layer_forward_block_residual,
    num_block_residual_columns,
)
from batchgen.models.moonshotai.kimi_linear.layer_body import (
    KimiLayerBodyOps,
    run_kimi_block_residual_layer_body,
)
from batchgen.models.moonshotai.kimi_linear.planner import (
    KimiLinearPlanner,
    dp8_moe_overlap_ring_bytes,
    kimi_prefix_pool_workspace_bytes,
)
from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8
from batchgen.models.moonshotai.kimi_linear.k3.streamed_sp8_mxfp4 import (
    StreamedSP8LayerBuffer,
    StreamedSP8MXFP4MoELayer,
)


# --------------------------------------------------------------------------- #
#  1. Separate contiguous q + compact meta_wire unpack (zero-copy q)          #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tp", [1, 2, 8])
@pytest.mark.parametrize("latent,k", [(32, 2), (3584, 16)])
@pytest.mark.parametrize("valid,count", [(0, 4), (3, 4), (4, 4)])
def test_separate_q_and_meta_wire_bit_exact_and_zero_copy_q(
    monkeypatch, tp, latent, k, valid, count
):
    gen = torch.Generator().manual_seed(1234 + tp * 100 + valid * 10 + k)
    x = torch.randn((valid, 16), dtype=torch.bfloat16, generator=gen)
    down = torch.nn.Linear(16, latent, bias=False, dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=torch.randn((32, 16), dtype=torch.float32, generator=gen),
        e_score_correction_bias=torch.randn((32,), dtype=torch.float32, generator=gen),
        moe_router_activation_func="sigmoid",
        moe_renormalize=True,
        num_expert_group=1,
        topk_group=1,
        top_k=k,
        routed_scaling_factor=2.5,
    )

    ref_q = torch.randint(0, 120, (valid, latent), dtype=torch.uint8, generator=gen).view(
        torch.float8_e4m3fn
    )
    ref_sf = torch.randint(1, 200, (valid, latent // 32), dtype=torch.uint8, generator=gen)
    ref_ids = torch.randint(0, 896, (valid, k), dtype=torch.int32, generator=gen)
    ref_w = torch.randn((valid, k), dtype=torch.float32, generator=gen)

    def fake_route(logits, bias, **kw):
        assert kw["latent_q_out"].is_contiguous()
        assert kw["latent_sf_out"].is_contiguous()
        assert kw["topk_indices"].is_contiguous()
        assert kw["topk_weights"].is_contiguous()
        kw["latent_q_out"].copy_(ref_q)
        kw["latent_sf_out"].copy_(ref_sf)
        kw["topk_indices"].copy_(ref_ids)
        kw["topk_weights"].copy_(ref_w)

    monkeypatch.setattr(sp8, "gate_sigmoid_topk_mxfp8_bf16_cuda", fake_route)

    buf = StreamedSP8LayerBuffer(
        core_engine=Mock(),
        device="cpu",
        tp_group=None,
        tp_rank=0,
        tp_size=8,
        num_experts=896,
        intermediate_size=64,
        latent_size=latent,
        acquire_batch_size=112,
        expert_weight_layout="shuffled",
        moe_top_k=k,
        moe_tune_max_tokens=1024,
    )
    layer = StreamedSP8MXFP4MoELayer(
        layer_idx=1,
        buffer=buf,
        down_proj=down,
        norm=None,
        up_proj=torch.nn.Linear(latent, 16, bias=False, dtype=torch.bfloat16),
    )
    front_weight = layer._get_front_weight(gate)
    q_wire, meta_wire = layer._pack_routes(x, gate, count, latent, front_weight)

    assert q_wire.shape == (count, latent) and q_wire.dtype == torch.uint8
    assert meta_wire.shape == (count, 8 * k + latent // 32) and meta_wire.dtype == torch.uint8

    # Simulate rank-major all_gather across `tp` ranks with distinct payloads per rank.
    q_per_rank = [((q_wire.int() + r) % 120).to(torch.uint8) for r in range(tp)]
    meta_per_rank = [meta_wire.clone() for _ in range(tp)]
    q_gathered = torch.cat(q_per_rank, dim=0)
    meta_gathered = torch.cat(meta_per_rank, dim=0)

    q, sf, ids, weights = StreamedSP8MXFP4MoELayer._wire_views(
        q_gathered, meta_gathered, count, latent, k
    )

    # Zero-copy guarantee on q: exact same storage pointer, already contiguous.
    assert q.is_contiguous()
    assert q.data_ptr() == q_gathered.data_ptr()
    assert q.dtype == torch.float8_e4m3fn
    assert q.shape == (tp * count, latent)

    assert all(t.is_contiguous() for t in (sf, ids, weights))
    assert sf.shape == (tp * count, latent // 32) and sf.dtype == torch.uint8
    assert ids.shape == (tp * count, k) and ids.dtype == torch.int32
    assert weights.shape == (tp * count, k) and weights.dtype == torch.float32

    for r in range(tp):
        lo, hi = r * count, (r + 1) * count
        assert torch.equal(q[lo:hi].view(torch.uint8), q_per_rank[r])
        if valid:
            assert torch.equal(sf[lo : lo + valid], ref_sf)
            assert torch.equal(ids[lo : lo + valid], ref_ids)
            assert torch.equal(weights[lo : lo + valid], ref_w)
        if valid < count:
            assert torch.equal(sf[lo + valid : hi], torch.zeros((count - valid, latent // 32), dtype=torch.uint8))
            assert torch.equal(ids[lo + valid : hi], torch.full((count - valid, k), -1, dtype=torch.int32))
            assert torch.equal(weights[lo + valid : hi], torch.zeros((count - valid, k), dtype=torch.float32))
    buf.close()


def test_front_weight_prefers_prefused_and_reuses_buffer_scratch():
    buf = StreamedSP8LayerBuffer(
        core_engine=Mock(),
        device="cpu",
        tp_group=None,
        tp_rank=0,
        tp_size=8,
        num_experts=896,
        intermediate_size=64,
        latent_size=32,
        acquire_batch_size=112,
        expert_weight_layout="shuffled",
        moe_top_k=16,
        moe_tune_max_tokens=1024,
    )
    down1 = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    down2 = torch.nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    gate1 = SimpleNamespace(weight=torch.randn(8, 16, dtype=torch.float32))
    gate2 = SimpleNamespace(weight=torch.randn(8, 16, dtype=torch.float32))

    layer1 = StreamedSP8MXFP4MoELayer(
        layer_idx=1, buffer=buf, down_proj=down1, norm=None, up_proj=None
    )
    layer2 = StreamedSP8MXFP4MoELayer(
        layer_idx=2, buffer=buf, down_proj=down2, norm=None, up_proj=None
    )

    fw1 = layer1._get_front_weight(gate1)
    ptr1 = fw1.data_ptr()
    expected1 = torch.cat((gate1.weight.to(torch.bfloat16), down1.weight))
    assert torch.equal(fw1, expected1)

    # Layer 2 reuses the exact same buffer scratch in-place without reallocation.
    fw2 = layer2._get_front_weight(gate2)
    assert fw2.data_ptr() == ptr1
    expected2 = torch.cat((gate2.weight.to(torch.bfloat16), down2.weight))
    assert torch.equal(fw2, expected2)

    # Pre-fused front_weight attribute is returned directly with zero copy.
    prefused = torch.randn((40, 16), dtype=torch.bfloat16)
    down1.front_weight = prefused
    assert layer1._get_front_weight(gate1) is prefused

    scratch_ref = weakref.ref(buf._front_weight_scratch)
    del fw1, fw2
    buf.release()
    gc.collect()
    assert buf._front_weight_scratch is None
    assert scratch_ref() is None


# --------------------------------------------------------------------------- #
#  2. Dual high-priority streams, persistent slot ring, out= reuse, release   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_stripes", [1, 2, 4, 8])
@torch.inference_mode()
def test_dual_streams_persistent_ring_event_order_and_zero_byte_release(
    monkeypatch, n_stripes
):
    stream_creations = []
    trace = []
    active = ["compute"]

    class FakeStream:
        def __init__(self, name, device, priority=0):
            self.name = name
            self.device = device
            self.priority = priority
            self.synced = 0

        def record_event(self):
            assert active[0] == self.name
            ev = (self.name, len(trace))
            trace.append(("record", self.name, ev))
            return ev

        def wait_event(self, ev):
            assert active[0] == self.name
            trace.append(("wait", self.name, ev))

        def wait_stream(self, other):
            trace.append(("wait_stream", self.name, other.name))

        def synchronize(self):
            self.synced += 1

    @contextmanager
    def use_stream(s):
        prev = active[0]
        active[0] = s.name
        try:
            yield
        finally:
            active[0] = prev

    compute = FakeStream("compute", torch.device("cpu"))
    names = iter(["ag", "rs", "ag2", "rs2"])

    def make_stream(device=None, priority=0):
        s = FakeStream(next(names), device, priority=priority)
        stream_creations.append((device, priority, s))
        return s

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: compute)
    monkeypatch.setattr(torch.cuda, "Stream", make_stream)
    monkeypatch.setattr(torch.cuda, "stream", use_stream)
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    tp = 2
    latent = 32
    k = 2
    stripe_local = 4
    ntp = n_stripes * stripe_local - (1 if n_stripes > 1 else 0)
    valid = max(0, ntp - 1) if n_stripes > 1 else ntp

    ag_streams_seen = []
    rs_streams_seen = []
    out_ptrs = []
    q_buf_ptrs = []
    rs_in_ptrs = []

    def fake_route(logits, bias, **kw):
        rows = logits.size(0)
        kw["latent_q_out"].copy_(
            torch.ones((rows, latent), dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        )
        kw["latent_sf_out"].fill_(127)
        kw["topk_indices"].fill_(0)
        kw["topk_weights"].fill_(0.5)

    def fake_gather(dst, src, group=None):
        ag_streams_seen.append(active[0])
        if src.size(1) == latent:
            q_buf_ptrs.append(dst.data_ptr())
        trace.append(("ag", active[0], dst.size(0)))
        dst.copy_(src.repeat(tp, 1))

    def fake_scatter(dst, src, op=None, group=None):
        rs_streams_seen.append(active[0])
        rs_in_ptrs.append(src.data_ptr())
        assert src.dtype == dst.dtype == torch.float32
        trace.append(("rs", active[0], dst.size(0)))
        dst.copy_(src[: dst.size(0)] * tp)

    def fake_run_prequant(q, sf, ids, weights, *, out=None):
        assert active[0] == "compute"
        assert out is not None and out.dtype == torch.bfloat16 and out.is_contiguous()
        out_ptrs.append(out.data_ptr())
        trace.append(("gemm", active[0], q.size(0)))
        # Mask padded rows (ids < 0) to 0, real rows to 1.0 * 2.0 = 2.0.
        mask = (ids[:, :1] >= 0).to(torch.bfloat16)
        out.copy_(q.to(torch.bfloat16) * 2.0 * mask)
        return out

    monkeypatch.setattr(sp8, "gate_sigmoid_topk_mxfp8_bf16_cuda", fake_route)
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())
    monkeypatch.setattr(sp8.dist, "all_gather_into_tensor", fake_gather)
    monkeypatch.setattr(sp8.dist, "reduce_scatter_tensor", fake_scatter)

    buf = StreamedSP8LayerBuffer(
        core_engine=Mock(),
        device="cpu",
        tp_group=object(),
        tp_rank=0,
        tp_size=tp,
        num_experts=16,
        intermediate_size=64,
        latent_size=latent,
        acquire_batch_size=8,
        expert_weight_layout="shuffled",
        moe_top_k=k,
        moe_tune_max_tokens=1024,
    )
    shard = SimpleNamespace(
        K_latent=latent,
        run_fused=Mock(side_effect=AssertionError),
        run_fused_prequantized=fake_run_prequant,
    )
    monkeypatch.setattr(buf, "load", lambda layer_idx: shard)
    monkeypatch.setattr(buf, "begin_prefetch_next", lambda layer_idx: None)
    monkeypatch.setattr(buf, "allow_full_overwrite", lambda: trace.append(("overwrite",)))

    down = torch.nn.Linear(8, latent, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(latent, 8, bias=False, dtype=torch.bfloat16)
    gate = SimpleNamespace(
        weight=torch.ones((8, 8), dtype=torch.float32),
        e_score_correction_bias=torch.zeros(8, dtype=torch.float32),
        moe_router_activation_func="sigmoid",
        moe_renormalize=True,
        num_expert_group=1,
        topk_group=1,
        top_k=k,
        routed_scaling_factor=1.0,
    )

    threshold = ntp * tp + 1 if n_stripes == 1 else 1
    layer1 = StreamedSP8MXFP4MoELayer(
        layer_idx=1,
        buffer=buf,
        down_proj=down,
        norm=None,
        up_proj=up,
        chunk_rows=stripe_local * tp,
        collective_stripe_threshold_rows=threshold,
    )
    layer2 = StreamedSP8MXFP4MoELayer(
        layer_idx=2,
        buffer=buf,
        down_proj=down,
        norm=None,
        up_proj=up,
        chunk_rows=stripe_local * tp,
        collective_stripe_threshold_rows=threshold,
    )

    x = torch.randn((valid, 8), dtype=torch.bfloat16)
    out1 = layer1.forward(x, gate, valid, local_rows_pad=ntp)
    expected = up(torch.full((valid, latent), 2.0 * tp, dtype=torch.bfloat16))
    torch.testing.assert_close(out1, expected)

    # Verify exact stripe count, high-priority dual streams, and isolation.
    assert len(out_ptrs) == n_stripes
    assert len(stream_creations) == 2
    assert all(prio == -1 for _, prio, _ in stream_creations)
    assert buf.moe_ag_stream is not buf.moe_rs_stream
    assert set(ag_streams_seen) == {"ag"}
    assert set(rs_streams_seen) == {"rs"}
    # ag_stream must NEVER wait on rs_stream or gemm_done (only compute prep_done).
    for entry in trace:
        if entry[0] == "wait" and entry[1] == "ag":
            assert entry[2][0] == "compute"
    # Verify 2-slot out= buffer reuse and 3-slot gather buffer reuse.
    assert len(set(out_ptrs)) == min(n_stripes, 2)
    assert len(set(rs_in_ptrs)) == min(n_stripes, 2)
    assert len(set(q_buf_ptrs)) == min(n_stripes, 3)

    # Layer 2 reuses the exact same persistent slot tensors with zero reallocation.
    layer1_q_ptrs = set(q_buf_ptrs)
    layer1_out_ptrs = set(out_ptrs)
    q_buf_ptrs.clear()
    out_ptrs.clear()
    out2 = layer2.forward(x, gate, valid, local_rows_pad=ntp)
    torch.testing.assert_close(out2, expected)
    assert set(q_buf_ptrs) == layer1_q_ptrs
    assert set(out_ptrs) == layer1_out_ptrs

    # Track weakrefs to persistent ring buffers and confirm release() frees 100% (0 B).
    gather_slots, combine_slots = buf._overlap_slots
    tracked = [
        weakref.ref(gather_slots[0][0][0]),
        weakref.ref(gather_slots[0][1]),
        weakref.ref(combine_slots[0][0]),
        weakref.ref(combine_slots[0][1]),
        weakref.ref(buf._front_weight_scratch),
    ]
    del gather_slots, combine_slots
    ag_stream_ref, rs_stream_ref = buf.moe_ag_stream, buf.moe_rs_stream
    buf.release()
    gc.collect()
    assert ag_stream_ref.synced == 1 and rs_stream_ref.synced == 1
    assert buf._overlap_slots is None
    assert buf._front_weight_scratch is None
    assert buf.local is None and buf.compute is None
    assert all(ref() is None for ref in tracked)


# --------------------------------------------------------------------------- #
#  3. Hoisted _make_shard_shuffled() built once per compute allocation        #
# --------------------------------------------------------------------------- #
def test_make_shard_shuffled_hoisted_once_and_invalidated_on_release(monkeypatch):
    build_calls = []

    class FakeMoEWeightPack:
        def prepare_for(self, backend, view):
            self.backend = backend
            self.view = view

    class FakeShard:
        def __init__(self, E, N, K, layer, quant, wpack, view, arena=None):
            build_calls.append((E, N, K))
            self.released = False

        def release(self):
            self.released = True

    fake_flashinfer_api = types.ModuleType("flashinfer.fused_moe.api")
    fake_flashinfer_api.MoEWeightPack = FakeMoEWeightPack
    fake_flashinfer_prepare = types.ModuleType("flashinfer.fused_moe.prepare")
    fake_flashinfer_prepare._normalize_activation = lambda act: act
    fake_flashinfer_prepare._activation_param_view = lambda act, E, dev: {}
    fake_flashinfer_fm = types.ModuleType("flashinfer.fused_moe")
    fake_flashinfer_fm.api = fake_flashinfer_api
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.fused_moe = fake_flashinfer_fm

    fake_mod = types.ModuleType("batchgen.ops.moe.fused_moe_mxfp4_flashinfer")
    fake_mod.FlashinferTrtllmLayerShard = FakeShard
    fake_mod._moe_config = lambda *a, **kw: SimpleNamespace(activation="situ", quant="mxfp4")
    fake_mod._get_moe_layer = lambda cfg, dev: object()

    for name, mod in (
        ("flashinfer", fake_flashinfer),
        ("flashinfer.fused_moe", fake_flashinfer_fm),
        ("flashinfer.fused_moe.api", fake_flashinfer_api),
        ("flashinfer.fused_moe.prepare", fake_flashinfer_prepare),
        ("batchgen.ops.moe.fused_moe_mxfp4_flashinfer", fake_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    buf = StreamedSP8LayerBuffer(
        core_engine=Mock(),
        device="cpu",
        tp_group=None,
        tp_rank=0,
        tp_size=8,
        num_experts=16,
        intermediate_size=64,
        latent_size=64,
        acquire_batch_size=8,
        expert_weight_layout="shuffled",
        moe_top_k=16,
        moe_tune_max_tokens=1024,
    )
    buf._allocate()

    s1 = buf._make_shard_shuffled()
    s2 = buf._make_shard_shuffled()
    s3 = buf._make_shard_shuffled()
    assert s1 is s2 is s3
    assert len(build_calls) == 1

    buf.release()
    assert s1.released is True
    assert buf._cached_shuffled_shard is None

    buf._allocate()
    s4 = buf._make_shard_shuffled()
    assert s4 is not s1
    assert len(build_calls) == 2


# --------------------------------------------------------------------------- #
#  4. 131K stripe width in planner, PSM, and _overlap_fused                   #
# --------------------------------------------------------------------------- #
def test_dp8_131k_stripe_sizing_when_headroom_fits_and_fallback_when_tight():
    GIB = 1 << 30
    b300 = DeviceFacts((10, 3), 148, int(267.68 * GIB), "x86_64")

    def plan(*, cp=False, kv_dtype="bfloat16", transport=None, frac=None, ctx=None, slots=None):
        cfg = EngineConfig()
        cfg.Basic_Config.kv_dtype = kv_dtype
        cfg.Basic_Config.decode_attention_cp = cp
        cfg.Basic_Config.decode_comm_backend = transport
        cfg.Basic_Config.set_max_prompt_length(8192)
        cfg.Basic_Config.max_decoding_length = 128
        cfg.Basic_Config.world_size = 8
        planner = KimiLinearPlanner(
            is_k3=True,
            attention_group_size=8,
            device_facts=b300,
            prefill_attention_group_size=1,
            gpu_memory_frac=frac,
            planned_row_context=ctx,
            num_kda_slots=slots,
        )
        return planner.generate_config(cfg, "kimi_k31")

    # Default B300 W8 DP8 (users=336) and DCP ctx=32768 (users=480) have headroom -> 131,072.
    cfg_bf16 = plan()
    assert cfg_bf16.Module_Batching_Config.k3_prefill_grouped_chunk_rows == 131_072
    expected_ws_131k = kimi_prefix_pool_workspace_bytes(
        machine_family=MachineFamily.B300,
        attention_group_size=8,
        is_k3=True,
        world_size=8,
        prefill_attention_group_size=1,
        grouped_chunk_rows=131_072,
    )
    assert cfg_bf16.Module_Batching_Config.prefill_prefix_pool_workspace_bytes == expected_ws_131k
    assert dp8_moe_overlap_ring_bytes(131_072) == 3 * 131_072 * 3584 * 4

    cfg_dcp_32k = plan(
        cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm", frac=0.955, ctx=32768
    )
    assert cfg_dcp_32k.Module_Batching_Config.k3_prefill_grouped_chunk_rows == 131_072

    # Tight DCP ctx=4096 (users=768, 0.22 GiB slack) preserves all 768 decode slots at 65,536.
    cfg_dcp_tight = plan(
        cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm", frac=0.955, ctx=4096
    )
    assert cfg_dcp_tight.Module_Batching_Config.MoE_decoding_micro_batch_size == 768
    assert cfg_dcp_tight.Module_Batching_Config.k3_prefill_grouped_chunk_rows == 65_536

    # Gate D stripe geometry check: ntp=64128, tp=8, chunk_rows=131072 -> stripe_local=16384, n_stripes=4.
    tp = 8
    ntp = 64_128
    chunk_rows = 131_072
    stripe_local = min((ntp + 1) // 2, chunk_rows // tp)
    n_stripes = (ntp + stripe_local - 1) // stripe_local
    assert stripe_local == 16_384
    assert n_stripes == 4


# --------------------------------------------------------------------------- #
#  5. profiler_active keeps fused attn_res_rmsnorm_cuda + pending_add parity  #
# --------------------------------------------------------------------------- #
def test_profiler_active_still_uses_fused_attn_res_rmsnorm_cuda_with_single_span(
    monkeypatch,
):
    cuda_calls = []
    spans = []

    class FakeProfiler:
        _prefill_profile_enabled = True

        @staticmethod
        def begin_profile_span():
            token = ("begin", len(spans))
            spans.append(token)
            return token

        @staticmethod
        def end_profile_span(name, start):
            spans.append(("end", name, start))

    class FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    def as_fake_cuda(t):
        return t.as_subclass(FakeCudaTensor)

    def fake_cuda_kernel(
        prefix_sum,
        block_residual,
        cw,
        ln_weight,
        res_eps,
        ln_eps,
        *,
        add_mode=0,
        add_src=None,
        add_src2=None,
        idx=None,
        valid=None,
        prefix_out=None,
        write_prefix_out=False,
    ):
        cuda_calls.append(add_mode)
        if write_prefix_out and prefix_out is not None and add_src is not None:
            if add_mode == 2:
                gathered = add_src.index_select(0, idx) * (valid != 0).to(prefix_sum.dtype).unsqueeze(-1)
                prefix_out.copy_(prefix_sum + gathered)
            else:
                prefix_out.copy_(prefix_sum + add_src)
        return torch.zeros_like(prefix_sum)

    fake_ar_mod = types.ModuleType("batchgen_kernels.attention.attn_res_rmsnorm")
    fake_ar_mod.supports_attn_res_rmsnorm_cuda = lambda *a, **kw: True
    fake_ar_mod.attn_res_rmsnorm_cuda = fake_cuda_kernel
    monkeypatch.setitem(
        sys.modules, "batchgen_kernels.attention.attn_res_rmsnorm", fake_ar_mod
    )

    H = 16
    T = 4
    prefix = as_fake_cuda(torch.randn(T, H, dtype=torch.bfloat16))
    add_src = as_fake_cuda(torch.randn(T, H, dtype=torch.bfloat16))
    bank = as_fake_cuda(torch.randn(T, 2, H, dtype=torch.bfloat16))
    proj = torch.nn.Linear(H, 1, bias=False, dtype=torch.bfloat16)
    res_norm = SimpleNamespace(
        weight=torch.ones(H, dtype=torch.bfloat16),
        variance_epsilon=1e-6,
        _streamed_sp8_profiler=FakeProfiler,
        _streamed_sp8_profile_name="self_depth_mix",
    )
    ln_mod = SimpleNamespace(
        weight=as_fake_cuda(torch.ones(H, dtype=torch.bfloat16)),
        variance_epsilon=1e-6,
    )

    with torch.inference_mode():
        out0 = apply_attn_res_rmsnorm(prefix, bank, proj, res_norm, ln_mod)
        assert out0.shape == (T, H)
        out1, p1 = apply_attn_res_rmsnorm_add(
            prefix, add_src, bank, proj, res_norm, ln_mod, in_place=False
        )
        assert out1.shape == (T, H) and p1 is not None

        idx = as_fake_cuda(torch.arange(T, dtype=torch.int64))
        valid = as_fake_cuda(torch.ones(T, dtype=torch.int32))
        out2, p2 = apply_attn_res_rmsnorm_gathered_add(
            prefix, add_src, idx, valid, bank, proj, res_norm, ln_mod
        )
        assert out2.shape == (T, H) and p2 is not None

    assert cuda_calls == [0, 1, 2]
    end_events = [s for s in spans if s[0] == "end"]
    assert len(end_events) == 3
    assert all(ev[1] == "self_depth_mix" for ev in end_events)


class _RMSNorm:
    def __init__(self, hidden, seed, dtype):
        gen = torch.Generator().manual_seed(seed)
        self.weight = (torch.randn(hidden, generator=gen) * 0.05 + 1.0).to(dtype)
        self.variance_epsilon = 1e-6

    def __call__(self, x):
        x32 = x.float()
        y = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        return (y * self.weight.float()).to(x.dtype)


def _make_synthetic_stack(num_layers, block_size, hidden, dtype):
    gen = torch.Generator().manual_seed(42 + num_layers * 10 + block_size)
    layers = []
    for i in range(num_layers):
        sa_proj = torch.nn.Linear(hidden, 1, bias=False)
        mlp_proj = torch.nn.Linear(hidden, 1, bias=False)
        with torch.no_grad():
            sa_proj.weight.copy_(torch.randn(1, hidden, generator=gen))
            mlp_proj.weight.copy_(torch.randn(1, hidden, generator=gen))
        sa_proj = sa_proj.to(dtype)
        mlp_proj = mlp_proj.to(dtype)
        scale = hidden ** -0.5
        w_attn = (torch.randn(hidden, hidden, generator=gen) * scale).to(dtype)
        w_ffn = (torch.randn(hidden, hidden, generator=gen) * scale).to(dtype)

        layer = SimpleNamespace(
            layer_idx=i,
            attn_res_block_size=block_size,
            input_layernorm=_RMSNorm(hidden, 100 + i, dtype),
            post_attention_layernorm=_RMSNorm(hidden, 200 + i, dtype),
            self_attention_res_norm=_RMSNorm(hidden, 300 + i, dtype),
            self_attention_res_proj=sa_proj,
            mlp_res_norm=_RMSNorm(hidden, 400 + i, dtype),
            mlp_res_proj=mlp_proj,
            _w_attn=w_attn,
            _w_ffn=w_ffn,
        )

        def _forward_attn_residual(
            self, hidden_states, attention_mask, position_ids, past_key_values,
            cu_seqlens, block_residual, **kwargs
        ):
            def _append(flat_prefix, active):
                return BlockResidualBuffer.append(active, flat_prefix)

            def _record_prefill_finite(stage, tensor):
                pass

            out = run_kimi_block_residual_layer_body(
                layer=self,
                ops=KimiLayerBodyOps(
                    attn=lambda h: (h @ self._w_attn, {}),
                    ffn=lambda h: h @ self._w_ffn,
                    append_boundary=_append,
                    residual_add_in_place=True,
                    record_finite=_record_prefill_finite,
                ),
                hidden_states=hidden_states,
                block_residual=block_residual,
            )
            return out["hidden"], out["block_residual"]

        layer._forward_attn_residual = types.MethodType(_forward_attn_residual, layer)
        layer.forward = types.MethodType(decoder_layer_forward_block_residual, layer)
        layers.append(layer)

    out_proj = torch.nn.Linear(hidden, 1, bias=False)
    with torch.no_grad():
        out_proj.weight.copy_(torch.randn(1, hidden, generator=gen))
    out_proj = out_proj.to(dtype)
    out_norm = _RMSNorm(hidden, 900, dtype)
    final_norm = _RMSNorm(hidden, 901, dtype)
    return layers, out_proj, out_norm, final_norm


@pytest.mark.parametrize("num_layers,block_size", [(25, 3), (13, 4), (4, 1), (1, 1)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_pending_add_threading_bit_exact_across_layers_and_boundaries(
    num_layers, block_size, dtype
):
    T, H = 19, 32
    gen = torch.Generator().manual_seed(999)
    x = (torch.randn(1, T, H, generator=gen) * 0.5).to(dtype)
    layers, out_proj, out_norm, final_norm = _make_synthetic_stack(
        num_layers, block_size, H, dtype
    )

    # 1. Reference unfused pass (prefix_sum.add_(ffn_out) on every layer, no deferral).
    BlockResidualCarrier.reset()
    ref_bank = torch.zeros(T, 0, H, dtype=dtype)
    ref_h = x.clone()
    for layer in layers:
        out = run_kimi_block_residual_layer_body(
            layer=layer,
            ops=KimiLayerBodyOps(
                attn=lambda h, w=layer._w_attn: (h @ w, {}),
                ffn=lambda h, w=layer._w_ffn: h @ w,
                append_boundary=lambda col, active: torch.cat([active, col.unsqueeze(1)], dim=1),
                residual_add_in_place=True,
            ),
            hidden_states=ref_h,
            block_residual=ref_bank,
        )
        ref_h, ref_bank = out["hidden"], out["block_residual"]
    ref_mixed = apply_attn_res(ref_h.reshape(-1, H), ref_bank, out_proj, out_norm)
    ref_final = final_norm(ref_mixed)

    # 2. Explicit ops.defer_ffn_add + ops.pending_add threading pass.
    BlockResidualBuffer.reset()
    exp_bank = BlockResidualBuffer.seed(
        T, H, num_block_residual_columns(num_layers, block_size), dtype=dtype, device="cpu"
    )
    exp_h = x.clone()
    pending = None
    for i, layer in enumerate(layers):
        defer = i < num_layers - 1
        out = run_kimi_block_residual_layer_body(
            layer=layer,
            ops=KimiLayerBodyOps(
                attn=lambda h, w=layer._w_attn: (h @ w, {}),
                ffn=lambda h, w=layer._w_ffn: h @ w,
                append_boundary=lambda col, active: BlockResidualBuffer.append(active, col),
                residual_add_in_place=True,
                pending_add=pending,
                defer_ffn_add=defer,
            ),
            hidden_states=exp_h,
            block_residual=exp_bank,
        )
        exp_h, exp_bank = out["hidden"], out["block_residual"]
        pending = out.get("pending_add")
        assert (pending is not None) == defer
    assert pending is None
    exp_mixed = apply_attn_res(exp_h.reshape(-1, H), exp_bank, out_proj, out_norm)
    exp_final = final_norm(exp_mixed)
    BlockResidualBuffer.reset()

    assert torch.equal(exp_bank, ref_bank)
    assert torch.equal(exp_h, ref_h)
    assert torch.equal(exp_mixed, ref_mixed)
    assert torch.equal(exp_final, ref_final)

    # 3. Serving decoder_layer_forward_block_residual pass with automatic
    #    BlockResidualBuffer pending_add threading + fused boundary writes.
    BlockResidualCarrier.configure(num_layers, block_size)
    srv_bank = BlockResidualBuffer.seed(
        T, H, num_block_residual_columns(num_layers, block_size), dtype=dtype, device="cpu"
    )
    srv_h = x.clone()
    for i, layer in enumerate(layers):
        srv_h, srv_bank = layer.forward(srv_h, block_residual=srv_bank)
        if i < num_layers - 1:
            assert BlockResidualBuffer._pending_add is not None
            assert BlockResidualBuffer._pending_layer == i
        else:
            assert BlockResidualBuffer._pending_add is None
    srv_mixed = apply_attn_res(srv_h.reshape(-1, H), srv_bank, out_proj, out_norm)
    srv_final = final_norm(srv_mixed)
    BlockResidualCarrier.reset()

    assert torch.equal(srv_bank, ref_bank)
    assert torch.equal(srv_h, ref_h)
    assert torch.equal(srv_mixed, ref_mixed)
    assert torch.equal(srv_final, ref_final)


def test_pending_add_out_of_order_fails_fast():
    BlockResidualBuffer.reset()
    BlockResidualBuffer.stash_pending_add(3, torch.zeros(2, 4))
    with pytest.raises(RuntimeError, match="out of order"):
        BlockResidualBuffer.take_pending_add(6)
    assert BlockResidualBuffer._pending_add is None


def test_record_prefill_finite_inactive_allows_fused_apply_attn_res_rmsnorm(monkeypatch):
    rmsnorm_calls = []
    orig_rmsnorm = br_mod.apply_attn_res_rmsnorm
    orig_rmsnorm_add = br_mod.apply_attn_res_rmsnorm_add

    def spy_rmsnorm(*a, **kw):
        rmsnorm_calls.append("rmsnorm")
        return orig_rmsnorm(*a, **kw)

    def spy_rmsnorm_add(*a, **kw):
        rmsnorm_calls.append("rmsnorm_add")
        return orig_rmsnorm_add(*a, **kw)

    from batchgen.models.moonshotai.kimi_linear import layer_body as lb_mod

    monkeypatch.setattr(lb_mod, "apply_attn_res_rmsnorm", spy_rmsnorm)
    monkeypatch.setattr(lb_mod, "apply_attn_res_rmsnorm_add", spy_rmsnorm_add)

    layers, _, _, _ = _make_synthetic_stack(2, 12, 16, torch.bfloat16)
    # Attach inactive profiler (prefill_finite_check_enabled() == False).
    inactive_profiler = SimpleNamespace(
        _prefill_profile_enabled=False,
        prefill_finite_check_enabled=lambda: False,
    )
    for layer in layers:
        layer.mlp_res_norm._streamed_sp8_profiler = inactive_profiler

    BlockResidualBuffer.reset()
    bank = BlockResidualBuffer.seed(4, 16, 1, dtype=torch.bfloat16, device="cpu")
    x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
    h, bank = layers[0]._forward_attn_residual(x, None, None, None, None, bank)
    h, bank = layers[1]._forward_attn_residual(h, None, None, None, None, bank)
    BlockResidualBuffer.reset()

    # Layer 0 post-attn (prefix_sum was None -> apply_attn_res_rmsnorm),
    # Layer 1 pre-attn (has_bank -> apply_attn_res_rmsnorm) and post-attn (apply_attn_res_rmsnorm_add).
    assert rmsnorm_calls == ["rmsnorm", "rmsnorm", "rmsnorm_add"]
