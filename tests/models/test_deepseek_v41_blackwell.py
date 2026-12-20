"""Blackwell DC (SM100 B200 & SM103 B300) contracts, NVLink symm_mem and GPU parity for V4.1."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.hardware.machine_family import MachineFamily
from batchgen.models.deepseek.deepseekv41_flash import (
    Parallel_Strategy_Manager as psm,
    serving_csa2,
    serving_ep8 as ep,
    serving_fp4_moe as fp4,
    serving_model,
    serving_mxfp8 as mx,
)
from batchgen.models.get_initializer import get_initializer

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

_SM10X = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 10,
    reason="requires SM100/SM103 Blackwell CUDA device",
)


@pytest.mark.parametrize("family", [MachineFamily.B200, MachineFamily.B300])
@pytest.mark.parametrize("decode_tp", [1, 8])
def test_blackwell_dc_layout_and_initializer(family, decode_tp):
    args = SimpleNamespace(
        gpu_arch="blackwell",
        machine_family=family,
        world_size=8,
        decode_attention_tp=decode_tp,
        host_kv_cache_size=1,
        max_prompt_length=4096,
        max_decoding_length=256,
    )
    initializer = get_initializer(MODEL)(args)
    _, engine, _ = initializer.get_configs()
    layout = engine.Basic_Config.server_layout
    assert layout.prefill.attention.scheme == "dp"
    assert layout.prefill.moe.residency == "streamed"
    assert layout.decode.moe.scheme == "ep"
    assert layout.decode.moe.group_size == 8
    assert layout.decode.moe.residency == "resident"
    assert layout.decode.attention.group_size == decode_tp
    assert layout.decode.attention.scheme == ("tp" if decode_tp == 8 else "dp")


@pytest.mark.parametrize("family", [MachineFamily.GB300, MachineFamily.H20])
def test_unsupported_machine_families_refused(family):
    with pytest.raises(UnsupportedLayoutError, match="unsupported machine family"):
        psm.DeepSeekV41FlashParallelStrategyManager.resolve_layout(family, 8)


@pytest.mark.parametrize("family", [MachineFamily.B200, MachineFamily.B300])
def test_blackwell_dc_rejects_hopper_gpu_arch(family):
    args = SimpleNamespace(
        gpu_arch="hopper",
        machine_family=family,
        world_size=8,
        host_kv_cache_size=1,
        max_prompt_length=4096,
        max_decoding_length=256,
    )
    with pytest.raises(ValueError, match="requires gpu_arch=blackwell"):
        get_initializer(MODEL)(args)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_serving_model_accepts_sm100_and_sm103_capability_gate(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    # Fail past the capability check on layout validation so we prove SM100/SM103 pass the gate.
    bad_layout = SimpleNamespace(world_size=4)
    with pytest.raises(ValueError, match="eight ranks"):
        serving_model.DeepSeekV41FlashServingModel(
            config=SimpleNamespace(),
            layout=bad_layout,
            rank=0,
            device=torch.device("cuda", 0),
            comm=None,
            max_num_seq=1,
            weights={},
        )


@pytest.mark.parametrize("capability", [(8, 0), (10, 1)])
def test_serving_model_rejects_unsupported_capabilities(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    with pytest.raises(RuntimeError, match="SM90, SM100, SM103, or SM120"):
        serving_model.DeepSeekV41FlashServingModel(
            config=SimpleNamespace(),
            layout=SimpleNamespace(world_size=8),
            rank=0,
            device=torch.device("cuda", 0),
            comm=None,
            max_num_seq=1,
            weights={},
        )


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
@pytest.mark.parametrize("tp_size", [1, 8])
def test_prewarm_ep8_enables_symm_mem_on_blackwell_dc(monkeypatch, capability, tp_size):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    fake_group = SimpleNamespace(size=lambda: 8, rank=lambda: 0, group_name="world")
    monkeypatch.setattr(torch.distributed, "group", SimpleNamespace(WORLD=fake_group))

    allocs = []

    def fake_empty(shape, device, dtype):
        t = torch.empty(shape, dtype=dtype)
        allocs.append(shape)
        return t

    fake_symm = SimpleNamespace(
        empty=fake_empty,
        rendezvous=lambda buf, group: ("hdl", buf.shape),
    )
    monkeypatch.setitem(sys.modules, "torch.distributed._symmetric_memory", fake_symm)

    comm = SimpleNamespace(available=True, world_size=8, rank=0)
    ep.prewarm_ep8(
        comm, torch.device("cpu"), rows=4, hidden=64, top_k=6,
        tp_size=tp_size, vocab_size=128,
    )
    if tp_size == 8:
        assert comm._v41_tp8[0] == "symm_mem"
        assert allocs == [(4, 64), (4, 128)]
    else:
        assert hasattr(comm, "_v41_ep8")
        assert allocs == [(32, ep._columns(64, 6)), (32, 64)]


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_routed_ep8_requires_prewarmed_symm_mem_on_blackwell_dc(monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    ids = torch.zeros(2, 3, dtype=torch.long)
    scales = torch.ones(2, 3, dtype=torch.float32)
    backend = SimpleNamespace(experts=16)
    comm = SimpleNamespace(available=True, world_size=8, rank=0)
    with pytest.raises(RuntimeError, match="prewarmed symmetric memory"):
        ep.routed_ep8(x, ids, scales, backend, comm)


@pytest.mark.parametrize("capability", [(10, 0), (10, 3)])
def test_csa2_row_group_uses_swizzled_q_quant_on_blackwell_dc(monkeypatch, capability):
    seen = {}

    def fake_norm_quant(qa, weight, eps, *, mn_fp32, swizzle, return_norm):
        seen["mn_fp32"] = mn_fp32
        seen["swizzle"] = swizzle
        seen["return_norm"] = return_norm
        raise StopIteration("verified")

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setattr(
        serving_csa2,
        "_project_q_kv",
        lambda x, w: (torch.zeros(1, 1, 32, dtype=torch.bfloat16), torch.zeros(1, 1, 32, dtype=torch.bfloat16)),
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.dsv41_mxfp8",
        SimpleNamespace(dsv41_rms_norm_quant_fp8=fake_norm_quant),
    )
    cfg = SimpleNamespace(
        num_attention_heads=64,
        o_groups=8,
        compress_ratios=(0,),
        rms_norm_eps=1e-6,
        index_source_layer_ids=(),
    )
    attn = serving_csa2.ServingCSA2Attention(cfg, 0)
    with pytest.raises(StopIteration, match="verified"):
        attn._row_group(
            torch.zeros(1, 1, 32, dtype=torch.bfloat16),
            SimpleNamespace(),
            {"q_norm.weight": torch.ones(32)},
        )
    assert seen == {"mn_fp32": False, "swizzle": True, "return_norm": False}


def test_native_mx_moe_zero_initializes_alignment_padding(monkeypatch):
    seen = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            def _launch(x, rows, sf_rows, routes, a, sa, total_live, *rest):
                seen["a_nonzero"] = int((a.view(torch.uint8) != 0).sum().item())
                seen["sa_nonzero"] = int((sa != 0).sum().item())
            return _launch

    monkeypatch.setitem(
        sys.modules,
        "batchgen_kernels.triton.dsv41_mxfp8",
        SimpleNamespace(dsv41_moe_quantize_kernel=_FakeKernel()),
    )
    backend = fp4.DeepSeekV41FP4MoEBackend.__new__(fp4.DeepSeekV41FP4MoEBackend)
    backend.experts = 16
    backend.top_k = 3
    backend._native_mx = True
    backend._gemm = lambda a, w, sa, ws, ptr, out_dtype: torch.zeros(
        (len(a), w.size(1)), dtype=out_dtype
    )
    x = torch.ones(2, 5120, dtype=torch.bfloat16)
    ids = torch.tensor([[0, 1, 2], [0, 3, 4]], dtype=torch.int32)
    routes = torch.ones(2, 3, dtype=torch.float32)
    layout = fp4._route_layout(ids, 16, True)
    matrix = (
        torch.zeros(16, 4608, 2560, dtype=torch.uint8),
        torch.zeros(16, 4608, 160, dtype=torch.uint8),
    )
    backend._project(x, routes, layout, matrix, swiglu=False, counts=None, active=(None, None))
    assert seen == {"a_nonzero": 0, "sa_nonzero": 0}


@_SM10X
def test_sm10x_mxfp8_linear_and_swiglu_parity():
    gen = torch.Generator(device="cpu").manual_seed(11)
    x = (torch.randn(17, 5120, dtype=torch.bfloat16, generator=gen) * 0.25)
    w = torch.randn(2304, 5120, dtype=torch.float32, generator=gen).clamp(-4, 4).to(torch.float8_e4m3fn)
    sw = torch.randint(118, 126, (2304 // 32, 5120 // 32), dtype=torch.uint8, generator=gen)
    ref = mx.reference_mxfp8_linear(x, w, sw)
    sw_packed = mx.interleave_mx_scales(sw.cuda(), block_rows=32)
    out = mx.mxfp8_linear(x.cuda(), w.cuda(), sw_packed).cpu()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.float().flatten(), dim=0).item()
    assert torch.isfinite(out).all()
    assert cos > 0.998, f"SM10x mxfp8_linear cosine {cos:.6f} < 0.998"


@_SM10X
def test_sm10x_fp4_moe_sparse_parity_and_graph_replay():
    gen = torch.Generator(device="cpu").manual_seed(17)
    experts = 16
    w1 = torch.randint(0, 256, (experts, 2304, 2560), dtype=torch.uint8, generator=gen)
    w3 = torch.randint(0, 256, (experts, 2304, 2560), dtype=torch.uint8, generator=gen)
    w2 = torch.randint(0, 256, (experts, 5120, 1152), dtype=torch.uint8, generator=gen)
    s1 = torch.randint(116, 123, (experts, 2304, 160), dtype=torch.uint8, generator=gen)
    s3 = torch.randint(116, 123, (experts, 2304, 160), dtype=torch.uint8, generator=gen)
    s2 = torch.randint(116, 123, (experts, 5120, 72), dtype=torch.uint8, generator=gen)

    backend = fp4.DeepSeekV41FP4MoEBackend(
        w1.cuda(), s1.cuda(), w2.cuda(), s2.cuda(), w3.cuda(), s3.cuda()
    )
    # Sparse EP8 routing: most experts empty, plus one token with all-zero weights.
    x = torch.randn(4, 5120, dtype=torch.bfloat16, generator=gen) * 0.1
    ids = torch.tensor(
        [[0, 5, 11], [2, 5, 15], [0, 1, 2], [7, 8, 9]], dtype=torch.long
    )
    weights = torch.tensor(
        [[0.5, 0.0, 0.5], [0.4, 0.6, 0.0], [0.0, 0.0, 0.0], [0.25, 0.25, 0.5]],
        dtype=torch.float32,
    )
    ref = fp4.reference_eager_fp4_moe(x, ids, weights, w1, s1, w2, s2, w3, s3)
    out = backend(x.cuda(), ids.cuda(), weights.cuda(), premasked=True).cpu()
    assert torch.isfinite(out).all()
    assert out[2].abs().max().item() == 0.0
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.995, f"SM10x FP4 MoE cosine {cos:.6f} < 0.995"

    # CUDA-graph capture and replay with all-zero idle EP peer batch.
    sx = x.cuda().clone()
    sids = ids.cuda().clone()
    sw = weights.cuda().clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        _ = backend(sx, sids, sw, premasked=True)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        sout = backend(sx, sids, sw, premasked=True)
    sw.zero_()
    graph.replay()
    assert torch.isfinite(sout).all()
    assert sout.abs().max().item() == 0.0
