"""CPU tests for the BF16 latent slice handed to the decode AllGather."""

import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.gemm import small_m_bf16
from batchgen.ops.moe import routing


def test_routing_extension_delegation(monkeypatch):
    old = SimpleNamespace(
        gate_sigmoid_topk_bf16_bitonic=Mock(), mxfp8_quant_gathered_bf16=Mock(),
        rmsnorm_slice_pdl=Mock(), situ_and_mul_pdl=Mock(),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(routing.cuda_routing, "_get_ext", lambda: old)
    assert routing.has_fast_moe_decode_ops()
    assert not routing.has_extract_strided_bf16_pdl()
    old.extract_strided_bf16_pdl = Mock()
    assert routing.has_extract_strided_bf16_pdl()
    src, dst = object(), object()
    routing.extract_strided_bf16_pdl_cuda(src, dst, torch.tensor(896))
    old.extract_strided_bf16_pdl.assert_called_once_with(src, dst, 896)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert not routing.has_extract_strided_bf16_pdl()


@pytest.fixture
def segment_module(monkeypatch):
    # Load the real graph segment independently of the full serving stack.
    package = "batchgen.models.moonshotai.kimi_linear"
    name = package + ".moe_cuda_graph_segments"
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, package + ".serving_modules",
                        SimpleNamespace(_reduce_fused_moe_tp_output=lambda moe, x, group: x))
    spec.loader.exec_module(module)
    return module


class _CudaLike(torch.Tensor):
    @property
    def is_cuda(self):
        return True


@pytest.mark.parametrize("bucket,dtype,experts,row_stride,offset,available,path", [
    (16, torch.bfloat16, 896, 2880, 0, True, "extract"),
    (1, torch.bfloat16, 896, 2880, 0, True, "view"),
    (2, torch.float32, 896, 2880, 0, True, "copy"),
    (2, torch.bfloat16, 895, 2880, 0, True, "copy"),
    (2, torch.bfloat16, 896, 2881, 0, True, "copy"),
    (2, torch.bfloat16, 896, 2880, 1, True, "copy"),
    (2, torch.bfloat16, 896, 2880, 0, False, "copy"),
])
def test_graph_all_gather_input(segment_module, monkeypatch, bucket, dtype, experts,
                                row_stride, offset, available, path):
    cols = 448
    storage = torch.arange(bucket * row_stride + offset, dtype=torch.int32).to(dtype)
    front = storage.as_strided((bucket, 2880), (row_stride, 1), offset).as_subclass(_CudaLike)
    expected = front[:, experts:experts + cols].to(torch.bfloat16)
    monkeypatch.setattr(segment_module, "has_extract_strided_bf16_pdl", lambda: available)
    extract = Mock(side_effect=lambda src, dst, col_offset: dst.copy_(src[:, col_offset:col_offset + cols]))
    monkeypatch.setattr(segment_module, "extract_strided_bf16_pdl_cuda", extract)

    # Stop at the collective boundary and inspect its input on the CPU.
    class ReachedGather(Exception):
        pass

    gather = Mock(side_effect=ReachedGather)
    comm = SimpleNamespace(supports_moe_dispatch_gather=True, all_gather_fp32=gather)
    shared = SimpleNamespace(act_fn=lambda x: x, down_proj=SimpleNamespace(weight=object()))
    segment = segment_module.K3MoEGraphSegment.__new__(segment_module.K3MoEGraphSegment)
    segment.moe = SimpleNamespace(shared_experts=shared)
    segment.resident = SimpleNamespace(
        _decode_dispatch_comm=comm, up_proj=SimpleNamespace(weight=torch.empty(1, cols * 8)),
    )
    segment.num_experts, segment.latent_cols = experts, cols
    segment.latent_size, segment.hidden_size = cols * 8, 8
    segment.latent_sharded = segment.fused_front_has_shared = True
    segment.fused_gate_mxfp8 = dtype == torch.bfloat16
    segment.fused_front = torch.empty(2880, 8)
    segment.shared_stream = None
    segment.tp_group = object()
    padded = torch.empty(bucket, 8, dtype=torch.bfloat16)
    bufs = SimpleNamespace(
        shared_ar_out=torch.empty(bucket, 8),
        combined_ar_buf=torch.empty(bucket * (segment.latent_size + segment.hidden_size)),
        front_out=None, latent_q=object(), latent_sf=object(), shared_act_bf16=None,
        latent_ag_in=torch.full((bucket, cols // 2), -1.0),
        latent_ag_out=torch.empty(8 * bucket, cols // 2),
    )
    monkeypatch.setattr(small_m_bf16, "small_m_bf16_linear", lambda *args, **kwargs: front)
    monkeypatch.setattr(torch, "mm", lambda *args, **kwargs: front)
    with pytest.raises(ReachedGather):
        segment._forward_replicated_single_node(padded=padded, num_valid_tokens=None, bufs=bufs)

    ag_in, ag_out = gather.call_args.args
    assert ag_out is bufs.latent_ag_out
    assert torch.equal(ag_in.view(torch.int16), expected.view(torch.int16))
    if path == "view":
        assert ag_in.data_ptr() == expected.data_ptr()
        assert (bufs.latent_ag_in == -1.0).all()
    else:
        assert ag_in is bufs.latent_ag_in
    if path == "extract":
        extract.assert_called_once()
        assert extract.call_args.args[0] is front
        assert extract.call_args.args[1].data_ptr() == ag_in.data_ptr()
        assert extract.call_args.kwargs == {"col_offset": experts}
    else:
        extract.assert_not_called()
