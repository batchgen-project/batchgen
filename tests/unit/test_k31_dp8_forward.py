# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU checks for rank-local DP attention and EP streamed serving."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from batchgen.models.moonshotai.kimi_linear.block_residual import (
    decoder_layer_forward_block_residual,
)
from batchgen.models.moonshotai.kimi_linear.wrappers import (
    KimiLinearAttnWrapper,
    KimiLinearKDAWrapper,
)


class _Streamed:
    _prefill_profile_enabled = False

    def __init__(self):
        self.buffer = Mock()
        def forward(x, *args, shared, **kw):
            output = 2 * x
            if x.size(0):
                shared.forward_into(x, output, accumulate=True)
            return output

        self.forward = Mock(side_effect=forward)


@pytest.fixture
def moe(monkeypatch):
    def shared_into(x, out, *, accumulate):
        assert accumulate is True
        return out.add_(x, alpha=3)

    monkeypatch.setattr(serving.KimiLinearExpertWrapper, "phase", "prefill")
    return SimpleNamespace(
        attn_tp_size=1, hidden_dim=4, gate=object(),
        _streamed_sp8_moe=_Streamed(),
        _streamed_sp8_prefill_enabled=True,
        _streamed_sp8_local_rows_pad=7,
        shared_experts=SimpleNamespace(
            _tp_size=1, forward_into=Mock(side_effect=shared_into)
        ),
    )


@pytest.mark.parametrize("tokens", [0, 3, 7])
def test_local_moe_participation(moe, tokens):
    x = torch.ones(1, tokens, 4, dtype=torch.bfloat16)
    result = serving.moe_forward_serving(moe, x)
    assert result.shape == x.shape
    assert result.eq(5).all()
    streamed = moe._streamed_sp8_moe
    streamed.forward.assert_called_once()
    args, kwargs = streamed.forward.call_args
    assert args[0].shape == (tokens, 4)
    assert args[0].data_ptr() == x.data_ptr()
    assert args[1:] == (moe.gate, tokens)
    assert kwargs == {"local_rows_pad": 7, "shared": moe.shared_experts}
    assert moe.shared_experts.forward_into.call_count == int(tokens > 0)
    if tokens:
        shared_input, dest = moe.shared_experts.forward_into.call_args.args
        assert shared_input is args[0]
        assert dest.data_ptr() == result.data_ptr()
        assert dest.data_ptr() != x.data_ptr() and x.eq(1).all()
    streamed.buffer.allow_cross_launch.assert_called_once_with()


@torch.inference_mode()
def test_local_shared_situ_accumulates_in_bf16_down_projection(moe):
    # Only the attention classes in model.py depend on FLA.
    with patch.dict("sys.modules", {"fla.modules": Mock(), "fla.ops.kda": Mock()}):
        from batchgen.models.moonshotai.kimi_linear.model import KimiMLP

    shared = moe.shared_experts = KimiMLP(SimpleNamespace(
        hidden_size=4, intermediate_size=8, hidden_act="situ",
        activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
    )).bfloat16()
    x = torch.randn(7, 4, dtype=torch.bfloat16)
    gate_up = torch.cat([shared.gate_proj(x), shared.up_proj(x)], dim=1)
    expected = torch.addmm(2 * x, shared.act_fn(gate_up), shared.down_proj.weight.t())
    result = serving.moe_forward_serving(moe, x)
    assert result.dtype == torch.bfloat16
    assert torch.equal(result, expected)


def test_missing_stride_or_sharded_shared_refused(moe):
    x = torch.empty(0, 4)
    moe._streamed_sp8_local_rows_pad = None
    with pytest.raises(RuntimeError, match="local_rows_pad"):
        serving.moe_forward_serving(moe, x)
    moe._streamed_sp8_local_rows_pad = 7
    moe.shared_experts._tp_size = 8
    with pytest.raises(RuntimeError, match="full-width"):
        serving.moe_forward_serving(moe, x)
    moe._streamed_sp8_moe.forward.assert_not_called()


def test_empty_prepack_skips_local_layers(moe):
    x = torch.empty(1, 0, 4)
    for wrapper in (KimiLinearKDAWrapper, KimiLinearAttnWrapper):
        assert wrapper._forward_prefill(None, x) is x
    dense = SimpleNamespace(mlp=Mock())
    assert decoder_layer_forward_block_residual(dense, x)[0] is x
    dense.mlp.assert_not_called()
    layer = SimpleNamespace(
        block_sparse_moe=lambda hidden: serving.moe_forward_serving(moe, hidden)
    )
    out, residual = decoder_layer_forward_block_residual(layer, x)
    assert out.shape == x.shape and residual is None
    moe._streamed_sp8_moe.forward.assert_called_once()


def test_dp_kda_slab_owns_all_six_projections():
    module = torch.nn.Module()
    module.use_full_rank_gate = True
    names = ("q", "k", "v", "g", "b", "f_a")
    source = []
    for name, width in zip(names, (192, 192, 192, 192, 96, 128)):
        proj = torch.nn.Linear(4, width, bias=False, dtype=torch.bfloat16)
        setattr(module, name + "_proj", proj)
        source.append(proj.weight)
    checkpoint = {name: torch.randn_like(w) for name, w in module.state_dict().items()}
    assert serving.fuse_kda_decode_projections(module, device="cpu")
    slab = module._kda_decode_fused_weight
    torch.testing.assert_close(slab, torch.cat(source))
    for name, old in zip(names, source):
        weight = getattr(module, name + "_proj").weight
        assert weight.data_ptr() != old.data_ptr()
        assert weight.untyped_storage().data_ptr() == slab.data_ptr()
    # Reload through the original six checkpoint keys, including both gates.
    module.load_state_dict(checkpoint, strict=True)
    assert torch.equal(slab, torch.cat(list(checkpoint.values())))
    assert serving._kda_chunk_segment_tokens(96, 128) == 65536


def test_tp8_keeps_shared_reduction_outside_stripes(moe, monkeypatch):
    from batchgen.models.moonshotai.kimi_linear import moe_tp_reshard

    moe.attn_tp_size = moe.shared_experts._tp_size = 8
    moe.attn_tp_rank = 0
    moe.attn_tp_group = object()
    moe.shared_experts.forward_into = Mock(side_effect=lambda x, out: out)
    streamed = moe._streamed_sp8_moe
    streamed.forward.side_effect = lambda x, gate, n: x.clone()
    monkeypatch.setattr(moe_tp_reshard, "all_gather_rows_add_", Mock())
    x = torch.ones(16, 4)
    serving.moe_forward_serving(moe, x)
    assert not streamed.forward.call_args.kwargs
    assert streamed.forward.call_args.args[0].size(0) == 2
    src, dst = moe.shared_experts.forward_into.call_args.args
    assert src is dst and src.shape == x.shape


@pytest.mark.parametrize("rows,pad,stripe", [
    (1, 1, 1), (7, 8, 8), (8, 8, 4), (13, 17, 3), (7, 19, 2), (0, 9, 2), (0, 0, 1),
    (11, 11, 1), (17, 17, 8),
])
@torch.inference_mode()
def test_shared_overlap_bitwise(monkeypatch, rows, pad, stripe):
    """Drive the real three-slot loop with synchronous fake collectives."""
    import contextlib
    import weakref

    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8
    with patch.dict("sys.modules", {"fla.modules": Mock(), "fla.ops.kda": Mock()}):
        from batchgen.models.moonshotai.kimi_linear import model

    monkeypatch.setattr(model, "_FFN_TOKEN_TILE", 4)
    shared = model.KimiMLP(SimpleNamespace(
        hidden_size=4, intermediate_size=8, hidden_act="situ",
        activation_situ_beta=4.0, activation_situ_linear_beta=25.0,
    )).bfloat16()
    x = torch.randn(rows, 4, dtype=torch.bfloat16)
    trace = []
    stream = Mock(device=x.device)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())

    def gather(dst, src, group):
        trace.append("ag")
        dst.copy_(src.repeat(8, 1))

    def scatter(dst, src, op, group):
        assert dst.dtype == src.dtype == torch.float32
        trace.append("rs")
        dst.copy_(src[:dst.size(0)])

    def gemm(latent, ids, weights):
        trace.append("gemm")
        return latent.float() * 1.3

    def routes(inputs, gate, count, width):
        latent = x.new_zeros(count, width)
        latent[:len(inputs)].copy_(inputs)
        return latent, latent[:, :1].int(), latent[:, :1].float()

    monkeypatch.setattr(sp8.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(sp8.dist, "reduce_scatter_tensor", scatter)
    buffer = Mock(tp_size=8, tp_group=None, expert_start=0, experts_per_rank=112,
                  moe_comm_stream=stream)
    buffer.load.return_value = SimpleNamespace(K_latent=4, run_fused=gemm)
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=0, buffer=buffer, down_proj=None, up_proj=None, norm=None,
        chunk_rows=stripe * 8, post_chunk_rows=2, collective_stripe_threshold_rows=1,
    )
    layer._prepare_routes = routes
    layer._up_into = lambda y, dest: dest.copy_(y)
    gate = None
    if stripe >= pad and pad:
        # Packed short passes can fit several shared tiles into a single AG.
        gate = SimpleNamespace(
            weight=torch.ones(2, 4), top_k=2, moe_renormalize=True,
            moe_router_activation_func="sigmoid", num_expert_group=1, topk_group=1,
        )
        layer.down_proj = torch.nn.Linear(4, 4)
        layer.collective_stripe_threshold_rows = 32768
        layer._pack_routes = lambda inputs, gate, count, width, front: (
            routes(inputs, gate, count, width)[0],
            routes(inputs, gate, count, width)[0],
        )
        layer._wire_views = lambda q_wire, meta_wire, *args: (
            q_wire, None, q_wire[:, :2], q_wire[:, :2]
        )
        buffer.load.return_value.run_fused_prequantized = (
            lambda data, sf, ids, weights: gemm(data, ids, weights)
        )
    expected = layer.forward(x, gate, rows, local_rows_pad=pad)
    if rows:
        shared.forward_into(x, expected, accumulate=True)
    trace.clear()
    prepare = shared._prepare_shared_tile
    previous = None
    sizes = []

    def track(tile):
        nonlocal previous
        assert previous is None or previous() is None
        trace.append("prepare")
        sizes.append(len(tile))
        act = prepare(tile)
        previous = weakref.ref(act)
        return act

    monkeypatch.setattr(shared, "_prepare_shared_tile", track)
    actual = layer.forward(x, gate, rows, local_rows_pad=pad, shared=shared)
    assert torch.equal(actual, expected)
    if rows:
        assert trace.index("ag") < trace.index("prepare") < trace.index("gemm")
        n = (rows + 3) // 4
        assert sizes == [(i + 1) * rows // n - i * rows // n for i in range(n)]
    else:
        assert not sizes
        assert ("rs" in trace) == bool(pad)


def test_serial_stripes_apply_full_shared_once(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    monkeypatch.setattr(sp8, "ResidentEPMXFP4MoELayer", Mock())
    buffer = Mock(tp_size=8, expert_start=0, experts_per_rank=112)
    buffer.load.return_value = SimpleNamespace()
    layer = sp8.StreamedSP8MXFP4MoELayer(
        layer_idx=0, buffer=buffer, down_proj=None, up_proj=None, norm=None,
        collective_stripe_threshold_rows=1,
    )

    def serial(x, gate, ntp, helper, shard, out, active, stripe):
        out.copy_(2 * x)
        return 8

    layer._serial_stripes = serial
    x = torch.ones(3, 4)
    shared = SimpleNamespace(forward_into=Mock(side_effect=lambda x, out, **kw: out.add_(x)))
    output = layer.forward(x, None, 3, local_rows_pad=5, shared=shared)
    assert torch.equal(output, 3 * x)
    shared.forward_into.assert_called_once_with(x, output, accumulate=True)
