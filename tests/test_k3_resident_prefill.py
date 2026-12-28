"""CPU exercise of resident native prefill with simulated eight-rank collectives."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from batchgen.hardware.machine_family import DeviceFacts
from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
    resolve_moe_decode_impl,
)
from batchgen.ops.moe.fused_moe_mxfp4_flashinfer import FlashinferTrtllmLayerShard
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer


@pytest.mark.parametrize("minor", [0, 3])
@pytest.mark.parametrize("layout", ["ep", "tp"])
@pytest.mark.parametrize("requested", [None, "bg_sm100"])
def test_native_resident_prefill(monkeypatch, minor, layout, requested):
    facts = DeviceFacts((10, minor), 148, (274_000 if minor else 182_640) << 20, "x86_64")
    impl = resolve_moe_decode_impl(requested, facts)
    assert impl == (requested or "flashinfer_trtllm")
    tokens, width = 2051, 4
    config = SimpleNamespace(execution=SimpleNamespace(tune_max_num_tokens=8192))
    shard = FlashinferTrtllmLayerShard(
        112 if layout == "ep" else 896, 1280 if layout == "ep" else 160,
        width, SimpleNamespace(config=config), None, None, {},
        tp_slice=(0, 8) if layout == "tp" else None, decode_impl=impl,
    )
    shard._max_decode_tokens = 512
    calls = []

    def fused(latent, ids, weights):
        assert latent.dtype == torch.bfloat16
        assert ids.dtype == torch.int32 and weights.dtype == torch.float32
        assert ids.shape == weights.shape == (len(latent), 16)
        assert all(t.is_contiguous() for t in (latent, ids, weights))
        calls.append(len(latent))
        return latent

    monkeypatch.setattr(shard, "run_fused", fused)
    layer_cls = ResidentEPMXFP4MoELayer
    monkeypatch.setattr(layer_cls, "num_tokens_per_rank", tokens)
    output = torch.empty((tokens * 8, width), dtype=torch.float32)
    monkeypatch.setattr(layer_cls, "_prefill_y", output)
    reductions = []

    def reduce_scatter(dst, src, op):
        reductions.append(src.data_ptr())
        dst.copy_(src[:tokens])

    comm = SimpleNamespace(
        change_state=lambda enable: nullcontext(),
        all_gather=lambda dst, src: dst.copy_(src.repeat(8, 1)),
        reduce_scatter=reduce_scatter,
    )
    layer = layer_cls(
        1, shard, torch.nn.Identity(), None, torch.nn.Identity(),
        world_size=8, comm=comm, moe_layout=layout, decode_impl=impl,
    )
    layer.compact_dispatch = True
    layer.set_decode_dispatch_comm(object())  # Decode-only scratch must stay idle.
    x = torch.randn(tokens, width, dtype=torch.bfloat16)

    def gate(rows):
        return torch.arange(16).expand(len(rows), -1), rows.new_ones(len(rows), 16)

    assert torch.equal(layer.forward(x, gate), x)
    limit = 512 if requested else 8192
    assert calls == [limit] * (8 * tokens // limit) + [24]
    assert reductions == [output.data_ptr()]
    assert torch.equal(output, x.repeat(8, 1).float())


def test_planner_unlocks_blackwell_resident_ep_and_tp_and_refuses_marlin():
    from batchgen.models.moonshotai.kimi_linear.planner import (
        KimiLinearPlanner,
        check_decode_moe_layout_runnable,
        kimi_linear_layout,
        prefill_moe_path,
        server_prefill_moe_mode,
    )

    mode_tp = server_prefill_moe_mode(
        requested="resident_ep",
        is_k3=True,
        latent_tp_planned=True,
        distributed_weight_sharded=False,
        stream_all_modules=False,
        attention_group_size=8,
        requested_ep=None,
        requested_tp=8,
    )
    assert mode_tp == "resident_tp"

    for prefill_mode, expected_scheme in (("resident_ep", "ep"), ("resident_tp", "tp")):
        layout = kimi_linear_layout(
            world_size=8,
            attention_group_size=8,
            stream_all_modules=False,
            prefill_moe_mode=prefill_mode,
            decode_moe_mode="resident_ep",
        )
        assert (layout.prefill.moe.scheme, layout.prefill.moe.residency) == (expected_scheme, "resident")
        assert prefill_moe_path(layout.prefill.moe) == "resident_ep"
        check_decode_moe_layout_runnable(layout, is_k3=True, decode_impl="flashinfer_trtllm")
        check_decode_moe_layout_runnable(layout, is_k3=True, decode_impl="bg_sm100")

    b300_facts = DeviceFacts((10, 3), 148, 274_000 << 20, "x86_64")
    with pytest.raises(ValueError, match="Blackwell requires native MXFP4"):
        KimiLinearPlanner(
            is_k3=True,
            attention_group_size=8,
            k3_moe_decode_impl="marlin",
            device_facts=b300_facts,
        )
