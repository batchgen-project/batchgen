"""CPU contracts for two routed backends sharing one shuffled weight store."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
from tests.moe.test_bg_sm100_wiring import modules as modules
from tests.moe.test_bg_sm100_wiring import native_manager as native_manager
from tests.test_trtllm_routing_metadata import backend as backend

BUCKETS = (1, 2, 4, 8, 16, 24, 32, 64, 96, 128, 160, 192, 256, 320, 360, 512)


def test_pinned_tp8_weight_layout():
    source = {"w1": (torch.empty(1024, 3584 // 2, dtype=torch.uint8, device="meta"), None)}
    assert flash.flashinfer_shuffled_weight_layout([source] * 896, (7, 8)) == (
        ((896, 256, 1792), torch.uint8),
        ((896, 256 * 112), torch.uint8),
        ((896, 3584, 64), torch.uint8),
        ((896, 3584 * 4), torch.uint8),
    )


@pytest.mark.parametrize("impl", ["bg_sm100", "flashinfer_trtllm"])
@pytest.mark.parametrize("tokens", [-1, 0, *BUCKETS, 65, 513])
def test_bucket_regime(impl, tokens):
    shard = flash.FlashinferTrtllmLayerShard(
        896, 128, 3584, None, None, None, {}, decode_impl=impl
    )
    assert flash.BG_SM100_SMALL_BATCH_MAX_TOKENS == 512
    assert shard.uses_bg_sm100_for_tokens(tokens) == (
        impl == "bg_sm100" and 1 <= tokens <= 512
    )


@pytest.fixture
def hybrid(backend):
    shard = backend.shard
    shard._decode_impl = "bg_sm100"
    shard._max_decode_tokens = 512
    shard._bg_sm100_runner = Mock()
    shard.N = 128
    shard.num_local = 896
    shard._moe_layer.config.experts.local_num_experts = 896
    shard._moe_layer.config.experts.local_expert_offset = 0
    return shard


def inputs(tokens, hidden=3584):
    return (
        torch.zeros(tokens, hidden, dtype=torch.float8_e4m3fn),
        torch.full((tokens, hidden // 32), 127, dtype=torch.uint8),
        torch.zeros(tokens, 16, dtype=torch.int32),
        torch.full((tokens, 16), 1 / 16),
    )


@pytest.mark.parametrize("tokens", [*BUCKETS, 65])
@pytest.mark.parametrize("prequantized", [False, True])
def test_dispatch_preserves_activation_and_output_pointers(hybrid, monkeypatch, tokens, prequantized):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", 64)
    q, sf, ids, scores = inputs(tokens)
    out = torch.empty(q.shape, dtype=torch.bfloat16)
    run_pack = Mock(return_value=out)
    monkeypatch.setattr(hybrid, "_run_pack", run_pack)
    api = sys.modules["flashinfer.fused_moe"].api
    prepare = Mock(return_value=(q, sf))
    api.TrtllmFp4Config = SimpleNamespace(prepare_activations=prepare)
    quantize = Mock(return_value=(q, sf))
    sys.modules["flashinfer"].mxfp8_quantize = quantize
    if prequantized:
        result = hybrid.run_fused_prequantized(q, sf, ids, scores, out=out)
    else:
        latent = torch.zeros(q.shape, dtype=torch.bfloat16)
        result = hybrid.run_fused(latent, ids, scores, out=out)
    assert result is out
    if tokens <= 64:
        run_pack.assert_not_called()
        actual_q, actual_sf, actual_ids, actual_scores, actual_out = hybrid._bg_sm100_runner.call_args.args
        assert actual_q is q and actual_sf.data_ptr() == sf.data_ptr()
        assert actual_ids is ids and actual_scores is scores and actual_out is out
        prepare.assert_not_called()
        assert quantize.call_count == int(not prequantized)
    else:
        hybrid._bg_sm100_runner.assert_not_called()
        pack = run_pack.call_args.args[0]
        assert pack.hidden_states_q is q
        assert pack.hidden_states_scale.data_ptr() == sf.data_ptr()
        assert pack.topk_ids is ids and pack.topk_weights is scores
        assert run_pack.call_args.kwargs == {"out": out}
        quantize.assert_not_called()
        assert prepare.call_count == int(not prequantized)


@pytest.mark.parametrize("tokens", [0, 513])
@pytest.mark.parametrize("method", ["run_fused", "run_fused_prequantized", "route_native"])
def test_invalid_tokens_rejected_before_backend(hybrid, tokens, method):
    q, sf, ids, scores = inputs(tokens)
    with pytest.raises(ValueError, match=f"1..512 tokens, got {tokens}"):
        if method == "run_fused":
            hybrid.run_fused(q, ids, scores)
        elif method == "route_native":
            hybrid.route_native(ids)
        else:
            hybrid.run_fused_prequantized(q, sf, ids, scores)
    hybrid._bg_sm100_runner.assert_not_called()
    hybrid._bg_sm100_runner.route.assert_not_called()


def test_native_route_refuses_large_bucket(hybrid, monkeypatch):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", 64)
    with pytest.raises(ValueError, match="small decode bucket"):
        hybrid.route_native(inputs(96)[2])
    hybrid._bg_sm100_runner.route.assert_not_called()


def test_native_route_refuses_flashinfer_shard(hybrid):
    hybrid._decode_impl = "flashinfer_trtllm"
    with pytest.raises(ValueError, match="bg_sm100 decode implementation"):
        hybrid.route_native(inputs(1)[2])
    hybrid._bg_sm100_runner.route.assert_not_called()


@pytest.mark.parametrize("tokens", [1, 32, 64, 65, 96, 128, 512])
def test_da_context_is_prepared_and_reused_only_for_large_bucket(hybrid, backend, monkeypatch, tokens):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", 64)
    args = inputs(tokens)
    out = torch.empty(args[0].shape, dtype=torch.bfloat16)
    backend.runner.pack_inputs.side_effect = lambda pack, weights: [torch.empty_like(out), weights]
    hybrid.run_fused_prequantized(*args, out=out)
    ctx = hybrid.get_or_prepare_da_routing_context(*args, out=out)
    if tokens <= 64:
        assert ctx is None
        backend.allocate.assert_not_called()
        return
    assert ctx.slot.expert_weights.shape == (tokens, 16)
    assert ctx.slot.expanded_idx_to_permuted_idx.shape == (tokens * 16,)
    assert ctx.slot.num_tokens_per_expert.shape == (896,)
    backend.capture.return_value = True
    assert hybrid.get_or_prepare_da_routing_context(*args, out=out) is ctx
    backend.allocate.assert_called_once()
    backend.runner._inner.forward.assert_called_once()
    assert hybrid.run_fused_prequantized_with_routing_metadata(*args, da_context=ctx, out=out) is out
    assert backend.runner._inner.forward.call_args.args[0][1] is hybrid._weight_pack
    assert torch.all(out == 23)


@pytest.mark.parametrize("impl", ["bg_sm100", "flashinfer_trtllm"])
@pytest.mark.parametrize("tokens", [1, 64, 65, 96, 128, 512])
def test_autotune_skips_only_native_buckets(hybrid, monkeypatch, impl, tokens):
    monkeypatch.setattr(flash, "BG_SM100_SMALL_BATCH_MAX_TOKENS", 64)
    hybrid._decode_impl = impl
    tune = Mock(side_effect=lambda enabled: nullcontext())
    monkeypatch.setitem(sys.modules, "flashinfer.autotuner", SimpleNamespace(autotune=tune))
    sync = Mock()
    monkeypatch.setattr(torch.cuda, "synchronize", sync)
    hybrid.run_fused = Mock()
    latent = torch.empty(tokens, 3584, dtype=torch.bfloat16)
    ids, scores = inputs(tokens)[2:]
    flash.autotune_fused_shard(hybrid, latent, ids, scores, iters=3)
    if impl == "bg_sm100" and tokens <= 64:
        tune.assert_not_called()
        hybrid.run_fused.assert_not_called()
        sync.assert_not_called()
    else:
        tune.assert_called_once_with(True)
        assert hybrid.run_fused.call_count == 3
        hybrid.run_fused.assert_called_with(latent, ids, scores)
        sync.assert_called_once()


def test_refill_with_full_flashinfer_view_and_release(native_manager, modules, monkeypatch):
    _, adapter = modules
    shared_layer = SimpleNamespace()
    monkeypatch.setattr(adapter, "_get_moe_layer", lambda *args: shared_layer)
    # Include per-expert activation parameters as real FlashInfer does. Refill
    # must compare the four bound operands, not iterate this larger view dict.
    monkeypatch.setattr(sys.modules["flashinfer.fused_moe.prepare"], "_activation_param_view",
                        lambda act, count, device: {f"param_{i}": torch.ones(count) for i in range(4)})
    obj, ctor, _ = native_manager(layout="tp")
    prepare = Mock(wraps=adapter._prepare_flashinfer_shard)
    monkeypatch.setattr(adapter, "_prepare_flashinfer_shard", prepare)
    ctor.side_effect = lambda *args, **kwargs: Mock() if prepare.call_count else pytest.fail("native before pack")
    obj._init_resident_ep_decode()
    first, other = obj._resident_ep_shards.values()
    assert len(first._view) == 11
    assert first._moe_layer is other._moe_layer is shared_layer
    ptrs = [block.data_ptr() for block in first._weight_blocks]
    nbytes = first.nbytes()
    assert nbytes == sum(t.nbytes for t in first._weight_blocks) + 5 * first.num_local * 4
    first._view["weight_alias"] = first._weight_blocks[0].detach()
    assert first.nbytes() == nbytes
    obj._release_resident_ep_decode()
    obj._init_resident_ep_decode()
    assert ptrs == [block.data_ptr() for block in first._weight_blocks]
    assert prepare.call_count == ctor.call_count == 2
    arena = first.arena
    first.release()
    first.release()
    assert arena.is_mapped
    assert first.nbytes() == 0
    assert first._bg_sm100_runner is first._moe_layer is first._weight_pack is None
    assert first._weight_blocks == first._bg_sm100_bound_blocks == ()
    assert first._view == {}
    assert other._moe_layer is shared_layer and other._bg_sm100_runner is not None
    with pytest.raises(RuntimeError, match="released"):
        first.run_fused(torch.empty(1, 128), None, None)
