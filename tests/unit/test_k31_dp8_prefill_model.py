# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""CPU phase-switch tests with real KDA pools and a stand-in CUDA allocator."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import dp8_weights, triton_prewarm as warm
from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager as Strategy,
    KimiLinearKDAWrapper as Owner,
    ExitMode, phase_state,
)
from batchgen.models.moonshotai.kimi_linear.vocab_parallel import (
    VocabParallelEmbedding, VocabParallelLMHead,
)


@pytest.fixture
def manager(monkeypatch):
    from tests.triton_cpu_stub import install_triton_cpu_stub

    # Restrict the decorator stub to KV imports. PyTorch meta initialization
    # probes for a complete Triton compiler when constructing other modules.
    before = set(sys.modules)
    install_triton_cpu_stub()
    try:
        import batchgen.kv_cache.kda_state_gpu_manager  # noqa: F401
    finally:
        for name in set(sys.modules) - before:
            if name.startswith("triton") and getattr(sys.modules[name], "__batchgen_cpu_stub__", False):
                del sys.modules[name]
    from batchgen.cuda_graph import vmm_arena

    arena = NS(device=torch.device("cpu"), is_mapped=False, close=Mock(),
               carve=lambda shape, dtype: torch.empty(shape, dtype=dtype))
    arena.map = Mock(side_effect=lambda: setattr(arena, "is_mapped", True))
    arena.unmap = Mock(side_effect=lambda: setattr(arena, "is_mapped", False))
    arena.factory = Mock(return_value=arena)
    monkeypatch.setattr(vmm_arena, "VmmArena", arena.factory)
    monkeypatch.setattr(dp8_weights, "dp8_arena_bytes", lambda *args: 1024)
    monkeypatch.setattr(phase_state, "bind_phase", Mock())
    for key in ("state_manager", "slot_manager", "layer_pools", "_pool_levels"):
        monkeypatch.setattr(Owner, key, None)
    Owner.init_state_pools([0], 2, 12, 2, 4, 24, "cpu", torch.bfloat16, recurrent_layout="vk")
    Owner.slot_manager.alloc(31)
    m = Strategy.__new__(Strategy)
    m.world_size = m._attn_tp_size = m._streamed_expert_group_size = 8
    m._attn_tp_group = None
    m.rank = m.global_rank = 1
    m._dp8_prefill = True
    m._stream_all_modules = False
    m._kda_segment_slots = 16
    m._prefill_moe_mode = "streamed_sp8"
    m._streamed_sp8_buffer = None
    m.loaded_model_config = NS(
        hidden_size=4, kda_num_heads=96, kda_head_dim=2, kda_conv_size=4,
        num_hidden_layers=1, is_kda_layer=lambda i: True, linear_attn_config=True,
    )
    m.engine_config = NS(Basic_Config=NS(device_torch="cpu", decode_graph_buckets=[1]))
    layer = NS(self_attn=NS(module=NS(num_heads=12)))
    m.model = NS(
        model=NS(layers=[layer], refresh_phase_weights=Mock(),
                 embed_tokens=VocabParallelEmbedding(torch.ones(2, 4), 0, None)),
        lm_head=VocabParallelLMHead(torch.ones(2, 4), 16, 8, None),
        modules=lambda: [],
    )
    m._build_weight_copy_task = lambda: {}
    m._decode_moe_is_resident = lambda: False
    m._release_resident_ep_decode = Mock()
    m._init_streamed_sp8_prefill = Mock()
    m._init_decode_graph = Mock()

    def weights(psm):
        yield m.model.model, "embed_tokens", torch.nn.Embedding(16, 4)
        yield m.model, "lm_head", torch.nn.Linear(4, 16)
        yield layer.self_attn, "module", NS(
            num_heads=96, head_dim=2, q_proj=NS(weight=torch.ones(1)),
        )

    m.arena = arena
    m.refill = Mock(side_effect=lambda group, scratch: scratch.fill_(77))
    m.build = Mock(side_effect=lambda psm, arena: NS(bindings=list(weights(psm)), refill=m.refill))
    monkeypatch.setattr(dp8_weights, "build_dp8_prefill_bundle", m.build)
    return m


def test_phase_switch_and_live_decode_storage(manager):
    m = manager
    model = m.model
    embed, head = model.model.embed_tokens, model.lm_head
    decode = m.get_decode_kda_state_manager()
    pools = Owner.layer_pools
    tensors = [embed.weight, head.weight, pools[0].recurrent_pool, pools[0].conv_q]
    pointers = [t.data_ptr() for t in tensors]
    for turn in range(2):
        m._enter_prefill()
        prefill = m.get_prefill_kda_state_manager()
        if not turn:
            cached = (prefill, model.lm_head, prefill._recurrent_state_backing.data_ptr())
        assert (prefill, model.lm_head, prefill._recurrent_state_backing.data_ptr()) == cached
        assert not prefill._recurrent_state_backing[:, 0].count_nonzero()
        assert prefill.config.num_heads == 96 and prefill.recurrent_layout == "vk"
        assert m.prefill_sequence_limits() == {"max_sequences_per_rank": 47}
        assert m.get_decode_kda_state_manager() is decode and decode.config.num_heads == 12
        assert model.model.embed_tokens is not embed and model.lm_head is not head
        assert m._dp8_active
        assert [t.data_ptr() for t in tensors] == pointers
        m._enter_prefill()
        assert m.get_prefill_kda_state_manager() is prefill
        Owner.slot_manager.alloc(32)
        with pytest.raises(RuntimeError, match="live DP8"):
            m._enter_decoding()
        Owner.free_sequences([32])
        m._enter_decoding()
        assert model.model.embed_tokens is embed and model.lm_head is head
        assert not m._dp8_active and Owner.layer_pools is pools
        assert decode.has_sequence_state_item(31)
        assert m.get_prefill_kda_state_manager() is decode
        assert [t.data_ptr() for t in tensors] == pointers
    m.arena.factory.assert_called_once()
    m.build.assert_called_once()
    assert m.arena.map.call_count == m.arena.unmap.call_count == m.refill.call_count == 2
    m._retire_resident_ep_decode = Mock()
    m.phase_exit(NS(phase="decode"), ExitMode.RETIRE)
    m.arena.close.assert_called_once()
    assert m._dp8_arena is m._dp8_bundle is m._dp8_prefill_kda_state is None


@pytest.mark.parametrize("stage", ["build", "refill"])
def test_bind_rollback(manager, stage):
    m = manager
    decode, pools, head = Owner.state_manager, Owner.layer_pools, m.model.lm_head
    op = getattr(m, stage)
    original = op.side_effect
    op.side_effect = RuntimeError(stage)
    with pytest.raises(RuntimeError, match=stage):
        m._bind_dp8_prefill()
    assert not m.arena.is_mapped and not m._dp8_active
    assert Owner.state_manager is decode and Owner.layer_pools is pools
    assert m.model.lm_head is head and decode.has_sequence_state_item(31)
    assert m.arena.close.call_count == int(stage == "build")
    op.side_effect = original
    m._bind_dp8_prefill()
    m._restore_decode_bindings()


def test_failure_restores_decode(manager):
    m = manager
    head = m.model.lm_head
    original = Owner.state_manager
    m._init_streamed_sp8_prefill.side_effect = RuntimeError("ingress")
    with pytest.raises(RuntimeError, match="ingress"):
        m._enter_prefill()
    assert m.model.lm_head is head and Owner.state_manager is original
    assert not m._dp8_active


def test_empty_rank_visits_every_expert_layer(manager):
    m = manager
    calls = []

    class Moe:
        experts = ()
        attn_tp_size = 8

        def __call__(self, x):
            assert x.shape == (0, 4) and x.dtype == torch.bfloat16
            calls.append((self, self._streamed_sp8_local_rows_pad))

    moes = [Moe() for _ in range(92)]
    m.model.model.layers.extend(NS(block_sparse_moe=moe) for moe in moes)
    m._enter_prefill()
    m.set_streamed_sp8_local_rows_pad(5)
    assert all(moe._streamed_sp8_local_rows_pad == 5 for moe in moes)
    m.run_streamed_sp8_empty_prefill_pass(7)
    assert calls == [(moe, 7) for moe in moes]
    assert all(moe._streamed_sp8_local_rows_pad is None for moe in moes)
    m._enter_decoding()
    assert all(moe.attn_tp_size == 8 for moe in moes)


def test_both_geometries_in_one_prewarm(manager, monkeypatch):
    m = manager
    m._enter_prefill()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    m._dsa_prewarm_deployment = lambda buckets: None
    seen = []

    def entries(module, template, cap, **_kwargs):
        seen.append((module.num_heads, template.recurrent_pool.shape[1]))
        return [warm.PrewarmEntry("kda", lambda: None)]

    monkeypatch.setattr(warm, "kda_prefill_entries", entries)
    monkeypatch.setattr(warm, "row_kernel_entries", lambda *args: [])
    monkeypatch.setattr(warm, "mla_kv_write_entries", lambda *args: [])

    def warmup(model, config, **kwargs):
        assert kwargs["attn_tp_size"] == 8
        assert kwargs["prefill_entries"][0].name == "dp8/kda"
        seen.append((model.model.layers[0].self_attn.module.num_heads,
                     Owner.state_manager.config.num_heads))

    monkeypatch.setattr(warm, "prewarm_k3_triton_kernels", warmup)
    m._prewarm_triton_kernels()
    assert seen == [(96, 96), (12, 12)]
    assert Owner.state_manager.config.num_heads == 96
    m._enter_decoding()


def test_grouped_rows(manager):
    manager.engine_config.Module_Batching_Config = NS(
        k3_prefill_grouped_chunk_rows=32_768, prefill_micro_batch_token_cap=65_536,
    )
    assert manager._prefill_grouped_chunk_rows == 65_536
    manager._dp8_prefill = False
    assert manager._prefill_grouped_chunk_rows == 32_768
