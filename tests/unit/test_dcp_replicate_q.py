"""The DSA decode query layout, from checkpoint rows to absorbed heads."""

import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from batchgen.ops.attention.mla.context_parallel import KVOwnership
from batchgen.models.moonshotai.kimi_linear import serving_modules as serving
from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager as Strategy,
)

try:
    from batchgen.ops.gemm.small_m_bf16 import small_m_bf16_linear
except ImportError as exc:
    logging.warning("small_m_bf16_linear unavailable in unit test environment: %s", exc)
    small_m_bf16_linear = None

pytestmark = pytest.mark.skipif(
    small_m_bf16_linear is None or not hasattr(Strategy, "_bind_dsa_query_projections"),
    reason="requires small_m_bf16 and KimiLinear replicated query projection support",
)


def _attention():
    with torch.device("meta"):
        mod = nn.Module()
        mod.num_heads, mod.qk_nope_head_dim, mod.qk_rope_head_dim = 96, 128, 64
        mod.q_head_dim, mod.kv_lora_rank, mod.q_lora_rank, mod.v_head_dim = 192, 512, 1536, 128
        # Only the hidden input to the common first projection is reduced.
        def linear(n, k):
            return nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
        mod.q_a_proj = linear(1536, 32)
        mod.q_a_layernorm = nn.Identity()
        mod.q_b_proj = linear(96 * 192, 1536)
        mod.kv_a_proj_with_mqa = linear(576, 32)
        mod.kv_a_layernorm = nn.Identity()
        mod.kv_b_proj = linear(96 * 256, 512)
        mod.g_proj = linear(96 * 128, 32)
        mod.o_proj = linear(32, 96 * 128)
        mod.use_output_gate = True
        mod.indexer = nn.Module()
        mod.indexer.wk = linear(128, 32)
        mod.indexer.weights_proj = linear(32, 32)
        mod.indexer.wq_b = linear(32 * 128, 1536)
    return mod


@pytest.fixture(scope="module")
def checkpoint():
    gen = torch.Generator().manual_seed(2203)
    return {
        name: torch.randn(param.shape, dtype=param.dtype, generator=gen).mul_(param.shape[1] ** -0.5)
        for name, param in _attention().named_parameters()
    }


def _load(checkpoint, rank, replicate, device="cpu"):
    manager = Strategy.__new__(Strategy)
    manager.rank = manager._attn_tp_rank = rank
    manager._attn_tp_size = 8
    manager._attn_tp_group = None
    manager._dcp_replicate_q_proj = replicate
    manager._stream_all_modules = False
    manager.engine_config = SimpleNamespace(Basic_Config=SimpleNamespace(device_torch=device))
    manager.model_config = None
    manager._decode_kv_ownership = lambda: KVOwnership(8, 64)
    manager.loaded_model_config = SimpleNamespace(num_hidden_layers=1, num_attention_heads=96,
                                                 is_kda_layer=lambda i: False,
                                                 is_dsa_layer=lambda i: True)
    manager.core_engine = SimpleNamespace(get_tensor=lambda key: checkpoint)
    attn = _attention()
    layer = SimpleNamespace(self_attn=attn)
    manager.model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    manager._load_attn_modules()
    manager._config_attn_modules()
    manager._bind_dsa_query_projections(decode=True)
    return manager, attn


def _query(attn, hidden):
    q_a, q_nope, q_pe, _ = serving._project(attn, hidden)
    absorbed, out_absorb = serving._absorb(attn, q_nope)
    query = torch.cat([absorbed, q_pe], dim=-1).unsqueeze(1)
    # The captured step takes Q from the fused [q_b_proj, indexer.wq_b] slab.
    qa = small_m_bf16_linear(q_a, attn._dsa_decode_qa_weight)
    q = qa[:, :attn._dsa_decode_qa_sizes[0]].unflatten(-1, (attn.num_heads, attn.q_head_dim))
    graph_nope, graph_pe = q.split([attn.qk_nope_head_dim, attn.qk_rope_head_dim], dim=-1)
    graph_absorbed, _ = serving._absorb(attn, graph_nope)
    graph_query = torch.cat([graph_absorbed, graph_pe], dim=-1).unsqueeze(1)
    return (query, graph_query), out_absorb


@pytest.mark.parametrize("device,batch", [
    ("cpu", 3),
    *[pytest.param("cuda", b, marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="requires CUDA for native BF16 projections"
    )) for b in (1, 8, 16, 32, 64, 128, 256, 360, 512)],
])
@torch.inference_mode()
def test_full_dsa_queries_match_sharded_projection_and_gather(checkpoint, monkeypatch, device, batch):
    rank = 3  # Exercise nonzero offsets for the prefill and returned value heads.
    checkpoint = {name: weight.to(device) for name, weight in checkpoint.items()}
    manager, attn = _load(checkpoint, rank, replicate=True, device=device)
    hidden = torch.randn(batch, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(15)).to(device)
    candidates, w_v = _query(attn, hidden)
    assert torch.equal(attn.q_b_proj.weight, checkpoint["q_b_proj.weight"])
    kv_b = checkpoint["kv_b_proj.weight"].view(96, 256, 512)
    assert torch.equal(attn._dcp_w_uk, kv_b[:, :128])
    assert torch.equal(w_v, kv_b[12 * rank:12 * (rank + 1), 128:])
    assert torch.equal(attn.g_proj.weight, checkpoint["g_proj.weight"].chunk(8)[rank])
    assert torch.equal(attn.o_proj.weight, checkpoint["o_proj.weight"].chunk(8, 1)[rank])

    local_queries = []
    for shard_rank in range(8):
        _, local = _load(checkpoint, shard_rank, replicate=False, device=device)
        assert local.num_heads == 12 and not hasattr(local, "_dcp_w_uk")
        assert torch.equal(local.q_b_proj.weight, checkpoint["q_b_proj.weight"].chunk(8)[shard_rank])
        local_queries.append(_query(local, hidden)[0])
        if shard_rank == rank:
            baseline_kv = local.kv_shard
    for candidate, shards in zip(candidates, zip(*local_queries)):
        assert candidate.shape == (batch, 1, 96, 576) and candidate.dtype == torch.bfloat16
        gather = Mock(side_effect=lambda out, x, group, _shards=shards: out.copy_(torch.cat(_shards)))
        monkeypatch.setattr(torch.distributed, "all_gather_into_tensor", gather)
        oracle = baseline_kv.gather_query(shards[rank])
        result = attn.kv_shard.gather_query(candidate)
        assert gather.call_count == 1 and result is candidate
        assert (result.float() - oracle.float()).abs().max().item() < 1e-4

    slab = attn._dsa_decode_qa_weight
    manager._bind_dsa_query_projections(decode=False)
    assert attn.num_heads == 12 and attn.q_b_proj.out_features == 12 * 192
    assert torch.equal(attn.q_b_proj.weight, checkpoint["q_b_proj.weight"].chunk(8)[rank])
    assert attn.q_b_proj.weight.untyped_storage().data_ptr() == slab.untyped_storage().data_ptr()
    assert torch.equal(attn.kv_b_proj.weight, checkpoint["kv_b_proj.weight"].chunk(8)[rank])
    manager._bind_dsa_query_projections(decode=True)
    assert attn.q_b_proj.weight.data_ptr() == slab.data_ptr() and attn.num_heads == 96


@pytest.mark.parametrize("name", ["q_b_proj.weight", "kv_b_proj.weight"])
def test_replicated_query_rejects_pre_sharded_checkpoint(checkpoint, name):
    with pytest.raises(ValueError, match=name):
        _load({**checkpoint, name: checkpoint[name].chunk(8)[0]}, 3, replicate=True)


@pytest.mark.parametrize("fail", [False, True])
def test_prewarm_sees_decode_shape_and_restores_prefill_view(checkpoint, monkeypatch, fail):
    from batchgen.models.moonshotai.kimi_linear import triton_prewarm

    manager, attn = _load(checkpoint, rank=5, replicate=True)
    manager._bind_dsa_query_projections(decode=False)
    prefill_ptr = attn.q_b_proj.weight.data_ptr()
    manager.global_rank = 5
    manager.engine_config.Basic_Config.decode_graph_buckets = [1]
    manager._dsa_prewarm_deployment = lambda buckets: None

    def inspect_weights(*args, **kwargs):
        assert attn.num_heads == 96
        assert attn.q_b_proj.weight.shape == (96 * 192, 1536)
        assert attn._dsa_decode_qa_sizes[0] == 96 * 192
        if fail:
            raise RuntimeError("test prewarm failure")
        return True

    monkeypatch.setattr(triton_prewarm, "prewarm_k3_triton_kernels", inspect_weights)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    if fail:
        with pytest.raises(RuntimeError, match="test prewarm failure"):
            manager._prewarm_triton_kernels()
    else:
        manager._prewarm_triton_kernels()
    assert attn.num_heads == 12 and attn.q_b_proj.weight.data_ptr() == prefill_ptr


@torch.inference_mode()
def test_replicated_query_load_keeps_full_num_heads_without_rebinding(checkpoint):
    """DP8 prefill skips _bind_dsa_query_projections; loaded decode attn must stay consistent."""
    manager = Strategy.__new__(Strategy)
    manager.rank = manager._attn_tp_rank = 2
    manager._attn_tp_size = 8
    manager._attn_tp_group = None
    manager._dcp_replicate_q_proj = True
    manager._stream_all_modules = False
    manager.engine_config = SimpleNamespace(Basic_Config=SimpleNamespace(device_torch="cpu"))
    manager.model_config = None
    manager._decode_kv_ownership = lambda: KVOwnership(8, 64)
    manager.loaded_model_config = SimpleNamespace(
        num_hidden_layers=1, num_attention_heads=96,
        is_kda_layer=lambda i: False, is_dsa_layer=lambda i: True,
    )
    manager.core_engine = SimpleNamespace(get_tensor=lambda key: checkpoint)
    attn = _attention()
    layer = SimpleNamespace(self_attn=attn)
    manager.model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    manager._load_attn_modules()
    manager._config_attn_modules()

    assert attn.num_heads == 96
    assert attn.num_key_value_heads == 12
    assert attn.q_b_proj.out_features == 96 * 192
    hidden = torch.randn(2, 32, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(7))
    (eager_q, graph_q), w_v = _query(attn, hidden)
    assert eager_q.shape == (2, 1, 96, 576)
    assert graph_q.shape == (2, 1, 96, 576)
    assert w_v.shape == (12, 128, 512)
