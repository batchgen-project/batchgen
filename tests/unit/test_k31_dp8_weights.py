# Copyright (c) 2025-2026 BatchGen Team
# Licensed under the Apache License, Version 2.0
"""Simulate eight TP ranks and reconstruct every DP8 parameter on CPU."""

import importlib.util
import sys
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from batchgen.models.moonshotai.kimi_linear import dp8_weights as weights
from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager as Strategy,
)
from batchgen.models.moonshotai.kimi_linear.tp_weight_sharding import (
    shard_mla_tensor, shard_shared_expert_tensor,
)
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.k3.tensor_map import (
    k3_module_shapes, k3_skeleton_declaration, k3_skeleton_key,
)


@pytest.fixture
def psm(monkeypatch):
    # Remove any partial CPU triton stubs left by earlier tests so torch meta init
    # does not try to import triton.backends.compiler from a stubbed triton package.
    for name in list(sys.modules):
        if name.startswith("triton") and getattr(sys.modules[name], "__batchgen_cpu_stub__", False):
            monkeypatch.delitem(sys.modules, name, raising=False)
    # Only the FLA constructors are needed. Keep the stubbed model local.
    monkeypatch.setitem(sys.modules, "fla.modules", NS(
        ShortConvolution=lambda hidden_size, kernel_size, activation: nn.Conv1d(
            hidden_size, hidden_size, kernel_size, groups=hidden_size, bias=False),
        FusedRMSNormGated=lambda width, **kw: nn.LayerNorm(width, bias=False),
    ))
    monkeypatch.setitem(sys.modules, "fla.ops.kda", NS(chunk_kda=None, fused_recurrent_kda=None))
    name = weights.__package__ + ".model"
    spec = importlib.util.spec_from_file_location(name, weights.__file__.replace("dp8_weights.py", "model.py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)

    cfg = KimiLinearConfig(
        model_type="kimi_k31", vocab_size=64, hidden_size=8, num_hidden_layers=2,
        num_attention_heads=96, num_key_value_heads=96, intermediate_size=32,
        mla_use_output_gate=True, q_lora_rank=8, kv_lora_rank=8, n_shared_experts=2,
        moe_intermediate_size=128, routed_expert_hidden_size=128,
        linear_attn_config=dict(num_heads=96, head_dim=128, kda_layers=[1],
                                full_attn_layers=[2], use_full_rank_gate=True),
        dsa_config=dict(dsa_layers=[2], index_topk=2048, index_num_heads=32,
                        index_head_dim=128, index_rope_dim=0, index_k_norm_type="layernorm",
                        index_topk_freq=1, index_skip_topk_offset=1),
    )
    skeleton = {k: torch.zeros(shape, dtype=dtype)
                for k, (shape, dtype) in k3_skeleton_declaration(cfg).items()}
    shapes, defaults, overrides = k3_module_shapes(cfg)
    host = {}
    for kind, idx in (("kda_attn", 0), ("attn", 1), ("shared_expert", 1)):
        host[f"{kind}_{idx}"] = {
            k: torch.full(shape, i, dtype=overrides.get(kind, {}).get(k, defaults[kind]))
            for i, (k, shape) in enumerate(shapes[kind].items())
        }
    layers = [NS(self_attn=NS()), NS(self_attn=NS(), block_sparse_moe=NS())]
    return NS(
        loaded_model_config=cfg, engine_config=NS(Basic_Config=NS(device_torch="cpu")),
        model=NS(model=NS(layers=layers, embed_tokens=NS())),
        core_engine=NS(get_tensor=host.__getitem__), skeleton_state_dict=skeleton,
        _skeleton_ckpt_key=k3_skeleton_key, _latent_projections_sharded=lambda: False,
        _lm_head_forward_pre_hook=lambda _, args: args[0][:, -1:, :],
    )


class Arena:
    device = torch.device("cpu")

    def __init__(self, cfg):
        rows = 64 * cfg.kda_num_heads * cfg.kda_head_dim
        self.offset = rows * (4 * cfg.kda_head_dim + 6 * (cfg.kda_conv_size - 1))

    def carve(self, shape, dtype):
        tensor = torch.empty(shape, dtype=dtype)
        self.offset = (self.offset + 255) // 256 * 256 + tensor.nbytes
        return tensor


def resident(psm, monkeypatch, sharded=True, replicate_q=False):
    psm._latent_projections_sharded = lambda: sharded
    psm._dcp_replicate_q_proj = replicate_q
    psm._attn_tp_head_dim, psm._attn_tp_hl = 128, 12
    psm._attn_tp_size, psm._is_k3 = 8, True
    model = psm.model
    dense, routed = model.model.layers
    moe = routed.block_sparse_moe
    expected, shards = {}, {}

    def install(owner, attr, full, split):
        module = nn.Module()
        setattr(owner, attr, module)
        for name, tensor in full.items():
            tensor.random_(0, 127)
            parts = [split(name, tensor, rank).contiguous() for rank in range(8)]
            parent = module
            *path, leaf = name.split(".")
            for key in path:
                if not hasattr(parent, key):
                    setattr(parent, key, nn.Module())
                parent = getattr(parent, key)
            setattr(parent, leaf, nn.Parameter(parts[3], requires_grad=False))
            shards[parts[3].data_ptr()] = parts
            expected[id(owner), attr, name] = tensor[:96] if name == "A_log" else tensor

    def rows(name, tensor, rank):
        return tensor.chunk(8)[rank]

    def kda(name, tensor, rank):
        psm._attn_tp_rank = rank
        return Strategy._head_shard_kda_tensor(psm, name, tensor)

    def mla(name, tensor, rank):
        if replicate_q and name == "q_b_proj.weight":
            return tensor
        return shard_mla_tensor(tensor, name, 8, rank)

    def mlp(name, tensor, rank):
        return shard_shared_expert_tensor(tensor, name, 8, rank)

    def skeleton(prefix):
        key = k3_skeleton_key(prefix + ".")
        return {k[len(key):]: v for k, v in psm.skeleton_state_dict.items() if k.startswith(key)}

    install(model.model, "embed_tokens", skeleton("model.embed_tokens"), rows)
    install(model, "lm_head", skeleton("lm_head"), rows)
    install(dense.self_attn, "module", psm.core_engine.get_tensor("kda_attn_0"), kda)
    install(routed.self_attn, "module", psm.core_engine.get_tensor("attn_1"), mla)
    install(dense, "mlp", skeleton("model.layers.0.mlp"), mlp)
    install(moe, "shared_experts", psm.core_engine.get_tensor("shared_expert_1"), mlp)
    for attr in ("routed_expert_down_proj", "routed_expert_up_proj"):
        install(moe, attr, skeleton("model.layers.1.block_sparse_moe." + attr),
                rows if sharded else lambda name, tensor, rank: tensor)

    # Use the real packed TP8 views, including the beta-to-f_a padding gap.
    for attn, fuse in ((dense.self_attn.module, weights.serving.fuse_kda_decode_projections),
                       (routed.self_attn.module, weights.serving.fuse_dsa_decode_projections)):
        attn.use_full_rank_gate = attn.use_output_gate = True
        attn.q_lora_rank = 8
        before = {name: shards[param.data_ptr()] for name, param in attn.named_parameters()}
        assert fuse(attn)
        for name, param in attn.named_parameters():
            shards[param.data_ptr()] = before[name]
    weights.serving.prepare_flashinfer_kda_conv_weight(dense.self_attn.module)

    def gather(dst, src, group):
        assert group == "tp8"
        parts = shards[src.data_ptr()]
        assert torch.equal(src, parts[3])
        torch.cat(parts, out=dst)

    monkeypatch.setattr(weights.dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(weights.dist, "all_gather_into_tensor", gather)
    return expected


def reconstruct(psm, expected):
    arena = Arena(psm.loaded_model_config)
    size = weights.dp8_arena_bytes(psm, 63)
    bundle = weights.build_dp8_prefill_bundle(psm, arena)
    assert arena.offset == size
    scratch = torch.empty(max(dst.nbytes for dst, _, axis in bundle.transfers if axis == 1),
                          dtype=torch.uint8)
    for _ in range(2):
        for dst, _, _ in bundle.transfers:
            dst.fill_(-1)
        bundle.refill("tp8", scratch)
        for owner, attr, replacement in bundle.bindings:
            for name, param in replacement.named_parameters():
                ref = expected[id(owner), attr, name]
                assert param.dtype == ref.dtype and torch.equal(param, ref), (attr, name)
                src = getattr(owner, attr).get_parameter(name)
                copied_into_slab = {
                    "f_a_proj.weight",
                    "q_a_proj.weight",
                    "kv_a_proj_with_mqa.weight",
                    "q_b_proj.weight",
                    "indexer.wk.weight",
                    "indexer.wq_b.weight",
                }
                if src.shape == ref.shape and name not in copied_into_slab:
                    assert src.data_ptr() == param.data_ptr()
    for owner, attr, replacement in bundle.bindings:
        setattr(owner, attr, replacement)


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("replicate_q", [False, True])
def test_full_weights(psm, monkeypatch, sharded, replicate_q):
    reconstruct(psm, resident(psm, monkeypatch, sharded, replicate_q))
    dense, routed = psm.model.model.layers
    kda = dense.self_attn.module
    mla = routed.self_attn.module
    assert kda.num_heads == mla.num_heads == 96
    assert kda.attn_tp_size == mla.attn_tp_size == 1
    assert kda.A_log.shape == (96,) and kda.A_log.dtype == torch.float32
    assert kda.q_conv1d.weight.dtype == kda.o_norm.weight.dtype == torch.float32
    slab = kda._kda_decode_fused_weight
    assert slab.shape == (4 * 96 * 128 + 96 + 128, 8)
    for name in ("q_proj", "k_proj", "v_proj", "g_proj", "b_proj", "f_a_proj"):
        weight = getattr(kda, name).weight
        assert weight.untyped_storage().data_ptr() == slab.data_ptr()
        assert torch.equal(weight, psm.core_engine.get_tensor("kda_attn_0")[name + ".weight"])
    assert mla.indexer.wq_b.weight.shape == (4096, 8)
    assert mla._dsa_prefill_front_weight.shape == (8 + (8 + 64) + 96 * 128 + 128, 8)
    assert mla._dsa_prefill_qa_weight.shape == (96 * 192 + 4096, 8)
    for name in ("q_a_proj", "kv_a_proj_with_mqa", "g_proj"):
        assert getattr(mla, name).weight.untyped_storage().data_ptr() == mla._dsa_prefill_front_weight.data_ptr()
    assert mla.indexer.wk.weight.untyped_storage().data_ptr() == mla._dsa_prefill_front_weight.data_ptr()
    assert mla.q_b_proj.weight.untyped_storage().data_ptr() == mla._dsa_prefill_qa_weight.data_ptr()
    assert mla.indexer.wq_b.weight.untyped_storage().data_ptr() == mla._dsa_prefill_qa_weight.data_ptr()
    assert dense.mlp._gate_up_fused.shape == (64, 8)
    moe = routed.block_sparse_moe
    assert moe.shared_experts._gate_up_fused.shape == (512, 8)
    assert moe.routed_expert_down_proj.weight.shape == (128, 8)
    assert moe.routed_expert_up_proj.weight.shape == (8, 128)
    x = psm.model.model.embed_tokens(torch.tensor([[1, 2]]))
    assert psm.model.lm_head(x).shape == (1, 1, 64)
    assert psm.model.lm_head.forward(x).shape == (1, 2, 64)


@pytest.mark.parametrize("error", ["dtype", "stride", "shape"])
def test_invalid_weights(psm, monkeypatch, error):
    resident(psm, monkeypatch)
    proj = psm.model.model.layers[1].block_sparse_moe.routed_expert_down_proj
    w = proj.weight
    bad = {"dtype": w.float(), "stride": w.T.contiguous().T, "shape": w[:1]}
    proj.weight = nn.Parameter(bad[error])
    monkeypatch.setattr(weights.dist, "all_gather_into_tensor", lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match="routed_expert_down_proj"):
        weights.build_dp8_prefill_bundle(psm, Arena(psm.loaded_model_config))


def test_full_weights_under_archer_param_init(psm, monkeypatch):
    """Server workers run config_torch_module_initializer(), collapsing newly
    constructed nn.Embedding/nn.Linear/nn.Conv1d/nn.LayerNorm params to (1,).
    The bundle must still validate against declared shapes and load all
    full-width weights cleanly."""
    for cls in (nn.Embedding, nn.Linear, nn.Conv1d, nn.LayerNorm):
        orig_init = cls.__init__

        def _wrapped(self, *args, _orig=orig_init, **kwargs):
            _orig(self, *args, **kwargs)
            for _, param in self.named_parameters(recurse=False):
                param.data = torch.zeros(1, dtype=torch.bfloat16, device=param.device)

        monkeypatch.setattr(cls, "__init__", _wrapped)

    reconstruct(psm, resident(psm, monkeypatch))
    assert psm.model.model.embed_tokens.weight.shape == (64, 8)
    assert psm.model.lm_head.weight.shape == (64, 8)
    assert psm.model.model.layers[0].self_attn.module.q_proj.weight.shape == (96 * 128, 8)
    assert psm.model.model.layers[1].self_attn.module.indexer.wq_b.weight.shape == (4096, 8)
    assert psm.model.model.layers[1].block_sparse_moe.shared_experts._gate_up_fused.shape == (512, 8)


def test_rebound_source_checked_before_first_gather(psm, monkeypatch):
    resident(psm, monkeypatch)
    bundle = weights.build_dp8_prefill_bundle(psm, Arena(psm.loaded_model_config))
    proj = psm.model.model.layers[1].block_sparse_moe.routed_expert_up_proj
    proj.weight = nn.Parameter(proj.weight.float())
    monkeypatch.setattr(weights.dist, "all_gather_into_tensor", lambda *a, **kw: pytest.fail())
    with pytest.raises(ValueError, match="routed_expert_up_proj"):
        bundle.refill("tp8", torch.empty(1 << 20, dtype=torch.uint8))


@pytest.mark.parametrize("replicate_q", [False, True])
def test_full_depth_byte_identity(psm, replicate_q):
    from pathlib import Path

    cfg = KimiLinearConfig.from_json(
        Path(weights.__file__).parents[1] / "kimi_k3" / "assets" / "config.json"
    )
    cfg.dsa_config = psm.loaded_model_config.dsa_config
    psm.loaded_model_config = cfg
    psm.model.model.layers = [NS(self_attn=NS(), block_sparse_moe=NS()) for _ in range(93)]
    psm._latent_projections_sharded = lambda: True
    psm._dcp_replicate_q_proj = replicate_q
    # All slabs are 256-aligned except A_log, whose 96 FP32 entries plus
    # alignment consume the same bytes as a 128-entry padded vector.
    h, width = 7168, 96 * 128
    state = 69 * 64 * width * (128 * 4 + 3 * 3 * 2)
    kda = 2 * ((5 * width + 96 + 128) * h + width * 128) + 4 * (13 * width + 128)
    mla = 2 * (
        (2 * width + 1536 + 576 + 128) * h
        + 2 * width * 512
        + (96 * 192 + 32 * 128) * 1536
    )
    experts = 2 * h * (3 * 6144 + 2 * 3584)
    skeleton = 2 * h * (2 * 163840 + 3 * 33792)
    assert weights.dp8_arena_bytes(psm, 63) == state + 69 * kda + 24 * mla + 92 * experts + skeleton
