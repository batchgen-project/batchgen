"""Shared pytest fixtures for HY4 A49B unit tests."""

import json

import pytest
import torch
from safetensors.torch import save_file

from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as legacy
from batchgen.models.hy.hy_v4.config import load_checkpoint_config
from batchgen.models.hy.hy_v4.model import HyV4ForCausalLM, HyV4IndexerProjections
from batchgen.models.hy.hy_v4.weight_map import GROUP_IHC, classify, expected_tensor_names
from batchgen.models.hy.hy_v4.weights import _target_name

from .test_hy_v4_config import _fresh, _tiny_cfg

_INDEX = "model.safetensors.index.json"
_VIT = "vit.embeddings.position_embedding.weight"
_DFLY = "model.dfly_layers.final_norm.weight"


def _write_index(directory, weight_map):
    (directory / _INDEX).write_text(json.dumps({"weight_map": weight_map}), encoding="utf-8")


@pytest.fixture
def checkpoint(tmp_path):
    cfg = _tiny_cfg()
    overrides = {
        "vocab_size": 23,
        "num_hidden_layers": 3,
        "num_key_value_heads": 2,
        "qk_head_dim": 16,
        "intermediate_size": 12,
        "moe_intermediate_size": 8,
        "n_routed_experts": 3,
        "num_local_experts": 3,
        "num_experts_per_tok": 2,
        "index_head_dim": 8,
        "index_n_heads": 2,
        "indexer_types": ["full", "shared", "full"],
        "layer_types": ["deepseek_sparse_attention"] * 3,
    }
    for name, value in overrides.items():
        setattr(cfg, name, value)
    cfg.dfly_config["dfly_num_hidden_layers"] = 1

    hf = _fresh()
    attention_dims = (
        "hidden_size", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim",
        "v_head_dim", "num_attention_heads",
    )
    hf["text_config"].update({name: getattr(cfg, name) for name in attention_dims})
    hf["text_config"].update(overrides, mlp_layer_types=["dense", "sparse", "sparse"])
    hf.update(cfg.dfly_config)
    (tmp_path / "config.json").write_text(json.dumps(hf), encoding="utf-8")

    model = HyV4ForCausalLM(cfg)
    for i in (0, 2):
        model.model.layers[i].self_attn.indexer = HyV4IndexerProjections(cfg)
    params = dict(model.named_parameters())
    shards = [{}, {}, {}]
    for i, name in enumerate(sorted(expected_tensor_names(cfg))):
        if classify(name)[1]:
            shards[2][name] = torch.zeros(1)
        else:
            param = params[_target_name(name)]
            shards[i % 2][name] = torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape)
    weight_map = {}
    for i, shard in enumerate(shards):
        filename = f"model-{i + 1:05d}-of-00003.safetensors"
        save_file(shard, tmp_path / filename)
        weight_map.update(dict.fromkeys(shard, filename))
    _write_index(tmp_path, weight_map)
    return tmp_path, cfg, weight_map


def _write_publication_checkpoint(directory, hf, *, full_depth):
    if full_depth:
        text = hf["text_config"]
        layers = _fresh()["text_config"]["num_hidden_layers"]
        text["num_hidden_layers"] = layers
        text["indexer_types"] = ["full"] + ["shared"] * (layers - 1)
        text["layer_types"] = ["deepseek_sparse_attention"] * layers
        text["mlp_layer_types"] = ["dense"] + ["sparse"] * (layers - 1)
    (directory / "config.json").write_text(json.dumps(hf), encoding="utf-8")
    config = load_checkpoint_config(directory)
    params = dict(legacy._build_skeleton(config).named_parameters())
    shards = [{}, {}]
    for i, name in enumerate(sorted(expected_tensor_names(config))):
        group, is_deferred = classify(name)
        if is_deferred:
            if name in (_VIT, _DFLY):
                shards[i % len(shards)][name] = torch.full((37,), -1)
            continue
        param = params[_target_name(name)]
        fp32 = (
            group == GROUP_IHC
            or name.endswith(".learnable_sink_param")
            or name.endswith(".mlp.gate.e_score_correction_bias")
        )
        dtype = torch.float32 if fp32 else torch.bfloat16
        tensor = torch.arange(param.numel(), dtype=dtype).reshape(param.shape)
        shards[i % len(shards)][name] = tensor + (i % 13)
    index = {}
    for i, tensors in enumerate(shards):
        filename = f"test-{i}.safetensors"
        save_file(tensors, directory / filename)
        index.update(dict.fromkeys(tensors, filename))
    _write_index(directory, index)
    return directory, config, index


@pytest.fixture
def tiny_publication(checkpoint, tmp_path):
    base, _, _ = checkpoint
    directory = tmp_path / "tiny"
    directory.mkdir()
    return _write_publication_checkpoint(
        directory, json.loads((base / "config.json").read_text()), full_depth=False
    )


@pytest.fixture
def full_publication(checkpoint, tmp_path):
    base, _, _ = checkpoint
    directory = tmp_path / "full"
    directory.mkdir()
    return _write_publication_checkpoint(
        directory, json.loads((base / "config.json").read_text()), full_depth=True
    )
