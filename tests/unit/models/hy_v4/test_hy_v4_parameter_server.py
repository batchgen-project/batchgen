"""CPU tests for HY4 A49B's indexed checkpoint and initializer."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from batchgen.get_initializer import get_initializer
from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as ps_module
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import HyV4ParameterServer
from batchgen.models.hy.hy_v4.model import HyV4ForCausalLM, HyV4IndexerProjections
from batchgen.models.hy.hy_v4.weight_map import (
    GROUP_DFLY,
    GROUP_INDEXER,
    GROUP_VIT,
    classify,
    expected_tensor_names,
)
from batchgen.models.hy.hy_v4.weights import _target_name
from batchgen.models.hy.hy_v4.wrappers import HyV4AttnWrapper, HyV4ExpertWrapper

from .test_hy_v4_config import _fresh, _tiny_cfg

_INDEX = "model.safetensors.index.json"
_NORM = "model.norm.weight"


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
            # Distinct values across the expert and gate/up dimensions.
            shards[i % 2][name] = torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape)
    weight_map = {}
    for i, shard in enumerate(shards):
        filename = f"model-{i + 1:05d}-of-00003.safetensors"
        save_file(shard, tmp_path / filename)
        weight_map.update(dict.fromkeys(shard, filename))
    _write_index(tmp_path, weight_map)
    return tmp_path, cfg, weight_map


def test_exact_partition_and_deferred_tensors_are_never_fetched(checkpoint, monkeypatch):
    directory, cfg, weight_map = checkpoint
    fetched = []
    open_shard = ps_module.safe_open

    class TrackingReader:
        def __init__(self, *args, **kwargs):
            self.reader = open_shard(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_tensor(self, name):
            fetched.append(name)
            return self.reader.get_tensor(name)

    monkeypatch.setattr(ps_module, "safe_open", TrackingReader)
    server = HyV4ParameterServer(directory, cfg)
    loaded = Counter()
    deferred = Counter()
    for name in weight_map:
        group, is_deferred = classify(name)
        (deferred if is_deferred else loaded)[group] += 1
    assert server.load_summary == {"loaded": dict(loaded), "deferred": dict(deferred)}
    assert sum(loaded.values()) + sum(deferred.values()) == len(weight_map)
    assert deferred[GROUP_DFLY] > 0 and deferred[GROUP_VIT] > 0
    text_names = {name for name in weight_map if not classify(name)[1]}
    assert len(fetched) == len(text_names)
    assert set(fetched) == text_names
    assert server.state_dict.keys() == {_target_name(name) for name in text_names}
    assert all(tensor.device.type == "cpu" for tensor in server.state_dict.values())


def test_text_only_index_can_omit_deferred_tensors(checkpoint):
    directory, cfg, weight_map = checkpoint
    text_map = {name: shard for name, shard in weight_map.items() if not classify(name)[1]}
    _write_index(directory, text_map)
    server = HyV4ParameterServer(directory, cfg)
    assert server.load_summary["deferred"] == {GROUP_DFLY: 0, GROUP_VIT: 0}
    assert sum(server.load_summary["loaded"].values()) == len(text_map)


def test_streamed_attention_and_resident_weights_match_wrapper(checkpoint):
    directory, cfg, _ = checkpoint
    server = HyV4ParameterServer(directory, cfg)
    for i, layer in enumerate(server.skeleton.model.layers):
        wrapper = HyV4AttnWrapper(layer.self_attn, i, server, None, cfg, persistent=False)
        weights = wrapper.load_weights(wrapper.module_key)
        assert weights.keys() == wrapper._streamed_names
        assert {"linear_gate.weight", "learnable_sink_param"} <= weights.keys()
        attn_path = f"model.layers.{i}.self_attn."
        for norm in ("q_a_layernorm.weight", "kv_a_layernorm.weight"):
            assert attn_path + norm in server.skeleton_state_dict
        assert all(attn_path + name not in server.skeleton_state_dict for name in weights)
    assert "model.layers.0.hc_attn_layer.hc_fn.weight" in server.skeleton_state_dict
    assert "model.layers.0.hc_mlp_layer.hc_fn.weight" in server.skeleton_state_dict
    assert "model.hc_head.hc_head_fn.weight" in server.skeleton_state_dict
    assert "model.layers.0.input_layernorm.weight" in server.skeleton_state_dict
    assert "model.layers.0.post_attention_layernorm.weight" in server.skeleton_state_dict


def test_fused_expert_views_match_shards_and_wrapper_leases(checkpoint):
    directory, cfg, weight_map = checkpoint
    server = HyV4ParameterServer(directory, cfg)
    path = "model.layers.1.mlp."
    gate_up_name, down_name = path + "experts.gate_up_proj", path + "experts.down_proj"
    gate_up = load_file(directory / weight_map[gate_up_name])[gate_up_name]
    down = load_file(directory / weight_map[down_name])[down_name]
    m, h = cfg.moe_intermediate_size, cfg.hidden_size
    for i in range(cfg.n_routed_experts):
        weights = server.get_weights(f"expert_1_{i}")
        expected = {
            "gate_proj.weight": (gate_up[i, :m], gate_up_name, (m, h)),
            "up_proj.weight": (gate_up[i, m:], gate_up_name, (m, h)),
            "down_proj.weight": (down[i], down_name, (h, m)),
        }
        assert weights.keys() == expected.keys()
        for name, (values, source, shape) in expected.items():
            assert weights[name].shape == shape
            torch.testing.assert_close(weights[name], values)
            assert (
                weights[name].untyped_storage().data_ptr()
                == server.state_dict[_target_name(source)].untyped_storage().data_ptr()
            )
    inputs = torch.ones(1, cfg.hidden_size)
    for i in (-1, 1):
        wrapper = HyV4ExpertWrapper(None, 1, i, server, None, cfg)
        weights = server.get_weights(f"expert_1_{i}")
        leased = wrapper.load_weights(wrapper.module_key)
        assert weights.keys() == {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
        assert all(leased[name] is tensor for name, tensor in weights.items())
        if i == -1:
            for name, tensor in weights.items():
                assert tensor is server.state_dict[path + "shared_" + name]
        # A real wrapper call fetches and releases the same host tensor views.
        assert wrapper(inputs).shape == inputs.shape
        released = server.get_weights(wrapper.module_key)
        assert all(released[name] is tensor for name, tensor in weights.items())
    for _ in range(2):
        with pytest.raises(KeyError, match="expert_1_3"):
            server.get_weights("expert_1_3")


def test_indexer_weights_bind_only_to_configured_full_layers(checkpoint):
    directory, cfg, weight_map = checkpoint
    server = HyV4ParameterServer(directory, cfg)
    for i in (0, 2):
        indexer = server.skeleton.model.layers[i].self_attn.indexer
        assert isinstance(indexer, HyV4IndexerProjections)
        weights = server.get_weights(f"indexer_{i}")
        assert weights.keys() == dict(indexer.named_parameters()).keys()
        assert "k_norm.bias" in weights
        for name, tensor in weights.items():
            full_name = f"model.layers.{i}.self_attn.indexer.{name}"
            assert server.skeleton_state_dict[full_name] is tensor
            torch.testing.assert_close(tensor, load_file(directory / weight_map[full_name])[full_name])
    assert not hasattr(server.skeleton.model.layers[1].self_attn, "indexer")
    with pytest.raises(KeyError, match="indexer_1"):
        server.get_weights("indexer_1")
    assert server.load_summary["loaded"][GROUP_INDEXER] == 10


def _replace_shard(directory, weight_map, name, edit):
    path = directory / weight_map[name]
    tensors = load_file(path)
    edit(tensors)
    save_file({key: value.clone() for key, value in tensors.items()}, path)
    return path


def test_unknown_tensor_in_shard_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    name = "vit.unexpected.weight"
    path = _replace_shard(directory, weight_map, _NORM, lambda tensors: tensors.update({name: torch.zeros(1)}))
    with pytest.raises(ValueError, match="unindexed or misassigned tensor") as error:
        HyV4ParameterServer(directory, cfg)
    assert name in str(error.value) and path.name in str(error.value)


def test_truncated_index_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    del weight_map[_NORM]
    _write_index(directory, weight_map)
    with pytest.raises(ValueError, match=r"missing 1 required text tensors.*model\.norm\.weight"):
        HyV4ParameterServer(directory, cfg)


def test_missing_indexed_tensor_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    deferred_name = next(name for name in weight_map if classify(name)[1])
    path = _replace_shard(directory, weight_map, deferred_name, lambda tensors: tensors.pop(deferred_name))
    with pytest.raises(ValueError, match="missing from shard") as error:
        HyV4ParameterServer(directory, cfg)
    assert deferred_name in str(error.value) and path.name in str(error.value)


def test_missing_shard_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    path = directory / weight_map[_NORM]
    path.unlink()
    with pytest.raises(FileNotFoundError, match=path.name):
        HyV4ParameterServer(directory, cfg)


def test_repeated_index_entry_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    entry = json.dumps({_NORM: weight_map[_NORM]})[1:-1]
    (directory / _INDEX).write_text('{"weight_map": {' + entry + ", " + entry + "}}", encoding="utf-8")
    with pytest.raises(ValueError, match=r"duplicate JSON key 'model\.norm\.weight'"):
        HyV4ParameterServer(directory, cfg)


def test_shape_mismatch_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    name = "model.layers.0.self_attn.indexer.k_norm.bias"
    _replace_shard(directory, weight_map, name, lambda tensors: tensors.update({name: torch.zeros(1)}))
    with pytest.raises(ValueError, match=r"shape mismatch.*indexer\.k_norm\.bias.*expected \(8,\), got \(1,\)"):
        HyV4ParameterServer(directory, cfg)


def test_indexer_tensor_on_shared_layer_is_rejected(checkpoint):
    directory, cfg, weight_map = checkpoint
    name = "model.layers.1.self_attn.indexer.k_norm.bias"
    path = _replace_shard(
        directory, weight_map, _NORM, lambda tensors: tensors.update({name: torch.zeros(cfg.index_head_dim)}),
    )
    weight_map[name] = path.name
    _write_index(directory, weight_map)
    with pytest.raises(ValueError, match="unexpected non-full-layer indexer") as error:
        HyV4ParameterServer(directory, cfg)
    assert name in str(error.value) and path.name in str(error.value)


def _initializer_args(directory):
    return SimpleNamespace(huggingface_ckpt_name="tencent/Hy4", cache_dir=directory)


def test_initializer_resolves_checkpoint_and_builds_unmaterialized_model(checkpoint):
    directory, cfg, _ = checkpoint
    cls = get_initializer("tencent/Hy4")
    assert cls is HyV4Initializer
    initializer = cls(_initializer_args(directory))
    assert initializer.checkpoint_path == directory
    assert initializer.model_config.head_dim == cfg.qk_head_dim
    assert initializer.loaded_model_config.indexer_types == cfg.indexer_types
    assert len(initializer.skeleton.model.layers) == cfg.num_hidden_layers
    assert all(param.is_meta for param in initializer.skeleton.parameters())
    assert all(buffer.is_meta for buffer in initializer.skeleton.buffers())
    assert initializer.skeleton_state_dict is initializer.parameter_server.skeleton_state_dict
    assert initializer.parameter_server.get_weights("indexer_2")["k_norm.bias"].device.type == "cpu"


def test_release_config_builds_all_layers_with_indexers_on_meta():
    cfg = HyV4Config.from_hf(_fresh())
    cfg.validate()
    skeleton = ps_module._build_skeleton(cfg)
    assert len(skeleton.model.layers) == 78
    assert [
        "full" if hasattr(layer.self_attn, "indexer") else "shared"
        for layer in skeleton.model.layers
    ] == cfg.indexer_types
    assert all(param.is_meta for param in skeleton.parameters())


def test_initializer_refuses_missing_or_invalid_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint directory does not exist"):
        HyV4Initializer(_initializer_args(tmp_path / "absent"))
    with pytest.raises(FileNotFoundError, match="config.json"):
        HyV4Initializer(_initializer_args(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "hy_v4_flash"}), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported model_type='hy_v4_flash'"):
        HyV4Initializer(_initializer_args(tmp_path))


def test_initializer_refuses_unimplemented_engine_seams(checkpoint):
    directory, _, _ = checkpoint
    initializer = HyV4Initializer(_initializer_args(directory))
    assert initializer.Init(None) == (
        None, initializer.engine_config, initializer.model_config, initializer.loaded_model_config,
    )
    assert initializer.get_server_layout() is initializer.engine_config.Basic_Config.server_layout
    assert initializer._default_engine_config() is initializer.engine_config
    assert initializer.planner.config is initializer.engine_config
    assert initializer.engine_config.Basic_Config.server_layout is not None
    for method, args in (
        ("get_cuda_graph_adapter", ()),
    ):
        with pytest.raises(NotImplementedError, match=method):
            getattr(initializer, method)(*args)


def test_parameter_server_refuses_unimplemented_checkpoint_quantization(checkpoint):
    directory, cfg, _ = checkpoint
    cfg.quantization = "fp8"
    with pytest.raises(NotImplementedError, match="checkpoint quantization='fp8' is not implemented"):
        HyV4ParameterServer(directory, cfg)
