"""Header-only K3/K3.1 image checkpoint and distributed-store tests."""

import json
import math
import struct
from pathlib import Path

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear import store_builder as store
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.k3 import tensor_map as tm
from tests.test_kimi_k31_serving_config import K31_ADDED_QUANT_IGNORE, K31_DSA_CONFIG


CONFIG = Path(tm.__file__).parents[2] / "kimi_k3/assets/config.json"
VISION_BYTES = 894_717_952
PROJ = "mm_projector.proj.2.weight"


def _config(*, k31=False, vision=True):
    # Keep the released feature dimensions. Truncate only text depth and
    # expert count so synthetic shard headers stay small.
    data = json.loads(CONFIG.read_text())
    text = data["text_config"]
    text.update(num_hidden_layers=4, num_experts=2, num_experts_per_token=2)
    text["linear_attn_config"].update(kda_layers=[1, 2, 3], full_attn_layers=[4])
    if k31:
        data["model_type"] = "kimi_k31"
        text["dsa_config"] = dict(K31_DSA_CONFIG, dsa_layers=[4])
        text["quantization_config"]["ignore"][3:3] = K31_ADDED_QUANT_IGNORE
    if not vision:
        del data["vision_config"], data["media_placeholder_token_id"]
    return KimiLinearConfig.from_hf_dict(data)


def _vision_shapes():
    shapes = {
        "vision_tower.patch_embed.proj.weight": [1024, 3, 14, 14],
        "vision_tower.patch_embed.pos_emb.weight": [64, 64, 1024],
        "vision_tower.encoder.final_layernorm.weight": [1024],
        "mm_projector.proj.0.weight": [4096, 4096],
        PROJ: [7168, 4096],
        "mm_projector.post_norm.weight": [7168],
    }
    for index in range(27):
        root = f"vision_tower.encoder.blocks.{index}."
        shapes.update({
            root + "norm0.weight": [1024],
            root + "norm1.weight": [1024],
            root + "wqkv.weight": [4608, 1024],
            root + "wo.weight": [1024, 1536],
            root + "mlp.fc0.weight": [4096, 1024],
            root + "mlp.fc1.weight": [1024, 4096],
        })
    return {name: (shape, torch.bfloat16) for name, shape in shapes.items()}


def _records(cfg):
    spec = tm.k3_reconcile_spec(cfg)
    records = {k: v for k, v in spec.skeleton.items() if k.startswith("language_model.")}
    for name, entry in spec.name_map.items():
        module = entry["module_key"].rstrip("_0123456789")
        key = entry["tensor_key"]
        dtype = spec.tensor_dtypes.get(module, {}).get(key, spec.weight_dtypes[module])
        records[name] = (spec.module_shapes[module][key], dtype)
    records.update(_vision_shapes())
    return records


def _write_headers(folder, records):
    names = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32", torch.uint8: "U8"}
    header, offset = {}, 0
    for name, (shape, dtype) in records.items():
        end = offset + math.prod(shape) * dtype.itemsize
        header[name] = dict(shape=shape, dtype=names[dtype], data_offsets=[offset, end])
        offset = end
    data = json.dumps(header).encode()
    (folder / "weights.safetensors").write_bytes(struct.pack("<Q", len(data)) + data)
    index = dict(metadata={"total_size": offset}, weight_map=dict.fromkeys(records, "weights.safetensors"))
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    return offset


def _store_plan(folder, cfg, records):
    tensors, offset = {}, 0
    for name, (shape, dtype) in records.items():
        size = math.prod(shape) * dtype.itemsize
        tensors[name] = (str(dtype).removeprefix("torch."), shape, offset, size)
        offset += size
    shard = store.ShardMetadata("model.json", "model.bin", offset, offset, "", tensors)
    return store.build_store_plan(folder, 2, 0, cfg, shards=[shard], expected_topology=(3, 2))


@pytest.mark.parametrize("k31", [False, True])
def test_configured_checkpoint_declares_every_image_tensor(tmp_path, k31):
    cfg = _config(k31=k31)
    assert cfg.vision_config == json.loads(CONFIG.read_text())["vision_config"]
    assert cfg.media_placeholder_token_id == 163605
    visual = tm.k3_vision_skeleton_declaration(cfg)
    assert visual == _vision_shapes()
    assert len(visual) == 168
    assert sum(math.prod(shape) * dtype.itemsize for shape, dtype in visual.values()) == VISION_BYTES
    spec = tm.k3_reconcile_spec(cfg)
    assert visual.items() <= spec.skeleton.items()
    assert not spec.ignore_rules
    records = _records(cfg)
    total = _write_headers(tmp_path, records)
    for use_headers in (True, False):
        result = tm.reconcile_k3_checkpoint(str(tmp_path), cfg, use_shard_headers=use_headers)
        assert result.ok, result.render()
        assert result.n_ignored == result.declared_ignored_bytes == 0
        assert result.declared_bytes == total
        assert result.n_skeleton == len(spec.skeleton)

    plan = _store_plan(tmp_path, cfg, records)
    images = [r for r in plan.replicated_records if r.ckpt_name in visual]
    assert plan.ignored_tensors == 0
    assert len(images) == 168 and sum(r.byte_size for r in images) == VISION_BYTES
    assert all(r.module_key == "__skeleton__" and r.tensor_key == r.ckpt_name for r in images)


@pytest.mark.parametrize("defect", ["missing", "extra", "transpose", "dtype"])
def test_reconciliation_and_store_refuse_wrong_vision_weights(tmp_path, defect):
    cfg = _config()
    records = _records(cfg)
    if defect == "missing":
        del records[PROJ]
    elif defect == "extra":
        records["vision_tower.unexpected"] = ([1], torch.bfloat16)
    elif defect == "transpose":
        records[PROJ] = ([4096, 7168], torch.bfloat16)
    else:
        records[PROJ] = ([7168, 4096], torch.float16)
    _write_headers(tmp_path, records)
    result = tm.reconcile_k3_checkpoint(str(tmp_path), cfg)
    assert not result.ok
    name = "vision_tower.unexpected" if defect == "extra" else PROJ
    assert any(finding.key == name for finding in result.findings)
    with pytest.raises(store.K3StoreBuilderError, match=name):
        _store_plan(tmp_path, cfg, records)


def test_text_only_config_preserves_the_legacy_partition(tmp_path):
    cfg = _config(vision=False)
    assert cfg.vision_config is cfg.media_placeholder_token_id is None
    assert not tm.k3_vision_skeleton_declaration(cfg)
    records = _records(cfg)
    total = _write_headers(tmp_path, records)
    result = tm.reconcile_k3_checkpoint(str(tmp_path), cfg)
    assert result.ok and result.declared_bytes == total
    assert result.n_ignored == 168 and result.declared_ignored_bytes == VISION_BYTES
    assert _store_plan(tmp_path, cfg, records).ignored_tensors == 168
    text_only = {k: v for k, v in records.items() if k.startswith("language_model.")}
    assert _store_plan(tmp_path, cfg, text_only).ignored_tensors == 0
    _write_headers(tmp_path, text_only)
    assert tm.reconcile_k3_checkpoint(str(tmp_path), cfg, ignored_count=0, ignored_bytes=0).ok
    assert KimiLinearConfig.from_hf_dict({"model_type": "kimi_linear"}).vision_config is None


def test_wrapper_rejects_inconsistent_media_id_or_text_width():
    config = json.loads(CONFIG.read_text())
    with pytest.raises(ValueError, match="media_placeholder_token_id"):
        KimiLinearConfig.from_hf_dict(dict(config, media_placeholder_token_id=1))
    config["text_config"]["hidden_size"] = 32
    with pytest.raises(ValueError, match="hidden_size"):
        KimiLinearConfig.from_hf_dict(config)
