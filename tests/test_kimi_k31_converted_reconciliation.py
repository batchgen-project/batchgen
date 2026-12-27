"""CPU header-only checks of pre-converted Kimi weights and server wiring."""

import ast
import json
import logging
from pathlib import Path
import struct
from types import SimpleNamespace as NS

import pytest
import torch

from tests.test_kimi_k31_tensor_map import _K31Config
from batchgen.models.moonshotai.kimi_linear.k3 import tensor_map as tm
from batchgen.models.weight_reconciler import read_converted_ckpt_headers

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "language_model.model.layers.1.block_sparse_moe.experts.0."


@pytest.fixture(autouse=True)
def no_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Reconciliation must only read CPU metadata")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "empty_cache", forbidden)
    monkeypatch.setattr(tm.mxfp4_layout, "K3_ROUTED_EXPERTS_MARLIN", True)


@pytest.fixture
def cfg():
    result = _K31Config(num_hidden_layers=4, n_routed_experts=2,
                       moe_intermediate_size=64, routed_expert_hidden_size=128)
    result.linear_attn_config.update(kda_layers=[1, 2, 3], full_attn_layers=[4])
    result.dsa_config["dsa_layers"] = [4]
    return result


def records(cfg, marlin):
    spec = tm.k3_reconcile_spec(cfg, ignored_count=0, ignored_bytes=0)
    tensors = dict(spec.skeleton)
    for name, entry in spec.name_map.items():
        module = entry["module_key"].rstrip("0123456789_")
        key = entry["tensor_key"]
        tensors[name] = (spec.module_shapes[module][key],
                        spec.tensor_dtypes.get(module, {}).get(key, spec.weight_dtypes[module]))
    # Independent declarations for K=128, N=64 (gate/up) and K=64, N=128 (down).
    raw = {"w1": ([64, 64], [64, 4]), "w3": ([64, 64], [64, 4]),
           "w2": ([128, 32], [128, 2])}
    packed = {"w1": ([8, 128], [4, 64]), "w3": ([8, 128], [4, 64]),
              "w2": ([4, 256], [2, 128])}
    for layer in (1, 2, 3):
        for expert in (0, 1):
            for projection, (weight, scale) in (packed if marlin else raw).items():
                base = f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}.{projection}"
                tensors[base + ".weight_packed"] = (weight, torch.int32 if marlin else torch.uint8)
                tensors[base + ".weight_scale"] = (scale, torch.uint8)
    result = {}
    for name, (shape, dtype) in tensors.items():
        size = torch.empty((), dtype=dtype).element_size()
        for dim in shape:
            size *= dim
        result[name] = dict(shape=list(shape), dtype=str(dtype).removeprefix("torch."), byte_size=size)
    return result


def write_converted(path, state):
    path.mkdir(exist_ok=True)
    items = list(state.items())
    for i in range(2):
        (path / f"shard-{i}.json").write_text(json.dumps({"state_dict": dict(items[i::2])}))
    return str(path)


def write_hf_headers(path, state):
    # The reader consumes headers only; no model payload is needed for this test.
    offset, header = 0, {}
    dtypes = {"int32": "I32", "uint8": "U8", "bfloat16": "BF16", "float32": "F32"}
    for name, meta in state.items():
        end = offset + meta["byte_size"]
        header[name] = dict(shape=meta["shape"], dtype=dtypes[meta["dtype"]], data_offsets=[offset, end])
        offset = end
    payload = json.dumps(header).encode()
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(payload)) + payload)


def reconcile(path, cfg, converted=None):
    return tm.reconcile_k3_checkpoint(str(path), cfg, converted_ckpt_dir=converted,
                                      ignored_count=0, ignored_bytes=0)


def test_preconverted_marlin_passes_without_hf_shards(tmp_path, cfg):
    converted = write_converted(tmp_path / "converted_ckpt_marlin", records(cfg, True))
    report = reconcile(tmp_path, cfg, converted)
    assert report.ok and not report.skipped, report.render()
    assert report.n_checkpoint == len(records(cfg, True))
    # Reconciliation must not change the raw-byte GPU ring view declarations.
    assert tm.k3_module_shapes(cfg)[0]["routed_expert"]["w1.weight_packed"] == [64, 64]


@pytest.mark.parametrize("raw_shards_present", [False, True])
def test_preconverted_raw_uint8_fails_with_reconversion_instruction(tmp_path, cfg, raw_shards_present):
    state = records(cfg, False)
    converted = write_converted(tmp_path / "converted_ckpt", state)
    if raw_shards_present:
        write_hf_headers(tmp_path, state)
    with pytest.raises(ValueError, match="raw uint8.*K3_ROUTED_EXPERTS_MARLIN=True.*Reconvert.*--converted-ckpt-dir"):
        reconcile(tmp_path, cfg, converted)


@pytest.mark.parametrize("key", ["w1.weight_packed", "w2.weight_packed", "w3.weight_packed",
                                 "w1.weight_scale", "w2.weight_scale", "w3.weight_scale"])
def test_marlin_byte_neutral_transpose_is_rejected(tmp_path, cfg, key):
    state = records(cfg, True)
    state[PREFIX + key]["shape"].reverse()
    converted = write_converted(tmp_path / "converted_ckpt_marlin", state)
    report = reconcile(tmp_path, cfg, converted)
    assert not report.ok and report.counts["tensor_mismatch"] == 1


def test_normal_hf_headers_still_pass_before_conversion(tmp_path, cfg):
    write_hf_headers(tmp_path, records(cfg, False))
    report = reconcile(tmp_path, cfg)
    assert report.ok and not report.skipped, report.render()


def test_marlin_scale_dtype_is_checked_even_when_bytes_match(tmp_path, cfg):
    state = records(cfg, True)
    record = state[PREFIX + "w1.weight_scale"]
    record.update(dtype="int32", shape=[1, 64])
    converted = write_converted(tmp_path / "converted_ckpt_marlin", state)
    report = reconcile(tmp_path, cfg, converted)
    assert not report.ok and report.counts["tensor_mismatch"] == 1


def test_raw_converted_passes_only_when_marlin_is_disabled(tmp_path, cfg, monkeypatch):
    monkeypatch.setattr(tm.mxfp4_layout, "K3_ROUTED_EXPERTS_MARLIN", False)
    converted = write_converted(tmp_path / "converted_ckpt", records(cfg, False))
    assert reconcile(tmp_path, cfg, converted).ok


def _native_records(cfg):
    state = records(cfg, False)
    for name, meta in state.items():
        if ".w2.weight_packed" in name or ".w2.weight_scale" in name:
            meta["shape"] = list(reversed(meta["shape"]))
    return state


def test_preconverted_native_passes_with_transposed_w2(tmp_path, cfg):
    converted = write_converted(tmp_path / "converted_ckpt_native", _native_records(cfg))
    tm.mxfp4_layout.write_expert_layout_sidecar(converted, "native")
    report = reconcile(tmp_path, cfg, converted)
    assert report.ok and not report.skipped, report.render()
    assert tm.k3_module_shapes(cfg)[0]["routed_expert"]["w2.weight_packed"] == [128, 32]


def test_preconverted_native_rejects_untransposed_w2(tmp_path, cfg):
    converted = write_converted(tmp_path / "converted_ckpt_native", records(cfg, False))
    tm.mxfp4_layout.write_expert_layout_sidecar(converted, "native")
    report = reconcile(tmp_path, cfg, converted)
    assert not report.ok and report.counts["tensor_mismatch"] > 0


def test_preconverted_native_rejects_marlin_int32(tmp_path, cfg):
    converted = write_converted(tmp_path / "converted_ckpt_native", records(cfg, True))
    tm.mxfp4_layout.write_expert_layout_sidecar(converted, "native")
    with pytest.raises(ValueError, match="layout='native'"):
        reconcile(tmp_path, cfg, converted)


def test_reservation_works_with_only_sidecars_and_hf_index(tmp_path, cfg):
    state = records(cfg, True)
    converted = write_converted(tmp_path / "converted_ckpt_marlin", state)
    size = sum(meta["byte_size"] for meta in state.values())
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": size}, "weight_map": {name: f"shard-{i % 2}.safetensors"
                                                           for i, name in enumerate(state)}}))
    assert tm.k3_shm_byte_size(str(tmp_path)) == size + 2 * 4096
    assert tm.k3_shm_byte_size(str(tmp_path), converted) == size + 2 * 4096
    assert read_converted_ckpt_headers(converted).total_bytes == size


def test_parameter_server_passes_converted_source_to_both_gates(tmp_path, cfg, monkeypatch):
    converted = write_converted(tmp_path / "converted_ckpt_marlin", records(cfg, True))
    source = ROOT / "batchgen/models/moonshotai/kimi_linear/kimi_parameter_server.py"
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KimiLinear_Parameter_Server")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ("_parse_state_dict_k3", "_shm_byte_size")]
    ns = dict(__package__="batchgen.models.moonshotai.kimi_linear", logging=logging)
    exec(compile(ast.Module(body=methods, type_ignores=[]), str(source), "exec"), ns)
    obj = NS(cache_dir=str(tmp_path), converted_ckpt_dir=converted, model_config=cfg, family="kimi_k3")
    real_reconcile = tm.reconcile_k3_checkpoint

    def check(*args, **kwargs):
        assert kwargs["converted_ckpt_dir"] == converted and kwargs["use_shard_headers"]
        return real_reconcile(*args, **kwargs, ignored_count=0, ignored_bytes=0)

    monkeypatch.setattr(tm, "reconcile_k3_checkpoint", check)
    ns["_parse_state_dict_k3"](obj)
    assert len(obj.state_dict_name_map) > 0
    assert ns["_shm_byte_size"](obj) == tm.k3_shm_byte_size(str(tmp_path), converted)
