"""CPU contracts for publication with converted shards and no raw payloads."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as ps
from batchgen.models.hy.hy_v4.convert_checkpoint import convert_checkpoint
from batchgen.models.hy.hy_v4.hy_v4_native import PublishedWeights
from batchgen.models.hy.hy_v4.hy_v4_publication import build_publication_manifest
from batchgen.models.hy.hy_v4.weight_map import GROUP_DFLY, _DFLY_FIXED, _DFLY_PER_LAYER, classify
from batchgen.speculative.algorithms.mtp import HyV4DflyConfig, HyV4DflyHead

from .test_hy_v4_native_publication import _emit_fixture
from .test_hy_v4_parameter_server import _write_index

_DFLY_SHARD = "model-00245-of-00245.safetensors"
_DFLY_NORM = "model.dfly_layers.final_norm.weight"


@pytest.fixture(autouse=True)
def forbid_cuda(monkeypatch):
    def unexpected_cuda(*args, **kwargs):
        pytest.fail("preconverted publication must not initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected_cuda)


def _add_dfly(checkpoint, *, split=False, sink_dtype=torch.bfloat16):
    directory, config, index = checkpoint
    config.dfly_config["dfly_num_hidden_layers"] = 5
    hf = json.loads((directory / "config.json").read_text())
    hf["dfly_num_hidden_layers"] = 5
    (directory / "config.json").write_text(json.dumps(hf))
    # Use the consuming head's parameters as real checkpoint shapes. The
    # target skeleton deliberately has no DFly submodule.
    dimensions = (
        "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "q_lora_rank", "kv_lora_rank",
        "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
    )
    head_config = HyV4DflyConfig(
        **{name: getattr(config, name) for name in dimensions},
        head_dim=config.qk_head_dim, dfly_mask_token_id=0,
        hidden_correction_intermediate_size=config.hidden_size,
    )
    with torch.device("meta"):
        head = HyV4DflyHead(head_config)
    dfly = {}
    for i, (key, param) in enumerate(head.named_parameters()):
        name = "model.dfly_layers." + key.removeprefix("layers.")
        dtype = sink_dtype if name.endswith("learnable_sink_param") else torch.bfloat16
        dfly[name] = torch.full(param.shape, (i % 11) / 16, dtype=dtype)
    assert len(dfly) == 82

    # Remove the deferred placeholder in the base fixture before assigning the
    # complete bundle to its own indexed shard (or to two arbitrary shards).
    for shard in sorted(set(index.values())):
        tensors = load_file(directory / shard)
        tensors = {name: tensor for name, tensor in tensors.items() if classify(name)[0] != GROUP_DFLY}
        save_file(tensors, directory / shard)
    for name in list(index):
        if classify(name)[0] == GROUP_DFLY:
            del index[name]
    shards = ["draft-a.safetensors", "draft-b.safetensors"] if split else [_DFLY_SHARD]
    for i, shard in enumerate(shards):
        tensors = dict(list(dfly.items())[i::len(shards)])
        save_file(tensors, directory / shard)
        index.update(dict.fromkeys(tensors, shard))
    _write_index(directory, index)
    return dfly


def _remove_raw(checkpoint):
    directory, _, index = checkpoint
    for name in set(index.values()):
        (directory / name).unlink()


@pytest.fixture(params=[torch.bfloat16, torch.float32], ids=["bf16-sinks", "fp32-sinks"])
def preconverted(tiny_publication, tmp_path, request):
    _add_dfly(tiny_publication, sink_dtype=request.param)
    directory, config, _ = tiny_publication
    expected = {
        load: build_publication_manifest(directory, config, load_dfly=load)
        for load in (False, True)
    }
    converted = tmp_path / "converted"
    _emit_fixture(converted, expected[True])
    _remove_raw(tiny_publication)
    return directory, config, converted, expected


@pytest.mark.parametrize("dfly_on_disk", [False, True])
@pytest.mark.parametrize("load_dfly", [False, True])
def test_preconverted_dfly_selection(preconverted, dfly_on_disk, load_dfly):
    directory, config, converted, expected = preconverted
    if not dfly_on_disk:
        for suffix in (".bin", ".json"):
            (converted / _DFLY_SHARD).with_suffix(suffix).unlink()
    if load_dfly and not dfly_on_disk:
        with pytest.raises(FileNotFoundError, match="model-00245-of-00245.json"):
            build_publication_manifest(directory, config, True, converted)
        return
    manifest = build_publication_manifest(directory, config, load_dfly, converted)
    assert manifest == expected[load_dfly]
    assert manifest.name_map == expected[load_dfly].name_map
    assert manifest.reservation_bytes == expected[load_dfly].reservation_bytes
    dfly_records = {
        name: record for shard in manifest.shards for name, record in shard.records.items()
        if name.startswith("model.dfly_layers.")
    }
    assert len(dfly_records) == (82 if load_dfly else 0)
    # Native publication routes records absent from name_map to the resident
    # dictionary. Adding DFly to name_map would incorrectly make it module-only.
    assert not dfly_records.keys() & manifest.name_map.keys()
    assert all(record.module_key is None for record in dfly_records.values())
    assert any(shard.source_path.name == _DFLY_SHARD for shard in manifest.shards) == load_dfly
    manifest.validate_converted(converted)


def test_dfly_shards_follow_index_not_release_shard_number(tiny_publication, tmp_path):
    _add_dfly(tiny_publication, split=True)
    directory, config, _ = tiny_publication
    expected = build_publication_manifest(directory, config, load_dfly=True)
    converted = tmp_path / "converted"
    _emit_fixture(converted, expected)
    _remove_raw(tiny_publication)
    assert build_publication_manifest(directory, config, True, converted) == expected


def _edit_record(converted, manifest, name, mutation):
    shard = next(shard for shard in manifest.shards if name in shard.records)
    path = converted / shard.json_name
    data = json.loads(path.read_text())
    mutation(data, name)
    path.write_text(json.dumps(data))


@pytest.mark.parametrize("name", [
    "model.norm.weight", "expert_1_0.gate_proj.weight",
    "routed_expert_1_0.gate_proj.weight", "attn_0.q_a_proj.weight", _DFLY_NORM,
])
@pytest.mark.parametrize("mutation, message", [
    (lambda data, name: data["state_dict"].pop(name), "missing record"),
    (lambda data, name: data["state_dict"][name].update(shape=[1]), "converted publication record"),
    (lambda data, name: data["state_dict"][name].update(dtype="float16"), "dtype mismatch"),
    (lambda data, name: data["state_dict"][name].update(offset=1), "converted publication record"),
    (lambda data, name: data["state_dict"][name].update(offset=-2), "converted publication record"),
    (lambda data, name: data["state_dict"][name].update(offset=data["total_byte_size"]), "converted publication record"),
    (lambda data, name: data["state_dict"][name].update(byte_size=data["total_byte_size"] + 2), "converted publication record"),
])
def test_preconverted_rejects_corrupt_records(preconverted, name, mutation, message):
    directory, config, converted, expected = preconverted
    _edit_record(converted, expected[True], name, mutation)
    with pytest.raises(ValueError, match=message):
        build_publication_manifest(directory, config, True, converted)


@pytest.mark.parametrize("mutation, message", [
    (lambda data, name: data.update(file_name="other.bin"), "invalid payload metadata"),
    (lambda data, name: data.update(total_byte_size=data["total_byte_size"] + 4), "invalid payload metadata"),
    (lambda data, name: data.update(state_dict=[]), "invalid payload metadata"),
    (lambda data, name: data["state_dict"].update(unknown=data["state_dict"][name]), "unknown record"),
    (lambda data, name: data["state_dict"][name].update(offset=True), "converted publication record"),
    (lambda data, name: data["state_dict"][name].update(shape=[True]), "converted publication record"),
])
def test_preconverted_rejects_corrupt_metadata(preconverted, mutation, message):
    directory, config, converted, expected = preconverted
    _edit_record(converted, expected[True], "model.norm.weight", mutation)
    with pytest.raises(ValueError, match=message):
        build_publication_manifest(directory, config, True, converted)


@pytest.mark.parametrize("suffix", [".bin", ".json"])
@pytest.mark.parametrize("dfly", [False, True])
def test_preconverted_missing_required_files(preconverted, suffix, dfly):
    directory, config, converted, expected = preconverted
    shard = next(shard for shard in expected[True].shards if (shard.source_path.name == _DFLY_SHARD) == dfly)
    path = (converted / shard.json_name).with_suffix(suffix)
    path.unlink()
    with pytest.raises(FileNotFoundError, match=path.name):
        build_publication_manifest(directory, config, True, converted)


@pytest.mark.parametrize("size_delta", [-1, 1])
def test_preconverted_rejects_wrong_bin_size(preconverted, size_delta):
    directory, config, converted, expected = preconverted
    shard = expected[True].shards[0]
    with (converted / shard.bin_name).open("r+b") as stream:
        stream.truncate(shard.byte_size + size_delta)
    with pytest.raises(ValueError, match="converted payload .* bytes, expected"):
        build_publication_manifest(directory, config, True, converted)


def test_disabled_dfly_shard_is_not_inspected(preconverted):
    directory, config, converted, expected = preconverted
    (converted / _DFLY_SHARD).with_suffix(".json").write_text("invalid JSON")
    (converted / _DFLY_SHARD).with_suffix(".bin").unlink()
    assert build_publication_manifest(directory, config, False, converted) == expected[False]


def test_preconverted_rejects_inconsistent_indexer_alias_dtype(preconverted):
    directory, config, converted, expected = preconverted
    _edit_record(converted, expected[True], "indexer_0.k_norm.weight",
                 lambda data, name: data["state_dict"][name].update(dtype="float32"))
    with pytest.raises(ValueError, match="inconsistent alias dtypes"):
        build_publication_manifest(directory, config, True, converted)


def test_preconverted_requires_every_dfly_index_entry(preconverted):
    directory, config, converted, _ = preconverted
    path = directory / "model.safetensors.index.json"
    data = json.loads(path.read_text())
    del data["weight_map"][_DFLY_NORM]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="missing 1 required text tensors"):
        build_publication_manifest(directory, config, True, converted)


def test_preconverted_main_sink_requires_fp32(preconverted):
    directory, config, converted, expected = preconverted
    _edit_record(converted, expected[True], "attn_0.learnable_sink_param",
                 lambda data, name: data["state_dict"][name].update(dtype="bfloat16"))
    with pytest.raises(ValueError, match="expected float32"):
        build_publication_manifest(directory, config, True, converted)


def test_preconverted_validates_index_and_skeleton(preconverted, monkeypatch):
    from batchgen.models.hy.hy_v4 import hy_v4_publication as publication

    directory, config, converted, _ = preconverted
    skeleton = ps._build_skeleton(config)
    skeleton.register_parameter("missing_weight", torch.nn.Parameter(torch.empty(1, device="meta")))
    monkeypatch.setattr(publication, "_build_skeleton", lambda _: skeleton)
    with pytest.raises(ValueError, match="checkpoint misses skeleton parameters.*missing_weight"):
        build_publication_manifest(directory, config, True, converted)
    _write_index(directory, {})
    with pytest.raises(ValueError, match="requires a nonempty weight_map"):
        build_publication_manifest(directory, config, True, converted)


def test_preconverted_rejects_duplicate_json_keys(preconverted):
    directory, config, converted, expected = preconverted
    shard = expected[True].shards[0]
    path = converted / shard.json_name
    name, record = next(iter(shard.metadata()["state_dict"].items()))
    duplicate = json.dumps({name: record})[1:-1]
    path.write_text(path.read_text().replace('"state_dict": {', f'"state_dict": {{{duplicate}, ', 1))
    with pytest.raises(ValueError, match="duplicate JSON key"):
        build_publication_manifest(directory, config, True, converted)


@pytest.mark.parametrize("converted_state", ["none", "absent", "empty", "incomplete"])
def test_raw_missing_requires_complete_converted_publication(tiny_publication, tmp_path, converted_state):
    directory, config, index = tiny_publication
    converted = tmp_path / "converted"
    if converted_state == "empty":
        converted.mkdir()
    elif converted_state == "incomplete":
        manifest = build_publication_manifest(directory, config)
        _emit_fixture(converted, manifest)
        (converted / manifest.shards[0].json_name).unlink()
    (directory / next(iter(index.values()))).unlink()
    with pytest.raises(FileNotFoundError, match="HY4 (checkpoint shard|converted publication metadata)"):
        build_publication_manifest(
            directory, config, converted_ckpt_dir=None if converted_state == "none" else converted,
        )


def test_complete_raw_checkpoint_keeps_header_validation(tiny_publication, tmp_path):
    directory, config, index = tiny_publication
    converted = tmp_path / "converted"
    expected = build_publication_manifest(directory, config)
    _emit_fixture(converted, expected)
    # Complete raw input remains authoritative even when sidecars are missing.
    (converted / expected.shards[0].json_name).unlink()
    assert build_publication_manifest(directory, config, converted_ckpt_dir=converted) == expected
    path = directory / index["model.norm.weight"]
    tensors = load_file(path)
    tensors["model.norm.weight"] = tensors["model.norm.weight"].float()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="expected BF16, got F32"):
        build_publication_manifest(directory, config, converted_ckpt_dir=converted)


@pytest.mark.parametrize("load_dfly, dfly_on_disk", [(False, False), (False, True), (True, True)])
def test_preconverted_native_init_and_leases(full_publication, tmp_path, monkeypatch, load_dfly, dfly_on_disk):
    dfly = _add_dfly(full_publication)
    directory, config, _ = full_publication
    expected = build_publication_manifest(directory, config, load_dfly=load_dfly)
    converted = tmp_path / "converted"
    convert_checkpoint(directory, converted, workers=1, load_dfly=dfly_on_disk)
    _remove_raw(full_publication)
    calls = []
    resident, modules = {}, {}

    class Owner:
        def __init__(self, *args):
            pass

        def Init(self, *args):
            calls.append(args)
            _, _, reserve, path, name_map, files, unused = args
            assert reserve == expected.reservation_bytes
            assert path == str(converted) and unused == []
            assert name_map == expected.name_map
            assert files == [shard.json_name for shard in expected.shards]
            for filename in files:
                metadata = json.loads((converted / filename).read_text())
                payload = bytearray((converted / metadata["file_name"]).read_bytes())
                for name, entry in metadata["state_dict"].items():
                    tensor = torch.frombuffer(
                        payload, dtype=getattr(torch, entry["dtype"]), offset=entry["offset"],
                        count=entry["byte_size"] // torch.empty((), dtype=getattr(torch, entry["dtype"])).element_size(),
                    ).reshape(entry["shape"])
                    if name in name_map:
                        mapping = name_map[name]
                        modules.setdefault(mapping["module_key"], {})[mapping["tensor_key"]] = tensor
                    else:
                        resident[name] = tensor

        def get_skeleton_state_dict(self):
            return resident

    def forbidden(*args, **kwargs):
        pytest.fail("preconverted Init must not read or convert raw shards")

    monkeypatch.setattr(ps, "safe_open", forbidden)
    monkeypatch.setattr("batchgen.models.hy.hy_v4.convert_checkpoint.convert_checkpoint", forbidden)
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", SimpleNamespace(
        core_engine=SimpleNamespace(Parameter_Server=Owner),
    ))
    server = ps.HyV4NativeParameterServer("tencent/Hy4", directory, converted, False, False, load_dfly=load_dfly)
    labels = server.Init()
    assert server.Init() == labels and len(calls) == 1
    published = PublishedWeights(SimpleNamespace(get_tensor=modules.__getitem__), resident, load_dfly=load_dfly)
    assert server.parameter_server.get_skeleton_state_dict() is resident
    torch.testing.assert_close(
        published.get_weights("expert_1_0")["gate_proj.weight"],
        published.get_weights("routed_expert_1_0")["gate_proj.weight"],
    )
    assert {name for name in resident if name.startswith("model.dfly_layers.")} == (dfly.keys() if load_dfly else set())
    if load_dfly:
        for name, tensor in published.get_weights("dfly").items():
            torch.testing.assert_close(tensor, dfly[name], rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["dfly_json", "dfly_bin", "record"])
def test_preconverted_init_validates_before_native_allocation(full_publication, tmp_path, monkeypatch, failure):
    _add_dfly(full_publication)
    directory, config, _ = full_publication
    manifest = build_publication_manifest(directory, config, load_dfly=True)
    converted = tmp_path / "converted"
    _emit_fixture(converted, manifest)
    _remove_raw(full_publication)
    if failure.startswith("dfly_"):
        (converted / _DFLY_SHARD).with_suffix("." + failure.removeprefix("dfly_")).unlink()
    else:
        _edit_record(converted, manifest, _DFLY_NORM,
                     lambda data, name: data["state_dict"].pop(name))

    def unexpected_owner(*args, **kwargs):
        pytest.fail("invalid converted publication must fail before native allocation")

    monkeypatch.setattr(ps, "NativeParameterServer", unexpected_owner)
    server = ps.HyV4NativeParameterServer("tencent/Hy4", directory, converted, False, False, load_dfly=True)
    with pytest.raises((FileNotFoundError, ValueError), match="missing"):
        server.Init()
    assert server.parameter_server is None and server._labels is None


@pytest.mark.parametrize("name", [
    *[f"model.dfly_layers.{i}.{suffix}" for i in range(5)
      for suffix in _DFLY_PER_LAYER],
    *_DFLY_FIXED,
])
def test_preconverted_rejects_every_wrong_dfly_shape(preconverted, name):
    directory, config, converted, expected = preconverted
    _edit_record(converted, expected[True], name,
                 lambda data, key: data["state_dict"][key].update(shape=[1, 1, 1]))
    with pytest.raises(ValueError, match="converted publication record"):
        build_publication_manifest(directory, config, True, converted)
