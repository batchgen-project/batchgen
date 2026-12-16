"""Exercise the HY4 publication contract with CPU checkpoint and native doubles."""

import json
import sys
from collections import Counter
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from batchgen.models.hy.hy_v4 import hy_v4_parameter_server as legacy
from batchgen.models.hy.hy_v4.config import load_checkpoint_config
from batchgen.models.hy.hy_v4.hy_v4_initializer import HyV4Initializer
from batchgen.models.hy.hy_v4.hy_v4_native import PublishedWeights, initialize_engine
from batchgen.models.hy.hy_v4.hy_v4_parameter_server import HyV4NativeParameterServer
from batchgen.models.hy.hy_v4.hy_v4_publication import (
    Extent,
    TensorRange,
    _view_range,
    build_publication_manifest,
)
from batchgen.models.hy.hy_v4.weight_map import GROUP_IHC, classify, expected_tensor_names
from batchgen.models.hy.hy_v4.weights import _target_name

from .test_hy_v4_config import _fresh
from .test_hy_v4_parameter_server import _initializer_args, _write_index

_GATE_UP = "model.layers.1.mlp.experts.gate_up_proj"
_DOWN = "model.layers.1.mlp.experts.down_proj"
_SINK = "model.layers.0.self_attn.learnable_sink_param"
_IHC = "model.hc_head.hc_head_fn"
_NORM = "model.norm.weight"
_VIT = "vit.embeddings.position_embedding.weight"
_DFLY = "model.dfly_layers.final_norm.weight"


def _write_checkpoint(directory, hf, *, full_depth):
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
    return _write_checkpoint(directory, json.loads((base / "config.json").read_text()), full_depth=False)


@pytest.fixture
def full_publication(checkpoint, tmp_path):
    base, _, _ = checkpoint
    directory = tmp_path / "full"
    directory.mkdir()
    return _write_checkpoint(directory, json.loads((base / "config.json").read_text()), full_depth=True)


def _emit_fixture(directory, manifest):
    """Stand in for the core converter. The model code only checks this output."""
    directory.mkdir()
    for shard in manifest.shards:
        tensors = load_file(shard.source_path)
        with (directory / shard.bin_name).open("wb") as stream:
            for extent in shard.extents:
                assert stream.tell() == extent.tensor.offset
                stream.write(tensors[extent.source_name].view(torch.uint8).numpy().tobytes())
        (directory / shard.json_name).write_text(json.dumps(shard.metadata()), encoding="utf-8")


def _publishable(full_publication, tmp_path, **options):
    directory, config, _ = full_publication
    manifest = build_publication_manifest(directory, config)
    converted = tmp_path / "converted"
    _emit_fixture(converted, manifest)
    server = HyV4NativeParameterServer("tencent/Hy4", directory, converted, False, True, **options)
    return server, converted, manifest


def test_manifest_matches_legacy_leases_and_only_reads_served_headers(tiny_publication, monkeypatch):
    directory, config, index = tiny_publication
    legacy_server = legacy.HyV4ParameterServer(directory, config)
    real_open = legacy.safe_open
    headers, payloads = [], []

    class Reader:
        def __init__(self, *args, **kwargs):
            self.reader = real_open(*args, **kwargs)

        def __enter__(self):
            self.reader.__enter__()
            return self

        def __exit__(self, *args):
            return self.reader.__exit__(*args)

        def keys(self):
            return self.reader.keys()

        def get_slice(self, name):
            headers.append(name)
            return self.reader.get_slice(name)

        def get_tensor(self, name):
            payloads.append(name)
            return self.reader.get_tensor(name)

    monkeypatch.setattr(legacy, "safe_open", Reader)
    manifest = build_publication_manifest(directory, config)
    served = {name for name in index if not classify(name)[1]}
    assert set(headers) == served and len(headers) == len(served)
    assert payloads == []
    assert set(index) - served == {_VIT, _DFLY}
    assert manifest.deferred_counts == Counter(classify(name)[0] for name in set(index) - served)

    extents = [extent for shard in manifest.shards for extent in shard.extents]
    assert {extent.source_name for extent in extents} == served
    assert len(extents) == len(served)
    assert manifest.payload_bytes == sum(tensor.nbytes for tensor in legacy_server.state_dict.values())
    assert manifest.logical_record_count == (
        len(legacy_server.skeleton_state_dict) + sum(map(len, legacy_server._module_weights.values()))
    )
    assert manifest.logical_record_count > len(extents)
    seen_resident, seen_modules = set(), set()
    for shard in manifest.shards:
        raw = load_file(shard.source_path)
        for name, record in shard.records.items():
            span, source = record.tensor, record.extent.tensor
            tensor = raw[record.extent.source_name]
            offset = (span.offset - source.offset) // source.itemsize
            view = tensor.flatten()[offset:offset + span.byte_size // span.itemsize].view(span.shape)
            assert span.offset % span.itemsize == 0
            assert span.dtype == str(view.dtype).removeprefix("torch.")
            if record.module_key is None:
                assert name not in manifest.name_map
                expected = legacy_server.skeleton_state_dict[name]
                seen_resident.add(name)
            else:
                assert manifest.name_map[name] == {
                    "module_key": record.module_key, "tensor_key": record.tensor_key,
                }
                expected = legacy_server.get_weights(record.module_key)[record.tensor_key]
                seen_modules.add((record.module_key, record.tensor_key))
            torch.testing.assert_close(view, expected)
    assert seen_resident == legacy_server.skeleton_state_dict.keys()
    assert seen_modules == {
        (key, name) for key, weights in legacy_server._module_weights.items() for name in weights
    }


def test_expert_and_indexer_alias_offsets(tiny_publication):
    directory, config, _ = tiny_publication
    manifest = build_publication_manifest(directory, config)
    records = {name: record for shard in manifest.shards for name, record in shard.records.items()}
    count, m, h = config.n_routed_experts, config.moe_intermediate_size, config.hidden_size
    for j in (0, count - 1):
        prefix = f"expert_1_{j}"
        gate, up, down = (
            records[f"{prefix}.{part}_proj.weight"] for part in ("gate", "up", "down")
        )
        assert gate.extent is up.extent and gate.extent.source_name == _GATE_UP
        assert down.extent.source_name == _DOWN
        row_bytes = 2 * m * h
        assert gate.tensor.offset == gate.extent.tensor.offset + j * 2 * row_bytes
        assert up.tensor.offset == gate.tensor.offset + row_bytes
        assert down.tensor.offset == down.extent.tensor.offset + j * row_bytes
        for part, record, shape in zip(("gate", "up", "down"), (gate, up, down), ((m, h), (m, h), (h, m))):
            alias = records[f"routed_{prefix}.{part}_proj.weight"]
            assert alias.extent is record.extent
            assert alias.tensor == record.tensor
            assert record.tensor.shape == shape and record.tensor.byte_size == row_bytes
            assert record.tensor.dtype == "bfloat16"
    assert up.tensor.offset + up.tensor.byte_size == gate.extent.tensor.offset + gate.extent.tensor.byte_size
    assert down.tensor.offset + down.tensor.byte_size == down.extent.tensor.offset + down.extent.tensor.byte_size
    for part in ("gate", "up", "down"):
        name = f"{part}_proj.weight"
        shared = records[f"shared_expert_1.{name}"]
        other = records[f"expert_1_-1.{name}"]
        assert shared.extent is other.extent
        assert shared.extent.source_name == f"model.layers.1.mlp.shared_experts.{name}"
        assert shared.tensor == other.tensor == shared.extent.tensor

    for i in (0, 2):
        prefix = f"model.layers.{i}.self_attn.indexer."
        residents = {name.removeprefix(prefix): record for name, record in records.items() if name.startswith(prefix)}
        assert len(residents) == 5
        for key, resident in residents.items():
            alias = records[f"indexer_{i}.{key}"]
            assert alias.extent is resident.extent and alias.tensor == resident.tensor
    assert not any(name.startswith("indexer_1.") for name in records)
    assert records["attn_0.learnable_sink_param"].tensor.dtype == "float32"
    assert records[_target_name(_IHC)].tensor.dtype == "float32"


@pytest.mark.parametrize(
    "name, mutation, message",
    [
        (_GATE_UP, lambda t: t.flatten(), "shape mismatch"),
        (_NORM, lambda t: t.to(torch.float16), "expected BF16, got F16"),
        (_SINK, lambda t: t.to(torch.bfloat16), "expected F32, got BF16"),
        (_IHC, lambda t: t.to(torch.bfloat16), "expected F32, got BF16"),
    ],
)
def test_manifest_refuses_wrong_shape_or_dtype(tiny_publication, name, mutation, message):
    directory, config, index = tiny_publication
    path = directory / index[name]
    tensors = load_file(path)
    tensors[name] = mutation(tensors[name])
    save_file(tensors, path)
    with pytest.raises(ValueError, match=message) as error:
        build_publication_manifest(directory, config)
    assert name in str(error.value) and path.name in str(error.value)


@pytest.mark.parametrize(
    "mapped, error_type, message",
    [("missing_target", KeyError, "maps to unknown"), ("lm_head.weight", ValueError, "repeats target")],
)
def test_manifest_refuses_missing_or_duplicate_target(tiny_publication, monkeypatch, mapped, error_type, message):
    directory, config, index = tiny_publication
    # Choose a source visited after lm_head.weight in the shared shard traversal.
    name = max((index[name], name) for name in index if not classify(name)[1])[1]
    monkeypatch.setattr(legacy, "_target_name", lambda key: mapped if key == name else _target_name(key))
    with pytest.raises(error_type, match=message) as error:
        build_publication_manifest(directory, config)
    assert name in str(error.value) and index[name] in str(error.value)


@pytest.mark.parametrize(
    "patch, message",
    [
        (lambda data, name: data["state_dict"][name].update(offset=data["total_byte_size"]), "converted publication record"),
        (lambda data, name: data["state_dict"].pop(name), "missing record"),
        (lambda data, name: data["state_dict"].update(unknown=data["state_dict"][name]), "unknown record 'unknown'"),
        (lambda data, name: data["state_dict"].update({_DFLY: data["state_dict"][name]}), "deferred weight group 'dfly'"),
        (lambda data, name: data.update(total_byte_size=data["total_byte_size"] + 2), "invalid payload metadata"),
    ],
)
def test_converted_metadata_refusals(tiny_publication, tmp_path, patch, message):
    directory, config, _ = tiny_publication
    manifest = build_publication_manifest(directory, config)
    converted = tmp_path / "converted"
    _emit_fixture(converted, manifest)
    shard = manifest.shards[0]
    name = next(iter(shard.records))
    path = converted / shard.json_name
    metadata = shard.metadata()
    patch(metadata, name)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises((ValueError, NotImplementedError), match=message):
        manifest.validate_converted(converted)


@pytest.mark.parametrize("missing", [True, False])
def test_converted_file_refusals(tiny_publication, tmp_path, missing):
    directory, config, _ = tiny_publication
    manifest = build_publication_manifest(directory, config)
    converted = tmp_path / "converted"
    _emit_fixture(converted, manifest)
    shard = manifest.shards[0]
    if missing:
        (converted / shard.json_name).unlink()
        with pytest.raises(FileNotFoundError, match="converted publication metadata is missing"):
            manifest.validate_converted(converted)
    else:
        (converted / shard.bin_name).write_bytes(b"")
        with pytest.raises(ValueError, match="converted payload .* has 0 bytes"):
            manifest.validate_converted(converted)


@pytest.mark.parametrize("key, group", [("vit", "vit"), (_DFLY, "dfly")])
def test_publication_request_and_leases_refuse_deferred_keys(tiny_publication, key, group):
    directory, config, _ = tiny_publication
    message = f"HY4 deferred weight group {group!r} requested by key {key!r}"
    with pytest.raises(NotImplementedError) as error:
        HyV4NativeParameterServer("tencent/Hy4", directory, None, False, False, requested_weight_keys=[key])
    assert str(error.value) == message
    weights = legacy.HyV4ParameterServer(directory, config)
    for lease in (weights, PublishedWeights(object(), {})):
        with pytest.raises(NotImplementedError) as error:
            lease.get_weights(key)
        assert str(error.value) == message


def test_checkpoint_config_refuses_explicit_deferred_request(tiny_publication):
    directory, _, _ = tiny_publication
    path = directory / "config.json"
    config = json.loads(path.read_text())
    config["requested_weight_keys"] = _DFLY
    path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(NotImplementedError, match="deferred weight group 'dfly' requested by key"):
        HyV4NativeParameterServer("tencent/Hy4", directory, None, False, False).Init()


def test_published_lease_refuses_unknown_key_by_name():
    def missing(key):
        raise RuntimeError("Module key not found in storage.")

    lease = PublishedWeights(SimpleNamespace(get_tensor=missing), {})
    with pytest.raises(KeyError, match="HY4 parameter server has no module key 'attn_999'"):
        lease.get_weights("attn_999")


@pytest.mark.parametrize("depth", [0, 12, 78])
def test_debug_num_layers_refused_before_checkpoint_io(tmp_path, depth):
    message = f"HY4 debug_num_layers={depth}: only full A49B (78 layers) is supported in the first dispatch"
    with pytest.raises(NotImplementedError) as error:
        HyV4NativeParameterServer("tencent/Hy4", tmp_path / "missing", None, False, False, depth)
    assert str(error.value) == message
    args = _initializer_args(tmp_path / "missing")
    args.debug_num_layers = depth
    with pytest.raises(NotImplementedError) as error:
        HyV4Initializer(args)
    assert str(error.value) == message


@pytest.mark.parametrize("requested, message", [(None, "checkpoint num_hidden_layers=3"), (78, "requested num_hidden_layers=78 differs from checkpoint num_hidden_layers=3")])
def test_non_full_or_mismatched_native_layer_count_refused(tiny_publication, requested, message):
    directory, _, _ = tiny_publication
    server = HyV4NativeParameterServer("tencent/Hy4", directory, None, False, False, num_hidden_layers=requested)
    with pytest.raises(ValueError, match=message) as error:
        server.Init()
    assert "full A49B (78 layers)" in str(error.value)


def test_native_owner_protocol_reserves_physical_extents_and_recovers(full_publication, tmp_path, monkeypatch):
    server, converted, manifest = _publishable(full_publication, tmp_path)
    attempts, destroyed = [], []
    skeleton = {_NORM: torch.ones(1, dtype=torch.bfloat16)}

    class Owner:
        def __init__(self, log_level, huge, thp):
            assert log_level and (huge, thp) == (False, True)
            self.attempt = len(attempts)

        def Init(self, *args):
            attempts.append(args)
            if self.attempt == 0:
                raise RuntimeError("injected native Init failure after allocation")

        def __del__(self):
            destroyed.append(self.attempt)

        def byte_size(self):
            return attempts[self.attempt][2]

        def get_skeleton_state_dict(self):
            return skeleton

        def weights_memfd_fd(self):
            return 31

        def tensor_meta_memfd_fd(self):
            return 32

    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", SimpleNamespace(
        core_engine=SimpleNamespace(Parameter_Server=Owner),
    ))
    with pytest.raises(RuntimeError, match="injected native Init failure after allocation"):
        server.Init()
    assert server.parameter_server is None
    assert destroyed == [0]

    labels = server.Init()
    assert all(label.startswith("/shm_") for label in labels)
    assert labels[0] != labels[1]
    assert labels != attempts[0][:2]
    assert server.Init() == labels
    footprint = 0
    for shard in manifest.shards:
        footprint = (footprint + 4095) // 4096 * 4096 + shard.byte_size
    reserve = (footprint + (1 << 21) - 1) // (1 << 21) * (1 << 21)
    logical_bytes = sum(
        record.tensor.byte_size for shard in manifest.shards for record in shard.records.values()
    )
    assert manifest.payload_bytes <= reserve < logical_bytes
    assert attempts[1] == (
        *labels, reserve, str(converted), manifest.name_map,
        [shard.json_name for shard in manifest.shards], [],
    )
    owner = server.parameter_server
    assert owner.byte_size() == reserve
    assert owner.get_skeleton_state_dict() is skeleton
    assert owner.weights_memfd_fd() == 31 and owner.tensor_meta_memfd_fd() == 32
    assert len(attempts) == 2 and destroyed == [0]


@pytest.mark.parametrize(
    "loader, message",
    [
        (None, "native module batchgen.core_engine is unavailable"),
        (SimpleNamespace(core_engine=object()), "native module batchgen.core_engine has no Parameter_Server"),
    ],
)
def test_native_seam_names_the_unavailable_module_and_operation(full_publication, tmp_path, monkeypatch, loader, message):
    server, _, _ = _publishable(full_publication, tmp_path)
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", loader)
    with pytest.raises(RuntimeError) as error:
        server.Init()
    assert str(error.value) == f"HY4 Parameter_Server construction for Init: {message}"
    assert server.parameter_server is None


def test_manifest_rejects_view_outside_its_source_extent():
    extent = Extent(_GATE_UP, TensorRange(0, (4,), "bfloat16"))
    view = torch.empty(8, device="meta", dtype=torch.bfloat16)[4:]
    with pytest.raises(ValueError) as error:
        _view_range(extent, view, "expert_1_0.gate_proj.weight")
    assert str(error.value) == (
        "HY4 publication view 'expert_1_0.gate_proj.weight' "
        f"is outside extent {_GATE_UP!r}"
    )


def test_manifest_requires_every_skeleton_target(tiny_publication, monkeypatch):
    from batchgen.models.hy.hy_v4 import hy_v4_publication

    directory, config, _ = tiny_publication
    skeleton = legacy._build_skeleton(config)
    skeleton.register_parameter("extra_weight", torch.nn.Parameter(torch.empty(1, device="meta")))
    monkeypatch.setattr(hy_v4_publication, "_build_skeleton", lambda _: skeleton)
    with pytest.raises(ValueError, match=r"checkpoint misses skeleton parameters.*extra_weight"):
        build_publication_manifest(directory, config)


def test_duplicate_record_in_converted_metadata_names_the_record(tiny_publication, tmp_path):
    directory, config, _ = tiny_publication
    manifest = build_publication_manifest(directory, config)
    converted = tmp_path / "converted"
    _emit_fixture(converted, manifest)
    shard = manifest.shards[0]
    path = converted / shard.json_name
    name, record = next(iter(shard.metadata()["state_dict"].items()))
    original = path.read_text()
    extra = json.dumps({name: record})[1:-1]
    path.write_text(original.replace('"state_dict": {', f'"state_dict": {{{extra}, ', 1))
    with pytest.raises(ValueError) as error:
        manifest.validate_converted(converted)
    assert str(error.value) == f"HY4 converted publication shard {path} has duplicate JSON key {name!r}"


def test_native_initializer_requires_skeleton_and_storage(full_publication):
    directory, _, _ = full_publication
    args = _initializer_args(directory)
    args.shm_name = "/shm_fixture"
    with pytest.raises(ValueError, match="HyV4Initializer: native publication requires skeleton_state_dict"):
        HyV4Initializer(args)
    args.skeleton_state_dict = {_NORM: torch.ones(1)}
    initializer = HyV4Initializer(args)
    with pytest.raises(ValueError, match="HyV4Initializer.Init: native publication requires weights_storage"):
        initializer.Init(None)


def test_initializer_will_not_pair_native_storage_with_a_python_checkpoint(checkpoint, monkeypatch):
    directory, _, _ = checkpoint
    initializer = HyV4Initializer(_initializer_args(directory))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    with pytest.raises(ValueError, match="HyV4Initializer.Init: weights_storage requires published skeleton_state_dict"):
        initializer.Init(object())


def test_native_engine_seam_names_unavailable_module_and_operation(monkeypatch):
    monkeypatch.setitem(sys.modules, "batchgen.runtime.native_loader", None)
    with pytest.raises(RuntimeError) as error:
        initialize_engine(object(), object(), object())
    assert str(error.value) == "HY4 initializer.Init: native module batchgen.core_engine is unavailable"


def test_manifest_requires_nonempty_checkpoint_index(tiny_publication):
    directory, config, _ = tiny_publication
    _write_index(directory, {})
    with pytest.raises(ValueError, match="requires a nonempty weight_map"):
        build_publication_manifest(directory, config)


def test_manifest_refuses_invalid_checkpoint_shard_path(tiny_publication):
    directory, config, index = tiny_publication
    index[_NORM] = "../outside.safetensors"
    _write_index(directory, index)
    with pytest.raises(ValueError) as error:
        build_publication_manifest(directory, config)
    assert str(error.value) == f"HY4 checkpoint tensor {_NORM!r} has invalid shard '../outside.safetensors'"


@pytest.mark.parametrize("remove_all", [False, True])
@pytest.mark.parametrize("indexer_dtype", [torch.bfloat16, torch.float32])
def test_preconverted_manifest_matches_raw_with_missing_shards(tiny_publication, tmp_path, remove_all, indexer_dtype):
    directory, config, index = tiny_publication
    name = "model.layers.0.self_attn.indexer.k_norm.weight"
    path = directory / index[name]
    tensors = load_file(path)
    tensors[name] = tensors[name].to(indexer_dtype)
    save_file(tensors, path)
    expected = build_publication_manifest(directory, config)
    converted = tmp_path / "converted"
    _emit_fixture(converted, expected)
    paths = sorted({directory / name for name in index.values()})
    for path in paths if remove_all else paths[:1]:
        path.unlink()

    actual = build_publication_manifest(directory, config, converted_ckpt_dir=converted)
    assert actual == expected
    assert actual.name_map == expected.name_map
    assert actual.reservation_bytes == expected.reservation_bytes
    actual.validate_converted(converted)
