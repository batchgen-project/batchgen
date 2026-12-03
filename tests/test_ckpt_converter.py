"""ckpt_converter: parallel shard conversion, partitions, buffered writes.

CPU-only: conversion without Marlin repack plus the pure scheduling logic
(partition slicing, per-device locks, round-robin device choice). The GPU
repack itself is covered by tests/moe/test_mxfp4_marlin_repack.py and the
frozen oracle it gates.
"""

import json
import os
import sys
import threading

import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from batchgen.ckpt_converter.ckpt_converter import (  # noqa: E402
    LogicalRecord,
    WRITE_BUFFER_BYTES,
    ckpt_converter,
)


def _write_shards(src, count=5, tensors_per_shard=7, seed=3):
    torch.manual_seed(seed)
    src.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        shard = {
            f"layer.{index}.t{t}": torch.randn(13, 17 + t)
            for t in range(tensors_per_shard)
        }
        torch.save(shard, src / f"model-{index:05d}-of-{count:05d}.pt")
    return sorted(path.name for path in src.iterdir())


def _dir_bytes(directory):
    out = {}
    for path in sorted(directory.iterdir()):
        out[path.name] = path.read_bytes()
    return out


def test_parallel_and_partitioned_outputs_equal_serial(tmp_path):
    src = tmp_path / "src"
    _write_shards(src)
    serial = tmp_path / "serial"
    ckpt_converter().convert_model_directory(
        str(src), str(serial), max_workers=1
    )

    parallel = tmp_path / "parallel"
    ckpt_converter().convert_model_directory(
        str(src), str(parallel), max_workers=4
    )
    assert _dir_bytes(parallel) == _dir_bytes(serial)

    parts = tmp_path / "parts"
    for index in (2, 0, 1):  # out of order, as concurrent nodes would be
        ckpt_converter().convert_model_directory(
            str(src), str(parts), partition_index=index, partition_count=3
        )
    assert _dir_bytes(parts) == _dir_bytes(serial)
    converter = ckpt_converter()
    ok, error = converter.validate_converted_directory(str(src), str(parts))
    assert ok, error


def test_partitions_split_the_sorted_list_without_overlap(tmp_path):
    src = tmp_path / "src"
    names = _write_shards(src, count=7)
    converter = ckpt_converter()
    full = [os.path.basename(p) for p in converter._get_checkpoint_files(str(src))]
    assert full == names
    pieces = [full[index::3] for index in range(3)]
    assert sorted(sum(pieces, [])) == sorted(full)
    assert all(
        not set(a) & set(b)
        for i, a in enumerate(pieces)
        for b in pieces[i + 1:]
    )


def test_partition_arguments_are_validated(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=2)
    converter = ckpt_converter()
    for index, count in ((1, 1), (-1, 2), (2, 2), (0, 0)):
        with pytest.raises(ValueError, match="partition_index/partition_count"):
            converter.convert_model_directory(
                str(src), str(tmp_path / "out"),
                partition_index=index, partition_count=count,
            )


def test_partition_mode_skips_the_existing_output_shortcut(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=4)
    out = tmp_path / "out"
    converter = ckpt_converter()
    # Partition 0 runs first and leaves a PARTIAL directory; partition 1
    # must convert its own files rather than refuse on the partial state
    # (force=False) or mistake it for a finished conversion.
    converter.convert_model_directory(
        str(src), str(out), partition_index=0, partition_count=2
    )
    assert len(list(out.glob("*.bin"))) == 2
    converter.convert_model_directory(
        str(src), str(out), partition_index=1, partition_count=2
    )
    assert len(list(out.glob("*.bin"))) == 4


def test_metadata_offsets_match_the_bin_layout(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=1, tensors_per_shard=3)
    out = tmp_path / "out"
    ckpt_converter().convert_model_directory(str(src), str(out))
    meta = json.loads(next(out.glob("*.json")).read_text())
    blob = next(out.glob("*.bin")).read_bytes()
    assert meta["total_byte_size"] == len(blob)
    source = torch.load(next((tmp_path / "src").iterdir()), weights_only=True)
    for name, entry in meta["state_dict"].items():
        tensor = source[name].contiguous()
        start = entry["offset"]
        raw = blob[start:start + entry["byte_size"]]
        assert raw == tensor.numpy().tobytes()


def test_filtered_convert_writes_only_allowlisted_names(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    torch.save({"alpha": torch.arange(3), "extra.alpha": torch.ones(4)}, src / "a.pt")
    save_file({"beta": torch.arange(2), "extra.beta": torch.ones(5)}, str(src / "b.safetensors"))
    served = {"alpha": ("a", torch.arange(3)), "beta": ("b", torch.arange(2))}
    out = tmp_path / "out"
    converter = ckpt_converter()

    converter.convert_model_directory(src, out, served_tensor_names=list(served))

    assert {path.name for path in out.iterdir()} == {"a.json", "a.bin", "b.json", "b.bin"}
    for name, (stem, tensor) in served.items():
        metadata = json.loads((out / f"{stem}.json").read_text())
        blob = (out / f"{stem}.bin").read_bytes()
        assert set(metadata["state_dict"]) == {name}
        assert len(blob) == metadata["total_byte_size"] == tensor.numel() * tensor.element_size()
        assert blob == tensor.numpy().tobytes()
    assert converter.convert_model_directory(src, out, served_tensor_names=served.keys()) == out


@pytest.mark.parametrize(
    ("cached_names", "requested_names", "error"),
    [
        (None, {"layer.0.t0"},
         "contains tensor names outside the allowlist: ['layer.0.t1', 'layer.1.t0', 'layer.1.t1']"),
        ({"layer.0.t0"}, {"layer.0.t0", "layer.1.t0"},
         "is missing allowlisted tensor names: ['layer.1.t0']"),
    ],
)
def test_reuse_rejects_cache_with_wrong_names(tmp_path, cached_names, requested_names, error):
    src = tmp_path / "src"
    _write_shards(src, count=2, tensors_per_shard=2)
    out = tmp_path / "out"
    converter = ckpt_converter()
    converter.convert_model_directory(src, out, served_tensor_names=cached_names)
    before = _dir_bytes(out)

    valid, reason = converter.validate_converted_directory(src, out, served_tensor_names=requested_names)
    assert not valid
    assert reason == f"Converted checkpoint {error}"
    with pytest.raises(RuntimeError) as exc:
        converter.convert_model_directory(src, out, served_tensor_names=requested_names)
    assert reason in str(exc.value)
    assert _dir_bytes(out) == before


@pytest.mark.parametrize("existing_output", [False, True])
def test_missing_allowlisted_names_raise_before_writing(tmp_path, existing_output):
    src = tmp_path / "src"
    _write_shards(src, count=2, tensors_per_shard=1)
    out = tmp_path / "out"
    converter = ckpt_converter()
    if existing_output:
        converter.convert_model_directory(src, out)
        before = _dir_bytes(out)

    with pytest.raises(ValueError) as exc:
        converter.convert_model_directory(
            src, out, force=existing_output,
            served_tensor_names=["missing.z", "layer.0.t0", "layer.1.t0", "missing.a"],
        )
    assert str(exc.value) == "Checkpoint is missing allowlisted tensor names: ['missing.a', 'missing.z']"
    if existing_output:
        assert _dir_bytes(out) == before
    else:
        assert not out.exists()


def test_convert_shard_rejects_allowlisted_non_tensor(tmp_path):
    src = tmp_path / "source.pt"
    torch.save({"weight": torch.ones(2), "note": "metadata"}, src)
    out = tmp_path / "out"

    with pytest.raises(ValueError) as exc:
        ckpt_converter().convert(str(src), out, served_tensor_names={"weight", "note"})

    assert str(exc.value) == "Checkpoint is missing allowlisted tensor names: ['note']"
    assert not out.exists()


def test_forced_filtered_convert_rejects_orphaned_shards(tmp_path):
    src = tmp_path / "src"
    shards = _write_shards(src, count=2, tensors_per_shard=2)
    out = tmp_path / "out"
    converter = ckpt_converter()
    converter.convert_model_directory(src, out)
    before = _dir_bytes(out)
    (src / shards[1]).unlink()

    with pytest.raises(RuntimeError, match="unexpected shard files") as exc:
        converter.convert_model_directory(src, out, force=True, served_tensor_names={"layer.0.t0"})

    assert str(exc.value).endswith("['model-00001-of-00002.bin', 'model-00001-of-00002.json']")
    assert _dir_bytes(out) == before


def test_filtered_reuse_checks_payload_extents(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=1, tensors_per_shard=2)
    out = tmp_path / "out"
    converter = ckpt_converter()
    served = {"layer.0.t0"}
    converter.convert_model_directory(src, out, served_tensor_names=served)
    metadata_path = next(out.glob("*.json"))
    metadata = json.loads(metadata_path.read_text())
    metadata["state_dict"]["layer.0.t0"]["offset"] = 1
    metadata_path.write_text(json.dumps(metadata))

    with pytest.raises(RuntimeError, match="Invalid tensor extent for 'layer.0.t0'"):
        converter.convert_model_directory(src, out, served_tensor_names=served)
    assert converter.validate_converted_directory(src, out) == (True, None)


def test_empty_allowlist_writes_empty_shards(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=1, tensors_per_shard=2)
    out = tmp_path / "out"
    converter = ckpt_converter()

    converter.convert_model_directory(src, out, served_tensor_names=[])

    assert next(out.glob("*.bin")).read_bytes() == b""
    metadata = json.loads(next(out.glob("*.json")).read_text())
    assert metadata["state_dict"] == {}
    assert metadata["total_byte_size"] == 0
    assert converter.validate_converted_directory(src, out, served_tensor_names=[]) == (True, None)


def test_partition_allowlist_is_checked_against_selected_shards(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=2, tensors_per_shard=2)
    out = tmp_path / "out"
    converter = ckpt_converter()
    args = {"partition_index": 0, "partition_count": 2, "max_workers": 1}

    with pytest.raises(ValueError, match=r"missing allowlisted tensor names: \['layer\.1\.t0'\]"):
        converter.convert_model_directory(src, out, served_tensor_names={"layer.1.t0"}, **args)
    assert not out.exists()

    converter.convert_model_directory(src, out, served_tensor_names={"layer.0.t0"}, **args)
    converter.convert_model_directory(
        src, out, partition_index=1, partition_count=2, served_tensor_names={"layer.1.t0"},
    )
    assert converter.validate_converted_directory(
        src, out, served_tensor_names={"layer.0.t0", "layer.1.t0"},
    ) == (True, None)


def test_no_allowlist_outputs_match_explicit_none(tmp_path):
    src = tmp_path / "src"
    _write_shards(src, count=2, tensors_per_shard=2)
    implicit = tmp_path / "implicit"
    explicit = tmp_path / "explicit"
    converter = ckpt_converter()

    converter.convert_model_directory(src, implicit)
    converter.convert_model_directory(src, explicit, served_tensor_names=None)

    assert _dir_bytes(implicit) == _dir_bytes(explicit)


def test_repack_devices_round_robin_and_lock_per_device(monkeypatch):
    converter = ckpt_converter()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    picks = [converter._next_repack_device() for _ in range(7)]
    assert picks == [
        "cuda:0", "cuda:1", "cuda:2", "cuda:0", "cuda:1", "cuda:2", "cuda:0",
    ]
    lock_a = converter._repack_lock("cuda:0")
    lock_b = converter._repack_lock("cuda:1")
    assert lock_a is converter._repack_lock("cuda:0")
    assert lock_a is not lock_b
    assert isinstance(lock_a, type(threading.Lock()))


def test_no_gpu_means_no_device_and_cpu_skip(monkeypatch):
    converter = ckpt_converter()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert converter._next_repack_device() is None
    ckpt = {"x": torch.ones(2)}
    assert converter._apply_marlin_repack(dict(ckpt), None)["x"].eq(1).all()


def test_write_buffer_constant_is_large():
    # The point of the buffer is to turn thousands of per-tensor writes
    # into few large sequential ones on a network filesystem.
    assert WRITE_BUFFER_BYTES >= 8 * 1024 * 1024


def test_logical_records_share_source_bytes_and_preserve_each_dtype(tmp_path):
    fused = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    scale = torch.tensor([1.25, -0.5], dtype=torch.float32)
    source = tmp_path / "weights.safetensors"
    save_file({"fused": fused, "scale": scale, "unused": torch.ones(2)}, str(source))
    output = tmp_path / "converted"
    records = [
        LogicalRecord("resident", "fused", 0, (2, 3)),
        LogicalRecord("module.weight", "fused", 0, (2, 3)),
        LogicalRecord("module.last_row", "fused", 6, (3,)),
        LogicalRecord("module.scalar", "scale", 4, ()),
    ]

    ckpt_converter().convert(
        str(source), output, served_tensor_names={"fused", "scale"}, logical_records=records,
    )

    blob = (output / "weights.bin").read_bytes()
    assert blob == scale.view(torch.uint8).numpy().tobytes() + fused.view(torch.uint8).numpy().tobytes()
    assert json.loads((output / "weights.json").read_bytes()) == {
        "file_name": "weights.bin",
        "state_dict": {
            "resident": {"dtype": "bfloat16", "shape": [2, 3], "offset": 8, "byte_size": 12},
            "module.weight": {"dtype": "bfloat16", "shape": [2, 3], "offset": 8, "byte_size": 12},
            "module.last_row": {"dtype": "bfloat16", "shape": [3], "offset": 14, "byte_size": 6},
            "module.scalar": {"dtype": "float32", "shape": [], "offset": 4, "byte_size": 4},
        },
        "total_byte_size": len(blob),
    }


def test_default_output_matches_the_legacy_shard_byte_for_byte(tmp_path):
    source = tmp_path / "legacy.pt"
    torch.save({
        "short": torch.tensor([[1, 2], [3, -4]], dtype=torch.bfloat16).t(),
        "note": "ignore",
        "wide": torch.tensor([-1.5], dtype=torch.float32),
    }, source)
    output = tmp_path / "converted"

    ckpt_converter().convert(str(source), output)

    # Binary and JSON captured from the converter before logical records.
    assert (output / "legacy.bin").read_bytes() == bytes.fromhex("803f4040004080c00000c0bf")
    assert (output / "legacy.json").read_bytes() == b"""{
    "file_name": "legacy.bin",
    "state_dict": {
        "short": {
            "dtype": "bfloat16",
            "shape": [
                2,
                2
            ],
            "offset": 0,
            "byte_size": 8
        },
        "wide": {
            "dtype": "float32",
            "shape": [
                1
            ],
            "offset": 8,
            "byte_size": 4
        }
    },
    "total_byte_size": 12
}"""


@pytest.mark.parametrize(
    ("record", "error"),
    [
        (LogicalRecord("duplicate", "wide", 0, (1,)), "Duplicate logical record 'duplicate'"),
        (LogicalRecord("negative", "wide", -4, (1,)), "'negative' is outside"),
        (LogicalRecord("past", "wide", 12, (1,)), "'past' is outside"),
        (LogicalRecord("crosses", "wide", 4, (2,)), "'crosses' is outside"),
        (LogicalRecord("unaligned", "wide", 1, (1,)), "'unaligned' is outside or unaligned"),
        (LogicalRecord("unknown", "missing", 0, (1,)), "'unknown' refers to unknown source extent 'missing'"),
        (LogicalRecord("excluded", "unused", 0, (1,)), "'excluded' refers to unknown source extent 'unused'"),
    ],
)
def test_invalid_logical_records_name_the_record_before_overwriting_output(tmp_path, record, error):
    source = tmp_path / "weights.pt"
    torch.save({
        "wide": torch.ones(2, dtype=torch.float32),
        "short": torch.ones(4, dtype=torch.bfloat16),
        "unused": torch.ones(2),
    }, source)
    output = tmp_path / "converted"
    converter = ckpt_converter()
    converter.convert(str(source), output)
    original = _dir_bytes(output)
    records = [LogicalRecord("duplicate", "wide", 0, (1,)), record]

    with pytest.raises(ValueError, match=error):
        converter.convert(
            str(source), output, served_tensor_names={"wide", "short"}, logical_records=records,
        )

    assert _dir_bytes(output) == original


def test_logical_records_refuse_a_transforming_repack(tmp_path):
    with pytest.raises(ValueError, match="Logical records require byte-preserving conversion"):
        ckpt_converter().convert(
            str(tmp_path / "weights.pt"), tmp_path / "converted", marlin=True, logical_records=[],
        )
