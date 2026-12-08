"""Model mapping for publishing HY4 A49B through the shared Parameter_Server."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path
from types import SimpleNamespace

import torch

from .hy_v4_parameter_server import (
    _build_skeleton,
    _check_coverage,
    _check_shape,
    _checked_target,
    _checkpoint_entries,
    _partition_weights,
    _read_index,
    _require_bf16,
    _true_module_shapes,
    _unique_json_members,
)
from .weight_map import GROUP_DFLY, GROUP_IHC, GROUP_VIT, refuse_deferred_key

_SHARD_ALIGNMENT = 4096
_RESERVATION_ALIGNMENT = 2 * 1024 * 1024
_DTYPES = {"BF16": ("bfloat16", torch.bfloat16), "F32": ("float32", torch.float32)}


def _round_up(value, alignment):
    return -(-value // alignment) * alignment


@dataclass(frozen=True)
class TensorRange:
    offset: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def itemsize(self):
        return {"bfloat16": 2, "float32": 4}[self.dtype]

    @property
    def byte_size(self):
        return prod(self.shape) * self.itemsize

    def metadata(self):
        return dict(offset=self.offset, shape=list(self.shape), dtype=self.dtype,
                    byte_size=self.byte_size)


@dataclass(frozen=True)
class Extent:
    source_name: str
    tensor: TensorRange


@dataclass(frozen=True)
class Record:
    extent: Extent
    tensor: TensorRange
    module_key: str | None = None
    tensor_key: str | None = None


@dataclass
class Shard:
    source_path: Path
    json_name: str
    bin_name: str
    extents: tuple[Extent, ...]
    records: dict[str, Record]

    @property
    def byte_size(self):
        return sum(extent.tensor.byte_size for extent in self.extents)

    def metadata(self):
        return dict(
            file_name=self.bin_name,
            total_byte_size=self.byte_size,
            state_dict={name: record.tensor.metadata() for name, record in self.records.items()},
        )


@dataclass
class PublicationManifest:
    shards: tuple[Shard, ...]
    deferred_counts: dict[str, int]
    load_dfly: bool = False

    @property
    def payload_bytes(self):
        return sum(shard.byte_size for shard in self.shards)

    @property
    def reservation_bytes(self):
        footprint = sum(_round_up(shard.byte_size, _SHARD_ALIGNMENT) for shard in self.shards)
        return _round_up(footprint, _RESERVATION_ALIGNMENT)

    @property
    def logical_record_count(self):
        return sum(len(shard.records) for shard in self.shards)

    @property
    def name_map(self):
        return {
            name: {"module_key": record.module_key, "tensor_key": record.tensor_key}
            for shard in self.shards
            for name, record in shard.records.items()
            if record.module_key is not None
        }

    def validate_converted(self, directory):
        """Check the converter's output before the native publisher reads a byte."""
        directory = Path(directory)
        for shard in self.shards:
            path = directory / shard.json_name
            actual = _read_converted_metadata(path)
            if (
                not isinstance(actual, dict)
                or actual.get("file_name") != shard.bin_name
                or type(actual.get("total_byte_size")) is not int
                or actual["total_byte_size"] != shard.byte_size
                or not isinstance(actual.get("state_dict"), dict)
            ):
                raise ValueError(f"HY4 converted publication shard {path} has invalid payload metadata")
            for name in actual["state_dict"]:
                refuse_deferred_key(name, load_dfly=self.load_dfly)
                if name not in shard.records:
                    raise ValueError(f"HY4 converted publication shard {path} has unknown record {name!r}")
            for name, record in shard.records.items():
                entry = actual["state_dict"].get(name)
                if entry is None:
                    raise ValueError(f"HY4 converted publication shard {path} is missing record {name!r}")
                expected = record.tensor.metadata()
                if (
                    not isinstance(entry, dict)
                    or type(entry.get("offset")) is not int
                    or type(entry.get("byte_size")) is not int
                    or not isinstance(entry.get("shape"), list)
                    or any(type(dim) is not int for dim in entry["shape"])
                    or entry != expected
                ):
                    raise ValueError(
                        f"HY4 converted publication record {name!r} in shard {path}: "
                        f"expected {expected!r}, got {entry!r}"
                    )

            payload = directory / shard.bin_name
            if not payload.is_file():
                raise FileNotFoundError(f"HY4 converted publication payload is missing: {payload}")
            size = payload.stat().st_size
            if size != shard.byte_size:
                raise ValueError(
                    f"HY4 converted payload {payload} has {size} bytes, expected {shard.byte_size}"
                )


def _expected_header_dtype(name, group):
    if group == GROUP_IHC or name.endswith(".learnable_sink_param") or name.endswith(
        ".mlp.gate.e_score_correction_bias"
    ):
        # Released-FP32 tensors stay FP32 (K7): the iHC carriers, the softmax
        # sinks, and the router's selection-bias vector (77 sparse layers in
        # the real checkpoint; the dense layer 0 has no gate).
        return ("F32",)
    if group == GROUP_DFLY:
        # Keep the checkpoint's released precision, including scalar gates.
        return ("BF16", "F32")
    if ".self_attn.indexer.k_norm." in name:
        # The indexer binds normalization weights at their checkpoint dtype.
        return ("BF16", "F32")
    return ("BF16",)


def _view_range(extent, view, name):
    source = extent.tensor
    tensor = TensorRange(
        source.offset + view.storage_offset() * source.itemsize,
        tuple(view.shape),
        source.dtype,
    )
    if (
        not view.is_contiguous()
        or str(view.dtype).removeprefix("torch.") != source.dtype
        or tensor.offset % source.itemsize
        or not source.offset <= tensor.offset <= source.offset + source.byte_size - tensor.byte_size
    ):
        raise ValueError(f"HY4 publication view {name!r} is outside extent {extent.source_name!r}")
    return tensor


def build_publication_manifest(checkpoint_dir, config, load_dfly: bool = False,
                               converted_ckpt_dir: str | Path | None = None):
    """Describe the canonical served-only layout without reading tensor payloads.

    Complete raw checkpoints retain header validation. If any raw shard is
    absent, an explicit converted directory must supply the entire served
    publication; partial raw and converted layouts are never mixed.
    """
    _require_bf16(config)
    checkpoint_dir = Path(checkpoint_dir)
    by_shard, classified = _read_index(checkpoint_dir, config, load_dfly=load_dfly)
    skeleton = _build_skeleton(config)
    if (
        converted_ckpt_dir is not None
        and Path(converted_ckpt_dir).is_dir()
        and any(not shard.is_file() for shard in by_shard)
    ):
        return _manifest_from_converted(
            checkpoint_dir, Path(converted_ckpt_dir), config, skeleton,
            by_shard, classified, load_dfly,
        )
    params = dict(skeleton.named_parameters())
    state_dict = {}
    sources = defaultdict(list)
    deferred = Counter({GROUP_DFLY: 0, GROUP_VIT: 0})
    for shard, name, reader in _checkpoint_entries(by_shard):
        group, is_deferred = classified[name]
        if is_deferred:
            deferred[group] += 1
            continue
        target = name if group == GROUP_DFLY else _checked_target(name, shard, params, state_dict)
        header = reader.get_slice(name)
        shape = tuple(header.get_shape())
        if group != GROUP_DFLY:
            _check_shape(name, shard, tuple(params[target].shape), shape)
        dtype = header.get_dtype()
        expected = _expected_header_dtype(name, group)
        if dtype not in expected:
            raise ValueError(
                f"HY4 dtype mismatch for {name!r} in shard {shard}: "
                f"expected {' or '.join(expected)}, got {dtype}"
            )
        native_dtype, torch_dtype = _DTYPES[dtype]
        tensor = torch.empty(shape, device="meta", dtype=torch_dtype)
        state_dict[target] = tensor
        sources[shard].append((name, native_dtype, tensor))
    _check_coverage(params, state_dict)

    shards = _publication_shards(checkpoint_dir, skeleton, state_dict, sources)
    return PublicationManifest(tuple(shards), dict(deferred), load_dfly=load_dfly)


def _publication_shards(checkpoint_dir, skeleton, state_dict, sources):
    """Use one physical layout and lease mapping for either metadata source."""
    shards, storage = [], {}
    for path, entries in sources.items():
        # FP32 first keeps every tensor on its element boundary in packed storage.
        entries.sort(key=lambda entry: (-entry[2].element_size(), entry[0]))
        path_from_cache = path.relative_to(checkpoint_dir)
        shard = Shard(
            path,
            path_from_cache.with_suffix(".json").as_posix(),
            path_from_cache.with_suffix(".bin").as_posix(),
            (),
            {},
        )
        offset = 0
        extents = []
        for name, dtype, tensor in entries:
            extent = Extent(name, TensorRange(offset, tuple(tensor.shape), dtype))
            storage[tensor.untyped_storage()] = shard, extent
            extents.append(extent)
            offset += extent.tensor.byte_size
        shard.extents = tuple(extents)
        shards.append(shard)

    resident, modules = _partition_weights(skeleton, state_dict)
    for name, view in resident.items():
        shard, extent = storage[view.untyped_storage()]
        shard.records[name] = Record(extent, _view_range(extent, view, name))
    for module_key, weights in modules.items():
        for tensor_key, view in weights.items():
            name = f"{module_key}.{tensor_key}"
            shard, extent = storage[view.untyped_storage()]
            shard.records[name] = Record(extent, _view_range(extent, view, name), module_key, tensor_key)

    return shards


def _read_converted_metadata(path):
    if not path.is_file():
        raise FileNotFoundError(f"HY4 converted publication metadata is missing: {path}")
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=partial(
            _unique_json_members, source=f"HY4 converted publication shard {path}",
        ))


def _dfly_parameters(config):
    """Derive checkpoint shapes from the consuming head, including fixed bundles."""
    from batchgen.speculative.algorithms.mtp import HyV4DflyConfig, HyV4DflyHead

    head_config = SimpleNamespace(
        **vars(config),
        dfly_num_hidden_layers=config.dfly_config["dfly_num_hidden_layers"],
        # This released dimension belongs to the head, not the target config.
        hidden_correction_intermediate_size=HyV4DflyConfig.hidden_correction_intermediate_size,
    )
    with _true_module_shapes(), torch.device("meta"):
        head = HyV4DflyHead(head_config)
    return {
        "model.dfly_layers." + name.removeprefix("layers."): tensor
        for name, tensor in head.named_parameters()
    }


def _manifest_from_converted(checkpoint_dir, converted_dir, config, skeleton,
                             by_shard, classified, load_dfly):
    params = dict(skeleton.named_parameters())
    dfly = _dfly_parameters(config) if load_dfly else {}
    state_dict, sources = {}, defaultdict(list)
    deferred = Counter({GROUP_DFLY: 0, GROUP_VIT: 0})
    for path, names in sorted(by_shard.items()):
        for name in sorted(names):
            group, is_deferred = classified[name]
            if is_deferred:
                deferred[group] += 1
                continue
            target = name if group == GROUP_DFLY else _checked_target(name, path, params, state_dict)
            shape = (dfly if group == GROUP_DFLY else params)[target].shape
            dtype, torch_dtype = _DTYPES[_expected_header_dtype(name, group)[0]]
            tensor = torch.empty(shape, device="meta", dtype=torch_dtype)
            state_dict[target] = tensor
            sources[path].append((name, dtype, tensor))
    _check_coverage(params, state_dict)

    # First derive logical names and their physical sources using the same
    # partition as raw checkpoints. Only allowed dtypes come from the sidecars;
    # shapes, aliases and offsets are independently re-derived, never trusted.
    source_dtypes = {}
    for shard in _publication_shards(checkpoint_dir, skeleton, state_dict, sources):
        path = converted_dir / shard.json_name
        metadata = _read_converted_metadata(path)
        if not isinstance(metadata, dict) or not isinstance(metadata.get("state_dict"), dict):
            raise ValueError(f"HY4 converted publication shard {path} has invalid payload metadata")
        for name, record in shard.records.items():
            entry = metadata["state_dict"].get(name)
            if entry is None:
                raise ValueError(f"HY4 converted publication shard {path} is missing record {name!r}")
            source = record.extent.source_name
            allowed = [_DTYPES[dtype][0] for dtype in _expected_header_dtype(source, classified[source][0])]
            dtype = entry.get("dtype") if isinstance(entry, dict) else None
            if dtype not in allowed:
                raise ValueError(
                    f"HY4 dtype mismatch for {name!r} in shard {path}: "
                    f"expected {' or '.join(allowed)}, got {dtype!r}"
                )
            if source in source_dtypes and source_dtypes[source] != dtype:
                raise ValueError(f"HY4 converted publication source {source!r} has inconsistent alias dtypes")
            source_dtypes[source] = dtype

    for path, entries in sources.items():
        for i, (name, _, tensor) in enumerate(entries):
            dtype = source_dtypes[name]
            tensor = torch.empty(tensor.shape, device="meta", dtype=getattr(torch, dtype))
            target = name if classified[name][0] == GROUP_DFLY else _checked_target(name, path, params, {})
            state_dict[target] = tensor
            entries[i] = (name, dtype, tensor)
    shards = _publication_shards(checkpoint_dir, skeleton, state_dict, sources)
    manifest = PublicationManifest(tuple(shards), dict(deferred), load_dfly=load_dfly)
    manifest.validate_converted(converted_dir)
    return manifest
