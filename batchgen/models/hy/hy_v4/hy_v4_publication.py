"""Model mapping for publishing HY4 A49B through the shared Parameter_Server."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from math import prod
from pathlib import Path
from threading import Lock
from uuid import uuid4

import torch

from .config import load_checkpoint_config, refuse_debug_num_layers
from .hy_v4_native import NativeParameterServer
from .hy_v4_parameter_server import (
    _build_skeleton,
    _check_coverage,
    _check_shape,
    _checked_target,
    _checkpoint_entries,
    _partition_weights,
    _read_index,
    _require_bf16,
    _unique_json_members,
)
from .weight_map import GROUP_DFLY, GROUP_IHC, GROUP_VIT, refuse_deferred_key, refuse_deferred_requests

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
        for shard in self.shards:
            path = directory / shard.json_name
            if not path.is_file():
                raise FileNotFoundError(f"HY4 converted publication metadata is missing: {path}")
            with path.open(encoding="utf-8") as stream:
                actual = json.load(stream, object_pairs_hook=partial(
                    _unique_json_members, source=f"HY4 converted publication shard {path}",
                ))
            if (
                not isinstance(actual, dict)
                or actual.get("file_name") != shard.bin_name
                or type(actual.get("total_byte_size")) is not int
                or actual["total_byte_size"] != shard.byte_size
                or not isinstance(actual.get("state_dict"), dict)
            ):
                raise ValueError(f"HY4 converted publication shard {path} has invalid payload metadata")
            for name in actual["state_dict"]:
                refuse_deferred_key(name)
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
            size = payload.stat().st_size
            if size != shard.byte_size:
                raise ValueError(
                    f"HY4 converted payload {payload} has {size} bytes, expected {shard.byte_size}"
                )


def _expected_header_dtype(name, group):
    if group == GROUP_IHC or name.endswith(".learnable_sink_param"):
        return ("F32",)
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


def build_publication_manifest(checkpoint_dir, config):
    """Describe a served-only conversion using headers and the existing lease layout."""
    _require_bf16(config)
    checkpoint_dir = Path(checkpoint_dir)
    by_shard, classified = _read_index(checkpoint_dir, config)
    skeleton = _build_skeleton(config)
    params = dict(skeleton.named_parameters())
    state_dict = {}
    sources = defaultdict(list)
    deferred = Counter({GROUP_DFLY: 0, GROUP_VIT: 0})
    for shard, name, reader in _checkpoint_entries(by_shard):
        group, is_deferred = classified[name]
        if is_deferred:
            deferred[group] += 1
            continue
        target = _checked_target(name, shard, params, state_dict)
        header = reader.get_slice(name)
        shape = tuple(header.get_shape())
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

    return PublicationManifest(tuple(shards), dict(deferred))


class HyV4NativeParameterServer:
    """Family adapter for the manager's local native publication protocol."""

    def __init__(self, huggingface_ckpt_name, cache_dir, converted_ckpt_dir,
                 enable_hugetlbfs, enable_thp, debug_num_layers=None, *,
                 requested_weight_keys=(), num_hidden_layers=None):
        refuse_debug_num_layers(debug_num_layers)
        refuse_deferred_requests(requested_weight_keys)
        self.huggingface_ckpt_name = huggingface_ckpt_name
        self.cache_dir = Path(cache_dir)
        self.converted_ckpt_dir = str(
            Path(converted_ckpt_dir) if converted_ckpt_dir is not None
            else self.cache_dir / "converted_ckpt"
        )
        self.enable_hugetlbfs = enable_hugetlbfs
        self.enable_thp = enable_thp
        self._requested_layers = num_hidden_layers
        self.parameter_server = None
        self._labels = None
        self._init_lock = Lock()

    def Init(self):
        with self._init_lock:
            if self.parameter_server is not None:
                return self._labels
            config = load_checkpoint_config(
                self.cache_dir, publication=True, requested_layers=self._requested_layers,
            )
            manifest = build_publication_manifest(self.cache_dir, config)
            manifest.validate_converted(Path(self.converted_ckpt_dir))
            labels = (f"/shm_{uuid4()}", f"/shm_{uuid4()}")
            owner = NativeParameterServer(self.enable_hugetlbfs, self.enable_thp)
            owner.Init(
                *labels, manifest.reservation_bytes, self.converted_ckpt_dir,
                manifest.name_map, [shard.json_name for shard in manifest.shards], [],
            )
            self._labels = labels
            self.parameter_server = owner
            return labels
