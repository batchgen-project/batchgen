"""Host publication records, shard validation and shape discovery."""
import json
from dataclasses import dataclass
from math import prod
from pathlib import Path

from safetensors import safe_open

from .weight_map import refuse_deferred_key


def _unique_pairs(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate manifest key {name}")
        result[name] = value
    return result


def _checkpoint_entries(by_shard):
    for shard, indexed in sorted(by_shard.items()):
        if not shard.is_file():
            raise FileNotFoundError(f"HY4 checkpoint shard does not exist: {shard}")
        with safe_open(str(shard), framework="pt", device="cpu") as reader:
            actual = set(reader.keys())
            unexpected = sorted(actual - indexed)
            if unexpected:
                raise ValueError(
                    f"HY4 unindexed or misassigned tensor {unexpected[0]!r} in shard {shard}"
                )
            missing = sorted(indexed - actual)
            if missing:
                raise ValueError(f"HY4 indexed tensor {missing[0]!r} missing from shard {shard}")
            for name in sorted(indexed):
                yield shard, name, reader


_SHARD_ALIGNMENT = 4096
_RESERVATION_ALIGNMENT = 2 * 1024 * 1024


def _round_up(value, alignment):
    return -(-value // alignment) * alignment


@dataclass(frozen=True)
class TensorRange:
    offset: int
    shape: tuple[int, ...]
    dtype: str

    @property
    def itemsize(self):
        return {"bfloat16": 2, "float32": 4, "float8_e4m3fn": 1, "int32": 4}[self.dtype]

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


def _read_converted_metadata(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream, object_pairs_hook=_unique_pairs)
