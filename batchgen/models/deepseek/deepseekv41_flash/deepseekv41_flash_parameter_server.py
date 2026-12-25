"""Publish HF shards as native, shared host weights for all V4.1 workers."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import torch
from safetensors import safe_open

from batchgen.models.host_weight_budgets import V41_HOST_WEIGHT_BYTES

from .set_basic_config import checkpoint_shapes
from .tensor_contract import (
    BackboneConfig,
    build_v41_weight_contract,
    dequantize_wo_a,
    normalize_checkpoint_key,
)

MODULE_CONTRACT = {
    "purpose": "Validate V4.1 safetensors and publish normalized, host-owned weights.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "DeepSeekV41FlashParameterServer.parameter_server",
        "DeepSeekV41FlashParameterServer._labels",
        "DeepSeekV41FlashParameterServer._lock",
    ),
    "allowed_collaborators": (
        "batchgen.eventlog.process",
        "batchgen.runtime.native_loader",
        "batchgen.models.host_weight_budgets",
        "batchgen.models.deepseek.deepseekv41_flash.set_basic_config",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
    ),
}


def _storage_dtype(key, dtype, contract):
    # The native reader takes byte views for FP4 pairs and exponent bytes.
    if contract[key].codec == "fp4":
        allowed = {"I8": "uint8", "U8": "uint8", "F4": "uint8"}
    elif key.endswith(".scale"):
        allowed = {"F8_E8M0": "uint8", "U8": "uint8"}
    elif (
        key.endswith(".weight")
        and key.removesuffix("weight") + "scale" in contract
    ):
        allowed = {"F8_E4M3": "float8_e4m3fn"}
    elif ".hc_" in key or key.endswith(
        (".attn_sink", ".gate.bias", ".gate.bias_vl")
    ):
        allowed = {"F32": "float32"}
    else:
        # Compressor projections are BF16 on disk even where pooling
        # promotes them to FP32 at execution time.
        allowed = {"BF16": "bfloat16"}
    if dtype not in allowed:
        raise ValueError(
            f"{key}: unsupported dtype {dtype}, expected {tuple(allowed)}"
        )
    return allowed[dtype]


def _publication(cache, staging):
    """Build a native direct-I/O load plan without repacking the expert or Engram tables."""
    contract = build_v41_weight_contract()
    shapes = checkpoint_shapes()
    cfg = BackboneConfig()
    index = cache / "model.safetensors.index.json"
    weight_map = (
        json.loads(index.read_bytes())["weight_map"] if index.exists() else None
    )
    seen = set()
    names = {}
    pairs = {}
    files = []
    size = 0

    def add_file(path, records):
        nonlocal size
        length = path.stat().st_size
        meta = dict(
            file_name=path.name, state_dict=records, total_byte_size=length
        )
        filename = f"{len(files)}.json"
        (staging / filename).write_text(json.dumps(meta))
        files.append(filename)
        # Native plan_weight_load pads between files only.
        size = (size + 4095) // 4096 * 4096 + length

    for path in sorted(cache.glob("*.safetensors")):
        records = {}
        # safe_open verifies that the typed extents cover the file exactly.
        # HF offsets start after the eight-byte length and JSON header.
        with (
            safe_open(path, framework="pt", device="cpu") as shard,
            path.open("rb") as src,
        ):
            length = int.from_bytes(src.read(8), "little")
            header = json.loads(src.read(length))
            for raw in shard.keys():
                key = normalize_checkpoint_key(raw, cfg)
                if weight_map is not None and weight_map.get(raw) != path.name:
                    raise ValueError(
                        f"unexpected tensor {raw} in shard {path.name}"
                    )
                seen.add(raw)
                # MTP embedding and head are tied to the backbone.
                if key is None:
                    continue
                if key in names:
                    raise ValueError(f"duplicate checkpoint tensor {key}")
                spec = contract[key]
                entry = header[raw]
                dtype = _storage_dtype(key, entry["dtype"], contract)
                # F4 safetensors describe logical elements, whereas I8 and U8
                # checkpoints describe packed pairs, like the worker ABI.
                packed_shape = shapes[key]
                expected = (
                    (*packed_shape[:-1], 2 * packed_shape[-1])
                    if entry["dtype"] == "F4"
                    else packed_shape
                )
                if tuple(entry["shape"]) != expected:
                    raise ValueError(
                        f"{key}: shape {entry['shape']}, expected {expected}"
                    )
                names[key] = {"module_key": spec.group, "tensor_key": key}
                if spec.codec in ("wo_a", "wo_a_scale"):
                    pairs[key] = (path, raw)
                    continue
                begin, end = entry["data_offsets"]
                offset = 8 + length + begin
                if offset % getattr(torch, dtype).itemsize:
                    raise ValueError(
                        f"{key}: misaligned {dtype} offset {offset}"
                    )
                records[key] = dict(
                    dtype=dtype,
                    shape=shapes[key],
                    offset=offset,
                    byte_size=end - begin,
                )
        if records:
            link = staging / path.name
            link.symlink_to(path.resolve())
            add_file(link, records)
    if weight_map is not None and (missing := weight_map.keys() - seen):
        raise ValueError(f"missing indexed checkpoint tensor {min(missing)}")
    if missing := contract.keys() - names.keys():
        raise ValueError(
            f"missing {len(missing)} checkpoint tensors, including {min(missing)}"
        )

    def read(key):
        source, raw = pairs[key]
        with safe_open(source, framework="pt", device="cpu") as shard:
            return shard.get_tensor(raw)

    # A projection and its scales may reside in separate shards. Expand one
    # pair at a time; only the BF16 weight is published to the workers.
    if pairs:
        expanded = staging / "wo_a.bin"
        records = {}
        with expanded.open("wb") as out:
            for key in pairs:
                if key.endswith(".scale"):
                    del names[key]
                    continue
                scale = key.removesuffix("weight") + "scale"
                tensor = dequantize_wo_a(read(key), read(scale))
                records[key] = dict(
                    dtype="bfloat16",
                    shape=tensor.shape,
                    offset=out.tell(),
                    byte_size=tensor.nbytes,
                )
                out.write(tensor.view(torch.uint8).numpy())
        add_file(expanded, records)
    return size, names, files


def published_weights(weights_storage):
    """Borrow views from the worker's CUDA-registered shared memory."""
    groups = {}
    for key, spec in build_v41_weight_contract().items():
        if spec.codec != "wo_a_scale":
            groups.setdefault(spec.group, set()).add(key)
    weights = {}
    for group, expected in groups.items():
        tensors = weights_storage.get_tensor(group)
        if missing := expected - tensors.keys():
            raise ValueError(f"missing published tensor {min(missing)}")
        if extra := tensors.keys() - expected:
            raise ValueError(f"unexpected published tensor {min(extra)}")
        for key, tensor in tensors.items():
            if tensor.device.type != "cpu" or (
                ".engram.embed." in key and not tensor.is_pinned()
            ):
                raise ValueError(f"{key} requires pinned host storage")
        weights.update(tensors)
    return weights


def _native_owner(enable_hugetlbfs, enable_thp, allowed_numa_nodes):
    from batchgen.eventlog.process import native_log_level
    from batchgen.runtime.native_loader import core_engine

    return core_engine.Parameter_Server(
        native_log_level(), enable_hugetlbfs, enable_thp, allowed_numa_nodes
    )


class DeepSeekV41FlashParameterServer:
    """Keep the shared weights and metadata alive across phase switches."""

    def __init__(
        self,
        huggingface_ckpt_name,
        cache_dir,
        converted_ckpt_dir=None,
        enable_hugetlbfs=False,
        enable_thp=False,
        allowed_numa_nodes=(),
    ):
        if cache_dir is None:
            raise ValueError(
                f"{huggingface_ckpt_name} requires a raw safetensors cache_dir"
            )
        self.cache_dir = Path(cache_dir)
        self.converted_ckpt_dir = Path(
            converted_ckpt_dir or self.cache_dir / "converted_ckpt"
        )
        self.enable_hugetlbfs = enable_hugetlbfs
        self.enable_thp = enable_thp
        self.allowed_numa_nodes = allowed_numa_nodes
        self.parameter_server = None
        self._lock = Lock()

    def Init(self):
        with self._lock:
            if self.parameter_server is None:
                self.converted_ckpt_dir.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=self.converted_ckpt_dir) as tmp:
                    size, names, files = _publication(self.cache_dir, Path(tmp))
                    if size > V41_HOST_WEIGHT_BYTES:
                        raise ValueError(
                            f"V4.1 publication requires {size} bytes, exceeding host budget {V41_HOST_WEIGHT_BYTES}"
                        )
                    owner = _native_owner(
                        self.enable_hugetlbfs, self.enable_thp, self.allowed_numa_nodes
                    )
                    labels = (f"/shm_{uuid4()}", f"/shm_{uuid4()}")
                    owner.Init(*labels, size, tmp, names, files, [])
                self._labels = labels
                self.parameter_server = owner
            return self._labels
