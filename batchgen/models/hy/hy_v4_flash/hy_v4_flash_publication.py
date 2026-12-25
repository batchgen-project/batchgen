"""Native host publication of released text and vision tensors, including packed expert scales."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import torch

from .manifest import _checkpoint_entries, _unique_pairs
from batchgen.runtime.utils import preserve_module_shapes
from .manifest import Extent, PublicationManifest, Record, Shard, TensorRange
from .model import HyV4FlashForCausalLM
from .weight_map import audit, classify, expected_tensor_names
from .vision import HyV4FlashVisionEncoder
from .weights import dfly_schema, _module_name, _scale_shape, is_text_weight


def text_schema(config, *, load_dfly=False):
    """Derive the trained shapes without allocating parameter storage."""
    names = expected_tensor_names(config, quantization=config.quantization)
    with preserve_module_shapes(), torch.device("meta"):
        tensors = HyV4FlashForCausalLM(config).state_dict()
    schema = {}
    for name in names:
        if not is_text_weight(name):
            continue
        base = name.removesuffix("_scale_inv")
        tensor = tensors[_module_name(base)]
        if name != base:
            shape, dtype = _scale_shape(tensor), torch.bfloat16
        else:
            shape = tuple(tensor.shape)
            dtype = torch.float8_e4m3fn if name + "_scale_inv" in names else tensor.dtype
        schema[name] = TensorRange(0, shape, str(dtype).removeprefix("torch."))
    if load_dfly:
        schema.update(dfly_schema(config))
    return schema


def vision_schema(config):
    if config.vision_config is None:
        return {}
    with preserve_module_shapes(), torch.device("meta"):
        tower = HyV4FlashVisionEncoder(config.vision_config)
    return {"vit." + name: TensorRange(0, tuple(t.shape), "bfloat16")
            for name, t in tower.state_dict().items()}


def build_publication_manifest(directory, config, *, load_dfly=False):
    directory = Path(directory)
    index = json.loads((directory / "model.safetensors.index.json").read_text(),
                       object_pairs_hook=_unique_pairs)["weight_map"]
    audit(index, config, quantization=config.quantization)
    schema = text_schema(config, load_dfly=load_dfly) | vision_schema(config)
    by_path = defaultdict(set)
    for name, filename in index.items():
        path = Path(filename)
        if path.name != filename or path.suffix != ".safetensors":
            raise ValueError(f"Invalid HY4 Flash shard {filename!r}")
        by_path[directory / path].add(name)

    served = defaultdict(list)
    deferred = Counter()
    types = {"F32": "float32", "BF16": "bfloat16", "F8_E4M3": "float8_e4m3fn", "I32": "int32"}
    lookup = None
    for path, name, reader in _checkpoint_entries(by_path):
        group, is_deferred = classify(name, load_dfly=load_dfly)
        if is_deferred:
            deferred[group] += 1
            continue
        header = reader.get_slice(name)
        entry = schema[name]
        if (name.startswith("model.dfly_layers.") and name.endswith(".learnable_sink_param")
                and header.get_dtype() == "F32"):
            entry = schema[name] = TensorRange(0, entry.shape, "float32")
        if tuple(header.get_shape()) != entry.shape or types.get(header.get_dtype()) != entry.dtype:
            raise ValueError(f"{name}: expected {entry.shape} {entry.dtype}, "
                             f"got {header.get_shape()} {header.get_dtype()}")
        if name.startswith("model.dfly_layers.") and name.endswith("_scale_inv"):
            scales = reader.get_tensor(name)
            if not (torch.isfinite(scales) & (scales > 0)).all():
                raise ValueError(f"{name}: invalid DFly scale values")
        if name.endswith(".lookup_table"):
            table = reader.get_tensor(name)
            if table[config.engram["pad_id"]].item() != 91804 or (
                    lookup is not None and not torch.equal(table, lookup)):
                raise ValueError(f"{name}: inconsistent released Engram vocabulary")
            lookup = table
        served[path].append(name)

    shards = []
    for path, names in served.items():
        records, extents, offset = {}, [], 0
        for name in sorted(names, key=lambda n: (-schema[n].itemsize, n)):
            entry = schema[name]
            tensor = TensorRange(offset, entry.shape, entry.dtype)
            extent = Extent(name, tensor)
            extents.append(extent)
            # Module leases expose the original packed storage, including Engram
            # tables. Worker attachment borrows a view from the one shared owner.
            module, _, leaf = name.rpartition(".")
            records[name] = Record(extent, tensor, module, leaf)
            offset += tensor.byte_size
        shards.append(Shard(path, path.with_suffix(".json").name, path.with_suffix(".bin").name,
                            tuple(extents), records))
    return PublicationManifest(tuple(shards), dict(deferred), load_dfly=load_dfly)
