"""Host-authoritative HY4 A49B text weights and wrapper leases (C6)."""

import json
import logging
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from types import SimpleNamespace
from uuid import uuid4

import torch
from safetensors import safe_open

from .config import HyV4Config, load_checkpoint_config, refuse_debug_num_layers
from .fp8_config import validate_fp8_config
from .hy_v4_native import NativeParameterServer
from .model import HyV4ForCausalLM, HyV4IndexerProjections
from .vision import HyV4VisionEncoder
from .weight_map import (
    GROUP_DFLY,
    GROUP_VIT,
    attention_module_type,
    classify,
    expected_header_dtype,
    expected_tensor_names,
    refuse_deferred_key,
    refuse_deferred_requests,
)
from .weights import _target_name

logger = logging.getLogger(__name__)

_ATTN_NORMS = {"q_a_layernorm.weight", "kv_a_layernorm.weight"}
_EXPERT_PROJECTIONS = ("gate_proj.weight", "up_proj.weight", "down_proj.weight")


@contextmanager
def _true_module_shapes():
    """Suspend the server's torch module-initializer patch while building.

    Inside the server process, ``batchgen.runtime.utils.config_torch_module_initializer``
    wraps every ``torch.nn`` module ``__init__`` to replace each parameter with
    a ``zeros(1)`` placeholder (host weights come from the parameter server,
    never from nn init). The HY4 skeleton exists only to derive true names and
    shapes for the publication manifest, so it must be built with the original
    initializers; the wrapper keeps them reachable via ``functools.wraps``
    (``__wrapped__``). The patch is restored on exit, whatever happens.
    """
    saved = {}
    for name, module in torch.nn.modules.__dict__.items():
        if (
            isinstance(module, type)
            and issubclass(module, torch.nn.Module)
            and hasattr(module.__init__, "__wrapped__")
        ):
            saved[module] = module.__init__
            module.__init__ = module.__init__.__wrapped__
    try:
        yield
    finally:
        for module, patched in saved.items():
            module.__init__ = patched


def _build_skeleton(config, model_cls=HyV4ForCausalLM, *, include_vision=True):
    with _true_module_shapes(), torch.device("meta"):
        model = model_cls(config)
        if include_vision and config.vision_config is not None:
            model.vit = HyV4VisionEncoder(config.vision_config)
        for layer, indexer_type in zip(model.model.layers, config.indexer_types, strict=True):
            if indexer_type == "full":
                layer.self_attn.indexer = HyV4IndexerProjections(config)
    return model.eval()


def _unique_json_members(pairs, *, source="HY4 checkpoint index"):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"{source} has duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _read_index(checkpoint_dir, config, load_dfly: bool = False):
    index_path = checkpoint_dir / "model.safetensors.index.json"
    with index_path.open(encoding="utf-8") as stream:
        index = json.load(stream, object_pairs_hook=_unique_json_members)
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"HY4 checkpoint index {index_path} requires a nonempty weight_map")

    expected = expected_tensor_names(config)
    shared_layers = {
        f"model.layers.{layer}" for layer, indexer_type in enumerate(config.indexer_types)
        if indexer_type == "shared"
    }
    by_shard = defaultdict(set)
    for name, filename in weight_map.items():
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"HY4 checkpoint tensor {name!r} has invalid shard {filename!r}")
        shard = Path(filename)
        if shard.is_absolute() or ".." in shard.parts:
            raise ValueError(f"HY4 checkpoint tensor {name!r} has invalid shard {filename!r}")
        if name not in expected:
            kind = "unexpected"
            # Indexer names are strictly schedule-dependent, including within a shard.
            layer_prefix, separator, _ = name.partition(".self_attn.indexer.")
            if separator and layer_prefix in shared_layers:
                kind = "unexpected non-full-layer indexer"
            raise ValueError(f"HY4 {kind} tensor {name!r} in shard {filename!r}")
        by_shard[checkpoint_dir / shard].add(name)

    if load_dfly and not config.dfly_config.get("dfly_num_hidden_layers"):
        raise ValueError("HY4 load_dfly requires a checkpoint DFly configuration")
    classified = {name: classify(name, load_dfly=load_dfly) for name in expected}
    missing = sorted(name for name in expected - weight_map.keys() if not classified[name][1])
    if missing:
        kind = "model" if any(name.startswith("vit.") for name in missing) else "text"
        raise ValueError(
            f"HY4 checkpoint index {index_path} missing {len(missing)} required "
            f"{kind} tensors (first: {missing[:5]})"
        )
    return by_shard, classified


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


def _checked_target(name, shard, params, seen):
    target = _target_name(name)
    if target not in params:
        raise KeyError(f"HY4 tensor {name!r} in shard {shard} maps to unknown {target!r}")
    if target in seen:
        raise ValueError(f"HY4 tensor {name!r} in shard {shard} repeats target {target!r}")
    return target


def _check_shape(name, shard, expected, actual):
    if expected != actual:
        raise ValueError(
            f"HY4 shape mismatch for {name!r} in shard {shard}: "
            f"expected {tuple(expected)}, got {tuple(actual)}"
        )


def _check_coverage(params, seen):
    missing = sorted(params.keys() - seen.keys())
    if missing:
        raise ValueError(f"HY4 checkpoint misses skeleton parameters (first: {missing[:5]})")


def _dfly_parameters(config):
    """Derive checkpoint shapes from the consuming head, including fixed bundles."""
    from batchgen.speculative.algorithms.mtp import HyV4DflyConfig, HyV4DflyHead

    head_config = SimpleNamespace(
        **vars(config),
        dfly_num_hidden_layers=config.dfly_config["dfly_num_hidden_layers"],
        dfly_block_size=config.dfly_config.get("dfly_block_size", HyV4DflyConfig.dfly_block_size),
        dfly_attn_causal=config.dfly_config.get("dfly_attn_causal", HyV4DflyConfig.dfly_attn_causal),
        # Match native_config: correction consumes two hidden vectors and
        # projects through one hidden-width intermediate, replicated per rank.
        hidden_correction_intermediate_size=config.hidden_size,
    )
    with _true_module_shapes(), torch.device("meta"):
        head = HyV4DflyHead(head_config)
    return {
        "model.dfly_layers." + name.removeprefix("layers."): tensor
        for name, tensor in head.named_parameters()
    }


def _load_weights(by_shard, classified, skeleton):
    params = dict(skeleton.named_parameters())
    dfly = (_dfly_parameters(skeleton.config)
            if any(group == GROUP_DFLY and not deferred for group, deferred in classified.values())
            else {})
    state_dict = {}
    loaded = Counter()
    deferred = Counter({GROUP_DFLY: 0, GROUP_VIT: 0})
    for shard, name, reader in _checkpoint_entries(by_shard):
        group, is_deferred = classified[name]
        if is_deferred:
            deferred[group] += 1
            continue
        # DFly is a checkpoint-named resident bundle, not target-layer modules.
        target = name if group == GROUP_DFLY else _checked_target(name, shard, params, state_dict)
        if skeleton.config.quantization == "fp8":
            hdr_dtype = reader.get_slice(name).get_dtype()
            if hdr_dtype not in expected_header_dtype(name, group, "fp8"):
                raise ValueError(f"unexpected HY4 FP8 checkpoint dtype {hdr_dtype} for {name}")
        tensor = reader.get_tensor(name)
        expected_params = dfly if group == GROUP_DFLY else params
        _check_shape(name, shard, expected_params[target].shape, tensor.shape)
        if group in (GROUP_DFLY, GROUP_VIT) or name.endswith(".learnable_sink_param"):
            allowed = expected_header_dtype(name, group, skeleton.config.quantization)
            dtype = {torch.bfloat16: "BF16", torch.float32: "F32"}.get(tensor.dtype)
            if dtype not in allowed:
                raise ValueError(
                    f"HY4 dtype mismatch for {name!r} in shard {shard}: "
                    f"expected {' or '.join(allowed)}, got {tensor.dtype}"
                )
        state_dict[target] = tensor
        loaded[group] += 1

    _check_coverage(params, state_dict)
    return state_dict, {"loaded": dict(loaded), "deferred": dict(deferred)}


def _partition_weights(skeleton, state_dict):
    resident = state_dict.copy()
    modules = {}
    for i, layer in enumerate(skeleton.model.layers):
        attn_path = f"model.layers.{i}.self_attn."
        attn = {}
        indexer = {}
        for name, _ in layer.self_attn.named_parameters():
            if name.startswith("indexer."):
                indexer[name.removeprefix("indexer.")] = resident[attn_path + name]
            elif name not in _ATTN_NORMS:
                attn[name] = resident.pop(attn_path + name)
        modules[f"{attention_module_type(skeleton.config, i)}_{i}"] = attn
        if indexer:
            modules[f"indexer_{i}"] = indexer

        if i < skeleton.config.first_k_dense_replace:
            continue
        mlp_path = f"model.layers.{i}.mlp."
        if skeleton.config.quantization == "fp8":
            for j, expert in enumerate(layer.mlp.experts):
                weights = {key: resident.pop(f"{mlp_path}experts.{j}.{key}")
                           for key, _ in expert.named_parameters()}
                modules[f"expert_{i}_{j}"] = weights
                modules[f"routed_expert_{i}_{j}"] = weights
        else:
            gate_up = resident.pop(mlp_path + "experts_gate_up")
            down = resident.pop(mlp_path + "experts_down")
            for j in range(skeleton.config.n_routed_experts):
                gate, up = gate_up[j].chunk(2, dim=0)
                weights = dict(zip(_EXPERT_PROJECTIONS, (gate, up, down[j]), strict=True))
                modules[f"expert_{i}_{j}"] = weights
                modules[f"routed_expert_{i}_{j}"] = weights
        shared = {
            name: resident.pop(mlp_path + "shared_" + name) for name in _EXPERT_PROJECTIONS
        }
        modules[f"expert_{i}_-1"] = shared
        modules[f"shared_expert_{i}"] = shared
    return resident, modules


def _validate_weight_format(config):
    config.validate()
    if config.quantization == "fp8" and config.quantization_config is not None:
        validate_fp8_config(config.quantization_config)
    elif config.quantization != "bf16":
        raise NotImplementedError(
            f"HyV4ParameterServer: checkpoint quantization={config.quantization!r} "
            "is not implemented"
        )


class HyV4ParameterServer:
    """Load indexed CPU tensors using safetensors' file-backed mappings.

    Treat the returned tensors as read-only. `state_dict` uses eager model
    parameter names and retains the fused sources. `skeleton_state_dict`
    holds embedding, head, iHC, norms, dense MLP, router and full-layer indexer
    weights for the resident part of a streamed model. The meta graph itself
    stays unmaterialized. Deferred DFly entries are checked against
    shard headers and counted without fetching their tensors. With load_dfly,
    every configured DFly tensor is required and published under its checkpoint
    name in both dfly_state_dict and the resident skeleton_state_dict.
    """

    def __init__(self, checkpoint_dir: str | Path, config: HyV4Config, *,
                 load_dfly: bool = False):
        _validate_weight_format(config)
        self.load_dfly = load_dfly
        by_shard, classified = _read_index(Path(checkpoint_dir), config, load_dfly=load_dfly)
        self.skeleton = _build_skeleton(config)
        self.state_dict, self.load_summary = _load_weights(by_shard, classified, self.skeleton)
        self.skeleton_state_dict, self._module_weights = _partition_weights(
            self.skeleton, self.state_dict
        )
        self.dfly_state_dict = (
            {name: tensor for name, tensor in self.skeleton_state_dict.items()
             if name.startswith("model.dfly_layers.")}
            if load_dfly else None
        )
        logger.info("HY4 checkpoint tensor counts: %s", self.load_summary)

    def get_weights(self, key: str) -> dict[str, torch.Tensor]:
        """Lease module-local names. Expert aliases share the same tensor views."""
        refuse_deferred_key(key, load_dfly=self.load_dfly)
        if self.load_dfly and key in ("dfly", GROUP_DFLY, "model.dfly_layers"):
            return self.dfly_state_dict.copy()
        if key not in self._module_weights:
            raise KeyError(f"HY4 parameter server has no module key {key!r}")
        return self._module_weights[key].copy()

    def free_weights_buffer_async(self, key: str) -> None:
        """Host lease release is a no-op. The authoritative CPU weights stay owned here."""


class HyV4NativeParameterServer:
    """Family adapter for the manager's local native publication protocol."""

    def __init__(self, huggingface_ckpt_name, cache_dir, converted_ckpt_dir,
                 enable_hugetlbfs, enable_thp, debug_num_layers=None, *,
                 requested_weight_keys=(), num_hidden_layers=None, load_dfly: bool = False,
                 allowed_numa_nodes=()):
        refuse_debug_num_layers(debug_num_layers)
        refuse_deferred_requests(requested_weight_keys, load_dfly=load_dfly)
        self.load_dfly = load_dfly
        self.huggingface_ckpt_name = huggingface_ckpt_name
        self.cache_dir = Path(cache_dir)
        self.converted_ckpt_dir = str(
            Path(converted_ckpt_dir) if converted_ckpt_dir is not None
            else self.cache_dir / "converted_ckpt"
        )
        self.enable_hugetlbfs = enable_hugetlbfs
        self.enable_thp = enable_thp
        self.allowed_numa_nodes = allowed_numa_nodes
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
                load_dfly=self.load_dfly,
            )
            # Imported here: hy_v4_publication imports loader helpers from this module.
            from .hy_v4_publication import build_publication_manifest
            manifest = build_publication_manifest(
                self.cache_dir, config, load_dfly=self.load_dfly,
                converted_ckpt_dir=self.converted_ckpt_dir,
            )
            manifest.validate_converted(Path(self.converted_ckpt_dir))
            labels = (f"/shm_{uuid4()}", f"/shm_{uuid4()}")
            owner = NativeParameterServer(self.enable_hugetlbfs, self.enable_thp, self.allowed_numa_nodes)
            owner.Init(
                *labels, manifest.reservation_bytes, self.converted_ckpt_dir,
                manifest.name_map, [shard.json_name for shard in manifest.shards], [],
            )
            self._labels = labels
            self.parameter_server = owner
            return labels
