"""Strict checkpoint loading for the HY4 Flash eager decoder."""

from contextlib import ExitStack
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .engram import hash_parameters
from .manifest import _unique_pairs
from .weight_map import GROUP_VIT, audit, classify, expected_tensor_names, refuse_deferred_key


def is_text_weight(name):
    group, deferred = classify(name)
    return not deferred and group != GROUP_VIT


def _module_name(name):
    if ".hc_pre." in name:
        name = name.replace(".hc_pre.", ".")
        if name.endswith(".hc_fn"):
            return name + ".weight"
    if name == "model.hc_head.hc_head_fn":
        return name + ".weight"
    return name


def _scale_shape(weight):
    return (*weight.shape[:-2], (weight.size(-2) + 127) // 128, (weight.size(-1) + 127) // 128)


def dequantize_block_fp8(weight, scale_inv):
    if (weight.dtype != torch.float8_e4m3fn or scale_inv.dtype != torch.bfloat16
            or scale_inv.shape != _scale_shape(weight)):
        raise ValueError(f"Invalid FP8 block or scale grid {weight.shape}, {scale_inv.shape}")
    rows, cols = weight.shape[-2:]
    scale = scale_inv.repeat_interleave(128, -2).repeat_interleave(128, -1)
    return (weight.float() * scale[..., :rows, :cols]).bfloat16()


@torch.no_grad()
def _load_text(model, names, read, quantization):
    expected = expected_tensor_names(model.config, quantization=quantization)
    expected = {name for name in expected if is_text_weight(name)}
    if names != expected:
        raise ValueError(f"MISSING {sorted(expected - names)}, UNEXPECTED {sorted(names - expected)}")
    params = model.state_dict()
    base = sorted(n for n in names if not n.endswith("_scale_inv"))
    if {_module_name(n) for n in base} != params.keys():
        raise ValueError("Checkpoint and eager module parameter inventories disagree")
    # Validate the entire checkpoint before writing any parameter. Sharded reads
    # are mmap-backed, so validation need not keep extra expert matrices in RAM.
    first_table = None
    for n in base:
        src, dst = read(n), params[_module_name(n)]
        scaled = n + "_scale_inv" in names
        dtype = torch.float8_e4m3fn if scaled else dst.dtype
        if src.shape != dst.shape or src.dtype != dtype:
            raise ValueError(f"{n}: expected {dst.shape} {dtype}, got {src.shape} {src.dtype}")
        if scaled:
            scales = read(n + "_scale_inv")
            if scales.shape != _scale_shape(src) or scales.dtype != torch.bfloat16:
                raise ValueError(f"{n}: invalid FP8 scale grid {scales.shape} {scales.dtype}")
        if n.endswith(".lookup_table"):
            layer = int(n.split(".")[2])
            engram = model.model.layers[layer].engram_layer
            hash_parameters(src, engram.pad_id, engram.vocab_size, engram.seed, engram.layer_number)
            if first_table is not None and not torch.equal(src, first_table):
                raise ValueError(f"{n}: inconsistent repeated Engram lookup_table")
            first_table = src
    for n in base:
        src, dst = read(n), params[_module_name(n)]
        if n + "_scale_inv" in names:
            scale = read(n + "_scale_inv")
            if src.ndim == 3:
                for e in range(len(src)):
                    dst[e].copy_(dequantize_block_fp8(src[e], scale[e]))
            else:
                dst.copy_(dequantize_block_fp8(src, scale))
        else:
            dst.copy_(src)
    for layer in model.model.layers:
        if layer.engram_layer is not None:
            layer.engram_layer.prepare_hash()
    return len(names)


def load_eager_state(model, tensors, *, quantization=None):
    """Load exactly the text subset. Explicit requests to load auxiliary keys fail."""
    for key in tensors:
        refuse_deferred_key(key)
    if quantization is None:
        quantization = model.config.quantization
    return _load_text(model, set(tensors), tensors.__getitem__, quantization), []


def load_eager_checkpoint(model, directory, *, quantization=None):
    """Audit the entire indexed release, load text tensors, return unloaded non-text names."""
    if quantization is None:
        quantization = model.config.quantization
    directory = Path(directory)
    manifest = json.loads((directory / "model.safetensors.index.json").read_text(),
                          object_pairs_hook=_unique_pairs)["weight_map"]
    audit(manifest, model.config, quantization=quantization)
    deferred = sorted(n for n in manifest if not is_text_weight(n))
    with ExitStack() as stack:
        shards = {}
        for shard in set(manifest.values()):
            handle = stack.enter_context(safe_open(directory / shard, framework="pt", device="cpu"))
            if set(handle.keys()) != {k for k, v in manifest.items() if v == shard}:
                raise ValueError(f"Shard {shard} disagrees with its manifest")
            shards[shard] = handle

        def read(name):
            return shards[manifest[name]].get_tensor(name)

        loaded = _load_text(model, manifest.keys() - deferred, read, quantization)
    return loaded, deferred


def dfly_schema(config):
    """Released native DFly shapes, independent of the speculative runtime."""
    from .manifest import TensorRange
    from .serving_dfly import HyV4FlashDflySpec
    from .weight_map import DRAFT_QUANTIZED

    spec = HyV4FlashDflySpec.from_config(config)
    if config.quantization not in ("bf16", "fp8") or not config.sandwich_norm:
        raise ValueError("Unsupported Flash DFly precision or normalization")
    h, n = config.hidden_size, config.num_attention_heads
    m = config.dfly_config.get("dfly_intermediate_size")
    if m is None:
        m = 3 * h
    q, k = config.q_lora_rank, config.kv_lora_rank
    d, r, v = config.qk_nope_head_dim, config.qk_rope_head_dim, config.v_head_dim
    correction = config.dfly_config.get("hidden_correction_intermediate_size")
    if correction is None:
        correction = h
    shapes = {
        "confidence_head.proj.weight": (1, h), "confidence_head.proj.bias": (1,),
        "final_norm.weight": (h,), "hidden_correction.down_proj.weight": (h, correction),
        "hidden_correction.embed_norm.weight": (h,), "hidden_correction.hidden_norm.weight": (h,),
        "hidden_correction.gate_proj.weight": (correction, 2*h),
        "hidden_correction.up_proj.weight": (correction, 2*h),
        "mtp_fusion.eh_proj.weight": (h, 2*h), "mtp_fusion.enorm.weight": (h,),
        "mtp_fusion.gate": (h,), "mtp_fusion.hnorm.weight": (h,),
    }
    layer = {
        "input_layernorm.weight": (h,), "post_attention_layernorm.weight": (h,),
        "mlp.down_proj.weight": (h, m), "mlp.gate_proj.weight": (m, h), "mlp.up_proj.weight": (m, h),
        "self_attn.kv_a_layernorm.weight": (k,), "self_attn.kv_a_proj_with_mqa.weight": (k+r, h),
        "self_attn.kv_b_proj.weight": (n*(d+v), k), "self_attn.learnable_sink_param": (n,),
        "self_attn.linear_gate.weight": (n*v, h), "self_attn.o_proj.weight": (h, n*v),
        "self_attn.q_a_layernorm.weight": (q,), "self_attn.q_a_proj.weight": (q, h),
        "self_attn.q_b_proj.weight": (n*(d+r), q), "self_attn.post_proj_norm.weight": (h,),
    }
    prefix = "model.dfly_layers."
    schema = {prefix + key: TensorRange(0, shape, "bfloat16") for key, shape in shapes.items()}
    for i in range(spec.dfly_num_hidden_layers):
        for key, shape in layer.items():
            name = f"{prefix}{i}.{key}"
            scaled = config.quantization == "fp8" and key in DRAFT_QUANTIZED
            schema[name] = TensorRange(0, shape, "float8_e4m3fn" if scaled else "bfloat16")
            if scaled:
                grid = tuple((x+127)//128 for x in shape)
                schema[name + "_scale_inv"] = TensorRange(0, grid, "bfloat16")
    return schema


def load_dfly_state(config, read_module):
    """Borrow original CPU storage. Never dequantize the six native projections."""
    state, modules = {}, {}
    for name, entry in dfly_schema(config).items():
        parent, _, leaf = name.rpartition(".")
        if parent not in modules:
            modules[parent] = read_module(parent)
        tensor = modules[parent].get(leaf)
        allowed = (torch.float32, torch.bfloat16) if leaf == "learnable_sink_param" else (getattr(torch, entry.dtype),)
        if (tensor is None or tensor.device.type != "cpu" or tensor.dtype not in allowed
                or tuple(tensor.shape) != entry.shape):
            raise ValueError(f"Missing or invalid published Flash DFly tensor {name}")
        if leaf.endswith("_scale_inv") and not (torch.isfinite(tensor) & (tensor > 0)).all():
            raise ValueError(f"Invalid published DFly scale {name}")
        state[name] = tensor
    return state
