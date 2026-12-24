"""Resolve the V4.1-Flash worker layout and its weight and KV geometry."""

from functools import lru_cache
from math import prod

import torch

from batchgen.config.config import (
    EngineConfig,
    ModelConfig,
    prefill_token_cap_for_mode,
)
from batchgen.hardware.machine_family import (
    MachineFamily,
    classify_machine_family,
    detect_device_facts,
)
from batchgen.models.kv_profiles import (
    DEEPSEEK_V41_FLASH_PROFILE,
    ensure_default_kv_catalog,
)

from .Parallel_Strategy_Manager import plan_layout
from .set_basic_config import (
    DeepSeekV41FlashBasicConfig,
    DeepSeekV41FlashConfig,
    checkpoint_shapes,
)
from .tensor_contract import build_v41_weight_contract

MODULE_CONTRACT = {
    "purpose": "Plan V4.1 server phases, module shapes and host capacity before native initialization.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "DeepSeekV41FlashInitializer.engine_config",
        "DeepSeekV41FlashInitializer.model_config",
        "DeepSeekV41FlashInitializer.loaded_model_config",
        "DeepSeekV41FlashInitializer.core_engine",
    ),
    "allowed_collaborators": (
        "batchgen.config.config",
        "batchgen.hardware.machine_family",
        "batchgen.models.kv_profiles",
        "batchgen.runtime.native_loader",
        "batchgen.models.deepseek.deepseekv41_flash.Parallel_Strategy_Manager",
        "batchgen.models.deepseek.deepseekv41_flash.serving_model",
        "batchgen.models.deepseek.deepseekv41_flash.set_basic_config",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
    ),
}


def _module_shapes():
    """Group by native publication unit. Only wo_a scales are consumed at load."""
    shapes = checkpoint_shapes()
    groups = {}
    for key, spec in build_v41_weight_contract().items():
        if spec.codec != "wo_a_scale":
            groups.setdefault(spec.group, {})[key] = list(shapes[key])
    return groups


@lru_cache(maxsize=1)
def _streamed_layer_bytes() -> int:
    """Union of _LayerCopies names per parity slot, after publication."""
    shapes = checkpoint_shapes()
    slots = ({}, {})
    for key, shape in shapes.items():
        if not key.startswith("layers."):
            continue
        _, layer, name = key.split(".", 2)
        if not name.startswith(("attn.", "ffn.")) or name == "attn.wo_a.scale":
            continue
        if name in ("attn.attn_sink", "ffn.gate.bias", "ffn.gate.bias_vl"):
            size = 4
        elif name == "attn.wo_a.weight":
            size = 2  # Published BF16, its scale was consumed by the loader.
        elif name.endswith(".scale") or key.removesuffix("weight") + "scale" in shapes:
            size = 1  # Includes already packed FP4 pairs.
        else:
            size = 2
        slot = slots[int(layer) % 2]
        if slot.setdefault(name, (shape, size)) != (shape, size):
            raise ValueError(f"incompatible V4.1 streamed slot for {key}")
    return sum(prod(shape) * size for slot in slots for shape, size in slot.values())


def deepseek_v41_flash_prefill_prefix_pool_workspace_bytes(
    rich: DeepSeekV41FlashConfig, max_chunk_tokens: int
) -> int:
    """DP8 per-rank workspace reservation, excluding the separately budgeted K pool.

    T counts packed queries. CSA2 visits one sequence at a time. Prefix pages
    are read in place from host. Each nonempty segment may have its own final
    partial page, so T independent one-token segments attain T side pages.
    The tensor layout excludes CUDA caching allocator fragmentation.
    """
    t, width = max_chunk_tokens, rich.serving_max_length
    if any(type(n) is not int or n < 1 for n in (t, width)):
        raise ValueError(f"invalid V4.1 prefill dimensions: {t=}, {width=}")
    bf, fp, i64 = 2, 4, 8
    h, d, hc = rich.hidden_size, rich.head_dim, rich.hc_mult
    profile = DEEPSEEK_V41_FLASH_PROFILE
    side_page = (
        profile.page_size * (profile.compressed_bytes_per_token + profile.indexer_bytes_per_token)
        + rich.engram_max_ngram_size * i64  # length and token history
        + sum(2 * d * fp for i in rich.kv_source_layer_ids if rich.compress_ratios[i] == 2)
    )
    side = (t + 1) * side_page  # one scratch page for masked writes
    # HC residual, normalized input, output, pre/post and combination matrices.
    packed = t * ((hc + 2) * h * bf + (2 + hc) * hc * fp)
    block = rich.candidate_block_size
    candidates = min(rich.candidate_topk_blocks, (width + block - 1) // block)
    k = min(rich.index_topk, width)
    selection = t * (candidates + k) * i64

    # serving_csa2._index caps score elements and tiles the key axis.
    n = min(t, width)
    queries = min(n, max(1, min(128, (1 << 22) // width)))
    keys = min(width, 4096)
    heads = rich.index_n_heads
    indexer = (
        n * heads * (rich.index_head_dim + 1) * bf
        + keys * rich.index_head_dim * bf
        + queries * (3 * heads * keys * bf + 2 * width * bf)
    )
    # Q, KV, qa, normalized qr, quantized qr and the packed window survive
    # through selection and sparse attention. Dense projections use 1x32 MX.
    def mx(dim):
        return dim + dim // 32

    q = rich.num_attention_heads * d
    projected = n * (
        (2 * rich.q_lora_rank + q + d) * bf + mx(rich.q_lora_rank) + profile.k_head_dim
    )
    tile = min(n, 128)
    window = tile * rich.sliding_window * (d * bf + i64 + 1)
    # _unpack_e2m1 retains codes, a boolean mask, magnitude, values,
    # negated values and the FP32 where result while unpacking the extras.
    unpack = tile * k * (2 * (d // 2 + d // 16) + d * (2 + 4 * fp))
    gathered = tile * (rich.sliding_window + k) * (d * bf + i64 + 1)
    out = rich.o_groups * rich.o_lora_rank
    output_projection = n * ((2 * q + out) * bf + mx(out))
    attention = projected + max(
        indexer, n * q * bf + window + max(unpack, gathered), output_projection
    )

    # serving_moe.PREFILL_MOE_CHUNK_ROWS and serving_fp4_moe._route_layout.
    # Use the larger of the two supported grouped down-projection layouts.
    rows = min(t, 16384)
    routes = rows * rich.num_experts_per_tok
    experts, inner = rich.n_routed_experts, rich.moe_intermediate_size
    capacity = (routes + 3 * min(experts, routes)) // 4 * 4
    scales = (capacity + 127 * experts) // 128 * 128
    marlin = (routes * (3 * inner + h) + rows * h) * bf
    # Native MX holds both the GEMM result and its padded copy for shared rows.
    native = (
        (capacity * (2 * inner + 2 * h) + rows * h) * bf
        + capacity * inner + scales * (inner // 32)
    )
    moe = rows * h * bf + routes * (i64 + fp) + max(marlin, native)
    tensors = _streamed_layer_bytes() + side + packed + selection + max(attention, moe)
    # Reserve 25% for fragmented CUDA allocator blocks and a fixed 2 GiB
    # before the pool consumes the remaining free memory. These are policy
    # allowances, not measured allocator peaks.
    fragmentation = (tensors + 3) // 4
    base_slack = 2 * 2**30
    return tensors + fragmentation + base_slack


class DeepSeekV41FlashInitializer:
    def __init__(self, input_arguments, *, serving_model_factory=None):
        args = input_arguments
        ensure_default_kv_catalog()
        if getattr(args, "debug_num_layers", None) is not None:
            raise ValueError("deepseek_v41 does not support debug_num_layers")
        if getattr(args, "pre_dequantize_weights", False):
            raise ValueError(
                "deepseek_v41 does not support pre_dequantize_weights"
            )
        basic = DeepSeekV41FlashBasicConfig(
            args.gpu_arch,
            **{
                field: getattr(args, field, None)
                for field in (
                    "weight_dtype",
                    "kv_dtype",
                    "attention_dtype",
                    "activation_dtype",
                    "expert_dtype",
                    "scale_dtype",
                )
            },
        )
        basic.world_size = args.world_size
        basic.rank = getattr(args, "rank", 0)
        basic.device = getattr(args, "device", basic.rank)
        basic.device_torch = torch.device("cuda", basic.device)
        family = getattr(args, "machine_family", None)
        if family is None:
            family = classify_machine_family(detect_device_facts(basic.device))
        basic.machine_family = MachineFamily(family)
        basic.server_layout = plan_layout(args, basic.machine_family)
        expected = (
            "hopper"
            if basic.machine_family in (MachineFamily.H20, MachineFamily.H200)
            else "blackwell"
        )
        if basic.gpu_arch != expected:
            raise ValueError(f"{family} requires gpu_arch={expected}")
        basic.num_queries = getattr(args, "num_queries", 0)
        prompt = getattr(args, "max_prompt_length", None)
        if prompt is None:
            prompt = getattr(args, "padding_length", None)
        basic.set_max_prompt_length(prompt)
        basic.max_decoding_length = args.max_decoding_length
        for name, value in (
            ("max_prompt_length", prompt),
            ("max_decoding_length", args.max_decoding_length),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"deepseek_v41 invalid {name}={value!r}")

        cache = getattr(args, "cache_dir", None)
        rich = (
            DeepSeekV41FlashConfig.from_dir(cache)
            if cache is not None
            else DeepSeekV41FlashConfig()
        )
        rich._name_or_path = getattr(
            args, "huggingface_ckpt_name", "deepseek_v41"
        )
        self.loaded_model_config = rich
        if serving_model_factory is None:
            from .serving_model import create_serving_model

            serving_model_factory = create_serving_model
        if not callable(serving_model_factory):
            raise TypeError("V4.1 requires a callable serving_model_factory")
        rich.serving_model_factory = serving_model_factory
        rich.prefill_prefix_pool_workspace_bytes_fn = (
            deepseek_v41_flash_prefill_prefix_pool_workspace_bytes
        )
        self.model_config = ModelConfig()
        for field in (
            *vars(self.model_config),
            "compressed_kv_dim",
            "first_k_dense_replace",
            "index_topk",
            "index_head_dim",
        ):
            setattr(self.model_config, field, getattr(rich, field))
        self.engine_config = engine = EngineConfig(Basic_Config=basic)
        engine.EP_Config.enable = True
        engine.EP_Config.num_local_expert_per_layer = (
            rich.n_routed_experts // basic.server_layout.decode.moe.group_size
        )
        buffers = engine.GPU_Buffer_Config
        buffers.num_prefill_module_buffer = {}
        buffers.num_decoding_module_buffer = {}
        buffers.module_shapes = _module_shapes()

        budget = args.host_kv_cache_size
        if (
            type(budget) not in (int, float)
            or budget <= 0
            or int(budget * 2**30) != budget * 2**30
        ):
            raise ValueError(f"invalid host_kv_cache_size in GiB: {budget!r}")
        self.host_kv_cache_byte_size = int(budget * 2**30)
        profile = DEEPSEEK_V41_FLASH_PROFILE
        kv = engine.KV_Storage_Config
        kv.reserved_length = prompt + args.max_decoding_length
        deployed = getattr(args, "max_model_len", None)
        if type(deployed) is int and deployed > 0:
            kv.reserved_length = max(kv.reserved_length, deployed)
        rich.serving_max_length = kv.reserved_length
        if kv.reserved_length > rich.max_position_embeddings:
            raise ValueError(
                f"deepseek_v41 exceeds max_position_embeddings={rich.max_position_embeddings}"
            )
        batching = engine.Module_Batching_Config
        batching.prefill_prefix_pool_workspace_bytes = (
            deepseek_v41_flash_prefill_prefix_pool_workspace_bytes(
                rich, prefill_token_cap_for_mode(batching, basic.prefill_moe_mode)
            )
        )
        kv.slot_byte_size = profile.bytes_per_sequence(kv.reserved_length)
        kv.storage_byte_size = self.host_kv_cache_byte_size
        kv.num_host_slots = kv.storage_byte_size // kv.slot_byte_size
        if not kv.num_host_slots:
            raise ValueError(
                f"deepseek_v41 host KV requires at least {kv.slot_byte_size} bytes"
            )
        for pages in (
            engine.Host_Paged_KV_Config,
            engine.Device_Paged_KV_Config,
        ):
            pages.num_layers = profile.num_layers
            pages.num_k_heads = profile.num_k_heads
            pages.k_head_dim = profile.k_head_dim
            pages.kv_dtype = profile.kv_dtype
            pages.page_size = profile.page_size
        host = engine.Host_Paged_KV_Config
        host.num_pages_per_layer = kv.num_host_slots * (
            profile.window_tokens // profile.page_size
        )
        host.total_byte_size = kv.num_host_slots * profile.window_bytes

    def get_server_layout(self):
        return self.engine_config.Basic_Config.server_layout

    def get_configs(self):
        return self.loaded_model_config, self.engine_config, self.model_config

    def Init(self, weights_storage):
        if weights_storage is None:
            raise ValueError("deepseek_v41 requires attached weights_storage")
        from batchgen.runtime.native_loader import core_engine

        torch.cuda.set_device(self.engine_config.Basic_Config.device_torch)
        self.loaded_model_config.parameter_server = weights_storage
        self.core_engine = core_engine.batchgen(
            self.engine_config, self.model_config, weights_storage
        )
        self.core_engine.Init()
        return (
            self.core_engine,
            self.engine_config,
            self.model_config,
            self.loaded_model_config,
        )
