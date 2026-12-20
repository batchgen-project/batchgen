"""Resolve the V4.1-Flash worker layout and its weight and KV geometry."""

import torch

from batchgen.config.config import EngineConfig, ModelConfig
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
        rich.serving_max_length = kv.reserved_length
        if kv.reserved_length > rich.max_position_embeddings:
            raise ValueError(
                f"deepseek_v41 exceeds max_position_embeddings={rich.max_position_embeddings}"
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
