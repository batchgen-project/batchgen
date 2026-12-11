"""Released compressed-tensors quantization contract for HY4."""

import re

TARGETS = (
    're:(?:language_model\\.)?model\\.layers\\.\\d+\\.self_attn\\.(?:o_proj|linear_gate)$',
    're:(?:language_model\\.)?model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(?:gate_proj|up_proj|down_proj)$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.mlp\\.down_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.mlp\\.gate_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.mlp\\.up_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.kv_a_proj_with_mqa$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.kv_b_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.linear_gate$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.o_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.q_a_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.\\d+\\.self_attn\\.q_b_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.hidden_correction\\.down_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.hidden_correction\\.gate_proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.hidden_correction\\.up_proj$',
)
IGNORE = (
    're:.*lm_head$',
    're:(?:visual|vit)\\..*',
    're:(?:language_model\\.)?model\\.layers\\.0\\.self_attn\\..*',
    're:(?:language_model\\.)?model\\.layers\\.\\d+\\.self_attn\\.indexer\\.(?:wk|weights_proj)$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.confidence_head\\.proj$',
    're:(?:language_model\\.)?model\\.dfly_layers\\.mtp_fusion\\.eh_proj$',
)
_TARGETS = tuple(re.compile(pattern[3:]) for pattern in TARGETS)
_IGNORE = tuple(re.compile(pattern[3:]) for pattern in IGNORE)


def is_block_weight(name):
    if not name.endswith(".weight"):
        return False
    module = name.removesuffix(".weight")
    return (any(pattern.fullmatch(module) for pattern in _TARGETS)
            and not any(pattern.fullmatch(module) for pattern in _IGNORE))


def validate_fp8_config(config):
    """Reject unrecognized quantizers before deriving any tensor layout."""
    if not isinstance(config, dict) or (
        config.get("quant_method") != "compressed-tensors"
        or config.get("format") != "float-quantized"
        or config.get("quantization_status") != "compressed"
        or config.get("kv_cache_scheme") is not None
    ):
        raise ValueError("unsupported HY4 quantization_config")
    groups = config.get("config_groups")
    if not isinstance(groups, dict) or groups.keys() != {"block_fp8_w8a8"}:
        raise ValueError("expected HY4 block_fp8_w8a8 group")
    group = groups["block_fp8_w8a8"]
    if not isinstance(group, dict) or (
        group.get("weights") != {"num_bits": 8, "type": "float", "strategy": "block",
                                 "block_structure": [128, 128], "symmetric": True,
                                 "dynamic": False, "observer": "minmax"}
        or group.get("input_activations") != {
            "num_bits": 8, "type": "float", "strategy": "group", "group_size": 128,
            "symmetric": True, "dynamic": True, "observer": None,
        }
        or group.get("output_activations") is not None
        or set(group.get("targets") or ()) != set(TARGETS)
        or set(config.get("ignore") or ()) != set(IGNORE)
    ):
        raise ValueError("unsupported HY4 FP8 blocks, activations or tensor patterns")
