"""DeepSeek V4.1 Flash eager CPU target, conditional memory and vision."""

from .config import DeepSeekV41FlashConfig
from .csa2 import (
    DeepSeekV41Compressor,
    DeepSeekV41CSA2Attention,
    DeepSeekV41Indexer,
    DeepSeekV41MultiPoolKVState,
    QuantizedKV,
    rotary,
    select_candidate_blocks,
    sparse_attention,
)
from .engram import (
    DeepSeekV41EngramModule,
    DeepSeekV41EngramTokenizerMap,
    EngramLayout,
    HostEmbedding,
    NgramHashState,
)
from .model import (
    DeepSeekV41Block,
    DeepSeekV41FlashForCausalLM,
    DeepSeekV41Gate,
    DeepSeekV41MoE,
    hc_post,
    hc_pre,
    hc_split_sinkhorn,
    make_identity_pre_mix,
)
from .tensor_contract import (
    BackboneConfig,
    TensorSpec,
    build_v41_weight_contract,
    convert_checkpoint,
    dequantize_wo_a,
    normalize_checkpoint_key,
    view_fp4_weight,
)
from .vision import (
    DeepSeekV41Aligner,
    DeepSeekV41VisionTower,
    VisionConfig,
    merge_image_embeddings,
)

MODULE_CONTRACT = {
    "purpose": "Export the V4.1 Flash CPU model, caches and checkpoint contract.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.config",
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen.models.deepseek.deepseekv41_flash.model",
        "batchgen.models.deepseek.deepseekv41_flash.tensor_contract",
        "batchgen.models.deepseek.deepseekv41_flash.engram",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
    ),
}

__all__ = [
    "BackboneConfig",
    "DeepSeekV41Aligner",
    "DeepSeekV41Block",
    "DeepSeekV41CSA2Attention",
    "DeepSeekV41Compressor",
    "DeepSeekV41EngramModule",
    "DeepSeekV41EngramTokenizerMap",
    "DeepSeekV41FlashConfig",
    "DeepSeekV41FlashForCausalLM",
    "DeepSeekV41Gate",
    "DeepSeekV41Indexer",
    "DeepSeekV41MoE",
    "DeepSeekV41MultiPoolKVState",
    "DeepSeekV41VisionTower",
    "EngramLayout",
    "HostEmbedding",
    "NgramHashState",
    "QuantizedKV",
    "TensorSpec",
    "VisionConfig",
    "build_v41_weight_contract",
    "convert_checkpoint",
    "dequantize_wo_a",
    "hc_post",
    "hc_pre",
    "hc_split_sinkhorn",
    "make_identity_pre_mix",
    "merge_image_embeddings",
    "normalize_checkpoint_key",
    "rotary",
    "select_candidate_blocks",
    "sparse_attention",
    "view_fp4_weight",
]
