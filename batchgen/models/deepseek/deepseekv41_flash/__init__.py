"""DeepSeek V4.1 Flash image and conditional memory components."""

from .engram import (
    DeepSeekV41EngramModule,
    DeepSeekV41EngramTokenizerMap,
    EngramLayout,
    HostEmbedding,
    NgramHashState,
)
from .vision import (
    DeepSeekV41Aligner,
    DeepSeekV41VisionTower,
    VisionConfig,
    merge_image_embeddings,
)

MODULE_CONTRACT = {
    "purpose": "Export V4.1 Flash vision and Engram components.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.models.deepseek.deepseekv41_flash.engram",
        "batchgen.models.deepseek.deepseekv41_flash.vision",
    ),
}

__all__ = [
    "DeepSeekV41EngramModule",
    "DeepSeekV41EngramTokenizerMap",
    "EngramLayout",
    "HostEmbedding",
    "NgramHashState",
    "VisionConfig",
    "DeepSeekV41VisionTower",
    "DeepSeekV41Aligner",
    "merge_image_embeddings",
]
