# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
# ---------------------------------------------------------------------------- #

MODULE_CONTRACT = {
    "purpose": "Export compressed and sliding-window GPU KV managers and their configuration types.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.kv_cache.compressed_ratio_gpu_paged_kv_manager",
        "batchgen.kv_cache.compressed_state_gpu_manager",
        "batchgen.kv_cache.swa_gpu_paged_kv_manager",
    ),
}

from batchgen.kv_cache.compressed_ratio_gpu_paged_kv_manager import (
    CompressedRatioGPUPagedKVCacheManager,
)
from batchgen.kv_cache.compressed_state_gpu_manager import (
    CompressedStateGPUConfig,
    CompressedStateGPUManager,
    CompressedStateGPUStats,
)
from batchgen.kv_cache.swa_gpu_paged_kv_manager import (
    SWAGPUPagedKVCacheManager,
)

__all__ = [
    "CompressedRatioGPUPagedKVCacheManager",
    "CompressedStateGPUConfig",
    "CompressedStateGPUManager",
    "CompressedStateGPUStats",
    "SWAGPUPagedKVCacheManager",
]
