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

__all__ = [
    "CompressedRatioGPUPagedKVCacheManager",
    "CompressedStateGPUConfig",
    "CompressedStateGPUManager",
    "CompressedStateGPUStats",
    "SWAGPUPagedKVCacheManager",
]


def __getattr__(name):
    """Keep GPU kernel dependencies out of CPU-only submodule imports."""
    if name == "CompressedRatioGPUPagedKVCacheManager":
        from batchgen.kv_cache import compressed_ratio_gpu_paged_kv_manager as module
    elif name in ("CompressedStateGPUConfig", "CompressedStateGPUManager", "CompressedStateGPUStats"):
        from batchgen.kv_cache import compressed_state_gpu_manager as module
    elif name == "SWAGPUPagedKVCacheManager":
        from batchgen.kv_cache import swa_gpu_paged_kv_manager as module
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(module, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
