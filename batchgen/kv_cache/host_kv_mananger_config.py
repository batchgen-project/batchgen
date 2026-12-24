"""Generic Host and GPU paged KV-cache configuration builders (L5).

All model-specific KV geometries and alias tables live in
``batchgen/models/kv_profiles.py`` (L4) as immutable ``HostKVCatalogEntry``
declarations and are frozen once at process startup via
``batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized()``. This module
remains model-agnostic and consumes only the validated ``HostKVCatalog``
contract from ``batchgen/contracts/kv_profile.py`` (X).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch

from batchgen.contracts.kv_profile import (
    PAGE_FORMAT_CONTIGUOUS_AOS,
    PAGE_FORMAT_FP8_PAGE_SPLIT,
    PAGE_SPLIT_SCALE_BYTES_PER_TOKEN,
    HostKVModelProfile,
    dtype_size_bytes as _dtype_size_bytes,
    get_installed_kv_catalog,
)
from batchgen.eventlog.process import native_log_level
from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVConfig
from batchgen.runtime.native_loader import core_engine as bg_lib

MODULE_CONTRACT = {
    "purpose": "Build native HostPagedKVConfig, worker views, and GPUPagedKVConfig from validated HostKVModelProfile entries without embedding model-specific tables.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/contracts/kv_profile.py",
        "batchgen/eventlog/process.py",
        "batchgen/kv_cache/gpu_paged_kv_manager.py",
        "batchgen/runtime/native_loader.py",
    ],
}

HOST_KV_SHM_NAME = "batchgen_host_kv_cache"
HOST_KV_AUX_SHM_NAME = "batchgen_host_kv_cache_aux"

__all__ = [
    "build_host_kv_config",
    "build_server_host_kv_config",
    "build_host_kv_config_from_profile",
    "build_host_kv_worker_view",
    "build_gpu_kv_config",
    "build_gpu_kv_config_from_profile",
    "HOST_KV_SHM_NAME",
    "PAGE_FORMAT_CONTIGUOUS_AOS",
    "PAGE_FORMAT_FP8_PAGE_SPLIT",
    "PAGE_SPLIT_SCALE_BYTES_PER_TOKEN",
]


def _torch_dtype_from_string(dtype: str) -> torch.dtype:
    mapping = {
        "uint8": torch.uint8,
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float8_e4m3fn": torch.float8_e4m3fn,
        "float8_e5m2": torch.float8_e5m2,
    }
    key = dtype.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported kv dtype '{dtype}' for torch")
    return mapping[key]


def _resolve_profile(model_name: str, kv_dtype: str = "bfloat16") -> HostKVModelProfile:
    """Resolve the primary KV profile for ``model_name`` from the active catalog."""
    return get_installed_kv_catalog().resolve_primary(model_name, kv_dtype=kv_dtype)


def _resolve_indexer_profile(model_name: str) -> HostKVModelProfile | None:
    """Resolve the auxiliary indexer KV profile for ``model_name``, or None."""
    return get_installed_kv_catalog().resolve_aux(model_name)


def apply_page_format(config: Any, page_format: str) -> None:
    """Stamp a profile's page format onto a core HostPagedKVConfig.

    The format is part of the physical layout and is hashed into the region's
    config fingerprint, so a core_engine build without the field cannot serve a
    page-split region: that combination raises instead of silently creating an
    AoS region a page-split reader would misread.
    """
    if page_format not in (PAGE_FORMAT_CONTIGUOUS_AOS, PAGE_FORMAT_FP8_PAGE_SPLIT):
        raise ValueError(f"Unsupported page_format '{page_format}'")
    enum_type = getattr(bg_lib, "HostKVPageFormat", None)
    if enum_type is None or not hasattr(config, "page_format"):
        if page_format != PAGE_FORMAT_CONTIGUOUS_AOS:
            raise RuntimeError(
                f"page_format='{page_format}' requires a core_engine build "
                "with HostPagedKVConfig.page_format"
            )
        return
    config.page_format = (
        enum_type.PAGE_SPLIT_FP8_SCALE
        if page_format == PAGE_FORMAT_FP8_PAGE_SPLIT
        else enum_type.CONTIGUOUS_AOS
    )


def build_host_kv_config_from_profile(
    profile: HostKVModelProfile,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_SHM_NAME,
    *,
    require_min_one_page: bool = True,
    attach_layer_map: bool = True,
    allowed_numa_nodes: tuple[int, ...] = (),
) -> Any:
    """Build a core HostPagedKVConfig directly from a validated ``HostKVModelProfile``."""
    if host_kv_cache_size is None:
        raise ValueError("host_kv_cache_size must be a positive integer")
    try:
        host_budget = int(host_kv_cache_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "host_kv_cache_size must be a positive integer"
        ) from exc

    if host_budget <= 0:
        raise ValueError("host_kv_cache_size must be a positive integer")
    if not isinstance(shm_name, str) or not shm_name:
        raise ValueError("shm_name must be a non-empty string")

    bytes_per_page = profile.bytes_per_page()
    if bytes_per_page <= 0:
        raise ValueError("Invalid host KV profile definition (bytes_per_page <= 0)")

    denom = profile.num_layers * bytes_per_page
    if require_min_one_page and host_budget < denom:
        raise ValueError(
            "host_kv_cache_size is too small to allocate even one page per layer"
        )

    num_pages_per_layer = host_budget // denom
    config = bg_lib.HostPagedKVConfig()
    if allowed_numa_nodes:
        config.allowed_numa_nodes = allowed_numa_nodes
    config.shm_name = shm_name
    config.num_layers = profile.num_layers
    config.num_pages = num_pages_per_layer
    config.page_size_tokens = profile.page_size
    config.num_k_heads = profile.num_k_heads
    config.k_head_dim = profile.k_head_dim
    config.num_v_heads = profile.num_v_heads
    config.v_head_dim = profile.v_head_dim
    config.k_element_size_bytes = _dtype_size_bytes(profile.kv_dtype)
    config.v_element_size_bytes = (
        0 if profile.num_v_heads == 0 else config.k_element_size_bytes
    )
    config.sequence_table_capacity = (
        profile.sequence_table_capacity or config.num_pages
    )
    config.alignment_bytes = profile.alignment_bytes
    config.log_level = native_log_level()
    apply_page_format(config, profile.page_format)
    if attach_layer_map:
        config.logical_to_physical_layer = list(
            profile.logical_to_physical_layer or ()
        )
    return config


def build_host_kv_config(
    model_name: str,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_SHM_NAME,
    *,
    kv_dtype: str = "bfloat16",
) -> Any:
    """Build a config without a creator placement constraint."""
    return build_server_host_kv_config(
        model_name,
        host_kv_cache_size,
        shm_name,
        kv_dtype=kv_dtype,
    )


def build_server_host_kv_config(
    model_name: str,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_SHM_NAME,
    *,
    kv_dtype: str = "bfloat16",
    allowed_numa_nodes: tuple[int, ...] = (),
) -> Any:
    """Build a core HostPagedKVConfig for the given model and host budget."""
    profile = _resolve_profile(model_name, kv_dtype=kv_dtype)
    return build_host_kv_config_from_profile(
        profile,
        host_kv_cache_size,
        shm_name=shm_name,
        require_min_one_page=True,
        attach_layer_map=True,
        allowed_numa_nodes=allowed_numa_nodes,
    )


def build_host_kv_worker_view(core_engine_module: Any, config: Any) -> Any:
    """Construct the host worker view matching the physical layout and map."""
    mapped_layers = bool(config.logical_to_physical_layer)
    if config.num_v_heads == 0:
        view_cls = (
            core_engine_module.MappedMLAHostPagedKVWorkerView
            if mapped_layers
            else core_engine_module.MLAHostPagedKVWorkerView
        )
    else:
        view_cls = (
            core_engine_module.MappedDefaultHostPagedKVWorkerView
            if mapped_layers
            else core_engine_module.DefaultHostPagedKVWorkerView
        )
    return view_cls(config)


def _normalize_sequence_tokens(sequence_tokens: Sequence[int]) -> list[int]:
    if not sequence_tokens:
        raise ValueError("sequence_tokens must contain at least one element")
    normalized: list[int] = []
    for idx, value in enumerate(sequence_tokens):
        try:
            token_count = int(value)
        except (
            TypeError,
            ValueError,
        ) as exc:  # pragma: no cover - defensive branch
            raise ValueError(
                f"sequence_tokens[{idx}] must be an integer, got {value!r}"
            ) from exc
        if token_count <= 0:
            raise ValueError(
                f"sequence_tokens[{idx}] must be > 0, got {token_count}"
            )
        normalized.append(token_count)
    return normalized


def _compute_gpu_page_capacity(
    sequence_tokens: Sequence[int], page_size_tokens: int
) -> int:
    normalized = _normalize_sequence_tokens(sequence_tokens)
    total_pages = 0
    for token_count in normalized:
        total_pages += (token_count // page_size_tokens) + 1
    if total_pages <= 0:
        raise ValueError("Computed GPU page capacity must be positive")
    return total_pages


def build_gpu_kv_config_from_profile(
    profile: HostKVModelProfile,
    sequence_tokens: Sequence[int],
) -> GPUPagedKVConfig:
    """Build a GPUPagedKVConfig directly from a validated ``HostKVModelProfile``."""
    num_pages = _compute_gpu_page_capacity(sequence_tokens, profile.page_size)
    return GPUPagedKVConfig(
        num_layers=profile.num_layers,
        num_pages=num_pages,
        page_size_tokens=profile.page_size,
        num_k_heads=profile.num_k_heads,
        k_head_dim=profile.k_head_dim,
        num_v_heads=profile.num_v_heads,
        v_head_dim=profile.v_head_dim,
        kv_dtype=_torch_dtype_from_string(profile.kv_dtype),
        logical_to_physical_layer=profile.logical_to_physical_layer,
    )


def build_gpu_kv_config(
    model_name: str, sequence_tokens: Sequence[int], *, kv_dtype: str = "bfloat16"
) -> GPUPagedKVConfig:
    """Build a GPUPagedKVConfig sized for the provided sequence lengths."""
    profile = _resolve_profile(model_name, kv_dtype=kv_dtype)
    return build_gpu_kv_config_from_profile(profile, sequence_tokens)


def is_dsa_model(model_name: str) -> bool:
    """Return True if the model declares an auxiliary DSA indexer KV profile."""
    return _resolve_indexer_profile(model_name) is not None


def build_gpu_kv_config_aux(
    model_name: str, sequence_tokens: Sequence[int]
) -> GPUPagedKVConfig | None:
    """Build a GPUPagedKVConfig for the DSA indexer cache, or None if not a DSA model."""
    profile = _resolve_indexer_profile(model_name)
    if profile is None:
        return None
    return build_gpu_kv_config_from_profile(profile, sequence_tokens)


def build_host_kv_config_aux(
    model_name: str,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_AUX_SHM_NAME,
) -> Any | None:
    """Build a HostPagedKVConfig for the DSA indexer host cache, or None."""
    profile = _resolve_indexer_profile(model_name)
    if profile is None:
        return None
    return build_host_kv_config_from_profile(
        profile,
        host_kv_cache_size,
        shm_name=shm_name,
        require_min_one_page=False,
        attach_layer_map=False,
    )


# Legacy function below


def build_gpu_kv_config_fixed_size(
    model_name: str,
    gpu_kv_cache_size_gb: float,
    page_size_tokens: int = 64,
    *, kv_dtype: str = "bfloat16",
) -> 'GPUPagedKVConfig':
    """Build GPU KV config with a fixed memory budget."""
    profile = _resolve_profile(model_name, kv_dtype=kv_dtype)

    bytes_per_page_all_layers = profile.bytes_per_page() * profile.num_layers
    total_bytes = int(gpu_kv_cache_size_gb * (1024 ** 3))
    num_pages = total_bytes // bytes_per_page_all_layers
    return GPUPagedKVConfig(
        num_layers=profile.num_layers,
        num_pages=num_pages,
        page_size_tokens=profile.page_size,
        num_k_heads=profile.num_k_heads,
        k_head_dim=profile.k_head_dim,
        num_v_heads=profile.num_v_heads,
        v_head_dim=profile.v_head_dim,
        kv_dtype=_torch_dtype_from_string(profile.kv_dtype),
        logical_to_physical_layer=profile.logical_to_physical_layer,
    )
