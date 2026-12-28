"""Generic Host and GPU paged KV-cache configuration builders (L5).

All model-specific KV geometries and alias tables live in
``batchgen/models/kv_profiles.py`` (L4) as immutable ``HostKVCatalogEntry``
declarations and are frozen once at process startup via
``batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized()``. This module
remains model-agnostic and consumes only the validated ``HostKVCatalog``
contract from ``batchgen/contracts/kv_profile.py`` (X).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from batchgen.config.config import HostPagedKVConfig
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
        "batchgen/config/config.py",
        "batchgen/contracts/kv_profile.py",
        "batchgen/eventlog/process.py",
        "batchgen/kv_cache/gpu_paged_kv_manager.py",
        "batchgen/runtime/native_loader.py",
    ],
}

HOST_KV_SHM_NAME = "batchgen_host_kv_cache"
HOST_KV_AUX_SHM_NAME = "batchgen_host_kv_cache_aux"

__all__ = [
    "KVProfileSource",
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


@dataclass(frozen=True)
class KVProfileSource:
    """Checkpoint identity and its model-resolved primary layout."""

    model_name: str
    primary_kv_layout: HostPagedKVConfig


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


def _resolve_profile(
    model_name: str | KVProfileSource,
    kv_dtype: str = "bfloat16",
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> HostKVModelProfile:
    """Resolve the primary KV profile for ``model_name`` from the active catalog."""
    if isinstance(model_name, KVProfileSource):
        if primary_kv_layout is not None:
            raise ValueError("Primary KV layout was supplied twice")
        primary_kv_layout = model_name.primary_kv_layout
        model_name = model_name.model_name
    base_profile = get_installed_kv_catalog().resolve_primary(
        model_name, kv_dtype=kv_dtype
    )
    if primary_kv_layout is not None:
        layout = primary_kv_layout
        profile = HostKVModelProfile(
            num_layers=layout.num_layers,
            num_k_heads=layout.num_k_heads,
            k_head_dim=layout.k_head_dim,
            page_size=layout.page_size,
            num_v_heads=layout.num_v_heads,
            v_head_dim=layout.v_head_dim,
            kv_dtype=layout.storage_dtype or layout.kv_dtype,
            logical_to_physical_layer=layout.logical_to_physical_layer,
            page_format=layout.page_format,
        )
        if profile.bytes_per_page() != layout.bytes_per_token * layout.page_size:
            raise ValueError(
                "Primary KV bytes per token disagree with the resolved dimensions and dtype"
            )
        return profile
    return base_profile


def _resolve_indexer_profile(
    model_name: str | KVProfileSource,
) -> HostKVModelProfile | None:
    """Resolve the auxiliary indexer KV profile for ``model_name``, or None."""
    if isinstance(model_name, KVProfileSource):
        model_name = model_name.model_name
    return get_installed_kv_catalog().resolve_aux(model_name)


def _extract_primary_kv_layout(
    model_name: str | KVProfileSource,
    primary_kv_layout: HostPagedKVConfig | None,
) -> HostPagedKVConfig | None:
    if isinstance(model_name, KVProfileSource):
        if primary_kv_layout is not None:
            raise ValueError("Primary KV layout was supplied twice")
        return model_name.primary_kv_layout
    return primary_kv_layout


def _apply_k_dtype(
    config: Any,
    profile: HostKVModelProfile,
    model_name: str | KVProfileSource,
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> None:
    k_dtype_value: str | None = None
    if primary_kv_layout is not None:
        k_dtype_value = (
            primary_kv_layout.k_format
            or primary_kv_layout.storage_dtype
            or primary_kv_layout.kv_dtype
        )
    elif getattr(profile, "fingerprint_k_dtype", False):
        k_dtype_value = getattr(profile, "k_format", None) or profile.kv_dtype
    if k_dtype_value:
        if not hasattr(config, "k_dtype"):
            name = (
                model_name.model_name
                if isinstance(model_name, KVProfileSource)
                else model_name
            )
            raise RuntimeError(
                f"{name}: primary KV dtype identity requires a core_engine "
                "build with HostPagedKVConfig.k_dtype"
            )
        config.k_dtype = k_dtype_value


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
    model_name: str | KVProfileSource,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_SHM_NAME,
    *,
    kv_dtype: str = "bfloat16",
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> Any:
    """Build a config without a creator placement constraint."""
    return build_server_host_kv_config(
        model_name,
        host_kv_cache_size,
        shm_name,
        kv_dtype=kv_dtype,
        primary_kv_layout=primary_kv_layout,
    )


def build_server_host_kv_config(
    model_name: str | KVProfileSource,
    host_kv_cache_size: int,
    shm_name: str = HOST_KV_SHM_NAME,
    *,
    kv_dtype: str = "bfloat16",
    allowed_numa_nodes: tuple[int, ...] = (),
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> Any:
    """Build a core HostPagedKVConfig for the given model and host budget."""
    resolved_layout = _extract_primary_kv_layout(model_name, primary_kv_layout)
    profile = _resolve_profile(
        model_name, kv_dtype=kv_dtype, primary_kv_layout=primary_kv_layout
    )
    config = build_host_kv_config_from_profile(
        profile,
        host_kv_cache_size,
        shm_name=shm_name,
        require_min_one_page=True,
        attach_layer_map=True,
        allowed_numa_nodes=allowed_numa_nodes,
    )
    _apply_k_dtype(config, profile, model_name, resolved_layout)
    return config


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
    *,
    prefill_pool_dtype: str | None = None,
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
        prefill_pool_dtype=(
            _torch_dtype_from_string(prefill_pool_dtype)
            if prefill_pool_dtype is not None
            else None
        ),
    )


def build_gpu_kv_config(
    model_name: str | KVProfileSource,
    sequence_tokens: Sequence[int],
    *,
    kv_dtype: str = "bfloat16",
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> GPUPagedKVConfig:
    """Build a GPUPagedKVConfig sized for the provided sequence lengths."""
    resolved_layout = _extract_primary_kv_layout(model_name, primary_kv_layout)
    profile = _resolve_profile(
        model_name, kv_dtype=kv_dtype, primary_kv_layout=primary_kv_layout
    )
    return build_gpu_kv_config_from_profile(
        profile,
        sequence_tokens,
        prefill_pool_dtype=(
            resolved_layout.prefill_pool_dtype if resolved_layout is not None else None
        ),
    )


def is_dsa_model(model_name: str | KVProfileSource) -> bool:
    """Return True if the model declares an auxiliary DSA indexer KV profile."""
    return _resolve_indexer_profile(model_name) is not None


def build_gpu_kv_config_aux(
    model_name: str | KVProfileSource, sequence_tokens: Sequence[int]
) -> GPUPagedKVConfig | None:
    """Build a GPUPagedKVConfig for the DSA indexer cache, or None if not a DSA model."""
    profile = _resolve_indexer_profile(model_name)
    if profile is None:
        return None
    return build_gpu_kv_config_from_profile(profile, sequence_tokens)


def build_host_kv_config_aux(
    model_name: str | KVProfileSource,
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
    model_name: str | KVProfileSource,
    gpu_kv_cache_size_gb: float,
    page_size_tokens: int = 64,
    *,
    kv_dtype: str = "bfloat16",
    primary_kv_layout: HostPagedKVConfig | None = None,
) -> 'GPUPagedKVConfig':
    """Build GPU KV config with a fixed memory budget."""
    resolved_layout = _extract_primary_kv_layout(model_name, primary_kv_layout)
    profile = _resolve_profile(
        model_name, kv_dtype=kv_dtype, primary_kv_layout=primary_kv_layout
    )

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
        prefill_pool_dtype=(
            _torch_dtype_from_string(resolved_layout.prefill_pool_dtype)
            if resolved_layout is not None and resolved_layout.prefill_pool_dtype is not None
            else None
        ),
    )
