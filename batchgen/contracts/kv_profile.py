"""Host and GPU KV profiles and their immutable catalog.

Responsibility: Validate primary and auxiliary KV profiles and bind their catalog at startup.
Owns: The process-wide catalog binding.
Depends on: Model identity and alias resolution.
Out of scope: Declaring model profiles or allocating KV pages.

This module imports neither ``torch`` nor
native extensions. Model-layer modules declare immutable ``HostKVCatalogEntry``
records; process startup wires the validated ``HostKVCatalog`` once via
``batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized()``.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Dict, Iterator, Mapping, Optional, Sequence, Tuple

from batchgen.config import model_identity

MODULE_CONTRACT = {
    "purpose": "Define immutable Host/GPU KV profile contracts, atomic primary+aux catalog validation, and write-once process catalog binding.",
    "state_lifetime": "process",
    "owned_mutable_state": ["_INSTALLED_CATALOG"],
    "allowed_collaborators": ["batchgen/config/model_identity.py"],
}

# Arrangement of one host/GPU KV page. "contiguous_aos" keeps token-major
# records. "page_split_fp8_scale" is the SoA page deep_gemm.fp8_paged_mqa_logits
# reads: the page's e4m3 K bytes, then one fp32 scale per token. In the
# page-split format `k_head_dim` carries TOTAL BYTES per token (data + scale),
# which keeps every page/layer/budget size a plain product.
PAGE_FORMAT_CONTIGUOUS_AOS = "contiguous_aos"
PAGE_FORMAT_FP8_PAGE_SPLIT = "page_split_fp8_scale"
PAGE_SPLIT_SCALE_BYTES_PER_TOKEN = 4
# Four 128-value E4M3 blocks, four FP32 scales, and 64 BF16 RoPE values.
FP8_DS_MLA_BYTES_PER_TOKEN = 512 + 4 * 4 + 64 * 2


def dtype_size_bytes(dtype: str) -> int:
    """Return the storage size in bytes for a KV dtype string."""
    normalized = dtype.lower()
    if normalized in {"bfloat16", "float16"}:
        return 2
    if normalized == "float32":
        return 4
    if normalized in {"uint8", "float8_e4m3fn", "float8_e5m2"}:
        return 1
    raise ValueError(f"Unsupported kv dtype '{dtype}'")


@dataclass(frozen=True)
class HostKVModelProfile:
    """Immutable physical KV-page geometry declared by a model family."""

    num_layers: int
    num_k_heads: int
    k_head_dim: int
    page_size: int = 64
    num_v_heads: int = 0
    v_head_dim: int = 0
    kv_dtype: str = "bfloat16"
    sequence_table_capacity: Optional[int] = None
    alignment_bytes: int = 64
    logical_to_physical_layer: Optional[Tuple[int, ...]] = None
    page_format: str = PAGE_FORMAT_CONTIGUOUS_AOS
    require_exact_model_name: bool = False

    def __post_init__(self) -> None:
        if self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {self.num_layers}")
        if self.page_size <= 0:
            raise ValueError(f"page_size must be positive, got {self.page_size}")
        if self.num_k_heads <= 0 or self.k_head_dim <= 0:
            raise ValueError(
                f"K geometry must be positive, got num_k_heads={self.num_k_heads}, "
                f"k_head_dim={self.k_head_dim}"
            )
        if self.num_v_heads < 0 or self.v_head_dim < 0:
            raise ValueError(
                f"V geometry must be non-negative, got num_v_heads={self.num_v_heads}, "
                f"v_head_dim={self.v_head_dim}"
            )
        if (self.num_v_heads == 0) != (self.v_head_dim == 0):
            raise ValueError(
                f"num_v_heads and v_head_dim must both be 0 or both be positive, got "
                f"num_v_heads={self.num_v_heads}, v_head_dim={self.v_head_dim}"
            )
        if self.alignment_bytes <= 0:
            raise ValueError(
                f"alignment_bytes must be positive, got {self.alignment_bytes}"
            )
        dtype_size_bytes(self.kv_dtype)

        if self.logical_to_physical_layer is not None:
            mapped = [p for p in self.logical_to_physical_layer if p >= 0]
            if any(p < -1 for p in self.logical_to_physical_layer):
                raise ValueError(
                    "logical_to_physical_layer entries must be >= -1"
                )
            if len(mapped) != self.num_layers or sorted(mapped) != list(
                range(self.num_layers)
            ):
                raise ValueError(
                    "logical_to_physical_layer must densely map 0..num_layers-1 "
                    f"(expected {self.num_layers} physical layers, got {mapped!r})"
                )

        if self.page_format == PAGE_FORMAT_CONTIGUOUS_AOS:
            return
        if self.page_format != PAGE_FORMAT_FP8_PAGE_SPLIT:
            raise ValueError(f"Unsupported page_format '{self.page_format}'")
        if self.kv_dtype != "float8_e4m3fn":
            raise ValueError(
                f"{PAGE_FORMAT_FP8_PAGE_SPLIT} requires kv_dtype="
                f"'float8_e4m3fn', got '{self.kv_dtype}'"
            )
        if self.num_k_heads != 1 or self.num_v_heads != 0:
            raise ValueError(
                f"{PAGE_FORMAT_FP8_PAGE_SPLIT} requires num_k_heads=1 and "
                "num_v_heads=0"
            )
        data_bytes = self.k_head_dim - PAGE_SPLIT_SCALE_BYTES_PER_TOKEN
        if data_bytes <= 0 or data_bytes % 16 != 0:
            raise ValueError(
                f"{PAGE_FORMAT_FP8_PAGE_SPLIT} requires k_head_dim to be the "
                "per-token byte count (a positive multiple of 16, plus 4 "
                f"scale bytes), got {self.k_head_dim}"
            )

    @property
    def is_page_split(self) -> bool:
        return self.page_format == PAGE_FORMAT_FP8_PAGE_SPLIT

    def k_data_dim(self) -> int:
        """Elements of K data per token (real head dim without scale bytes)."""
        if self.is_page_split:
            return self.k_head_dim - PAGE_SPLIT_SCALE_BYTES_PER_TOKEN
        return self.k_head_dim

    def bytes_per_page(self) -> int:
        element_bytes = dtype_size_bytes(self.kv_dtype)
        k_bytes = (
            self.page_size * self.num_k_heads * self.k_head_dim * element_bytes
        )
        v_bytes = (
            self.page_size * self.num_v_heads * self.v_head_dim * element_bytes
        )
        return k_bytes + v_bytes


@dataclass(frozen=True)
class HostKVCatalogEntry:
    """Atomic primary (+ optional auxiliary indexer) KV profile binding."""

    primary_name: str
    primary: HostKVModelProfile
    aliases: Tuple[str, ...]
    aux_name: Optional[str] = None
    aux: Optional[HostKVModelProfile] = None
    fp8_ds_mla: Optional[HostKVModelProfile] = None

    def __post_init__(self) -> None:
        if not self.primary_name:
            raise ValueError("HostKVCatalogEntry.primary_name must be non-empty")
        if not self.aliases:
            raise ValueError(
                f"HostKVCatalogEntry '{self.primary_name}' must declare at least one alias"
            )
        if self.fp8_ds_mla is not None and (
            self.primary.is_page_split
            or self.primary.num_k_heads != 1
            or self.primary.num_v_heads != 0
            or self.primary.kv_dtype != "bfloat16"
            or self.primary.k_head_dim != 512 + 64
            or self.fp8_ds_mla != replace(
                self.primary, k_head_dim=FP8_DS_MLA_BYTES_PER_TOKEN, kv_dtype="uint8"
            )
        ):
            raise ValueError(f"Invalid fp8_ds_mla layout for '{self.primary_name}'")
        if (self.aux_name is None) != (self.aux is None):
            raise ValueError(
                f"HostKVCatalogEntry '{self.primary_name}' must declare both "
                "aux_name and aux together, or neither"
            )
        if self.aux is not None and (
            self.aux.require_exact_model_name != self.primary.require_exact_model_name
        ):
            raise ValueError(
                f"HostKVCatalogEntry '{self.primary_name}' primary/aux mismatch on "
                "require_exact_model_name"
            )


class HostKVCatalog:
    """Validated, immutable lookup snapshot mapping model identifiers to KV profiles."""

    def __init__(
        self,
        *,
        profiles: Mapping[str, HostKVModelProfile],
        primary_aliases: Mapping[str, str],
        aux_aliases: Mapping[str, str],
        fp8_ds_mla_profiles: Optional[Mapping[str, HostKVModelProfile]] = None,
    ) -> None:
        self._profiles: Mapping[str, HostKVModelProfile] = MappingProxyType(
            dict(profiles)
        )
        self._primary_aliases: Mapping[str, str] = MappingProxyType(
            dict(primary_aliases)
        )
        self._aux_aliases: Mapping[str, str] = MappingProxyType(dict(aux_aliases))
        self._fp8_ds_mla_profiles = MappingProxyType(dict(fp8_ds_mla_profiles or {}))
        self._primary_index = model_identity.build_index(self._primary_aliases)
        self._aux_index = model_identity.build_index(self._aux_aliases)

    @property
    def profiles(self) -> Mapping[str, HostKVModelProfile]:
        return self._profiles

    @property
    def primary_aliases(self) -> Mapping[str, str]:
        return self._primary_aliases

    @property
    def aux_aliases(self) -> Mapping[str, str]:
        return self._aux_aliases

    def _signature(self) -> Tuple[
        Tuple[Tuple[str, HostKVModelProfile], ...],
        Tuple[Tuple[str, HostKVModelProfile], ...],
        Tuple[Tuple[str, str], ...],
        Tuple[Tuple[str, str], ...],
    ]:
        return (
            tuple(sorted(self._profiles.items())),
            tuple(sorted(self._fp8_ds_mla_profiles.items())),
            tuple(sorted(self._primary_aliases.items())),
            tuple(sorted(self._aux_aliases.items())),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, HostKVCatalog):
            return NotImplemented
        return self._signature() == other._signature()

    def resolve_primary(
        self, model_name: str, kv_dtype: str = "bfloat16"
    ) -> HostKVModelProfile:
        canonical = model_identity.lookup(self._primary_index, model_name)
        if canonical is not None:
            profile = self._profiles[canonical]
            if (
                not profile.require_exact_model_name
                or self._primary_aliases.get(model_name.lower()) == canonical
            ):
                packed = self._fp8_ds_mla_profiles.get(canonical)
                if kv_dtype in ("bfloat16", "bf16"):
                    return profile
                if kv_dtype == "fp8_ds_mla":
                    if packed is not None:
                        return packed
                elif packed is None:
                    # Other families validate existing dtype options at initialization.
                    return profile
                raise ValueError(f"Unsupported kv dtype '{kv_dtype}' for '{model_name}'")
        raise ValueError(
            f"Unsupported model '{model_name}' for host KV cache: it names no "
            "registered model id (a local path must be a directory named after "
            "the released id, e.g. .../<org>/<released-name>)"
        )

    def resolve_aux(self, model_name: str) -> Optional[HostKVModelProfile]:
        canonical = model_identity.lookup(self._aux_index, model_name)
        if canonical is None:
            return None
        profile = self._profiles[canonical]
        if (
            profile.require_exact_model_name
            and self._aux_aliases.get(model_name.lower()) != canonical
        ):
            return None
        return profile

    def is_dsa_model(self, model_name: str) -> bool:
        return self.resolve_aux(model_name) is not None


def build_kv_catalog(entries: Sequence[HostKVCatalogEntry]) -> HostKVCatalog:
    """Validate and freeze an immutable ``HostKVCatalog`` from model declarations."""
    if not entries:
        raise ValueError("Host KV catalog requires at least one HostKVCatalogEntry")

    profiles: Dict[str, HostKVModelProfile] = {}
    fp8_ds_mla_profiles: Dict[str, HostKVModelProfile] = {}
    primary_aliases: Dict[str, str] = {}
    aux_aliases: Dict[str, str] = {}

    for entry in entries:
        existing_primary = profiles.get(entry.primary_name)
        if existing_primary is not None and existing_primary != entry.primary:
            raise ValueError(
                f"Conflicting primary KV profile definition for '{entry.primary_name}'"
            )
        if existing_primary and fp8_ds_mla_profiles.get(entry.primary_name) != entry.fp8_ds_mla:
            raise ValueError(f"Conflicting fp8_ds_mla profiles for '{entry.primary_name}'")
        profiles[entry.primary_name] = entry.primary
        if entry.fp8_ds_mla is not None:
            fp8_ds_mla_profiles[entry.primary_name] = entry.fp8_ds_mla

        if entry.aux is not None:
            assert entry.aux_name is not None
            existing_aux = profiles.get(entry.aux_name)
            if existing_aux is not None and existing_aux != entry.aux:
                raise ValueError(
                    f"Conflicting aux KV profile definition for '{entry.aux_name}'"
                )
            profiles[entry.aux_name] = entry.aux

        for raw_alias in entry.aliases:
            alias = raw_alias.strip().lower()
            if not alias:
                raise ValueError(
                    f"Empty alias declared on KV profile '{entry.primary_name}'"
                )
            if alias in primary_aliases:
                raise ValueError(
                    f"Duplicate primary KV profile alias '{alias}' "
                    f"(already mapped to '{primary_aliases[alias]}', "
                    f"collides with '{entry.primary_name}')"
                )
            primary_aliases[alias] = entry.primary_name

            if entry.aux_name is not None:
                if alias in aux_aliases:
                    raise ValueError(
                        f"Duplicate aux KV profile alias '{alias}' "
                        f"(already mapped to '{aux_aliases[alias]}', "
                        f"collides with '{entry.aux_name}')"
                    )
                aux_aliases[alias] = entry.aux_name

    return HostKVCatalog(
        profiles=profiles,
        fp8_ds_mla_profiles=fp8_ds_mla_profiles,
        primary_aliases=primary_aliases,
        aux_aliases=aux_aliases,
    )


_INSTALLED_CATALOG: Optional[HostKVCatalog] = None


def install_kv_catalog(catalog: HostKVCatalog) -> HostKVCatalog:
    """Bind the single immutable process-wide KV profile catalog (write-once)."""
    global _INSTALLED_CATALOG
    if not isinstance(catalog, HostKVCatalog):
        raise TypeError(f"Expected HostKVCatalog, got {type(catalog).__name__}")
    if _INSTALLED_CATALOG is not None:
        if _INSTALLED_CATALOG == catalog:
            return _INSTALLED_CATALOG
        raise RuntimeError(
            "Host KV profile catalog is already installed with a different snapshot"
        )
    _INSTALLED_CATALOG = catalog
    return _INSTALLED_CATALOG


def get_installed_kv_catalog() -> HostKVCatalog:
    """Return the process-installed KV profile catalog, or fail fast if unset."""
    if _INSTALLED_CATALOG is None:
        raise RuntimeError(
            "Host KV profile catalog has not been initialized; call "
            "batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized() at "
            "process startup"
        )
    return _INSTALLED_CATALOG


@contextmanager
def override_kv_catalog_for_test(
    catalog: Optional[HostKVCatalog],
) -> Iterator[None]:
    """Hermetic test helper for temporarily binding or clearing the catalog."""
    global _INSTALLED_CATALOG
    previous = _INSTALLED_CATALOG
    _INSTALLED_CATALOG = catalog
    try:
        yield
    finally:
        _INSTALLED_CATALOG = previous
