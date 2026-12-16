"""Immutable prefix reuse support declarations and process catalog.

Responsibility: Resolve a model identifier or type to its reuse capabilities.
Owns: Validated support records and the write-once catalog binding.
Depends on: The standard library and model identity normalization.
Out of scope: Model declarations, startup wiring and KV allocation.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import RLock
from types import MappingProxyType
from typing import Callable, Iterator, Literal, Mapping

from batchgen.config import model_identity


@dataclass(frozen=True)
class PrefixReuseSupportSpec:
    model_type: str
    semantic: Literal["full_kv", "mla_latent", "dsa_dual_region"]
    requires_prefill_pool: bool
    supports_resident_ep: bool
    doc_label: str
    supported_aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.model_type.strip() or not self.doc_label.strip():
            raise ValueError(
                "Prefix reuse requires a model type and documentation label"
            )
        if self.semantic not in ("full_kv", "mla_latent", "dsa_dual_region"):
            raise ValueError(f"Unknown prefix reuse semantic {self.semantic!r}")
        object.__setattr__(
            self, "supported_aliases", tuple(self.supported_aliases)
        )


@dataclass(frozen=True)
class PrefixReuseCatalog:
    entries: tuple[PrefixReuseSupportSpec, ...]
    # A deployment can supply its exact checkpoint naming policy instead of
    # the generic release alias index.
    resolve_type: Callable[[str], str | None] | None = None
    _types: Mapping[str, PrefixReuseSupportSpec] = field(init=False, repr=False)
    _aliases: Mapping[str, str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "entries", tuple(self.entries))
        if not self.entries:
            raise ValueError("Prefix reuse catalog requires at least one entry")
        types = {}
        aliases = {}
        for entry in self.entries:
            if entry.model_type in types:
                raise ValueError(
                    f"Duplicate prefix reuse type {entry.model_type!r}"
                )
            types[entry.model_type] = entry
            for name in entry.supported_aliases:
                key = name.strip().lower()
                if not key or key in aliases:
                    raise ValueError(
                        f"Empty or duplicate prefix reuse alias {name!r}"
                    )
                aliases[key] = entry.model_type
        if aliases and self.resolve_type is not None:
            raise ValueError("Specify either aliases or a model type resolver")
        object.__setattr__(self, "_types", MappingProxyType(types))
        object.__setattr__(
            self,
            "_aliases",
            MappingProxyType(model_identity.build_index(aliases)),
        )

    def lookup_type(self, model_type: str) -> PrefixReuseSupportSpec | None:
        return self._types.get(model_type)

    def require_model(self, model_name: str) -> PrefixReuseSupportSpec:
        if not isinstance(model_name, str):
            raise ValueError("prefix cache model name must be a string")
        model_type = (
            self.resolve_type(model_name.strip())
            if self.resolve_type is not None
            else model_identity.lookup(self._aliases, model_name)
        )
        if model_type not in self._types:
            raise ValueError(
                "prefix cache reuse currently supports only "
                f"{', '.join(self.supported_doc_labels())}; "
                f"model {model_name!r} (type {model_type!r}) is unsupported"
            )
        return self._types[model_type]

    def supported_doc_labels(self) -> tuple[str, ...]:
        return tuple(entry.doc_label for entry in self.entries)


PREFIX_REUSE_CATALOG_LOCK = RLock()
_INSTALLED_CATALOG: PrefixReuseCatalog | None = None


def install_prefix_reuse_catalog(
    catalog: PrefixReuseCatalog,
) -> PrefixReuseCatalog:
    global _INSTALLED_CATALOG
    if not isinstance(catalog, PrefixReuseCatalog):
        raise TypeError(
            f"Expected PrefixReuseCatalog, got {type(catalog).__name__}"
        )
    with PREFIX_REUSE_CATALOG_LOCK:
        if _INSTALLED_CATALOG is None:
            _INSTALLED_CATALOG = catalog
        elif _INSTALLED_CATALOG != catalog:
            raise RuntimeError(
                "Prefix reuse catalog is already installed with a different snapshot"
            )
        return _INSTALLED_CATALOG


def is_prefix_reuse_catalog_installed() -> bool:
    with PREFIX_REUSE_CATALOG_LOCK:
        return _INSTALLED_CATALOG is not None


def get_installed_prefix_reuse_catalog() -> PrefixReuseCatalog:
    with PREFIX_REUSE_CATALOG_LOCK:
        if _INSTALLED_CATALOG is None:
            raise RuntimeError(
                "Prefix reuse catalog has not been initialized; call "
                "batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized() at process startup"
            )
        return _INSTALLED_CATALOG


@contextmanager
def override_prefix_reuse_catalog_for_test(
    catalog: PrefixReuseCatalog | None,
) -> Iterator[None]:
    global _INSTALLED_CATALOG
    previous = _INSTALLED_CATALOG
    _INSTALLED_CATALOG = catalog
    try:
        yield
    finally:
        _INSTALLED_CATALOG = previous
