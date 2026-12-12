"""Typed format/manifest contract for server-managed distributed weight stores.

Responsibility: Specify how model adapters describe and validate distributed weight stores.
Owns: None (stateless).
Depends on: Standard library paths, data classes and callable types.
Out of scope: Staging weights or choosing a model's storage format.

Server-layer staging (``batchgen/server/weight_store_staging.py``) owns tmpfs
mount validation, NUMA interleave, ``use.lock`` concurrency, atomic ``COMPLETE``
publication, and ``run``/``resident`` lifecycle. Model-layer adapters own the
on-disk config/manifest schema, segment hashing, and rebuild-command formatting.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple, Type, Union

PathLike = Union[Path, str]

MODULE_CONTRACT = {
    "purpose": "Define the narrow format/manifest contract separating server-owned weight-store staging from model-owned store schemas.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [],
}


@dataclass(frozen=True)
class DistributedWeightStoreAdapter:
    """Model-provided distributed weight store format and manifest operations."""

    store_file_name: str
    metadata_file_name: str
    manifest_file_name: str
    complete_file_name: str
    default_read_buffer_bytes: int
    manifest_error_types: Tuple[Type[BaseException], ...]
    layout_error_types: Tuple[Type[BaseException], ...]
    read_config: Callable[[PathLike], Dict[str, Any]]
    load_and_verify_config: Callable[[PathLike], Dict[str, Any]]
    verify_manifest: Callable[[Mapping[str, Any], PathLike], Dict[str, Any]]
    staged_store_id: Callable[[int, bytes], str]
    manifest_segment_spans: Callable[[Mapping[str, Any], Mapping[str, Any]], List[Any]]
    hash_store_segment: Callable[..., str]
    parallel_map: Callable[..., Any]
    complete_staged_store: Callable[[PathLike], Optional[Path]]
    rebuild_command: Callable[..., str]
    node_shm_label: Callable[[int], str]
