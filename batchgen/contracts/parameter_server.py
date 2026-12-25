"""Narrow protocol and request value object for local parameter-server creation.

Responsibility: Define the request and initialization interface for a local parameter server.
Owns: None (stateless).
Depends on: Standard library data classes, paths and protocols.
Out of scope: Creating a server or loading weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Protocol, Tuple

MODULE_CONTRACT = {
    "purpose": "Define the pure stdlib request value and narrow protocol for local parameter-server creation.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [],
}


@dataclass(frozen=True)
class LocalParameterServerRequest:
    """Model-agnostic launch inputs required to instantiate a local parameter server."""

    model_name: str
    cache_dir: Optional[Path]
    converted_ckpt_dir: Path
    enable_hugetlbfs: bool
    enable_thp: bool
    debug_num_layers: Optional[int] = None
    speculative_algorithm: Optional[str] = None
    allowed_numa_nodes: tuple[int, ...] = ()


class LocalParameterServerProtocol(Protocol):
    """Minimal lifecycle contract consumed by WorkerManager._load_model_locally.

    Ownership of Init(), self.parameter_server_instance publication, and
    failure rollback remains strictly in WorkerManager (server layer).
    """

    parameter_server: Any

    def Init(self) -> Tuple[str, str]: ...
