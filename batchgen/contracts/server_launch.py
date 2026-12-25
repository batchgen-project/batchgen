"""Pure stdlib contracts for model-declared host budgets and server launch capabilities.

Responsibility: Describe model launch capabilities, distributed store preflight inputs, and the host-memory accounting terms.
Owns: None (stateless).
Depends on: Standard library data classes and paths.
Out of scope: Probing host resources or launching processes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

MODULE_CONTRACT = {
    "purpose": "Define model-agnostic value types for host weight budgets and launch-time capability validation.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [],
}


@dataclass(frozen=True)
class ModelLaunchCapabilities:
    """Declarative launch-time capabilities for one model identifier."""

    supports_distributed_weight_store: bool = False
    distributed_weight_node_counts: Tuple[int, ...] = ()
    distributed_weight_gpus_per_node: int = 8
    default_multi_node_distributed_weights: bool = False
    distributed_store_unsupported_message: str = (
        "--distributed-weight-config is not supported for this model"
    )
    distributed_store_topology_message: str = (
        "distributed host weights require a supported node/world-size topology"
    )
    multi_node_default_distributed_message: str = ""
    replicated_weights_refusal_message: str = (
        "--replicated-weights only selects the weight source of a "
        "multi-node distributed-store launch (--nnodes > 1); every other launch "
        "already uses the replicated parameter server, so drop the flag"
    )
    supports_shared_runtime: bool = False
    shared_runtime_refusal_message: str = (
        "shared mode is not qualified for this model"
    )
    requires_converted_ckpt: bool = True
    #: The tokenizer needs the ``o200k_base`` tiktoken ranks on local disk
    #: (see ``batchgen.config.tokenizer_assets``), so a launch environment
    #: without network egress must stage that file first.
    requires_o200k_tiktoken: bool = False
    #: ``--enable-ep-with-offloading`` is qualified in ``--runtime-mode
    #: shared`` for this model. False keeps shared mode refusing it.
    supports_ep_offloading_in_shared: bool = False


#: ``HostMemoryTerm.kind`` of a byte count that matches the allocator exactly.
HOST_TERM_EXACT = "exact"
#: ``HostMemoryTerm.kind`` of a calibrated or upper-bound reserve: never an
#: allocator identity, only a safe bound on what the process will hold.
HOST_TERM_RESERVE = "reserve"


@dataclass(frozen=True)
class HostMemoryTerm:
    """One named term of a launch's host memory plan."""

    name: str
    bytes: int
    kind: str
    source: str

    def __post_init__(self) -> None:
        if self.kind not in (HOST_TERM_EXACT, HOST_TERM_RESERVE):
            raise ValueError(f"unknown host memory term kind {self.kind!r}")
        if self.bytes < 0:
            raise ValueError(f"host memory term {self.name} is negative")


@dataclass(frozen=True)
class HostAuxStateModel:
    """A model's auxiliary host arena that scales with the host KV pool.

    The arena holds ``record_bytes`` per primary host KV page, and the pool
    holds ``host_kv_bytes // host_kv_page_bytes`` pages (the page count the
    host KV config derives from its budget), so its size is a pure function
    of the host KV budget. ``exact`` is False when a figure it needs (such as
    the checkpoint's layer schedule) was unavailable and an upper bound was
    used instead.
    """

    name: str
    record_bytes: int
    host_kv_page_bytes: int
    exact: bool
    source: str

    def __post_init__(self) -> None:
        if self.record_bytes < 0 or self.host_kv_page_bytes <= 0:
            raise ValueError(
                f"{self.name}: record_bytes must be >= 0 and host_kv_page_bytes "
                f"> 0 (got {self.record_bytes}, {self.host_kv_page_bytes})"
            )

    def host_kv_pages(self, host_kv_bytes: int) -> int:
        return max(0, int(host_kv_bytes)) // self.host_kv_page_bytes

    def bytes_for(self, host_kv_bytes: int) -> int:
        return self.host_kv_pages(host_kv_bytes) * self.record_bytes


@dataclass(frozen=True)
class DistributedWeightStorePreflightRequest:
    """Launch arguments needed to verify a published distributed host-weight store."""

    model_name: str
    config_path: Path
    converted_ckpt: Optional[Path]
    cache_dir: Optional[Path]
    node_rank: int
    num_nodes: int
