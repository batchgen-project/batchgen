"""Pure stdlib contracts for model-declared host budgets and server launch capabilities.

Responsibility: Describe model launch capabilities and distributed store preflight inputs.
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


@dataclass(frozen=True)
class DistributedWeightStorePreflightRequest:
    """Launch arguments needed to verify a published distributed host-weight store."""

    model_name: str
    config_path: Path
    converted_ckpt: Optional[Path]
    cache_dir: Optional[Path]
    node_rank: int
    num_nodes: int
