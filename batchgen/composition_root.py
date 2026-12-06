"""Sole authorized process composition root bridging entrypoints to model providers.

All model-specific imports and family bindings stay inside ``batchgen/models/composition.py``.
Authorized server and worker entrypoints import narrow factory callables from this
module rather than importing concrete model packages directly.
"""

from __future__ import annotations

from batchgen.models.composition import (
    UnknownModelByteSizeError,
    create_local_parameter_server,
    ensure_kv_catalog_initialized,
    get_declared_host_weight_budgets,
    get_distributed_weight_store_adapter,
    get_model_byte_size,
    get_model_launch_capabilities,
    load_distributed_weight_store_config,
    require_cuda_graph_flag_supported,
    verify_published_distributed_weight_store,
)

MODULE_CONTRACT = {
    "purpose": "Sole authorized process composition root exposing narrow model-provider factories to server and worker entrypoints.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/models/composition.py",
    ],
}

__all__ = [
    "UnknownModelByteSizeError",
    "create_local_parameter_server",
    "ensure_kv_catalog_initialized",
    "get_declared_host_weight_budgets",
    "get_distributed_weight_store_adapter",
    "get_model_byte_size",
    "get_model_launch_capabilities",
    "load_distributed_weight_store_config",
    "require_cuda_graph_flag_supported",
    "verify_published_distributed_weight_store",
]
