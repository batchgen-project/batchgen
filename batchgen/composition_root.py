"""Sole authorized process composition root bridging entrypoints to model providers.

All model-specific imports and family bindings stay inside ``batchgen/models/composition.py``.
Authorized server and worker entrypoints import narrow factory callables from this
module rather than importing concrete model packages directly.
"""

from __future__ import annotations

from batchgen.models.composition import (
    UnknownModelByteSizeError,
    any_cuda_graph_requested,
    create_local_parameter_server,
    ensure_kv_catalog_initialized,
    get_debug_key_registry,
    get_declared_host_weight_budgets,
    get_distributed_weight_store_adapter,
    get_model_byte_size,
    get_model_initializer,
    get_model_launch_capabilities,
    get_model_parallel_strategy_manager,
    get_wrapper_phase_bridge,
    load_distributed_weight_store_config,
    load_model_config,
    load_model_tokenizer,
    require_cuda_graph_flag_supported,
    runs_startup_before_readiness,
    should_warmup_decode_graphs_before_decode,
    verify_published_distributed_weight_store,
    whole_model_cuda_graph_requested,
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
    "any_cuda_graph_requested",
    "create_local_parameter_server",
    "ensure_kv_catalog_initialized",
    "get_debug_key_registry",
    "get_declared_host_weight_budgets",
    "get_distributed_weight_store_adapter",
    "get_model_byte_size",
    "get_model_initializer",
    "get_model_launch_capabilities",
    "get_model_parallel_strategy_manager",
    "get_wrapper_phase_bridge",
    "load_distributed_weight_store_config",
    "load_model_config",
    "load_model_tokenizer",
    "require_cuda_graph_flag_supported",
    "runs_startup_before_readiness",
    "should_warmup_decode_graphs_before_decode",
    "verify_published_distributed_weight_store",
    "whole_model_cuda_graph_requested",
]
