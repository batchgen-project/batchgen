"""Sole process composition root for model providers and decode-step executors.

All model-specific imports and family bindings stay inside ``batchgen/models/composition.py``.
Authorized server and worker entrypoints import narrow factory callables from this
module rather than importing concrete model packages directly.
"""

from __future__ import annotations

from batchgen.contracts.decode_step import DecodeStepExecutor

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
from batchgen.speculative.composition import (
    create_decode_step_executor,
    create_spec_scheduling_policy,
    list_spec_algorithms,
)

MODULE_CONTRACT = {
    "purpose": "Sole authorized process composition root exposing narrow model-provider and decode-step factories to server and worker entrypoints.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/contracts/decode_step.py",
        "batchgen/models/composition.py",
        "batchgen/speculative/composition.py",
    ],
}

def create_runtime_decode_step_executor(*, backend_factory, **kwargs) -> DecodeStepExecutor:
    """Construct an installed backend without importing its owning runtime layer."""
    executor = backend_factory(**kwargs)
    if not isinstance(executor, DecodeStepExecutor):
        raise TypeError("runtime backend must implement DecodeStepExecutor")
    return executor


__all__ = [
    "create_runtime_decode_step_executor",
    "create_decode_step_executor",
    "create_spec_scheduling_policy",
    "list_spec_algorithms",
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
