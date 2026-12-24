"""Sole process composition root for model providers and decode-step executors.

Responsibility: Expose model and decode-step factories and metadata queries to server and worker entry points.
Owns: None (stateless).
Depends on: Model and speculative provider registries and factory bindings.
Out of scope: Selecting model implementations or managing their lifetimes.
"""

from __future__ import annotations

from batchgen.contracts.decode_step import (
    DecodeAdmissionConfig,
    DecodeStepExecutor,
)
from batchgen.models.composition import (
    UnknownModelByteSizeError,
    any_cuda_graph_requested,
    create_local_parameter_server,
    ensure_kv_catalog_initialized,
    get_debug_key_registry,
    get_declared_host_weight_budgets,
    get_distributed_weight_store_adapter,
    get_model_aux_host_state,
    get_model_byte_size,
    get_model_initializer,
    get_model_launch_capabilities,
    get_model_parallel_strategy_manager,
    get_wrapper_phase_bridge,
    load_distributed_weight_store_config,
    load_model_config,
    load_model_tokenizer,
    preload_spec_target,
    require_cuda_graph_flag_supported,
    runs_startup_before_readiness,
    should_warmup_decode_graphs_before_decode,
    verify_published_distributed_weight_store,
    whole_model_cuda_graph_requested,
)
from batchgen.speculative.composition import (
    compose_model_decode_executor,
    create_decode_step_executor,
    create_spec_algorithm,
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
        "batchgen/speculative/serving.py",
        "batchgen/models/spec_verify_contexts.py",
    ],
}

def validate_decode_options(
    *, speculative_algorithm=None, speculative_draft_model=None,
    speculative_num_tokens=None, decode_page_crossing_reserve=0,
) -> None:
    if speculative_algorithm is not None and speculative_algorithm not in list_spec_algorithms():
        raise ValueError(f"unknown speculative algorithm: {speculative_algorithm}")
    if speculative_num_tokens is not None and (
        type(speculative_num_tokens) is not int or speculative_num_tokens < 1
    ):
        raise ValueError("speculative_num_tokens must be a positive integer")
    if type(decode_page_crossing_reserve) is not int or decode_page_crossing_reserve not in (0, 1):
        raise ValueError("decode_page_crossing_reserve must be 0 or 1")
    if speculative_algorithm is None and (
        speculative_draft_model is not None or speculative_num_tokens is not None
    ):
        raise ValueError("speculative draft model/num tokens require speculative_algorithm")


def create_decode_admission_config(
    *, page_size, speculative_algorithm=None, speculative_draft_model=None,
    speculative_num_tokens=None, decode_page_crossing_reserve=0,
    algorithm=None, draft_kv_pages_per_seq=0,
) -> DecodeAdmissionConfig:
    """Resolve admission inputs at composition time, never inside a worker.

    Draft KV is charged in target-pool page units by the provider's exact
    allocation plan. It is never inferred from an algorithm name or ratio.
    """
    validate_decode_options(
        speculative_algorithm=speculative_algorithm,
        speculative_draft_model=speculative_draft_model,
        speculative_num_tokens=speculative_num_tokens,
        decode_page_crossing_reserve=decode_page_crossing_reserve,
    )
    if speculative_algorithm is not None and speculative_num_tokens is None:
        raise ValueError("speculative_num_tokens is required for speculative admission")
    if algorithm is not None:
        if algorithm.name != speculative_algorithm:
            raise ValueError("speculative algorithm does not match the requested provider")
        if speculative_num_tokens > algorithm.capability.max_draft_k:
            raise ValueError("speculative_num_tokens exceeds the provider capability")
        if algorithm.capability.has_draft_kv != (draft_kv_pages_per_seq > 0):
            raise ValueError("draft KV capability requires an exact positive page charge")
    elif draft_kv_pages_per_seq:
        raise ValueError("draft KV page charge requires an active provider")
    return DecodeAdmissionConfig(
        page_size=page_size,
        max_step_tokens=1 if speculative_algorithm is None else speculative_num_tokens + 1,
        crossing_reserve_pages=decode_page_crossing_reserve,
        draft_kv_pages_per_seq=draft_kv_pages_per_seq,
    )


def resolve_serving_spec_settings(**kwargs):
    """Resolve the same serving contract for CLI validation and worker startup."""
    from batchgen.speculative.serving import (
        resolve_serving_spec_settings as resolve,
    )
    return resolve(**kwargs)


def create_serving_spec_runtime(**kwargs):
    from batchgen.models.spec_verify_contexts import (
        ServingVerifyContexts,
        create_native_spec_resources,
    )
    from batchgen.speculative.serving import ServingSpecRuntime
    return ServingSpecRuntime(contexts_factory=ServingVerifyContexts,
                              native_resources_factory=create_native_spec_resources, **kwargs)


def native_spec_manager_options(settings):
    """Use one native-weight contract for initializer and manager construction."""
    if settings is None:
        return {}
    if settings.model_name.lower().rsplit("/", 1)[-1] == "gpt-oss-120b":
        return {"max_draft_k": settings.num_tokens}
    return {"mtp": {"load_mtp_layer": True}, "dfly": {"load_dfly": True}}.get(
        settings.algorithm, {}
    )


def capture_prefill_hidden(model, layer_indices, **kwargs):
    from batchgen.models.spec_verify_contexts import (
        capture_prefill_hidden as capture,
    )
    return capture(model, layer_indices, **kwargs)


def bind_serving_spec_counts(**kwargs):
    from batchgen.models.spec_verify_contexts import (
        bind_serving_spec_counts as bind,
    )
    return bind(**kwargs)


def create_runtime_decode_step_executor(
    *, backend_factory=None, speculative_algorithm=None, **kwargs,
) -> DecodeStepExecutor:
    """Select the composed target backend or the installed vanilla backend.

    Speculative construction consumes explicit phase metadata and prefill
    captures. Vanilla never resolves a target interface or loads a drafter.
    """
    if speculative_algorithm is not None:
        if backend_factory is not None:
            raise ValueError("speculative execution cannot also select a vanilla backend")
        executor = compose_model_decode_executor(
            algorithm_name=speculative_algorithm, **kwargs,
        )
    elif backend_factory is not None:
        executor = backend_factory(**kwargs)
    else:
        executor = create_decode_step_executor(**kwargs)
    if not isinstance(executor, DecodeStepExecutor):
        raise TypeError("runtime backend must implement DecodeStepExecutor")
    return executor


__all__ = [
    "compose_model_decode_executor",
    "create_decode_admission_config",
    "validate_decode_options",
    "resolve_serving_spec_settings",
    "create_serving_spec_runtime",
    "native_spec_manager_options",
    "create_runtime_decode_step_executor",
    "create_decode_step_executor",
    "create_spec_algorithm",
    "create_spec_scheduling_policy",
    "list_spec_algorithms",
    "UnknownModelByteSizeError",
    "any_cuda_graph_requested",
    "create_local_parameter_server",
    "ensure_kv_catalog_initialized",
    "get_debug_key_registry",
    "get_declared_host_weight_budgets",
    "get_distributed_weight_store_adapter",
    "get_model_aux_host_state",
    "get_model_byte_size",
    "get_model_initializer",
    "get_model_launch_capabilities",
    "get_model_parallel_strategy_manager",
    "get_wrapper_phase_bridge",
    "load_distributed_weight_store_config",
    "load_model_config",
    "load_model_tokenizer",
    "preload_spec_target",
    "require_cuda_graph_flag_supported",
    "runs_startup_before_readiness",
    "should_warmup_decode_graphs_before_decode",
    "verify_published_distributed_weight_store",
    "whole_model_cuda_graph_requested",
]
