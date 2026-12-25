"""Model-layer provider wiring owned by the L4 model package.

All concrete model-family imports live here inside ``batchgen/models/`` and are
exposed to server/worker entrypoints solely through ``batchgen.worker.engine.composition_root``.
"""

from __future__ import annotations

import logging
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Optional, Union

from batchgen.config.cuda_graph_flag_policy import (
    any_cuda_graph_requested as any_cuda_graph_requested,
)
from batchgen.config.cuda_graph_flag_policy import (
    require_cuda_graph_flag_supported as _require_cuda_graph_flag_supported,
)
from batchgen.config.cuda_graph_flag_policy import (
    should_warmup_decode_graphs_before_decode as should_warmup_decode_graphs_before_decode,
)
from batchgen.config.cuda_graph_flag_policy import (
    whole_model_cuda_graph_requested as whole_model_cuda_graph_requested,
)
from batchgen.config.model_name_utils import (
    is_kimi_k25_backend_model,
)
from batchgen.config.model_name_utils import (
    runs_startup_before_readiness as runs_startup_before_readiness,
)
from batchgen.contracts.distributed_weight_store import (
    DistributedWeightStoreAdapter,
)
from batchgen.contracts.kv_profile import HostKVCatalog
from batchgen.contracts.parameter_server import (
    LocalParameterServerProtocol,
    LocalParameterServerRequest,
)
from batchgen.contracts.prefix_reuse import (
    PREFIX_REUSE_CATALOG_LOCK,
    is_prefix_reuse_catalog_installed,
)
from batchgen.contracts.server_debug_state import Registry
from batchgen.contracts.server_launch import (
    DistributedWeightStorePreflightRequest,
    HostAuxStateModel,
    ModelLaunchCapabilities,
)
from batchgen.contracts.worker_model import WrapperPhaseBridge
from batchgen.models.host_weight_budgets import (
    MODEL_BYTE_SIZES,
    flash_host_pages_record_bytes,
)
from batchgen.models.host_weight_budgets import (
    UnknownModelByteSizeError as UnknownModelByteSizeError,
)
from batchgen.models.host_weight_budgets import (
    get_model_byte_size as get_model_byte_size,
)
from batchgen.models.kv_profiles import ensure_default_kv_catalog
from batchgen.models.prefix_reuse_profiles import (
    install_default_prefix_reuse_catalog,
)

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
    "purpose": "Bind concrete L4 model providers, weight budgets, and launch capabilities to narrow control-plane requests.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/models/",
        "batchgen/contracts/worker_model.py",
        "batchgen/contracts/server_debug_state.py",
        "batchgen/config/tokenizer_registry.py",
        "batchgen/models/get_initializer.py",
        "batchgen/models/get_parallel_strategy_manager.py",
        "batchgen/config/model_name_utils.py",
        "batchgen/config/model_registry.py",
        "batchgen/config/cuda_graph_flag_policy.py",
    ],
}

_HY_V4_EXACT_ALIASES = frozenset({"tencent/hy4", "tencent/hy4-fp8", "hy4-a49b"})
_K3_DISTRIBUTED_NODE_COUNTS = (2, 4)
_K3_FAMILY_MODEL_TYPES = frozenset({"kimi_k3", "kimi_k31"})
_SHARED_RUNTIME_QUALIFIED_EXACT_IDS = (
    "openai/gpt-oss-120b",
    "tencent/Hy4-flash",
    "tencent/Hy4-flash-FP8",
)


def ensure_kv_catalog_initialized() -> HostKVCatalog:
    """Bind both validated snapshots before any prefix lookup can proceed."""
    with PREFIX_REUSE_CATALOG_LOCK:
        # Check an existing binding before mutating either catalog. If unset,
        # publish only after the KV installation has succeeded.
        if is_prefix_reuse_catalog_installed():
            install_default_prefix_reuse_catalog()
            return ensure_default_kv_catalog()
        catalog = ensure_default_kv_catalog()
        install_default_prefix_reuse_catalog()
        return catalog


def get_declared_host_weight_budgets() -> Dict[str, int]:
    """Return the model-declared host weight byte-size table."""
    return MODEL_BYTE_SIZES


def preload_spec_target(model_name: str) -> None:
    """Create the target's graph loggers before deployment starts deferring logs."""
    if model_name.lower().rsplit("/", 1)[-1] in ("kimi-k3.1", "kimi-k3.1-pro"):
        import_module("batchgen.models.moonshotai.kimi_linear.spec_target")


def _is_kimi_k3_registered_model(model_name: Optional[str]) -> bool:
    from batchgen.config.model_registry import (
        detect_model_type_from_identifier,
    )

    model_type = detect_model_type_from_identifier(model_name or "")
    return model_type in _K3_FAMILY_MODEL_TYPES


def _is_hy_v4_registered_model(model_name: Optional[str]) -> bool:
    from batchgen.models.hy import FLASH_MODEL_NAMES

    name = (model_name or "").strip().lower()
    if name in FLASH_MODEL_NAMES:
        return False
    if name in _HY_V4_EXACT_ALIASES:
        return True
    from batchgen.config.model_registry import (
        _detect_model_type_from_identifier,
    )

    return _detect_model_type_from_identifier(model_name or "") == "hy_v4_vl"


def get_model_launch_capabilities(model_name: Optional[str]) -> ModelLaunchCapabilities:
    """Resolve model-specific launch capabilities without leaking model rules into L1."""
    from batchgen.models.model_identifiers import is_deepseek_v41_flash

    if is_deepseek_v41_flash(model_name or ""):
        return ModelLaunchCapabilities(requires_converted_ckpt=False)

    is_k3 = _is_kimi_k3_registered_model(model_name)
    is_hy4 = _is_hy_v4_registered_model(model_name)
    supports_dist = is_k3 or is_hy4
    # Exact release ID qualification only — local aliases must not widen shared-mode scope.
    supports_shared = model_name in _SHARED_RUNTIME_QUALIFIED_EXACT_IDS
    family_label = "HY4-A49B" if is_hy4 else "Kimi-K3"
    builder_mod = (
        "batchgen.models.hy.hy_v4.store_builder"
        if is_hy4
        else "batchgen.models.moonshotai.kimi_linear.store_builder"
    )
    return ModelLaunchCapabilities(
        supports_distributed_weight_store=supports_dist,
        distributed_weight_node_counts=_K3_DISTRIBUTED_NODE_COUNTS if supports_dist else (),
        distributed_weight_gpus_per_node=8,
        default_multi_node_distributed_weights=supports_dist,
        distributed_store_unsupported_message=(
            "--distributed-weight-config currently supports Kimi-K3 and HY4-A49B only"
        ),
        distributed_store_topology_message=(
            f"{family_label} distributed host weights require "
            "--nnodes 2 --world-size 16 or --nnodes 4 --world-size 32"
        ),
        multi_node_default_distributed_message=(
            f"{family_label} multi-node defaults to the distributed host-weight "
            "store: pass --distributed-weight-config <node.json> (build "
            f"it with python -m {builder_mod}), or opt in to the replicated "
            "parameter server with --replicated-weights (it needs room "
            "for the whole checkpoint in host memory on every node and is "
            "not safe on shared nodes)"
        ),
        replicated_weights_refusal_message=(
            "--replicated-weights only selects the weight source of a "
            "multi-node distributed-weight launch (--nnodes > 1); every other launch "
            "already uses the replicated parameter server, so drop the flag"
        ),
        supports_shared_runtime=supports_shared,
        shared_runtime_refusal_message=(
            f"shared mode is qualified only for {', '.join(_SHARED_RUNTIME_QUALIFIED_EXACT_IDS)}"
            f", got {model_name!r}"
        ),
        requires_o200k_tiktoken=_uses_o200k_tiktoken(model_name),
        # GPT-OSS builds its EP layout before it applies offloading ratio, and hy_v4_flash refuses offloading.
        supports_ep_offloading_in_shared=False,
    )


def _uses_o200k_tiktoken(model_name: Optional[str]) -> bool:
    from batchgen.config.model_registry import (
        detect_model_type_from_identifier,
    )

    return detect_model_type_from_identifier(model_name or "") == "gpt_oss"


_DSA_LAYER_KIND = "deepseek_sparse_attention"


def get_model_aux_host_state(
    model_name: Optional[str],
    *,
    cache_dir: Optional[Union[str, Path]],
    kv_dtype: str = "bfloat16",
) -> Optional[HostAuxStateModel]:
    """The model's auxiliary host arena that scales with host KV, or None.

    hy_v4_flash keeps one ``FlashHostPages`` record per primary host KV page
    in a server-owned memfd outside the host KV budget. Its record size is
    ``flash_host_pages_record_bytes(n_dsa_layers, page_tokens)`` and the page
    count is the one the host KV config derives from the budget, so the term
    is exact whenever the checkpoint's layer schedule is readable. Without
    it every layer is counted as a DSA layer: an upper bound, reported as a
    reserve rather than an allocator identity.
    """

    from batchgen.models.hy import FLASH_MODEL_NAMES

    if (model_name or "").strip().lower() not in FLASH_MODEL_NAMES:
        return None
    profile = ensure_kv_catalog_initialized().resolve_primary(model_name)
    page_tokens = int(profile.page_size)
    # DSA and sliding attention share one primary MLA pool with a uniform stride.
    # Sizing a packed page here does not enable FP8 in the BF16-only worker.
    if kv_dtype in ("bf16", "bfloat16"):
        layer_page_bytes = profile.bytes_per_page()
    elif kv_dtype == "fp8_ds_mla":
        # 512 FP8 latent values, four FP32 scales and 64 BF16 RoPE values.
        layer_page_bytes = page_tokens * (512 + 4 * 4 + 64 * 2)
    else:
        raise ValueError(f"Unsupported hy_v4_flash kv_dtype: {kv_dtype!r}")
    host_kv_page_bytes = profile.num_layers * layer_page_bytes
    try:
        if cache_dir is None:
            raise FileNotFoundError("no checkpoint directory was named")
        from batchgen.models.hy.hy_v4_flash.config import load_serving_config

        layer_types = load_serving_config(cache_dir).layer_types
        n_dsa_layers = sum(kind == _DSA_LAYER_KIND for kind in layer_types)
        exact = True
        source = f"flash_host_pages_bytes({n_dsa_layers} DSA layers)"
    except Exception as error:  # noqa: BLE001 - fall back to the upper bound
        n_dsa_layers = int(profile.num_layers)
        exact = False
        source = (
            f"flash_host_pages_bytes(upper bound: all {n_dsa_layers} layers; "
            f"checkpoint layer schedule unavailable: {error})"
        )
    return HostAuxStateModel(
        name="flash_host_pages",
        record_bytes=flash_host_pages_record_bytes(n_dsa_layers, page_tokens),
        host_kv_page_bytes=host_kv_page_bytes,
        exact=exact,
        source=source,
    )


def require_cuda_graph_flag_supported(
    model_name: str, *, enable_cuda_graph: bool
) -> None:
    """Validate --enable-cuda-graph against the model-layer graph flag policy."""
    _require_cuda_graph_flag_supported(
        model_name, enable_cuda_graph=enable_cuda_graph
    )


def get_distributed_weight_store_adapter() -> DistributedWeightStoreAdapter:
    """Return the model-layer distributed weight store format/manifest adapter."""
    from batchgen.models.moonshotai.kimi_linear.distributed_weight_store import (
        DistributedMetadataError,
        load_distributed_weight_config,
        read_distributed_weight_config,
    )
    from batchgen.models.moonshotai.kimi_linear.store_builder import (
        DEFAULT_READ_BUFFER_BYTES,
        MANIFEST_FILE_NAME,
        METADATA_FILE_NAME,
        STAGED_COMPLETE_FILE_NAME,
        STORE_FILE_NAME,
        K3StoreBuilderError,
        K3StoreManifestError,
        complete_staged_store,
        hash_store_segment,
        manifest_segment_spans,
        parallel_map,
        rebuild_command,
        staged_store_id,
        verify_store_manifest,
    )

    return DistributedWeightStoreAdapter(
        store_file_name=STORE_FILE_NAME,
        metadata_file_name=METADATA_FILE_NAME,
        manifest_file_name=MANIFEST_FILE_NAME,
        complete_file_name=STAGED_COMPLETE_FILE_NAME,
        default_read_buffer_bytes=DEFAULT_READ_BUFFER_BYTES,
        manifest_error_types=(K3StoreManifestError, ValueError, OSError),
        layout_error_types=(K3StoreBuilderError, DistributedMetadataError, OSError),
        read_config=read_distributed_weight_config,
        load_and_verify_config=load_distributed_weight_config,
        verify_manifest=verify_store_manifest,
        staged_store_id=staged_store_id,
        manifest_segment_spans=manifest_segment_spans,
        hash_store_segment=hash_store_segment,
        parallel_map=parallel_map,
        complete_staged_store=complete_staged_store,
        rebuild_command=rebuild_command,
        node_shm_label=lambda node_rank: f"distributed_k3_node{node_rank}",
    )


def load_distributed_weight_store_config(
    config_path: Union[Path, str],
) -> Dict[str, Any]:
    """Load and verify a node's distributed host-weight store configuration."""
    return get_distributed_weight_store_adapter().load_and_verify_config(config_path)


def verify_published_distributed_weight_store(
    request: DistributedWeightStorePreflightRequest,
) -> None:
    """Verify a published distributed host-weight store manifest and node rank binding."""
    from batchgen.models.moonshotai.kimi_linear.store_builder import (
        K3StoreManifestError,
        complete_staged_store,
        rebuild_command,
        verify_published_store,
    )

    verified = verify_published_store(
        request.config_path,
        converted_ckpt=request.converted_ckpt,
        cache_dir=request.cache_dir,
        node_rank=request.node_rank,
        num_nodes=request.num_nodes,
        spot_check_store_path=complete_staged_store(request.config_path),
    )
    config = verified["config"]
    if (config["node_rank"], config["num_nodes"]) != (
        request.node_rank,
        request.num_nodes,
    ):
        raise K3StoreManifestError(
            f"{request.config_path} is node {config['node_rank']} "
            f"of {config['num_nodes']}, but this launch is --node-rank "
            f"{request.node_rank} --nnodes {request.num_nodes}: pass this node's own "
            "config, or build it with: "
            + rebuild_command(
                request.config_path.parent / f"node{request.node_rank}.json",
                None,
                converted_ckpt=request.converted_ckpt,
                cache_dir=request.cache_dir,
                manifest=verified["manifest"],
                node_rank=request.node_rank,
                num_nodes=request.num_nodes,
            )
        )


def create_local_parameter_server(
    request: LocalParameterServerRequest,
) -> LocalParameterServerProtocol:
    """Instantiate the model-specific local parameter server without calling Init().

    Preserves exact dispatch precedence and per-model constructor signatures.
    The caller (WorkerManager) owns Init(), immediate instance publication, and
    rollback on any post-Init failure.
    """
    model_name = request.model_name
    model_lower = model_name.lower()

    from batchgen.models.model_identifiers import is_deepseek_v41_flash

    if is_deepseek_v41_flash(model_name):
        from batchgen.models.deepseek.deepseekv41_flash.deepseekv41_flash_parameter_server import (
            DeepSeekV41FlashParameterServer,
        )

        return DeepSeekV41FlashParameterServer(
            model_name, request.cache_dir, request.converted_ckpt_dir,
            enable_hugetlbfs=request.enable_hugetlbfs, enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "deepseek-v4" in model_lower:
        from batchgen.models.deepseek.deepseekv4_flash.deepseekv4_flash_parameter_server import (
            DeepSeekV4Flash_Parameter_Server,
        )

        return DeepSeekV4Flash_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "deepseek" in model_lower:
        from batchgen.models.deepseek.deepseek_parameter_server import (
            DeepSeek_Parameter_Server,
        )

        return DeepSeek_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "mixtral" in model_lower:
        from batchgen.models.mixtral.mixtral_parameter_server import (
            Mixtral_Parameter_Server,
        )

        return Mixtral_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "gpt-oss-120b" in model_lower:
        from batchgen.models.openai.gpt_oss_120b.gpt_oss_parameter_server import (
            GptOss_Parameter_Server,
        )

        return GptOss_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
            debug_num_layers=request.debug_num_layers,
        )

    if "kimi-linear" in model_lower or "kimi-k3" in model_lower:
        from batchgen.models.moonshotai.kimi_linear.kimi_parameter_server import (
            KimiLinear_Parameter_Server,
        )

        return KimiLinear_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
            debug_num_layers=request.debug_num_layers,
        )

    if is_kimi_k25_backend_model(model_name):
        from batchgen.models.moonshotai.kimi_k25.kimi_parameter_server import (
            KimiK25_Parameter_Server,
        )

        return KimiK25_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "minimax" in model_lower:
        from batchgen.models.minimax.minimax_m25.minimax_m25_parameter_server import (
            MiniMaxM25_Parameter_Server,
        )

        return MiniMaxM25_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if "glm-5" in model_lower or "glm5" in model_lower:
        logger.debug("Importing GLM5_Parameter_Server for %s", model_name)
        from batchgen.models.glm.glm5.glm5_parameter_server import (
            GLM5_Parameter_Server,
        )

        return GLM5_Parameter_Server(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
            debug_num_layers=request.debug_num_layers,
            load_mtp_layer=request.speculative_algorithm == "mtp",
        )

    from batchgen.models.hy import FLASH_MODEL_NAMES

    if model_lower in FLASH_MODEL_NAMES:
        from batchgen.models.hy.hy_v4_flash.hy_v4_flash_parameter_server import (
            HyV4FlashParameterServer,
        )

        return HyV4FlashParameterServer(
            model_name, request.cache_dir, request.converted_ckpt_dir,
            request.enable_hugetlbfs, enable_thp=request.enable_thp,
            debug_num_layers=request.debug_num_layers,
            allowed_numa_nodes=request.allowed_numa_nodes,
        )

    if model_lower in _HY_V4_EXACT_ALIASES:
        from batchgen.models.hy.hy_v4.hy_v4_parameter_server import (
            HyV4NativeParameterServer,
        )

        return HyV4NativeParameterServer(
            model_name,
            request.cache_dir,
            request.converted_ckpt_dir,
            request.enable_hugetlbfs,
            enable_thp=request.enable_thp,
            allowed_numa_nodes=request.allowed_numa_nodes,
            debug_num_layers=request.debug_num_layers,
            load_dfly=request.speculative_algorithm == "dfly",
        )

    raise NotImplementedError(f"Model type for {model_name} not supported")


def get_wrapper_phase_bridge() -> WrapperPhaseBridge:
    from batchgen.models.wrappers.bridge import DefaultWrapperPhaseBridge

    return DefaultWrapperPhaseBridge()


def get_debug_key_registry() -> Registry:
    from batchgen.config.model_registry import DEBUG_KEY_REGISTRY

    return DEBUG_KEY_REGISTRY


def load_model_config(model_name: str) -> Any:
    from batchgen.config.model_registry import load_config

    return load_config(model_name)


def load_model_tokenizer(model_name: str) -> Any:
    from batchgen.config.tokenizer_registry import load_tokenizer

    return load_tokenizer(model_name)


def get_model_initializer(model_name: str) -> type:
    from batchgen.models.get_initializer import get_initializer

    return get_initializer(model_name)


def get_model_parallel_strategy_manager(model_name: str) -> type:
    from batchgen.models.get_parallel_strategy_manager import (
        get_parallel_strategy_manager,
    )

    return get_parallel_strategy_manager(model_name)
