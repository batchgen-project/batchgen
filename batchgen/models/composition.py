"""Model-layer provider wiring owned by the L4 model package.

All concrete model-family imports live here inside ``batchgen/models/`` and are
exposed to server/worker entrypoints solely through ``batchgen.composition_root``.
"""

from __future__ import annotations

import logging

from batchgen.config.model_name_utils import is_kimi_k25_backend_model
from batchgen.contracts.parameter_server import (
    LocalParameterServerProtocol,
    LocalParameterServerRequest,
)

logger = logging.getLogger(__name__)

MODULE_CONTRACT = {
    "purpose": "Bind concrete L4 model parameter-server implementations to narrow control-plane requests.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/models/",
        "batchgen/config/model_name_utils.py",
        "batchgen/config/model_registry.py",
        "batchgen/config/cuda_graph_flag_policy.py",
    ],
}

_HY_V4_EXACT_ALIASES = frozenset({"tencent/hy4", "tencent/hy4-fp8", "hy4-a49b"})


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
            debug_num_layers=request.debug_num_layers,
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
            debug_num_layers=request.debug_num_layers,
        )

    raise NotImplementedError(f"Model type for {model_name} not supported")
