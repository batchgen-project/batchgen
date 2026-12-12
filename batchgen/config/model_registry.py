# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                            #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#                                                                               #
#  you may obtain a copy of the license at                                      #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
#                                                                               #
#  unless required by applicable law or agreed to in writing, software          #
#  distributed under the license is distributed on an "as is" basis,            #
#  without warranties or conditions of any kind, either express or implied.     #
#  see the license for the specific language governing permissions and          #
#  limitations under the license.                                               #
# ---------------------------------------------------------------------------- #

"""Model configuration registry for BatchGen.

This module provides:
1. A registry for model-specific config classes
2. Auto-detection of model type from config.json
3. A unified load_config() function to replace AutoConfig.from_pretrained()

Usage:
    from batchgen.config.model_registry import load_config

    # Load config from local model directory
    config = load_config("/path/to/model")

    # Load config from HuggingFace model identifier
    config = load_config("deepseek-ai/DeepSeek-R1", cache_dir="/path/to/cache")

    # Access config attributes
    print(config.model_type)
    print(config.num_hidden_layers)
    print(config.is_moe())
"""

from typing import Dict, Type, Optional, TYPE_CHECKING
from pathlib import Path
import json
import logging
import os
import re

from batchgen.models.glm.glm5.releases import (
    model_name_patterns as _glm5_model_name_patterns,
)

from .model_name_utils import KIMI_K25_BACKEND_MODEL_IDS

if TYPE_CHECKING:
    from .model_config import BaseModelConfig

logger = logging.getLogger(__name__)


# Registry mapping model_type -> config class
CONFIG_REGISTRY: Dict[str, Type["BaseModelConfig"]] = {}

# Architecture name patterns for fallback detection
ARCH_PATTERNS: Dict[str, str] = {
    "DeepseekV4": "deepseek_v4",
    "DeepseekV3": "deepseek_v3",
    "DeepseekV2": "deepseek_v2",
    "Mixtral": "mixtral",
    "GptOss": "gpt_oss",
    "Qwen2Moe": "qwen2_moe",
    "MiniMaxM2": "minimax_m25",
    "GlmMoeDsa": "glm_moe_dsa",
}

# Model name/identifier patterns for detection from HuggingFace model IDs
# Maps patterns found in model names to model_type
_MODEL_SUBSTRINGS: Dict[str, str] = {
    "DeepSeek-V4-Flash": "deepseek_v4",
    "DeepSeek-V4-Pro": "deepseek_v4",
    "MiniMax-M2.5": "minimax_m25",
    "MiniMaxAI/MiniMax-M2.5": "minimax_m25",
    "DeepSeek-R1": "deepseek_v3",
    "DeepSeek-V3": "deepseek_v3",
    "DeepSeek-V2-Lite": "deepseek_v2",
    "DeepSeek-V2": "deepseek_v2",
    "Mixtral-8x22B": "mixtral",
    "Mixtral-8x7B": "mixtral",
    "gpt-oss": "gpt_oss",
    # GLM-5 / GLM-5.1 share an architecturally-identical glm_moe_dsa graph
    # (754B MoE + DSA, 78 layers, identical config.json apart from transformers_version).
    # GLM-5.2 and GLM-5.3 share the model graph but get OWN config identities
    # (longer context, nested rope, extra DSA indexer knobs, and separate chat
    # contracts). Generated from batchgen/models/glm/glm5/releases.py,
    # most-specific first so `GLM-5.2-FP8` doesn't get swallowed by the broad
    # `GLM-5` entry.
    **_glm5_model_name_patterns(),
    # Kimi-Linear (testbed) + Kimi-K3 family (hybrid KDA + NoPE-MLA MoE).
    # More-specific patterns MUST precede the broad "Kimi-K3": it is a
    # substring of "Kimi-K3.1-Pro", so without the entries below a K3.1
    # identifier binds to the DENSE kimi_k3 config, which carries no
    # dsa_config — a loadable, runnable model whose 24 full-attention layers
    # silently attend over the whole context while the checkpoint's 120
    # indexer tensors have no destination. Same hazard the broad "GLM-5"
    # entry has, and _warn_if_unlisted_glm5_variant is the precedent for
    # guarding a future unlisted Kimi-K3.x the same way.
    "Kimi-Linear-48B-A3B": "kimi_linear",
    "Kimi-Linear": "kimi_linear",
    "Kimi-K3.1-Pro": "kimi_k31",
    "Kimi-K3.1": "kimi_k31",
    "Kimi-K3": "kimi_k3",
}

for model_id in KIMI_K25_BACKEND_MODEL_IDS:
    _MODEL_SUBSTRINGS[model_id] = "kimi_k25"


# HY4 releases have different architectures. Match a complete checkpoint name,
# including its precision suffix, before considering other families' substrings.
HY4_MODEL_TYPES = {
    "tencent/Hy4-flash-FP8": "hy_v4_flash",
    "tencent/Hy4-Flash-FP8": "hy_v4_flash",
    "tencent/Hy4-flash": "hy_v4_flash",
    "tencent/Hy4-Flash": "hy_v4_flash",
    "tencent-Hy4-flash": "hy_v4_flash",
    "tencent-Hy4-Flash": "hy_v4_flash",
    "hy4-flash": "hy_v4_flash",
    "hy4-a12b": "hy_v4_flash",
    "hy_v4_flash": "hy_v4_flash",
    "tencent/Hy4-FP8": "hy_v4_vl",
    "tencent/Hy4": "hy_v4_vl",
    "tencent-Hy4": "hy_v4_vl",
    "hy4-a49b": "hy_v4_vl",
    "hy_v4_vl": "hy_v4_vl",
}
MODEL_NAME_PATTERNS = {**_MODEL_SUBSTRINGS, **HY4_MODEL_TYPES}
_HY4_CHECKPOINT_NAMES = {
    Path(alias).name.lower().removeprefix("tencent-"): model_type
    for alias, model_type in HY4_MODEL_TYPES.items()
}


def resolve_hy4_model_type(model_identifier: str) -> Optional[str]:
    """Match a repo ID or a staged directory; refuse unlisted HY4 variants."""
    identifier = model_identifier.strip().rstrip("/")
    path = Path(identifier)
    name = path.name.lower()
    # Hugging Face cache paths end in models--ORG--REPO/snapshots/REVISION.
    if path.parent.name == "snapshots" and path.parent.parent.name.startswith("models--"):
        name = path.parent.parent.name.lower()
    name = name.removeprefix("models--tencent--").removeprefix("tencent-")
    if not name.startswith(("hy4", "hy_v4")):
        return None
    # For an org/repo identifier, only Tencent owns these release aliases.
    if (identifier.count("/") == 1 and not path.is_absolute()
            and path.parent.name.lower() not in ("", "..", "tencent")
            and not path.is_dir()):
        raise ValueError(f"Unknown HY4 model identifier {model_identifier!r}")
    if name not in _HY4_CHECKPOINT_NAMES:
        raise ValueError(f"Unknown HY4 model identifier {model_identifier!r}")
    return _HY4_CHECKPOINT_NAMES[name]


def register_config(model_type: str):
    """Decorator to register a config class for a model type.

    Usage:
        @register_config("gpt_oss")
        @dataclass
        class GptOss120BConfig(BaseModelConfig):
            ...

    Args:
        model_type: The model_type string in config.json

    Returns:
        Decorator function
    """
    def decorator(cls: Type["BaseModelConfig"]) -> Type["BaseModelConfig"]:
        CONFIG_REGISTRY[model_type] = cls
        logger.debug(f"Registered config class {cls.__name__} for model_type={model_type}")
        return cls
    return decorator


def _warn_if_unlisted_glm5_variant(model_identifier: str, matched_pattern: str) -> None:
    """Loudly warn when a GLM-5.x identifier resolved via the broad ``GLM-5``
    catch-all rather than an explicitly-listed variant.

    ``"GLM-5"`` is a substring of every future minor (``GLM-5.3``, ``GLM-5.9``)
    and of superstrings like ``GLM-50``. Without this guard such an identifier
    silently binds to the GLM-5 base config (glm_moe_dsa) — and if its real
    config.json diverges the engine would be built with wrong dims and no
    diagnostic. We only warn when the matched pattern is the broad ``GLM-5`` /
    ``GLM-5-FP8`` AND the identifier carries a minor/patch token that is not one
    of the explicitly-listed GLM-5.x patterns.
    """
    if matched_pattern not in ("GLM-5", "GLM-5-FP8"):
        return

    # Version tokens that are explicitly listed (and therefore trusted).
    listed_versions = set()
    for pat in MODEL_NAME_PATTERNS:
        m = re.search(r"GLM-5(?:\.(\d+))?", pat)
        if m and pat.startswith("GLM-5"):
            listed_versions.add(m.group(1))  # None for bare "GLM-5", "1", "2", ...

    # Extract the GLM-5 version token from the identifier: an optional trailing
    # integer glued to the 5 (GLM-50) or a dotted minor (GLM-5.3).
    m = re.search(r"GLM-5(\d*)(?:\.(\d+))?", model_identifier)
    if m is None:
        return
    glued, minor = m.group(1), m.group(2)
    # GLM-50 / GLM-51 ... — a superstring of "GLM-5", never a real GLM-5 minor.
    if glued:
        logger.warning(
            "Model identifier %r matched the broad 'GLM-5' pattern as a "
            "superstring (GLM-5%s...). This is almost certainly NOT GLM-5; it "
            "is being resolved to the GLM-5 base config (glm_moe_dsa). Add an "
            "explicit pattern if this is a real variant.",
            model_identifier, glued,
        )
        return
    if minor not in listed_versions:
        logger.warning(
            "Model identifier %r is an unlisted GLM-5.%s variant; it matched the "
            "broad 'GLM-5' pattern and is being resolved to the GLM-5 base config "
            "(glm_moe_dsa). If its config.json diverges from GLM-5 the engine will "
            "be built with wrong dims. Add an explicit 'GLM-5.%s' pattern to "
            "MODEL_NAME_PATTERNS.",
            model_identifier, minor, minor,
        )


def detect_model_type_from_identifier(model_identifier: str) -> Optional[str]:
    """Detect model type from HuggingFace model identifier.

    Args:
        model_identifier: HuggingFace model ID (e.g., "deepseek-ai/DeepSeek-R1")

    Returns:
        model_type string if detected, None otherwise
    """
    hy4_type = resolve_hy4_model_type(model_identifier)
    if hy4_type is not None:
        return hy4_type
    # Check each pattern - order matters (more specific patterns first)
    for pattern, model_type in _MODEL_SUBSTRINGS.items():
        if pattern in model_identifier:
            logger.debug(f"Detected model_type={model_type} from identifier={model_identifier}")
            # Loud guard: an unlisted GLM-5.x that fell through to the broad
            # 'GLM-5' catch-all must not silently bind to the base config.
            _warn_if_unlisted_glm5_variant(model_identifier, pattern)
            return model_type
    return None


_detect_model_type_from_identifier = detect_model_type_from_identifier


def load_config(model_identifier: str) -> "BaseModelConfig":
    """Auto-detect model type and load appropriate BatchGen config.

    This function replaces HuggingFace's AutoConfig.from_pretrained().

    Detection order:
    1. Try to detect model type from HuggingFace model identifier patterns
    2. If local directory, try model_type field in config.json
    3. Fallback: detect from architectures field in config.json
    4. Ultimate fallback: use BaseModelConfig

    Args:
        model_identifier: Either a HuggingFace model ID (e.g., "deepseek-ai/DeepSeek-R1")
                         or a local path to model directory containing config.json

    Returns:
        Appropriate config class instance with pre-defined BatchGen defaults

    Raises:
        ValueError: If model type cannot be detected and no local config.json exists
    """
    from .model_config import BaseModelConfig

    config = None

    # A local checkout's config.json is authoritative — prefer it over the
    # name-pattern shortcut (Step 1), which returns curated *defaults* and would
    # silently drop data-driven fields (e.g. kimi_linear's `linear_attn_config`)
    # for a local dir whose name happens to match a pattern.
    _local_config_json = Path(model_identifier) / "config.json"
    _is_local_dir = _local_config_json.exists()

    # Step 1: Try to detect model type from identifier patterns (HF model IDs).
    if not _is_local_dir:
        detected_type = detect_model_type_from_identifier(model_identifier)
        if detected_type and detected_type in CONFIG_REGISTRY:
            logger.info(f"Using built-in config for model_type={detected_type}")
            config = CONFIG_REGISTRY[detected_type]()
            config._name_or_path = model_identifier
            return config

    # Step 2: Check if it's a local directory with config.json
    config_path = _local_config_json
    if config_path.exists():
        with open(config_path, 'r') as f:
            data = json.load(f)

        # Try model_type first
        model_type = data.get("model_type", "")
        if model_type in CONFIG_REGISTRY:
            logger.debug(f"Loading config for model_type={model_type}")
            config = CONFIG_REGISTRY[model_type].from_dir(model_identifier)
        else:
            # Fallback: detect from architectures
            archs = data.get("architectures", [])
            for arch in archs:
                for pattern, config_type in ARCH_PATTERNS.items():
                    if pattern in arch and config_type in CONFIG_REGISTRY:
                        logger.debug(
                            f"Detected model_type={config_type} from architecture={arch}"
                        )
                        config = CONFIG_REGISTRY[config_type].from_dir(model_identifier)
                        break
                if config is not None:
                    break

        if config is None:
            # Ultimate fallback: use base config from local file
            logger.warning(
                f"Unknown model type '{model_type}' with architectures {archs}. "
                f"Using BaseModelConfig. Registered types: {list(CONFIG_REGISTRY.keys())}"
            )
            config = BaseModelConfig.from_dir(model_identifier)

        config._name_or_path = model_identifier
        return config

    # Step 3: No local config.json and pattern not recognized
    raise ValueError(
        f"Cannot detect model type for '{model_identifier}'. "
        f"Not a recognized HuggingFace model ID and no local config.json found. "
        f"Known patterns: {list(MODEL_NAME_PATTERNS.keys())}. "
        f"Registered model types: {list(CONFIG_REGISTRY.keys())}"
    )


def get_registered_models() -> Dict[str, Type["BaseModelConfig"]]:
    """Get all registered model config classes.

    Returns:
        Dict mapping model_type to config class
    """
    return CONFIG_REGISTRY.copy()


# Import model-specific configs to register them
# These imports trigger the @register_config decorators
def _import_model_configs():
    """Import all model-specific config modules to register them."""
    try:
        from batchgen.models.openai.gpt_oss_120b import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for gpt_oss unavailable: %s", exc)

    try:
        from batchgen.models.deepseek.deepseekv4_flash import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for deepseek_v4 unavailable: %s", exc)

    try:
        from batchgen.models.deepseek.deepseekv3 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for deepseek_v3 unavailable: %s", exc)

    try:
        from batchgen.models.deepseek.deepseekv2 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for deepseek_v2 unavailable: %s", exc)

    try:
        from batchgen.models.mixtral import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for mixtral unavailable: %s", exc)

    try:
        from batchgen.models.moonshotai.kimi_k25 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for kimi_k25 unavailable: %s", exc)

    try:
        from batchgen.models.moonshotai.kimi_linear import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for kimi_linear unavailable: %s", exc)

    try:
        from batchgen.models.minimax.minimax_m25 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for minimax_m25 unavailable: %s", exc)

    try:
        from batchgen.models.glm.glm5 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for glm_moe_dsa unavailable: %s", exc)

    try:
        from batchgen.models.hy.hy_v4 import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for hy_v4_vl unavailable: %s", exc)

    try:
        from batchgen.models.hy.hy_v4_flash import config as _  # noqa: F401
    except ImportError as exc:
        logger.error("Model config module for hy_v4_flash unavailable: %s", exc)


# Auto-import on module load
_import_model_configs()


# ---------------------------------------------------------------------------
# Server-level debug keys (batchgen/server_debug_state.py): core keys plus the keys
# each model family declares in its own package. Assembled here, once, so the
# server validates a change against the full set.
# ---------------------------------------------------------------------------
from batchgen.server_debug_state import CORE_KEYS, CORE_RETIRED, Registry  # noqa: E402
from batchgen.models.glm.glm5 import server_debug_keys as _glm5_debug_keys  # noqa: E402
from batchgen.models.moonshotai.kimi_linear import (  # noqa: E402
    server_debug_keys as _kimi_linear_debug_keys,
)

DEBUG_KEY_REGISTRY = Registry(
    CORE_KEYS + _glm5_debug_keys.DEBUG_KEYS + _kimi_linear_debug_keys.DEBUG_KEYS,
    retired={
        **CORE_RETIRED,
        **_glm5_debug_keys.RETIRED_DEBUG_KEYS,
        **_kimi_linear_debug_keys.RETIRED_DEBUG_KEYS,
    },
)
