"""Resolve checkpoint identifiers without loading configuration classes.

Responsibility: Keep checkpoint routing identical across model consumers.
Owns: Ordered name patterns and exact release validation.
Depends on: Standard library, model name helpers and release declarations.
Out of scope: Config class registration and loading.
"""

import logging
import re
from pathlib import Path
from types import MappingProxyType
from typing import Optional

from batchgen.config.model_name_utils import KIMI_K25_BACKEND_MODEL_IDS
from batchgen.models.glm.glm5.releases import (
    model_name_patterns as _glm5_model_name_patterns,
)

logger = logging.getLogger(__name__)

# Model name/identifier patterns for detection from HuggingFace model IDs
# Maps patterns found in model names to model_type
_MODEL_SUBSTRINGS = MappingProxyType({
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
    **dict.fromkeys(KIMI_K25_BACKEND_MODEL_IDS, "kimi_k25"),
})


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
DEEPSEEK_V41_MODEL_TYPES = MappingProxyType({
    "DeepSeek-V4.1-Flash-1214": "deepseek_v41",
    "DeepSeek-V4.1-Flash": "deepseek_v41",
    "deepseek_v41": "deepseek_v41",
})
MODEL_NAME_PATTERNS = {**_MODEL_SUBSTRINGS, **HY4_MODEL_TYPES, **DEEPSEEK_V41_MODEL_TYPES}
_HY4_CHECKPOINT_NAMES = MappingProxyType({
    Path(alias).name.lower().removeprefix("tencent-"): model_type
    for alias, model_type in HY4_MODEL_TYPES.items()
})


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


def is_deepseek_v41_flash(identifier: str) -> bool:
    """Keep the V4.1 release out of the broad legacy V4 dispatch."""
    name = Path(identifier.strip()).name.lower()
    if any(name == alias.lower() for alias in DEEPSEEK_V41_MODEL_TYPES):
        return True
    if name.startswith(("deepseek-v4.1", "deepseek_v41")):
        raise ValueError(f"Unsupported DeepSeek V4.1 release {identifier!r}")
    return False


def detect_model_type_from_identifier(model_identifier: str) -> Optional[str]:
    """Detect model type from HuggingFace model identifier.

    Args:
        model_identifier: HuggingFace model ID (e.g., "deepseek-ai/DeepSeek-R1")

    Returns:
        model_type string if detected, None otherwise
    """
    if is_deepseek_v41_flash(model_identifier):
        return "deepseek_v41"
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
