"""Model-declared host weight memory envelopes (bytes, including staging buffer).

Owned by the model layer (L4) and consumed by:
  - model parameter servers/initializers directly (L4 -> L4), and
  - ``batchgen.server.process_utils`` via ``batchgen.composition_root`` for
    launch-time hugepage and host-memory preflight sizing.
"""

from __future__ import annotations

from batchgen.config import model_identity

MODULE_CONTRACT = {
    "purpose": "Declare per-model host weight memory envelopes and exact/variant resolution in the model layer.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [],
}

MODEL_BYTE_SIZES: dict[str, int] = {
    # GPT-OSS-120B: ~65GB total (61GB MXFP4 experts + 4GB BF16 attn/embed)
    "openai/gpt-oss-120b": 70 * 1024**3,
    # DeepSeek models
    "deepseek-ai/DeepSeek-V2-Lite": 32 * 1024**3,
    "deepseek-ai/DeepSeek-V2": 472 * 1024**3,
    "deepseek-ai/DeepSeek-V3": 675 * 1024**3,
    "deepseek-ai/DeepSeek-R1": 675 * 1024**3,  # Same as V3
    "deepseek-ai/DeepSeek-V4-Flash": 180 * 1024**3,
    "deepseek-ai/DeepSeek-V4-Pro": 700 * 1024**3,
    # Mixtral models
    "mistralai/Mixtral-8x7B-Instruct-v0.1": 96 * 1024**3,
    "mistralai/Mixtral-8x22B-Instruct-v0.1": 286 * 1024**3,
    # Kimi K2.5: ~580GB INT4 experts + ~20GB BF16 (attn/shared/embed) ~= 600GB + buffer
    "moonshotai/Kimi-K2.5": 650 * 1024**3,
    "moonshotai/Kimi-K2.6": 650 * 1024**3,
    # Kimi-Linear-48B-A3B: ~96 GiB BF16 total; 110 GiB with buffer, the
    # constant its parameter server reserves (_KIMI_LINEAR_48B_BYTE_SIZE).
    "moonshotai/Kimi-Linear-48B-A3B-Instruct": 110 * 1024**3,
    # Kimi-K3: the released checkpoint's metadata.total_size
    # (1,560,860,324,864 B) plus one 4 KiB alignment unit per shard (96), the
    # reservation k3_shm_byte_size computes from that index. Kimi-K3.1-Pro is
    # the same rule on its own index (1,561,217,377,280 B, 96 shards).
    "moonshotai/Kimi-K3": 1_560_860_324_864 + 96 * 4096,
    "moonshotai/Kimi-K3.1-Pro": 1_561_217_377_280 + 96 * 4096,
    # MiniMax-M2.5: ~225GB FP8 experts + ~8GB BF16 (attn/embed/router) ~= 233GB
    "MiniMaxAI/MiniMax-M2.5": 250 * 1024**3,
    # GLM-5-FP8: 675GB FP8 experts + 17.3GB attn+DSA + 4.5GB embed/dense ~= 700GB + buffer
    "zai-org/GLM-5-FP8": 760 * 1024**3,
    # GLM-5: 1350GB BF16 experts + 17.3GB attn+DSA + 5.4GB shared + 4.5GB embed/dense ~= 1380GB + buffer
    "zai-org/GLM-5": 1400 * 1024**3,
    # GLM-5.1 / GLM-5.1-FP8: same architecture + param count as GLM-5 (754B), same sizes.
    "zai-org/GLM-5.1-FP8": 760 * 1024**3,
    "zai-org/GLM-5.1": 1400 * 1024**3,
    # GLM-5.2 / GLM-5.2-FP8: same architecture family + sizes as GLM-5.1.
    "zai-org/GLM-5.2-FP8": 760 * 1024**3,
    "zai-org/GLM-5.2": 1400 * 1024**3,
    # GLM-5.3 FP8 has the same released tensor total and host-weight envelope
    # as GLM-5.2 FP8.
    "zai-org/GLM-5.3-FP8": 760 * 1024**3,
    "zai-org/GLM-5.3": 1400 * 1024**3,
}

_MODEL_BYTE_SIZE_INDEX = model_identity.build_index(MODEL_BYTE_SIZES)


class UnknownModelByteSizeError(ValueError):
    """``--model`` names no model with a host weight envelope."""


def get_model_byte_size(model_name: str) -> int:
    """Host weight envelope of ``model_name``, in bytes.

    Raises:
        UnknownModelByteSizeError: ``model_name`` names no entry of
            ``MODEL_BYTE_SIZES``.
    """
    if model_name in MODEL_BYTE_SIZES:
        return MODEL_BYTE_SIZES[model_name]
    named = model_identity.lookup(_MODEL_BYTE_SIZE_INDEX, model_name)
    if named is not None:
        return named

    raise UnknownModelByteSizeError(
        f"Model {model_name!r} has no host weight envelope. Add an exact entry "
        "keyed by its released Hugging Face id to "
        "batchgen.models.host_weight_budgets.MODEL_BYTE_SIZES; a local directory "
        "named after that id and its Base/Instruct/dated variants then "
        "resolve to it."
    )
