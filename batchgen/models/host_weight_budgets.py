"""Model-declared host weight memory envelopes (bytes, including staging buffer).

Owned by the model layer (L4) and consumed by:
  - model parameter servers/initializers directly (L4 -> L4), and
  - ``batchgen.server.process_utils`` via ``batchgen.worker.engine.composition_root`` for
    launch-time hugepage and host-memory preflight sizing.

Also declares the hy_v4_flash ``FlashHostPages`` side-state arena geometry
(``flash_host_pages_record_bytes`` / ``flash_host_pages_bytes``), the single
source of truth for that host region's size.
"""

from __future__ import annotations

from batchgen.config import model_identity
from batchgen.models.glm.glm5.releases import (
    model_byte_sizes as _glm5_model_byte_sizes,
)

MODULE_CONTRACT = {
    "purpose": "Declare per-model host weight memory envelopes and exact/variant resolution in the model layer.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": ["batchgen/models/glm/glm5/releases.py"],
}

# Release checkpoint bytes plus the separate authoritative Engram copy
# (one exponent per 32 values) and net FP8+scale -> BF16 growth for
# every backbone and DSpark grouped output projection.
V41_CHECKPOINT_BYTES = 510_310_000_000
V41_ENGRAM_BYTES = (384_006_168 + 384_016_682) * (256 + 256 // 32)
_V41_WO_A_ELEMENTS = (40 + 3) * (8 * 1024) * (64 * 512 // 8)
V41_WO_A_EXPANSION_BYTES = _V41_WO_A_ELEMENTS - _V41_WO_A_ELEMENTS // (32 * 32)
V41_HOST_WEIGHT_BYTES = V41_CHECKPOINT_BYTES + V41_ENGRAM_BYTES + V41_WO_A_EXPANSION_BYTES

MODEL_BYTE_SIZES: dict[str, int] = {
    # GPT-OSS-120B: ~65GB total (61GB MXFP4 experts + 4GB BF16 attn/embed)
    "openai/gpt-oss-120b": 70 * 1024**3,
    # DeepSeek models
    "deepseek-ai/DeepSeek-V4.1-Flash-1214": V41_HOST_WEIGHT_BYTES,
    "deepseek_v41": V41_HOST_WEIGHT_BYTES,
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
    # HY4 Flash BF16 text_schema (1,436 tensors, including Engram):
    # 218,929,671,168 BF16 + 8,731,725 FP32 + 483,272 int32 elements.
    # PublicationManifest rounds each shard to 4 KiB, then the region to 2 MiB.
    # One tensor per shard maximizes padding over all possible shardings.
    # Native reads go directly to the region, so no staging buffer is needed.
    "tencent/Hy4-flash": 437_896_202_324 + 2_021_292 + 1_794_048,
    # HY4 Flash FP8: ~270GB total (FP8 experts/linears + BF16 attn/embed + Engram)
    "tencent/Hy4-flash-FP8": 280 * 1024**3,
    # GLM-5 family envelopes generated from the single GLM-5 release registry.
    **_glm5_model_byte_sizes(),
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


# hy_v4_flash FlashHostPages side-state arena geometry.  One fixed-size record
# per primary host KV page; the arena (and the server-owned memfd backing it)
# is ``host_kv_pages`` records.  These two functions are the single source of
# truth for that stride: ``FlashHostPages`` lays its views out from them and
# sizes/validates its backing region with them.
#
# Record layout (bytes):
#   [0, 8)    int64 prefix length ending in this page
#   [8, 24)   int64 x2, the last two raw token IDs (full-page endpoint)
#   per DSA layer: (page_tokens // 4) compressed index groups x 132 bytes
#   per DSA layer: one 4 x 131 float32 partial-group tail ring
_FLASH_RECORD_HEADER_BYTES = 24
_FLASH_INDEX_GROUP_TOKENS = 4
_FLASH_INDEX_GROUP_BYTES = 132
_FLASH_TAIL_BYTES = 4 * 131 * 4
_FLASH_MROPE_DELTA_BYTES = 4


def flash_host_pages_record_bytes(n_dsa_layers: int, page_tokens: int) -> int:
    """Bytes of one hy_v4_flash host-page side-state record.

    Raises:
        ValueError: ``page_tokens`` does not hold whole 4-token index groups,
            ``n_dsa_layers`` is negative, or the record is not 8-byte aligned.
    """
    page_tokens = int(page_tokens)
    n_dsa_layers = int(n_dsa_layers)
    if page_tokens < _FLASH_INDEX_GROUP_TOKENS or page_tokens % _FLASH_INDEX_GROUP_TOKENS:
        raise ValueError(
            f"Flash host page size {page_tokens} must contain whole index groups"
        )
    if n_dsa_layers < 0:
        raise ValueError(
            f"Flash host arena needs a non-negative DSA layer count, got {n_dsa_layers}"
        )
    per_layer = (
        (page_tokens // _FLASH_INDEX_GROUP_TOKENS) * _FLASH_INDEX_GROUP_BYTES
        + _FLASH_TAIL_BYTES
    )
    record_bytes = _FLASH_RECORD_HEADER_BYTES + n_dsa_layers * per_layer
    if record_bytes % 8 != 0:
        raise ValueError(
            f"Flash host arena record_bytes={record_bytes} must be 8-byte aligned"
        )
    return record_bytes


def flash_host_pages_bytes(n_dsa_layers: int, host_kv_pages: int, page_tokens: int) -> int:
    """Total bytes of the hy_v4_flash host-page side-state arena.

    Equals ``host_kv_pages * (flash_host_pages_record_bytes(...) + 4)`` where
    the trailing int32 column holds the per-page MRoPE position delta outside
    the kernel-visible record stride.

    Raises:
        ValueError: ``host_kv_pages`` is not positive, or the record geometry
            is invalid (see ``flash_host_pages_record_bytes``).
    """
    record_bytes = flash_host_pages_record_bytes(n_dsa_layers, page_tokens)
    host_kv_pages = int(host_kv_pages)
    if host_kv_pages <= 0:
        raise ValueError("Flash requires positive host KV capacity")
    return host_kv_pages * (record_bytes + _FLASH_MROPE_DELTA_BYTES)
