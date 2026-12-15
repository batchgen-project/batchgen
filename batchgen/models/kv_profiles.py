"""Model-layer declarative Host/GPU KV profile catalog (L4).

Pure declarative data — imports neither ``torch`` nor native extensions.
Every model family declares its primary and optional auxiliary (DSA indexer)
KV profiles atomically here, validated into an immutable ``HostKVCatalog`` at
process start via ``batchgen.worker.engine.composition_root.ensure_kv_catalog_initialized()``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from batchgen.contracts.kv_profile import (
    FP8_DS_MLA_BYTES_PER_TOKEN,
    PAGE_FORMAT_FP8_PAGE_SPLIT,
    PAGE_SPLIT_SCALE_BYTES_PER_TOKEN,
    HostKVCatalog,
    HostKVCatalogEntry,
    HostKVModelProfile,
    build_kv_catalog,
    install_kv_catalog,
)
from batchgen.models.glm.glm5.releases import (
    GLM5_PRIMARY_HOST_KV_PROFILE,
)
from batchgen.models.glm.glm5.releases import (
    indexer_host_kv_aliases as _glm5_indexer_host_kv_aliases,
)
from batchgen.models.hy import FLASH_MODEL_NAMES

MODULE_CONTRACT = {
    "purpose": "Declare immutable model-family Host/GPU KV profiles (primary + optional aux) and build the frozen default HostKVCatalog.",
    "state_lifetime": "process",
    "owned_mutable_state": [],
    "allowed_collaborators": [
        "batchgen/contracts/kv_profile.py",
        "batchgen/models/glm/glm5/releases.py",
        "batchgen/models/hy/__init__.py",
    ],
}

DEEPSEEK_MLA_PROFILE = HostKVModelProfile(
    num_layers=61,
    num_k_heads=1,
    k_head_dim=576,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)


@dataclass(frozen=True)
class DeepSeekV41KVProfile(HostKVModelProfile):
    """The generic pages hold the window. CSA2 owns the other pools."""

    window_tokens = 128
    compressed_bytes_per_token = 3 * (288 // 2) + 288
    indexer_bytes_per_token = 3 * (68 // 2) + 68
    # K and score states per source, two FP32 rows of width 512 each.
    compressor_tail_bytes = 3 * 2 * 2 * 512 * 4

    @property
    def window_bytes(self):
        return self.num_layers * self.window_tokens * self.k_head_dim

    def bytes_per_sequence(self, tokens: int) -> int:
        if type(tokens) is not int or tokens < 0:
            raise ValueError(f"invalid V4.1 sequence length {tokens!r}")
        return self.window_bytes + self.compressor_tail_bytes + tokens * (
            self.compressed_bytes_per_token + self.indexer_bytes_per_token
        )


DEEPSEEK_V41_FLASH_PROFILE = DeepSeekV41KVProfile(
    num_layers=40,
    num_k_heads=1,
    k_head_dim=512 + 512 // 32,
    kv_dtype="float8_e4m3fn",
)

DEEPSEEK_V4_FLASH_PROFILE = HostKVModelProfile(
    num_layers=43,
    num_k_heads=1,
    k_head_dim=512,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

DEEPSEEK_V4_PRO_PROFILE = HostKVModelProfile(
    num_layers=61,
    num_k_heads=1,
    k_head_dim=512,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

# GPT-OSS-120B: GQA with 8 KV heads, head_dim=64, 36 layers.
GPT_OSS_GQA_PROFILE = HostKVModelProfile(
    num_layers=36,
    num_k_heads=8,
    k_head_dim=64,
    num_v_heads=8,
    v_head_dim=64,
    kv_dtype="bfloat16",
)

# DeepSeek-V3.2 DSA: same MLA cache as V3, plus a separate indexer cache.
DEEPSEEK_V3_2_INDEXER_PROFILE = HostKVModelProfile(
    num_layers=61,
    num_k_heads=1,
    k_head_dim=128,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

# MiniMax-M2.5: GQA with 8 KV heads, head_dim=128, 62 layers.
MINIMAX_M25_GQA_PROFILE = HostKVModelProfile(
    num_layers=62,
    num_k_heads=8,
    k_head_dim=128,
    num_v_heads=8,
    v_head_dim=128,
    kv_dtype="bfloat16",
)

# GLM-5 family: MLA cache (78 layers, compressed_kv_dim=576).
GLM5_MLA_PROFILE = HostKVModelProfile(
    num_layers=78,
    num_k_heads=1,
    k_head_dim=576,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

# HY4-A49B MLA stores one compressed BF16 record: kv_lora_rank + qk_rope_head_dim.
HY4_MLA_PROFILE = HostKVModelProfile(
    num_layers=78,
    num_k_heads=1,
    k_head_dim=512 + 64,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
    require_exact_model_name=True,
)

# HY4-A49B DSA: 21 of 78 layers run the full indexer ((0, 1) + range(5, 78, 4)),
# stored densely in DeepGEMM page-split FP8 layout (128 e4m3 K + 4 B fp32 scale).
HY4_INDEXER_LOGICAL_LAYERS = (0, 1) + tuple(range(5, 78, 4))
_HY4_INDEXER_PHYSICAL_BY_LOGICAL = {
    logical_layer: physical_layer
    for physical_layer, logical_layer in enumerate(HY4_INDEXER_LOGICAL_LAYERS)
}
HY4_INDEXER_LAYER_MAP = tuple(
    _HY4_INDEXER_PHYSICAL_BY_LOGICAL.get(layer_idx, -1)
    for layer_idx in range(78)
)
HY4_INDEXER_PROFILE = HostKVModelProfile(
    num_layers=len(HY4_INDEXER_LOGICAL_LAYERS),
    num_k_heads=1,
    k_head_dim=128 + PAGE_SPLIT_SCALE_BYTES_PER_TOKEN,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="float8_e4m3fn",
    logical_to_physical_layer=HY4_INDEXER_LAYER_MAP,
    page_format=PAGE_FORMAT_FP8_PAGE_SPLIT,
    require_exact_model_name=True,
)

# GLM-5 / GLM-5.1 DSA: indexer cache across all 78 layers (bf16 AoS).
GLM5_INDEXER_PROFILE = HostKVModelProfile(
    num_layers=78,
    num_k_heads=1,
    k_head_dim=128,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

# GLM-5.2 / GLM-5.3 DSA: 21 of 78 layers ((0, 1, 2) + range(6, 78, 4)) in
# DeepGEMM page-split FP8 layout (128 B e4m3 K + 4 B fp32 scale = 132 B/token).
GLM5_2_INDEXER_LOGICAL_LAYERS = (0, 1, 2) + tuple(range(6, 78, 4))
_GLM5_2_INDEXER_PHYSICAL_BY_LOGICAL = {
    logical_layer: physical_layer
    for physical_layer, logical_layer in enumerate(GLM5_2_INDEXER_LOGICAL_LAYERS)
}
GLM5_2_INDEXER_LAYER_MAP = tuple(
    _GLM5_2_INDEXER_PHYSICAL_BY_LOGICAL.get(layer_idx, -1)
    for layer_idx in range(78)
)
GLM5_2_INDEXER_PROFILE = HostKVModelProfile(
    num_layers=len(GLM5_2_INDEXER_LOGICAL_LAYERS),
    num_k_heads=1,
    k_head_dim=128 + PAGE_SPLIT_SCALE_BYTES_PER_TOKEN,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="float8_e4m3fn",
    logical_to_physical_layer=GLM5_2_INDEXER_LAYER_MAP,
    page_format=PAGE_FORMAT_FP8_PAGE_SPLIT,
)

# Kimi-K3: 93 logical engine layers -> 24 dense physical MLA layers.
KIMI_K3_MLA_LOGICAL_LAYERS = tuple(range(3, 92, 4)) + (92,)
_KIMI_K3_MLA_PHYSICAL_BY_LOGICAL = {
    logical_layer: physical_layer
    for physical_layer, logical_layer in enumerate(KIMI_K3_MLA_LOGICAL_LAYERS)
}
KIMI_K3_MLA_LAYER_MAP = tuple(
    _KIMI_K3_MLA_PHYSICAL_BY_LOGICAL.get(layer_idx, -1)
    for layer_idx in range(93)
)
KIMI_K3_MLA_PROFILE = HostKVModelProfile(
    num_layers=len(KIMI_K3_MLA_LOGICAL_LAYERS),
    num_k_heads=1,
    k_head_dim=576,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
    logical_to_physical_layer=KIMI_K3_MLA_LAYER_MAP,
)

# Kimi-K3.1 DSA indexer-K region sharing the 24-layer K3 latent map in page-split FP8.
KIMI_K31_INDEXER_LOGICAL_LAYERS = KIMI_K3_MLA_LOGICAL_LAYERS
KIMI_K31_INDEXER_LAYER_MAP = KIMI_K3_MLA_LAYER_MAP
KIMI_K31_INDEXER_PROFILE = HostKVModelProfile(
    num_layers=len(KIMI_K31_INDEXER_LOGICAL_LAYERS),
    num_k_heads=1,
    k_head_dim=128 + PAGE_SPLIT_SCALE_BYTES_PER_TOKEN,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="float8_e4m3fn",
    logical_to_physical_layer=KIMI_K31_INDEXER_LAYER_MAP,
    page_format=PAGE_FORMAT_FP8_PAGE_SPLIT,
)

# Kimi-Linear: MLA latent KV (27 engine layers; 7 MLA layers append).
KIMI_LINEAR_MLA_PROFILE = HostKVModelProfile(
    num_layers=27,
    num_k_heads=1,
    k_head_dim=576,
    num_v_heads=0,
    v_head_dim=0,
    kv_dtype="bfloat16",
)

HY4_FLASH_MLA_PROFILE = HostKVModelProfile(
    num_layers=42, num_k_heads=1, k_head_dim=576, require_exact_model_name=True,
)
HY4_FLASH_FP8_DS_MLA_PROFILE = replace(
    HY4_FLASH_MLA_PROFILE, k_head_dim=FP8_DS_MLA_BYTES_PER_TOKEN, kv_dtype="uint8",
)

DEFAULT_KV_CATALOG_ENTRIES: tuple[HostKVCatalogEntry, ...] = (
    HostKVCatalogEntry(
        primary_name="deepseek_mla",
        primary=DEEPSEEK_MLA_PROFILE,
        aliases=(
            "deepseek-ai/deepseek-r1",
            "deepseek-ai/deepseek-v3",
            "deepseek/deepseek-r1",
            "deepseek/deepseek-v3",
            "deepseek-r1",
            "deepseek-v3",
            "moonshotai/kimi-k2.5",
            "moonshotai/kimi-k2.6",
            "moonshotai/kimi-k25",
            "moonshotai/kimi-k26",
            "kimi-k2.5",
            "kimi-k2.6",
            "kimi-k25",
            "kimi-k26",
            "kimi",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="deepseek_mla",
        primary=DEEPSEEK_MLA_PROFILE,
        aliases=(
            "deepseek-ai/deepseek-v3.2",
            "deepseek/deepseek-v3.2",
            "deepseek-v3.2",
        ),
        aux_name="deepseek_v3_2_indexer",
        aux=DEEPSEEK_V3_2_INDEXER_PROFILE,
    ),
    HostKVCatalogEntry(
        primary_name="deepseek_v41_flash",
        primary=DEEPSEEK_V41_FLASH_PROFILE,
        aliases=("deepseek-ai/deepseek-v4.1-flash-1214", "deepseek-v4.1-flash", "deepseek_v41"),
    ),
    HostKVCatalogEntry(
        primary_name="deepseek_v4_flash",
        primary=DEEPSEEK_V4_FLASH_PROFILE,
        aliases=(
            "deepseek-ai/deepseek-v4-flash",
            "deepseek/deepseek-v4-flash",
            "deepseek-v4-flash",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="deepseek_v4_pro",
        primary=DEEPSEEK_V4_PRO_PROFILE,
        aliases=(
            "deepseek-ai/deepseek-v4-pro",
            "deepseek/deepseek-v4-pro",
            "deepseek-v4-pro",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="gpt_oss_gqa",
        primary=GPT_OSS_GQA_PROFILE,
        aliases=(
            "openai/gpt-oss-120b",
            "gpt-oss-120b",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="minimax_m25_gqa",
        primary=MINIMAX_M25_GQA_PROFILE,
        aliases=(
            "minimaxai/minimax-m2.5",
            "minimax-m2.5",
            "minimax",
        ),
    ),
    # The compressed IndexPool has independent group pages and is owned by
    # the model. The generic aux region allocates one row per raw token.
    HostKVCatalogEntry(
        primary_name="hy4_flash_mla",
        primary=HY4_FLASH_MLA_PROFILE,
        fp8_ds_mla=HY4_FLASH_FP8_DS_MLA_PROFILE,
        aliases=tuple(sorted(FLASH_MODEL_NAMES)),
    ),
    HostKVCatalogEntry(
        primary_name="hy4_mla",
        primary=HY4_MLA_PROFILE,
        aliases=(
            "tencent/hy4",
            "tencent/hy4-fp8",
            "hy4-a49b",
        ),
        aux_name="hy4_indexer",
        aux=HY4_INDEXER_PROFILE,
    ),
    HostKVCatalogEntry(
        primary_name="kimi_linear_mla",
        primary=KIMI_LINEAR_MLA_PROFILE,
        aliases=(
            "moonshotai/kimi-linear-48b-a3b-instruct",
            "moonshotai/kimi-linear",
            "kimi-linear",
            "kimi_linear",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="kimi_k3_mla",
        primary=KIMI_K3_MLA_PROFILE,
        aliases=(
            "moonshotai/kimi-k3",
            "kimi-k3",
            "kimi_k3",
        ),
    ),
    HostKVCatalogEntry(
        primary_name="kimi_k3_mla",
        primary=KIMI_K3_MLA_PROFILE,
        aliases=(
            "moonshotai/kimi-k3.1-pro",
            "kimi-k3.1-pro",
            "kimi_k31",
        ),
        aux_name="kimi_k31_indexer",
        aux=KIMI_K31_INDEXER_PROFILE,
    ),
    *(
        HostKVCatalogEntry(
            primary_name=GLM5_PRIMARY_HOST_KV_PROFILE,
            primary=GLM5_MLA_PROFILE,
            aliases=aliases,
            aux_name=aux_profile_name,
            aux={
                "glm5_indexer": GLM5_INDEXER_PROFILE,
                "glm5_2_indexer": GLM5_2_INDEXER_PROFILE,
            }[aux_profile_name],
        )
        for aux_profile_name, aliases in _glm5_indexer_host_kv_aliases().items()
    ),
)


def build_default_kv_catalog() -> HostKVCatalog:
    """Build and validate the immutable default model KV profile catalog."""
    return build_kv_catalog(DEFAULT_KV_CATALOG_ENTRIES)


DEFAULT_KV_CATALOG: HostKVCatalog = build_default_kv_catalog()


def ensure_default_kv_catalog() -> HostKVCatalog:
    """Install the validated default model KV catalog into the process."""
    return install_kv_catalog(DEFAULT_KV_CATALOG)
