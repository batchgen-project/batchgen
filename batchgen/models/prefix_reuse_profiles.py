"""Model declarations for host prefix cache reuse.

Responsibility: Declare supported prefill layouts and pool capabilities.
Owns: The default immutable prefix reuse catalog.
Depends on: Prefix reuse contracts, release metadata and checkpoint routing.
Out of scope: Cache allocation and execution.
"""

from batchgen.contracts.prefix_reuse import (
    PrefixReuseCatalog,
    PrefixReuseSupportSpec,
    install_prefix_reuse_catalog,
)
from batchgen.models.glm.glm5.releases import GLM5_RELEASES
from batchgen.models.model_identifiers import detect_model_type_from_identifier


def build_default_prefix_reuse_catalog() -> PrefixReuseCatalog:
    return PrefixReuseCatalog(
        entries=(
            PrefixReuseSupportSpec(
                "deepseek_v41",
                "mla_latent",
                requires_prefill_pool=True,
                supports_resident_ep=False,
                doc_label="DeepSeek-V4.1-Flash",
            ),
            PrefixReuseSupportSpec(
                "gpt_oss",
                "full_kv",
                requires_prefill_pool=False,
                supports_resident_ep=False,
                doc_label="GPT-OSS",
            ),
            *(
                PrefixReuseSupportSpec(
                    release.model_type,
                    "dsa_dual_region",
                    requires_prefill_pool=True,
                    supports_resident_ep=False,
                    doc_label=f"GLM-{release.version}",
                )
                for release in reversed(GLM5_RELEASES)
                if release.geometry.sparse_dsa_prefill
            ),
            PrefixReuseSupportSpec(
                "kimi_k31",
                "dsa_dual_region",
                requires_prefill_pool=True,
                supports_resident_ep=False,
                doc_label="Kimi-K3.1",
            ),
            PrefixReuseSupportSpec(
                "hy_v4_vl",
                "dsa_dual_region",
                requires_prefill_pool=True,
                supports_resident_ep=True,
                doc_label="HY4-A49B",
            ),
            PrefixReuseSupportSpec(
                "kimi_k3",
                "mla_latent",
                requires_prefill_pool=True,
                supports_resident_ep=False,
                doc_label="Kimi-K3",
            ),
            PrefixReuseSupportSpec(
                "kimi_linear",
                "mla_latent",
                requires_prefill_pool=True,
                supports_resident_ep=False,
                doc_label="Kimi-Linear",
            ),
            PrefixReuseSupportSpec(
                "hy_v4_flash",
                "mla_latent",
                requires_prefill_pool=True,
                supports_resident_ep=True,
                doc_label="HY4-Flash",
            ),
        ),
        resolve_type=detect_model_type_from_identifier,
    )


DEFAULT_PREFIX_REUSE_CATALOG = build_default_prefix_reuse_catalog()


def install_default_prefix_reuse_catalog() -> PrefixReuseCatalog:
    return install_prefix_reuse_catalog(DEFAULT_PREFIX_REUSE_CATALOG)
