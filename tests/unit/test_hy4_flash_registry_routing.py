"""Hy4 identifiers must select the matching model and tokenizer families."""

from types import SimpleNamespace

import pytest

from batchgen.runtime import runtime_preflight
from batchgen.config.model_registry import detect_model_type_from_identifier
from batchgen.config.tokenizer_registry import resolve_tokenizer_type
from batchgen.prefix_reuse.config import (
    PrefixKVGroupSemantic,
    build_prefix_cache_runtime_config,
    prefix_reuse_requires_prefill_pool,
    prefix_reuse_supports_resident_ep,
    require_prefix_cache_model_support,
)


def setup_module():
    from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized

    ensure_kv_catalog_initialized()


@pytest.mark.parametrize("identifier", [
    "tencent/Hy4-flash",
    "tencent/Hy4-flash-FP8",
    "tencent/Hy4-Flash",
    "tencent/Hy4-Flash-FP8",
    "tencent-Hy4-Flash",
    "tencent-Hy4-flash",
    "hy4-flash",
    "hy4-a12b",
    "hy_v4_flash",
    "/checkpoints/tencent-Hy4-flash-FP8/",
    "/checkpoints/tencent/Hy4-Flash/",
    "/cache/models--tencent--Hy4-flash-FP8/snapshots/abc",
])
def test_flash_routing(identifier):
    assert detect_model_type_from_identifier(identifier) == "hy_v4_flash"
    assert resolve_tokenizer_type(identifier) == "hy_v4_flash"
    assert runtime_preflight._resolve_model_type(identifier) == "hy_v4_flash"
    assert require_prefix_cache_model_support(identifier) == "hy_v4_flash"


@pytest.mark.parametrize("identifier", [
    "tencent/Hy4",
    "tencent/Hy4-FP8",
    "tencent-Hy4",
    "hy4-a49b",
    "/checkpoints/tencent-Hy4-FP8/",
])
def test_a49b_routing(identifier):
    assert detect_model_type_from_identifier(identifier) == "hy_v4_vl"
    assert resolve_tokenizer_type(identifier) == "hy_v4"
    assert runtime_preflight._resolve_model_type(identifier) == "hy_v4_vl"
    assert require_prefix_cache_model_support(identifier) == "hy_v4_vl"


@pytest.mark.parametrize("identifier", [
    "tencent/Hy4-FP8-unknown",
    "tencent/Hy4-flash-FP8-unknown",
    "tencent/Hy4-FP8-GLM-5",
    "other/Hy4-FP8",
    "/checkpoints/tencent-Hy4-FP8-unknown/",
])
@pytest.mark.parametrize("resolve, error", [
    (detect_model_type_from_identifier, ValueError),
    (resolve_tokenizer_type, ValueError),
    (runtime_preflight._resolve_model_type, runtime_preflight.RuntimePreflightError),
    (require_prefix_cache_model_support, ValueError),
])
def test_unknown_hy4_release_is_refused(identifier, resolve, error):
    with pytest.raises(error) as exc:
        resolve(identifier)
    assert identifier in str(exc.value)


def test_flash_hopper_contract():
    contract = runtime_preflight._contract_for_capability("hy_v4_flash", (9, 0))
    assert "batchgen.models.hy.hy_v4_flash.config" in contract.modules
    assert "flash_attn_interface" in contract.modules
    assert "libucx" in contract.modules
    assert contract.require_deepgemm is True
    assert set(runtime_preflight._COMMON_EXTENSIONS) <= set(contract.extensions)
    assert set(runtime_preflight._DSA_PAGE_SPLIT_INDEXER_EXTENSIONS) <= set(contract.extensions)
    assert "batchgen_kernels.common._C_mgn_ops" in contract.extensions


def test_hy4_parent_directory_does_not_override_other_releases():
    assert runtime_preflight._resolve_model_type("/checkpoints/hy4/glm-5.2") == "glm_moe_dsa_5_2"


@pytest.mark.parametrize("identifier", ["tencent/Hy4-flash", "tencent/Hy4-flash-FP8"])
def test_flash_prefix_cache_single_region_resident_ep_config(identifier):
    model_type = require_prefix_cache_model_support(identifier)
    assert model_type == "hy_v4_flash"
    assert prefix_reuse_requires_prefill_pool(model_type) is True
    assert prefix_reuse_supports_resident_ep(model_type) is True
    host_kv = SimpleNamespace(
        num_layers=42,
        page_size_tokens=64,
        num_pages=1024,
        sequence_table_capacity=512,
        num_k_heads=1,
        k_head_dim=576,
        k_element_size_bytes=2,
        num_v_heads=0,
        v_head_dim=0,
        v_element_size_bytes=0,
    )
    cfg = build_prefix_cache_runtime_config(
        model_name=identifier,
        kv_dtype="bfloat16",
        host_kv_config=host_kv,
    )
    assert len(cfg.group_specs) == 1
    assert cfg.group_specs[0].semantic is PrefixKVGroupSemantic.MLA_LATENT
    assert cfg.group_specs[0].raw_page_tokens == 64
    with pytest.raises(ValueError, match="has no aux Host-KV region"):
        build_prefix_cache_runtime_config(
            model_name=identifier,
            kv_dtype="bfloat16",
            host_kv_config=host_kv,
            aux_host_kv_config=host_kv,
        )
