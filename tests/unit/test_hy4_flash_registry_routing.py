"""Hy4 identifiers must select the matching model and tokenizer families."""

import pytest

from batchgen import runtime_preflight
from batchgen.config.model_registry import detect_model_type_from_identifier
from batchgen.config.tokenizer_registry import resolve_tokenizer_type
from batchgen.prefix_reuse.config import require_prefix_cache_model_support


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
    with pytest.raises(ValueError, match="type 'hy_v4_flash'.*unsupported"):
        require_prefix_cache_model_support(identifier)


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
    assert "libucx" in contract.modules
    assert set(runtime_preflight._COMMON_EXTENSIONS) <= set(contract.extensions)


def test_hy4_parent_directory_does_not_override_other_releases():
    assert runtime_preflight._resolve_model_type("/checkpoints/hy4/glm-5.2") == "glm_moe_dsa_5_2"
