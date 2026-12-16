"""Process binding and lookup guarantees for prefix reuse."""

import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized
from batchgen.contracts.kv_profile import (
    get_installed_kv_catalog,
    override_kv_catalog_for_test,
)
from batchgen.contracts.prefix_reuse import (
    PrefixReuseCatalog,
    PrefixReuseSupportSpec,
    get_installed_prefix_reuse_catalog,
    install_prefix_reuse_catalog,
    is_prefix_reuse_catalog_installed,
    override_prefix_reuse_catalog_for_test,
)
from batchgen.models.prefix_reuse_profiles import (
    build_default_prefix_reuse_catalog,
)
from batchgen.prefix_reuse import config

ROOT = Path(__file__).resolve().parents[2]
SPEC = PrefixReuseSupportSpec(
    "tiny", "full_kv", False, True, "Tiny", ("org/tiny",)
)


def test_contract_and_default_catalog_are_cpu_only():
    subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            """
import sys
import batchgen.contracts.prefix_reuse
assert 'batchgen.models' not in sys.modules
import batchgen.models.prefix_reuse_profiles
assert 'batchgen.config.model_registry' not in sys.modules
assert 'batchgen.runtime.native_loader' not in sys.modules
assert 'torch' not in sys.modules
""",
        ],
        cwd=ROOT,
        check=True,
    )


def test_config_has_no_registry_or_model_import():
    source = (ROOT / "batchgen/prefix_reuse/config.py").read_text()
    assert "model_registry" not in source
    assert "batchgen.models" not in source


def test_binding_is_write_once_and_override_restores_original():
    with override_prefix_reuse_catalog_for_test(None):
        assert not is_prefix_reuse_catalog_installed()
        with pytest.raises(RuntimeError, match="has not been initialized"):
            config.require_prefix_cache_model_support("org/tiny")
        catalog = install_prefix_reuse_catalog(
            build_default_prefix_reuse_catalog()
        )
        assert is_prefix_reuse_catalog_installed()
        assert (
            install_prefix_reuse_catalog(build_default_prefix_reuse_catalog())
            is catalog
        )
        other = PrefixReuseCatalog((SPEC,))
        with pytest.raises(RuntimeError, match="already installed"):
            install_prefix_reuse_catalog(other)
        with override_prefix_reuse_catalog_for_test(other):
            assert (
                config.require_prefix_cache_model_support(
                    "/checkpoints/ORG/Tiny-Chat"
                )
                == "tiny"
            )
            assert config.prefix_reuse_supports_resident_ep("tiny")
            assert not config.prefix_reuse_requires_prefill_pool("tiny")
            with pytest.raises(ValueError, match="supports only Tiny"):
                config.require_prefix_cache_model_support("openai/gpt-oss-120b")
        assert get_installed_prefix_reuse_catalog() is catalog


def test_snapshot_validates_names_and_freezes_records():
    catalog = PrefixReuseCatalog((SPEC,))
    assert catalog.lookup_type("tiny") is SPEC
    assert catalog.lookup_type("unknown") is None
    with pytest.raises(FrozenInstanceError):
        SPEC.doc_label = "changed"
    with pytest.raises(ValueError, match="Duplicate"):
        PrefixReuseCatalog((SPEC, SPEC))
    with pytest.raises(ValueError, match="duplicate"):
        PrefixReuseCatalog((SPEC, replace(SPEC, model_type="other")))
    with pytest.raises(ValueError, match="semantic"):
        replace(SPEC, semantic="other")


def test_composition_installs_both_or_neither():
    with override_kv_catalog_for_test(None):
        with override_prefix_reuse_catalog_for_test(
            PrefixReuseCatalog((SPEC,))
        ):
            with pytest.raises(RuntimeError, match="already installed"):
                ensure_kv_catalog_initialized()
            with pytest.raises(RuntimeError, match="has not been initialized"):
                get_installed_kv_catalog()
        with override_prefix_reuse_catalog_for_test(None):
            kv = ensure_kv_catalog_initialized()
            assert kv is get_installed_kv_catalog()
            assert ensure_kv_catalog_initialized() is kv
            assert (
                get_installed_prefix_reuse_catalog()
                == build_default_prefix_reuse_catalog()
            )


@pytest.mark.parametrize(
    "name, model_type, semantic, pool, resident",
    [
        ("openai/gpt-oss-120b", "gpt_oss", "full_kv", False, False),
        ("GLM-5.2-FP8", "glm_moe_dsa_5_2", "dsa_dual_region", True, False),
        ("GLM-5.3-FP8", "glm_moe_dsa_5_3", "dsa_dual_region", True, False),
        ("Kimi-K3.1-Pro", "kimi_k31", "dsa_dual_region", True, False),
        ("tencent/Hy4", "hy_v4_vl", "dsa_dual_region", True, True),
        ("Kimi-K3", "kimi_k3", "mla_latent", True, False),
        ("Kimi-Linear-48B-A3B", "kimi_linear", "mla_latent", True, False),
        ("tencent/Hy4-Flash", "hy_v4_flash", "mla_latent", True, True),
    ],
)
def test_default_support(name, model_type, semantic, pool, resident):
    catalog = build_default_prefix_reuse_catalog()
    spec = catalog.require_model(name)
    assert spec is catalog.lookup_type(model_type)
    assert spec.semantic == semantic
    assert spec.requires_prefill_pool is pool
    assert spec.supports_resident_ep is resident
