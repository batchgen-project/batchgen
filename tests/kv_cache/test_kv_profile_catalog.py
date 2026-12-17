"""Tests for the immutable model-declared Host/GPU KV profile catalog (Stage 2 PR 4)."""

from __future__ import annotations

import ast
import importlib.util
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.contracts.kv_profile import (
    PAGE_FORMAT_FP8_PAGE_SPLIT,
    HostKVCatalogEntry,
    HostKVModelProfile,
    build_kv_catalog,
    get_installed_kv_catalog,
    install_kv_catalog,
    override_kv_catalog_for_test,
)
from batchgen.models import kv_profiles

ROOT = Path(__file__).resolve().parents[2]
HOST_KV_CONFIG = ROOT / "batchgen" / "kv_cache" / "host_kv_mananger_config.py"


def _load_host_kv_config(monkeypatch, *, with_page_format: bool = True):
    gpu_config = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
    gpu_config.GPUPagedKVConfig = type("GPUPagedKVConfig", (SimpleNamespace,), {})
    native_loader = types.ModuleType("batchgen.runtime.native_loader")

    class _FakeHostKVPageFormat:
        CONTIGUOUS_AOS = "CONTIGUOUS_AOS"
        PAGE_SPLIT_FP8_SCALE = "PAGE_SPLIT_FP8_SCALE"

    if with_page_format:
        class _FakeHostPagedKVConfig(SimpleNamespace):
            def __init__(self, **kwargs):
                super().__init__(page_format=None, **kwargs)

        native_loader.core_engine = SimpleNamespace(
            HostPagedKVConfig=_FakeHostPagedKVConfig,
            HostKVPageFormat=_FakeHostKVPageFormat,
        )
    else:
        class _LegacyHostPagedKVConfig(SimpleNamespace):
            pass

        native_loader.core_engine = SimpleNamespace(
            HostPagedKVConfig=_LegacyHostPagedKVConfig,
        )

    monkeypatch.setitem(sys.modules, gpu_config.__name__, gpu_config)
    monkeypatch.setitem(sys.modules, native_loader.__name__, native_loader)
    name = f"_kv_catalog_host_kv_config_{with_page_format}"
    spec = importlib.util.spec_from_file_location(name, HOST_KV_CONFIG)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_pure_kv_profile_modules_import_without_torch_or_core_engine() -> None:
    code = (
        "import sys\n"
        "import batchgen.contracts.kv_profile\n"
        "import batchgen.models.kv_profiles\n"
        "assert 'torch' not in sys.modules, 'torch leaked into pure KV profile modules'\n"
        "assert 'batchgen.runtime.native_loader' not in sys.modules, 'native_loader leaked'\n"
        "assert 'batchgen.core_engine' not in sys.modules, 'core_engine leaked'\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout


def test_host_kv_mananger_config_has_zero_model_imports() -> None:
    tree = ast.parse(HOST_KV_CONFIG.read_text(encoding="utf-8"), filename=str(HOST_KV_CONFIG))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("batchgen.models"), alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith("batchgen.models"), node.module


def test_uninitialized_catalog_fails_loud(monkeypatch) -> None:
    hk = _load_host_kv_config(monkeypatch)
    with override_kv_catalog_for_test(None):
        with pytest.raises(RuntimeError, match="has not been initialized"):
            get_installed_kv_catalog()
        with pytest.raises(RuntimeError, match="has not been initialized"):
            hk.build_host_kv_config("openai/gpt-oss-120b", 1024**3)
        with pytest.raises(RuntimeError, match="has not been initialized"):
            hk.is_dsa_model("zai-org/GLM-5.2-FP8")


def test_catalog_rejects_alias_collisions_and_conflicting_profiles() -> None:
    p1 = HostKVModelProfile(num_layers=4, num_k_heads=1, k_head_dim=64)
    p2 = HostKVModelProfile(num_layers=8, num_k_heads=1, k_head_dim=64)

    with pytest.raises(ValueError, match="Duplicate primary KV profile alias"):
        build_kv_catalog(
            (
                HostKVCatalogEntry("a", p1, ("org/model-x",)),
                HostKVCatalogEntry("b", p2, ("ORG/MODEL-X",)),
            )
        )

    with pytest.raises(ValueError, match="Conflicting primary KV profile"):
        build_kv_catalog(
            (
                HostKVCatalogEntry("same_name", p1, ("org/m1",)),
                HostKVCatalogEntry("same_name", p2, ("org/m2",)),
            )
        )

    with pytest.raises(ValueError, match="both aux_name and aux together"):
        HostKVCatalogEntry("a", p1, ("org/m1",), aux_name="aux_a", aux=None)

    exact_primary = HostKVModelProfile(
        num_layers=4, num_k_heads=1, k_head_dim=64, require_exact_model_name=True
    )
    with pytest.raises(ValueError, match="require_exact_model_name"):
        HostKVCatalogEntry("a", exact_primary, ("org/m1",), aux_name="aux_a", aux=p1)


def test_profile_rejects_invalid_layouts_and_layer_maps() -> None:
    with pytest.raises(ValueError, match="Unsupported page_format"):
        HostKVModelProfile(
            num_layers=4, num_k_heads=1, k_head_dim=64, page_format="bogus"
        )

    with pytest.raises(ValueError, match="float8_e4m3fn"):
        HostKVModelProfile(
            num_layers=4,
            num_k_heads=1,
            k_head_dim=132,
            kv_dtype="bfloat16",
            page_format=PAGE_FORMAT_FP8_PAGE_SPLIT,
        )

    with pytest.raises(ValueError, match="densely map"):
        HostKVModelProfile(
            num_layers=2,
            num_k_heads=1,
            k_head_dim=64,
            logical_to_physical_layer=(0, -1, 2),
        )


def test_install_kv_catalog_is_write_once_idempotent() -> None:
    cat_a = kv_profiles.build_default_kv_catalog()
    cat_b = build_kv_catalog(
        (
            HostKVCatalogEntry(
                "tiny",
                HostKVModelProfile(num_layers=2, num_k_heads=1, k_head_dim=64),
                ("org/tiny",),
            ),
        )
    )
    with override_kv_catalog_for_test(None):
        assert install_kv_catalog(cat_a) is cat_a
        assert install_kv_catalog(kv_profiles.build_default_kv_catalog()) is cat_a
        with pytest.raises(RuntimeError, match="already installed"):
            install_kv_catalog(cat_b)


def test_page_split_profile_fails_loud_on_incompatible_native_binding(monkeypatch) -> None:
    hk = _load_host_kv_config(monkeypatch, with_page_format=False)
    with override_kv_catalog_for_test(kv_profiles.DEFAULT_KV_CATALOG):
        with pytest.raises(RuntimeError, match="HostPagedKVConfig.page_format"):
            hk.build_host_kv_config_aux("zai-org/GLM-5.2-FP8", 1024**3)
        cfg = hk.build_host_kv_config("openai/gpt-oss-120b", 1024**3)
        assert cfg.num_layers == 36


def test_exact_only_model_enforces_exact_match_on_both_primary_and_aux() -> None:
    cat = kv_profiles.DEFAULT_KV_CATALOG
    assert cat.resolve_primary("tencent/Hy4") == kv_profiles.HY4_MLA_PROFILE
    assert cat.resolve_aux("tencent/Hy4") == kv_profiles.HY4_INDEXER_PROFILE
    assert cat.is_dsa_model("tencent/Hy4") is True
    assert cat.resolve_aux("/data/tencent/Hy4") is None
    assert cat.is_dsa_model("/data/tencent/Hy4") is False
    with pytest.raises(ValueError, match="Unsupported model"):
        cat.resolve_primary("/data/tencent/Hy4")


@pytest.mark.parametrize("dtype,width,itemsize", [
    ("bf16", 576, 2), ("bfloat16", 576, 2), ("fp8_ds_mla", 656, 1),
])
def test_mla_dtype_controls_primary_host_and_gpu_capacity(monkeypatch, dtype, width, itemsize):
    hk = _load_host_kv_config(monkeypatch)
    bf16 = HostKVModelProfile(num_layers=42, num_k_heads=1, k_head_dim=576)
    packed = replace(bf16, k_head_dim=656, kv_dtype="uint8")
    entry = HostKVCatalogEntry("mla", bf16, ("org/mla",), fp8_ds_mla=packed)
    catalog = build_kv_catalog((entry,))
    page = 42 * 64 * width * itemsize
    with override_kv_catalog_for_test(catalog):
        with pytest.raises(ValueError, match="one page"):
            hk.build_host_kv_config("org/mla", page - 1, kv_dtype=dtype)
        host = hk.build_host_kv_config("org/mla", 2 * page - 1, kv_dtype=dtype)
        gpu = hk.build_gpu_kv_config("org/mla", [63], kv_dtype=dtype)
        fixed = hk.build_gpu_kv_config_fixed_size("org/mla", (2 * page - 1) / 2**30, kv_dtype=dtype)
    assert host.num_pages == gpu.num_pages == fixed.num_pages == 1
    assert host.k_head_dim == gpu.k_head_dim == fixed.k_head_dim == width
    assert host.k_element_size_bytes == gpu.kv_dtype.itemsize == fixed.kv_dtype.itemsize == itemsize


def test_packed_mla_rejects_invalid_geometry_and_missing_format():
    base = HostKVModelProfile(num_layers=42, num_k_heads=1, k_head_dim=576)
    packed = replace(base, k_head_dim=656, kv_dtype="uint8")
    for incompatible in (replace(base, k_head_dim=512), replace(base, kv_dtype="float16")):
        with pytest.raises(ValueError, match="Invalid fp8_ds_mla"):
            HostKVCatalogEntry("mla", incompatible, ("org/mla",), fp8_ds_mla=packed)
    catalog = build_kv_catalog((
        HostKVCatalogEntry("mla", base, ("org/mla",), fp8_ds_mla=packed),
        HostKVCatalogEntry("plain", base, ("org/plain",)),
    ))
    with pytest.raises(ValueError, match="uint8"):
        catalog.resolve_primary("org/mla", kv_dtype="uint8")
    with pytest.raises(ValueError, match="fp8_ds_mla"):
        catalog.resolve_primary("org/plain", kv_dtype="fp8_ds_mla")
