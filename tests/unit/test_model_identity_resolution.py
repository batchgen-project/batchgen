"""A --model value resolves to the registered model it names, or fails loud.

Host-KV profiles were looked up by exact lowercase name, so a local
checkpoint directory (``/data/zai-org/GLM-5.3-FP8``) or a base/dated variant
(``moonshotai/Kimi-Linear-48B-A3B``) was refused as "Unsupported model", and
the server caught that refusal, logged a WARNING and started without a host
KV cache (and, for a DSA model, without its indexer region).
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from batchgen.config import model_identity
from batchgen.models import kv_profiles

ROOT = Path(__file__).resolve().parents[2]
HOST_KV_CONFIG = ROOT / "batchgen" / "kv_cache" / "host_kv_mananger_config.py"
WORKER_MANAGER = ROOT / "batchgen" / "server" / "worker_manager.py"
GIB = 1024 ** 3


@pytest.fixture
def hk(monkeypatch):
    kv_profiles.ensure_default_kv_catalog()
    gpu_config = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
    gpu_config.GPUPagedKVConfig = type("GPUPagedKVConfig", (SimpleNamespace,), {})
    native_loader = types.ModuleType("batchgen.runtime.native_loader")

    class _FakeHostKVPageFormat:
        CONTIGUOUS_AOS = "CONTIGUOUS_AOS"
        PAGE_SPLIT_FP8_SCALE = "PAGE_SPLIT_FP8_SCALE"

    class _FakeHostPagedKVConfig(SimpleNamespace):
        def __init__(self, **kwargs):
            super().__init__(page_format=None, **kwargs)

    native_loader.core_engine = SimpleNamespace(
        HostPagedKVConfig=_FakeHostPagedKVConfig,
        HostKVPageFormat=_FakeHostKVPageFormat,
    )
    monkeypatch.setitem(sys.modules, gpu_config.__name__, gpu_config)
    monkeypatch.setitem(sys.modules, native_loader.__name__, native_loader)
    name = "_identity_host_kv_config_for_test"
    spec = importlib.util.spec_from_file_location(name, HOST_KV_CONFIG)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "model, primary, indexer",
    [
        # Local checkpoint directories named after the release.
        ("/data/zai-org/GLM-5.3-FP8", "GLM5_MLA_PROFILE", "GLM5_2_INDEXER_PROFILE"),
        ("/staged/models/GLM-5.3-FP8/", "GLM5_MLA_PROFILE", "GLM5_2_INDEXER_PROFILE"),
        ("/shared/models/Kimi-K3.1-Pro", "KIMI_K3_MLA_PROFILE", "KIMI_K31_INDEXER_PROFILE"),
        ("/shared/models/Kimi-K3", "KIMI_K3_MLA_PROFILE", None),
        # Base, instruct and dated variants of a registered id.
        ("moonshotai/Kimi-Linear-48B-A3B", "KIMI_LINEAR_MLA_PROFILE", None),
        ("moonshotai/Kimi-Linear-48B-A3B-Base", "KIMI_LINEAR_MLA_PROFILE", None),
        ("moonshotai/Kimi-Linear-48B-A3B-Instruct", "KIMI_LINEAR_MLA_PROFILE", None),
        ("deepseek-ai/DeepSeek-V3-0324", "DEEPSEEK_MLA_PROFILE", None),
        # Registered ids keep resolving exactly as before.
        ("zai-org/GLM-5.2-FP8", "GLM5_MLA_PROFILE", "GLM5_2_INDEXER_PROFILE"),
        ("zai-org/GLM-5.1", "GLM5_MLA_PROFILE", "GLM5_INDEXER_PROFILE"),
        ("openai/gpt-oss-120b", "GPT_OSS_GQA_PROFILE", None),
        ("tencent/hy4-fp8", "HY4_MLA_PROFILE", "HY4_INDEXER_PROFILE"),
    ],
)
def test_a_model_value_resolves_to_the_registered_profiles(hk, model, primary, indexer):
    assert hk._resolve_profile(model) is getattr(kv_profiles, primary)
    expected = None if indexer is None else getattr(kv_profiles, indexer)
    assert hk._resolve_indexer_profile(model) is expected
    assert hk.is_dsa_model(model) is (indexer is not None)


@pytest.mark.parametrize("model", ["tencent/hy4-flash", "tencent/hy4-flash-fp8"])
def test_hy4_flash_uses_its_own_mla_profile_without_generic_aux(hk, model):
    profile = hk._resolve_profile(model)
    assert profile.num_layers == 42
    assert profile.k_head_dim == 576
    assert hk._resolve_indexer_profile(model) is None


@pytest.mark.parametrize("model", ["tencent/Hy4", "hy4-a49b"])
def test_hy4_builds_a_bf16_mla_host_profile(hk, model):
    page_bytes = 64 * (512 + 64) * 2
    config = hk.build_host_kv_config(model, 78 * page_bytes)

    assert config.num_layers == 78
    assert config.num_pages == 1
    assert config.page_size_tokens == 64
    assert (config.num_k_heads, config.k_head_dim, config.k_element_size_bytes) == (1, 576, 2)
    assert (config.num_v_heads, config.v_head_dim, config.v_element_size_bytes) == (0, 0, 0)
    assert hk._resolve_profile(model).kv_dtype == "bfloat16"
    with pytest.raises(ValueError, match="too small to allocate even one page per layer"):
        hk.build_host_kv_config(model, 78 * page_bytes - 1)


@pytest.mark.parametrize("model", ["tencent/Hy4", "hy4-a49b"])
def test_hy4_builds_a_page_split_fp8_aux_indexer_profile(hk, model):
    aux_profile = hk._resolve_indexer_profile(model)
    assert aux_profile is kv_profiles.HY4_INDEXER_PROFILE
    assert aux_profile.is_page_split
    assert aux_profile.page_format == hk.PAGE_FORMAT_FP8_PAGE_SPLIT
    assert aux_profile.kv_dtype == "float8_e4m3fn"
    assert aux_profile.num_layers == 21
    assert aux_profile.num_k_heads == 1
    assert aux_profile.num_v_heads == 0
    assert aux_profile.k_head_dim == 128 + hk.PAGE_SPLIT_SCALE_BYTES_PER_TOKEN == 132
    assert aux_profile.k_data_dim() == 128
    assert aux_profile.bytes_per_page() == 64 * 132 == 8448
    assert aux_profile.logical_to_physical_layer[0] == 0
    assert aux_profile.logical_to_physical_layer[1] == 1
    assert aux_profile.logical_to_physical_layer[2] == -1
    assert aux_profile.logical_to_physical_layer[5] == 2
    assert aux_profile.logical_to_physical_layer[77] == 20

    aux_page_bytes = 21 * 64 * 132
    aux_cfg = hk.build_host_kv_config_aux(model, aux_page_bytes)
    assert aux_cfg is not None
    assert aux_cfg.num_pages == 1
    assert aux_cfg.num_layers == 21
    assert aux_cfg.page_size_tokens == 64
    assert (aux_cfg.num_k_heads, aux_cfg.k_head_dim, aux_cfg.k_element_size_bytes) == (1, 132, 1)
    assert (aux_cfg.num_v_heads, aux_cfg.v_head_dim, aux_cfg.v_element_size_bytes) == (0, 0, 0)
    assert aux_cfg.page_format == hk.bg_lib.HostKVPageFormat.PAGE_SPLIT_FP8_SCALE

    gpu_aux_cfg = hk.build_gpu_kv_config_aux(model, [64])
    assert gpu_aux_cfg is not None
    assert gpu_aux_cfg.num_layers == 21
    assert gpu_aux_cfg.k_head_dim == 132
    assert gpu_aux_cfg.kv_dtype == hk._torch_dtype_from_string("float8_e4m3fn")
    assert gpu_aux_cfg.logical_to_physical_layer == aux_profile.logical_to_physical_layer


@pytest.mark.parametrize(
    "model",
    [
        "moonshotai/Kimi-K3.2-Pro",       # unlisted release: never its neighbour
        "/data/models/Kimi-K3.2-Pro",
        "/dockerdata/converted",          # a directory that names no release
        "tencent/hy4-unknown",
        "tencent/hy4-flash-unknown",
        "tencent/hy4-fp8-unknown",
        "tencent/hy4-instruct",
        "other-org/hy4",
        "",
    ],
)
def test_a_value_that_names_no_registered_model_fails_loud(hk, model):
    with pytest.raises(ValueError, match="Unsupported model"):
        hk._resolve_profile(model)


def test_variant_stripping_never_merges_two_registered_models():
    with pytest.raises(ValueError, match="variant suffix cannot be ignored"):
        model_identity.build_index({"org/m-instruct": "a", "org/m": "b"})


def test_weight_envelope_resolves_a_local_directory_named_after_the_release():
    # By file path: batchgen.server's package init imports the GPU stack.
    spec = importlib.util.spec_from_file_location(
        "_identity_process_utils_for_test",
        ROOT / "batchgen" / "server" / "process_utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    get_model_byte_size = module.get_model_byte_size

    assert get_model_byte_size("/data/zai-org/GLM-5.3-FP8") == 760 * GIB
    assert get_model_byte_size("/staged/GLM-5.2") == 1400 * GIB


def test_a_failed_host_kv_allocation_fails_the_start():
    """With --host-kv-cache-size the server must not start without it."""
    tree = ast.parse(WORKER_MANAGER.read_text())
    start = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_start_impl"
    )
    handlers = [
        handler
        for node in ast.walk(start)
        if isinstance(node, ast.Try)
        and "allocate_host_kv_cache" in ast.unparse(node.body[0] if len(node.body) == 1 else node)
        for handler in node.handlers
    ]
    assert handlers, "the host KV allocation is no longer wrapped"
    for handler in handlers:
        assert isinstance(handler.body[-1], ast.Raise), ast.unparse(handler)
        assert "host_kv_manager = None" not in ast.unparse(handler)
