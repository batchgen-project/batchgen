"""CPU contracts for Kimi-Linear primary MLA latent KV."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from batchgen.config.config import EngineConfig
from batchgen.models.get_initializer import get_initializer, resolve_primary_kv_layout
from batchgen.models.moonshotai.kimi_linear.config import KimiLinearConfig
from batchgen.models.moonshotai.kimi_linear.kv_layout import (
    MLA_KV_FP8_NUM_SCALES,
    MLA_KV_FP8_TILE_SIZE,
    MLA_KV_LORA_RANK,
    MLA_KV_ROPE_HEAD_DIM,
    primary_kv_layout,
    primary_kv_token_bytes,
    resolve_primary_kv_dtype,
)
from batchgen.models.moonshotai.kimi_linear.planner import KimiLinearPlanner


@pytest.fixture
def host_kv_configs(monkeypatch):
    """Run the real layout builders with lightweight stand-ins for native types."""
    from batchgen.worker.engine.composition_root import ensure_kv_catalog_initialized

    ensure_kv_catalog_initialized()
    gpu_module = types.ModuleType("batchgen.kv_cache.gpu_paged_kv_manager")
    gpu_module.GPUPagedKVConfig = types.SimpleNamespace
    gpu_module.GPUPagedKVCacheManager = object
    gpu_module.GPUPagedKVStats = object
    gpu_module.PrefixGPUShareStats = object
    engine_module = types.ModuleType("batchgen.runtime.native_loader")
    engine_module.core_engine = types.SimpleNamespace(
        HostPagedKVConfig=lambda: types.SimpleNamespace(k_dtype="", page_format=None),
        HostKVPageFormat=types.SimpleNamespace(CONTIGUOUS_AOS=0, PAGE_SPLIT_FP8_SCALE=1),
    )
    monkeypatch.setitem(sys.modules, gpu_module.__name__, gpu_module)
    monkeypatch.setitem(sys.modules, engine_module.__name__, engine_module)

    path = (
        Path(__file__).resolve().parents[1]
        / "batchgen" / "kv_cache" / "host_kv_mananger_config.py"
    )
    spec = importlib.util.spec_from_file_location("_test_kimi_host_kv_config", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("sm_major", [9, 10])
def test_dual_host_k3_layout_handoff(host_kv_configs, monkeypatch, sm_major):
    module_name = "batchgen.kv_cache.host_kv_mananger_config"
    monkeypatch.setitem(sys.modules, module_name, host_kv_configs)
    path = Path(host_kv_configs.__file__).with_name("dual_host_kv_coordinator.py")
    spec = importlib.util.spec_from_file_location("_test_kimi_dual_host_kv", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)

    model = "moonshotai/Kimi-K3.1-Pro"
    configs = []
    for dtype in ("bf16", "fp8_e4m3"):
        layout = primary_kv_layout(dtype, is_k3=True, sm_major=sm_major)
        source = host_kv_configs.KVProfileSource(model, layout)
        primary, aux = module.DualHostKVCoordinator.build_host_configs(source, 1 << 30)
        assert primary.num_pages == aux.num_pages
        assert primary.k_head_dim * primary.k_element_size_bytes == layout.bytes_per_token
        configs.append(primary)
    bf16, packed = configs
    assert bf16.k_dtype == "bfloat16"
    assert packed.k_dtype == ("fp8-packed-656" if sm_major == 9 else "float8_e4m3fn")
    assert packed.num_pages > bf16.num_pages


@pytest.mark.parametrize(
    ("model", "is_k3", "physical_layers"),
    [("moonshotai/Kimi-Linear", False, 27), ("moonshotai/Kimi-K3.1-Pro", True, 24)],
)
@pytest.mark.parametrize(
    ("request_dtype", "canonical", "torch_dtype", "format_tag", "token_bytes", "expected_pages", "sm_major"),
    [
        ("bf16", "bfloat16", torch.bfloat16, "bfloat16", 1152, 3, 9),
        ("bf16", "bfloat16", torch.bfloat16, "bfloat16", 1152, 3, 10),
        ("fp8_e4m3", "float8_e4m3fn", torch.uint8, "fp8-packed-656", 656, 7, 9),
        ("fp8_e4m3", "float8_e4m3fn", torch.float8_e4m3fn, "float8_e4m3fn", 576, 7, 10),
    ],
)
def test_primary_kv_page_sizing(
    host_kv_configs, model, is_k3, physical_layers, request_dtype, canonical, torch_dtype,
    format_tag, token_bytes, expected_pages, sm_major, monkeypatch,
):
    from batchgen.models.moonshotai.kimi_linear import kv_layout

    monkeypatch.setattr(kv_layout, "_device_sm_major", lambda device: sm_major)
    layout = primary_kv_layout(resolve_primary_kv_dtype(request_dtype), is_k3=is_k3)
    assert resolve_primary_kv_layout(model, request_dtype) == layout
    profile = host_kv_configs._resolve_profile(model, primary_kv_layout=layout)
    cfg = KimiLinearConfig()
    assert (MLA_KV_LORA_RANK, MLA_KV_ROPE_HEAD_DIM) == (
        cfg.kv_lora_rank, cfg.qk_rope_head_dim,
    )
    assert MLA_KV_FP8_NUM_SCALES * MLA_KV_FP8_TILE_SIZE == MLA_KV_LORA_RANK
    assert primary_kv_token_bytes(canonical, sm_major=sm_major) == token_bytes == (
        profile.k_head_dim * torch_dtype.itemsize
    )
    assert profile.bytes_per_page() == profile.page_size * token_bytes

    all_layer_fp8_page_bytes = (
        physical_layers * profile.page_size * primary_kv_token_bytes("float8_e4m3fn")
    )
    budget = 7 * all_layer_fp8_page_bytes + 19
    host = host_kv_configs.build_host_kv_config(model, budget, primary_kv_layout=layout)
    gpu = host_kv_configs.build_gpu_kv_config_fixed_size(
        model, budget / (1024 ** 3), primary_kv_layout=layout
    )
    assert host.k_dtype == format_tag
    assert gpu.kv_dtype == torch_dtype
    assert host.num_v_heads == gpu.num_v_heads == 0
    assert host.k_head_dim * host.k_element_size_bytes == token_bytes
    assert host.num_layers == gpu.num_layers == physical_layers
    assert host.logical_to_physical_layer == list(gpu.logical_to_physical_layer or ())
    if is_k3:
        assert len(host.logical_to_physical_layer) == 93
        assert host.logical_to_physical_layer[-1] == physical_layers - 1
    assert host.num_pages == gpu.num_pages == expected_pages
    assert gpu.num_pages * profile.num_layers * profile.bytes_per_page() <= budget
    assert (gpu.num_pages + 1) * profile.num_layers * profile.bytes_per_page() > budget

    by_seq = host_kv_configs.build_gpu_kv_config(
        model, [profile.page_size, 1], primary_kv_layout=layout
    )
    assert by_seq.num_pages == 3
    assert by_seq.kv_dtype == torch_dtype
    assert (by_seq.prefill_pool_dtype or by_seq.kv_dtype) == torch.bfloat16


@pytest.mark.parametrize(
    ("requested", "canonical", "expected"),
    [
        (None, "bfloat16", torch.bfloat16),
        ("bf16", "bfloat16", torch.bfloat16),
        ("fp8_e4m3", "float8_e4m3fn", torch.float8_e4m3fn),
        ("float8_e4m3fn", "float8_e4m3fn", torch.float8_e4m3fn),
    ],
)
def test_planner_resolves_primary_kv_before_batch_sizing(requested, canonical, expected):
    class RecordingPlanner(KimiLinearPlanner):
        def _compute_batch_configs(self):
            assert self.config.Basic_Config.kv_dtype == canonical
            assert self.config.Basic_Config.kv_dtype_torch == expected
            layout = self.config.Host_Paged_KV_Config
            assert layout.kv_dtype == canonical
            assert layout.bytes_per_token == primary_kv_token_bytes(canonical)
            super()._compute_batch_configs()

    config = EngineConfig()
    config.Basic_Config.kv_dtype = requested
    config.Basic_Config.set_max_prompt_length(8192)
    config.Basic_Config.max_decoding_length = 128
    config.Basic_Config.world_size = 8
    planned = RecordingPlanner().generate_config(config, KimiLinearConfig.model_type)
    assert planned.Basic_Config.kv_dtype == canonical
    assert planned.Basic_Config.kv_dtype_torch == expected


def test_initializer_refuses_before_model_or_cuda_setup(caplog):
    with pytest.raises(ValueError) as exc:
        get_initializer("moonshotai/Kimi-K3.1-Pro")(types.SimpleNamespace(kv_dtype="float16"))
    assert str(exc.value) == (
        "kimi_linear: kv_dtype 'float16' is not supported for primary MLA "
        "latent KV; supported storage formats: bf16, fp8_e4m3"
    )
    assert not caplog.records


@pytest.mark.skipif(sys.platform != "linux", reason="needs remote Linux (native core_engine)")
@pytest.mark.parametrize("sm_major, token_bytes, format_tag", [
    (9, 656, "fp8-packed-656"), (10, 576, "float8_e4m3fn"),
])
def test_native_host_fingerprint_includes_primary_kv_encoding(sm_major, token_bytes, format_tag):
    from batchgen.kv_cache.host_kv_mananger_config import build_host_kv_config
    from batchgen.runtime.native_loader import core_engine

    config = build_host_kv_config(
        "moonshotai/Kimi-K3.1-Pro",
        1 << 30,
        primary_kv_layout=primary_kv_layout("float8_e4m3fn", is_k3=True, sm_major=sm_major),
    )
    typed_hash = core_engine.host_kv_config_hash(config)
    typed = core_engine.describe_host_kv_page_geometry(config)
    assert config.k_dtype == format_tag
    assert typed["k_data_token_bytes"] == token_bytes
    assert typed["scale_token_bytes"] == 0

    config.k_dtype = ""
    assert core_engine.host_kv_config_hash(config) != typed_hash
    untyped = core_engine.describe_host_kv_page_geometry(config)
    assert untyped["fingerprint"] != typed["fingerprint"]

    bf16 = build_host_kv_config(
        "moonshotai/Kimi-K3.1-Pro", 1 << 30,
        primary_kv_layout=primary_kv_layout("bfloat16", is_k3=True),
    )
    assert bf16.k_dtype == "bfloat16"
    assert core_engine.describe_host_kv_page_geometry(bf16)["fingerprint"] != typed["fingerprint"]

    config.k_dtype = "bfloat16"
    with pytest.raises(ValueError, match="k_dtype does not match k_element_size_bytes"):
        core_engine.describe_host_kv_page_geometry(config)

