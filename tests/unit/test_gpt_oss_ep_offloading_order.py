from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch


def _make_args(*, enable_ep_with_offloading: bool, ep_offloading_ratio: float) -> SimpleNamespace:
    return SimpleNamespace(
        huggingface_ckpt_name="openai/gpt-oss-120b",
        host_kv_cache_size=64,
        global_host_kv_cache_size_gb=64,
        local_rank=0,
        global_rank=0,
        rank=0,
        world_size=4,
        device="cpu",
        padding_length=128,
        max_decoding_length=1024,
        gpu_arch="hopper",
        shm_name="shm_test",
        tensor_meta_shm_name="meta_test",
        enable_ep_with_offloading=enable_ep_with_offloading,
        ep_offloading_ratio=ep_offloading_ratio,
    )


def test_gpt_oss_initializer_applies_ep_offloading_before_planner_and_layout(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "batchgen.models.openai.gpt_oss_120b.gpt_oss_parameter_server",
        SimpleNamespace(GptOss_Parameter_Server=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen.runtime.native_loader",
        SimpleNamespace(core_engine=SimpleNamespace(batchgen=SimpleNamespace())),
    )
    mod = importlib.import_module("batchgen.models.openai.gpt_oss_120b.gpt_oss_initializer")

    seen: list[tuple[str, bool, float]] = []
    fake_props = SimpleNamespace(total_memory=96 * (1024**3))

    def fake_generate_config(self, engine_config, model_type):
        ep = engine_config.EP_Config
        seen.append(("planner", ep.enable_offloading, ep.offloading_ratio))
        return engine_config

    def fake_server_layout(engine_config, world_size, num_local_experts):
        ep = engine_config.EP_Config
        seen.append(("layout", ep.enable_offloading, ep.offloading_ratio))
        return SimpleNamespace(world_size=world_size, num_local_experts=num_local_experts)

    with (
        patch.object(torch.cuda, "get_device_properties", return_value=fake_props),
        patch.object(mod.GptOssPlanner, "generate_config", fake_generate_config),
        patch.object(mod, "gpt_oss_server_layout", fake_server_layout),
    ):
        init = mod.GptOssInitializer(
            _make_args(enable_ep_with_offloading=True, ep_offloading_ratio=0.25)
        )

    assert seen == [
        ("planner", True, 0.25),
        ("layout", True, 0.25),
    ]
    assert init.engine_config.EP_Config.enable_offloading is True
    assert init.engine_config.EP_Config.offloading_ratio == 0.25
