"""CPU checks for per-rank streamed module counts and byte-limited rings."""

import logging

import pytest

from batchgen.config.config import EngineConfig
from batchgen.models.deepseek.deepseekv3.planner import DeepSeekV3Planner
from batchgen.models.glm.glm5.planner import GLM5Planner
from batchgen.models.minimax.minimax_m25.planner import MiniMaxM25Planner
from batchgen.models.moonshotai.kimi_k25.planner import KimiK25Planner
from batchgen.models.openai.gpt_oss_120b.planner import GptOssPlanner
from batchgen.planner.base_planner import BasePlanner, fit_prefill_ring_to_hbm


class ExamplePlanner(BasePlanner):
    NUM_EXPERTS = 13

    def _adjust_config_for_model(self):
        pass

    def get_module_shapes(self):
        return {}


@pytest.mark.parametrize("cls, experts, shared", [
    (ExamplePlanner, 13, 2),
    (DeepSeekV3Planner, 256, 2),
    (GLM5Planner, 256, 2),
    (KimiK25Planner, 384, 2),
    (GptOssPlanner, 128, 0),
])
def test_replicated_streamed_layers(cls, experts, shared):
    planner = cls()
    planner.config = EngineConfig()
    planner.config.EP_Config.enable_offloading = True
    planner._plan_prefill_rings()
    assert planner.config.GPU_Buffer_Config.num_prefill_module_buffer == {
        "attn": 2, "routed_expert": 2 * experts, "shared_expert": shared,
    }


def test_minimax_has_no_shared_experts():
    config = EngineConfig()
    config.Basic_Config.set_max_prompt_length(8192)
    config.Basic_Config.world_size = 8
    config.Basic_Config.attn_mode = 1
    MiniMaxM25Planner().generate_config(config, "minimax_m2")
    assert config.GPU_Buffer_Config.num_prefill_module_buffer == {
        "attn": 2, "routed_expert": 512,
    }


@pytest.mark.parametrize("available, dense, routed", [
    (2440, 2, 224), (2439, 2, 223), (1219, 1, 111), (110, 1, 1),
])
def test_only_a_byte_deficit_shrinks_the_ring(caplog, available, dense, routed):
    with caplog.at_level(logging.WARNING):
        ring = fit_prefill_ring_to_hbm(
            model="test", streamed_per_layer={"attn": 1, "routed_expert": 112},
            slot_bytes={"attn": 100, "routed_expert": 10},
            available_bytes=available,
        )
    assert ring == {"attn": dense, "routed_expert": routed}
    if available < 2440:
        assert [r.levelno for r in caplog.records] == [logging.WARNING]
        assert "2440 B" in caplog.text and f"{available} B" in caplog.text
    else:
        assert not caplog.records


def test_refuse_unusable_ring():
    with pytest.raises(RuntimeError, match="one slot"):
        fit_prefill_ring_to_hbm(
            model="test", streamed_per_layer={"routed_expert": 112},
            slot_bytes={"routed_expert": 10}, available_bytes=9,
        )
