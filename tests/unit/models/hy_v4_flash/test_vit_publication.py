"""HY4 Flash vision inventory and phase-local residency."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from batchgen.config.config import EngineConfig
from batchgen.contracts.phase_lifecycle import ExitMode, PhaseEnterContext, PhaseKey
from batchgen.models.hy.hy_v4_flash.Parallel_Strategy_Manager import HyV4FlashParallelStrategyManager
from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig, validate_serving_config
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import plan_layout, resident_gpu_weight_bytes
from batchgen.models.hy.hy_v4_flash.hy_v4_flash_publication import text_schema, vision_schema
from batchgen.models.hy.hy_v4_flash.vision import HyV4FlashVisionConfig
from batchgen.models.hy.hy_v4_flash.weight_map import GROUP_VIT, classify, expected_tensor_names, refuse_deferred_key

from .test_eager import release as _release, tiny as _tiny
from .test_vision_and_processor import HF

release = _release
tiny = _tiny


def test_vision_config(release):
    assert release.vision_config == HyV4FlashVisionConfig()
    params = dict(release.rope_parameters)
    params["sliding_attention"] = dict(params["sliding_attention"], mrope_section=[10, 12, 10])
    with pytest.raises(ValueError, match="interleaved MRoPE"):
        validate_serving_config(replace(release, rope_parameters=params))
    assert HyV4FlashConfig.from_hf({k: v for k, v in HF.items() if k != "vision_config"}).vision_config is None
    with pytest.raises(ValueError, match="num_hidden_layers"):
        HyV4FlashConfig.from_hf(HF | {"vision_config": HF["vision_config"] | {"num_hidden_layers": 26}})


@pytest.mark.parametrize("quant", ["bf16", "fp8"])
def test_vision_inventory(release, quant):
    config = replace(release, quantization=quant)
    schema = vision_schema(config)
    assert len(schema) == 441
    assert sum(entry.byte_size for entry in schema.values()) == 933_258_720
    assert schema.keys() == {k for k in expected_tensor_names(config, quantization=quant) if k.startswith("vit.")}
    for key, entry in schema.items():
        assert classify(key) == (GROUP_VIT, False)
        refuse_deferred_key(key)
        assert entry.dtype == "bfloat16"
    assert sum(entry.byte_size for entry in schema.values()) == 933_258_720
    assert resident_gpu_weight_bytes(schema, 8, 8) == 933_258_720


@pytest.mark.parametrize("quant", ["bf16", "fp8"])
def test_vision_phase_switch(tiny, quant):
    vision = SimpleNamespace(**(vars(HyV4FlashVisionConfig()) | dict(
        hidden_size=16, intermediate_size=24, num_attention_heads=2, max_image_size=32, out_hidden_size=16)))
    cfg = replace(tiny, quantization=quant, vision_config=vision, engram=dict(tiny.engram, layer_ids=[]),
                  swa_num_attention_heads=4, v_head_dim=128, swa_v_head_dim=128,
                  qk_nope_head_dim=192, swa_qk_nope_head_dim=192)
    tensors = {}
    for key, entry in (text_schema(cfg) | vision_schema(cfg)).items():
        parent, _, leaf = key.rpartition(".")
        tensors.setdefault(parent, {})[leaf] = torch.ones(entry.shape, dtype=getattr(torch, entry.dtype))
    cfg.parameter_server = SimpleNamespace(get_weights=tensors.__getitem__)
    engine = EngineConfig()
    engine.Basic_Config.enable_cuda_graphs = False
    engine.Basic_Config.kv_dtype = "bfloat16"
    engine.Basic_Config.server_layout = plan_layout(SimpleNamespace(gpu_arch="hopper", world_size=1))
    pm = HyV4FlashParallelStrategyManager(cfg, engine)
    pm.device = torch.device("cpu")
    ctx = PhaseEnterContext(max_num_seq=4)
    p, d = (PhaseKey(name, "streamed") for name in ("prefill", "decode"))
    prefill = pm.phase_enter(p, ctx)[0].phase
    assert not prefill.vision.use_2d_rope
    assert len(prefill.vision.state_dict()) == 441
    assert all(t.dtype == torch.bfloat16 and t.eq(1).all() for t in prefill.vision.parameters())
    pm.phase_exit(p, ExitMode.SUSPEND)
    decode = pm.phase_enter(d, ctx)[0].phase
    assert prefill.vision is decode.vision is None
    assert prefill.model is decode.model and not hasattr(decode.model, "vit")
    pm.phase_exit(d, ExitMode.SUSPEND)
    assert pm.phase_enter(p, ctx)[0].phase.vision is not None
    pm.phase_exit(p, ExitMode.RETIRE)
    pm.phase_exit(d, ExitMode.RETIRE)
