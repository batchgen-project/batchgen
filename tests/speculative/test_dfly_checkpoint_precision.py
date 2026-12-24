"""CPU numerical and FakeTensor shape contracts for released DFly weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.speculative.algorithms.mtp import (
    DflyTargetKV, HyV4DflyAlgorithm, HyV4DflyConfig, HyV4DflyHead,
)
from batchgen.speculative.serving import native_config, resolve_serving_spec_settings

FIXTURES = Path(__file__).resolve().parents[1] / "unit/models/hy_v4"


@pytest.fixture(autouse=True)
def forbid_cuda(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("DFly precision tests must not initialize CUDA")
    monkeypatch.setattr(torch.cuda, "_lazy_init", unexpected)


def _engine(cfg, state):
    embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size).bfloat16()
    projection = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False).bfloat16()
    return SimpleNamespace(
        model_name="hy4-a49b", has_linear_attention_state=False,
        dtype=torch.bfloat16, device="cpu", target_embed_tokens=embed,
        target_lm_head=projection, target_kv_provider=lambda *a, **kw: None,
        dfly_state_dict=state,
    )


def _contexts(cfg, width):
    return [DflyTargetKV(
        torch.randn(1, 2, cfg.kv_lora_rank, dtype=torch.bfloat16),
        torch.randn(1, 2, cfg.qk_rope_head_dim, dtype=torch.bfloat16),
        torch.ones(1, width, 2, dtype=torch.bool),
    ) for _ in range(cfg.dfly_num_hidden_layers)]


@pytest.mark.parametrize("sink_dtype", [torch.bfloat16, torch.float32])
def test_real_82_key_shapes_load_and_forward_without_allocating_payloads(sink_dtype, monkeypatch):
    target = HyV4Config.from_hf(json.loads((FIXTURES / "hf_config_tencent_hy4.json").read_text()))
    settings = resolve_serving_spec_settings(
        model_name="tencent/Hy4", algorithm="dfly", draft_path=None, num_tokens=6,
    )
    cfg = native_config(settings, target)
    shapes = json.loads((FIXTURES / "dfly_tensor_shapes.json").read_text())
    # Fake CPU tensors exercise all module shape/dtype propagation and strict
    # checkpoint loading, with neither GPU work nor multi-GB CPU allocations.
    with FakeTensorMode() as mode:
        # Module.to swaps fake parameters and requires no weak memo references.
        monkeypatch.setattr(mode.fake_tensor_converter, "set_tensor_memo", lambda t, v: None)
        state = {name: torch.zeros(shape, dtype=sink_dtype if name.endswith(".learnable_sink_param")
                                   else torch.bfloat16) for name, shape in shapes.items()}
        algorithm = HyV4DflyAlgorithm(cfg=cfg)
        algorithm.load(_engine(cfg, state))
        actual = {"model.dfly_layers." + name.removeprefix("layers."): param
                  for name, param in algorithm.head.named_parameters()}
        assert len(actual) == 82 and actual.keys() == shapes.keys()
        for name, parameter in actual.items():
            assert list(parameter.shape) == shapes[name]
            assert parameter.dtype == state[name].dtype
        width = 7
        embeddings = torch.randn(1, width, cfg.hidden_size, dtype=torch.bfloat16)
        hidden = algorithm.head(embeddings, embeddings[:, :1], torch.arange(width)[None],
                                _contexts(cfg, width))
        corrected = algorithm.head.hidden_correction(hidden, embeddings)
        confidence = algorithm.head.confidence_head.proj(corrected)
        assert corrected.shape == (1, width, 6144) and corrected.dtype == torch.bfloat16
        assert confidence.shape == (1, width, 1)


@pytest.mark.parametrize("sink_dtype", [torch.bfloat16, torch.float32])
def test_bf16_head_keeps_checkpoint_sink_dtype_and_uses_fp32_softmax(monkeypatch, sink_dtype):
    torch.manual_seed(19)
    cfg = HyV4DflyConfig(
        hidden_size=16, intermediate_size=24, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8, vocab_size=23, q_lora_rank=8, kv_lora_rank=8,
        qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4,
        hidden_correction_intermediate_size=16, dfly_block_size=7,
    )
    source = HyV4DflyHead(cfg).bfloat16()
    for layer in source.layers:
        layer.self_attn.learnable_sink_param.data = torch.tensor([-0.9731, 1.1321], dtype=sink_dtype)
    state = {"model.dfly_layers." + name.removeprefix("layers."): value
             for name, value in source.state_dict().items()}
    assert len(state) == 82
    algorithm = HyV4DflyAlgorithm(cfg=cfg)
    algorithm.load(_engine(cfg, state))
    for name, parameter in algorithm.head.named_parameters():
        checkpoint_name = "model.dfly_layers." + name.removeprefix("layers.")
        torch.testing.assert_close(parameter, state[checkpoint_name], rtol=0, atol=0)

    softmax = torch.softmax
    calls = []

    def checked_softmax(scores, dim):
        assert scores.dtype == torch.float32 and dim == -1
        layer = algorithm.head.layers[len(calls)].self_attn
        expected_sink = layer.learnable_sink_param.float()[None, :, None].expand_as(scores[..., -1])
        torch.testing.assert_close(scores[..., -1], expected_sink, rtol=0, atol=0)
        result = softmax(scores, dim=dim)
        unnormalized = (scores - scores.amax(dim=-1, keepdim=True)).exp()
        reference = unnormalized / unnormalized.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(result, reference, rtol=2e-5, atol=2e-6)
        calls.append(layer.learnable_sink_param.dtype)
        return result

    monkeypatch.setattr(torch, "softmax", checked_softmax)
    embeddings = torch.randn(1, 7, cfg.hidden_size, dtype=torch.bfloat16)
    with torch.no_grad():
        hidden = algorithm.head(embeddings, embeddings[:, :1], torch.arange(7)[None], _contexts(cfg, 7))
        corrected = algorithm.head.hidden_correction(hidden, embeddings)
        confidence = algorithm.head.confidence_head.proj(corrected)
    assert calls == [sink_dtype] * 5
    assert corrected.shape == (1, 7, 16) and corrected.dtype == torch.bfloat16
    assert torch.isfinite(corrected).all() and torch.isfinite(confidence).all()
