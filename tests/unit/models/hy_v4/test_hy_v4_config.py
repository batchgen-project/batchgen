"""HyV4Config resolution gates (e4 evidence, batchgen-hy4-a49b-model-support).

Uses the archived release config.json committed alongside this test so the
suite runs without network or checkpoint access. The md5-vs-served-checkpoint
check happens at e5 against the staged copy; this file guards the RESOLUTION
contract: fail-loud required keys, schedule arrays, exact-name dispatch, and
refuse-by-name stubs.
"""

import copy
import json
import pathlib

import pytest

from batchgen.models.hy.hy_v4 import HyV4Config
from batchgen.get_initializer import get_initializer
from batchgen.get_parallel_strategy_manager import get_parallel_strategy_manager

_HF = json.loads(
    (pathlib.Path(__file__).parent / "hf_config_tencent_hy4.json").read_text())


def _fresh():
    return copy.deepcopy(_HF)


def test_from_hf_resolves_release_config():
    cfg = HyV4Config.from_hf(_fresh())
    cfg.validate()
    assert cfg.model_type == "hy_v4_vl"
    assert cfg.num_hidden_layers == 78
    assert cfg.indexer_types.count("full") == 21
    assert cfg.indexer_types.count("shared") == 57
    assert cfg.indexer_types[0] == "full"
    assert cfg.compressed_kv_dim == cfg.kv_lora_rank + cfg.qk_rope_head_dim
    assert cfg.eos_token_id == [120025]
    assert cfg.hc_mult == 4 and cfg.enable_ihc
    assert cfg.swiglu_limit == 10.0
    assert cfg.mrope_section == [12, 10, 10]
    assert cfg.gated_mla and cfg.gating_type == "elementwise"
    assert cfg.learnable_sink
    assert len(cfg.dfly_config) == 12


def test_missing_required_key_raises():
    hf = _fresh()
    hf["text_config"].pop("indexer_types")
    hf.pop("indexer_types")
    with pytest.raises(ValueError, match="missing required fields"):
        HyV4Config.from_hf(hf)


def test_non_contiguous_dense_prefix_raises():
    hf = _fresh()
    hf["text_config"]["mlp_layer_types"] = ["sparse"] * 78
    with pytest.raises(ValueError, match="contiguous dense prefix"):
        HyV4Config.from_hf(hf)


def test_schedule_length_mismatch_raises():
    hf = _fresh()
    hf["text_config"]["indexer_types"] = ["full", "shared"]
    hf["indexer_types"] = ["full", "shared"]
    cfg = HyV4Config.from_hf(hf)
    with pytest.raises(ValueError, match="indexer_types length"):
        cfg.validate()


def test_foreign_layer_type_refused_by_name():
    hf = _fresh()
    hf["text_config"]["layer_types"] = (
        ["sliding_window"] + hf["text_config"]["layer_types"][1:])
    cfg = HyV4Config.from_hf(hf)
    with pytest.raises(ValueError, match="refused by name"):
        cfg.validate()


def test_dispatch_exact_names_resolve_and_stub_refuses():
    for name in ("tencent/Hy4", "tencent/Hy4-FP8", "hy4-a49b"):
        cls = get_initializer(name)
        with pytest.raises(NotImplementedError, match="Refusing by name"):
            cls(None)
        psm = get_parallel_strategy_manager(name)
        with pytest.raises(NotImplementedError, match="No declared layout"):
            psm()


def test_flash_never_matches_a49b_entry():
    with pytest.raises(ValueError, match="Unsupported model name"):
        get_initializer("tencent/hy4-flash")
    with pytest.raises(ValueError, match="Unsupported model name"):
        get_parallel_strategy_manager("tencent/Hy4-flash-FP8")


def test_weight_map_full_partition():
    from batchgen.models.hy.hy_v4.weight_map import (
        audit, classify, expected_tensor_names)
    cfg = HyV4Config.from_hf(_fresh())
    names = expected_tensor_names(cfg)
    assert len(names) == 2710  # release checkpoint tensor count
    assert audit(names, cfg) == []
    deferred = {n for n in names if classify(n)[1]}
    assert all(n.startswith(("vit.", "model.dfly_layers.")) for n in deferred)
    with pytest.raises(ValueError, match="unknown checkpoint tensor"):
        classify("model.layers.0.self_attn.mystery.weight")


def _tiny_cfg():
    cfg = HyV4Config.from_hf(_fresh())
    cfg.hidden_size = 64
    cfg.q_lora_rank = 32
    cfg.kv_lora_rank = 16
    cfg.qk_nope_head_dim = 12
    cfg.qk_rope_head_dim = 4
    cfg.v_head_dim = 16
    cfg.num_attention_heads = 2
    return cfg


def test_eager_mla_sink_and_gate_semantics():
    import torch
    from batchgen.models.hy.hy_v4.model import HyV4MLA, HyV4RotaryEmbedding

    torch.manual_seed(0)
    cfg = _tiny_cfg()
    m = HyV4MLA(cfg, 0).float()
    m.rotary_emb = HyV4RotaryEmbedding(cfg.qk_rope_head_dim, 1024, base=1e7)
    x = torch.randn(1, 5, cfg.hidden_size)
    mask = torch.triu(torch.full((5, 5), float("-inf")), diagonal=1)

    out_sink0 = m(x, attention_mask=mask)
    assert tuple(out_sink0.shape) == (1, 5, cfg.hidden_size)

    # sink -> -inf removes the sink mass: output must CHANGE vs sink=0
    with torch.no_grad():
        m.learnable_sink_param.fill_(-1e30)
    out_nosink = m(x, attention_mask=mask)
    assert (out_nosink - out_sink0).abs().max().item() > 1e-6

    # gate multiplies BEFORE o_proj: capture o_proj's input under two
    # different gate weights; the attention part cancels in the elementwise
    # ratio, which must equal the ratio of the recomputed gates.
    with torch.no_grad():
        m.learnable_sink_param.fill_(0.0)
    captured = {}

    def grab(_mod, inputs, _out):
        captured["gi"] = inputs[0].detach().clone()

    handle = m.o_proj.register_forward_hook(grab)
    try:
        m(x, attention_mask=mask)
        gi1 = captured["gi"]
        gate1 = torch.sigmoid(m.linear_gate(x)).detach()
        with torch.no_grad():
            m.linear_gate.weight.mul_(-0.5)
        m(x, attention_mask=mask)
        gi2 = captured["gi"]
        gate2 = torch.sigmoid(m.linear_gate(x)).detach()
    finally:
        handle.remove()
    assert torch.allclose(gi2 * gate1, gi1 * gate2, atol=1e-5)


def test_layer_body_refuses_until_ihc_lands():
    from batchgen.models.hy.hy_v4.model import hy4_layer_body
    with pytest.raises(NotImplementedError, match="iHC"):
        hy4_layer_body()
