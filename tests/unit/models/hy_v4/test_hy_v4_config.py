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
    from unittest.mock import Mock

    from batchgen.config.config import EngineConfig, ModelConfig
    from batchgen.models.hy.hy_v4.hy_v4_parameter_server import HyV4ParameterServer
    from batchgen.parallel_declaration import (
        replicated_prefill_world_ep_decode_layout, resolve_server_layout,
    )

    rich = HyV4Config.from_hf(_fresh())
    # Dispatch and layout reporting require the constructor dependency, but
    # this test does not enter a phase or acquire weights.
    rich.parameter_server = Mock(spec_set=HyV4ParameterServer)
    engine = EngineConfig()
    engine.Basic_Config.world_size = 1
    engine.Basic_Config.rank = 0
    planned = replicated_prefill_world_ep_decode_layout(1, decode_moe_fully_resident=True)
    engine.Basic_Config.server_layout = planned
    engine.EP_Config.num_local_expert_per_layer = rich.n_routed_experts
    for name in ("tencent/Hy4", "tencent/Hy4-FP8", "hy4-a49b"):
        cls = get_initializer(name)
        with pytest.raises(NotImplementedError, match="Refusing by name"):
            cls(None)
        psm = get_parallel_strategy_manager(name)
        manager = psm(rich, engine, ModelConfig(), None, {}, 0, 0, 1)
        built, _ = resolve_server_layout(manager, 1)
        assert built == planned


def test_flash_never_matches_a49b_entry():
    # hy_v4_flash registered its own exact-name entries (A12B e4); the gate
    # here is cross-line isolation: flash names must resolve to the FLASH
    # package, never fall into this one, and unregistered variants still
    # refuse by name.
    from batchgen.models.hy.hy_v4_flash.hy_v4_flash_initializer import (
        HyV4FlashInitializer,
    )
    assert get_initializer("tencent/hy4-flash") is HyV4FlashInitializer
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
    cfg.compressed_kv_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim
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

    out_sink0, _, _ = m(x, attention_mask=mask)
    assert tuple(out_sink0.shape) == (1, 5, cfg.hidden_size)

    # sink -> -inf removes the sink mass: output must CHANGE vs sink=0
    with torch.no_grad():
        m.learnable_sink_param.fill_(-1e30)
    out_nosink, _, _ = m(x, attention_mask=mask)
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



def test_ihc_layer_body_semantics():
    import torch
    from batchgen.models.hy.hy_v4.model import (
        HyV4HCHead, HyV4HCPre, HyV4RMSNorm, hc_prepare_input, hy4_hc_post,
        hy4_layer_body)

    torch.manual_seed(1)
    cfg = _tiny_cfg()
    hc, d = cfg.hc_mult, cfg.hidden_size

    # prepare_input: 2D broadcast duplicates channels; bad width refused
    x2d = torch.randn(3, d)
    x3d = hc_prepare_input(x2d, hc, d)
    assert tuple(x3d.shape) == (3, hc, d)
    assert torch.equal(x3d[:, 0], x3d[:, 1])
    with pytest.raises(RuntimeError, match="iHC expects last dim"):
        hc_prepare_input(torch.randn(3, d + 1), hc, d)

    # post formula: exact scatter math
    x = torch.randn(3, d)
    residual = torch.randn(3, hc, d)
    gates = torch.rand(3, hc)
    out = hy4_hc_post(x, residual, gates)
    manual = gates.unsqueeze(-1) * x.unsqueeze(-2) + residual
    assert torch.allclose(out, manual, atol=1e-6)

    # pre with zeroed hc_fn: gates collapse to sigmoid(base)+eps, so the
    # reduction is a constant-weighted channel sum — verifiable by hand.
    pre_mod = HyV4HCPre(cfg)
    with torch.no_grad():
        pre_mod.hc_fn.weight.zero_()
        pre_mod.hc_base[:hc] = torch.tensor([0.0, 1.0, -1.0, 0.5][:hc])
    carrier = torch.randn(3, hc, d)
    reduced, post_gates = pre_mod(carrier)
    w = torch.sigmoid(pre_mod.hc_base[:hc]) + pre_mod.hc_eps
    manual = torch.sum(w.view(1, hc, 1) * carrier.float(), dim=1)
    assert torch.allclose(reduced.float(), manual, atol=1e-5)
    assert tuple(post_gates.shape) == (3, hc)
    # post gates bounded by (eps, magnitude + eps)
    assert post_gates.min().item() > 0
    assert post_gates.max().item() <= pre_mod.magnitude + pre_mod.hc_eps

    # layer body: carrier in == [tokens, hc, d] out; identity sub-blocks keep
    # shape and the math stays finite
    body_out = hy4_layer_body(
        hidden_states=x2d,
        hc_attn_pre=HyV4HCPre(cfg),
        hc_mlp_pre=HyV4HCPre(cfg),
        input_layernorm=HyV4RMSNorm(d),
        post_attention_layernorm=HyV4RMSNorm(d),
        attn_fn=lambda h: h,
        mlp_fn=lambda h: h,
        hc_mult=hc,
        hidden_size=d,
    )
    assert tuple(body_out.shape) == (3, hc, d)
    assert torch.isfinite(body_out).all()

    # head merges back to [tokens, d]
    head = HyV4HCHead(cfg)
    merged = head(body_out)
    assert tuple(merged.shape) == (3, d)


def test_moe_gate_and_clamp_semantics():
    import torch
    from batchgen.models.hy.hy_v4.model import (
        HyV4MoE, HyV4MoEGate, clamped_swiglu)

    torch.manual_seed(2)
    cfg = _tiny_cfg()
    cfg.n_routed_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_size = 16
    cfg.n_shared_experts = 1

    # clamp: gate upper-only, up both ways
    g = torch.tensor([-50.0, 0.0, 50.0])
    u = torch.tensor([-50.0, 0.0, 50.0])
    lim = 10.0
    ref = torch.nn.functional.silu(
        torch.tensor([-50.0, 0.0, 10.0])) * torch.tensor([-10.0, 0.0, 10.0])
    assert torch.allclose(clamped_swiglu(g, u, lim), ref)

    gate = HyV4MoEGate(cfg)
    with torch.no_grad():
        gate.weight.normal_()
    x = torch.randn(5, cfg.hidden_size)

    # bias is selection-only: a huge bias on expert 0 forces selection of
    # expert 0, but the returned weights stay raw-sigmoid-based (bounded by
    # scaling since renormalized weights sum to routed_scaling_factor)
    with torch.no_grad():
        gate.e_score_correction_bias.zero_()
        gate.e_score_correction_bias[0] = 1e6
    w, idx = gate(x)
    assert (idx[:, 0] == 0).all()
    sums = w.sum(dim=-1)
    assert torch.allclose(
        sums, torch.full_like(sums, cfg.routed_scaling_factor), atol=1e-4)

    moe = HyV4MoE(cfg)
    with torch.no_grad():
        for p in moe.parameters():
            p.normal_(std=0.02)
    out = moe(torch.randn(2, 3, cfg.hidden_size))
    assert tuple(out.shape) == (2, 3, cfg.hidden_size)
    assert torch.isfinite(out).all()


def test_tiny_end_to_end_forward():
    import torch
    from batchgen.models.hy.hy_v4.model import HyV4ForCausalLM

    torch.manual_seed(3)
    cfg = _tiny_cfg()
    cfg.vocab_size = 97
    cfg.num_hidden_layers = 3
    cfg.intermediate_size = 48
    cfg.n_routed_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_size = 16
    cfg.n_shared_experts = 1
    cfg.indexer_types = ["full", "full", "shared"]
    cfg.layer_types = ["deepseek_sparse_attention"] * 3
    cfg.validate()

    m = HyV4ForCausalLM(cfg).float()
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() > 1:
                p.normal_(std=0.02)
    seq = 6
    ids = torch.randint(0, cfg.vocab_size, (seq,))
    mask = torch.triu(torch.full((seq, seq), float("-inf")), diagonal=1)
    logits = m(ids, attention_mask=mask)
    assert tuple(logits.shape) == (seq, cfg.vocab_size)
    assert logits.dtype == torch.float32  # fp32-output head
    assert torch.isfinite(logits).all()

    # causality: changing a LATER token must not change EARLIER logits
    ids2 = ids.clone()
    ids2[-1] = (ids2[-1] + 1) % cfg.vocab_size
    logits2 = m(ids2, attention_mask=mask)
    assert torch.allclose(logits[:-1], logits2[:-1], atol=1e-5)
    assert not torch.allclose(logits[-1], logits2[-1])

    # iHC-disabled configs are refused by name
    cfg.enable_ihc = False
    m2 = HyV4ForCausalLM(cfg)
    with pytest.raises(NotImplementedError, match="refused by name"):
        m2(ids, attention_mask=mask)


def test_weight_loader_round_trip():
    import torch
    from batchgen.models.hy.hy_v4.model import HyV4ForCausalLM
    from batchgen.models.hy.hy_v4.weight_map import expected_tensor_names
    from batchgen.models.hy.hy_v4.weights import load_eager_state

    torch.manual_seed(4)
    cfg = _tiny_cfg()
    cfg.vocab_size = 97
    cfg.num_hidden_layers = 3
    cfg.intermediate_size = 48
    cfg.n_routed_experts = 8
    cfg.num_experts_per_tok = 2
    cfg.moe_intermediate_size = 16
    cfg.n_shared_experts = 1
    cfg.indexer_types = ["full", "full", "shared"]
    cfg.layer_types = ["deepseek_sparse_attention"] * 3
    cfg.dfly_config = {}

    model = HyV4ForCausalLM(cfg).float()
    params = dict(model.named_parameters())

    # Build a synthetic checkpoint under REAL names from the executable spec
    # (vit comes along; dfly off via empty dfly_config).
    shapes = {
        "model.embed_tokens.weight": (cfg.vocab_size, cfg.hidden_size),
        "model.norm.weight": (cfg.hidden_size,),
        "lm_head.weight": (cfg.vocab_size, cfg.hidden_size),
        "model.hc_head.hc_head_fn": (cfg.hc_mult,
                                     cfg.hc_mult * cfg.hidden_size),
        "model.hc_head.hc_head_base": (cfg.hc_mult,),
        "model.hc_head.hc_head_scale": (1,),
    }
    ckpt = {}
    for name in expected_tensor_names(cfg):
        if name.startswith("vit."):
            ckpt[name] = torch.zeros(1)  # deferred; shape irrelevant
            continue
        if name in shapes:
            ckpt[name] = torch.randn(shapes[name])
            continue
        if ".self_attn.indexer." in name:
            ckpt[name] = torch.zeros(1)  # deferred to the sparse slice
            continue
        # everything else matches a module parameter after renaming
        from batchgen.models.hy.hy_v4.weights import _target_name
        target = _target_name(name)
        assert target in params, f"unmapped synthetic tensor {name}"
        ckpt[name] = torch.randn(params[target].shape)

    loaded, deferred = load_eager_state(model, ckpt)
    assert loaded + len(deferred) == len(ckpt)
    assert all(n.startswith("vit.") or ".indexer." in n for n in deferred)
    # spot-check round trips incl. the renamed carriers and fused experts
    assert torch.allclose(
        params["model.layers.0.hc_attn_layer.hc_fn.weight"].float(),
        ckpt["model.layers.0.hc_attn_layer.hc_pre.hc_fn"].float())
    assert torch.allclose(
        params["model.layers.1.mlp.experts_gate_up"].float(),
        ckpt["model.layers.1.mlp.experts.gate_up_proj"].float())

    # a missing tensor must fail the whole load
    bad = dict(ckpt)
    bad.pop("model.norm.weight")
    fresh = HyV4ForCausalLM(cfg).float()
    with pytest.raises(ValueError, match="never written"):
        load_eager_state(fresh, bad)


def test_indexer_projections_tail_rope():
    import torch
    from batchgen.models.hy.hy_v4.model import (
        HyV4IndexerProjections, HyV4RotaryEmbedding, indexer_scores)

    torch.manual_seed(5)
    cfg = _tiny_cfg()
    cfg.index_n_heads = 3
    cfg.index_head_dim = 8  # rope_dim 4 -> front 4 static, tail 4 rotated
    idx = HyV4IndexerProjections(cfg).float()
    rot = HyV4RotaryEmbedding(cfg.qk_rope_head_dim, 128, base=1e7)
    tokens = 5
    q_latent = torch.randn(tokens, cfg.q_lora_rank)
    hidden = torch.randn(tokens, cfg.hidden_size)
    cos, sin = rot(torch.arange(tokens))

    q, k, w = idx(q_latent, hidden, cos, sin)
    assert tuple(q.shape) == (tokens, 3, 8)
    assert tuple(k.shape) == (tokens, 8)
    assert tuple(w.shape) == (tokens, 3)

    # TAIL-dim rope: position change must alter ONLY the tail dims
    cos2, sin2 = rot(torch.arange(tokens) + 7)
    q2, k2, _ = idx(q_latent, hidden, cos2, sin2)
    front = cfg.index_head_dim - cfg.qk_rope_head_dim
    assert torch.allclose(k[:, :front], k2[:, :front])
    assert not torch.allclose(k[:, front:], k2[:, front:])
    assert torch.allclose(q[..., :front], q2[..., :front])

    # k_norm has a bias parameter (HY4 fact; GLM-5's норм is bias-free)
    assert idx.k_norm.bias is not None

    with pytest.raises(NotImplementedError, match="refusing by name|Refusing by name"):
        indexer_scores()


def test_e9_layout_declaration_readable():
    """K5: HY4 declares its implemented layouts; the planner's reader must
    accept the table and construction must refuse an undeclared layout by name."""
    from batchgen.config.config import EngineConfig, ModelConfig
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager,
    )
    from batchgen.parallel_declaration import (
        PHASE_DECODE,
        PHASE_PREFILL,
        RESIDENCY_RESIDENT,
        UnsupportedLayoutError,
        read_supported_layouts,
        replicated_prefill_world_ep_decode_layout,
    )
    table = read_supported_layouts(HyV4ParallelStrategyManager)
    assert table is not None
    assert PHASE_PREFILL in table and PHASE_DECODE in table
    assert len(table[PHASE_PREFILL]) >= 1 and len(table[PHASE_DECODE]) >= 1
    assert HyV4ParallelStrategyManager.FIRST_K_DENSE == 1  # not GLM-5's 3
    assert HyV4ParallelStrategyManager.NUM_TOTAL_EXPERTS == 256
    engine = EngineConfig()
    engine.Basic_Config.server_layout = replicated_prefill_world_ep_decode_layout(
        1, decode_moe_fully_resident=True, prefill_moe_residency=RESIDENCY_RESIDENT,
    )
    with pytest.raises(UnsupportedLayoutError, match="layout prefill .*moe=dp:resident.*HyV4ParallelStrategyManager"):
        HyV4ParallelStrategyManager(HyV4Config(), engine, ModelConfig(), None, {}, 0, 0, 1)
