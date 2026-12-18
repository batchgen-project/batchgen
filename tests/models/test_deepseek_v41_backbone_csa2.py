"""Independent CPU formulas and transactions for the V4.1 Flash target."""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from batchgen.models.deepseek.deepseekv41_flash import (
    BackboneConfig,
    DeepSeekV41Compressor,
    DeepSeekV41CSA2Attention,
    DeepSeekV41EngramTokenizerMap,
    DeepSeekV41FlashForCausalLM,
    DeepSeekV41Indexer,
    DeepSeekV41MoE,
    DeepSeekV41MultiPoolKVState,
    EngramLayout,
    NgramHashState,
    QuantizedKV,
    VisionConfig,
    build_v41_weight_contract,
    convert_checkpoint,
    dequantize_wo_a,
    hc_post,
    hc_pre,
    hc_split_sinkhorn,
    make_identity_pre_mix,
    normalize_checkpoint_key,
    rotary,
    select_candidate_blocks,
    sparse_attention,
    view_fp4_weight,
)
from batchgen.speculative.algorithms.dspark import (
    DSparkAlgorithm,
    DSparkConfig,
    DSparkDraft,
)

FP8 = torch.float8_e4m3fn
BF16 = torch.bfloat16


@pytest.fixture(scope="module", autouse=True)
def cpu_math():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            yield
    finally:
        torch.set_num_threads(threads)


def small(*, full=False, multimodal=False, **changes):
    """Keep group sizes, HC, RoPE policy and the 128-slot ring unmodified."""
    c = BackboneConfig(
        vocab_size=64,
        hidden_size=changes.get("hidden_size", 32),
        num_attention_heads=2,
        head_dim=32,
        qk_rope_head_dim=8,
        q_lora_rank=32,
        o_groups=2,
        o_lora_rank=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        max_position_embeddings=320,
        index_head_dim=32,
        index_n_heads=2,
        index_topk=4,
        candidate_topk_blocks=2,
        candidate_block_size=4,
        engram_layer_ids=(),
        vision_config=None,
        dspark_markov_rank=16,
        dspark_noise_token_id=63,
        dspark_n_routed_experts=4,
    )
    if not full:
        c = replace(
            c,
            num_hidden_layers=6,
            compress_ratios=(0, 2, 2, 1, 1, 1),
            kv_source_layer_ids=(1, 3),
            index_source_layer_ids=(1, 3, 4),
            candidate_source_layer_id=3,
            dspark_target_layer_ids=(3, 4, 5),
        )
    if multimodal:
        layout = EngramLayout.build((1, 14 if full else 4), 4, 2, 32, 17)
        c = replace(
            c,
            engram_layer_ids=layout.layer_ids,
            engram_num_embeddings=layout.num_embeddings,
            engram_n_heads=2,
            engram_head_dim=32,
            engram_vocab_size=17,
            engram_compressed_vocab_size=64,
            vision_config=VisionConfig(
                2, 16, 2, 24, 32 if full else 2, dim=c.hidden_size
            ),
        )
    return replace(c, **changes)


def token_map():
    return DeepSeekV41EngramTokenizerMap(torch.arange(64), 64, 2)


def test_release_contract():
    c = BackboneConfig()
    assert c.compress_ratios == (0, 0) + (2,) * 18 + (1,) * 20 + (0,) * 3
    assert c.kv_source_layer_ids == (2, 8, 14, 20)
    assert c.index_source_layer_ids == (2, 8, 14, 20, 24, 28, 32, 36)
    assert c.engram_num_embeddings == (384006168, 384016682)
    assert (c.candidate_topk_blocks, c.candidate_block_size, c.index_topk) == (
        2048,
        8,
        512,
    )
    contract = build_v41_weight_contract()
    assert len(contract) == 96085
    assert {s.group for s in contract.values()} == {
        "embed",
        "head",
        "norm",
        "vision",
        "aligner",
        "image_delimiters",
        "engram_L1",
        "engram_L14",
        *(f"layers.{i}" for i in range(40)),
        *(f"mtp.{i}" for i in range(3)),
    }
    assert sum(s.codec == "wo_a_scale" for s in contract.values()) == 43
    for i in range(40):
        p = f"layers.{i}.attn."
        assert (p + "compressor.wkv.weight" in contract) == (
            i in (2, 8, 14, 20)
        )
        assert (p + "compressor.wgate.weight" in contract) == (i in (2, 8, 14))
        assert (p + "indexer.wk.weight" in contract) == (i in (2, 8, 14, 20))
        assert (p + "indexer.wq_b.scale" in contract) == (
            i in c.index_source_layer_ids
        )
    for key in (
        "layers.39.ffn.experts.383.w3.scale",
        "layers.14.engram.q_weight",
        "layers.1.engram.embed.scale",
        "vision.blocks.31.mlp.w1.weight",
        "aligner.w2.bias",
        "image_newline",
        "mtp.0.main_proj.scale",
        "mtp.0.main_norm.weight",
        "mtp.1.ffn.experts.127.w2.weight",
        "mtp.1.hc_ffn_fn",
        "mtp.2.norm.weight",
        "mtp.2.confidence_head.proj.weight",
        "mtp.2.markov_head.embed.weight",
        "mtp.2.markov_head.head.weight",
    ):
        assert key in contract
    assert not any("hc_head" in k for k in contract)
    assert (
        "mtp.0.norm.weight" not in contract
        and "mtp.1.main_proj.weight" not in contract
    )
    for key in (
        "embed.weight",
        "head.weight",
        "layers.0.attn.wq_b.scale",
        "layers.20.attn.indexer.weights_proj.weight",
        "layers.2.attn.attn_sink",
        "mtp.2.markov_head.embed.weight",
        "mtp.2.markov_head.head.weight",
    ):
        assert contract[key].shard_dim == 0
    assert contract["layers.1.attn.wo_b.scale"].shard_dim == 1
    assert contract["layers.1.ffn.shared_experts.w1.weight"].shard_dim is None


def test_config_adapter():
    text = SimpleNamespace(
        **{**vars(small()), "compress_ratios": [0, 2, 2, 1, 1, 1]},
        rope_scaling=dict(
            factor=4,
            original_max_position_embeddings=256,
            beta_fast=8,
            beta_slow=2,
        ),
    )
    vision = dict(
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=24,
        num_hidden_layers=2,
        patch_size=2,
    )
    adapted = BackboneConfig.from_config(
        SimpleNamespace(text_config=text, vision_config=vision)
    )
    assert adapted == small(
        rope_factor=4,
        original_seq_len=256,
        beta_fast=8,
        beta_slow=2,
        vision_config=VisionConfig(2, 16, 2, 24, 2, dim=32),
    )
    assert (
        BackboneConfig.from_config(
            {"dim": 32, "vision_n_layers": 0}
        ).hidden_size
        == 32
    )
    with pytest.raises(ValueError, match="source"):
        replace(adapted, kv_source_layer_ids=(1,))
    with pytest.raises(ValueError, match="ratio"):
        replace(adapted, compress_ratios=(0,) * 5)
    # A text-only object need not carry defaults for any optional tower.
    flat = vars(small()).copy()
    for key in (
        "vision_config",
        "engram_layer_ids",
        "candidate_source_layer_id",
        "dspark_target_layer_ids",
    ):
        del flat[key]
    plain = BackboneConfig.from_config(SimpleNamespace(text_config=flat))
    assert plain.vision_config is None
    assert not plain.engram_layer_ids and not plain.dspark_target_layer_ids
    assert plain.candidate_source_layer_id == -1
    assert not any(
        name.startswith("vision.") for name in build_v41_weight_contract(plain)
    )
    with pytest.raises(ValueError, match="aligner"):
        replace(adapted, hidden_size=64)
    with pytest.raises(ValueError, match="geometry"):
        replace(adapted, index_topk=0)


def test_conversion_and_sharding():
    c = small(multimodal=True, dspark_n_routed_experts=2)
    assert (
        normalize_checkpoint_key("model.vision.blocks.1.mlp.w1.weight")
        == "vision.blocks.1.mlp.w1.weight"
    )
    assert (
        normalize_checkpoint_key(
            "model.layers.1.mlp.gate.e_score_correction_bias_vl"
        )
        == "layers.1.ffn.gate.bias_vl"
    )
    assert normalize_checkpoint_key("model.mtp.1.head.weight") is None
    assert (
        normalize_checkpoint_key("mtp.2.markov_head.head.weight")
        == "mtp.2.markov_head.head.weight"
    )
    w = torch.arange(64 * 64).view(64, 64).remainder(7).to(FP8)
    s = torch.tensor([[125, 126], [127, 128]], dtype=torch.uint8)
    golden = (
        (
            w.float().view(2, 32, 2, 32)
            * torch.tensor([[0.25, 0.5], [1.0, 2.0]])[:, None, :, None]
        )
        .reshape(64, 64)
        .bfloat16()
    )
    assert torch.equal(dequantize_wo_a(w, s), golden)
    packed = torch.tensor([[-1, 1, -128, 64]], dtype=torch.int8)
    assert view_fp4_weight(packed).data_ptr() == packed.data_ptr()
    state = {
        "model.embed.weight": torch.arange(12).view(4, 3),
        "model.layers.1.self_attn.wo_a.weight": w,
        "model.layers.1.self_attn.wo_a.weight_scale_inv": s,
        "model.layers.1.self_attn.wo_b.weight": w,
        "model.layers.1.self_attn.wo_b.weight_scale_inv": s,
        "model.layers.1.mlp.gate.e_score_correction_bias": torch.arange(4),
        "model.layers.1.mlp.gate.e_score_correction_bias_vl": torch.arange(4)
        + 5,
        "model.layers.1.engram.embed.weight": torch.ones(5, 32, dtype=FP8),
        "model.layers.1.engram.embed.weight_scale_inv": torch.full(
            (5, 1), 129, dtype=torch.uint8
        ),
        "model.mtp.2.markov_head.head.weight": torch.arange(8).view(4, 2),
        "model.mtp.1.head.weight": torch.ones(1),
        "mtp.0.embed.weight": torch.ones(1),
        **{
            f"model.layers.1.mlp.experts.{i}.w1.weight": packed
            for i in range(4)
        },
        **{f"mtp.2.mlp.experts.{i}.w2.weight": packed for i in range(2)},
    }
    shards = [
        convert_checkpoint(state, c, rank=i, world_size=2) for i in range(2)
    ]
    for i, d in enumerate(shards):
        assert (
            not {
                "mtp.1.head.weight",
                "mtp.0.embed.weight",
                "layers.1.attn.wo_a.scale",
            }
            & d.keys()
        )
        assert torch.equal(
            d["embed.weight"], state["model.embed.weight"].chunk(2)[i]
        )
        assert torch.equal(d["layers.1.attn.wo_a.weight"], golden.chunk(2)[i])
        assert torch.equal(
            d["layers.1.attn.wo_b.weight"].float(), w.float().chunk(2, 1)[i]
        )
        assert torch.equal(d["layers.1.attn.wo_b.scale"], s.chunk(2, 1)[i])
        assert torch.equal(
            d["layers.1.ffn.gate.bias_vl"], d["layers.1.ffn.gate.bias"] + 5
        )
        assert d["mtp.2.markov_head.head.weight"].shape == (2, 2)
        names = {k for k in d if ".experts." in k}
        assert names == {
            f"layers.1.ffn.experts.{i * 2 + j}.w1.weight" for j in range(2)
        } | {f"mtp.2.ffn.experts.{i}.w2.weight"}
        for name in names:
            assert torch.equal(d[name].view(torch.int8), packed)
    assert not shards[1]["layers.1.engram.embed.weight"][-1].float().any()
    assert shards[1]["layers.1.engram.embed.scale"].flatten().tolist() == [
        129,
        129,
        127,
    ]


@pytest.mark.parametrize(
    "key",
    [
        "model.layers.0.self_attn.unknown",
        "model.layers.3.self_attn.compressor.wgate.weight",
        "layers.4.attn.indexer.wk.weight",
        "vision.blocks.0.ffn.w1.weight",
        "mtp.1.main_proj.weight",
        "mtp.3.head.weight",
        "mtp.01.embed.weight",
        "model.mtp.1.extra.head.weight",
        "mtp.1.markov_head.head.weight",
        "hc_head_base",
        "layers.0.ffn.experts.4.w1.weight",
    ],
)
def test_unmapped_keys_raise(key):
    c = small(multimodal=True)
    with pytest.raises(ValueError, match="unknown"):
        normalize_checkpoint_key(key, c)
    with pytest.raises(ValueError, match="unknown"):
        convert_checkpoint({key: torch.empty(1)}, c)


def test_malformed_checkpoint():
    c = small()
    for state in [
        {"model.embed.weight": torch.empty(1), "embed.weight": torch.empty(1)},
        {"layers.0.attn.wo_a.scale": torch.ones(1, 1)},
        {"layers.0.attn.wo_a.weight": torch.zeros(32, 32, dtype=FP8)},
    ]:
        with pytest.raises(ValueError):
            convert_checkpoint(state, c)
    with pytest.raises(ValueError, match="32x32"):
        dequantize_wo_a(torch.ones(32, 32, dtype=FP8), torch.ones(2, 1))
    with pytest.raises(ValueError, match="missing"):
        DeepSeekV41FlashForCausalLM.from_checkpoint(c, {})
    with pytest.raises(ValueError, match="split"):
        convert_checkpoint({"embed.weight": torch.ones(3, 2)}, c, world_size=2)


def _norm(x, norm):
    z = x.float()
    return (
        z * torch.rsqrt(z.square().mean(-1, True) + 1e-20) * norm.weight.float()
    ).to(x.dtype)


def _fp8(x):
    groups = x.float().unflatten(-1, (-1, 32))
    amax = groups.abs().amax(-1, True).clamp_min(1e-4)
    scale = (amax / 448).log2().ceil().exp2()
    return ((groups / scale).to(FP8).float() * scale).reshape_as(x).bfloat16()


def _fp4(x, size):
    # Exhaustively choose the closest representable magnitude. Even codes
    # precede odd ones so argmin implements ties-to-even.
    levels = torch.tensor([0.0, 1.0, 2.0, 4.0, 0.5, 1.5, 3.0, 6.0])
    g = x.float().unflatten(-1, (-1, size))
    amax = g.abs().amax(-1, True)
    if size == 16:
        scale = (amax / 6).clamp_min(2**-9).to(FP8).float()
    else:
        scale = (amax / 6).clamp_min(2**-126).log2().ceil().exp2()
    idx = (
        (g.abs().unsqueeze(-1) / scale.unsqueeze(-1) - levels).abs().argmin(-1)
    )
    return (torch.copysign(levels[idx], g) * scale).view_as(x).bfloat16()


def _projection(module, x):
    raw = module.weight
    scales = module.scale.view(torch.uint8).float().sub(127).exp2()
    if raw.dtype == FP8:
        w = raw.float()
        scales = scales.repeat_interleave(32, 0)[: len(w)]
    else:
        pairs = raw.view(torch.uint8)
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
        )
        w = torch.stack(
            (lut[(pairs % 16).long()], lut[(pairs // 16).long()]), -1
        ).flatten(1)
    w = w * scales.repeat_interleave(32, 1)
    return F.linear(_fp8(x).float(), w).bfloat16()


def test_cache_formats_and_ties():
    torch.manual_seed(3)
    x = torch.randn(2, 5, 64).bfloat16()
    x[0, 0] = 0
    x[0, 1, :16] = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0] * 2
    )
    x[0, 1, 16:] = -x[0, 1, :16].repeat(3)
    win = QuantizedKV.window(x)
    assert win.data.dtype == FP8 and win.scale.dtype == torch.float8_e8m0fnu
    assert torch.equal(win.dequantize(), _fp8(x))
    for size in (16, 32):
        kv = QuantizedKV.fp4(x, compressed=size == 16)
        assert kv.data.shape == (2, 5, 32) and kv.data.dtype == torch.uint8
        assert kv.scale.shape == (2, 5, 64 // size)
        assert kv.scale.dtype == (FP8 if size == 16 else torch.float8_e8m0fnu)
        assert kv.scale[0, 0, 0].float() == (2**-9 if size == 16 else 2**-126)
        assert kv.data[0, 1, :4].tolist() == [0x20, 0x42, 0x64, 0x76]
        assert torch.equal(kv.dequantize(), _fp4(x, size))
    with pytest.raises(ValueError, match="even"):
        QuantizedKV.fp4(x[..., :-1], compressed=True)


def _expert(e, x, weight):
    gate = _projection(e.w1, x).float().clamp_max(10)
    up = _projection(e.w3, x).float().clamp(-10, 10)
    return _projection(e.w2, (F.silu(gate) * up * weight).bfloat16())


def _moe(module, h, mask):
    scores = (F.softplus(h.float() @ module.gate.weight.float().T)).sqrt()
    bias = module.gate.bias
    if mask is not None:
        bias = torch.where(mask[..., None], module.gate.bias_vl, bias)
    chosen = (scores + bias).topk(module.gate.topk).indices
    scale = torch.zeros_like(scores).scatter(
        -1, chosen, scores.gather(-1, chosen)
    )
    if module.gate.topk > 1:
        scale /= scale.sum(-1, True) + 1e-20
    y = torch.zeros_like(h, dtype=torch.float32)
    for i, e in enumerate(module.experts):
        y += _expert(e, h, scale[..., i : i + 1] * 1.5)
    return (y + _expert(module.shared_experts, h, 1)).bfloat16()


def test_router_uses_unbiased_weights_and_vl_selection():
    torch.manual_seed(61)
    c = small(multimodal=True, hidden_size=64, moe_intermediate_size=64)
    ffn = DeepSeekV41MoE(c)
    gate = ffn.gate
    gate.bias.copy_(torch.tensor([100.0, 50.0, 0.0, -50.0]))
    gate.bias_vl.copy_(gate.bias.flip(0))
    for e in [*ffn.experts, ffn.shared_experts]:
        e.w1.scale.fill_(1.0)
        e.w3.scale.fill_(1.0)
    x = torch.randn(2, 3, 64).bfloat16()
    mask = torch.tensor([[True, False, True], [False, False, True]])
    weights, idx = gate(x, mask)
    assert (
        idx[mask].tolist() == [[3, 2]] * 3
        and idx[~mask].tolist() == [[0, 1]] * 3
    )
    score = F.softplus(x.float() @ gate.weight.T).sqrt().gather(-1, idx)
    torch.testing.assert_close(
        weights, score / (score.sum(-1, True) + 1e-20) * 1.5
    )
    assert torch.equal(ffn(x, mask), _moe(ffn, x, mask))
    assert torch.equal(
        ffn(x.flatten(0, 1), mask.flatten()), ffn(x, mask).flatten(0, 1)
    )
    assert not torch.equal(ffn(x, mask), ffn(x, None))


def _mixes(layer, x, name):
    fn, scale, base = [
        getattr(layer, "hc_" + name + "_" + k) for k in ("fn", "scale", "base")
    ]
    xf = x.flatten(2).float()
    raw = F.linear(xf, fn) * torch.rsqrt(xf.square().mean(-1, True) + 1e-20)
    h = 4
    bias = base + raw * torch.cat(
        (scale[0].expand(h), scale[1].expand(h), scale[2].expand(h * h))
    )
    pre, post, comb = bias.split((4, 4, 16), -1)
    comb = comb.unflatten(-1, (4, 4)).softmax(-1) + 1e-6
    for axis in [-2] + [-1, -2] * 19:
        comb = comb / (comb.sum(axis, True) + 1e-6)
    return pre.sigmoid() + 1e-6, 2 * post.sigmoid(), comb


def test_hc_sinkhorn_normalization_and_direction():
    torch.manual_seed(54)
    layer = DeepSeekV41FlashForCausalLM(small()).layers[0]
    layer.hc_attn_base.normal_()
    layer.hc_attn_scale.copy_(torch.tensor([0.3, -0.8, 2.3]))
    x = torch.randn(2, 1, 4, 32).bfloat16() * 1e-10
    pre = make_identity_pre_mix(x, 4)
    assert pre.dtype == torch.float32 and torch.equal(
        hc_pre(x, pre), x[:, :, 0]
    )
    raw = F.linear(x.flatten(2).float(), layer.hc_attn_fn) * torch.rsqrt(
        x.float().square().mean((2, 3)).unsqueeze(-1) + 1e-20
    )
    got = hc_split_sinkhorn(raw, layer.hc_attn_scale, layer.hc_attn_base)
    ref = _mixes(layer, x, "attn")
    for part, actual, want in zip(got, layer.hc_mixes(x, "attn"), ref):
        assert part.dtype == torch.float32
        torch.testing.assert_close(part, want, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual, want, rtol=1e-5, atol=1e-6)
    x = torch.randn_like(x)
    y = torch.randn(2, 1, 32).bfloat16()
    expected = (
        ref[1].unsqueeze(-1) * y.float().unsqueeze(2)
        + ref[2].transpose(-1, -2) @ x.float()
    )
    assert torch.equal(hc_post(y, x, *got[1:]), expected.bfloat16())


@pytest.mark.parametrize("layer_id", [1, 3])
def test_compressor_chunks_and_partial_tail(layer_id):
    torch.manual_seed(72)
    c = small()
    compressor = DeepSeekV41Compressor(c, layer_id)
    state = DeepSeekV41MultiPoolKVState(c, 2)
    x = torch.randn(2, 13, 32).bfloat16()
    proj = compressor.wkv
    if layer_id == 1:
        assert (
            proj.weight.dtype == compressor.wgate.weight.dtype == torch.float32
        )
        kv = torch.stack([proj(row.float()) for row in x.unbind(1)], 1)
        scores = torch.stack(
            [compressor.wgate(row.float()) for row in x.unbind(1)], 1
        )
        pairs = kv[:, :12].view(2, 6, 2, 32)
        probs = scores[:, :12].view(2, 6, 2, 32).softmax(2)
        ref = _norm((pairs * probs).sum(2).bfloat16(), compressor.norm)
    else:
        assert proj.weight.dtype == BF16 and not hasattr(compressor, "wgate")
        ref = _norm(proj(x), compressor.norm)
    result = []
    for part in x.split((1, 2, 3, 1, 6), 1):
        with state.stage(part, state.position) as chunk:
            out = compressor(part, chunk)
            if out is not None:
                result.append(out)
        if layer_id == 1:
            start = state.position - state.position % 2
            assert torch.equal(
                state.tails[1].kv_state, kv[:, start : state.position]
            )
            assert torch.equal(
                state.tails[1].score_state, scores[:, start : state.position]
            )
    assert torch.equal(torch.cat(result, 1), ref)
    tail = state.tails[1]
    state.snapshot()
    with state.stage(x[:, :6], 13) as chunk:
        compressor(x[:, :6], chunk)
    state.rollback()
    assert state.tails[1] is tail and state.position == 13
    state.snapshot()
    with state.stage(x[:, :6], 13) as chunk:
        compressor(x[:, :6], chunk)
    state.commit(2)
    if layer_id == 1:
        assert torch.equal(state.tails[1].kv_state, kv[:, 1:2])
        assert torch.equal(state.tails[1].score_state, scores[:, 1:2])
    assert state.position == 15


def test_candidate_hierarchy_and_verify_causality():
    # The newest block wins even on a full-block boundary. A block mask
    # alone would allow the next query's key into the previous query.
    scores = torch.tensor(
        [[[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]]]
    ).expand(1, 4, 9)
    lengths = torch.tensor([[0], [4], [5], [9]])
    mask = select_candidate_blocks(scores, lengths, 1, 4)
    assert mask.dtype == torch.bool
    assert torch.equal(
        mask,
        torch.tensor(
            [
                [
                    [0] * 9,
                    [1] * 4 + [0] * 5,
                    [0] * 4 + [1] * 4 + [0],
                    [0] * 8 + [1],
                ]
            ],
            dtype=torch.bool,
        ),
    )

    c = small(candidate_block_size=2, candidate_topk_blocks=2, index_topk=3)
    first = DeepSeekV41Indexer(c, 3)
    second = DeepSeekV41Indexer(c, 4)
    state = DeepSeekV41MultiPoolKVState(c)
    with state.stage(torch.empty(1, 5), 0):
        pass
    with state.stage(torch.empty(1, 3), 5) as chunk:
        score = torch.tensor(
            [[[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]]]
        ).expand(1, 3, 8)
        own = first.select(score, chunk)
        assert own.tolist() == [[[0, 1, 2]] * 3]
        # The second indexer prefers future keys and an excluded old block.
        fresh = torch.tensor(
            [[[1.0, 0.0, 100.0, 200.0, 3.0, 4.0, 5.0, 6.0]]]
        ).expand(1, 3, 8)
        assert second.select(fresh, chunk).tolist() == [
            [[0, 4, 5], [0, 1, 6], [0, 6, 7]]
        ]
        assert not chunk.candidates[0, 1, 7]


def test_indexer_ties_use_the_reference_topk_width():
    # Ties are common after ReLU and FP4 rounding. Extending a row with -inf
    # may change the winner. The first call ranks a full causal matrix, but
    # each row of the second call must match a standalone decode.
    c = small(index_topk=1)
    scores = torch.zeros(2, 13, 13)
    scores[1, :, :7] = torch.tensor([3, 1, 3, 0, 4, 4, 4])
    indexer = DeepSeekV41Indexer(c, 3)
    state = DeepSeekV41MultiPoolKVState(c, 2)
    ids = torch.zeros(2, 13)
    with state.stage(ids, 0) as chunk:
        masked = scores.masked_fill(
            torch.ones(13, 13).triu(1).bool(), -torch.inf
        )
        expected = masked.topk(1, sorted=False).indices
        assert torch.equal(indexer.select(scores, chunk), expected)
    state = DeepSeekV41MultiPoolKVState(c, 2)
    with state.stage(ids[:, :7], 0):
        pass
    with state.stage(ids[:, 7:], 7) as chunk:
        actual = indexer.select(scores[:, 7:], chunk)
        for j in range(6):
            row = scores[:, 7 + j, : 8 + j]
            assert torch.equal(actual[:, j], row.topk(1, sorted=False).indices)


def test_candidate_mask_applies_before_ranking_and_causal_filtering():
    c = small(candidate_block_size=2, candidate_topk_blocks=1, index_topk=4)
    with DeepSeekV41MultiPoolKVState(c).stage(torch.zeros(1, 5), 0) as chunk:
        scores = torch.ones(1, 5, 5)
        DeepSeekV41Indexer(c, 3).select(scores, chunk)
        got = DeepSeekV41Indexer(c, 4).select(scores, chunk)
        # For this deliberately undersized block budget the reference ranks
        # -inf ties too, and only filters future positions after sorting.
        causal = torch.arange(5) <= torch.arange(5)[:, None]
        blocks = torch.arange(5) // 2
        allowed = causal & (blocks == blocks[:, None])
        masked = scores.masked_fill(~allowed, -torch.inf)
        top = masked.topk(4, sorted=False).indices.sort(-1).values
        assert torch.equal(
            got, top.masked_fill(top > torch.arange(5)[:, None], -1)
        )


def _rope(x, positions, c, compressed, inverse=False):
    # Use real-valued channel pairs rather than complex multiplication.
    d = c.qk_rope_head_dim
    theta = c.compress_rope_theta if compressed else c.rope_theta
    frequencies = 1 / (theta ** (torch.arange(d // 2).float() * 2 / d))
    if compressed and c.original_seq_len:

        def cutoff(beta):
            return (
                d
                / 2
                * math.log(c.original_seq_len / (2 * math.pi * beta), theta)
            )

        lo = max(0, math.floor(cutoff(c.beta_fast)))
        hi = min(d - 1, math.ceil(cutoff(c.beta_slow)))
        ramp = ((torch.arange(d // 2) - lo) / max(hi - lo, 0.001)).clamp(0, 1)
        frequencies = (1 - ramp) * frequencies + ramp * (
            frequencies / c.rope_factor
        )
    angles = positions.float()[:, None] * frequencies
    if inverse:
        angles = -angles
    if x.ndim == 4:
        angles = angles[:, None]
    a, b = x[..., -d::2].float(), x[..., 1 - d :: 2].float()
    cos, sin = angles.cos(), angles.sin()
    pair = torch.stack([a * cos - b * sin, a * sin + b * cos], -1).flatten(-2)
    return torch.cat((x[..., :-d], pair.to(x.dtype)), dim=-1)


@pytest.mark.parametrize("compressed", [False, True])
def test_interleaved_rope(compressed):
    torch.manual_seed(68)
    x = torch.randn(2, 4, 2, 32).bfloat16()
    c = small(qk_rope_head_dim=16)
    positions = torch.tensor([0, 71, 65537, 131070])
    for inverse in [False, True]:
        actual = rotary(x, positions, c, compressed=compressed, inverse=inverse)
        assert torch.equal(actual, _rope(x, positions, c, compressed, inverse))


def test_indexer_reads_unrotated_latent_and_group_starts():
    torch.manual_seed(70)
    c = small(index_topk=3)
    indexer = DeepSeekV41Indexer(c, 1)
    state = DeepSeekV41MultiPoolKVState(c)
    x = torch.randn(1, 13, 32).bfloat16()
    qr = torch.randn_like(x)
    latent = torch.randn(1, 6, 32).bfloat16()
    k = _norm(indexer.wk(latent), indexer.k_norm)
    k = _fp4(_rope(k, torch.arange(0, 12, 2), c, True), 32)
    q = _projection(indexer.wq_b, qr).reshape(1, 13, 2, 32)
    q = _fp4(_rope(q, torch.arange(13), c, True), 32)
    weights = F.linear(x, indexer.weights_proj.weight) * (32**-0.5 * 2**-0.5)
    dot = (q @ k[:, None].transpose(-1, -2)).relu()
    scores = (dot * weights.unsqueeze(-1)).sum(2)
    with state.stage(x, 0) as chunk:
        picked = indexer(x, qr, latent, chunk)
        assert torch.equal(chunk.index_keys, k)
    n = torch.arange(1, 14)[:, None] // 2
    scores.masked_fill_(torch.arange(6) >= n, -torch.inf)
    top = scores.topk(3, sorted=False).indices.sort().values
    assert torch.equal(picked, top.masked_fill(top >= n, -1))


def _single_tile(q, kv, sink):
    scores = q.float() @ kv.float().transpose(-1, -2) * q.size(-1) ** -0.5
    high = scores.amax(-1, True)
    unnorm = (scores - high).exp()
    denom = unnorm.sum(-1, True) + (sink[:, None] - high).exp()
    return ((unnorm.bfloat16().float() @ kv.float()) / denom).bfloat16()


def test_attention_sink_online_tiles_and_invalid_positions():
    torch.manual_seed(90)
    q = torch.randn(1, 2, 2, 32).bfloat16()
    kv = torch.randn(1, 73, 32).bfloat16()
    idx = torch.arange(73).repeat(1, 2, 1)
    idx[:, 1, :] = -1
    sink = torch.tensor([-1.0, 2.0])
    result = sparse_attention(q, kv, sink, idx)
    assert not result[:, 1].any()
    assert not sparse_attention(q, kv[:, :0], sink, idx[..., :0]).any()
    # Force a new running maximum in the final tile. Quantize each tile
    # relative to its own running maximum before applying the global factor.
    kv[0, 71] = q[0, 0, 0] * 5
    score = q[0, 0].float() @ kv[0].float().T / math.sqrt(32)
    local = score[:, :64].amax(-1, True)
    high = score.amax(-1, True)
    assert high[0] > local[0]
    left = (score[:, :64] - local).exp()
    right = (score[:, 64:] - high).exp()
    numer = (left.bfloat16().float() @ kv[0, :64].float()) * (
        local - high
    ).exp()
    numer += right.bfloat16().float() @ kv[0, 64:].float()
    denom = (score - high).exp().sum(-1, True) + (sink[:, None] - high).exp()
    got = sparse_attention(q, kv, sink, idx)
    assert torch.equal(got[0, 0], (numer / denom).bfloat16())
    assert not got[:, 1].any()


def test_window_attention_inverse_rope_and_grouped_output():
    torch.manual_seed(46)
    c = small(sliding_window=4)
    a = DeepSeekV41CSA2Attention(c, 0)
    a.attn_sink.copy_(torch.tensor([-1.0, 1.2]))
    x = torch.randn(2, 9, 32).bfloat16()
    state = DeepSeekV41MultiPoolKVState(c, 2)
    with state.stage(x, 0) as chunk:
        out = a(x, chunk)
    pos = torch.arange(9)
    qr = _norm(_projection(a.wq_a, x), a.q_norm)
    q = _rope(_projection(a.wq_b, qr).view(2, 9, 2, 32), pos, c, False)
    kv = _fp8(_rope(_norm(_projection(a.wkv, x), a.kv_norm), pos, c, False))
    assert torch.equal(state.window_kv[0].dequantize(), kv[:, [8, 5, 6, 7]])
    values = torch.stack(
        [
            _single_tile(q[:, j], kv[:, max(0, j - 3) : j + 1], a.attn_sink)
            for j in range(9)
        ],
        1,
    )
    values = _fp8(_rope(values, pos, c, False, True))
    projected = torch.cat(
        [
            F.linear(values[:, :, i], w)
            for i, w in enumerate(a.wo_a.weight.chunk(2))
        ],
        -1,
    )
    assert torch.equal(out, _projection(a.wo_b, projected))


def _image():
    return SimpleNamespace(
        start=1,
        types=torch.tensor([0, 1, 2, 3]),
        patches=torch.randn(9, 3, 2, 2).bfloat16(),
        n_vit_h=3,
        n_vit_w=3,
    )


def _reference_attention(a, x, shared):
    """Dense causal oracle when the index budget admits all compressed keys."""
    c = a.config
    pos = torch.arange(x.size(1))
    ratio = c.compress_ratios[a.layer_id]
    qr = _norm(_projection(a.wq_a, x), a.q_norm)
    q = _rope(_projection(a.wq_b, qr).unflatten(-1, (2, 32)), pos, c, ratio)
    kv = _fp8(_rope(_norm(_projection(a.wkv, x), a.kv_norm), pos, c, ratio))
    if a.layer_id in c.kv_source_layer_ids:
        comp = a.compressor
        if ratio == 1:
            latent = F.linear(x, comp.wkv.weight)
        else:
            end = x.size(1) // 2 * 2
            pairs = x[:, :end].float().unflatten(1, (-1, 2))
            prob = F.linear(pairs, comp.wgate.weight).softmax(2)
            latent = (prob * F.linear(pairs, comp.wkv.weight)).sum(2).bfloat16()
        latent = _norm(latent, comp.norm)
        starts = torch.arange(latent.size(1)) * ratio
        shared = _fp4(_rope(latent, starts, c, True), 16)
    values = []
    for t in range(x.size(1)):
        visible = kv[:, max(0, t + 1 - c.sliding_window) : t + 1]
        if ratio:
            visible = torch.cat((visible, shared[:, : (t + 1) // ratio]), 1)
        values.append(_single_tile(q[:, t], visible, a.attn_sink))
    ctx = _fp8(_rope(torch.stack(values, 1), pos, c, ratio, True))
    groups = [
        F.linear(ctx[:, :, i], w) for i, w in enumerate(a.wo_a.weight.chunk(2))
    ]
    return _projection(a.wo_b, torch.cat(groups, -1)), shared


def _reference_backbone(m, ids, img):
    """Recompute all positions with no cache, including text after an image."""
    x = F.embedding(ids, m.embed.weight)
    mask = hashes = None
    if img:
        mask = torch.zeros_like(ids, dtype=torch.bool)
        mask[:, 1:5] = True
        feature = m.aligner(m.vision(img.patches, 3, 3), 3, 3)[0]
        x[0, 1:5] = torch.stack(
            (m.image_start, feature, m.image_newline, m.image_end)
        )
        hashes = NgramHashState(m.token_map, m.engram_layout, 1, ids.size(1))(
            ids, 0, ~mask
        )
    h = x[:, :, None].repeat(1, 1, 4, 1)
    pre = torch.tensor([1.0, 0.0, 0.0, 0.0]).expand(*ids.shape, 4)
    shared = None
    taps = {}
    for i, layer in enumerate(m.layers):
        if layer.engram is not None:
            memory = layer.engram(h, hashes[:, :, layer.engram_index])
            h = torch.where(mask[:, :, None, None], h, memory)
        if i in m.config.dspark_target_layer_ids:
            taps[i] = h.mean(2)
        for name in ("attn", "ffn"):
            collapsed = (h.float() * pre[..., None]).sum(2).bfloat16()
            pre, post, mix = _mixes(layer, h, name)
            inp = _norm(collapsed, getattr(layer, name + "_norm"))
            if name == "attn":
                output, shared = _reference_attention(layer.attn, inp, shared)
            else:
                output = _moe(layer.ffn, inp, mask)
            h = (
                post[..., None] * output.float().unsqueeze(2)
                + (mix.unsqueeze(-1) * h.float().unsqueeze(3)).sum(2)
            ).bfloat16()
    final = _norm((h.float() * pre[..., None]).sum(2).bfloat16(), m.norm)
    return final.float() @ m.head.weight.float().T, taps


@pytest.mark.parametrize("multimodal", [False, True])
def test_eager_prefill_and_decode_against_dense_oracle(multimodal):
    torch.manual_seed(42)
    c = small(
        multimodal=multimodal,
        index_topk=16,
        candidate_topk_blocks=16,
        sliding_window=5,
    )
    m = DeepSeekV41FlashForCausalLM(
        c, token_map=token_map() if multimodal else None
    )
    ids = torch.randint(0, 64, (1, 12))
    img = _image() if multimodal else None
    kwargs = {}
    if img:
        ids[:, 1:5] = 57
        types = torch.full_like(ids[:, :7], -1)
        types[:, 1:5] = img.types
        kwargs = dict(images=[[img]], token_types=types)
        for layer in m.layers:
            layer.ffn.gate.bias.copy_(torch.tensor([30.0, 20.0, -20.0, -30.0]))
            layer.ffn.gate.bias_vl.copy_(-layer.ffn.gate.bias)
    outputs = [m(ids[:, :7], **kwargs)]
    if img:
        assert m.kv_state.engram_history.tolist() == [
            [-1, *ids[0, 5:7].tolist()]
        ]
        same = m(ids[:, :7], images=[[img]], state=m.new_state())
        assert torch.equal(outputs[0].logits, same.logits)
    for start, end in [(7, 8), (8, 10), (10, 12)]:
        outputs.append(m(ids[:, start:end], start_pos=start))
    expected, taps = _reference_backbone(m, ids, img)
    actual = torch.cat([o.logits for o in outputs], 1)
    assert actual.dtype == torch.float32
    for i, ref in taps.items():
        assert torch.equal(
            torch.cat([o.hidden_taps[i] for o in outputs], 1), ref
        )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    assert torch.equal(actual.argmax(-1), expected.argmax(-1))


def _cache_bytes(state, *, live=True, row=None):
    pos = state.position if row is None else state.positions[row]
    select = slice(None) if row is None else slice(row, row + 1)
    history = state.engram_history[select]
    if live:
        history = history[:, : min(pos, state.config.engram_max_ngram_size - 1)]
    result = {"history": history.clone()}
    for field in ("window_kv", "compressed_kv", "indexer_k"):
        for i, rows in getattr(state, field).items():
            if live and field != "window_kv":
                rows = rows.prefix(pos // state.config.compress_ratios[i])
            for name in ("data", "scale"):
                result[field, i, name] = (
                    getattr(rows, name)[select].view(torch.uint8).clone()
                )
    for i, tail in state.tails.items():
        end = pos % state.config.compress_ratios[i] if live else None
        for name in ("kv_state", "score_state"):
            result[name, i] = (
                getattr(tail, name)[select, :end].view(torch.uint8).clone()
            )
    return result


def _same_bytes(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.equal(a[key], b[key]), key


def test_multirow_verify_before_topk_saturates():
    # The pair-compressed keys grow from 11 to 13 in this verify. Supplying
    # all 13 slots to early queries can perturb the final tile's reduction.
    torch.manual_seed(305)
    c = small(
        full=True,
        hidden_size=64,
        num_attention_heads=4,
        q_lora_rank=96,
        head_dim=128,
        qk_rope_head_dim=64,
        moe_intermediate_size=128,
        index_n_heads=8,
        index_head_dim=128,
        index_topk=15,
    )
    m = DeepSeekV41FlashForCausalLM(c)
    ids = torch.randint(0, 64, (2, 27))
    state, clean = m.new_state(2), m.new_state(2)
    for target in (state, clean):
        m(ids[:, :21], state=target)
    state.snapshot()
    verify = m(ids[:, 21:], 21, state=state)
    for j in range(6):
        out = m(ids[:, 21 + j : 22 + j], 21 + j, state=clean)
        assert torch.equal(verify.logits[:, j : j + 1], out.logits)
    verify.transaction.commit(torch.tensor([6, 6]))
    _same_bytes(_cache_bytes(state), _cache_bytes(clean))


@pytest.mark.parametrize("start", [1, 131])
def test_divergent_dspark_accepts_then_rejoin(start):
    torch.manual_seed(11)
    c = small(multimodal=True)
    m = DeepSeekV41FlashForCausalLM(c, token_map=token_map())
    batch = 3
    ids = torch.randint(0, 64, (batch, start + 6))
    prompt, draft = ids[:, :start], ids[:, start:]
    state, clean = m.new_state(batch), m.new_state(batch)
    for target in (state, clean):
        m(prompt, state=target)
    before = _cache_bytes(state, live=False)
    counts = torch.tensor([0, 2, 3], dtype=torch.int32)
    state.snapshot()
    verified = m(draft, start, state=state)
    with pytest.raises(ValueError, match="prefix"):
        state.commit([1, 2, 7])
    _same_bytes(before, _cache_bytes(state, live=False))
    verified.transaction.commit(counts)
    assert state.position == (start, start + 2, start + 3)
    for j in range(4):
        if j:
            out = m(draft[:, j - 1 : j], start + j - 1, state=clean)
            assert torch.equal(verified.logits[:, j - 1 : j], out.logits)
        for row in (counts == j).nonzero().flatten().tolist():
            _same_bytes(
                _cache_bytes(state, row=row), _cache_bytes(clean, row=row)
            )

    # Resume each prefix at its own absolute position. Roll back all rows
    # once, then let each one catch up to the same three-token prefix.
    rest = torch.stack(
        [draft[i, n : n + 3] for i, n in enumerate(counts.tolist())]
    )
    before = _cache_bytes(state, live=False)
    state.snapshot()
    next_block = m(rest, state.position, state=state)
    state.rollback()
    _same_bytes(before, _cache_bytes(state, live=False))
    state.snapshot()
    again = m(rest, start + counts, state=state)
    assert torch.equal(next_block.logits, again.logits)
    for i in (3, 4, 5):
        assert torch.equal(next_block.hidden_taps[i], again.hidden_taps[i])
    again.transaction.commit(3 - counts)
    assert state.position == clean.position == start + 3
    _same_bytes(_cache_bytes(state), _cache_bytes(clean))
    for target in (state, clean):
        m(draft[:, 3:], start + 3, state=target)
    _same_bytes(_cache_bytes(state), _cache_bytes(clean))


def test_six_token_verify_after_wrap_commits_only_the_accepted_prefix():
    torch.manual_seed(120)
    c = small(full=True, multimodal=True)
    m = DeepSeekV41FlashForCausalLM(c, token_map=token_map())
    start = 253
    prompt = torch.randint(0, 64, (1, start))
    draft = torch.randint(0, 64, (1, 6))
    image = _image()
    base = m.new_state()
    m(prompt, images=[[image]], state=base)
    assert len(base.window_kv) == 40 and set(base.tails) == {2, 8, 14}
    assert set(base.compressed_kv) == set(base.indexer_k) == {2, 8, 14, 20}
    assert all(
        row.data.shape == (1, 128, 32) for row in base.window_kv.values()
    )
    before = _cache_bytes(base, live=False)
    base.snapshot()
    verified = m(draft, start, state=base)
    assert verified.transaction is base and base.position == start
    _same_bytes(before, _cache_bytes(base, live=False))
    with pytest.raises(ValueError, match="prefix"):
        base.commit(7)
    with pytest.raises(RuntimeError, match="unresolved"):
        m(draft, start, state=base)
    base.rollback()
    _same_bytes(before, _cache_bytes(base, live=False))

    clean = m.new_state()
    m(prompt, images=[[image]], state=clean)
    for n in range(1, 7):
        token = m(draft[:, n - 1 : n], start + n - 1, state=clean)
        assert torch.equal(verified.logits[:, n - 1 : n], token.logits)
        for i in (37, 38, 39):
            assert torch.equal(
                verified.hidden_taps[i][:, n - 1 : n], token.hidden_taps[i]
            )
        if n not in (2, 3, 6):
            continue
        branch = m.new_state()
        m(prompt, images=[[image]], state=branch)
        stale = _cache_bytes(branch, live=False)
        branch.snapshot()
        proposal = m(draft, start, state=branch)
        assert torch.equal(proposal.logits, verified.logits)
        branch.commit(n)
        assert branch.position == clean.position == start + n
        _same_bytes(_cache_bytes(branch), _cache_bytes(clean))
        # The unused suffix of the physical pools must retain even its
        # original uninitialised bytes. Advancing a cursor is insufficient.
        after = _cache_bytes(branch, live=False)
        for pool in ("compressed_kv", "indexer_k"):
            for i in c.kv_source_layer_ids:
                end = branch.position // c.compress_ratios[i]
                for attr in ("data", "scale"):
                    key = pool, i, attr
                    assert torch.equal(stale[key][:, end:], after[key][:, end:])
        # Decode a replacement, not the rejected token, using each history.
        other = (draft[:, 0:1] + 7) % 64
        clean.snapshot()
        expected = m(other, clean.position, state=clean)
        clean.rollback()
        actual = m(other, branch.position, state=branch)
        assert torch.equal(actual.logits, expected.logits)


def test_state_validation_and_failed_stage():
    c = small()
    m = DeepSeekV41FlashForCausalLM(c)
    state = m.new_state(max_seq_len=8)
    m(torch.tensor([[1, 2, 3]]), state=state)
    before = _cache_bytes(state, live=False)
    state.snapshot()
    with pytest.raises(RuntimeError, match="unresolved"):
        state.snapshot()
    m(torch.tensor([[4, 5]]), 3, state=state)
    state.commit(0)
    _same_bytes(before, _cache_bytes(state, live=False))
    with pytest.raises(RuntimeError, match="no staged"):
        state.commit(1)
    for ids, p in [
        (torch.ones(1, 0), 3),
        (torch.ones(1, 1), 4),
        (torch.ones(1, 6), 3),
        (torch.ones(2, 1), 3),
    ]:
        with pytest.raises(ValueError, match="interval"):
            m(ids.long(), p, state=state)
    state.snapshot()
    with pytest.raises(IndexError):
        m(torch.tensor([[65]]), 3, state=state)
    assert not state.verifying
    assert state.position == 3
    _same_bytes(before, _cache_bytes(state, live=False))
    m(torch.tensor([[5]]), 3, state=state)
    assert state.position == 4


def _draft_config(c):
    return DSparkConfig(
        hidden_size=c.hidden_size,
        vocab_size=c.vocab_size,
        num_attention_heads=c.num_attention_heads,
        head_dim=c.head_dim,
        q_lora_rank=c.q_lora_rank,
        o_lora_rank=c.o_lora_rank,
        o_groups=c.o_groups,
        qk_rope_head_dim=c.qk_rope_head_dim,
        markov_rank=c.dspark_markov_rank,
        n_routed_experts=c.dspark_n_routed_experts,
        num_experts_per_tok=c.dspark_num_experts_per_tok,
        moe_intermediate_size=c.moe_intermediate_size,
        noise_token_id=c.dspark_noise_token_id,
        target_layer_ids=c.dspark_target_layer_ids,
    )


def _checkpoint(c):
    """Small but complete raw HF export, including the draft and tied aliases."""
    target = DeepSeekV41FlashForCausalLM(c, token_map=token_map())
    tensors = dict(target.state_dict())
    draft = DSparkDraft(_draft_config(c))
    contract = build_v41_weight_contract(c)
    for name, param in draft.state_dict().items():
        if ".hc_" in name:
            param.normal_(0, 0.15)
        scale = name.removesuffix("weight") + "scale"
        if name.endswith("weight") and scale in contract:
            rows, cols = param.shape
            if ".experts." in name:
                param = torch.randint(
                    -128, 128, (rows, cols // 2), dtype=torch.int8
                )
                tensors[scale] = torch.full(
                    (rows, cols // 32), 122, dtype=torch.uint8
                )
            else:
                param = param.to(FP8)
                tensors[scale] = torch.full(
                    ((rows + 31) // 32, cols // 32), 127, dtype=torch.uint8
                )
        tensors[name] = param
    for i in range(3):
        tensors[f"mtp.{i}.ffn.gate.bias_vl"] = torch.zeros(
            c.dspark_n_routed_experts
        )
    for i in range(c.num_hidden_layers):
        name = f"layers.{i}.attn.wo_a"
        w = tensors[name + ".weight"].to(FP8)
        tensors[name + ".weight"] = w
        tensors[name + ".scale"] = torch.full((1, 1), 127, dtype=torch.uint8)
        target.layers[i].attn.wo_a.weight.copy_(w.float())
    assert tensors.keys() == contract.keys()
    raw = {}
    for k, v in tensors.items():
        if ".experts." in k and k.endswith(".weight"):
            v = v.view(torch.int8)
        k = k.replace(".attn.", ".self_attn.").replace(".ffn.", ".mlp.")
        k = k.replace(".scale", ".weight_scale_inv").replace(
            ".gate.bias", ".gate.e_score_correction_bias"
        )
        raw["model." + k] = v
    for i in range(3):
        for name in ("embed", "head"):
            raw[f"model.mtp.{i}.{name}.weight"] = tensors[name + ".weight"]
    return target, raw


def test_checkpoint_hc_collapse_and_dspark_round_trip():
    torch.manual_seed(64)
    c = small(full=True, multimodal=True)
    target, raw = _checkpoint(c)
    m = DeepSeekV41FlashForCausalLM.from_checkpoint(
        c, raw, token_map=token_map()
    )
    assert m.layers[2].attn.compressor.wkv.weight.dtype == torch.float32
    assert m.layers[20].attn.compressor.wkv.weight.dtype == BF16
    assert m.layers[20].attn.wo_a.weight.dtype == BF16
    assert m.layers[39].ffn.experts[3].w2.weight.dtype == torch.uint8
    assert m.lm_head.weight.dtype == BF16
    assert m.layers[0].ffn.shared_experts.w1.weight.dtype == FP8
    assert not any("hc_head" in k for k in m.state_dict())
    assert len(m.vision.blocks) == 32
    ids = torch.randint(0, 64, (1, 9))
    images = [[_image()]]
    seen = {}
    hooks = []

    def capture(layer, args):
        seen[layer] = args[0].mean(2)

    def last(layer, args, result):
        seen["final"] = result

    for i in (37, 38, 39):
        hooks.append(m.layers[i].register_forward_pre_hook(capture))
    hooks.append(m.layers[39].register_forward_hook(last))
    out = m(ids, images=images)
    for hook in hooks:
        hook.remove()
    assert torch.equal(out.logits, target(ids, images=images).logits)
    assert tuple(out.hidden_taps) == (37, 38, 39)
    for i in out.hidden_taps:
        assert torch.equal(out.hidden_taps[i], seen[m.layers[i]])
    h, pre = seen["final"]
    collapsed = (h.float() * pre[..., None]).sum(2).bfloat16()
    expected = _norm(collapsed, m.norm).float() @ m.head.weight.float().T
    torch.testing.assert_close(out.logits, expected, atol=1e-6, rtol=1e-5)

    alg = DSparkAlgorithm(_draft_config(c))
    alg.load(m)
    assert alg.capability.capture_spec == out.hidden_taps.capture_spec
    first = out.logits[:, -1].argmax(-1)
    rows = SimpleNamespace(
        batch_key=(7,),
        row_epochs=(0,),
        cache_seqlens=torch.tensor([9], dtype=torch.int32),
        last_tokens=first,
        row_finished_mask=torch.tensor([False]),
        eos_token_ids=torch.tensor([63]),
    )
    view = SimpleNamespace(
        state=rows,
        draft_k=5,
        write_widths=torch.tensor([6]),
        plan=SimpleNamespace(step_advance_cap=6),
    )
    alg.on_prefill(view, out.hidden_taps, first)
    proposal = alg.propose(view, out.hidden_taps, first)
    assert proposal.tokens.shape == (1, 5)
    candidates = torch.cat((first[:, None], proposal.tokens), 1)
    m.kv_state.snapshot()
    verified = m(candidates, 9)
    accepted = alg.accept(proposal, verified, view)
    alg.on_commit(view, accepted, verified)
    verified.transaction.commit(accepted.counts)
    n = int(accepted.counts[0])
    assert 1 <= n <= 6 and m.kv_state.position == 9 + n
    condition = alg.head.condition(
        verified.hidden_taps, torch.arange(9, 15)[None]
    )
    assert torch.equal(alg.cache.rows[7][:, 9 : 9 + n], condition[0, :, :n])
    assert not alg.cache.rows[7][:, 9 + n :].any()
    for j in range(n):
        target(candidates[:, j : j + 1], 9 + j)
    _same_bytes(_cache_bytes(m.kv_state), _cache_bytes(target.kv_state))
