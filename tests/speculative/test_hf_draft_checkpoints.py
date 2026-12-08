"""CPU-only checkpoint schemas and independent released DFlash math references."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F
from safetensors.torch import save_file
from transformers.modeling_rope_utils import _compute_yarn_parameters

from batchgen.speculative.algorithms.common import Rotary
from batchgen.speculative.algorithms.dflash import DFlashAlgorithm, DFlashBlockDrafter
from batchgen.speculative.algorithms.draft_kv import DraftKVCacheStore
from batchgen.speculative.algorithms.eagle3 import Eagle3Algorithm, Eagle3DraftHead
from batchgen.speculative.serving import resolve_serving_spec_settings


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CUDA is forbidden in checkpoint parity tests")

    monkeypatch.setattr(torch.cuda, "_lazy_init", forbidden)
    monkeypatch.setattr(torch.cuda, "synchronize", forbidden)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def hf_config(name):
    common = dict(hidden_size=2880, intermediate_size=7680, num_attention_heads=64,
                  num_key_value_heads=8, head_dim=64, vocab_size=201088)
    if name == "eagle3":
        return dict(common, eagle_config={"eagle_aux_hidden_state_layer_ids": [1, 17, 32]},
                    draft_vocab_size=None, rope_theta=500000.0,
                    rope_scaling=dict(factor=8.0, high_freq_factor=4.0, low_freq_factor=1.0,
                                      original_max_position_embeddings=8192, rope_type="llama3"))
    return dict(common, architectures=["DFlashDraftModel"], dflash_config=dict(mask_token_id=200000, target_layer_ids=[1, 9, 17, 25, 33]),
                block_size=10, num_hidden_layers=8, attention_bias=True, rms_norm_eps=1e-5,
                rope_theta=150000, rope_scaling=dict(beta_fast=32.0, beta_slow=1.0, factor=32.0,
                    original_max_position_embeddings=4096, rope_type="yarn", truncate=False))


def settings(tmp_path, name, *, depth=8, values=None, state=None):
    (tmp_path / "config.json").write_text(json.dumps(hf_config(name) if values is None else values))
    save_file({} if state is None else state, str(tmp_path / "model.safetensors"))
    return resolve_serving_spec_settings(model_name="openai/gpt-oss-120b", algorithm=name,
        draft_path=str(tmp_path), num_tokens=depth)


@pytest.mark.parametrize("depth", [1, 8, 16])
def test_real_eagle_schema_and_exact_weight_geometry(tmp_path, depth):
    result = settings(tmp_path, "eagle3", depth=depth)
    cfg = result.config
    assert cfg.hidden_state_layers == result.capture_layer_indices == (1, 17, 32)
    assert cfg.draft_vocab_size == 0 and cfg.max_draft_k == max(8, depth)
    assert (cfg.rope_theta, cfg.rope_type, cfg.rope_scaling_factor) == (500000, "llama3", 8)
    assert (cfg.rope_original_context, cfg.rope_low_freq_factor, cfg.rope_high_freq_factor) == (8192, 1, 4)
    # Meta tensors check the released geometry without allocating model weights.
    with torch.device("meta"):
        head = Eagle3DraftHead(cfg)
    assert head.lm_head is None
    state = head.state_dict()
    assert len(state) == 12
    assert state["fc.weight"].shape == (2880, 8640)
    assert state["layers.0.self_attn.q_proj.weight"].shape == (4096, 5760)
    assert state["norm.weight"].shape == (2880,)


def test_eagle_explicit_depth_limit_remains_authoritative(tmp_path):
    values = dict(hf_config("eagle3"), max_draft_k=4)
    with pytest.raises(ValueError, match="exceeds checkpoint"):
        settings(tmp_path, "eagle3", depth=5, values=values)


def test_real_dflash_schema(tmp_path):
    cfg = settings(tmp_path, "dflash", depth=9).config
    assert cfg.hidden_state_layers == (1, 9, 17, 25, 33)
    assert cfg.num_layers == 8 and cfg.block_size == 10 and cfg.mask_token_id == 200000
    assert cfg.fused_context and cfg.attention_bias and not cfg.sample_from_anchor
    assert cfg.rms_norm_eps == 1e-5 and cfg.vocab_size == 201088
    assert (cfg.rope_type, cfg.rope_theta, cfg.rope_scaling_factor) == ("yarn", 150000, 32)
    assert (cfg.rope_beta_fast, cfg.rope_beta_slow, cfg.rope_original_context) == (32, 1, 4096)
    assert cfg.rope_truncate is False
    with torch.device("meta"):
        head = DFlashBlockDrafter(cfg)
    assert head.fc.weight.shape == (2880, 14400)
    assert head.hidden_norm.weight.shape == (2880,)
    assert len(head.layers) == 8
    assert not any("context_norm" in key for key in head.state_dict())
    with pytest.raises(ValueError, match="exceeds checkpoint"):
        settings(tmp_path, "dflash", depth=10)


def tiny_config(tmp_path, name, **kwargs):
    cfg = settings(tmp_path, name).config
    return replace(cfg, hidden_size=16, intermediate_size=24, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=8, vocab_size=31,
                   **(dict(mask_token_id=30) if name == "dflash" else {}), **kwargs)


def released_state(cfg, name):
    """Build checkpoint keys independently of the implementation's state_dict."""
    h, d = cfg.hidden_size, cfg.head_dim
    shapes = {"fc.weight": (h, len(cfg.hidden_state_layers) * h), "norm.weight": (h,)}
    if name == "dflash":
        shapes["hidden_norm.weight"] = (h,)
    for i in range(1 if name == "eagle3" else cfg.num_layers):
        prefix = "midlayer." if name == "eagle3" else f"layers.{i}."
        for key in ("input_layernorm", "post_attention_layernorm"):
            shapes[prefix + key + ".weight"] = (h,)
        if name == "eagle3":
            shapes[prefix + "hidden_norm.weight"] = (h,)
        for key, out in (("q_proj", cfg.num_attention_heads * d),
                         ("k_proj", cfg.num_key_value_heads * d),
                         ("v_proj", cfg.num_key_value_heads * d)):
            shapes[prefix + "self_attn." + key + ".weight"] = (out, h * (2 if name == "eagle3" else 1))
            if getattr(cfg, "attention_bias", False):
                shapes[prefix + "self_attn." + key + ".bias"] = (out,)
        shapes[prefix + "self_attn.o_proj.weight"] = (h, cfg.num_attention_heads * d)
        if getattr(cfg, "attention_bias", False):
            shapes[prefix + "self_attn.o_proj.bias"] = (h,)
        if getattr(cfg, "use_qk_norm", False):
            for key in ("q_norm", "k_norm"):
                shapes[prefix + "self_attn." + key + ".weight"] = (d,)
        for key in ("gate_proj", "up_proj"):
            shapes[prefix + "mlp." + key + ".weight"] = (cfg.intermediate_size, h)
        shapes[prefix + "mlp.down_proj.weight"] = (h, cfg.intermediate_size)
    return {key: torch.randn(shape) * 0.1 for key, shape in shapes.items()}


@pytest.mark.parametrize("name,qk", [("eagle3", False), ("dflash", False), ("dflash", True)])
def test_released_keys_load_strictly(tmp_path, name, qk):
    cfg = tiny_config(tmp_path, name, **(dict(use_qk_norm=qk) if name == "dflash" else {}))
    state = released_state(cfg, name)
    cls = Eagle3Algorithm if name == "eagle3" else DFlashAlgorithm
    engine = SimpleNamespace(model_name="gpt-oss-120b", has_linear_attention_state=False,
                             device="cpu", dtype=torch.float32,
                             target_embed_tokens=lambda x: x, target_lm_head=lambda x: x)
    save_file(state, str(tmp_path / "model.safetensors"))
    algorithm = cls(cfg)
    algorithm.load(engine, str(tmp_path))
    assert algorithm.capability.requires_target_lm_head_ref
    for key, tensor in state.items():
        actual = key.replace("midlayer.", "layers.0.")
        torch.testing.assert_close(algorithm.head.state_dict()[actual], tensor)
    for bad in (dict(state, unknown=torch.zeros(1)),
                {k: v for k, v in state.items() if k != "norm.weight"},
                dict(state, **{"norm.weight": torch.zeros(1)}),
                dict(state, **{"norm.weight": state["norm.weight"].bfloat16()})):
        with pytest.raises(ValueError, match="checkpoint"):
            cls(cfg).load(engine, cfg={"state_dict": bad})
    if name == "eagle3":
        bad = dict(state, **{"layers.0.hidden_norm.weight": state["midlayer.hidden_norm.weight"]})
        with pytest.raises(ValueError, match="duplicate"):
            cls(cfg).load(engine, cfg={"state_dict": bad})


def test_fusion_detected_from_checkpoint_keys(tmp_path):
    values = hf_config("dflash")
    values["hidden_state_layers"] = values.pop("dflash_config")["target_layer_ids"]
    cfg = settings(tmp_path, "dflash", values=values,
                   state={"fc.weight": torch.zeros(1), "hidden_norm.weight": torch.ones(1)}).config
    assert cfg.fused_context and not cfg.sample_from_anchor


def hf_yarn(cfg):
    return _compute_yarn_parameters(SimpleNamespace(
        head_dim=cfg.head_dim, hidden_size=cfg.hidden_size, num_attention_heads=cfg.num_attention_heads,
        rope_theta=cfg.rope_theta, max_position_embeddings=cfg.rope_original_context,
        rope_scaling=dict(factor=cfg.rope_scaling_factor, beta_fast=cfg.rope_beta_fast,
            beta_slow=cfg.rope_beta_slow, original_max_position_embeddings=cfg.rope_original_context,
            truncate=cfg.rope_truncate, attention_factor=cfg.rope_attention_factor)), torch.device("cpu"))


def reference_rope(x, positions, inv_freq, scale):
    angles = positions.float()[..., None, None] * inv_freq
    cos = torch.cat((angles.cos(), angles.cos()), -1) * scale
    sin = torch.cat((angles.sin(), angles.sin()), -1) * scale
    a, b = x.float().chunk(2, -1)
    return (x.float() * cos + torch.cat((-b, a), -1) * sin).to(x.dtype)


@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("factor", [1.0, 8.0, 32.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_yarn_matches_transformers(tmp_path, truncate, factor, dtype):
    cfg = replace(tiny_config(tmp_path, "dflash"), head_dim=64,
                  rope_truncate=truncate, rope_scaling_factor=factor)
    x = torch.randn(2, 4, 3, cfg.head_dim).to(dtype)
    positions = torch.tensor([[0, 4096, 10000, 131071], [1, 256, 8192, 65432]])
    rotary = Rotary(cfg.head_dim, cfg.rope_theta, factor, rope_type="yarn",
                    original_context=cfg.rope_original_context, beta_fast=cfg.rope_beta_fast,
                    beta_slow=cfg.rope_beta_slow, truncate=truncate).to(dtype)
    expected = reference_rope(x, positions, *hf_yarn(cfg))
    torch.testing.assert_close(rotary(x, positions), expected, rtol=0, atol=0)


@pytest.mark.parametrize("qk_norm,attention_bias", [(False, True), (True, False), (True, True)])
def test_dflash_logits_and_conditioning_match_standalone_reference(tmp_path, qk_norm, attention_bias):
    torch.manual_seed(182)
    cfg = tiny_config(tmp_path, "dflash", use_qk_norm=qk_norm, attention_bias=attention_bias)
    head = DFlashBlockDrafter(cfg).eval()
    weights = released_state(cfg, "dflash")
    head.load_state_dict(weights, strict=True)
    taps = {layer: torch.randn(2, 3, cfg.hidden_size) for layer in cfg.hidden_state_layers}
    positions = torch.tensor([[4096, 4097, 4098], [10000, 10001, 10002]])
    counts = torch.tensor([3, 2])
    cache = DraftKVCacheStore(max_tokens=8)
    cache.allocate((7, 9), cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim, torch.float32, "cpu")
    fusion_calls = []
    handle = head.fc.register_forward_hook(lambda *args: fusion_calls.append(1))
    head.condition(taps, positions, cache, (7, 9), counts)
    handle.remove()
    assert fusion_calls == [1]

    def linear(x, prefix):
        return F.linear(x, weights[prefix + ".weight"], weights.get(prefix + ".bias"))

    def norm(x, prefix):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.rms_norm_eps) * weights[prefix + ".weight"]

    frequencies = hf_yarn(cfg)

    def project(x, prefix, kind, pos):
        h = cfg.num_attention_heads if kind == "q" else cfg.num_key_value_heads
        value = linear(x, prefix + kind + "_proj").view(*x.shape[:2], h, cfg.head_dim)
        if kind != "v":
            if qk_norm:
                value = norm(value, prefix + kind + "_norm")
            value = reference_rope(value, pos, *frequencies)
        return value

    fused = norm(linear(torch.cat(list(taps.values()), -1), "fc"), "hidden_norm")
    context = []
    for i in range(cfg.num_layers):
        prefix = f"layers.{i}.self_attn."
        k, v = project(fused, prefix, "k", positions), project(fused, prefix, "v", positions)
        context.append((k, v))
        rows = cache.slice_rows((7, 9), i)
        for row, length in enumerate((3, 2)):
            torch.testing.assert_close(rows[row].k[:, :length], k[row:row+1, :length])
            torch.testing.assert_close(rows[row].v[:, :length], v[row:row+1, :length])
            assert rows[row].lengths.item() == length
    tokens = torch.full((2, cfg.block_size), cfg.mask_token_id)
    tokens[:, 0] = torch.tensor([3, 8])
    noise_pos = positions[:, :1] + counts[:, None] + torch.arange(cfg.block_size)
    embed = torch.randn(cfg.vocab_size, cfg.hidden_size)
    lm_head = torch.randn(cfg.vocab_size, cfg.hidden_size)
    hidden = F.embedding(tokens, embed)
    for i, (k_ctx, v_ctx) in enumerate(context):
        prefix = f"layers.{i}."
        h = norm(hidden, prefix + "input_layernorm")
        attn = prefix + "self_attn."
        q = project(h, attn, "q", noise_pos)
        k = torch.cat((k_ctx, project(h, attn, "k", noise_pos)), 1)
        v = torch.cat((v_ctx, project(h, attn, "v", noise_pos)), 1)
        repeats = cfg.num_attention_heads // cfg.num_key_value_heads
        scores = torch.einsum("bqhd,bkhd->bhqk", q, k.repeat_interleave(repeats, 2)) * cfg.head_dim ** -0.5
        visible = torch.cat((torch.arange(3)[None] < counts[:, None],
                             torch.ones(2, cfg.block_size, dtype=torch.bool)), 1)
        scores = scores.masked_fill(~visible[:, None, None], -torch.inf)
        attended = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.repeat_interleave(repeats, 2))
        hidden = hidden + linear(attended.flatten(-2), attn + "o_proj")
        h = norm(hidden, prefix + "post_attention_layernorm")
        hidden = hidden + linear(F.silu(linear(h, prefix + "mlp.gate_proj")) *
                                 linear(h, prefix + "mlp.up_proj"), prefix + "mlp.down_proj")
    expected = F.linear(norm(hidden, "norm"), lm_head)
    actual = head(tokens, noise_pos, target_embed_tokens=lambda ids: F.embedding(ids, embed),
                  target_lm_head=lambda h: F.linear(h, lm_head), cache=cache, seq_ids=(7, 9))
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    for i in range(cfg.num_layers):
        for row, length in zip(cache.slice_rows((7, 9), i), (3, 2)):
            assert row.lengths.item() == length
            assert torch.count_nonzero(row.k[:, length:]) == 0
    assert not cfg.sample_from_anchor
    torch.testing.assert_close(actual[:, 1:], expected[:, -cfg.block_size+1:])
