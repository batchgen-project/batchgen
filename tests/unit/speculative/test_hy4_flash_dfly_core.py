"""Native DFly configuration, checkpoint and one-block CPU contracts."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4_flash.config import HyV4FlashConfig
from batchgen.speculative.algorithms import mtp
from batchgen.speculative.serving import (
    ServingSpecRuntime, native_config, resolve_serving_spec_settings,
)

FIXTURES = Path(__file__).resolve().parents[1] / "models"
LAYERS = (25, 29, 33, 37, 41)
PROJECTIONS = ("self_attn.q_b_proj", "self_attn.linear_gate", "self_attn.o_proj",
               "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


def target(flash=True):
    suffix = "_flash" if flash else ""
    path = FIXTURES / f"hy_v4{suffix}" / f"hf_config_tencent_hy4{suffix}.json"
    return (HyV4FlashConfig if flash else HyV4Config).from_hf(json.loads(path.read_text()))


def settings(config, k=5, **kwargs):
    return resolve_serving_spec_settings(
        model_name="tencent/Hy4-flash" if isinstance(config, HyV4FlashConfig) else "tencent/Hy4",
        algorithm="dfly", draft_path=None, num_tokens=k, target_config=config, **kwargs)


def test_flash_checkpoint_config():
    t = target()
    s = settings(t)
    cfg = native_config(s, t)
    assert s.capture_spec.target_layer_ids == cfg.hidden_state_layers == (41,)
    assert cfg.dfly_target_index_layer == cfg.dfly_target_kv_layers == LAYERS
    assert cfg.dfly_num_hidden_layers == 5 and cfg.dfly_block_size == 6
    assert mtp.HyV4DflyAlgorithm(cfg=cfg).capability.max_draft_k == 5
    assert cfg.dfly_mask_token_id == 120009 and cfg.dfly_mtp_fusion == "slot0"
    assert cfg.dfly_enable_hidden_correction and cfg.dfly_target_index_topk == 2048
    assert cfg.dfly_post_proj_norm and cfg.rms_norm_eps == 1e-5 and cfg.rope_theta == 1e7
    assert cfg.hidden_size == cfg.hidden_correction_intermediate_size == 3072
    assert (cfg.intermediate_size, cfg.num_attention_heads, cfg.hc_mult) == (9216, 32, 4)
    assert (cfg.q_lora_rank, cfg.kv_lora_rank, cfg.qk_nope_head_dim,
            cfg.qk_rope_head_dim, cfg.v_head_dim, cfg.head_dim) == (1024, 512, 192, 64, 256, 576)
    with pytest.raises(ValueError, match="exceeds"):
        settings(t, 6)
    t.quantization = "fp8"
    t.dfly_config.update(dfly_anchor_layer=37, hidden_correction_intermediate_size=512)
    cfg = native_config(settings(t), t)
    assert cfg.hidden_state_layers == (37,) and cfg.hidden_correction_intermediate_size == 512
    assert cfg.dfly_quantization == "fp8"
    t.dfly_config.update(dfly_intermediate_size=12288, hidden_correction_intermediate_size=None)
    cfg = native_config(settings(t), t)
    assert cfg.intermediate_size == 12288 and cfg.hidden_correction_intermediate_size == 3072


@pytest.mark.parametrize("width", [5, 7])
def test_a49b(width):
    t = target(False)
    if width == 5:
        t.dfly_config["dfly_block_size"] = width
        t.rms_norm_eps = 1e-6
    t.quantization = "fp8"
    s = settings(t, width - 1)
    cfg = native_config(s, t)
    assert s.capture_layer_indices == cfg.hidden_state_layers == (77,)
    assert cfg.dfly_block_size == width and not cfg.dfly_post_proj_norm
    assert cfg.dfly_quantization == "bf16"
    assert mtp.HyV4DflyAlgorithm(cfg=cfg).capability.max_draft_k == width - 1
    assert cfg.rms_norm_eps == t.rms_norm_eps and cfg.rope_theta == t.rope_theta


@pytest.mark.parametrize("theta", [None, -1, 0, True, "1e7", float("inf"), float("nan")])
def test_invalid_theta(theta):
    t = target()
    t.rope_parameters["deepseek_sparse_attention"]["rope_theta"] = theta
    with pytest.raises(ValueError, match="rope_theta"):
        settings(t)
    t = target(False)
    t.rope_theta = theta
    with pytest.raises(ValueError, match="rope_theta"):
        settings(t)


def test_missing_metadata_and_packed_kv():
    t = target()
    for alias in ("hy_v4_flash", "hy4-flash", "hy4-flash-fp8", "tencent/Hy4-flash", "tencent/Hy4-flash-FP8"):
        for kv_dtype in ("fp8_ds_mla", "uint8", torch.uint8):
            resolved = resolve_serving_spec_settings(
                model_name=alias, algorithm="dfly", draft_path=None, num_tokens=5,
                target_config=t, kv_dtype=kv_dtype,
            )
            assert resolved.capture_layer_indices == (41,)
            t_kv = replace(t)
            t_kv.kv_dtype = kv_dtype
            cfg = native_config(resolved, t_kv)
            assert cfg.dfly_block_size == 6
    with pytest.raises(ValueError, match="kv_dtype"):
        settings(t, kv_dtype="float16")
    with pytest.raises(ValueError, match="kv_dtype"):
        ServingSpecRuntime.bind_pools(NS(settings=settings(t)), primary=NS(config=NS(kv_dtype=torch.float16)),
                                     auxiliary=None, append=None, record_events=None, max_seqlen=1)
    # Non-Flash HY4 targets must retain the BF16-only DFly guard.
    a49b = target(False)
    for alias in ("tencent/Hy4", "hy4-a49b", "tencent/Hy4-FP8"):
        for kv_dtype in ("fp8_ds_mla", "uint8", torch.uint8):
            with pytest.raises(ValueError, match="kv_dtype"):
                resolve_serving_spec_settings(
                    model_name=alias, algorithm="dfly", draft_path=None, num_tokens=6,
                    target_config=a49b, kv_dtype=kv_dtype,
                )
    a49b_kv = replace(a49b)
    a49b_kv.kv_dtype = "fp8_ds_mla"
    with pytest.raises(ValueError, match="kv_dtype"):
        native_config(settings(a49b, 6), a49b_kv)
    with pytest.raises(ValueError, match="kv_dtype"):
        ServingSpecRuntime.bind_pools(NS(settings=settings(a49b, 6)), primary=NS(config=NS(kv_dtype=torch.uint8)),
                                     auxiliary=None, append=None, record_events=None, max_seqlen=1)
    del t.rope_parameters["deepseek_sparse_attention"]
    with pytest.raises(ValueError, match="rope_theta"):
        settings(t)
    t = target()
    t.dfly_config["dfly_target_kv_layers"] = []
    with pytest.raises(ValueError, match="dfly_target_kv_layers"):
        settings(t)
    t.dfly_config.clear()
    with pytest.raises(ValueError, match="dfly_config"):
        settings(t)


def tiny(precision="bf16"):
    t = target()
    return replace(native_config(settings(t), t), hidden_size=16, intermediate_size=24,
                   hidden_correction_intermediate_size=16, num_attention_heads=2,
                   q_lora_rank=8, kv_lora_rank=8, qk_nope_head_dim=4, qk_rope_head_dim=4,
                   v_head_dim=4, head_dim=12, vocab_size=32, dfly_mask_token_id=9,
                   dfly_quantization=precision, dfly_target_index_topk=2)


def context():
    return mtp.DflyTargetKV(torch.randn(1, 2, 8, dtype=torch.bfloat16),
                            torch.randn(1, 2, 4, dtype=torch.bfloat16),
                            torch.ones(1, 6, 2, dtype=torch.bool))


def engine(cfg, state):
    return NS(model_name="hy4-flash", device="cpu", dtype=torch.bfloat16,
              has_linear_attention_state=False, dfly_state_dict=state,
              target_embed_tokens=nn.Embedding(cfg.vocab_size, cfg.hidden_size).bfloat16(),
              target_lm_head=nn.Linear(cfg.hidden_size, cfg.vocab_size).bfloat16(),
              target_greedy_lm_head=lambda x: x.argmax(-1), target_kv_provider=lambda *a, **kw: context())


@pytest.mark.parametrize("enabled", [False, True])
def test_post_projection_norm(enabled):
    cfg = replace(tiny(), dfly_post_proj_norm=enabled)
    head = mtp.HyV4DflyHead(cfg).bfloat16()
    attn = head.layers[0].self_attn
    projected = []
    attn.o_proj.register_forward_hook(lambda m, args, out: projected.append(out))
    out = attn(torch.randn(1, 6, 16, dtype=torch.bfloat16), torch.arange(6)[None], context())
    expected = projected[0]
    if enabled:
        x = expected.float()
        expected = (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)).bfloat16()
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    state = head.state_dict()
    key = "layers.0.self_attn.post_proj_norm.weight"
    if enabled:
        del state[key]
    else:
        state[key] = torch.ones(16, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="post_proj_norm"):
        mtp.HyV4DflyAlgorithm(cfg=cfg).load(engine(cfg, state))


def checkpoint(cfg):
    state = {"model.dfly_layers." + k.removeprefix("layers."): v
             for k, v in mtp.HyV4DflyHead(cfg).bfloat16().state_dict().items()}
    if cfg.dfly_quantization == "fp8":
        for i in range(cfg.dfly_num_hidden_layers):
            for proj in PROJECTIONS:
                key = f"model.dfly_layers.{i}.{proj}.weight"
                state[key] = (state[key].float() * 16).to(torch.float8_e4m3fn)
                state[key + "_scale_inv"] = torch.full((1, 1), 1 / 16, dtype=torch.bfloat16)
    return state


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
def test_one_proposal(monkeypatch, precision):
    torch.manual_seed(16)
    cfg = tiny(precision)
    state = checkpoint(cfg)
    calls = []
    selected = []
    contexts = [context() for _ in LAYERS]

    def provider(view, *, kv_layer, index_layer, query_positions):
        assert query_positions.tolist() == [[1, 2, 3, 4, 5, 6]]
        selected.append((kv_layer, index_layer))
        return contexts[len(selected) - 1]

    def quantize(x, *, block_size, use_ue8m0):
        assert x.ndim == 2 and x.is_contiguous() and x.dtype == torch.bfloat16
        assert block_size == 128 and use_ue8m0 is False
        return (x.float() * 8).to(torch.float8_e4m3fn), torch.full((6, 1), 1 / 8)

    def gemm(a, scales, weight, inverse):
        assert a.dtype == weight.dtype == torch.float8_e4m3fn
        assert inverse.dtype == torch.bfloat16 and inverse.shape == (1, 1)
        assert a.shape == (6, weight.shape[1])
        calls.append(weight)
        return F.linear(a.float() * scales, weight.float() * inverse.float()).bfloat16()

    monkeypatch.setattr(mtp, "_block_fp8_ops", lambda: (quantize, gemm))
    e = engine(cfg, state)
    e.target_kv_provider = provider
    algo = mtp.HyV4DflyAlgorithm(cfg=cfg, sampling="greedy")
    algo.load(e)
    view = NS(state=NS(batch_key=(0,), row_epochs=(0,), cache_seqlens=torch.tensor([1])), draft_k=5)
    taps = {41: torch.randn(1, 1, 16, dtype=torch.bfloat16)}
    last = torch.tensor([3])
    algo.on_prefill(view, taps, last)
    actual = []
    algo.head.register_forward_hook(lambda module, args, result: actual.append(result))
    proposal = algo.propose(view, taps, last)
    assert selected == list(zip(LAYERS, LAYERS))
    assert proposal.tokens.shape == (1, 5)
    expected_calls = []
    reference = mtp.HyV4DflyHead(replace(cfg, dfly_quantization="bf16")).bfloat16()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            key = "model.dfly_layers." + name.removeprefix("layers.")
            value = state[key]
            if value.dtype == torch.float8_e4m3fn:
                value = value.float() / 16
                reference.get_submodule(name.removesuffix(".weight")).register_forward_pre_hook(
                    lambda module, args: ((args[0].float() * 8).to(torch.float8_e4m3fn).float() / 8).bfloat16())
            parameter.copy_(value)
        if precision == "fp8":
            expected_calls = [layer.get_submodule(name).weight for layer in algo.head.layers
                              for name in PROJECTIONS]
        assert len(calls) == len(expected_calls)
        assert all(x is y for x, y in zip(calls, expected_calls))
        block = torch.tensor([[3, 9, 9, 9, 9, 9]])
        expected = reference(e.target_embed_tokens(block), taps[41], torch.arange(1, 7)[None], contexts)
        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
        for i in range(5):
            corrected = reference.hidden_correction(expected[:, i + 1], e.target_embed_tokens(last))
            last = corrected.argmax(-1)
            torch.testing.assert_close(proposal.tokens[:, i], last)


@pytest.mark.parametrize("error", ["missing", "shape", "dtype", "partial", "norm", "zero", "nan"])
def test_corrupt_fp8_checkpoint(monkeypatch, error):
    monkeypatch.setattr(mtp, "_block_fp8_ops", lambda: (None, None))
    cfg = tiny("fp8")
    state = checkpoint(cfg)
    weight = "model.dfly_layers.4.mlp.down_proj.weight"
    scale = weight + "_scale_inv"
    if error == "missing":
        del state[scale]
    elif error == "shape":
        state[scale] = state[scale].expand(2, 1)
    elif error == "dtype":
        state[scale] = state[scale].float()
    elif error == "partial":
        state[weight] = state[weight].bfloat16()
    elif error == "norm":
        key = "model.dfly_layers.0.input_layernorm.weight"
        state[key] = state[key].float()
    else:
        state[scale].fill_(0 if error == "zero" else float("nan"))
    with pytest.raises(ValueError, match="weight"):
        mtp.HyV4DflyAlgorithm(cfg=cfg).load(engine(cfg, state))


def test_multiblock_projection(monkeypatch):
    cfg = replace(tiny("fp8"), intermediate_size=384, hidden_size=256, dfly_num_hidden_layers=1,
                  dfly_target_index_layer=(41,), dfly_target_kv_layers=(41,))
    state = checkpoint(cfg)
    for name in PROJECTIONS:
        key = "model.dfly_layers.0." + name + ".weight"
        n, k = state[key].shape
        state[key + "_scale_inv"] = torch.ones(((n + 127) // 128, (k + 127) // 128), dtype=torch.bfloat16)
    key = "model.dfly_layers.0.mlp.down_proj.weight_scale_inv"
    state[key] = torch.arange(1, 7, dtype=torch.bfloat16).view(2, 3)
    monkeypatch.setattr(mtp, "_block_fp8_ops", lambda: (None, None))
    algo = mtp.HyV4DflyAlgorithm(cfg=cfg)
    algo.load(engine(cfg, state))
    torch.testing.assert_close(algo.head.layers[0].mlp.down_proj.weight_scale_inv, state[key])
    state[key] = state[key].T
    with pytest.raises(ValueError, match="weight_scale_inv"):
        mtp.HyV4DflyAlgorithm(cfg=cfg).load(engine(cfg, state))


def test_index_selection_width_must_agree():
    t = target()
    t.dfly_config["dfly_target_index_topk"] = 1024
    with pytest.raises(ValueError, match="index_topk"):
        settings(t)


def test_unbound_and_conflicting_declarations():
    s = resolve_serving_spec_settings(model_name="tencent/Hy4-flash-FP8", algorithm="dfly",
                                      draft_path=None, num_tokens=5)
    with pytest.raises(ValueError, match="bind DFly"):
        _ = s.capture_spec
    t = target()
    t.quantization = "fp8"
    assert s.bind_target(t).capture_layer_indices == (41,)
    for key, value in (("dfly_anchor_layer", 42), ("dfly_post_proj_norm", False),
                       ("dfly_quantization", "bf16"), ("dfly_num_hidden_layers", 4)):
        with pytest.raises(ValueError):
            s.bind_target(replace(t, dfly_config={**t.dfly_config, key: value}))
