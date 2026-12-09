"""HY4 prefill workspace, exact SwiGLU math, and activation lifetimes."""

import json
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from batchgen.models.hy.hy_v4 import hy_v4_initializer as init_mod
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4MLP,
    HyV4MoE,
    HyV4RMSNorm,
    hc_prepare_input,
    hy4_hc_post,
    hy4_layer_body,
)


@pytest.mark.parametrize("prefill_tp", [2, 8])
@pytest.mark.parametrize("prefill_mode", ["resident_ep", "streamed"])
def test_planner_reserves_full_chunk_workspace(checkpoint, monkeypatch, prefill_tp, prefill_mode):
    directory, _, _ = checkpoint
    config_path = directory / "config.json"
    raw = json.loads(config_path.read_text())
    raw["text_config"].update(
        num_attention_heads=8, n_routed_experts=8, num_local_experts=8,
    )
    config_path.write_text(json.dumps(raw))

    class ShapeOnlyServer:
        def __init__(self, directory, config):
            self.skeleton = None
            self.skeleton_state_dict = {}

        def get_weights(self, key):
            return {"weight": torch.empty(4, 4, dtype=torch.bfloat16)}

    monkeypatch.setattr(init_mod, "HyV4ParameterServer", ShapeOnlyServer)
    initializer = init_mod.HyV4Initializer(SimpleNamespace(
        huggingface_ckpt_name="tencent/Hy4",
        cache_dir=str(directory),
        world_size=8,
        prefill_attention_tp=prefill_tp,
        prefill_moe_mode=prefill_mode,
    ))

    batching = initializer.planner.config.Module_Batching_Config
    assert batching.prefill_prefix_pool_workspace_bytes == 16 * (1024 ** 3)


def _small_config():
    return HyV4Config(
        hidden_size=32,
        intermediate_size=48,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=2,
        hc_mult=4,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(7, 32), (2, 5, 32)])
@torch.no_grad()
def test_dense_mlp_exact_fp32_swiglu(dtype, shape):
    torch.manual_seed(17)
    mlp = HyV4MLP(_small_config()).to(dtype)
    x = (torch.randn(shape) * 16).to(dtype)
    original = x.clone()
    activation = (
        F.silu(mlp.gate_proj(x).float()) * mlp.up_proj(x).float()
    ).to(dtype)
    expected = mlp.down_proj(activation)

    def check_down_input(module, inputs):
        assert inputs[0].dtype == dtype
        assert torch.equal(inputs[0], activation)

    handle = mlp.down_proj.register_forward_pre_hook(check_down_input)
    try:
        actual = mlp(x)
    finally:
        handle.remove()
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)
    assert torch.equal(x, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shape", [(7, 32), (2, 5, 32)])
@torch.no_grad()
def test_shared_expert_exact_fp32_swiglu(dtype, shape):
    torch.manual_seed(23)
    moe = HyV4MoE(_small_config()).to(dtype)
    for param in moe.parameters():
        param.normal_(0, 0.2)
    # Exercise real routing while isolating the shared expert's contribution.
    moe.experts_down.zero_()
    hidden_states = (torch.randn(shape) * 16).to(dtype)
    original = hidden_states.clone()
    x = hidden_states.reshape(-1, shape[-1])
    activation = (
        F.silu(moe.shared_gate_proj(x).float()) * moe.shared_up_proj(x).float()
    ).to(dtype)
    expected = moe.shared_down_proj(activation).reshape(shape)

    def check_down_input(module, inputs):
        assert inputs[0].dtype == dtype
        assert torch.equal(inputs[0], activation)

    handle = moe.shared_down_proj.register_forward_pre_hook(check_down_input)
    try:
        actual = moe(hidden_states)
    finally:
        handle.remove()
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)
    assert torch.equal(hidden_states, original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["broadcast", "flattened", "carrier"])
@torch.no_grad()
def test_layer_body_exact_eager_composition_and_releases_temporaries(dtype, layout):
    torch.manual_seed(31)
    cfg = _small_config()
    attn_pre, mlp_pre = HyV4HCPre(cfg), HyV4HCPre(cfg)
    for pre in (attn_pre, mlp_pre):
        pre.hc_fn.weight.normal_(0, 0.1)
        pre.hc_base.normal_(0, 0.2)
    input_norm = HyV4RMSNorm(cfg.hidden_size).to(dtype)
    post_norm = HyV4RMSNorm(cfg.hidden_size).to(dtype)
    attention = nn.Linear(cfg.hidden_size, cfg.hidden_size, bias=False).to(dtype)
    mlp = HyV4MLP(cfg).to(dtype)
    shape = {
        "broadcast": (7, cfg.hidden_size),
        "flattened": (7, cfg.hc_mult * cfg.hidden_size),
        "carrier": (7, cfg.hc_mult, cfg.hidden_size),
    }[layout]
    hidden_states = torch.randn(shape).to(dtype)

    # Original eager composition, with an independent carrier for in-place post.
    expected = hc_prepare_input(hidden_states.clone(), cfg.hc_mult, cfg.hidden_size)
    reduced, post_gates = attn_pre(expected)
    attn_out = attention(input_norm(reduced))
    expected = hy4_hc_post(attn_out, expected, post_gates, inplace=True)
    reduced, post_gates = mlp_pre(expected)
    mlp_out = mlp(post_norm(reduced))
    expected = hy4_hc_post(mlp_out, expected, post_gates, inplace=True)

    refs = {}

    def track_attn_pre(x):
        reduced, gates = attn_pre(x)
        refs["attn_reduced"] = weakref.ref(reduced)
        refs["attn_gates"] = weakref.ref(gates)
        return reduced, gates

    def attn_fn(normed):
        assert refs["attn_reduced"]() is None
        refs["attn_normed"] = weakref.ref(normed)
        out = attention(normed)
        refs["attn_out"] = weakref.ref(out)
        return out

    def track_mlp_pre(x):
        assert all(ref() is None for ref in refs.values())
        reduced, gates = mlp_pre(x)
        refs["mlp_reduced"] = weakref.ref(reduced)
        refs["mlp_gates"] = weakref.ref(gates)
        return reduced, gates

    def mlp_fn(normed):
        assert refs["mlp_reduced"]() is None
        refs["mlp_normed"] = weakref.ref(normed)
        out = mlp(normed)
        refs["mlp_out"] = weakref.ref(out)
        return out

    actual_input = hidden_states.clone()
    actual = hy4_layer_body(
        hidden_states=actual_input,
        hc_attn_pre=track_attn_pre,
        hc_mlp_pre=track_mlp_pre,
        input_layernorm=input_norm,
        post_attention_layernorm=post_norm,
        attn_fn=attn_fn,
        mlp_fn=mlp_fn,
        hc_mult=cfg.hc_mult,
        hidden_size=cfg.hidden_size,
    )
    assert actual.dtype == dtype
    assert torch.equal(actual, expected)
    assert all(ref() is None for ref in refs.values())
    if layout != "broadcast":
        assert actual.data_ptr() == actual_input.data_ptr()
