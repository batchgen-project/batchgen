"""CPU layout contracts for resident latent projections and their prewarm."""

import ast
import logging
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear.triton_prewarm import (
    latent_up_projection_shapes,
)


def _shard_method():
    path = Path(__file__).resolve().parents[2] / "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py"
    source = path.read_text()
    tree = ast.parse(source)
    method = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_shard_latent_projections")
    namespace = {
        "torch": torch, "logging": logging,
        "_replace_param": lambda module, name, value: setattr(module, name, torch.nn.Parameter(value, requires_grad=False)),
    }
    exec(textwrap.dedent(ast.get_source_segment(source, method)), namespace)
    return namespace[method.name]


def _manager(rank, hidden=32, latent=16):
    down = torch.nn.Linear(hidden, latent, bias=False, dtype=torch.bfloat16)
    up = torch.nn.Linear(latent, hidden, bias=False, dtype=torch.bfloat16)
    host = {"routed_expert_down_proj": down.weight.detach().clone(),
            "routed_expert_up_proj": up.weight.detach().clone()}
    moe = SimpleNamespace(routed_expert_down_proj=down, routed_expert_up_proj=up)
    manager = SimpleNamespace(
        rank=rank, _attn_tp_rank=rank, _attn_tp_size=8, _attn_tp_group=object(),
        _latent_tp_planned=True, model=SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)])),
        engine_config=SimpleNamespace(Basic_Config=SimpleNamespace(device_torch="cpu")),
        _skeleton_ckpt_key=lambda key: key.split(".")[-2], skeleton_state_dict=host,
    )
    return manager, down, up, host


@pytest.mark.parametrize("rank", range(8))
def test_shard_projection_outputs_and_preserve_full_host_weights(monkeypatch, rank):
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    manager, down, up, host = _manager(rank)
    originals = {key: value.clone() for key, value in host.items()}
    _shard_method()(manager)
    assert (down.in_features, down.out_features) == (32, 2)
    assert (up.in_features, up.out_features) == (16, 4)
    assert torch.equal(down.weight, host["routed_expert_down_proj"][rank * 2:(rank + 1) * 2])
    assert torch.equal(up.weight, host["routed_expert_up_proj"][rank * 4:(rank + 1) * 4])
    assert manager._latent_tp_sharded
    for key, value in host.items():
        assert torch.equal(value, originals[key])
        assert manager._latent_full_host[(0, key)] is value
    x = torch.randn(3, 16, dtype=torch.bfloat16)
    assert torch.equal(up(x), torch.nn.functional.linear(x, originals["routed_expert_up_proj"])[..., rank * 4:(rank + 1) * 4])


@pytest.mark.parametrize("hidden,latent,error", [(31, 16, "hidden width"), (32, 15, "latent width")])
def test_invalid_projection_divisibility_fails_before_replacement(hidden, latent, error):
    manager, down, up, _ = _manager(0, hidden, latent)
    old_down, old_up = down.weight, up.weight
    with pytest.raises(RuntimeError, match=error):
        _shard_method()(manager)
    assert down.weight is old_down and up.weight is old_up


def test_disabled_sharding_keeps_full_weights():
    manager, down, up, _ = _manager(0)
    manager._latent_tp_planned = False
    _shard_method()(manager)
    assert down.weight.shape == (16, 32) and up.weight.shape == (32, 16)
    assert not manager._latent_tp_sharded


def test_pinned_column_shape_has_identical_weight_storage_and_prewarm():
    hidden, latent, tp, experts, top_k, layers = 7168, 3584, 8, 896, 16, 92
    assert latent // tp == 448 and hidden // tp == 896
    assert (hidden // tp) * latent * 2 * layers == hidden * (latent // tp) * 2 * layers
    assert experts // tp == 112 and top_k == 16
    up = SimpleNamespace(weight=torch.empty((hidden // tp, latent), dtype=torch.bfloat16, device="meta"))
    resident = SimpleNamespace(up_proj=up, latent_tp_size=tp, shard=SimpleNamespace(K_latent=latent))
    moe = SimpleNamespace(hidden_dim=hidden, _resident_ep_moe=resident)
    model = SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(block_sparse_moe=moe)]))
    assert latent_up_projection_shapes(model) == {(896, 3584)}
    up.weight = torch.empty((hidden, latent // tp), device="meta")
    with pytest.raises(RuntimeError, match="output-column shards"):
        latent_up_projection_shapes(model)
