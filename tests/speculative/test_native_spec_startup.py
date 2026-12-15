"""CPU contracts at the native-head serving and worker-construction seams."""
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from batchgen.worker.engine.composition_root import native_spec_manager_options
from batchgen.speculative.serving import native_config, resolve_serving_spec_settings
from batchgen.speculative.algorithms.mtp import HyV4DflyHead, HyV4DflyAlgorithm

ROOT = Path(__file__).resolve().parents[2]


def settings(algorithm, depth):
    return resolve_serving_spec_settings(
        model_name="glm-5.3-fp8" if algorithm == "mtp" else "tencent/Hy4",
        algorithm=algorithm, draft_path=None, num_tokens=depth)


@pytest.mark.parametrize("algorithm,depth,expected", [
    ("mtp", 1, {"load_mtp_layer": True}), ("mtp", 3, {"load_mtp_layer": True}),
    ("dfly", 6, {"load_dfly": True}),
])
def test_native_flags_reach_worker_initializer_and_manager(algorithm, depth, expected):
    opts = native_spec_manager_options(settings(algorithm, depth))
    assert opts == expected
    tree = ast.parse((ROOT / "batchgen/worker/engine/batchgen_worker.py").read_text())
    args = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "InputArguments")
    values = dict(dataclass=dataclass, detect_gpu_arch=lambda: "blackwell")
    code = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), args], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), "worker", "exec"), values)
    obj = values["InputArguments"](huggingface_ckpt_name="checkpoint", **opts)
    assert all(getattr(obj, k) is v for k, v in expected.items())
    # Execute the actual dictionary expansion with all unrelated values stubbed.
    worker = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker")
    initial = next(n.value for n in ast.walk(worker) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "input_arguments" for t in n.targets))
    expansions = [v for k, v in zip(initial.keys, initial.values) if k is None]
    assert len(expansions) == 1
    ns = dict(self=NS(_spec_settings=settings(algorithm, depth)), native_spec_manager_options=native_spec_manager_options)
    assert eval(compile(ast.Expression(expansions[0]), "worker", "eval"), ns) == expected
    manager = next(n for n in ast.walk(worker) if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Name) and n.func.id == "manager_class")
    expansion = next(k.value for k in manager.keywords if k.arg is None)
    assert eval(compile(ast.Expression(expansion), "worker", "eval"), ns) == expected


def test_vanilla_never_requests_native_weights():
    assert native_spec_manager_options(None) == {}


def target_config():
    return NS(hidden_size=16, intermediate_size=24, num_attention_heads=2,
              kv_lora_rank=8, q_lora_rank=8, qk_nope_head_dim=4,
              qk_rope_head_dim=4, v_head_dim=4, vocab_size=23, hc_mult=4,
              rms_norm_eps=1e-5, rope_theta=10000000.0,
              dfly_config=dict(dfly_block_size=7, dfly_num_hidden_layers=5,
                  dfly_enable_ihc=False, dfly_target_kv_layers=[61,65,69,73,77],
                  dfly_target_index_layer=[61,65,69,73,77]))


@pytest.mark.parametrize("depth", [1, 3])
def test_native_mtp_config_uses_target_norm_and_compressed_kv(depth):
    target = target_config()
    cfg = native_config(settings("mtp", depth), target)
    assert cfg.max_draft_k == depth
    assert cfg.head_dim == 12 and cfg.num_key_value_heads == 1
    assert cfg.rms_norm_eps == target.rms_norm_eps
    assert cfg.rope_theta == target.rope_theta


def test_native_dfly_loads_all_five_layers_with_target_geometry_and_callable_head():
    target = target_config()
    cfg = native_config(settings("dfly", 6), target)
    assert cfg.rms_norm_eps == 1e-5
    assert cfg.q_lora_rank == 8 and cfg.kv_lora_rank == 8
    assert cfg.hidden_correction_intermediate_size == 16
    assert cfg.dfly_target_kv_layers == (61,65,69,73,77)
    head = HyV4DflyHead(cfg).bfloat16()
    assert len(head.state_dict()) == 82
    state = {}
    for key, tensor in head.state_dict().items():
        native = key.removeprefix("layers.")
        state["model.dfly_layers." + native] = tensor
    embed, lm = nn.Embedding(23,16).bfloat16(), nn.Linear(16,23,bias=False).bfloat16()
    engine = NS(model_name="hy4-a49b", has_linear_attention_state=False,
                dtype=torch.bfloat16, device="cpu", target_embed_tokens=embed,
                target_lm_head=lambda hidden: lm(hidden).float(),
                target_kv_provider=lambda *args, **kwargs: None, dfly_state_dict=state)
    algorithm = HyV4DflyAlgorithm(cfg=cfg)
    algorithm.load(engine)
    assert algorithm.capability.max_draft_k == 6
    assert algorithm.target_lm_head(torch.ones(2,16,dtype=torch.bfloat16)).shape == (2,23)
    for key, value in head.state_dict().items():
        torch.testing.assert_close(algorithm.head.state_dict()[key], value)
