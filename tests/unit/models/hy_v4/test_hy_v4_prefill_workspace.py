"""HY4 prefill workspace, exact SwiGLU math, and activation lifetimes."""

import ast
import json
import logging
import math
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn
from torch.overrides import TorchFunctionMode

from batchgen.config.max_model_len import resolve_max_model_len
from batchgen.models.hy.hy_v4 import hy_v4_initializer as init_mod
from batchgen.models.hy.hy_v4.config import HyV4Config, load_checkpoint_config
from batchgen.models.hy.hy_v4.hy_v4_initializer import (
    hy4_prefill_prefix_pool_workspace_bytes,
)
from batchgen.models.hy.hy_v4.model import (
    HyV4HCPre,
    HyV4MLP,
    HyV4MoE,
    HyV4RMSNorm,
    hc_prepare_input,
    hy4_hc_post,
    hy4_layer_body,
)
from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.prefix_reuse.pool import pool_pages_from_budget

_WORKER_PATH = Path(__file__).resolve().parents[4] / "batchgen/worker/engine/batchgen_worker.py"


def _load_worker_arg_types():
    nodes = ast.parse(_WORKER_PATH.read_text()).body
    selected = [
        node for node in nodes
        if isinstance(node, ast.ClassDef)
        and node.name in {"InputArguments", "BatchGenWorkerArgs"}
    ]
    assert len(selected) == 2
    scope = {
        "__name__": __name__,
        "dataclass": dataclass,
        "Optional": Optional,
        "Dict": Dict,
        "List": List,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(_WORKER_PATH), "exec"), scope)
    return scope["BatchGenWorkerArgs"], scope["InputArguments"]


def _load_initialize_core_components(extra_globals):
    tree = ast.parse(_WORKER_PATH.read_text())
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "BatchGenWorker"
    )
    fn = next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "_initialize_core_components"
    )
    scope = {"__name__": __name__, **extra_globals}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(_WORKER_PATH), "exec"), scope)
    return scope["_initialize_core_components"]


@pytest.mark.parametrize("prefill_tp", [2, 8])
@pytest.mark.parametrize("prefill_mode", ["resident_ep", "streamed"])
def test_planner_reserves_model_derived_chunk_workspace(
    checkpoint, monkeypatch, prefill_tp, prefill_mode,
):
    directory, _, _ = checkpoint
    config_path = directory / "config.json"
    raw = json.loads(config_path.read_text())
    raw["text_config"].update(
        num_attention_heads=8, n_routed_experts=8, num_local_experts=8,
    )
    config_path.write_text(json.dumps(raw))

    class ShapeOnlyServer:
        def __init__(self, directory, config, *, load_dfly=False):
            self.load_dfly = load_dfly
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
    expected = hy4_prefill_prefix_pool_workspace_bytes(
        load_checkpoint_config(directory), prefill_tp, prefill_moe_ep=8,
    )
    assert batching.prefill_prefix_pool_workspace_bytes == expected


def test_hy4_a49b_workspace_derivation_and_pool_budget_scaling():
    cfg = HyV4Config()
    ws_tp8 = hy4_prefill_prefix_pool_workspace_bytes(cfg, prefill_attn_tp=8, prefill_moe_ep=32)
    ws_tp4 = hy4_prefill_prefix_pool_workspace_bytes(cfg, prefill_attn_tp=4, prefill_moe_ep=32)
    ws_tp2 = hy4_prefill_prefix_pool_workspace_bytes(cfg, prefill_attn_tp=2, prefill_moe_ep=32)
    ws_tp1 = hy4_prefill_prefix_pool_workspace_bytes(cfg, prefill_attn_tp=1, prefill_moe_ep=32)
    assert ws_tp8 == 16 * (1024 ** 3)
    assert ws_tp1 > ws_tp2 > ws_tp4 > ws_tp8

    # Pool page sizing strictly shrinks when workspace increases from 11 GiB to 16 GiB.
    free_bytes = 32_138_788_864  # observed free bytes before prefix pool allocation
    page_bytes = 6_094_848       # 256-token HY4 MLA + DSA indexer page
    pages_old = pool_pages_from_budget(free_bytes, 11 * (1024 ** 3), page_bytes)
    pages_new = pool_pages_from_budget(free_bytes, ws_tp8, page_bytes)
    assert pages_old == 3335
    assert pages_new == 2454
    assert pages_new < pages_old


@pytest.mark.parametrize("prefill_tp", [None, 1])
def test_planner_rejects_prefix_cache_without_packed_prefill_via_worker_startup(
    checkpoint, monkeypatch, prefill_tp,
):
    """Run real BatchGenWorker._initialize_core_components -> InputArguments -> HyV4Initializer."""
    directory, _, _ = checkpoint
    config_path = directory / "config.json"
    raw = json.loads(config_path.read_text())
    raw["text_config"].update(
        num_attention_heads=8, n_routed_experts=8, num_local_experts=8,
    )
    config_path.write_text(json.dumps(raw))

    class ShapeOnlyServer:
        def __init__(self, directory, config, *, load_dfly=False):
            self.load_dfly = load_dfly
            self.skeleton = None
            self.skeleton_state_dict = {}

        def get_weights(self, key):
            return {"weight": torch.empty(4, 4, dtype=torch.bfloat16)}

    monkeypatch.setattr(init_mod, "HyV4ParameterServer", ShapeOnlyServer)
    BatchGenWorkerArgs, InputArguments = _load_worker_arg_types()

    def _run_startup(attn_tp):
        wargs = BatchGenWorkerArgs(
            local_rank=0, global_rank=0, world_size=8, local_world_size=8,
            nnode_rank=0, nnodes=1, dist_init_addr="127.0.0.1:12345",
            model_name="tencent/Hy4", hf_cache_dir=None, cache_dir=str(directory),
            converted_ckpt_dir=None, host_kv_cache_size=1,
            global_host_kv_cache_size_gb=1, shm_name=None, tensor_meta_shm_name=None,
            enable_hugetlbfs=False, weight_byte_size=0, skeleton_state_dict_file=None,
            device=0, kv_dtype="bfloat16", gpu_arch="hopper",
            enable_prefix_cache=True,
            prefill_attention_tp=attn_tp,
            prefill_moe_mode="streamed",
        )
        worker = Mock(
            args=wargs, huggingface_ckpt_name="tencent/Hy4",
            rank=0, max_input_length=128, max_decoding_length=16,
            skeleton_state_dict=None, host_paged_kv_worker_view=None,
            _spec_settings=None,
        )
        for name, value in vars(wargs).items():
            setattr(worker, name, value)

        captured_init = []

        class CapturingHyV4Initializer(init_mod.HyV4Initializer):
            def __init__(self, inputs):
                super().__init__(inputs)
                captured_init.append(self)

            def Init(self, weights):
                raise RuntimeError("STOP_AFTER_INIT_PLANNER")

        initialize = _load_initialize_core_components({
            "logging": logging, "math": math, "torch": torch,
            "config_torch_module_initializer": Mock(),
            "load_model_config": lambda name: SimpleNamespace(max_position_embeddings=4096),
            "resolve_max_model_len": resolve_max_model_len,
            "load_model_tokenizer": lambda name: SimpleNamespace(eos_token_id=2),
            "reset_query_book": Mock(),
            "get_model_initializer": lambda name: CapturingHyV4Initializer,
            "InputArguments": InputArguments,
            "require_layer_truncation_applied": Mock(), "_WeightPasses": Mock(),
            "DualHostKVCoordinator": type("DualHostKVCoordinator", (), {}),
            "require_cuda_graph_flag_supported": Mock(),
            "any_cuda_graph_requested": Mock(return_value=False),
            "get_model_parallel_strategy_manager": lambda name: Mock(),
            "verify_manager_model_hooks": Mock(),
        })
        initialize(worker, 1)
        return captured_init[0]

    # Default TP=None and explicit TP=1 streamed must fail fast before Init().
    with pytest.raises(UnsupportedLayoutError, match="enable-prefix-cache"):
        _run_startup(prefill_tp)

    # Valid packed-prefill layout (TP=8) passes planner and reaches Init().
    with pytest.raises(RuntimeError, match="STOP_AFTER_INIT_PLANNER"):
        _run_startup(8)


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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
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


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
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


@torch.no_grad()
def test_dense_mlp_swiglu_reduces_peak_live_activation_bytes():
    """Verify sequential in-place SwiGLU holds strictly fewer live bytes than eager."""
    torch.manual_seed(41)
    cfg = HyV4Config(
        hidden_size=64,
        intermediate_size=256,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_local_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=2,
        hc_mult=4,
    )
    mlp = HyV4MLP(cfg).to(torch.bfloat16)
    x = torch.randn(512, cfg.hidden_size, dtype=torch.bfloat16)
    param_ids = {id(p) for p in mlp.parameters()} | {id(x)}

    def measure_peak_live_bytes(fn):
        live: list[tuple[weakref.ref, int]] = []
        peak = 0

        class Tracker(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                nonlocal peak
                out = func(*args, **(kwargs or {}))
                if isinstance(out, torch.Tensor) and id(out) not in param_ids:
                    nbytes = out.numel() * out.element_size()
                    live.append((weakref.ref(out), nbytes))
                # Prune dead refs and compute live bytes across distinct storages.
                alive = []
                seen_storages = set()
                cur = 0
                for ref, nb in live:
                    t = ref()
                    if t is not None:
                        alive.append((ref, nb))
                        ptr = t.untyped_storage().data_ptr()
                        if ptr not in seen_storages:
                            seen_storages.add(ptr)
                            cur += t.untyped_storage().nbytes()
                live[:] = alive
                if cur > peak:
                    peak = cur
                return out

        with Tracker():
            res = fn()
        del res
        return peak

    def eager_baseline():
        gate = F.silu(mlp.gate_proj(x).float())
        up = mlp.up_proj(x).float()
        return mlp.down_proj((gate * up).to(x.dtype))

    peak_eager = measure_peak_live_bytes(eager_baseline)
    peak_sequential = measure_peak_live_bytes(lambda: mlp(x))
    # Eager holds gate_fp32 + silu_fp32 + up_fp32 + prod_fp32 concurrently;
    # sequential holds at most gate_fp32 + up_bf16 (saving >= 2x FP32 intermediate).
    fp32_inter_bytes = 512 * cfg.intermediate_size * 4
    assert peak_eager - peak_sequential >= fp32_inter_bytes
