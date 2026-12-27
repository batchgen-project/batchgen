"""CPU regression tests for Kimi's phase-owned FP32 derived weights."""

import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from batchgen.models.moonshotai.kimi_linear import block_residual
from batchgen.contracts.phase_lifecycle import PhaseEnterContext, PhaseKey


SOURCE = Path(__file__).resolve().parents[2] / "batchgen/models/moonshotai/kimi_linear"
PREFILL = PhaseKey("prefill", "streamed")
DECODE = PhaseKey("decode", None)
CTX = PhaseEnterContext(comm=object(), max_num_seq=2)


def _load_classes(filename, names, namespace):
    """Run the production Python methods without importing FLA or CUDA."""
    path = SOURCE / filename
    tree = ast.parse(path.read_text())
    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    assert {node.name for node in classes} == set(names)
    tree.body = ast.parse("from __future__ import annotations").body + classes
    exec(compile(tree, str(path), "exec"), namespace)


@pytest.fixture
def phase_model():
    model_ns = vars(block_residual).copy()
    model_ns.update(nn=nn, F=F, Optional=Optional)
    _load_classes("model.py", {"KimiMoEGate", "KimiLinearModel"}, model_ns)
    model_cls = model_ns["KimiLinearModel"]
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.use_attn_residuals = True
    config = SimpleNamespace(
        num_experts_per_tok=2, n_routed_experts=4, routed_scaling_factor=1.0,
        scoring_func="sigmoid", norm_topk_prob=True, hidden_size=8,
    )

    def residual_pair():
        proj = nn.Linear(8, 1, bias=False, dtype=torch.bfloat16)
        norm = nn.Module()
        norm.weight = nn.Parameter(torch.empty(8, dtype=torch.bfloat16))
        norm.variance_epsilon = 1e-5
        return proj, norm

    model.layers = nn.ModuleList()
    pairs, gates = [], []
    for _ in range(2):
        layer = nn.Module()
        layer.use_attn_residuals = True
        layer.self_attention_res_proj, layer.self_attention_res_norm = residual_pair()
        layer.mlp_res_proj, layer.mlp_res_norm = residual_pair()
        layer.block_sparse_moe = nn.Module()
        layer.block_sparse_moe.gate = model_ns["KimiMoEGate"](config).bfloat16()
        model.layers.append(layer)
        pairs.extend([
            (layer.self_attention_res_proj, layer.self_attention_res_norm),
            (layer.mlp_res_proj, layer.mlp_res_norm),
        ])
        gates.append(layer.block_sparse_moe.gate)
    model.output_attn_res_proj, model.output_attn_res_norm = residual_pair()
    pairs.append((model.output_attn_res_proj, model.output_attn_res_norm))
    return model, pairs, gates


@pytest.fixture
def activate(monkeypatch, phase_model):
    """Keep the actual activate/configure entry paths and stub their I/O."""
    import logging
    import time

    path = SOURCE / "Parallel_Strategy_Manager.py"
    tree = ast.parse(path.read_text())
    psm_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name == "KimiLinearParallelStrategyManager"
    )
    method_names = {
        "phase_enter", "activate_prefill", "activate_decoding",
        "configure_prefill", "configure_decoding", "_enter_prefill",
        "_enter_decoding", "_require_built_model", "_bind_dsa_query_projections",
    }
    tree.body = [psm_class]
    psm_class.bases = []
    psm_class.body = [
        node for node in psm_class.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    namespace = dict(
        torch=torch, logging=logging, time=time,
        PhaseKey=PhaseKey, PhaseEnterContext=PhaseEnterContext,
        BlockResidualCarrier=SimpleNamespace(reset=lambda: None),
        AttnWrapperBase=object(), KimiLinearExpertWrapper=object(),
        phase_state=SimpleNamespace(bind_phase=lambda *args, **kwargs: None),
    )
    exec(compile(tree, str(path), "exec"), namespace)
    psm = namespace[psm_class.name]()
    psm.model = None
    psm.loaded_model_config = SimpleNamespace()
    psm._dcp_replicate_q_proj = False
    psm._dp8_prefill = False
    psm._dp8_pool = None
    psm.prefill_instance = psm.decode_instance = None
    psm._is_k3 = psm._stream_all_modules = psm._distributed_weight_sharded = False
    psm.world_size = 1
    psm.global_rank = 0

    def no_op(*args, **kwargs):
        pass

    def build():
        psm.model = SimpleNamespace(model=phase_model[0])

    def publish(phase):
        instance = (psm.model, psm.weight_copy_task)
        setattr(psm, f"{phase}_instance", instance)
        return instance

    for name in (
        "_release_streamed_sp8_prefill", "_set_resident_ep_prefill_enabled",
        "_log_phase_activation", "_init_decode_graph",
    ):
        monkeypatch.setattr(psm, name, no_op, raising=False)
    for name in (
        "prefill_uses_resident_ep", "prefill_uses_streamed_sp8", "_decode_moe_is_resident",
    ):
        monkeypatch.setattr(psm, name, lambda: False, raising=False)
    psm._build_model = build
    psm._build_weight_copy_task = dict
    psm._publish_prefill_instance = lambda: publish("prefill")
    psm._publish_decode_instance = lambda: publish("decode")
    return lambda key: psm.phase_enter(key, CTX)


@torch.no_grad()
def _install_weights(pairs, gates, seed, *, replace=False):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for module in [part for pair in pairs for part in pair] + gates:
        value = torch.randn(module.weight.shape, generator=generator).bfloat16()
        if replace:
            module.weight = nn.Parameter(value)
        else:
            module.weight.copy_(value)


def test_decode_steps_do_not_recast_weights(monkeypatch, phase_model, activate):
    _, pairs, gates = phase_model
    _install_weights(pairs, gates, seed=0)
    activation = torch.arange(8, dtype=torch.bfloat16).reshape(1, 8)
    bank = -activation.unsqueeze(1)
    expected_logits = [F.linear(activation.float(), gate.weight.float()) for gate in gates]
    counts = dict(fold=0, router_weight=0, router_activation=0)
    original_float = torch.Tensor.float
    original_type = torch.Tensor.type
    fold_storage = {
        module.weight.data_ptr() for pair in pairs for module in pair
    }
    router_storage = {gate.weight.data_ptr() for gate in gates}

    def track_float(tensor, *args, **kwargs):
        if tensor.data_ptr() in fold_storage:
            counts["fold"] += 1
        return original_float(tensor, *args, **kwargs)

    def track_type(tensor, dtype, *args, **kwargs):
        if dtype == torch.float32:
            if tensor.data_ptr() in router_storage:
                counts["router_weight"] += 1
            elif tensor is activation:
                counts["router_activation"] += 1
        return original_type(tensor, dtype, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "float", track_float)
    monkeypatch.setattr(torch.Tensor, "type", track_type)
    with torch.inference_mode():
        activate(DECODE)
        for _ in range(3):
            counts.update(fold=0, router_weight=0, router_activation=0)
            for proj, norm in pairs:
                block_residual.apply_attn_res(activation, bank, proj, norm)
            for gate, expected in zip(gates, expected_logits):
                assert torch.equal(gate.router_logits(activation), expected)
            assert counts == dict(fold=0, router_weight=0, router_activation=2)


@pytest.mark.parametrize("first,second", [(PREFILL, DECODE), (DECODE, PREFILL)])
def test_phase_entry_refreshes_reloaded_weights_in_place(
    first, second, phase_model, activate
):
    _, pairs, gates = phase_model
    _install_weights(pairs, gates, seed=0)

    with torch.inference_mode():
        for seed, phase in enumerate((first, second, first, second), start=1):
            _install_weights(pairs, gates, seed, replace=seed % 2 == 0)
            activate(phase)
            folds = [getattr(norm, "_attn_res_score_weight_fp32", None) for _, norm in pairs]
            weights = [getattr(gate, "_router_weight_fp32", None) for gate in gates]
            assert all(tensor is not None for tensor in folds + weights), (
                "phase entry must install both derived weight caches"
            )
            for fold, (proj, norm) in zip(folds, pairs):
                assert torch.equal(fold, norm.weight.float() * proj.weight.squeeze(0).float())
            for weight, gate in zip(weights, gates):
                assert torch.equal(weight, gate.weight.type(torch.float32))
            pointers = [tensor.data_ptr() for tensor in folds + weights]
            if seed == 1:
                initial_pointers = pointers
            else:
                assert pointers == initial_pointers
