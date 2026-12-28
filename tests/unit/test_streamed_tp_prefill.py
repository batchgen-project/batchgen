"""Tensor-parallel streamed prefill MoE: ring-slot operands, their validation,
the buffer's scheme, and the per-rank copy plan the engine executes.

CPU only. The copy plan is built from the analytic form of the traced store
windows (measured on the native K3 geometry with tp_from_ep_gather_maps):
gate/up weights and scales one contiguous run per rank, the down weight K rows
of n/2 bytes at pitch N/2, its scales K/128 tile rows at pitch 128*N/32.
"""

from types import SimpleNamespace

import pytest
import torch

from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_layout import (
    K3QuantContractError,
    ROUTED_EXPERT_TP_OPERANDS,
    routed_expert_module_shapes,
    routed_expert_tp_module_shapes,
    validate_routed_expert_slot,
)
from batchgen.ops.moe.expert_layout_device import ByteWindow

N, K, TP = 3072, 3584, 8


def _nbytes(shapes):
    total = 0
    for shape in shapes.values():
        count = 1
        for dim in shape:
            count *= int(dim)
        total += count
    return total


def test_a_tp_slot_holds_exactly_one_eighth_of_an_expert():
    whole = _nbytes(routed_expert_module_shapes(N, K))
    tp = routed_expert_tp_module_shapes(N, K, TP)
    assert set(tp) == set(ROUTED_EXPERT_TP_OPERANDS)
    assert _nbytes(tp) * TP == whole == 17_547_264
    assert tp["gemm1.packed"] == [768, 1792]
    assert tp["gemm2.packed"] == [3584, 192]


def test_a_slice_that_splits_a_scale_group_is_refused():
    with pytest.raises(K3QuantContractError, match="scale groups"):
        routed_expert_tp_module_shapes(N, K, 7)


def test_the_slot_validator_checks_tp_operands():
    shapes = routed_expert_tp_module_shapes(N, K, TP)
    weights = {
        name: torch.empty(shape, dtype=torch.uint8) for name, shape in shapes.items()
    }
    validate_routed_expert_slot("routed_expert_0_0", weights, shapes)
    bad = dict(shapes, **{"gemm2.scale": [shapes["gemm2.scale"][0] - 1]})
    weights["gemm2.scale"] = torch.empty(bad["gemm2.scale"], dtype=torch.uint8)
    with pytest.raises(K3QuantContractError, match="gemm2"):
        validate_routed_expert_slot("routed_expert_0_0", weights, bad)


def _analytic_windows(n_full, k, rank, size, device=None):
    n = n_full // size
    g1, g1s = 2 * n * (k // 2), 2 * n * (k // 32)
    tiles = k // 128
    s_row = 128 * (n // 32)
    return {
        "g1_packed": ByteWindow(rank * g1, 1, g1, g1),
        "g1_scale": ByteWindow(rank * g1s, 1, g1s, g1s),
        "g2_packed": ByteWindow(rank * (n // 2), k, n_full // 2, n // 2),
        "g2_scale": ByteWindow(rank * s_row, tiles, s_row * size, s_row),
    }


def _plan_for_rank(monkeypatch, rank):
    import ast
    from pathlib import Path

    import batchgen.ops.moe.fused_moe_mxfp4_flashinfer as flash

    monkeypatch.setattr(flash, "_rank_windows", _analytic_windows)
    path = Path("batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py")
    cls = next(
        node for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.ClassDef)
        and node.name == "KimiLinearParallelStrategyManager"
    )
    method = next(
        node for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_install_routed_expert_copy_plan"
    )
    namespace = {"logging": __import__("logging")}
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    recorded = {}
    manager = SimpleNamespace(
        loaded_model_config=SimpleNamespace(
            moe_intermediate_size=N, routed_expert_hidden_size=K),
        _streamed_expert_group_rank=rank,
        _streamed_expert_group_size=TP,
        engine_config=SimpleNamespace(
            Basic_Config=SimpleNamespace(device_torch=torch.device("cpu"))),
        global_rank=rank,
        core_engine=SimpleNamespace(
            set_module_copy_plan=lambda kind, entries: recorded.update(
                {kind: entries})),
    )
    namespace["_install_routed_expert_copy_plan"](manager)
    return recorded["routed_expert"]


@pytest.mark.parametrize("rank, gate_up_src, gate_up_base", [
    (0, "w3", 0), (3, "w3", 3 * 768 * 1792),
    (4, "w1", 0), (7, "w1", 3 * 768 * 1792),
])
def test_the_copy_plan_reads_one_in_order_window_per_operand(
    monkeypatch, rank, gate_up_src, gate_up_base
):
    plan = {entry[0]: entry[1:] for entry in _plan_for_rank(monkeypatch, rank)}
    assert set(plan) == set(ROUTED_EXPERT_TP_OPERANDS)
    # Gate/up: one contiguous run inside the up (w3) or gate (w1) container.
    assert plan["gemm1.packed"] == (
        gate_up_src + ".weight_packed", gate_up_base, 1, 768 * 1792, 768 * 1792)
    assert plan["gemm1.scale"][0] == gate_up_src + ".weight_scale"
    # Down weight: K rows of n/2 bytes at pitch N/2, this rank's column block.
    assert plan["gemm2.packed"] == ("w2.weight_packed", rank * 192, 3584, 1536, 192)
    assert plan["gemm2.scale"] == (
        "w2.weight_scale", rank * 1536, 28, 1536 * TP, 1536)
    # Every window carries exactly the slot's bytes.
    shapes = routed_expert_tp_module_shapes(N, K, TP)
    for dst, (_, _, rows, _, row_len) in plan.items():
        assert rows * row_len == _nbytes({dst: shapes[dst]})


def test_the_tp_buffer_holds_every_expert_and_needs_the_native_store(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear.k3 import streamed_sp8_mxfp4 as sp8

    monkeypatch.setattr(sp8.torch.cuda, "Stream", lambda device=None: object())
    monkeypatch.setattr(sp8.torch.cuda, "Event", lambda *a, **k: object())
    common = dict(
        core_engine=None, device=torch.device("cpu"), tp_group=None, tp_rank=3,
        tp_size=TP, num_experts=896, intermediate_size=N, latent_size=K,
        acquire_batch_size=4, moe_top_k=16, moe_tune_max_tokens=8192,
    )
    buffer = sp8.StreamedSP8LayerBuffer(
        expert_weight_layout="shuffled", scheme="tp", **common)
    assert (buffer.experts_per_rank, buffer.expert_start) == (896, 0)
    assert buffer.shapes == routed_expert_tp_module_shapes(N, K, TP)
    ep = sp8.StreamedSP8LayerBuffer(expert_weight_layout="shuffled", **common)
    assert (ep.experts_per_rank, ep.expert_start) == (112, 336)
    with pytest.raises(ValueError, match="native FP4"):
        sp8.StreamedSP8LayerBuffer(
            expert_weight_layout="marlin", scheme="tp", **common)
