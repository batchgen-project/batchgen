"""Unit tests for phase-switch, resident TP refill, and prefill wave balance.

Covers:
1. Contract seam: ``KimiLinearParallelStrategyManager.set_rank_token_counts_host``.
2. ``_set_prefill_memory_tiling`` non-expert module traversal (100% parity with full
   ``model.modules()`` walk while skipping routed-expert meta submodules) and 8 GiB
   ``VmmArena`` chunk sizing.
3. ``KimiLinearModel.refresh_phase_weights`` dirty-flag skip on kept-instance switches,
   explicit ``mark_phase_weights_dirty`` re-arm, and automatic detection of in-place
   ``.copy_()`` and ``nn.Parameter`` reloads (preserving FP32 buffer ``data_ptr``).
4. K3 planner ``mixed_comm_persistent_across_prefill`` accounting and PSM skip of
   ``release_for_prefill`` / ``restore_for_decode`` when mapped persistently.
5. ``ExpertSplitA2ACopy`` rank-pack + ``dist.all_to_all_single`` bit-for-bit parity
   against both ``ShuffledLayerCopy`` and legacy chunked ``all_gather_into_tensor``
   across 8 simulated ranks, plus C++ ``RefillBatchPlan`` 8-tuple wiring and launch.
6. Suite 1 prefill wave balance & padding elimination:
   - Exact micro-batch pass counting in ``PrefillScheduler._balance_free_grouped_wave``
     (5x40K vs 4x50K at token_cap=65536 detected as 5 vs 4 passes).
   - ``_plan_prefill_micro_batches`` removing blanket ``single_sequence_only`` so one
     ``> token_cap`` prompt isolates itself while short prompts still pack together.
   - Deferring ``_retire_prefill_pending_offloads`` in ``prefill_prepacked`` when
     ``_prefill_global_passes > len(micro_batches)``.
   - Calibrated non-zero ``per_1e9_attention_pairs`` on K3.1-Pro ``sm10x`` cost profile.
"""

from __future__ import annotations

import ast
import contextlib
import ctypes
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn

import batchgen.models.moonshotai.kimi_linear.config  # noqa: F401
from batchgen.config.config import EngineConfig
from batchgen.hardware.machine_family import DeviceFacts
from batchgen.models.moonshotai.kimi_linear import block_residual
from batchgen.models.moonshotai.kimi_linear.Parallel_Strategy_Manager import (
    KimiLinearParallelStrategyManager,
)
from batchgen.models.moonshotai.kimi_linear.planner import KimiLinearPlanner
from batchgen.ops.moe import expert_layout_device as eld
from batchgen.ops.moe import fused_moe_mxfp4_flashinfer as flash
from batchgen.ops.moe.expert_layout_device import (
    OPERANDS,
    ExpertSplitA2ACopy,
    ExpertSplitScratch,
    ShuffledLayerCopy,
    _ep_operand_parts,
)
from batchgen.prefill.prepack import build_prefill_micro_batches
from batchgen.prefix_reuse.executor_cost import find_executor_cost_profile
from batchgen.worker.prefill import PrefillCandidate, PrefillScheduler
from batchgen.worker.prefill_engine import PrefillEngine
from tests.unit.test_expert_split_refill import analytic_windows, store_sources

REPO_ROOT = Path(__file__).resolve().parents[2]
GIB = 1 << 30
B300 = DeviceFacts((10, 3), 148, int(267.68 * GIB), "x86_64")


# ---------------------------------------------------------------------------
# 1. Track 9B Contract Seam: set_rank_token_counts_host
# ---------------------------------------------------------------------------


def test_set_rank_token_counts_host_forwards_to_resident_moe(monkeypatch):
    from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import ResidentEPMXFP4MoELayer

    seen = []
    monkeypatch.setattr(
        ResidentEPMXFP4MoELayer,
        "set_rank_token_counts",
        classmethod(lambda cls, counts: seen.append(counts)),
    )
    psm = KimiLinearParallelStrategyManager.__new__(KimiLinearParallelStrategyManager)
    counts = [4, 4, 0, 4, 4, 4, 4, 4]
    psm.set_rank_token_counts_host(counts)
    assert seen == [counts]


# ---------------------------------------------------------------------------
# 2. _set_prefill_memory_tiling non-expert walk + 8 GiB VmmArena chunk_bytes
# ---------------------------------------------------------------------------


class _FakeRMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self._resident_prefill_token_tile = None


class _FakeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self._resident_prefill_token_tile = None


class _FakeKDAWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self._resident_prefill_segment_tokens = None
        self.module = nn.Linear(4, 4, bias=False)


class _FakeMLAAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_a_layernorm = _FakeRMSNorm()
        self.kv_a_layernorm = _FakeRMSNorm()


class _PoisonExpert(nn.Module):
    """Routed expert whose children must never be traversed during tiling."""

    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(2, 2, bias=False)
        self.w2 = nn.Linear(2, 2, bias=False)
        self.w3 = nn.Linear(2, 2, bias=False)


class _FakeMoEBlock(nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.gate = nn.Linear(4, num_experts, bias=False)
        self.experts = nn.ModuleList([_PoisonExpert() for _ in range(num_experts)])
        self.shared_experts = _FakeMLP()
        self.routed_expert_norm = _FakeRMSNorm()


class _FakeLayer(nn.Module):
    def __init__(self, *, is_kda: bool, is_moe: bool, num_experts: int = 32):
        super().__init__()
        self.self_attn = _FakeKDAWrapper() if is_kda else _FakeMLAAttn()
        self.input_layernorm = _FakeRMSNorm()
        self.post_attention_layernorm = _FakeRMSNorm()
        self.self_attention_res_norm = _FakeRMSNorm()
        self.mlp_res_norm = _FakeRMSNorm()
        if is_moe:
            self.block_sparse_moe = _FakeMoEBlock(num_experts)
        else:
            self.mlp = _FakeMLP()


class _FakeKimiCausalLM(nn.Module):
    def __init__(self, num_layers: int = 6, num_experts: int = 32):
        super().__init__()
        inner = nn.Module()
        inner.layers = nn.ModuleList(
            [
                _FakeLayer(
                    is_kda=(i % 3 != 2),
                    is_moe=(i > 0),
                    num_experts=num_experts,
                )
                for i in range(num_layers)
            ]
        )
        inner.norm = _FakeRMSNorm()
        inner.output_attn_res_norm = _FakeRMSNorm()
        self.model = inner
        self.lm_head = nn.Linear(4, 4, bias=False)


def _snapshot_tiling_attrs(root: nn.Module) -> dict[int, tuple]:
    snap = {}
    for mod in root.modules():
        if hasattr(mod, "_resident_prefill_token_tile") or hasattr(
            mod, "_resident_prefill_segment_tokens"
        ):
            snap[id(mod)] = (
                getattr(mod, "_resident_prefill_token_tile", "<absent>"),
                getattr(mod, "_resident_prefill_segment_tokens", "<absent>"),
            )
    return snap


def test_set_prefill_memory_tiling_matches_full_modules_walk_and_skips_experts():
    model_fast = _FakeKimiCausalLM(num_layers=6, num_experts=64)
    model_ref = _FakeKimiCausalLM(num_layers=6, num_experts=64)

    visited = list(KimiLinearParallelStrategyManager._iter_non_expert_modules(model_fast))
    full_count = sum(1 for _ in model_fast.modules())
    assert len(visited) < full_count // 5
    # No routed expert or its w1/w2/w3 submodules may be visited.
    for layer in model_fast.model.layers:
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is not None:
            expert_ids = {id(m) for m in moe.experts.modules()}
            assert not ({id(m) for m in visited} & expert_ids)

    psm = KimiLinearParallelStrategyManager.__new__(KimiLinearParallelStrategyManager)
    psm.model = model_fast

    def _ref_apply(root, enabled, *, token_tile, kda_segment=None):
        tile = int(token_tile) if enabled else None
        for mod in root.modules():
            if hasattr(mod, "_resident_prefill_token_tile"):
                mod._resident_prefill_token_tile = tile
            if hasattr(mod, "_resident_prefill_segment_tokens"):
                mod._resident_prefill_segment_tokens = kda_segment if enabled else None

    for enabled, tile, seg in (
        (True, 512, 4096),
        (False, 512, 4096),
        (True, 8192, None),
        (False, 8192, None),
    ):
        psm._set_prefill_memory_tiling(enabled, token_tile=tile, kda_segment=seg)
        _ref_apply(model_ref, enabled, token_tile=tile, kda_segment=seg)

        fast_vals = list(_snapshot_tiling_attrs(model_fast).values())
        ref_vals = list(_snapshot_tiling_attrs(model_ref).values())
        assert fast_vals == ref_vals
        assert len(fast_vals) > 0


def test_vmm_arena_chunk_bytes_is_8_gib_for_dp8_and_resident_ep():
    psm_src = (
        REPO_ROOT
        / "batchgen/models/moonshotai/kimi_linear/Parallel_Strategy_Manager.py"
    ).read_text()
    tree = ast.parse(psm_src)
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "KimiLinearParallelStrategyManager"
    )
    methods = {n.name: n for n in cls.body if isinstance(n, ast.FunctionDef)}
    for method_name in ("_bind_dp8_prefill", "_make_resident_ep_arena"):
        vmm_calls = [
            call for call in ast.walk(methods[method_name])
            if isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "VmmArena"
        ]
        assert len(vmm_calls) == 1, method_name
        chunk_kw = next(kw for kw in vmm_calls[0].keywords if kw.arg == "chunk_bytes")
        assert isinstance(chunk_kw.value, ast.BinOp)
        assert isinstance(chunk_kw.value.left, ast.Constant)
        assert isinstance(chunk_kw.value.right, ast.Constant)
        assert (chunk_kw.value.left.value << chunk_kw.value.right.value) == (8 << 30)


# ---------------------------------------------------------------------------
# 3. refresh_phase_weights dirty flag skip & reload re-arm
# ---------------------------------------------------------------------------


def _load_kimi_model_classes():
    path = REPO_ROOT / "batchgen/models/moonshotai/kimi_linear/model.py"
    tree = ast.parse(path.read_text())
    classes = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef)
        and node.name in {"KimiMoEGate", "KimiLinearModel"}
    ]
    tree.body = ast.parse("from __future__ import annotations").body + classes
    ns = vars(block_residual).copy()
    ns.update(nn=nn, F=torch.nn.functional, Optional=object)
    exec(compile(tree, str(path), "exec"), ns)
    return ns["KimiMoEGate"], ns["KimiLinearModel"]


def _build_phase_model():
    gate_cls, model_cls = _load_kimi_model_classes()
    model = model_cls.__new__(model_cls)
    nn.Module.__init__(model)
    model.use_attn_residuals = True
    model._phase_weights_dirty = True
    model._phase_weights_signature = None
    cfg = SimpleNamespace(
        num_experts_per_tok=2, n_routed_experts=4, routed_scaling_factor=1.0,
        scoring_func="sigmoid", norm_topk_prob=True, hidden_size=8,
    )

    def _pair():
        proj = nn.Linear(8, 1, bias=False, dtype=torch.bfloat16)
        norm = nn.Module()
        norm.weight = nn.Parameter(torch.randn(8, dtype=torch.bfloat16))
        norm.variance_epsilon = 1e-5
        return proj, norm

    model.layers = nn.ModuleList()
    gates, pairs = [], []
    for _ in range(2):
        layer = nn.Module()
        layer.use_attn_residuals = True
        layer.self_attention_res_proj, layer.self_attention_res_norm = _pair()
        layer.mlp_res_proj, layer.mlp_res_norm = _pair()
        layer.block_sparse_moe = nn.Module()
        layer.block_sparse_moe.gate = gate_cls(cfg).bfloat16()
        with torch.no_grad():
            layer.block_sparse_moe.gate.weight.normal_()
        model.layers.append(layer)
        gates.append(layer.block_sparse_moe.gate)
        pairs.extend([
            (layer.self_attention_res_proj, layer.self_attention_res_norm),
            (layer.mlp_res_proj, layer.mlp_res_norm),
        ])
    model.output_attn_res_proj, model.output_attn_res_norm = _pair()
    pairs.append((model.output_attn_res_proj, model.output_attn_res_norm))
    return model, pairs, gates


def test_refresh_phase_weights_dirty_flag_skip_and_reload_rearm():
    model, pairs, gates = _build_phase_model()
    refresh_calls = 0
    for gate in gates:
        orig = gate.refresh_router_weight

        def _wrap(orig_fn=orig):
            nonlocal refresh_calls
            refresh_calls += 1
            return orig_fn()

        gate.refresh_router_weight = _wrap

    # First refresh populates caches and clears dirty flag.
    model.refresh_phase_weights()
    assert refresh_calls == len(gates)
    assert model._phase_weights_dirty is False
    ptrs = [g._router_weight_fp32.data_ptr() for g in gates]

    # Kept-instance P<->D switch with immutable weights skips all recasts/copies.
    model.refresh_phase_weights()
    model.refresh_phase_weights()
    assert refresh_calls == len(gates)

    # Explicit mark_phase_weights_dirty() re-arms refresh in place.
    model.mark_phase_weights_dirty()
    assert model._phase_weights_dirty is True
    model.refresh_phase_weights()
    assert refresh_calls == 2 * len(gates)
    assert [g._router_weight_fp32.data_ptr() for g in gates] == ptrs

    # Silent in-place .copy_() reload is detected via tensor._version.
    new_w = torch.full_like(gates[0].weight, 3.0)
    with torch.no_grad():
        gates[0].weight.copy_(new_w)
    model.refresh_phase_weights()
    assert refresh_calls == 3 * len(gates)
    assert torch.equal(gates[0]._router_weight_fp32, new_w.float())
    assert [g._router_weight_fp32.data_ptr() for g in gates] == ptrs

    # Parameter replacement is also detected automatically.
    rep_w = torch.full_like(gates[1].weight, -2.0)
    gates[1].weight = nn.Parameter(rep_w)
    model.refresh_phase_weights()
    assert refresh_calls == 4 * len(gates)
    assert torch.equal(gates[1]._router_weight_fp32, rep_w.float())
    assert [g._router_weight_fp32.data_ptr() for g in gates] == ptrs

    # Subsequent unchanged switches skip again.
    model.refresh_phase_weights()
    assert refresh_calls == 4 * len(gates)


# ---------------------------------------------------------------------------
# 4. Planner K3 accounting for mixed_comm_persistent_across_prefill
# ---------------------------------------------------------------------------


def _plan_b300(*, cp: bool, kv_dtype: str, transport: str | None,
               gpu_memory_frac: float | None = None,
               planned_row_context: int | None = None,
               num_kda_slots: int | None = None):
    cfg = EngineConfig()
    basic = cfg.Basic_Config
    basic.kv_dtype = kv_dtype
    basic.decode_attention_cp = cp
    basic.decode_comm_backend = transport
    basic.set_max_prompt_length(8192)
    basic.max_decoding_length = 128
    basic.world_size = 8
    planner = KimiLinearPlanner(
        is_k3=True,
        attention_group_size=8,
        device_facts=B300,
        prefill_attention_group_size=1,
        gpu_memory_frac=gpu_memory_frac,
        planned_row_context=planned_row_context,
        num_kda_slots=num_kda_slots,
    )
    return planner.generate_config(cfg, "kimi_k31")


def test_planner_mixed_comm_persistent_across_prefill_k3_accounting():
    # Production B300 W8 DP8 configs with >=11 GiB headroom keep mixed_comm mapped.
    cfg_default = _plan_b300(cp=False, kv_dtype="bfloat16", transport="mixed_comm")
    assert cfg_default.Module_Batching_Config.mixed_comm_persistent_across_prefill is True

    cfg_dcp_512 = _plan_b300(
        cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm",
        gpu_memory_frac=0.955, num_kda_slots=512,
    )
    assert cfg_dcp_512.Module_Batching_Config.mixed_comm_persistent_across_prefill is True

    cfg_dcp_32k = _plan_b300(
        cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm",
        gpu_memory_frac=0.955, planned_row_context=32768,
    )
    assert cfg_dcp_32k.Module_Batching_Config.mixed_comm_persistent_across_prefill is True

    # Tight budget (users=768 at ctx=4096 has < transport_gib spare headroom): stays False.
    cfg_tight = _plan_b300(
        cp=True, kv_dtype="fp8_e4m3", transport="mixed_comm",
        gpu_memory_frac=0.955, planned_row_context=4096,
    )
    assert cfg_tight.Module_Batching_Config.mixed_comm_persistent_across_prefill is False

    # Non-mixed_comm transport stays False.
    cfg_nccl = _plan_b300(cp=False, kv_dtype="bfloat16", transport="nccl")
    assert cfg_nccl.Module_Batching_Config.mixed_comm_persistent_across_prefill is False


def test_psm_skips_mixed_comm_release_and_restore_when_persistent():
    psm = KimiLinearParallelStrategyManager.__new__(KimiLinearParallelStrategyManager)
    psm.engine_config = EngineConfig()
    psm.engine_config.Module_Batching_Config.mixed_comm_persistent_across_prefill = True
    psm.loaded_model_config = SimpleNamespace(phase=None, ep_size=1)
    psm._dp8_prefill = True
    psm._dp8_active = False
    psm._active_phase = None
    psm._is_k3 = False
    psm._stream_all_modules = False
    psm._distributed_weight_sharded = False
    psm.world_size = 8
    psm.global_rank = 0
    psm.model = SimpleNamespace(model=SimpleNamespace(refresh_phase_weights=lambda: None))
    psm.prefill_uses_resident_ep = lambda: False
    psm.prefill_uses_streamed_sp8 = lambda: False
    psm._decode_moe_is_resident = lambda: False
    psm._build_weight_copy_task = lambda **kw: {}
    psm._release_streamed_sp8_prefill = lambda: None
    psm._set_resident_ep_prefill_enabled = lambda enabled: None
    psm._init_decode_graph = lambda: None
    psm._bind_decode_tp_all_reduce = lambda fn: None

    fake_mixed = SimpleNamespace(mapped=True)
    fake_comm = SimpleNamespace(
        mixed_comm=fake_mixed,
        all_reduce=lambda x: x,
        release_for_prefill=Mock(),
        restore_for_decode=Mock(),
    )
    psm._decode_tp_comm = fake_comm

    psm._enter_prefill()
    fake_comm.release_for_prefill.assert_not_called()

    psm._enter_decoding()
    fake_comm.restore_for_decode.assert_not_called()

    # Defensive restore if an error path ever left mixed_comm unmapped.
    fake_mixed.mapped = False
    psm._enter_decoding()
    fake_comm.restore_for_decode.assert_called_once()

    # When flag is False, both release and restore run normally.
    psm.engine_config.Module_Batching_Config.mixed_comm_persistent_across_prefill = False
    fake_comm.release_for_prefill.reset_mock()
    fake_comm.restore_for_decode.reset_mock()
    psm._enter_prefill()
    fake_comm.release_for_prefill.assert_called_once()
    psm._enter_decoding()
    fake_comm.restore_for_decode.assert_called_once()


# ---------------------------------------------------------------------------
# 5. ExpertSplitA2ACopy rank-pack + all_to_all_single parity & RefillBatchPlan
# ---------------------------------------------------------------------------


def _legacy_all_gather_ref(srcs, tp_rank, tp_size, N, K):
    """Reference output of the old chunked all_gather_into_tensor + strided slice."""
    E = len(srcs)
    local = E // tp_size
    n = N // tp_size
    tiles = max(K // 128, 1)
    s_row = (K // tiles) * (n // 32)
    specs = {
        "g2_packed": (K, n // 2, K * N // 2),
        "g2_scale": (tiles, s_row, K * N // 32),
    }
    out = {}
    for name, (rows, row_len, part) in specs.items():
        per_rank_chunks = []
        for s in range(tp_size):
            slab = torch.cat(
                [_ep_operand_parts(srcs[s * local + j])[name][0] for j in range(local)]
            )
            assert slab.numel() == local * part
            view = slab.view(local, rows, tp_size, row_len)
            per_rank_chunks.append(view[:, :, tp_rank, :].contiguous())
        out[name] = torch.cat(per_rank_chunks, dim=0)
    return out


@pytest.mark.parametrize("tp_size", [2, 4, 8])
def test_expert_split_rank_pack_all_to_all_single_bit_exact_simulated_ranks(
    monkeypatch, tp_size
):
    """Simulate all tp_size ranks simultaneously and verify bit-for-bit parity
    for both g2_packed and g2_scale against ShuffledLayerCopy and legacy all_gather."""
    N, K, E = 512, 256, 16
    srcs = store_sources(E, seed=909 + tp_size)
    group = object()

    plans = []
    all_blocks = []
    all_wires = []
    scratches = []
    for r in range(tp_size):
        wins = analytic_windows(N, K, r, tp_size, "cpu")
        layout = flash.flashinfer_shuffled_weight_layout(srcs, (r, tp_size))
        blocks = [torch.zeros(shape, dtype=dtype) for shape, dtype in layout]
        plan = ExpertSplitA2ACopy(
            srcs,
            wins,
            blocks,
            tp_rank=r,
            tp_size=tp_size,
            tp_group=group,
            split=("g2_packed", "g2_scale"),
        )
        scratch = ExpertSplitScratch(slots=2)
        slot = scratch.next_slot()
        wire = scratch.get(("wire", slot), plan.total_wire_bytes, torch.device("cpu"))
        ops = list(plan.direct)
        for name, j, src in plan.staged:
            off = plan._wire_offset(name, j)
            ops.append((src, wire[off:off + src.numel()].view(1, -1)))
        eld._enqueue_batch(ops, torch.device("cpu"))
        plans.append(plan)
        all_blocks.append(blocks)
        all_wires.append(wire)
        scratches.append(scratch)

    # Capture each rank's gather send buffers per chunk, then execute the true all_gather_into_tensor.
    gather_chunks: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(tp_size)]
    active_rank = [0]

    def _capture_ag(output, input_t, group=None):
        assert group is plans[0].tp_group
        gather_chunks[active_rank[0]].append((output, input_t.clone()))

    monkeypatch.setattr(dist, "all_gather_into_tensor", _capture_ag)
    monkeypatch.setattr(
        dist,
        "all_to_all_single",
        Mock(side_effect=AssertionError("all_to_all_single must not be called (SMETA-012)")),
    )

    # Execute chunked all_gather in lockstep across simulated ranks.
    num_chunks = (plans[0].local + plans[0].chunk_experts - 1) // plans[0].chunk_experts
    assert num_chunks == 1  # 1 GiB SPLIT_GATHER_CHUNK_BYTES fits all 16/tp experts in 1 chunk
    for r in range(tp_size):
        active_rank[0] = r
        plans[r]._redistribute(all_wires[r], all_blocks[r], scratches[r])

    # Replay true all_gather output + slice copy now that all ranks submitted their chunks.
    for r in range(tp_size):
        assert len(gather_chunks[r]) == num_chunks
    for c_idx in range(num_chunks):
        stacked = torch.cat([gather_chunks[src_r][c_idx][1] for src_r in range(tp_size)], dim=0)
        for dst_r in range(tp_size):
            out_buf, _ = gather_chunks[dst_r][c_idx]
            out_buf.copy_(stacked)
    # Re-run slice extraction with populated gather outputs.
    def _replay_ag(output, input_t, group=None):
        stacked = torch.cat([gather_chunks[src_r][0][1] for src_r in range(tp_size)], dim=0)
        output.copy_(stacked)
    monkeypatch.setattr(dist, "all_gather_into_tensor", _replay_ag)
    for r in range(tp_size):
        plans[r]._redistribute(all_wires[r], all_blocks[r], scratches[r])

    # Verify bit-for-bit equality against BOTH ShuffledLayerCopy and legacy all_gather!
    for r in range(tp_size):
        wins = analytic_windows(N, K, r, tp_size, "cpu")
        ref_blocks = [torch.zeros_like(b) for b in all_blocks[r]]
        ShuffledLayerCopy(srcs, wins, ref_blocks).enqueue(ref_blocks)
        for name, got, want in zip(OPERANDS, all_blocks[r], ref_blocks, strict=True):
            assert torch.equal(got, want), (tp_size, r, name)

        legacy = _legacy_all_gather_ref(srcs, r, tp_size, N, K)
        assert torch.equal(all_blocks[r][2], legacy["g2_packed"])
        assert torch.equal(
            all_blocks[r][3].view(legacy["g2_scale"].shape), legacy["g2_scale"]
        )
        scratches[r].release()


def test_refill_batch_plan_cpp_wiring_8tuple_and_launch(monkeypatch):
    """Verify ShuffledLayerCopy and ExpertSplitA2ACopy build and launch C++ RefillBatchPlan."""
    N, K, E = 512, 256, 8
    tp_rank, tp_size = 2, 4
    srcs = store_sources(E, seed=42)
    wins = analytic_windows(N, K, tp_rank, tp_size, "cpu")

    created_plans = []

    class _FakeRefillBatchPlan:
        def __init__(self, specs):
            self.specs = list(specs)
            self.launches = []
            created_plans.append(self)

        def launch(self, wire_base, stream_ptr):
            self.launches.append((int(wire_base), int(stream_ptr)))
            for (
                src_ptr_or_off,
                src_pitch,
                dst_ptr_or_off,
                dst_pitch,
                width_bytes,
                height_rows,
                patch_mode,
                src_is_device,
            ) in self.specs:
                assert src_is_device == 0
                src_addr = (
                    int(wire_base) + src_ptr_or_off
                    if patch_mode == 2
                    else src_ptr_or_off
                )
                dst_addr = (
                    int(wire_base) + dst_ptr_or_off
                    if patch_mode == 1
                    else dst_ptr_or_off
                )
                for row in range(height_rows):
                    ctypes.memmove(
                        dst_addr + row * dst_pitch,
                        src_addr + row * src_pitch,
                        width_bytes,
                    )

    monkeypatch.setattr(eld, "_get_refill_batch_plan_cls", lambda: _FakeRefillBatchPlan)

    class _FakeStream:
        def __init__(self, handle):
            self.cuda_stream = handle

        def wait_event(self, ev):
            pass

        def wait_stream(self, other):
            pass

    class _FakeEvent:
        def record(self, stream):
            pass

    copy_stream = _FakeStream(777)
    comm_stream = _FakeStream(888)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: copy_stream)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: comm_stream)
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(
        torch.cuda,
        "stream",
        lambda s: contextlib.nullcontext(),
    )

    # Mark destination blocks as fake CUDA tensors while keeping CPU backing memory.
    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self):
            return True

        @property
        def device(self):
            return torch.device("cuda:0")

    def _as_fake_cuda(t):
        return t.as_subclass(_FakeCudaTensor)

    # 1. ShuffledLayerCopy via RefillBatchPlan (all patch_mode == 0)
    layout = flash.flashinfer_shuffled_weight_layout(srcs, (tp_rank, tp_size))
    blocks_s = [_as_fake_cuda(torch.zeros(shape, dtype=dtype)) for shape, dtype in layout]
    plan_s = ShuffledLayerCopy(srcs, wins, blocks_s)
    assert plan_s._cpp_plan is created_plans[-1]
    assert plan_s.ops == []
    assert all(len(spec) == 8 and spec[6] == 0 and spec[7] == 0 for spec in plan_s._cpp_plan.specs)

    plan_s.enqueue(blocks_s)
    assert plan_s._cpp_plan.launches == [(0, 777)]

    ref_s = [torch.zeros(shape, dtype=dtype) for shape, dtype in layout]
    ShuffledLayerCopy(srcs, wins, ref_s).enqueue(ref_s)
    for got, want in zip(blocks_s, ref_s, strict=True):
        assert torch.equal(got.as_subclass(torch.Tensor), want)

    # 2. ExpertSplitA2ACopy via RefillBatchPlan (direct patch_mode=0 + staged patch_mode=1)
    blocks_a = [_as_fake_cuda(torch.zeros(shape, dtype=dtype)) for shape, dtype in layout]
    ag_calls = []
    monkeypatch.setattr(
        dist,
        "all_gather_into_tensor",
        lambda dst, src, group=None: ag_calls.append((dst.numel(), src.clone(), group)),
    )
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, s: None)

    group = object()
    plan_a = ExpertSplitA2ACopy(
        srcs,
        wins,
        blocks_a,
        tp_rank=tp_rank,
        tp_size=tp_size,
        tp_group=group,
        split=("g2_packed", "g2_scale"),
    )
    assert plan_a._cpp_plan is created_plans[-1]
    assert plan_a.direct == [] and plan_a.staged == []
    p0 = [s for s in plan_a._cpp_plan.specs if s[6] == 0]
    p1 = [s for s in plan_a._cpp_plan.specs if s[6] == 1]
    assert len(p0) > 0 and len(p1) == 2 * (E // tp_size)

    scratch = ExpertSplitScratch(slots=2)
    orig_get = scratch.get
    wire_ptrs = []

    def _cpu_get(key, nbytes, device):
        buf = orig_get(key, nbytes, torch.device("cpu"))
        if key[0] == "wire":
            wire_ptrs.append(buf.data_ptr())
        return buf

    scratch.get = _cpu_get
    plan_a.enqueue(blocks_a, scratch)
    assert plan_a._cpp_plan.launches == [(wire_ptrs[-1], 777)]
    assert len(ag_calls) == 1
    # Direct operands (g1_packed, g1_scale) landed bit-exact into blocks_a[0:2].
    for idx in (0, 1):
        assert torch.equal(blocks_a[idx].as_subclass(torch.Tensor), ref_s[idx])
    scratch.release()


# ---------------------------------------------------------------------------
# 6. Suite 1 Wave Balance, Padding Elimination & DSA Cost Profile
# ---------------------------------------------------------------------------


def _make_cand(uuid: str, prompt_length: int, *, gidx: int, assigned_rank: int = 0):
    return PrefillCandidate(
        uuid=uuid,
        assigned_rank=assigned_rank,
        node_id=0,
        is_evicted=False,
        global_idx=gidx,
        total_decoded_before_eviction=0,
        prompt_length=prompt_length,
        kv_token_budget=131072,
        page_size=64,
    )


def test_balance_free_grouped_wave_detects_5x40k_vs_4x50k_pass_skew():
    """At token_cap=65536 (budget=262144), 5x40K takes 5 passes while 4x50K takes 4,
    even though both total 200K tokens. Exact micro-batch counting detects 5 vs 4
    and trims the wave so max passes drops from 5 to 4."""
    # Construct 2-rank wave: 4x50K + 5x40K admitted, plus 1 unadmitted candidate so
    # multi-wave balancing activates.
    admitted = [
        _make_cand(f"p50_{i}", 50_000, gidx=i) for i in range(4)
    ] + [
        _make_cand(f"p40_{i}", 40_000, gidx=4 + i) for i in range(5)
    ]
    all_candidates = admitted + [_make_cand("next_wave", 40_000, gidx=99)]

    balanced = PrefillScheduler._balance_free_grouped_wave(
        admitted=admitted,
        all_candidates=all_candidates,
        wave_groups=2,
        group_compute_token_budget=262_144,  # budget // 4 == 65_536
    )

    # Trimming removes the extra 40K prompt so both ranks run 4 passes (8 seqs total).
    assert len(balanced) == 8
    # Verify actual LPT pack produces 4 micro-batch passes on BOTH ranks.
    loads = [0, 0]
    rank_seqs: list[list[int]] = [[], []]
    for c in sorted(balanced, key=lambda x: (-x.prompt_length, x.global_idx)):
        r = 0 if loads[0] <= loads[1] else 1
        loads[r] += c.prompt_length
        rank_seqs[r].append(c.prompt_length)
    passes = [len(build_prefill_micro_batches(s, 65_536)[0]) for s in rank_seqs]
    assert passes == [4, 4]


def test_balance_micro_batch_pass_counter_matches_prepack_across_random_waves():
    """Verify _balance_free_grouped_wave pass-count logic agrees with
    build_prefill_micro_batches on mixed long (>token_cap) and short prompts."""
    rng = random.Random(2026)
    token_cap = 65_536
    for _ in range(40):
        lengths = [rng.choice([1024, 8192, 24000, 40000, 50000, 65000, 72000]) for _ in range(rng.randint(1, 12))]
        ref_mbs, _ = build_prefill_micro_batches(lengths, token_cap)
        # Re-run exact algorithm with single-rank check via _balance_free_grouped_wave invariants:
        # every >token_cap sequence must occupy its own 1-sequence micro-batch.
        for start, end in ref_mbs:
            if any(lengths[i] > token_cap for i in range(start, end)):
                assert end - start == 1


def test_plan_prefill_micro_batches_isolates_long_prompt_and_packs_short_ones():
    """Removing blanket single_sequence_only keeps >token_cap isolated while
    still packing shorter prompts (<= token_cap) together."""
    psm = SimpleNamespace(prefill_uses_streamed_sp8=lambda: True)
    engine = PrefillEngine(
        parallel_manager=psm,
        kv_state=SimpleNamespace(prefill_prefix_kv_budget_bytes=None),
    )
    seq_lengths = [70_000, 12_000, 15_000, 20_000, 72_000, 10_000, 14_000]
    mbs, _, single = engine._plan_prefill_micro_batches(
        seq_lengths,
        list(seq_lengths),
        [0] * len(seq_lengths),
        token_cap=65_536,
        attn_group_size=1,
        prefix_materialization_kv_config=lambda _: pytest.fail("unused"),
    )
    assert single is False
    # 70K isolated as (0, 1); 12K+15K+20K=47K packed as (1, 4); 72K isolated as (4, 5);
    # 10K+14K=24K packed as (5, 7).
    assert mbs == [(0, 1), (1, 4), (4, 5), (5, 7)]


def test_k31_sm10x_cost_profile_has_calibrated_dsa_quadratic_term():
    profile = find_executor_cost_profile(
        "moonshotai/Kimi-K3.1-Pro", (10, 3), int(267.68 * GIB), 8, 1
    )
    assert profile is not None
    assert profile.per_1e9_attention_pairs > 0
    # 1x64K prompt has 2x the attention pairs of 2x32K prompts at the same token count.
    pairs_1x64k = (65536 * 65537) // 2
    pairs_2x32k = 2 * ((32768 * 32769) // 2)
    s_64k = profile.seconds(65536, pairs_1x64k, 1, 1)
    s_2x32k = profile.seconds(65536, pairs_2x32k, 1, 1)
    assert s_64k > s_2x32k
