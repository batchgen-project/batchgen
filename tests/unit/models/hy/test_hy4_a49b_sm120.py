"""CPU contracts for HY4-A49B on 72 GiB SM120 ranks."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.contracts.parallel_declaration import UnsupportedLayoutError
from batchgen.hardware.machine_family import DeviceFacts, signature_for
from batchgen.models.hy.hy_v4 import decode_cuda_graph as graph
from batchgen.models.hy.hy_v4 import fp8_moe, serving_attn as attn, serving_indexer as index
from batchgen.models.hy.hy_v4.config import HyV4Config
from batchgen.models.hy.hy_v4.hy_v4_initializer import _HyV4HostPlanner
from batchgen.models.hy.hy_v4.model import HyV4BlockFP8Linear
from tests.unit.models.hy_v4.test_hy_v4_fp8 import _expert_tensors, release_config


class WeightSource:
    def get_weights(self, key):
        if key == "attn_0":
            return {"weight": torch.empty(1, dtype=torch.bfloat16)}
        if key == "attn_fp8_1":
            return {"o_proj.weight_scale_inv": torch.empty(1)}
        return _expert_tensors(0)


def plan(world, **options):
    return _HyV4HostPlanner(
        SimpleNamespace(world_size=world, **options),
        HyV4Config.from_hf(release_config()), WeightSource(),
        device_facts=DeviceFacts((12, 0), 110, 72 << 30, "x86_64"),
    )


@pytest.mark.parametrize("world,weight_bytes", [(16, 55082182592), (32, 31823284160)])
def test_exact_resident_layout(world, weight_bytes):
    planner = plan(world)
    basic = planner.config.Basic_Config
    assert (12, 0) in signature_for(basic.machine_family).compute_capabilities
    assert basic.gpu_arch == "sm120"
    assert planner.decode_projection_and_embedding_bytes == weight_bytes
    assert planner.decode_resident_weight_bytes == weight_bytes + 123082868  # FP32 iHC
    assert planner.config.Device_Paged_KV_Config.kv_dtype == "bfloat16"


def test_streamed_prefill_cannot_make_decode_fit():
    with pytest.raises(UnsupportedLayoutError, match=r"EP8.*101723062324.*94.62 GiB"):
        plan(8, prefill_moe_mode="streamed")
    with pytest.raises(UnsupportedLayoutError, match="EP16 TP1 "):
        plan(16, decode_attention_tp=1)


@pytest.fixture
def sm120(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (12, 0))
    for name in ("deep_gemm", "flash_mla", "flashinfer"):
        monkeypatch.setitem(sys.modules, name, None)
    fp8_moe.require_kernels.cache_clear()
    yield
    fp8_moe.require_kernels.cache_clear()


class DeviceInput(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def install(monkeypatch, name, **ops):
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton." + name, SimpleNamespace(**ops))


def test_native_fp8_and_grouped_experts(sm120, monkeypatch):
    x = torch.ones(4, 128, dtype=torch.bfloat16).as_subclass(DeviceInput)
    linear = Mock(return_value=x * 2)
    moe = Mock(return_value=x * 3)
    install(monkeypatch, "sm120_fp8_gemm", sm120_block_fp8_linear=linear)
    install(monkeypatch, "sm120_fp8_moe", sm120_grouped_fp8_moe=moe)
    projection = HyV4BlockFP8Linear(128, 128)
    out = torch.empty_like(x)
    assert fp8_moe.native_linear(x, projection, out) is out
    assert (out == 2).all()
    assert linear.call_args.args[1] is projection.weight
    assert linear.call_args.args[2] is projection.weight_scale_inv
    assert linear.call_args.kwargs["flashinfer_min_m"] > len(x)
    experts = fp8_moe.ExpertStack.empty(2, 128, 128, "cpu")
    ids = torch.tensor([[0, -1]] * 4, dtype=torch.int32)
    weights = torch.ones(4, 2)
    cfg = HyV4Config.from_hf(release_config())
    assert fp8_moe.grouped_moe(
        experts, x, weights, ids, swiglu_limit=cfg.swiglu_limit, out=out,
        shared_add=x[:2], shared_add_row_offset=1,
        shared_add_rows_per_group=1, shared_add_group_stride=2,
    ) is out
    assert out[:, 0].tolist() == [3, 4, 3, 4]
    assert moe.call_args.kwargs == {"swiglu_limit": 10.0}
    assert moe.call_args.args[2] is ids
    operands = moe.call_args.args[3]
    assert operands.gate_up_proj is experts.w13_fp8
    assert operands.down_proj_scale_inv is experts.w2_scale


@pytest.mark.parametrize("missing", ["sm120_fp8_gemm", "sm120_fp8_moe"])
def test_missing_fp8(sm120, monkeypatch, missing):
    install(monkeypatch, "sm120_fp8_gemm", sm120_block_fp8_linear=Mock())
    install(monkeypatch, "sm120_fp8_moe", sm120_grouped_fp8_moe=Mock())
    monkeypatch.setitem(sys.modules, "batchgen_kernels.triton." + missing, None)
    with pytest.raises(RuntimeError, match="SM120"):
        fp8_moe.require_kernels(major=12)


def test_bf16_mla(sm120, monkeypatch):
    q = torch.empty(1, 1, 8, 512, dtype=torch.bfloat16)
    kv = torch.empty(1, 64, 1, 576, dtype=torch.bfloat16)
    rows = torch.zeros(1, 1, dtype=torch.int32)
    lengths = torch.ones(1, dtype=torch.int32)
    result = (q, torch.empty(1, 8))
    sparse = Mock(return_value=result)
    install(monkeypatch, "sm120_sparse_mla", sm120_sparse_mla_forward=sparse)
    for op in (graph.sparse_mla_decode, attn.sparse_mla_prefill):
        assert op(q[..., :64], q, kv, rows, lengths, 0.1, return_lse=True) is result
        assert sparse.call_args.kwargs == {"kv_format": "bf16"}
        with pytest.raises(ValueError, match="BF16"):
            op(q[..., :64], q, kv.float(), rows, lengths, 0.1)
    assert sparse.call_count == 2
    dense = Mock(return_value=result)
    monkeypatch.setattr(attn.paged_decode, "mla_paged_decode", dense)
    monkeypatch.setattr(attn.paged_decode, "_backend", lambda: "triton-sm120")
    args = (q, kv, rows, lengths, 512, 0.1)
    assert graph.mla_paged_decode(*args, return_lse=True) is result
    monkeypatch.setattr(attn.paged_decode, "_backend", lambda: "flashmla")
    with pytest.raises(RuntimeError, match="triton-sm120"):
        graph.mla_paged_decode(*args)
    dense.assert_called_once()
    install(monkeypatch, "sm120_sparse_mla")
    with pytest.raises(RuntimeError, match="SM120"):
        graph.sparse_mla_decode(q[..., :64], q, kv, rows, lengths, 0.1)


def test_causal_and_paged_scoring(sm120, monkeypatch):
    import batchgen_kernels.attention.dsa as dsa

    x = torch.ones(2, 128, dtype=torch.bfloat16)
    lengths = torch.tensor([1, 2], dtype=torch.int32)
    starts = torch.tensor([2, 2], dtype=torch.int32)
    causal = Mock(return_value=torch.zeros(2, 256))
    install(monkeypatch, "sm120_mqa_logits", sm120_causal_mqa_logits=causal,
            sm120_paged_mqa_logits=Mock())
    monkeypatch.setattr(index, "project_index_q_and_gates", lambda *args: (x[:, None], x[:, :1].float()))
    monkeypatch.setitem(sys.modules, "batchgen_kernels.attention.dsa.fast_topk_cuda",
                        SimpleNamespace(fast_topk_2048_out=lambda logits, lens, out: out.zero_()))
    selected = index._score_mqa_topk_chunked(
        None, x, x, x, x, k_pair=(x, lengths), causal_starts=starts,
        causal_ends=starts + lengths, causal_lengths=lengths, max_seqlen=10, index_topk=1,
    )
    assert selected.tolist() == [[2], [2]]
    assert causal.call_args.args[0].dtype == torch.float8_e4m3fn
    assert causal.call_args.kwargs["max_seqlen_k"] == 256

    paged = Mock(side_effect=lambda **kw: kw["top_k_indices"].fill_(1))
    scorer = SimpleNamespace(_uses_triton=lambda device: True, paged_mqa_score_and_topk_out=paged)
    monkeypatch.setattr(dsa, "paged_mqa_scorer", scorer, raising=False)
    output = index.score_decode_long_rows(
        SimpleNamespace(index_n_heads=1, index_head_dim=128), x, x, x, x,
        cache_seqlens=lengths, max_seqlen=10, aux_blocked_k=x,
        aux_page_table=starts[:, None], aux_slots=starts, page_size=64, index_topk=1,
    )
    assert output.tolist() == [[0], [1]]  # Clamp to the last valid cache row.
    assert paged.call_args.kwargs["q_fp8"].shape == (2, 1, 1, 128)
    scorer._uses_triton = lambda device: False
    driver = SimpleNamespace(_ladder_captured=False, device=x.device)
    with pytest.raises(RuntimeError, match="SM120"):
        graph.HyV4DecodeStepGraph.prewarm_decode_graphs(driver, primary_mgr=object(), aux_mgr=object())
    install(monkeypatch, "sm120_mqa_logits")
    with pytest.raises(RuntimeError, match="SM120"):
        index.require_sm120_paged_scorer(x.device)


def test_short_packed_causal_rows(sm120, monkeypatch):
    x = torch.ones(3, 128)
    lengths = torch.tensor([1, 1, 2], dtype=torch.int32)
    starts = torch.tensor([0, 1, 1], dtype=torch.int32)
    monkeypatch.setattr(index, "compute_prefill_index_keys_bf16", lambda *args: x)
    monkeypatch.setitem(sys.modules, "batchgen_kernels.attention.dsa.indexer_k_quant",
                        SimpleNamespace(quantize_indexer_k_fp8=lambda k: (k, k[:, 0])))
    _, _, rows = index.prefill_index_keys_and_topk(
        None, x, x, x, x, causal_starts=starts, causal_ends=starts + lengths,
        causal_lengths=lengths, max_seqlen=2, index_topk=2048, compute_topk=True,
    )
    assert rows.tolist() == [[0, -1], [1, -1], [1, 2]]


def test_planner_rejects_partial_decode_and_non_bf16_kv():
    with pytest.raises(UnsupportedLayoutError, match="requires resident EP"):
        plan(8, enable_ep_with_offloading=True, ep_offloading_ratio=0.5)
    with pytest.raises(NotImplementedError, match="kv_dtype"):
        plan(16, kv_dtype="fp8_ds_mla")


def test_prewarms_triton_scorer_before_graph_capture(sm120, monkeypatch):
    import batchgen_kernels.attention.dsa as dsa

    warm = Mock()
    scorer = SimpleNamespace(_uses_triton=lambda device: True, warm_paged_mqa_logits=warm)
    monkeypatch.setattr(dsa, "paged_mqa_scorer", scorer, raising=False)
    install(monkeypatch, "sm120_mqa_logits", sm120_paged_mqa_logits=Mock())
    driver = SimpleNamespace(
        _ladder_captured=False, device=torch.device("cpu"), _bind_kv_caches=Mock(),
        _kv_pool_signature=Mock(), full_layers=[0], _aux_k_caches=[object()],
        _max_aux_pages=64, _aux_page_size=64, index_n_heads=32, index_head_dim=128,
        bucketing=SimpleNamespace(bucket_sizes=(1, 4)),
    )
    # Stop at the first CUDA-dependent operation after warming every bucket.
    monkeypatch.setattr(graph, "CUDAGraphManager", Mock(side_effect=RuntimeError("capture boundary")))
    with pytest.raises(RuntimeError, match="capture boundary"):
        graph.HyV4DecodeStepGraph.prewarm_decode_graphs(driver, primary_mgr=object(), aux_mgr=object())
    assert [call.kwargs["batch"] for call in warm.call_args_list] == [1, 4]


@pytest.mark.parametrize("local_world", [8, 16])
def test_rank_and_collective_groups(local_world, monkeypatch):
    from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import (
        HyV4ParallelStrategyManager, ParallelDeclarationError, PublishedWeights,
    )

    monkeypatch.setattr(torch.distributed, "new_group", lambda ranks, backend=None: (ranks, backend))
    rich = HyV4Config.from_hf(release_config())
    rich.parameter_server = Mock(spec=PublishedWeights)
    for rank in range(16):
        config = plan(16, rank=rank, local_world_size=local_world, decode_attention_tp=8).config
        local = rank % local_world
        manager = HyV4ParallelStrategyManager(rich, config, None, None, {}, local, rank, 16)
        assert manager._ensure_attn_tp_group(8) == (list(range(rank // 8 * 8, rank // 8 * 8 + 8)), None)
        peers = [rank % 8, rank % 8 + 8]
        assert manager._ensure_dp_groups(8) == ((peers, None), (peers, "gloo"))
        assert manager._decode_resident_count == 16
        assert manager.default_prefill_moe_mode() == "streamed"
        with pytest.raises(ParallelDeclarationError, match="invalid layout ranks"):
            HyV4ParallelStrategyManager(rich, config, None, None, {}, local ^ 1, rank, 16)


@pytest.mark.parametrize("local_world", [0, 4, 12])
def test_invalid_node_geometry(local_world):
    with pytest.raises(UnsupportedLayoutError, match="local_world_size"):
        plan(16, local_world_size=local_world, decode_attention_tp=8)


def test_aux_slots_stage_asynchronously(monkeypatch):
    manager = SimpleNamespace(_gpu_page_table_manager=SimpleNamespace(seq_id_to_slot={4: 1, 2: 3}))
    stage = Mock()
    monkeypatch.setattr(torch, "tensor", stage)
    device = torch.device("cuda:1")
    index.batch_aux_slot_indices([2, 4], manager, device)
    stage.assert_called_once_with([3, 1], dtype=torch.int32, device="cpu", pin_memory=True)
    stage.return_value.to.assert_called_once_with(device, non_blocking=True)
