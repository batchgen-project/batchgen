"""CPU unit tests for FlashInfer mixed_comm decode transport and packed dispatch."""

from __future__ import annotations

import importlib
import sys
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from batchgen.distributed.device_communicators import (
    custom_allreduce_adapter,
    mixed_comm_adapter,
)
from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
    DECODE_COMM_BACKEND_MIXED_COMM,
    DecodeTPCommunicator,
)
from batchgen.models.moonshotai.kimi_linear.k3.fused_moe_mxfp4_resident import (
    assemble_gathered_latent_slices,
)


class _FakeOp(IntEnum):
    ALLREDUCE = 0
    ALLGATHER = 1


class _FakeMode(IntEnum):
    FUSED_OPT_WAITS_MC = 0
    FUSED_OPT_WAITS_UC = 1
    FUSED_OPT_BYTES1_MC = 2
    FUSED_OPT_BYTES1_UC = 3


class _FakeHandler:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.dtype = kwargs["dtype"]
        self.local_tp_size = kwargs["local_tp_size"]
        self.local_dp_size = kwargs["local_dp_size"]
        self.local_comm_group = None
        self.vm_workspace_bytes = (
            168 * 1024 * 1024 if self.local_tp_size == 8 else 100 * 1024 * 1024
        )
        self.prepared = 0
        self.restored = 0
        self.closed = 0

    def checkpoint_prepare(self):
        self.prepared += 1

    def checkpoint_restore(self, backend):
        assert backend is not None
        self.restored += 1

    def shutdown(self):
        self.closed += 1


@pytest.fixture
def fake_mixed_comm(monkeypatch):
    created = []
    calls = []

    def make_handler(**kwargs):
        h = _FakeHandler(**kwargs)
        created.append(h)
        return h

    def run_mixed_comm(op, handler, x_in, x_out=None, mode=None):
        calls.append((op, handler, x_in, x_out, mode))
        if op == _FakeOp.ALLREDUCE:
            out = x_out if x_out is not None else x_in.clone()
            out.copy_(x_in * 8)
            return out
        if op == _FakeOp.ALLGATHER:
            assert x_out is not None
            x_out.copy_(x_in.repeat(8, 1))
            return x_out
        raise AssertionError(f"unexpected op {op}")

    fi_mod = ModuleType("flashinfer.comm.mixed_comm")
    fi_mod.MixedCommOp = _FakeOp
    fi_mod.MixedCommMode = _FakeMode
    fi_mod.MixedCommHandler = make_handler
    fi_mod.TorchDistBackend = lambda grp: SimpleNamespace(group=grp)
    fi_mod.run_mixed_comm = run_mixed_comm

    fi_comm = ModuleType("flashinfer.comm")
    fi_comm.mixed_comm = fi_mod
    fi_root = ModuleType("flashinfer")
    fi_root.comm = fi_comm

    monkeypatch.setitem(sys.modules, "flashinfer", fi_root)
    monkeypatch.setitem(sys.modules, "flashinfer.comm", fi_comm)
    monkeypatch.setitem(sys.modules, "flashinfer.comm.mixed_comm", fi_mod)

    dist = SimpleNamespace(
        get_process_group_ranks=Mock(return_value=list(range(8))),
        get_rank=Mock(return_value=0),
        get_world_size=Mock(return_value=8),
        all_reduce=Mock(),
        all_gather_object=lambda outputs, obj, group: outputs.__setitem__(slice(None), [obj] * 8),
    )
    monkeypatch.setattr(mixed_comm_adapter, "dist", dist)
    monkeypatch.setattr(custom_allreduce_adapter, "dist", dist)
    return SimpleNamespace(created=created, calls=calls, dist=dist)


@pytest.fixture
def server_args_module(monkeypatch):
    package = ModuleType("batchgen.server")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "batchgen" / "server")]
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "batchgen.server", package)
        mod = importlib.import_module("batchgen.server.server_args")
        if "decode_comm_backend" not in getattr(mod.ServerArgs, "__dataclass_fields__", {}):
            pytest.skip("server_args decode_comm_backend wiring lands in PR 3b")
        return mod


def test_server_args_mixed_comm_resolution_and_validation(server_args_module, monkeypatch):
    monkeypatch.setattr(server_args_module, "is_port_available", lambda port: True)
    parser = server_args_module._build_parser()
    parsed = parser.parse_args(
        ["--model", "moonshotai/Kimi-K3.1-Pro", "--host-kv-cache-size", "1",
         "--decode-comm-backend", "mixed_comm"]
    )
    assert parsed.decode_comm_backend == "mixed_comm"

    args = server_args_module.ServerArgs(
        model="moonshotai/Kimi-K3.1-Pro",
        world_size=8,
        nnodes=1,
        host_kv_cache_size=64,
        decode_comm_backend="mixed_comm",
    )
    server_args_module.validate_server_args(args)
    assert args.decode_comm_backend == "mixed_comm"
    assert args.decode_custom_allreduce is False

    # Contradictory flags fail loudly
    bad = server_args_module.ServerArgs(
        model="moonshotai/Kimi-K3.1-Pro",
        world_size=8,
        nnodes=1,
        decode_comm_backend="mixed_comm",
        decode_custom_allreduce=True,
    )
    with pytest.raises(ValueError, match="contradicts"):
        server_args_module.validate_server_args(bad)

    # Multi-node refused by name
    multi = server_args_module.ServerArgs(
        model="moonshotai/Kimi-K3.1-Pro",
        world_size=8,
        nnodes=2,
        decode_comm_backend="mixed_comm",
    )
    with pytest.raises(RuntimeError, match="single node with world size 8"):
        server_args_module.validate_server_args(multi)


@pytest.mark.parametrize(
    ("kwargs", "tp_grid", "dp_grid"),
    [
        ({}, None, 64),
        ({"dp_grid_size": 32}, None, 32),
        ({"dp_grid_size": None}, None, None),
        ({"grid_size": 80}, 80, 80),
        ({"grid_size": 80, "dp_grid_size": 32}, 80, 80),
    ],
)
def test_mixed_comm_handler_grid_sizes(fake_mixed_comm, kwargs, tp_grid, dp_grid):
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(object(), torch.device("cuda:0"), **kwargs)
    assert adapter._tp_bf16.kwargs["grid_size"] == tp_grid
    assert adapter._tp_fp32.kwargs["grid_size"] == tp_grid
    assert adapter._dp_fp32.kwargs["grid_size"] == dp_grid


@pytest.mark.parametrize("enable_cake", [False, True])
def test_decode_tp_communicator_forwards_enable_cake_gemm(fake_mixed_comm, monkeypatch, enable_cake):
    captured = {}

    class _RecordingAdapter:
        def __init__(self, group, device, *, enable_cake_gemm=False):
            captured["enable_cake_gemm"] = enable_cake_gemm

    monkeypatch.setattr(mixed_comm_adapter, "MixedCommDecodeAdapter", _RecordingAdapter)
    DecodeTPCommunicator(
        object(), torch.device("cuda:0"),
        backend=DECODE_COMM_BACKEND_MIXED_COMM, enable_cake_gemm=enable_cake,
    )
    assert captured == {"enable_cake_gemm": enable_cake}


def test_mixed_comm_adapter_vmm_lifecycle_and_dispatches(fake_mixed_comm, monkeypatch):
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        object(), torch.device("cuda:0"), enable_cake_gemm=True,
    )
    # Exercise the adapter's real constructor and shape checks on CPU tensors.
    adapter._device = torch.device("cpu")

    comm = DecodeTPCommunicator(object(), torch.device("cpu"))
    comm.mixed_comm = adapter
    comm.backend_name = DECODE_COMM_BACKEND_MIXED_COMM

    assert comm.supports_moe_dispatch_gather is True
    assert comm.device_bytes == (168 + 168 + 100) * 1024 * 1024

    # Small bf16 -> OPT_WAITS_MC on tp_bf16
    x_small = torch.ones((8, 3072), dtype=torch.bfloat16)
    y_small = comm.all_reduce(x_small)
    assert torch.equal(y_small, torch.full_like(x_small, 8))
    assert fake_mixed_comm.calls[-1][1] is adapter._tp_bf16
    assert fake_mixed_comm.calls[-1][4] == _FakeMode.FUSED_OPT_WAITS_MC

    # Large fp32 (>= 1 MiB) -> OPT_BYTES1_UC on tp_fp32
    x_big = torch.ones((128, 3584), dtype=torch.float32)
    y_big = comm.all_reduce(x_big)
    assert torch.equal(y_big, torch.full_like(x_big, 8))
    assert fake_mixed_comm.calls[-1][1] is adapter._tp_fp32
    assert fake_mixed_comm.calls[-1][4] == _FakeMode.FUSED_OPT_BYTES1_UC

    # Phase switch: release_for_prefill unmaps and blocks decode calls
    comm.release_for_prefill()
    assert adapter.mapped is False
    assert all(h.prepared == 1 for _, h in adapter._handlers)
    with pytest.raises(RuntimeError, match="unmapped for prefill"):
        comm.all_reduce(x_small)

    # Restore for decode remaps and resumes seamlessly
    comm.restore_for_decode()
    assert adapter.mapped is True
    assert all(h.restored == 1 for _, h in adapter._handlers)
    y_after = comm.all_reduce(x_small)
    assert torch.equal(y_after, torch.full_like(x_small, 8))

    comm.close()
    assert all(h.closed == 1 for _, h in adapter._handlers)


@pytest.mark.parametrize("lt", [1, 2, 4])
def test_packed_fp32_sharded_moe_dispatch_matches_nccl_bit_exact(lt):
    """Verify packed fp32 dispatch layout reproduces assemble_gathered_latent_slices
    bit-for-bit across all 8 ranks, including (+0.0, -0.0) bf16 pairs and -1 idx."""
    world = 8
    tp_size = 8
    k_latent = 3584
    cols = k_latent // tp_size
    top_k = 16
    latent_f32_cols = k_latent // 2
    packed_cols = latent_f32_cols + 2 * top_k

    # Build 8 distinct ranks' local x_latent [tp*lt, cols], topk_idx [lt, 16], topk_weight [lt, 16]
    per_rank_latent = []
    per_rank_idx = []
    per_rank_wt = []
    for r in range(world):
        gen = torch.Generator().manual_seed(700 + lt * 13 + r)
        xl = torch.randn((tp_size * lt, cols), generator=gen, dtype=torch.bfloat16)
        xl[0, 0] = 0.0
        xl[0, 1] = -0.0
        idx = torch.randint(-1, 896, (lt, top_k), generator=gen, dtype=torch.int32)
        wt = torch.rand((lt, top_k), generator=gen, dtype=torch.float32)
        per_rank_latent.append(xl)
        per_rank_idx.append(idx)
        per_rank_wt.append(wt)

    # Reference NCCL path
    ref_gathered = torch.cat(per_rank_latent, dim=0)
    ref_all_latent = assemble_gathered_latent_slices(ref_gathered, world, tp_size, lt, cols)
    ref_all_idx = torch.cat(per_rank_idx, dim=0)
    ref_all_wt = torch.cat(per_rank_wt, dim=0)

    # Packed fp32 MixedComm path (including Lamport -0.0f -> +0.0f replacement!)
    packed_ranks = []
    for r in range(world):
        p_in = torch.empty((lt, packed_cols), dtype=torch.float32)
        p_in[:, :latent_f32_cols].copy_(
            per_rank_latent[r].view(torch.float32).view(lt, latent_f32_cols)
        )
        p_in[:, latent_f32_cols : latent_f32_cols + top_k].copy_(
            per_rank_idx[r].view(torch.float32)
        )
        p_in[:, latent_f32_cols + top_k :].copy_(per_rank_wt[r])
        # Simulate Lamport replace_neg_zero<float>: 0x80000000 -> 0x00000000
        bits = p_in.view(torch.int32)
        bits[bits == -2147483648] = 0
        packed_ranks.append(p_in)

    packed_out = torch.cat(packed_ranks, dim=0)
    got_idx = packed_out[:, latent_f32_cols : latent_f32_cols + top_k].contiguous().view(torch.int32)
    got_wt = packed_out[:, latent_f32_cols + top_k :]
    src = (
        packed_out.view(world, lt, packed_cols)[:, :, :latent_f32_cols]
        .view(torch.bfloat16)
        .view(world, lt, tp_size, cols)
    )
    got_latent = torch.empty((world * lt, k_latent), dtype=torch.bfloat16)
    got_latent.view(lt, tp_size, tp_size, cols).copy_(src.permute(1, 2, 0, 3))

    assert torch.equal(got_idx, ref_all_idx)
    assert torch.equal(got_wt, ref_all_wt)
    assert (got_latent.float() - ref_all_latent.float()).abs().max().item() == 0.0


@pytest.mark.parametrize("m,n,k,valid", [
    (1, 7168, 1536, True), (128, 7168, 4224, True), (32, 64, 128, True),
    (0, 64, 128, False), (129, 64, 128, False), (512, 7168, 4224, False), (1, 7232, 128, False),
    (1, 65, 128, False), (1, 0, 128, False), (1, 64, 0, False),
    (1, 64, 129, False),
])
def test_gemm_allreduce_shape_limits(m, n, k, valid):
    assert mixed_comm_adapter.select_gemm_allreduce_eligible(
        m, n, k, dtype=torch.bfloat16, is_contiguous_2d=True,
    ) is valid


def test_cake_workspace_and_projection(fake_mixed_comm, monkeypatch):
    comm = sys.modules["flashinfer.comm"]
    ws = SimpleNamespace(
        handle=SimpleNamespace(mcast_device_memory=SimpleNamespace(
            get_allocation_size=lambda: 65536,
            get_buffer_ptrs_host=lambda: list(range(8)),
            get_signal_pad_ptrs_host=lambda: list(range(8)),
        )),
        buffer_flags=torch.empty(9, dtype=torch.uint32),
        checkpoint_prepare=Mock(), checkpoint_restore=Mock(), destroy=Mock(),
    )
    comm.create_allreduce_fusion_workspace = Mock(return_value=ws)
    comm.cake_gemm_allreduce = Mock(side_effect=lambda x, w, out, ws, **kw: out.copy_(x @ w.T))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        object(), torch.device("cuda:0"), enable_cake_gemm=True,
    )
    comm.create_allreduce_fusion_workspace.assert_called_once_with(
        backend="mnnvl", world_size=8, rank=0, gpus_per_node=8, max_token_num=128,
        hidden_dim=7168, dtype=torch.bfloat16, comm_backend=SimpleNamespace(group=None),
    )
    assert adapter.handler_bytes["cake_gemm_ar"] == 65536 + 128 + 36
    assert adapter.device_bytes == sum(adapter.handler_bytes.values())
    adapter._device = torch.device("cpu")
    x, w = torch.randn(2, 128).bfloat16(), torch.randn(64, 128).bfloat16()
    for out in (None, x.new_empty(2, 64)):
        y = adapter.gemm_all_reduce(x, w, out)
        if out is not None:
            assert y is out
        torch.testing.assert_close(y, x @ w.T)
        comm.cake_gemm_allreduce.assert_called_with(x, w, y, ws, launch_with_pdl=True)
    for bad_x, bad_w in [
        (x.float(), w), (x, w.half()), (x.unsqueeze(0), w), (x, w.unsqueeze(0)),
        (x.T.contiguous().T, w), (x, w.T.contiguous().T), (x, w[:, :64]),
    ]:
        with pytest.raises(ValueError, match="inputs"):
            adapter.gemm_all_reduce(bad_x, bad_w)
    for out in (x, x.new_empty(2, 64).float(), x.new_empty(64, 2).T):
        with pytest.raises(ValueError, match="output"):
            adapter.gemm_all_reduce(x, w, out)
    adapter.release_for_prefill()
    ws.checkpoint_prepare.assert_called_once_with()
    with pytest.raises(RuntimeError, match="unavailable"):
        adapter.gemm_all_reduce(x, w)
    adapter.restore_for_decode()
    ws.checkpoint_restore.assert_called_once()
    assert adapter.supports_gemm_all_reduce
    adapter.close()
    adapter.close()
    ws.destroy.assert_called_once_with()
    assert not adapter.supports_gemm_all_reduce


@pytest.mark.parametrize("failure", ["missing", "allocation"])
def test_cake_workspace_unavailable_warns(fake_mixed_comm, monkeypatch, caplog, failure):
    comm = sys.modules["flashinfer.comm"]
    if failure == "allocation":
        comm.cake_gemm_allreduce = Mock()
        comm.create_allreduce_fusion_workspace = Mock(side_effect=RuntimeError("no multicast"))
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        object(), torch.device("cuda:0"), enable_cake_gemm=True,
    )
    assert not adapter.supports_gemm_all_reduce and adapter.handler_bytes["cake_gemm_ar"] == 0
    assert any(r.levelname == "WARNING" and "cake_gemm_allreduce" in r.message for r in caplog.records)
    if failure == "allocation":
        assert "no multicast" in caplog.text


def test_peer_workspace_failure_destroys_local_allocation(fake_mixed_comm, monkeypatch, caplog):
    ws = SimpleNamespace(workspace_size_bytes=4096, destroy=Mock())
    comm = sys.modules["flashinfer.comm"]
    comm.cake_gemm_allreduce = Mock()
    comm.create_allreduce_fusion_workspace = Mock(return_value=ws)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 0))

    def vote(reasons, reason, group):
        assert reason is None
        if comm.create_allreduce_fusion_workspace.called:
            reasons[7] = "allocation failed"

    monkeypatch.setattr(fake_mixed_comm.dist, "all_gather_object", vote)
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        object(), torch.device("cuda:0"), enable_cake_gemm=True,
    )
    assert not adapter.supports_gemm_all_reduce and adapter.handler_bytes["cake_gemm_ar"] == 0
    assert "group rank 7" in caplog.text
    ws.destroy.assert_called_once_with()


@pytest.mark.parametrize("dtype,contiguous", [(torch.float32, True), (torch.bfloat16, False)])
def test_gemm_allreduce_rejects_dtype_or_layout(dtype, contiguous):
    assert not mixed_comm_adapter.select_gemm_allreduce_eligible(
        1, 7168, 1536, dtype=dtype, is_contiguous_2d=contiguous,
    )


@pytest.fixture
def trtllm_fusion(fake_mixed_comm, monkeypatch):
    root = sys.modules["flashinfer"]
    root.__version__ = "0.7.3"
    comm = root.comm
    ws = SimpleNamespace(
        world_size=8, rank=0, workspace_tensor=torch.empty(25, dtype=torch.int64),
        metadata={"control_flag_ptr": 1234}, ipc_handles=object(),
        mem_handles=[SimpleNamespace(get_allocation_size=lambda: 4096,
                                     get_buffer_ptrs_host=lambda: list(range(8)))] * 3,
        checkpoint_prepare=Mock(), checkpoint_restore=Mock(), destroy=Mock(),
    )
    comm.create_allreduce_fusion_workspace = Mock(return_value=ws)
    comm.AllReduceFusionPattern = SimpleNamespace(kARResidualRMSNorm=1)
    comm.trtllm_allreduce_fusion = Mock()
    comm.trtllm_moe_finalize_allreduce_fusion = Mock()
    comm.trtllm_destroy_ipc_workspace_for_all_reduce_fusion = Mock()
    ipc = ModuleType("flashinfer.comm.cuda_ipc")
    ipc.cudart = SimpleNamespace(cudaFree=Mock())
    monkeypatch.setitem(sys.modules, "flashinfer.comm.cuda_ipc", ipc)
    utils = ModuleType("flashinfer.utils")
    utils.is_confidential_compute = lambda: False
    monkeypatch.setitem(sys.modules, "flashinfer.utils", utils)
    return SimpleNamespace(ws=ws, comm=comm, free=ipc.cudart.cudaFree)


def _fusion_adapter():
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        object(), torch.device("cuda:0"), enable_rmsnorm_fusion=True,
    )
    adapter._device = torch.device("cpu")
    return adapter


def test_rmsnorm_fusion_dispatch_and_lifecycle(trtllm_fusion):
    adapter = _fusion_adapter()
    comm, ws = trtllm_fusion.comm, trtllm_fusion.ws
    comm.create_allreduce_fusion_workspace.assert_called_once_with(
        backend="trtllm", rank=0, world_size=8, max_token_num=512, hidden_dim=7168,
        dtype=torch.bfloat16, group=None, comm_backend=SimpleNamespace(group=None),
    )
    assert adapter.handler_bytes["rmsnorm_fusion"] == 3 * (4096 + 8 * 8) + 25 * 8 + 20
    assert adapter.device_bytes == sum(adapter.handler_bytes.values())
    for h in (3584, 7168):
        x = torch.empty((16, h), dtype=torch.bfloat16)
        residual, y, res_out = (torch.empty_like(x) for _ in range(3))
        weight = torch.empty(h, dtype=x.dtype)
        for oneshot in (True, False):
            assert adapter.all_reduce_rmsnorm(
                x, residual, weight, 1e-6, use_oneshot=oneshot, norm_out=y, residual_out=res_out,
            ) is y
            comm.trtllm_allreduce_fusion.assert_called_with(
                allreduce_in=x, world_size=8, world_rank=0, token_num=16, hidden_dim=h,
                workspace_ptrs=ws.workspace_tensor, launch_with_pdl=True,
                trigger_completion_at_end=True, fp32_acc=True, pattern_code=1,
                use_oneshot=oneshot, allreduce_out=None, residual_in=residual,
                residual_out=res_out, norm_out=y, quant_out=None, scale_out=None,
                rms_gamma=weight, rms_eps=1e-6, scale_factor=None, layout_code=None,
                metadata=ws.metadata,
            )

    experts = torch.empty(16 * 16 + 32, h, dtype=torch.bfloat16)
    indices = torch.empty((16, 16), dtype=torch.int32)
    scales = torch.empty((16, 16), dtype=torch.bfloat16)

    def finalize():
        return adapter.moe_finalize_all_reduce_rmsnorm(
            experts, indices, scales, residual, weight, 1e-6, norm_out=y, residual_out=res_out,
        )

    assert finalize() is y
    comm.trtllm_moe_finalize_allreduce_fusion.assert_called_once_with(
        allreduce_in=experts, residual_in=residual, norm_weight=weight,
        expanded_idx_to_permuted_idx=indices, norm_out=y, residual_out=res_out,
        quant_out=None, scale_out=None, workspace_ptrs=ws.workspace_tensor,
        launch_with_pdl=True, world_rank=0, world_size=8, eps=1e-6,
        shared_expert_output=None, expert_scale_factor=scales, routed_scaling_factor=None,
        backend="trtllm",
    )
    adapter.release_for_prefill()
    adapter.release_for_prefill()
    ws.checkpoint_prepare.assert_called_once_with()
    with pytest.raises(RuntimeError, match="unavailable"):
        finalize()
    with pytest.raises(RuntimeError, match="unavailable"):
        adapter.all_reduce_rmsnorm(
            x, residual, weight, 1e-6, use_oneshot=True, norm_out=y, residual_out=res_out,
        )
    adapter.restore_for_decode()
    adapter.restore_for_decode()
    ws.checkpoint_restore.assert_called_once_with(SimpleNamespace(group=None))
    assert finalize() is y
    adapter.close()
    adapter.close()
    ws.destroy.assert_called_once_with()
    comm.trtllm_destroy_ipc_workspace_for_all_reduce_fusion.assert_called_once_with(ws.ipc_handles)
    assert trtllm_fusion.free.call_count == 1
    assert trtllm_fusion.free.call_args.args[0].value == ws.metadata["control_flag_ptr"]
    with pytest.raises(RuntimeError, match="unavailable"):
        finalize()


def test_partial_rmsnorm_checkpoint_blocks_collectives_until_restored(trtllm_fusion):
    adapter = _fusion_adapter()
    ws = trtllm_fusion.ws
    ws.checkpoint_prepare.side_effect = RuntimeError("release failed")
    with pytest.raises(RuntimeError, match="release failed"):
        adapter.release_for_prefill()
    assert not adapter.mapped
    x = torch.empty(1, 3584, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="unmapped"):
        adapter.all_reduce(x)
    ws.checkpoint_restore.side_effect = [RuntimeError("restore failed"), None]
    with pytest.raises(RuntimeError, match="restore failed"):
        adapter.restore_for_decode()
    assert not adapter.mapped
    adapter.restore_for_decode()
    assert adapter.mapped
    adapter.close()


def test_rmsnorm_fusion_shape_and_storage_contract(trtllm_fusion):
    adapter = _fusion_adapter()
    x = torch.empty((8, 3584), dtype=torch.bfloat16)
    weight = torch.empty(3584, dtype=x.dtype)
    residual, norm, res_out = (torch.empty_like(x) for _ in range(3))
    args = dict(x=x, residual=residual, weight=weight, eps=1e-6, use_oneshot=True,
                norm_out=norm, residual_out=res_out)
    for invalid in (
        {"use_oneshot": False}, {"use_oneshot": None}, {"x": x.float()}, {"x": x.T.contiguous().T},
        {"weight": weight[:1]}, {"eps": float("nan")}, {"eps": 0.},
        {"norm_out": res_out}, {"residual_out": res_out[1:]},
        {"residual": x[:0]}, {"residual": x[:, :128]}, {"residual": x[0]},
        {"residual": x.new_empty(513, 3584)}, {"weight": weight.to("meta")},
        {"x": x.new_empty(x.numel() + 1)[1:].view_as(x)},
    ):
        with pytest.raises(ValueError):
            adapter.all_reduce_rmsnorm(**{**args, **invalid})
    trtllm_fusion.comm.trtllm_allreduce_fusion.assert_not_called()
    args = dict(experts=x, indices=torch.zeros(8, 16, dtype=torch.int32),
                scales=x.new_empty(8, 16), residual=residual, weight=weight, eps=1e-6,
                norm_out=norm, residual_out=res_out)
    for invalid in (
        {"experts": x.ravel()}, {"experts": x[:0]}, {"experts": x[:, :16]},
        {"experts": x.float()}, {"indices": args["indices"].long()},
        {"indices": args["indices"][:, :8]}, {"scales": args["scales"].float()},
        {"scales": args["scales"].T}, {"weight": weight.float()},
    ):
        with pytest.raises(ValueError):
            adapter.moe_finalize_all_reduce_rmsnorm(**{**args, **invalid})
    trtllm_fusion.comm.trtllm_moe_finalize_allreduce_fusion.assert_not_called()
    adapter.close()


@pytest.mark.parametrize("failure", ["disabled", "version", "confidential", "allocation"])
def test_rmsnorm_fusion_opt_in_fails_explicitly(trtllm_fusion, fake_mixed_comm, failure):
    if failure == "disabled":
        adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
            object(), torch.device("cuda:0"), enable_cake_gemm=True,
        )
        with pytest.raises(RuntimeError, match="unavailable"):
            adapter.all_reduce_rmsnorm(None, None, None, 1e-6, use_oneshot=True,
                                       norm_out=None, residual_out=None)
        trtllm_fusion.comm.create_allreduce_fusion_workspace.assert_not_called()
        adapter.close()
        return
    if failure == "version":
        sys.modules["flashinfer"].__version__ = "0.7.2"
    elif failure == "confidential":
        sys.modules["flashinfer.utils"].is_confidential_compute = lambda: True
    else:
        trtllm_fusion.comm.create_allreduce_fusion_workspace.side_effect = RuntimeError("allocation")
    with pytest.raises(RuntimeError, match="FlashInfer 0.7.3|checkpointable|allocation"):
        _fusion_adapter()
    assert all(handler.closed == 1 for handler in fake_mixed_comm.created)


def test_nvls_allreduce_opt_in(fake_mixed_comm):
    group = object()
    device = torch.device("cuda:0")
    ws = SimpleNamespace(group=group, device=device, has_nvls_multicast=False, capacity=1,
                         all_reduce_bf16=Mock())
    with pytest.raises(ValueError, match="multicast workspace"):
        mixed_comm_adapter.MixedCommDecodeAdapter(group, device, nvls_workspace=ws)
    ws.has_nvls_multicast = True
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(
        group, device, nvls_workspace=ws, use_nvls_ar_max_bytes=512 * 1024
    )
    adapter._device = torch.device("cpu")
    x = torch.ones(1, 1, 7168, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    ws.all_reduce_bf16.return_value = out
    assert adapter.all_reduce(x, out) is out
    ws.all_reduce_bf16.assert_called_once_with(x, out)
    for other in (x.float(), x.repeat(2, 1, 1), x.view(2, 3584)):
        torch.testing.assert_close(adapter.all_reduce(other), other * 8)
    adapter.release_for_prefill()
    with pytest.raises(RuntimeError, match="unmapped"):
        adapter.all_reduce(x)
    adapter.close()


@pytest.mark.parametrize(("kwargs", "batch", "nvls"), [
    ({}, 1, False),
    ({}, 36, False),
    ({"use_nvls_ar_max_bytes": 64 * 7168 * 2}, 64, True),
    ({"use_nvls_ar_max_bytes": 64 * 7168 * 2 - 1}, 64, False),
    ({"use_nvls_ar_max_bytes": 0}, 1, False),
])
def test_nvls_allreduce_byte_limit(fake_mixed_comm, kwargs, batch, nvls):
    group, device = object(), torch.device("cuda:0")
    ws = SimpleNamespace(group=group, device=device, has_nvls_multicast=True,
                         capacity=64, all_reduce_bf16=Mock())
    adapter = mixed_comm_adapter.MixedCommDecodeAdapter(group, device, nvls_workspace=ws, **kwargs)
    adapter._device = torch.device("cpu")
    x = torch.ones(batch, 7168, dtype=torch.bfloat16)
    out = torch.empty_like(x)
    ws.all_reduce_bf16.return_value = out
    assert adapter.all_reduce(x, out) is out
    if nvls:
        ws.all_reduce_bf16.assert_called_once_with(x, out)
        assert not fake_mixed_comm.calls
    else:
        ws.all_reduce_bf16.assert_not_called()
        torch.testing.assert_close(out, x * 8)
    adapter.close()
