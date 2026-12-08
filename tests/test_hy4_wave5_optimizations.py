"""CPU contracts for one-hop DP collectives and boundary-synced decode buckets."""

import ast
import inspect
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from batchgen.models.hy.hy_v4 import decode_cuda_graph as graph_module
from batchgen.models.hy.hy_v4.Parallel_Strategy_Manager import HyV4ParallelStrategyManager
from batchgen.models.hy.hy_v4.decode_cuda_graph import HyV4DecodeStepGraph
from batchgen.models.wrappers import AttnWrapperBase
from tests.test_hy4_wave1_optimizations import (
    _CpuPointer,
    _KernelLaunch,
    _install_cpu_tl,
    _small_config,
)


def _graph(dp=4, dp_rank=1, tp=8, device="cpu", group=None):
    return HyV4DecodeStepGraph(
        torch.nn.Module(), _small_config(), device=torch.device(device),
        rank=dp_rank * tp, world_size=dp * tp, tp_size=tp, tp_rank=0,
        tp_group=None, dp_group=group, max_context_length=32,
        shared_expert_weights={},
    )


def _one_hop_graph(monkeypatch, dp=4, dp_rank=1):
    graph = _graph(dp, dp_rank)
    graph.device = torch.device("cuda")
    graph.dp_group = object()
    graph._dp_ranks = tuple(range(0, dp * 8, 8))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: True))
    graph._dp_comm = None
    return graph


@pytest.fixture
def resident(monkeypatch):
    # The resident layer imports CUDA kernels; only its boundary state is used.
    module = ModuleType("batchgen.moe.fused_moe_bf16_resident")

    class Resident:
        num_tokens_per_rank = None

        @classmethod
        def set_num_tokens_per_rank(cls, value):
            cls.num_tokens_per_rank = int(value)

    module.ResidentEPMoELayer = Resident
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return Resident


@pytest.mark.parametrize("dp", [2, 3, 4])
@pytest.mark.parametrize("ndim,dtype", [(1, torch.int32), (2, torch.bfloat16)])
def test_one_hop_all_gather_peers_self_copy_and_waits(monkeypatch, dp, ndim, dtype):
    # Exercise every self position and strided input, including BF16 bit payloads.
    for rank in range(dp):
        graph = _one_hop_graph(monkeypatch, dp, rank)
        raw = torch.arange(dp * 18, dtype=torch.int16).reshape(dp, 3, 6)
        raw[:, 0, :3] = torch.tensor([0, -32768, 32705], dtype=torch.int16)
        inputs = [raw[p].view(torch.bfloat16)[:, ::2] if ndim == 2
                  else torch.arange(p * 6, (p + 1) * 6, dtype=dtype)[::2]
                  for p in range(dp)]
        local = inputs[rank]
        output = torch.empty((dp * local.shape[0], *local.shape[1:]), dtype=dtype)
        waits = []
        monkeypatch.setattr(dist, "P2POp", lambda op, tensor, peer, group:
                            SimpleNamespace(op=op, tensor=tensor, peer=peer, group=group))

        def exchange(
            ops,
            *,
            _rank=rank,
            _graph=graph,
            _output=output,
            _local=local,
            _waits=waits,
            _inputs=inputs,
        ):
            peers = [p for p in range(dp) if p != _rank]
            assert [(op.op, op.peer) for op in ops] == [
                pair for p in peers for pair in ((dist.isend, p * 8), (dist.irecv, p * 8))
            ]
            assert all(op.group is _graph.dp_group for op in ops)
            assert torch.equal(_output[_rank * 3:(_rank + 1) * 3].view(torch.int16),
                               _local.contiguous().view(torch.int16))
            requests = []
            for i, op in enumerate(ops):
                if op.op is dist.isend:
                    assert op.tensor.is_contiguous()
                    assert torch.equal(op.tensor.view(torch.int16), _local.contiguous().view(torch.int16))
                else:
                    assert op.tensor.storage_offset() == (op.peer // 8) * _local.numel()

                def wait(i=i, op=op, _w=_waits, _inp=_inputs):
                    _w.append(i)
                    if op.op is dist.irecv:
                        op.tensor.copy_(_inp[op.peer // 8])

                requests.append(SimpleNamespace(wait=wait))
            return requests

        monkeypatch.setattr(dist, "batch_isend_irecv", exchange)
        graph._dp_all_gather(output, local)
        assert torch.equal(output.view(torch.int16), torch.cat(inputs).view(torch.int16))
        assert waits == list(range(2 * (dp - 1)))


def _cpu_sum_kernel(monkeypatch):
    """Execute the actual Triton function body with bounds-checked CPU pointers."""
    tree = ast.parse(inspect.getsource(graph_module))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_sum_dp_slices_bf16")
    fn.decorator_list = []
    tl = SimpleNamespace(constexpr=int)
    _install_cpu_tl(tl)
    namespace = {"tl": tl}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<dp-sum-cpu>", "exec"), namespace)
    calls, reads = [], []

    def launch(grid, args, kwargs):
        recv, out, n, dp, block = args
        assert grid == ((n + block - 1) // block,)
        calls.append((recv.dtype, out.dtype, n, dp))
        for program in range(grid[0]):
            tl.program_id = lambda axis, _p=program: _p
            namespace[fn.name](_CpuPointer(recv, reads=reads), _CpuPointer(out), n, dp, block)

    monkeypatch.setattr(graph_module, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b))
    monkeypatch.setattr(graph_module, "_sum_dp_slices_bf16", _KernelLaunch(launch), raising=False)
    return calls, reads


@pytest.mark.parametrize("dp", [2, 3, 4])
@pytest.mark.parametrize("shape,dtype", [
    ((3, 97), torch.bfloat16), ((7,), torch.bfloat16),
    ((3, 5), torch.float32), ((2, 3, 5), torch.float32),
])
def test_one_hop_reduce_scatter_exchange_and_fp32_sum(monkeypatch, dp, shape, dtype):
    graph = _one_hop_graph(monkeypatch, dp)
    calls, reads = _cpu_sum_kernel(monkeypatch)
    # BF16 sequential rounding would lose the second peer's contribution.
    values = [256.0, 1.0, -256.0, 0.5][:dp]
    peer_inputs = [torch.full((dp * shape[0], *shape[1:]), value, dtype=dtype)
                   for value in values]
    for rank in range(dp):
        graph.dp_rank = rank
        chunks = [value.chunk(dp)[rank] for value in peer_inputs]
        expected = torch.stack(chunks).sum(0, dtype=torch.float32).to(dtype)
        # Non-contiguous source is packed before all-to-all.
        storage = torch.empty((*peer_inputs[rank].shape, 2), dtype=dtype)
        source = storage[..., 0]
        source.copy_(peer_inputs[rank])
        output_storage = torch.full((2 * shape[0], *shape[1:]), -17, dtype=dtype)
        output = output_storage[:shape[0]]
        exchanges = []

        def exchange(recv, inp, *, group, _rank=rank, _exchanges=exchanges, _chunks=chunks):
            assert group is graph.dp_group
            assert inp.is_contiguous() and recv.is_contiguous()
            assert torch.equal(inp, peer_inputs[_rank])
            _exchanges.append(recv)
            recv.copy_(torch.cat(_chunks))

        monkeypatch.setattr(dist, "all_to_all_single", exchange)
        graph._dp_reduce_scatter(output, source)
        assert len(exchanges) == 1 and exchanges[0].dtype == dtype
        assert torch.equal(output, expected)
        assert torch.all(output_storage[shape[0]:] == -17)
    if dtype == torch.bfloat16 and len(shape) == 2:
        assert len(calls) == dp
        # One load per input element, including the masked final block.
        assert sum(indices.numel() for indices in reads) == dp * dp * output.numel()
    else:
        assert calls == []


@pytest.mark.parametrize("dp", [2, 3, 4])
def test_pynccl_one_hop_all_gather_and_reduce_scatter(monkeypatch, dp):
    """Primary CUDA path uses grouped PyNccl send/recv directly on current stream."""
    tree = ast.parse(inspect.getsource(graph_module))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              and n.name == "_sum_dp_self_and_peers_bf16")
    fn.decorator_list = []
    tl = SimpleNamespace(constexpr=int)
    _install_cpu_tl(tl)
    ns = {"tl": tl}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<dp-self-peers-cpu>", "exec"), ns)

    def launch(grid, args, kwargs):
        self_t, peers_t, out_t, n, n_peers, block = args
        assert grid == ((n + block - 1) // block,)
        assert n_peers == dp - 1
        for p in range(grid[0]):
            tl.program_id = lambda axis, _p=p: _p
            ns[fn.name](_CpuPointer(self_t), _CpuPointer(peers_t), _CpuPointer(out_t), n, n_peers, block)

    monkeypatch.setattr(graph_module, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b))
    monkeypatch.setattr(graph_module, "_sum_dp_self_and_peers_bf16", _KernelLaunch(launch), raising=False)
    monkeypatch.setattr(dist, "batch_isend_irecv", Mock(side_effect=AssertionError("unexpected pg P2P")))
    monkeypatch.setattr(dist, "all_to_all_single", Mock(side_effect=AssertionError("unexpected pg A2A")))

    values = [256.0, 1.0, -256.0, 0.5][:dp]
    for rank in range(dp):
        graph = _one_hop_graph(monkeypatch, dp, rank)
        events = []
        sent, recvd = [], []

        def nccl_start(_ev=events):
            _ev.append("start")

        def nccl_end(_ev=events):
            _ev.append("end")

        inputs = [torch.full((3, 5), float(p + 1), dtype=torch.bfloat16) for p in range(dp)]
        rs_inputs = [torch.full((dp * 3, 5), values[p], dtype=torch.bfloat16) for p in range(dp)]

        def send(t, dst, _sent=sent):
            _sent.append((dst, t.clone()))

        def recv_ag(t, src, _recvd=recvd, _inp=inputs):
            _recvd.append(src)
            t.copy_(_inp[src])

        comm = SimpleNamespace(
            change_state=lambda **kw: nullcontext(),
            nccl=SimpleNamespace(ncclGroupStart=nccl_start, ncclGroupEnd=nccl_end),
            send=send,
            recv=recv_ag,
        )
        graph._dp_comm = comm
        out_ag = torch.empty((dp * 3, 5), dtype=torch.bfloat16)
        graph._dp_all_gather(out_ag, inputs[rank])
        assert events == ["start", "end"]
        assert [dst for dst, _ in sent] == [p for p in range(dp) if p != rank]
        assert recvd == [p for p in range(dp) if p != rank]
        assert torch.equal(out_ag, torch.cat(inputs))

        # ReduceScatter via PyNccl grouped P2P (no self-to-self send/recv).
        events.clear()
        sent.clear()
        recvd.clear()

        def recv_rs(t, src, _recvd=recvd, _rs=rs_inputs, _r=rank):
            _recvd.append(src)
            t.copy_(_rs[src][_r * 3:(_r + 1) * 3])

        comm.recv = recv_rs
        out_rs = torch.empty((3, 5), dtype=torch.bfloat16)
        graph._dp_reduce_scatter(out_rs, rs_inputs[rank])
        assert events == ["start", "end"]
        assert [dst for dst, _ in sent] == [p for p in range(dp) if p != rank]
        assert recvd == [p for p in range(dp) if p != rank]
        expected_rs = torch.stack([t[rank * 3:(rank + 1) * 3] for t in rs_inputs]).sum(0, dtype=torch.float32).to(torch.bfloat16)
        assert torch.equal(out_rs, expected_rs)


@pytest.mark.parametrize("reason", ["large_dp", "cpu_device", "cpu_tensor", "no_ranks", "no_group"])
@pytest.mark.parametrize("custom_comm", [False, True])
def test_collective_dispatch_outside_one_hop_contract(monkeypatch, reason, custom_comm):
    dp = 5 if reason == "large_dp" else 4
    graph = _one_hop_graph(monkeypatch, dp)
    if reason == "cpu_device":
        graph.device = torch.device("cpu")
    elif reason == "cpu_tensor":
        monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _: False))
    elif reason == "no_ranks":
        graph._dp_ranks = None
    elif reason == "no_group":
        graph.dp_group = None
    local = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    gathered = torch.empty(dp * 2, 3)
    output = torch.empty_like(local)
    calls = []

    def gather(out, inp, **kw):
        calls.append(("AG", kw))
        out.copy_(inp.repeat(dp, 1))

    def scatter(out, inp, **kw):
        calls.append(("RS", kw))
        out.copy_(inp[:2] * dp)

    if custom_comm:
        graph._dp_comm = SimpleNamespace(change_state=lambda **kw: nullcontext(),
                                         all_gather=gather, reduce_scatter=scatter)
    else:
        graph._dp_comm = None
        monkeypatch.setattr(dist, "all_gather_into_tensor", gather)
        monkeypatch.setattr(dist, "reduce_scatter_tensor", scatter)
    monkeypatch.setattr(dist, "batch_isend_irecv", Mock(side_effect=AssertionError("unexpected P2P")))
    monkeypatch.setattr(dist, "all_to_all_single", Mock(side_effect=AssertionError("unexpected A2A")))
    graph._dp_all_gather(gathered, local)
    graph._dp_reduce_scatter(output, gathered)
    assert torch.equal(gathered, local.repeat(dp, 1))
    assert torch.equal(output, local * dp)
    assert [kind for kind, _ in calls] == ["AG", "RS"]
    assert calls[1][1]["op"] == dist.ReduceOp.SUM
    if not custom_comm:
        assert all(kw["group"] is graph.dp_group for _, kw in calls)


@pytest.mark.parametrize("bad", ["shape", "dtype", "stride"])
def test_one_hop_invalid_outputs_fail_before_communication(monkeypatch, bad):
    graph = _one_hop_graph(monkeypatch)
    local = torch.ones(3, 5)
    gathered = {"shape": torch.empty(11, 5), "dtype": torch.empty(12, 5, dtype=torch.int32),
                "stride": torch.empty(12, 10)[:, ::2]}[bad]
    output = {"shape": torch.empty(2, 5), "dtype": torch.empty(3, 5, dtype=torch.int32),
              "stride": torch.empty(3, 10)[:, ::2]}[bad]
    p2p, a2a = Mock(), Mock()
    monkeypatch.setattr(dist, "batch_isend_irecv", p2p)
    monkeypatch.setattr(dist, "all_to_all_single", a2a)
    with pytest.raises(ValueError, match="all-gather output"):
        graph._dp_all_gather(gathered, local)
    with pytest.raises(ValueError, match="reduce-scatter output"):
        graph._dp_reduce_scatter(output, local.repeat(4, 1))
    p2p.assert_not_called()
    a2a.assert_not_called()


def test_missing_triton_fails_without_collective_fallback(monkeypatch):
    graph = _one_hop_graph(monkeypatch)
    monkeypatch.setattr(graph_module, "triton", None)
    a2a = Mock()
    monkeypatch.setattr(dist, "all_to_all_single", a2a)
    with pytest.raises(RuntimeError, match="requires Triton"):
        graph._dp_reduce_scatter(torch.empty(3, 5, dtype=torch.bfloat16),
                                 torch.ones(12, 5, dtype=torch.bfloat16))
    a2a.assert_not_called()


@pytest.mark.parametrize("ranks", [(0, 8, 16, 24), (0, 8, 16), (0, 16, 8, 24)])
def test_constructor_resolves_and_validates_group_order(monkeypatch, ranks):
    class Group:
        pass

    group = Group()
    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kw: None)
    lookup = Mock(return_value=list(ranks))
    monkeypatch.setattr(dist, "get_process_group_ranks", lookup)
    if ranks == (0, 8, 16, 24):
        assert _graph(group=group)._dp_ranks == ranks
    else:
        with pytest.raises(ValueError, match="DP group ranks"):
            _graph(group=group)
    lookup.assert_called_once_with(group)


def test_cpu_mock_group_does_not_need_rank_registry(monkeypatch):
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    lookup = Mock(side_effect=AssertionError("CPU emulator has no registered ranks"))
    monkeypatch.setattr(dist, "get_process_group_ranks", lookup)
    assert _graph(group=object())._dp_ranks is None
    lookup.assert_not_called()


@pytest.mark.parametrize("dp", [2, 3, 4, 5])
def test_one_hop_constructor_allocates_pynccl(monkeypatch, dp):
    import batchgen.distributed.device_communicators.pynccl as pynccl

    class Group:
        pass

    group = Group()
    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: list(range(dp)))
    monkeypatch.setattr(dist, "all_reduce", lambda *args, **kw: None)
    original_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw:
                        original_tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    comm = SimpleNamespace(available=True)
    allocate = Mock(return_value=comm)
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", allocate)
    graph = _graph(dp=dp, tp=1, device="cuda", group=group)
    allocate.assert_called_once_with(group, device=torch.device("cuda"))
    assert graph._dp_comm is comm


@pytest.fixture
def no_gloo(monkeypatch):
    call = Mock(side_effect=AssertionError("decode bucket must not synchronize"))
    monkeypatch.setattr(dist, "all_reduce", call)
    yield call
    call.assert_not_called()


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 96, 128])
def test_exact_boundary_bucket(batch, resident, no_gloo):
    graph = _graph()
    graph.dp_gloo_group = object()
    resident.num_tokens_per_rank = 99  # Exact count must override this source.
    graph.set_synced_max_group_batch(batch)
    assert graph._synced_bucket(batch) == batch
    assert graph._synced_bucket(0) == batch


@pytest.mark.parametrize("batch,expected", [(0, None), (129, None)])
def test_empty_world_and_over_bucket(batch, expected, resident, no_gloo, caplog):
    graph = _graph()
    graph.dp_gloo_group = object()
    graph.set_synced_max_group_batch(batch)
    assert graph._synced_bucket(batch) is expected
    if batch:
        assert "exceeds top bucket 128" in caplog.text


@pytest.mark.parametrize("exact,ntp,local", [(96, 100, 97), (None, 12, 97), (None, 0, 0), (None, None, 1)])
def test_missing_or_exceeded_boundary_fails_closed(exact, ntp, local, resident, no_gloo):
    graph = _graph()
    graph.dp_gloo_group = object()
    resident.num_tokens_per_rank = ntp
    graph.set_synced_max_group_batch(exact)
    with pytest.raises(RuntimeError, match="boundary-synced"):
        graph._synced_bucket(local)


def test_secondary_boundary_source_and_single_dp(resident, no_gloo):
    graph = _graph()
    resident.num_tokens_per_rank = 12
    assert graph._synced_bucket(0) == 96
    assert graph._synced_bucket(95) == 96
    graph.dp_size = 1
    graph.set_synced_max_group_batch(128)
    assert graph._synced_bucket(1) == 1
    assert graph._synced_bucket(0) is None


def test_boundary_cache_survives_begin_end_steps(monkeypatch, resident, no_gloo):
    graph = _graph()
    graph.set_synced_max_group_batch(96)
    graph._ladder_captured = True
    graph._graph_manager = object()
    graph._require_signature = lambda *args: None
    graph._statics[96] = SimpleNamespace(
        input_ids=torch.ones(96, 1, dtype=torch.int64),
        positions=torch.ones(96, dtype=torch.int32),
        cache_seqlens=torch.ones(96, dtype=torch.int32),
        num_valid_tokens=torch.ones(1, dtype=torch.int32),
    )
    phase = SimpleNamespace(phase="decode", cur_batch=[], max_seqlen=0,
                            gpu_paged_kv_manager=object(), gpu_paged_kv_manager_aux=object())
    monkeypatch.setattr(AttnWrapperBase, "current_phase_state", staticmethod(lambda: phase))
    for _ in range(3):
        assert graph.begin_decode_step(torch.empty(0, 1, dtype=torch.int64))
        assert graph._step_bucket == 96 and graph._step_bsz == 0
        graph.end_decode_step()
        assert graph._synced_max_group_batch == 96


def test_manager_boundary_order_invalidates_then_propagates_exact_max(resident, no_gloo):
    manager = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    manager.world_size = 32
    manager._decode_graph = _graph()
    manager.set_rank_token_counts(torch.full((32,), 128, dtype=torch.int64))
    manager.set_num_tokens_per_rank(1)
    assert manager._synced_max_group_batch is None
    assert manager._decode_graph._synced_max_group_batch is None
    assert manager._decode_graph._synced_bucket(0) == 8
    counts = torch.tensor([0, 1, 2, 4], dtype=torch.int64).repeat_interleave(8)
    manager.set_rank_token_counts(counts)
    assert manager._synced_max_group_batch == 4
    assert manager._decode_graph._synced_bucket(0) == 4
    # The cache is an integer snapshot, not an alias to a worker scratch tensor.
    counts.fill_(128)
    assert manager._decode_graph._synced_bucket(1) == 4
    manager.set_num_tokens_per_rank(12)
    assert manager._synced_max_group_batch is None
    assert manager._decode_graph._synced_bucket(0) == 96


@pytest.mark.parametrize("counts", [torch.zeros(31, dtype=torch.int64),
    torch.zeros(4, 8, dtype=torch.int64), torch.zeros(32),
    torch.tensor([-1] + [96] * 31, dtype=torch.int64)])
def test_manager_rejects_invalid_boundary_counts(counts):
    manager = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    manager.world_size = 32
    manager._decode_graph = Mock()
    with pytest.raises(ValueError, match="rank token count"):
        manager.set_rank_token_counts(counts)
    assert not manager._decode_graph.mock_calls


def test_late_graph_construction_inherits_boundary_max(monkeypatch, resident, no_gloo):
    manager = HyV4ParallelStrategyManager.__new__(HyV4ParallelStrategyManager)
    manager.world_size, manager.global_rank = 32, 0
    manager._decode_graph = None
    manager.set_num_tokens_per_rank(1)
    manager.set_rank_token_counts(torch.tensor([0, 1, 2, 4]).repeat_interleave(8))
    config = SimpleNamespace(first_k_dense_replace=1,
                             layout=SimpleNamespace(attention=SimpleNamespace(group_size=8)))
    model_config = _small_config()
    instance = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[object()])),
                               weight_copy_task=object())
    manager.default_prefill_moe_mode = lambda: "resident_ep"
    manager.configure_decoding = lambda *args: config
    manager._can_persist_phase_instances = lambda: True
    manager._assemble_phase = lambda *args: instance
    manager._materialize_phase = lambda *args: None
    manager._ensure_attn_tp_group = lambda *args: None
    manager._ensure_dp_groups = lambda *args: (None, None)
    manager._cuda_device = lambda *args: torch.device("cpu")
    manager.parameter_server = manager.core_engine = None
    manager.prefill_instance = manager.decode_instance = manager._active_phase = None
    manager._resident_ep_built = True
    manager._decode_eplb_shards, manager._decode_eplb_tables = {}, None
    manager.loaded_model_config = model_config
    manager.engine_config = SimpleNamespace(GPU_Buffer_Config=SimpleNamespace(max_context_length=32))
    key = SimpleNamespace(phase="decode", prefill_moe_mode="resident_ep")
    manager.phase_enter(key, SimpleNamespace(comm=object(), max_num_seq=4))
    assert isinstance(manager._decode_graph, HyV4DecodeStepGraph)
    assert manager._decode_graph._synced_max_group_batch == 4
    assert manager._decode_graph._synced_bucket(0) == 4


def test_bf16_2d_reduction_never_allocates_a_torch_fp32_sum(monkeypatch):
    graph = _one_hop_graph(monkeypatch)
    _cpu_sum_kernel(monkeypatch)
    monkeypatch.setattr(dist, "all_to_all_single", lambda recv, inp, **kw: recv.copy_(inp))
    monkeypatch.setattr(torch, "sum", Mock(side_effect=AssertionError("FP32 tensor temporary")))
    output = torch.empty(3, 97, dtype=torch.bfloat16)
    graph._dp_reduce_scatter(output, torch.ones(12, 97, dtype=torch.bfloat16))
    assert torch.all(output == 4)


@pytest.mark.parametrize("operation", ["gather", "scatter"])
def test_one_hop_communication_errors_propagate(monkeypatch, operation):
    graph = _one_hop_graph(monkeypatch)
    failure = Mock(side_effect=RuntimeError("injected communication error"))
    monkeypatch.setattr(dist, "P2POp", lambda *a, **kw: object())
    monkeypatch.setattr(dist, "batch_isend_irecv", failure)
    monkeypatch.setattr(dist, "all_to_all_single", failure)
    with pytest.raises(RuntimeError, match="injected communication error"):
        if operation == "gather":
            graph._dp_all_gather(torch.empty(12, 5), torch.ones(3, 5))
        else:
            graph._dp_reduce_scatter(torch.empty(3, 5), torch.ones(12, 5))
    failure.assert_called_once()
