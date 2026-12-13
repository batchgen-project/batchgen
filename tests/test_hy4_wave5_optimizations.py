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


def _graph(dp=4, dp_rank=1, tp=8, device="cpu", group=None, world_gloo_group=None):
    return HyV4DecodeStepGraph(
        torch.nn.Module(), _small_config(), device=torch.device(device),
        rank=dp_rank * tp, world_size=dp * tp, tp_size=tp, tp_rank=0,
        tp_group=None, dp_group=group, world_gloo_group=world_gloo_group,
        max_context_length=32, shared_expert_weights={},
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
    module = ModuleType("batchgen.ops.moe.fused_moe_bf16_resident")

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
        def __init__(self, backend="nccl"):
            self.backend = backend

    group = Group("nccl")
    gloo_group = Group("gloo")
    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda g=None: "nccl" if g is None else g.backend)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: list(range(dp)))
    all_reduce_calls = []

    def fake_all_reduce(tensor, op=None, group=None):
        assert tensor.device.type == "cpu"
        all_reduce_calls.append((int(tensor.item()), op, group))

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)
    original_tensor = torch.tensor
    monkeypatch.setattr(torch, "tensor", lambda *a, **kw:
                        original_tensor(*a, **{**kw, "device": "cpu"}))
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(
        pynccl, "NCCLLibrary", lambda *a, **kw: SimpleNamespace(ncclGetUniqueId=lambda: b"")
    )
    comm = SimpleNamespace(available=True)
    allocate = Mock(return_value=comm)
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", allocate)
    graph = _graph(dp=dp, tp=1, device="cuda", group=group, world_gloo_group=gloo_group)
    assert all_reduce_calls[0] == (1, dist.ReduceOp.MIN, gloo_group)
    assert all_reduce_calls[1] == (1, dist.ReduceOp.MIN, gloo_group)
    allocate.assert_called_once_with(group, device=torch.device("cuda"))
    assert graph._dp_comm is comm


def test_constructor_coordinates_nccl_probe_and_fails_fast_preserving_cause(monkeypatch):
    import batchgen.distributed.device_communicators.pynccl as pynccl

    class Group:
        def __init__(self, backend="nccl"):
            self.backend = backend

    group = Group("nccl")
    gloo_group = Group("gloo")
    monkeypatch.setattr(dist, "ProcessGroup", Group)
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda g=None: "nccl" if g is None else g.backend)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda _: [0, 1])
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)

    # Case 0: Real NCCL world without pre-established CPU Gloo control group fails fast before Phase 1.
    with pytest.raises(ValueError, match="world_gloo_group is required"):
        _graph(dp=2, tp=1, device="cuda", group=group)
    with pytest.raises(ValueError, match="must use the CPU 'gloo' backend"):
        _graph(dp=2, tp=1, device="cuda", group=group, world_gloo_group=group)

    # Case 1: Local rank fails NCCLLibrary() -> coordinates global CPU Gloo MIN all_reduce and raises preserving cause.
    root_err = OSError("libnccl.so.2 missing")
    monkeypatch.setattr(pynccl, "NCCLLibrary", Mock(side_effect=root_err))
    allocate = Mock()
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", allocate)
    seen_min = []

    def record_cpu_all_reduce(t, op=None, group=None):
        assert t.device.type == "cpu"
        seen_min.append((int(t.item()), group))

    monkeypatch.setattr(dist, "all_reduce", record_cpu_all_reduce)
    with pytest.raises(RuntimeError, match="NCCL pre-bootstrap probe failed") as exc_info:
        _graph(dp=2, tp=1, device="cuda", group=group, world_gloo_group=gloo_group)
    assert exc_info.value.__cause__ is root_err
    assert seen_min == [(0, gloo_group)]
    allocate.assert_not_called()

    # Case 2: Remote peer failed NCCLLibrary() (MIN reduces 1 -> 0) -> healthy rank fails before bootstrap.
    monkeypatch.setattr(
        pynccl, "NCCLLibrary", lambda *a, **kw: SimpleNamespace(ncclGetUniqueId=lambda: b"")
    )
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: t.fill_(0))
    with pytest.raises(RuntimeError, match="NCCL pre-bootstrap probe failed"):
        _graph(dp=2, tp=1, device="cuda", group=group, world_gloo_group=gloo_group)
    allocate.assert_not_called()

    # Case 3: NCCLLibrary probes ok on all ranks, but PyNcclCommunicator returns available=False -> fail fast.
    monkeypatch.setattr(dist, "all_reduce", lambda t, op=None, group=None: None)
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", Mock(return_value=SimpleNamespace(available=False)))
    with pytest.raises(RuntimeError, match="refusing silent ProcessGroup fallback"):
        _graph(dp=2, tp=1, device="cuda", group=group, world_gloo_group=gloo_group)


@pytest.mark.parametrize(
    "fail_phase",
    ["nccl_load", "nccl_unique_id", "cuda_oom", "dp_comm_unavailable", "tp_comm_unavailable"],
)
def test_orthogonal_tp8_dp4_single_rank_nccl_failure_aborts_all_32_ranks(monkeypatch, fail_phase):
    """Single-rank failure on rank 0 aborts ALL 32 ranks across orthogonal DP4 x TP8 groups.

    In ``cuda_oom`` mode, EVERY CUDA tensor allocation on rank 0 raises immediately from the very
    first call (no prior CUDA allocations permitted), proving consensus runs purely over CPU Gloo.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import batchgen.distributed.device_communicators.pynccl as pynccl

    class MinGroup:
        def __init__(self, size):
            self.inputs = [None] * size
            self.outputs = [None] * size
            self.barrier = threading.Barrier(size, timeout=5.0)

        def reduce(self, rank, tensor):
            assert tensor.device.type == "cpu"
            self.inputs[rank], self.outputs[rank] = tensor.clone(), tensor
            self.barrier.wait()
            if rank == 0:
                mn = torch.stack(self.inputs).amin(0)
                for out in self.outputs:
                    out.copy_(mn)
            self.barrier.wait()

    world_gloo = MinGroup(32)
    tp_groups = [MinGroup(8) for _ in range(4)]
    dp_groups = [MinGroup(4) for _ in range(8)]
    ctx = threading.local()
    root_err = OSError("rank0 libnccl missing")
    uid_err = RuntimeError("rank0 ncclGetUniqueId failed")
    oom_err = RuntimeError("rank0 immediate first-call CUDA OOM")
    destroyed = []
    orig_ones = torch.ones
    orig_empty = torch.empty
    orig_tensor = torch.tensor

    def _is_cuda_device(dev) -> bool:
        return dev is not None and torch.device(dev).type == "cuda"

    def fake_ones(*a, **kw):
        if fail_phase == "cuda_oom" and ctx.rank == 0 and _is_cuda_device(kw.get("device")):
            raise oom_err
        return orig_ones(*a, **{**kw, "device": "cpu"})

    def fake_empty(*a, **kw):
        if fail_phase == "cuda_oom" and ctx.rank == 0 and _is_cuda_device(kw.get("device")):
            raise oom_err
        return orig_empty(*a, **{**kw, "device": "cpu"})

    def fake_tensor(*a, **kw):
        if fail_phase == "cuda_oom" and ctx.rank == 0 and _is_cuda_device(kw.get("device")):
            raise oom_err
        return orig_tensor(*a, **{**kw, "device": "cpu"})

    def fake_nccl_lib(*a, **kw):
        if fail_phase == "nccl_load" and ctx.rank == 0:
            raise root_err
        def fake_uid():
            if fail_phase == "nccl_unique_id" and ctx.rank == 0:
                raise uid_err
            return b"\x00" * 128
        return SimpleNamespace(ncclGetUniqueId=fake_uid)

    def fake_pynccl(grp, device=None):
        is_dp = getattr(grp, "group_name", "").startswith("dp")
        avail = not (
            ctx.rank == 0
            and (
                (fail_phase == "dp_comm_unavailable" and is_dp)
                or (fail_phase == "tp_comm_unavailable" and not is_dp)
            )
        )
        return SimpleNamespace(available=avail, destroy=lambda r=ctx.rank: destroyed.append(r))

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda grp: list(grp.ranks))
    monkeypatch.setattr(dist, "all_reduce", lambda buf, *, group=None, op=None:
                        group.collective.reduce(group.rank, buf))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "Stream", lambda **kw: object())
    monkeypatch.setattr(torch.cuda, "Event", lambda: object())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch, "ones", fake_ones)
    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch, "tensor", fake_tensor)
    monkeypatch.setattr(pynccl, "NCCLLibrary", fake_nccl_lib)
    monkeypatch.setattr(pynccl, "PyNcclCommunicator", fake_pynccl)

    def run_rank(r):
        ctx.rank = r
        d, t = divmod(r, 8)
        try:
            HyV4DecodeStepGraph(
                torch.nn.Module(), _small_config(), device=torch.device("cuda"),
                rank=r, world_size=32, tp_size=8, tp_rank=t,
                tp_group=SimpleNamespace(
                    collective=tp_groups[d], rank=t, group_name=f"tp{d}",
                    ranks=[d * 8 + i for i in range(8)],
                ),
                dp_group=SimpleNamespace(
                    collective=dp_groups[t], rank=d, group_name=f"dp{t}",
                    ranks=[i * 8 + t for i in range(4)],
                ),
                world_gloo_group=SimpleNamespace(
                    collective=world_gloo, rank=r, group_name="world_gloo",
                    ranks=list(range(32)),
                ),
                max_context_length=32, shared_expert_weights={}, buckets=(8, 16),
            )
            return None
        except RuntimeError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=32) as pool:
        results = list(pool.map(run_rank, range(32)))

    assert all(isinstance(exc, RuntimeError) for exc in results)
    if fail_phase == "nccl_load":
        assert results[0].__cause__ is root_err
        assert destroyed == []
    elif fail_phase == "nccl_unique_id":
        assert results[0].__cause__ is uid_err
        assert destroyed == []
    elif fail_phase == "cuda_oom":
        assert results[0].__cause__ is oom_err
        assert destroyed == []
    elif fail_phase == "dp_comm_unavailable":
        assert len(destroyed) == 32  # all 32 ranks cleaned up dp_comm and never entered tp_comm
    else:
        assert len(destroyed) == 64  # all 32 ranks cleaned up both dp_comm and tp_comm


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
    graph.set_synced_max_group_batch(batch, generation=1)
    assert graph._synced_bucket(batch) == batch
    assert graph._synced_bucket(0) == batch


@pytest.mark.parametrize("batch,expected", [(0, None), (129, None)])
def test_empty_world_and_over_bucket(batch, expected, resident, no_gloo, caplog):
    graph = _graph()
    graph.dp_gloo_group = object()
    graph.set_synced_max_group_batch(batch, generation=1)
    assert graph._synced_bucket(batch) is expected
    if batch:
        assert "exceeds top bucket 128" in caplog.text


@pytest.mark.parametrize("exact,ntp,local", [(96, 100, 97), (None, 12, 95), (None, 12, 97), (None, 0, 0), (None, None, 1)])
def test_missing_or_exceeded_boundary_fails_closed(exact, ntp, local, resident, no_gloo):
    graph = _graph()
    graph.dp_gloo_group = object()
    resident.num_tokens_per_rank = ntp
    graph.set_synced_max_group_batch(exact, generation=1)
    with pytest.raises(RuntimeError, match="boundary-synced"):
        graph._synced_bucket(local)


def test_single_dp_and_monotonic_boundary_generation(resident, no_gloo):
    graph = _graph()
    resident.num_tokens_per_rank = 12
    # Missing exact boundary count MUST fail closed even when class-level ntp is populated.
    with pytest.raises(RuntimeError, match="boundary-synced"):
        graph._synced_bucket(0)
    # Omitting generation when dp_size > 1 MUST raise ValueError.
    with pytest.raises(ValueError, match="boundary generation is required"):
        graph.set_synced_max_group_batch(96)
    graph.set_synced_max_group_batch(96, generation=3)
    assert graph._synced_bucket(95) == 96
    # Stale generation MUST raise ValueError.
    with pytest.raises(ValueError, match="stale boundary generation"):
        graph.set_synced_max_group_batch(16, generation=2)
    # Conflicting write at the SAME generation MUST raise ValueError.
    with pytest.raises(ValueError, match="conflicting update at boundary generation"):
        graph.set_synced_max_group_batch(16, generation=3)
    # Idempotent same-generation write with identical value is permitted.
    graph.set_synced_max_group_batch(96, generation=3)
    graph.dp_size = 1
    graph.set_synced_max_group_batch(128, generation=4)
    assert graph._synced_bucket(1) == 1
    assert graph._synced_bucket(0) is None


def test_boundary_cache_survives_begin_end_steps(monkeypatch, resident, no_gloo):
    graph = _graph()
    graph.set_synced_max_group_batch(96, generation=1)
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
    manager._boundary_generation = 0
    manager._decode_graph = _graph()
    manager.set_rank_token_counts(torch.full((32,), 128, dtype=torch.int64))
    gen1 = manager._boundary_generation
    assert manager._decode_graph._boundary_generation == gen1
    manager.set_num_tokens_per_rank(1)
    assert manager._synced_max_group_batch is None
    assert manager._decode_graph._synced_max_group_batch is None
    assert manager._boundary_generation == gen1 + 1
    with pytest.raises(RuntimeError, match="boundary-synced"):
        manager._decode_graph._synced_bucket(0)
    counts = torch.tensor([0, 1, 2, 4], dtype=torch.int64).repeat_interleave(8)
    manager.set_rank_token_counts(counts)
    assert manager._synced_max_group_batch == 4
    assert manager._decode_graph._synced_bucket(0) == 4
    # The cache is an integer snapshot, not an alias to a worker scratch tensor.
    counts.fill_(128)
    assert manager._decode_graph._synced_bucket(1) == 4
    manager.set_num_tokens_per_rank(12)
    assert manager._synced_max_group_batch is None
    with pytest.raises(RuntimeError, match="boundary-synced"):
        manager._decode_graph._synced_bucket(0)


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


def test_distributed_dp4_pynccl_helpers_and_cuda_graph_replay():
    """Live 8-GPU TP2xDP4=EP8 verification of HyV4DecodeStepGraph DP4 PyNccl helpers.

    Run under:
      torchrun --standalone --nproc_per_node=8 -m pytest -v \\
        tests/test_hy4_wave5_optimizations.py -k distributed_dp4_pynccl
    """
    import os

    world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size_env != 8 or not torch.cuda.is_available() or torch.cuda.device_count() < 8:
        pytest.skip("requires 8-GPU torchrun (WORLD_SIZE=8 with >=8 CUDA devices)")

    created_pg = False
    if not dist.is_initialized():
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        created_pg = True

    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        assert world_size == 8
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(device)

        tp_size, dp_size = 2, 4
        tp_rank = rank % tp_size
        dp_rank = rank // tp_size
        tp_groups = [
            dist.new_group([d * tp_size + t for t in range(tp_size)])
            for d in range(dp_size)
        ]
        dp_groups = [
            dist.new_group([d * tp_size + t for d in range(dp_size)])
            for t in range(tp_size)
        ]
        tp_group = tp_groups[dp_rank]
        dp_group = dp_groups[tp_rank]
        world_gloo_group = dist.new_group(ranks=list(range(world_size)), backend="gloo")

        # 0. Live 8-GPU TP2xDP4 single-rank NCCL pre-bootstrap fault injection: rank 0 fails
        #    (a) NCCLLibrary(), (b) ncclGetUniqueId(), and (c) immediate first-call CUDA OOM;
        #    ALL 8 ranks coordinate purely over CPU Gloo (zero CUDA allocations on the consensus
        #    path) and abort with RuntimeError immediately (no watchdog hang), rank 0 keeping __cause__.
        import batchgen.distributed.device_communicators.pynccl as pynccl_mod

        orig_nccl_lib = pynccl_mod.NCCLLibrary
        injected_err = OSError("injected rank-0 libnccl failure")
        if rank == 0:
            pynccl_mod.NCCLLibrary = Mock(side_effect=injected_err)
        try:
            with pytest.raises(RuntimeError, match="NCCL pre-bootstrap probe failed") as exc_info:
                HyV4DecodeStepGraph(
                    torch.nn.Module(),
                    _small_config(),
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    dp_group=dp_group,
                    world_gloo_group=world_gloo_group,
                    max_context_length=32,
                    shared_expert_weights={},
                    buckets=(4, 8, 16, 32, 64),
                )
            if rank == 0:
                assert exc_info.value.__cause__ is injected_err
        finally:
            pynccl_mod.NCCLLibrary = orig_nccl_lib
        dist.barrier()

        uid_err = RuntimeError("injected rank-0 ncclGetUniqueId failure")
        if rank == 0:
            class _FailingUidLib:
                def ncclGetUniqueId(self):
                    raise uid_err
            pynccl_mod.NCCLLibrary = _FailingUidLib
        try:
            with pytest.raises(RuntimeError, match="NCCL pre-bootstrap probe failed") as exc_info:
                HyV4DecodeStepGraph(
                    torch.nn.Module(),
                    _small_config(),
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    dp_group=dp_group,
                    world_gloo_group=world_gloo_group,
                    max_context_length=32,
                    shared_expert_weights={},
                    buckets=(4, 8, 16, 32, 64),
                )
            if rank == 0:
                assert exc_info.value.__cause__ is uid_err
        finally:
            pynccl_mod.NCCLLibrary = orig_nccl_lib
        dist.barrier()

        oom_err = RuntimeError("injected rank-0 immediate first-call CUDA OOM")
        orig_empty = torch.empty
        orig_ones = torch.ones
        orig_tensor = torch.tensor
        if rank == 0:
            def _fail_cuda(orig_fn):
                def _wrapped(*a, **kw):
                    dev = kw.get("device")
                    if dev is not None and torch.device(dev).type == "cuda":
                        raise oom_err
                    return orig_fn(*a, **kw)
                return _wrapped
            torch.empty = _fail_cuda(orig_empty)
            torch.ones = _fail_cuda(orig_ones)
            torch.tensor = _fail_cuda(orig_tensor)
        try:
            with pytest.raises(RuntimeError, match="NCCL pre-bootstrap probe failed") as exc_info:
                HyV4DecodeStepGraph(
                    torch.nn.Module(),
                    _small_config(),
                    device=device,
                    rank=rank,
                    world_size=world_size,
                    tp_size=tp_size,
                    tp_rank=tp_rank,
                    tp_group=tp_group,
                    dp_group=dp_group,
                    world_gloo_group=world_gloo_group,
                    max_context_length=32,
                    shared_expert_weights={},
                    buckets=(4, 8, 16, 32, 64),
                )
            if rank == 0:
                assert exc_info.value.__cause__ is oom_err
        finally:
            torch.empty = orig_empty
            torch.ones = orig_ones
            torch.tensor = orig_tensor
        dist.barrier()

        graph = HyV4DecodeStepGraph(
            torch.nn.Module(),
            _small_config(),
            device=device,
            rank=rank,
            world_size=world_size,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            dp_group=dp_group,
            world_gloo_group=world_gloo_group,
            max_context_length=32,
            shared_expert_weights={},
            buckets=(4, 8, 16, 32, 64),
        )
        assert graph._dp_comm is not None and graph._dp_comm.available
        assert graph._tp_comm is not None and graph._tp_comm.available
        assert graph._dp_ranks == tuple(d * tp_size + tp_rank for d in range(dp_size))

        hidden = 128

        # 1. Verify strict boundary-synced bucket selection across uneven + empty DP ranks.
        # DP groups have active rows [4, 0, 12, 8] -> synced max group batch = 12 -> bucket 16.
        dp_active_counts = [4, 0, 12, 8]
        all_counts = torch.tensor(
            [c for c in dp_active_counts for _ in range(tp_size)],
            dtype=torch.int64,
            device=device,
        )
        local_bsz = dp_active_counts[dp_rank]
        graph.set_synced_max_group_batch(int(all_counts.max().item()), generation=1)
        assert graph._synced_bucket(local_bsz) == 16

        # 2. Capture live CUDA graphs for TWO distinct buckets (16 and 64) exercising BOTH
        #    _dp_all_gather (BF16 + int32) and _dp_reduce_scatter (BF16 FP32-accum kernel).
        captured = {}
        for bucket in (16, 64):
            m = bucket // tp_size  # post-TP-scatter rows per rank
            ag_in = torch.zeros((m, hidden), dtype=torch.bfloat16, device=device)
            ag_out = torch.empty((dp_size * m, hidden), dtype=torch.bfloat16, device=device)
            idx_in = torch.zeros((m,), dtype=torch.int32, device=device)
            idx_out = torch.empty((dp_size * m,), dtype=torch.int32, device=device)
            rs_in = torch.zeros((dp_size * m, hidden), dtype=torch.bfloat16, device=device)
            rs_out = torch.empty((m, hidden), dtype=torch.bfloat16, device=device)

            # Warmup on a non-default capture stream so Triton/PyNccl are initialized before capture.
            cap_stream = torch.cuda.Stream(device=device)
            cap_stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(cap_stream):
                graph._dp_all_gather(ag_out, ag_in)
                graph._dp_all_gather(idx_out, idx_in)
                graph._dp_reduce_scatter(rs_out, rs_in)
            torch.cuda.current_stream(device).wait_stream(cap_stream)
            torch.cuda.synchronize(device)
            dist.barrier()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=cap_stream):
                graph._dp_all_gather(ag_out, ag_in)
                graph._dp_all_gather(idx_out, idx_in)
                graph._dp_reduce_scatter(rs_out, rs_in)
            torch.cuda.synchronize(device)
            dist.barrier()
            captured[bucket] = (g, ag_in, ag_out, idx_in, idx_out, rs_in, rs_out)

        # 3. Replay sequence across bucket switches (16 -> 64 -> 16 -> 64), uneven/empty DP ranks,
        #    and catastrophic-cancellation BF16 values ([256.0, 1.0, -256.0, 0.5] -> sum=1.5).
        schedule = [
            (2, [4, 0, 12, 8], 16, True),
            (3, [64, 32, 0, 48], 64, False),
            (4, [0, 0, 16, 2], 16, False),
            (5, [50, 60, 40, 0], 64, True),
        ]
        cancel_vals = [256.0, 1.0, -256.0, 0.5]
        for gen_id, active_rows, expected_bucket, use_cancel in schedule:
            max_rows = max(active_rows)
            graph.set_synced_max_group_batch(max_rows, generation=gen_id)
            bucket = graph._synced_bucket(active_rows[dp_rank])
            assert bucket == expected_bucket
            m = bucket // tp_size
            g, ag_in, ag_out, idx_in, idx_out, rs_in, rs_out = captured[bucket]

            rng = torch.Generator(device=device).manual_seed(1000 + gen_id * 37 + rank)
            local_active = (active_rows[dp_rank] + tp_size - 1) // tp_size
            x_local = torch.zeros((m, hidden), dtype=torch.bfloat16, device=device)
            if local_active > 0:
                x_local[:local_active].copy_(
                    torch.randn((local_active, hidden), generator=rng, device=device, dtype=torch.bfloat16)
                )
            i_local = torch.full((m,), -1, dtype=torch.int32, device=device)
            if local_active > 0:
                i_local[:local_active].copy_(
                    torch.arange(local_active, dtype=torch.int32, device=device) + rank * 1000 + gen_id * 10
                )
            if use_cancel:
                rs_src = torch.full(
                    (dp_size * m, hidden), cancel_vals[dp_rank], dtype=torch.bfloat16, device=device
                )
            else:
                rs_src = torch.randn((dp_size * m, hidden), generator=rng, device=device, dtype=torch.bfloat16)

            ag_in.copy_(x_local)
            idx_in.copy_(i_local)
            rs_in.copy_(rs_src)
            ag_out.zero_()
            idx_out.fill_(-99)
            rs_out.zero_()

            g.replay()
            torch.cuda.synchronize(device)

            # Reference via PyTorch ProcessGroup NCCL collectives (FP32 reference for RS).
            ref_ag = torch.empty_like(ag_out)
            dist.all_gather_into_tensor(ref_ag, x_local, group=dp_group)
            ref_idx = torch.empty_like(idx_out)
            dist.all_gather_into_tensor(ref_idx, i_local, group=dp_group)
            ref_rs_fp32 = torch.empty((m, hidden), dtype=torch.float32, device=device)
            dist.reduce_scatter_tensor(
                ref_rs_fp32, rs_src.to(torch.float32), op=dist.ReduceOp.SUM, group=dp_group
            )
            ref_rs = ref_rs_fp32.to(torch.bfloat16)

            assert torch.equal(ag_out.view(torch.int16), ref_ag.view(torch.int16))
            assert torch.equal(idx_out, ref_idx)
            if use_cancel:
                assert torch.equal(rs_out, torch.full_like(rs_out, 1.5))
            else:
                assert torch.allclose(rs_out, ref_rs, rtol=1e-2, atol=1e-2)
            dist.barrier()

        # Drop CUDA graphs (including loop-bound references) before deterministic
        # communicator teardown so ncclCommDestroy cannot race or deadlock in GC.
        import gc

        g = None
        cap_stream = None
        ag_in = ag_out = idx_in = idx_out = rs_in = rs_out = None
        captured.clear()
        gc.collect()
        torch.cuda.synchronize(device)
        dist.barrier()
        graph.release()
        dist.barrier()
    finally:
        if created_pg:
            dist.destroy_process_group()
