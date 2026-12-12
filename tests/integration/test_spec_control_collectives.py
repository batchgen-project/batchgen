"""CPU regressions for speculative control device routing and empty cohorts."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from batchgen.worker import spec_serving_stepper as control_module
from tests.integration.test_live_serving_worker_spec_wiring import live_runtime, retire_step, worker_method


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    forbidden = Mock(side_effect=AssertionError("CPU only"))
    for name in ("_lazy_init", "init", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, forbidden)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture
def simulated_devices(monkeypatch):
    """Keep real storage on CPU while checking every requested logical device."""
    copies = []

    class Tensor:
        def __init__(self, data, device):
            assert data.device.type == "cpu"
            self.data, self.device, self.dtype = data, torch.device(device), data.dtype

        def copy_(self, other):
            copies.append((self, other.device))
            self.data.copy_(other.data)
            return self

        def tolist(self):
            assert self.device.type == "cpu", "device scalar readback"
            return self.data.tolist()

        def cpu(self):
            pytest.fail("control must copy into its preallocated host buffer")

    def empty(shape, *, dtype, device, pin_memory=False):
        return Tensor(torch.empty(shape, dtype=dtype, device="cpu"), device)

    monkeypatch.setattr(control_module, "torch", NS(
        device=torch.device, int64=torch.int64, empty=empty,
        tensor=lambda values, *, dtype, device: Tensor(torch.tensor(values, dtype=dtype), device),
        empty_like=lambda value: Tensor(torch.empty_like(value.data), value.device),
        cat=lambda values: Tensor(torch.cat([v.data for v in values]), values[0].device),
    ))
    return copies


@pytest.mark.parametrize("device,initialized,backend,group_kind,expected", [
    ("cuda:3", True, "nccl", "default", "cuda:3"),
    ("cuda:3", True, "nccl", "explicit", "cuda:3"),
    ("cuda:3", True, "gloo", "explicit", "cpu"),
    ("cpu", True, "gloo", "explicit", "cpu"),
    ("cpu", False, "nccl", "mock", "cpu"),
    ("cuda:3", False, "nccl", "mock", "cpu"),
    ("cuda:3", True, "nccl", "mock", "cpu"),
])
def test_gather_routes_tensors_and_reuses_host_buffer(
        monkeypatch, simulated_devices, device, initialized, backend, group_kind, expected):
    group = {"default": None, "explicit": dist.ProcessGroup(0, 8), "mock": object()}[group_kind]
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    get_backend = Mock(return_value=backend)
    monkeypatch.setattr(dist, "get_backend", get_backend)
    values = [9, 0, 3, 2, 1, 7, 0, 4]
    calls = []

    def gather(out, local, *, group):
        assert local.device == torch.device(expected)
        assert local.dtype == torch.int64
        assert local.data.tolist() == [9]
        assert len(out) == 8
        assert all(t.device == local.device and t.dtype == torch.int64 for t in out)
        calls.append(group)
        for tensor, value in zip(out, values):
            tensor.data.fill_(value)

    monkeypatch.setattr(dist, "all_gather", gather)
    control = control_module.SpecServingControl(
        world_size=8, process_group=group, tp_size=1, device=device,
        bind_counts=Mock(), begin_forward=Mock(), end_forward=Mock(), max_draft_k=3)
    assert control.device == torch.device(device)
    host = control._gather_host
    assert host.device.type == "cpu" and host.data.shape == (8,)
    for _ in range(2):
        result = control._gather(9)
        assert result == values and all(type(v) is int for v in result)
    assert calls == [group, group]
    assert control._gather_host is host
    if expected.startswith("cuda"):
        assert simulated_devices == [(host, torch.device(expected))] * 2
    if device.startswith("cuda") and initialized and group_kind != "mock":
        assert get_backend.call_count == 2
        get_backend.assert_called_with(group)
    else:
        get_backend.assert_not_called()


def test_default_cpu_and_single_rank_skip_collective(monkeypatch):
    gather = Mock(side_effect=AssertionError("single-rank collective"))
    monkeypatch.setattr(dist, "all_gather", gather)
    control = control_module.SpecServingControl(
        world_size=1, process_group=None, tp_size=1, bind_counts=Mock(),
        begin_forward=Mock(), end_forward=Mock(), max_draft_k=3)
    assert control.device == torch.device("cpu")
    assert control._gather(5) == [5]
    assert control.choose_depth(0, 0) == 3
    gather.assert_not_called()


@pytest.mark.parametrize("initialized", [False, True])
def test_cpu_gather_uses_real_cpu_tensors(monkeypatch, initialized):
    monkeypatch.setattr(dist, "is_initialized", lambda: initialized)
    monkeypatch.setattr(dist, "get_backend", lambda group: "gloo")

    def gather(out, local, *, group):
        assert local.device.type == "cpu"
        for tensor, count in zip(out, [4, 0]):
            assert tensor.device.type == "cpu"
            tensor.fill_(count)

    monkeypatch.setattr(dist, "all_gather", gather)
    control = control_module.SpecServingControl(
        world_size=2, process_group=object(), tp_size=1, bind_counts=Mock(),
        begin_forward=Mock(), end_forward=Mock(), max_draft_k=3)
    assert control._gather(4) == [4, 0]


@pytest.mark.parametrize("active,depths", [
    ([2, 0, 1, 0, 4, 0, 1, 0], [3, 0, 2, 0, 1, 0, 3, 0]),
    ([2, 0, 1, 0, 4, 0, 1, 0], [3, 0, 2, 0, 0, 0, 3, 0]),
    ([0] * 8, [0] * 8),
])
def test_choose_depth_empty_ranks_participate_in_nccl_every_step(
        monkeypatch, simulated_devices, active, depths):
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_backend", lambda group: "nccl")
    votes = [depth if count else 3 for depth, count in zip(depths, active)]
    calls = []

    def gather(out, local, *, group):
        rank = len(calls) % 8
        assert local.device == torch.device(f"cuda:{rank}")
        assert local.data.tolist() == [votes[rank]]
        calls.append(rank)
        for tensor, vote in zip(out, votes):
            assert tensor.device == local.device
            tensor.data.fill_(vote)

    monkeypatch.setattr(dist, "all_gather", gather)
    controls = [control_module.SpecServingControl(
        world_size=8, process_group=None, tp_size=1, device=f"cuda:{rank}", rank=rank,
        bind_counts=Mock(), begin_forward=Mock(), end_forward=Mock(), max_draft_k=3)
        for rank in range(8)]
    for _ in range(2):
        for rank, control in enumerate(controls):
            control.begin_step()
            assert control.choose_depth(depths[rank], active[rank]) == min(votes)
            control.end_step()
    assert calls == list(range(8)) * 2


@pytest.mark.parametrize("empty", [False, True])
def test_live_prepare_step_agrees_depth_on_each_step(tmp_path, monkeypatch, empty):
    worker, scheduler, seqs, _, runtime, pool, _, dma = live_runtime(tmp_path, monkeypatch, rows=1)
    if empty:
        seqs = []
        pool.page_table_slot_index_tensor = torch.empty(0, dtype=torch.int32)
        scheduler.bind(seqs, model_context_length=128)
    choose = Mock(wraps=runtime.control.choose_depth)
    monkeypatch.setattr(runtime.control, "choose_depth", choose)
    for step in range(2):
        retire_step(worker, scheduler, seqs, step)
        dma.poll_retired_offloads()
        assert choose.call_count == step + 1
        assert choose.call_args.args[1] == len(seqs)


def test_worker_passes_device_and_control_process_group(monkeypatch):
    construct = Mock(return_value=object())
    monkeypatch.setattr(control_module, "SpecServingControl", construct)
    group = object()
    runtime = NS(bind_pools=Mock(), linear=False)
    worker = NS(_spec_settings=NS(model_name="HY4-A49B"), _ensure_spec_runtime=Mock(),
                _spec_runtime=runtime, world_size=8, rank=3, torch_device=torch.device("cuda:3"),
                parallel_manager=NS(attn_tp_group=object()), _step_control_transport=NS(process_group=group),
                _decode_attn_tp_size=lambda: 1, max_step_tokens=4,
                _weight_passes=NS(begin=Mock(), end=Mock()), host_paged_kv_worker_view=object(),
                model_context_length=2048)
    worker_method("_create_serving_decode_stepper", DualKVCacheCoordinator=type("DualKV", (), {}),
                  DualHostKVCoordinator=type("DualHostKV", (), {}))(
        worker, forward_inputs=NS(), gpu_manager=object(), async_dma=NS(record_offload_events=Mock()))
    assert construct.call_count == 1
    assert construct.call_args.kwargs["device"] is worker.torch_device
    assert construct.call_args.kwargs["process_group"] is group
    assert runtime.control is construct.return_value
