import importlib
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from batchgen.cuda_graph import graph_manager
from batchgen.distributed.device_communicators import custom_allreduce_adapter
from batchgen.distributed.device_communicators.custom_allreduce_adapter import (
    DecodeTPCommunicator,
)

VLLM_MODULE = "vllm.distributed.device_communicators.custom_all_reduce"


@pytest.fixture
def transport(monkeypatch):
    nccl_group = object()
    ipc_group = object()
    ranks = list(range(8))
    dist = SimpleNamespace(
        get_process_group_ranks=Mock(return_value=ranks),
        new_group=Mock(return_value=ipc_group),
        all_reduce=Mock(),
    )
    monkeypatch.setattr(custom_allreduce_adapter, "dist", dist)
    backend = SimpleNamespace(
        disabled=False,
        should_custom_ar=Mock(),
        custom_all_reduce=Mock(),
        capture=Mock(),
        close=Mock(),
    )
    vendor = ModuleType(VLLM_MODULE)
    vendor.CustomAllreduce = Mock(return_value=backend)
    vendor.ops = SimpleNamespace(meta_size=Mock(return_value=4_864))
    monkeypatch.setitem(sys.modules, VLLM_MODULE, vendor)
    return SimpleNamespace(
        nccl_group=nccl_group,
        ipc_group=ipc_group,
        dist=dist,
        backend=backend,
        constructor=vendor.CustomAllreduce,
    )


@pytest.fixture
def server_args_module(monkeypatch):
    # As in the server-argument tests, skip the HTTP package initializer.
    package = ModuleType("batchgen.server")
    package.__path__ = [str(Path(__file__).resolve().parents[2] / "batchgen" / "server")]
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "batchgen.server", package)
        mod = importlib.import_module("batchgen.server.server_args")
        if not hasattr(mod, "resolved_decode_custom_allreduce"):
            pytest.skip("server_args decode_custom_allreduce wiring lands in PR 3b")
        return mod


def test_flag_parses_tristate(server_args_module):
    parser = server_args_module._build_parser()
    args = ["--model", "Kimi-K3", "--host-kv-cache-size", "1"]
    assert parser.parse_args(args).decode_custom_allreduce is None
    assert parser.parse_args(args + ["--decode-custom-allreduce"]).decode_custom_allreduce is True
    assert parser.parse_args(
        args + ["--no-decode-custom-allreduce"]
    ).decode_custom_allreduce is False


@pytest.mark.parametrize(
    "model, nnodes, world_size, expected",
    [
        ("moonshotai/Kimi-K3", 1, 8, True),
        ("moonshotai/Kimi-K3.1-Pro", 1, 8, True),
        ("moonshotai/Kimi-K3", 2, 16, False),
        ("moonshotai/Kimi-K3", 1, 4, False),
        ("zai-org/GLM-5.2", 1, 8, False),
    ],
)
def test_planner_default_is_on_exactly_for_single_node_k3_tp8(
    server_args_module, model, nnodes, world_size, expected
):
    args = server_args_module.ServerArgs(
        model=model, world_size=world_size, nnodes=nnodes,
    )
    assert args.decode_custom_allreduce is None
    assert server_args_module.resolved_decode_custom_allreduce(args) is expected


def test_explicit_off_wins_over_the_planner_default(server_args_module):
    args = server_args_module.ServerArgs(
        model="moonshotai/Kimi-K3", world_size=8, nnodes=1,
        decode_custom_allreduce=False,
    )
    assert server_args_module.resolved_decode_custom_allreduce(args) is False


def test_flag_refuses_multi_node_server_startup(server_args_module):
    args = server_args_module.ServerArgs(
        model="moonshotai/Kimi-K3", world_size=8, nnodes=2, decode_custom_allreduce=True,
    )
    with pytest.raises(RuntimeError, match="requires a single node with world size 8"):
        server_args_module.validate_server_args(args)


def test_flag_off_uses_only_nccl(transport):
    comm = DecodeTPCommunicator(transport.nccl_group, "cuda:0")
    tensor = object()
    assert comm.custom_allreduce is None
    assert comm.all_reduce(tensor) is tensor
    transport.dist.all_reduce.assert_called_once_with(tensor, group=transport.nccl_group)
    transport.dist.new_group.assert_not_called()
    transport.constructor.assert_not_called()
    transport.backend.should_custom_ar.assert_not_called()
    transport.backend.custom_all_reduce.assert_not_called()


def test_flag_on_fails_at_construction_when_vllm_import_fails(transport, monkeypatch):
    monkeypatch.setitem(sys.modules, VLLM_MODULE, None)
    with pytest.raises(RuntimeError, match="--decode-custom-allreduce failed to initialize"):
        DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)
    transport.dist.all_reduce.assert_not_called()


@pytest.mark.parametrize("disabled", [True, False])
def test_flag_on_refuses_an_unavailable_backend(transport, disabled):
    transport.backend.disabled = disabled
    if not disabled:
        transport.constructor.side_effect = OSError("missing custom op")
    message = "disabled CustomAllreduce" if disabled else "missing custom op"
    with pytest.raises(RuntimeError, match=message):
        DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)
    transport.dist.all_reduce.assert_not_called()


def test_flag_on_dispatches_by_eligibility_and_constructs_once(transport):
    small, large, output = object(), object(), object()
    transport.backend.should_custom_ar.side_effect = [True, False, True]
    transport.backend.custom_all_reduce.return_value = output
    comm = DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)

    assert comm.all_reduce(small) is output
    transport.dist.all_reduce.assert_not_called()
    assert comm.all_reduce(large) is large
    transport.backend.custom_all_reduce.assert_called_once_with(small)
    assert comm.all_reduce(small) is output

    transport.dist.get_process_group_ranks.assert_called_once_with(transport.nccl_group)
    transport.dist.new_group.assert_called_once_with(ranks=list(range(8)), backend="gloo")
    transport.constructor.assert_called_once_with(
        transport.ipc_group, "cuda:0", max_size=8 * 1024 * 1024,
    )
    transport.dist.all_reduce.assert_called_once_with(large, group=transport.nccl_group)
    assert transport.backend.custom_all_reduce.call_count == 2


def test_eligible_tensor_without_result_fails_loudly(transport):
    transport.backend.should_custom_ar.return_value = True
    transport.backend.custom_all_reduce.return_value = None
    comm = DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)

    with pytest.raises(RuntimeError, match="returned None for an eligible"):
        comm.all_reduce(object())
    transport.dist.all_reduce.assert_not_called()


@pytest.mark.parametrize("world_size", [4, 16])
def test_flag_on_refuses_non_tp8(transport, world_size):
    transport.dist.get_process_group_ranks.return_value = list(range(world_size))
    with pytest.raises(RuntimeError, match=f"size 8, got {world_size} ranks"):
        DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)
    transport.dist.new_group.assert_not_called()
    transport.constructor.assert_not_called()


def test_graph_buffer_registration_runs_after_cuda_capture(transport, monkeypatch):
    events = []

    @contextmanager
    def phase(enter, exit):
        events.append(enter)
        yield
        events.append(exit)

    transport.backend.capture.side_effect = lambda: phase(
        "vllm capture enter", "graph buffers registered"
    )
    monkeypatch.setattr(
        graph_manager, "torch", SimpleNamespace(
            inference_mode=nullcontext,
            cuda=SimpleNamespace(
                graph_pool_handle=object,
                synchronize=lambda device: None,
                CUDAGraph=object,
                graph=lambda graph, pool: phase("cuda capture enter", "cuda capture exit"),
            ),
        ),
    )
    comm = DecodeTPCommunicator(transport.nccl_group, "cuda:0", custom_allreduce=True)
    manager = graph_manager.CUDAGraphManager(
        graph_manager.BatchSizeBucketing([1]),
        device="cuda:0",
        capture_context=comm.custom_allreduce.capture,
    )
    segment = SimpleNamespace(
        get_static_input_specs=lambda bucket: {},
        forward=lambda: events.append("forward"),
    )
    manager.register_segment("decode", segment)
    manager.warmup_and_capture_all()
    assert events == [
        "forward", "forward", "vllm capture enter", "cuda capture enter",
        "forward", "cuda capture exit", "graph buffers registered",
    ]
    comm.custom_allreduce.close()
    transport.backend.close.assert_called_once_with()
