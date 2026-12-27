"""CPU source guards and binding checks for the rank-sync ownership seam."""

import ast
import copy
import dataclasses
import gc
import logging
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "batchgen/worker/rank_sync_engine.py"
ASYNC_DMA = ROOT / "batchgen/worker/async_dma_channel.py"
WORKER = ROOT / "batchgen/worker/engine/batchgen_worker.py"


def engine_method(name):
    if name == "_quiesce_decode_for_cohort_shutdown":
        tree = ast.parse(ASYNC_DMA.read_text())
        return copy.deepcopy(next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "quiesce_decode_for_cohort_shutdown"
        ))
    public_name = {
        "_poll_until": "poll_until",
        "_pending_kv_appends_done": "pending_kv_appends_done",
        "_record_quiesce_device_event": "record_quiesce_device_event",
        "_self_exit_on_quiesce_deadline": "self_exit_on_quiesce_deadline",
        "_ensure_pynccl_communicator": "ensure_pynccl_communicator",
        "_find_available_pynccl_port": "find_available_pynccl_port",
        "_check_and_reinit_pynccl": "check_and_reinit_pynccl",
        "_sync_decode_moe_rank_counts": "sync_decode_moe_rank_counts",
        "_sync_prefill_moe_rank_counts": "sync_prefill_moe_rank_counts",
    }.get(name, name)
    cls = next(node for node in ast.parse(ENGINE.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "RankSyncEngine")
    return copy.deepcopy(next(node for node in cls.body
                              if isinstance(node, ast.FunctionDef) and node.name == public_name))


def load_rank_sync(namespace):
    """Lift the real definitions, retaining the caller's fake device and clock.

    Like the replica-transport source tests, this compiles the definitions
    without importing the native dependency graph. The supplied namespace is
    also the methods' globals, so fixture overrides keep their original reach.
    """
    tree = ast.parse(ENGINE.read_text())
    nodes = [node for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef))
             or (isinstance(node, ast.ImportFrom) and node.module in (
                 "__future__", "batchgen.worker.quiesce_types", "batchgen.worker.bounded_collective"
             ))
             or (isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name)
                         and target.id.startswith("_COHORT_QUIESCE_")
                         for target in node.targets))]
    dma_tree = ast.parse(ASYNC_DMA.read_text())
    dma_nodes = [
        node for node in dma_tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "quiesce_decode_for_cohort_shutdown"
    ]
    for name, value in dict(__name__=__name__, dataclass=dataclasses.dataclass, gc=gc,
                            logging=logging, os=os, socket=socket, time=time).items():
        namespace.setdefault(name, value)
    exec(compile(ast.Module(body=nodes + dma_nodes, type_ignores=[]), str(ENGINE), "exec"), namespace)
    return namespace


def _binding(namespace):
    cls = next(node for node in ast.parse(WORKER.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == "BatchGenWorker")
    constructor = next(node for node in cls.body
                       if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    builds = [node for node in ast.walk(constructor)
              if isinstance(node, ast.Assign)
              and any(ast.unparse(target) == "self._rank_sync_engine"
                      for target in node.targets)]
    assert len(builds) == 1
    # Wave 2: the worker builds the engine eagerly in __init__ from ``args``;
    # there is no lazy property bridge any more.
    init = ast.parse("def __init__(self, args):\n    pass").body[0]
    init.body = [copy.deepcopy(builds[0])]
    names = {"set_cohort_shutdown_probe",
             "_ensure_pynccl_communicator",
             "_check_and_reinit_pynccl"}
    # The probe is engine-owned state: the worker must not re-grow a
    # ``_cohort_shutdown_probe`` mirror (property or method).
    assert not any(isinstance(node, ast.FunctionDef)
                   and node.name == "_cohort_shutdown_probe"
                   for node in cls.body)
    members = [copy.deepcopy(node) for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name in names]
    cls.body = [init, *members]
    cls.bases = []
    cls.decorator_list = []
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])),
                 str(WORKER), "exec"), namespace)
    return namespace["BatchGenWorker"]


def test_engine_never_receives_or_retains_a_worker():
    tree = ast.parse(ENGINE.read_text())
    owned = {"_rank", "_world_size", "_nccl_group", "_nccl_port", "_pynccl_port_base", "_pynccl_port_span",
             "comm", "_sync_coordinator",
             "_gloo_migration_group", "_nvshmem_initialized_this_run",
             "_cohort_shutdown_probe_value", "_cohort_shutdown_observed",
             "_decode_local_count_cpu", "_decode_all_rank_counts_cpu",
             "_decode_all_rank_counts_gpu"}
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == "RankSyncEngine")
    methods = {node.name for node in cls.body if isinstance(node, ast.FunctionDef)}
    for node in ast.walk(tree):
        if isinstance(node, ast.arg):
            assert "worker" not in node.arg.lower(), (node.lineno, node.arg)
        if isinstance(node, ast.Name):
            name = node.id
            assert name == "WORKER_SELF_EXIT_CODE" or "worker" not in name.lower(), (
                node.lineno, name
            )
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert "BatchGenWorker" not in node.value
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert "batchgen_worker" not in ast.unparse(node)
            assert "BatchGenWorker" not in ast.unparse(node)
        if isinstance(node, ast.Assign):
            assert not any(isinstance(target, ast.Name) and target.id == "self"
                           for target in node.targets), node.lineno
        assert not isinstance(node, (ast.Yield, ast.YieldFrom, ast.GeneratorExp))
        if isinstance(node, ast.Call):
            assert ast.unparse(node.func) != "os._exit"
    for node in ast.walk(cls):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "self":
                assert node.attr in owned | methods, (node.lineno, node.attr)


def test_bound_migration_group_uses_world_once():
    calls = []
    group = object()

    def new_group(**kwargs):
        calls.append(kwargs)
        return group

    namespace = load_rank_sync({"dist": SimpleNamespace(new_group=new_group)})
    engine = namespace["RankSyncEngine"]()
    engine.bind_runtime(rank=1, world_size=3)
    get_group = engine.get_or_create_gloo_group
    assert get_group() is get_group() is group
    assert calls == [{"ranks": [0, 1, 2], "backend": "gloo"}]


def test_prefill_rank_counts_use_integer_group_size():
    import torch

    def gather(counts, local):
        counts.copy_(torch.tensor([5, 5, 3, 3]))
        assert local.tolist() == [5]

    namespace = load_rank_sync({
        "torch": torch,
        "dist": SimpleNamespace(all_gather_into_tensor=gather),
    })
    widths = []
    engine = namespace["RankSyncEngine"]()
    assert engine.sync_prefill_moe_rank_counts(
        rank=0, world_size=4, torch_device="cpu", local_token_count=5,
        parallel_manager=SimpleNamespace(set_num_tokens_per_rank=widths.append),
        reason="prefill", decode_attn_tp_size=2,
    ) == 3
    assert widths == [3]


def test_metadata_sync_forwards_integer_group_size_to_owner_selection():
    namespace = load_rank_sync({})
    sizes = []

    def owner_reports(states, *, group_size):
        sizes.append(group_size)
        return {}

    namespace["sync_sequence_metadata"](
        ["remote"], None, {}, None, 0, 2, decode_group_size=2,
        sync_trajectory_metadata=None, owns_host_kv=None,
        collective=SimpleNamespace(all_gather_object=lambda states, local: None),
        owner_reports=owner_reports,
    )
    assert sizes == [2]


def test_engine_reuses_comm_and_stores_port_range():
    namespace = load_rank_sync({"dist": SimpleNamespace(is_initialized=lambda: False)})
    engine = namespace["RankSyncEngine"](
        nccl_port=21000, pynccl_port_base=21000, pynccl_port_span=4
    )
    comm = SimpleNamespace(available=False)
    engine.comm = comm
    for _ in range(2):
        assert engine.ensure_pynccl_communicator(
            rank=0, world_size=1, local_rank=0, torch_device="cuda:0"
        ) is comm
        assert engine.check_and_reinit_pynccl(
            rank=0, world_size=1, local_rank=0, torch_device="cuda:0"
        ) is True
    assert engine._nccl_port == 21000
    assert engine._pynccl_port_base == 21000
    assert engine._pynccl_port_span == 4


def test_probe_property_covers_uninitialised_fixtures_and_keeps_identity():
    namespace = load_rank_sync({})
    worker_type = _binding(namespace)
    worker = worker_type(SimpleNamespace(pynccl_port_base=21000, pynccl_port_span=4))
    engine = worker._rank_sync_engine
    # A freshly built worker is unarmed and holds no worker-side mirror.
    assert engine._cohort_shutdown_probe_value is None
    assert not hasattr(worker, "_cohort_shutdown_probe")
    assert engine._cohort_shutdown_requested() is False
    probe = lambda: True
    worker.set_cohort_shutdown_probe(probe)
    assert engine._cohort_shutdown_probe_value is probe
    assert "_cohort_shutdown_probe" not in vars(worker)
    assert not hasattr(worker, "_cohort_shutdown_probe")
    assert engine._cohort_shutdown_requested() is True
    worker.set_cohort_shutdown_probe(None)
    assert engine._cohort_shutdown_probe_value is None
    assert worker._rank_sync_engine is engine
    assert engine._cohort_shutdown_requested() is False


def test_quiesce_outcome_is_frozen_and_ferry_dataclasses_are_deleted():
    namespace = load_rank_sync({})
    for removed in (
        "QuiesceContext",
        "PortRangeContext",
        "CommunicatorContext",
        "PrefillMoeContext",
        "CommunicatorOutcome",
        "SelfExitOutcome",
    ):
        assert removed not in namespace, removed

    cls = namespace["QuiesceOutcome"]
    fields = dataclasses.fields(cls)
    value = cls(**{field.name: None for field in fields})
    assert not any(callable(getattr(value, field.name)) for field in fields)
    assert not any("Callable" in str(field.type) for field in fields)
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, fields[0].name, object())


def test_recoverable_comm_cleanup_keeps_owned_state_and_returns_health():
    import torch

    def fail_destroy():
        raise RuntimeError("destroy failed")

    def fail_health(*args, **kwargs):
        raise RuntimeError("health failed")

    namespace = load_rank_sync({
        "torch": SimpleNamespace(
            ones=fail_health,
            tensor=lambda value, **kwargs: torch.tensor(value), int32=torch.int32,
            float32=torch.float32,
        ),
        "dist": SimpleNamespace(is_initialized=lambda: False,
                                broadcast=lambda tensor, src: tensor.fill_(-1)),
    })
    engine = namespace["RankSyncEngine"](
        nccl_port=21000, pynccl_port_base=21000, pynccl_port_span=4
    )
    engine.comm = SimpleNamespace(available=True, destroy=fail_destroy)
    engine._nccl_group = object()
    healthy = engine.check_and_reinit_pynccl(
        rank=1, world_size=2, local_rank=1, torch_device="cuda:1"
    )
    assert healthy is False
    assert engine.comm is None
    assert engine._nccl_group is None
    assert engine._nccl_port == -1


def test_fatal_comm_initialisation_keeps_partial_owned_state(monkeypatch):
    import torch

    group = object()

    def fail_comm(**kwargs):
        raise RuntimeError("communicator failed")

    monkeypatch.setenv("COMM_MASTER_ADDR", "localhost")
    monkeypatch.setenv("BATCHGEN_ENABLE_ALL_TO_ALL", "0")
    namespace = load_rank_sync({
        "torch": SimpleNamespace(
            tensor=lambda value, **kwargs: torch.tensor(value), int32=torch.int32,
            device=lambda *args: "cuda:1",
        ),
        "dist": SimpleNamespace(is_initialized=lambda: False,
                                all_reduce=lambda *args, **kwargs: None,
                                broadcast=lambda *args, **kwargs: None,
                                barrier=lambda: None,
                                ReduceOp=SimpleNamespace(MAX="max")),
        "StatelessProcessGroup": SimpleNamespace(create=lambda **kwargs: group),
        "PyNcclCommunicator": fail_comm,
    })
    engine = namespace["RankSyncEngine"](
        nccl_port=21000, pynccl_port_base=21000, pynccl_port_span=4
    )
    with pytest.raises(RuntimeError, match="communicator failed"):
        engine.ensure_pynccl_communicator(
            rank=1, world_size=2, local_rank=1, torch_device="cuda:1"
        )
    assert engine._nccl_group is group
    assert engine._nccl_port == 21000
    assert engine.comm is None
