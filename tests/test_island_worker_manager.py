"""Exercise the real manager lifecycle with CPU queues and simulated leaders."""

import ast
import queue
import threading
from collections import deque
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from batchgen.contracts.parallel_declaration import plan_island_layout
from tests.test_worker_pool_restart import _manager, _worker_manager_tree


@pytest.fixture
def manager(monkeypatch):
    # Use the restart suite's native-extension-free supervisor harness.
    m = _manager(monkeypatch)
    scope = m._create_worker_channels.__globals__
    scope.update(
        queue=queue, deque=deque, dataclass=dataclass, __name__=__name__
    )
    names = {
        "_Island",
        "_Broadcast",
        "_Responses",
        "_ProcessGroup",
        "_RankResponses",
        "_port_slices",
        "WorkerExitState",
        "_island_worker",
        "_startup_transient_contract",
    }
    nodes = [
        n
        for n in _worker_manager_tree().body
        if getattr(n, "name", None) in names
    ]
    exec(
        compile(
            ast.Module(body=nodes, type_ignores=[]), "<island helpers>", "exec"
        ),
        scope,
    )
    scope["ServerConfig"] = SimpleNamespace(
        from_dict=lambda d: SimpleNamespace(log_line=lambda *a, **kw: "config")
    )
    m._worker_exit_state = scope["WorkerExitState"]()
    m._mp_ctx = SimpleNamespace(
        Queue=queue.Queue,
        Event=threading.Event,
        RawValue=lambda *a: SimpleNamespace(value=0),
    )
    m.num_islands = 2
    m._spawning_epoch = 2
    m._monitor_interval_s = 0.005
    m._collect_worker_exit_reason = lambda: None
    m._islands = [
        scope["_Island"](
            i,
            (str(i),),
            (i,),
            f"host:{9000 + i}",
            9100 + i * 4,
            4,
            kv=SimpleNamespace(
                release_all_sequences=lambda: None, memfd_fd=lambda i=i: 100 + i
            ),
            prefix=SimpleNamespace(memfd_fd=lambda i=i: 200 + i),
            flash_fd=300 + i,
            kda_fd=400 + i,
        )
        for i in range(2)
    ]
    m._create_worker_channels()
    del m._wait_for_workers_ready
    return m


def publish(m, i, length=128, capacity=True):
    scope = m._create_worker_channels.__globals__
    writer = scope["_RankResponses"](
        m.response_queue.wire,
        SimpleNamespace(log_cohort=m.response_generation, island_id=i),
        0,
    )
    writer.put(
        dict(
            type="deployment_capacity",
            max_model_len=length,
            code_identity={},
            server_config={},
            cohort=m.response_generation,
            startup_transient=[{}],
        )
    )
    if capacity:
        writer.put(
            dict(
                type="trajectory_pool_capacity",
                capacity_semantics_version=1,
                total_capacity=8,
                free_reservations=0,
            )
        )
    m._island_ready[i].set()


def test_ports_and_shared_lease(manager):
    slices = manager._create_worker_channels.__globals__["_port_slices"]
    args = SimpleNamespace(
        dist_init_addr="host:9000",
        listen_port=8000,
        runtime_mode="shared",
        pynccl_port_base=9100,
        pynccl_port_span=8,
    )
    with pytest.raises(ValueError, match="LaneLease"):
        slices(args, 2, SimpleNamespace(dist_init_ports=[9000]))
    lease = SimpleNamespace(dist_init_ports=[9000, 9001])
    assert slices(args, 2, lease) == [
        ("host:9000", 9100, 4),
        ("host:9001", 9104, 4),
    ]
    args.listen_port = 9001
    with pytest.raises(ValueError, match="overlapping"):
        slices(args, 2, lease)


@pytest.mark.parametrize("missing", ["event", "capacity", "deployment"])
def test_readiness_requires_every_leader(manager, missing):
    publish(manager, 0)
    if missing != "deployment":
        publish(manager, 1, capacity=missing != "capacity")
    if missing == "event":
        manager._island_ready[1].clear()
    with pytest.raises(TimeoutError):
        manager._wait_for_workers_ready(timeout_s=0.05)
    assert not manager._ready_event.is_set()


def test_mismatched_deployment_refused(manager):
    publish(manager, 1)
    publish(manager, 0, length=256)
    with pytest.raises(ValueError, match="mismatch"):
        manager._wait_for_workers_ready(timeout_s=1)


def test_death_and_restart_keep_owners_and_rotate_all_channels(manager):
    m = manager
    scope = m._create_worker_channels.__globals__
    old = m.request_queues
    wire = m.response_queue
    owners = [(i.kv, i.prefix, i.flash_fd, i.kda_fd) for i in m._islands]
    m.worker_process = scope["_ProcessGroup"]()
    for i in range(2):
        m.worker_process.add(SimpleNamespace(processes=[i]))
    stopped = []
    m._stop_workers = lambda: stopped.extend(m.worker_process.processes)
    m._handle_worker_failure("island 1 exited", None)
    assert stopped == [0, 1] and m.state == "workers_down"

    def spawn():
        m.worker_process = SimpleNamespace(processes=[0, 1])

        def leader(i):
            # This publication cannot precede the init broadcast.
            assert m.request_queues[i].get(timeout=1) == dict(
                type="init", max_output_len=8192
            )
            publish(m, i)

        for i in range(2):
            threading.Thread(target=leader, args=(i,)).start()

    m._spawn_workers = spawn
    m.restart_workers(timeout_s=2)
    assert m.state == "serving" and m._ready_event.is_set()
    assert m.response_queue is not wire
    assert all(a is not b for a, b in zip(old, m.request_queues))
    assert owners == [
        (i.kv, i.prefix, i.flash_fd, i.kda_fd) for i in m._islands
    ]
    messages = [m.response_queue.get(timeout=1) for _ in range(4)]
    assert {x["island_id"] for x in messages} == {0, 1}
    assert {x["generation"] for x in messages} == {3}
    for control in ({"type": "debug_state"}, None):
        m.request_queue.put(control)
        assert all(q.get_nowait() == control for q in m.request_queues)


def test_spawn_uses_cohort_world_and_local_arenas(manager, monkeypatch):
    import os

    m = manager
    scope = m._create_worker_channels.__globals__
    seen_visible = []

    def fake_spawn(target, **kw):
        seen_visible.append(os.environ.get("CUDA_VISIBLE_DEVICES"))
        return kw

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-orig")
    scope["mp"] = SimpleNamespace(spawn=fake_spawn)
    m.args.host_kv_cache_size = 100
    m.island_layout = plan_island_layout(
        SimpleNamespace(world_size=8, decode_moe_ep=4)
    )
    m._startup_phases = None
    template = SimpleNamespace(
        input_ids_pool_size_gb=50, query_book_shm_prefix="qb_"
    )
    for i, island in enumerate(m._islands):
        call = m._spawn_island(island, template)
        devices, requests, _, args, ready, *_ = call["args"]
        assert requests is m.request_queues[i] and ready is m._island_ready[i]
        assert args.world_size == args.local_world_size == call["nprocs"] == 4
        assert args.decode_moe_ep == 4 and args.prefill_moe_ep == 1
        assert args.allowed_numa_nodes == (i,) and devices == (str(i),)
        assert args.kv_memfd_fd == 100 + i and args.prefix_memfd_fd == 200 + i
        assert args.flash_host_pages_memfd_fd == 300 + i
        assert (
            args.input_ids_pool_size_gb == 25
            and args.global_host_kv_cache_size_gb == 50
        )
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "GPU-orig"
    assert seen_visible == ["0", "1"]


def test_partial_restart_reaps_new_cohort(manager):
    m = manager
    stopped = []
    m._stop_workers = lambda: stopped.append(m.worker_process.processes)

    def partial():
        m.worker_process = SimpleNamespace(processes=["first island"])
        raise RuntimeError("second spawn failed")

    m._spawn_workers = partial
    with pytest.raises(RuntimeError, match="second spawn failed"):
        m.restart_workers(timeout_s=1)
    assert stopped == [[], ["first island"]]
    assert m.state == "workers_down" and m.worker_process is None


@pytest.mark.parametrize("available", [0, 1 << 30])
def test_socket_replication_checks_budget_and_binds_once_per_node(
    manager, monkeypatch, available
):
    import contextlib
    import sys

    m = manager
    scope = m._create_worker_channels.__globals__
    scope.update(
        _placement=lambda nodes: contextlib.nullcontext(),
        PARAMETER_SERVER_ENDPOINT_ENV="unused",
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen.hardware.numa",
        SimpleNamespace(
            numa_node_meminfo=lambda node: SimpleNamespace(
                mem_free_bytes=available
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "batchgen.server.process_utils",
        SimpleNamespace(get_model_aux_host_state=lambda *a, **kw: None),
    )
    m.args = SimpleNamespace(
        model="test",
        cache_dir=None,
        host_kv_cache_size=2,
        input_ids_pool_size_gb=1,
    )
    m._allowed_numa_nodes = (0, 1)
    m._get_weights_memfd_fd = lambda: 3
    m._get_tensor_meta_memfd_fd = lambda: 4
    scope["os"] = SimpleNamespace(
        getenv=lambda key: None, fstat=lambda fd: SimpleNamespace(st_size=1024)
    )
    calls = []

    def load():
        calls.append(m._allowed_numa_nodes)
        m.parameter_server_instance = object()

    m._load_model_resources = load
    if available:
        m._load_socket_weights()
        assert calls == [(0,), (1,)]
        assert m._islands[0].weights is not m._islands[1].weights
    else:
        with pytest.raises(MemoryError):
            m._load_socket_weights()
        assert calls == [(0,)]
    assert m._allowed_numa_nodes == (0, 1)


def test_startup_transient_contract_allows_live_counter_jitter_but_refuses_policy_mismatch(manager):
    fn = manager._create_worker_channels.__globals__["_startup_transient_contract"]

    island0 = [
        {"flavor": "eager", "seam": "startup-deployment-prepare", "padding_bsz": 128, "unavailable": "no step"},
        {"flavor": "capture", "seam": "startup-deployment-prepare", "padding_bsz": 128,
         "allocator_gib": 0.601830, "external_gib": 0.470703, "retained_gib": None, "unavailable": None},
    ]
    island1 = [
        {"flavor": "eager", "seam": "startup-deployment-prepare", "padding_bsz": 128, "unavailable": "no step"},
        {"flavor": "capture", "seam": "startup-deployment-prepare", "padding_bsz": 128,
         "allocator_gib": 0.606647, "external_gib": 0.470764, "retained_gib": None, "unavailable": None},
    ]
    assert fn(island0) == fn(island1)

    mismatch_bsz = [island0[0], {**island1[1], "padding_bsz": 64}]
    assert fn(island0) != fn(mismatch_bsz)

    mismatch_unavail = [island0[0], {**island1[1], "allocator_gib": None, "external_gib": None, "unavailable": "failed"}]
    assert fn(island0) != fn(mismatch_unavail)

    with pytest.raises(ValueError, match="invalid startup_transient"):
        fn([{**island1[1], "allocator_gib": -0.1}])
