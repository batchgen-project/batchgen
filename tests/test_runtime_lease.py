"""Shared runtimes must hold an exact launcher-transferred lease bundle."""

from __future__ import annotations

import importlib
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
_CACHE_ENV = {
    "TMPDIR": "tmp",
    "TORCH_EXTENSIONS_DIR": "torch-extensions",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "CUDA_CACHE_PATH": "cuda",
    "FLASHINFER_WORKSPACE_DIR": "flashinfer",
    "DG_JIT_CACHE_DIR": "dg-jit",
    "XDG_CACHE_HOME": "xdg",
}


def _load_runtime_lease_module():
    package_name = "batchgen.server"
    module_name = "batchgen.server.runtime_lease"
    previous_package = sys.modules.get(package_name)
    previous_module = sys.modules.pop(module_name, None)
    package = types.ModuleType(package_name)
    package.__path__ = [str(ROOT / "batchgen" / "server")]
    sys.modules[package_name] = package
    try:
        return importlib.import_module(module_name)
    finally:
        sys.modules.pop(module_name, None)
        if previous_module is not None:
            sys.modules[module_name] = previous_module
        if previous_package is None:
            sys.modules.pop(package_name, None)
        else:
            sys.modules[package_name] = previous_package


@pytest.fixture(autouse=True)
def bindings(monkeypatch):
    import batchgen.hardware.numa as numa

    calls = []
    monkeypatch.setattr(numa, "gpu_numa_nodes", lambda ids: dict.fromkeys(ids, 0))
    monkeypatch.setattr(numa, "node_cpulist", lambda node: (node, node + 2))
    monkeypatch.setattr(numa, "resolve_effective_numa_nodes", lambda: (0,))
    monkeypatch.setattr(numa, "bind_process_or_thread_to_numa", calls.append)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0}, raising=False)
    return calls


def _args(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    for env_name, dirname in _CACHE_ENV.items():
        monkeypatch.setenv(env_name, str(tmp_path / dirname))
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES",
        "GPU-00000000-0000-0000-0000-000000000000",
    )
    return SimpleNamespace(
        lane_lease_manifest_fd=None,
        instance_id="lane-0",
        world_size=1,
        num_islands=1,
        log_dir=tmp_path / "logs",
        listen_port=11000,
        dist_init_addr="localhost:12000",
        pynccl_port_base=21000,
        pynccl_port_span=4,
        storage_path=tmp_path / "storage",
        converted_ckpt_dir=tmp_path / "converted",
    )


def _open_bundle(runtime_lease, args, lock_root: Path, **overrides):
    lock_root.mkdir(mode=0o700, exist_ok=True)
    paths = runtime_lease._expected_paths(args)
    gpu_uuids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    ports = list(range(12000, 12000 + getattr(args, "num_islands", 1)))
    resources = runtime_lease._expected_resources(
        gpu_uuids=gpu_uuids,
        listen_port=args.listen_port,
        dist_init_ports=ports,
        pynccl_port_base=args.pynccl_port_base,
        pynccl_port_span=args.pynccl_port_span,
        world_size=args.world_size,
        paths=paths,
    )
    resource_fds = {}
    for resource in resources:
        path = lock_root / runtime_lease._resource_filename(resource)
        resource_fds[resource] = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    manifest = {
        "version": 2,
        "num_islands": getattr(args, "num_islands", 1),
        "dist_init_ports": ports,
        "numa_nodes": [0],
        "allowed_cpus": [0],
        "allow_cross_numa": False,
        "host_memory_reservation_bytes": 1024,
        "instance_id": args.instance_id,
        "gpu_uuids": gpu_uuids,
        "listen_port": args.listen_port,
        "dist_init_port": 12000,
        "pynccl_port_base": args.pynccl_port_base,
        "pynccl_port_span": args.pynccl_port_span,
        "paths": paths,
        "resources": resource_fds,
        **overrides,
    }
    manifest_count = len(list(lock_root.parent.glob("manifest-*.json")))
    manifest_path = lock_root.parent / f"manifest-{manifest_count}.json"
    manifest_path.write_text(json.dumps(manifest))
    args.lane_lease_manifest_fd = os.open(manifest_path, os.O_RDONLY)
    return resource_fds


def test_lane_lease_holds_exact_resources_until_close(tmp_path, monkeypatch, bindings):
    runtime_lease = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    lock_root = tmp_path / "locks"
    resource_fds = _open_bundle(runtime_lease, args, lock_root)

    lease = runtime_lease.LaneLease.acquire(args, lock_root=lock_root)
    assert bindings == [(0,)]
    assert lease.allowed_cpus == (0,)
    assert lease.host_memory_reservation_bytes == 1024
    assert not os.get_inheritable(args.lane_lease_manifest_fd)
    assert all(not os.get_inheritable(fd) for fd in resource_fds.values())
    lease.close()

    with pytest.raises(OSError):
        os.fstat(args.lane_lease_manifest_fd)
    for fd in resource_fds.values():
        with pytest.raises(OSError):
            os.fstat(fd)


def test_lane_lease_rejects_second_owner(tmp_path, monkeypatch):
    runtime_lease = _load_runtime_lease_module()
    first_args = _args(tmp_path, monkeypatch)
    lock_root = tmp_path / "locks"
    _open_bundle(runtime_lease, first_args, lock_root)
    first = runtime_lease.LaneLease.acquire(first_args, lock_root=lock_root)

    second_args = _args(tmp_path, monkeypatch)
    _open_bundle(runtime_lease, second_args, lock_root)
    try:
        with pytest.raises(BlockingIOError):
            runtime_lease.LaneLease.acquire(
                second_args,
                lock_root=lock_root,
            )
    finally:
        first.close()


def test_lane_lease_rejects_visible_gpu_mismatch(tmp_path, monkeypatch):
    runtime_lease = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    lock_root = tmp_path / "locks"
    resource_fds = _open_bundle(runtime_lease, args, lock_root)
    monkeypatch.setenv(
        "CUDA_VISIBLE_DEVICES",
        "GPU-11111111-1111-1111-1111-111111111111",
    )

    with pytest.raises(runtime_lease.LaneLeaseError, match="GPU UUID order"):
        runtime_lease.LaneLease.acquire(args, lock_root=lock_root)
    for fd in resource_fds.values():
        os.close(fd)


@pytest.mark.parametrize(
    ("fields", "reason"),
    [
        ({"version": 1}, "version"),
        ({"version": 2.0}, "version"),
        ({"numa_nodes": []}, "numa_nodes"),
        ({"numa_nodes": [False]}, "numa_nodes"),
        ({"numa_nodes": [1]}, "GPU affinity"),
        ({"numa_nodes": [0, 1]}, "allow-cross-numa"),
        ({"allow_cross_numa": 0}, "allow_cross_numa"),
        ({"allowed_cpus": [2]}, "allowed_cpus"),
        ({"allowed_cpus": [0, 0]}, "allowed_cpus"),
        ({"host_memory_reservation_bytes": 0}, "host_memory_reservation_bytes"),
        ({"host_memory_reservation_bytes": True}, "host_memory_reservation_bytes"),
        ({"num_islands": 2}, "num_islands"),
        ({"dist_init_ports": [12001]}, "dist_init_ports"),
        ({"dist_init_ports": [12000, 12001]}, "dist_init_ports"),
    ],
)
def test_malformed_lease_refused_before_binding(
    tmp_path, monkeypatch, bindings, fields, reason
):
    module = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    root = tmp_path / "locks"
    fds = _open_bundle(module, args, root, **fields)
    try:
        with pytest.raises(module.LaneLeaseError, match=reason):
            module.LaneLease.acquire(args, lock_root=root)
        assert bindings == []
    finally:
        for fd in fds.values():
            os.close(fd)


@pytest.mark.parametrize(
    "key", ["FLASHINFER_WORKSPACE_DIR", "DG_JIT_CACHE_DIR", "XDG_CACHE_HOME", "log_dir"]
)
def test_lane_rejects_changed_writable_path(tmp_path, monkeypatch, key):
    module = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    root = tmp_path / "locks"
    fds = _open_bundle(module, args, root)
    if key == "log_dir":
        args.log_dir = tmp_path / "other"
    else:
        monkeypatch.setenv(key, str(tmp_path / "other"))
    try:
        with pytest.raises(module.LaneLeaseError, match="writable paths"):
            module.LaneLease.acquire(args, lock_root=root)
    finally:
        for fd in fds.values():
            os.close(fd)


def test_cross_numa_lane_locks_every_island_port(tmp_path, monkeypatch, bindings):
    import fcntl

    module = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    args.world_size = args.num_islands = 2
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B")
    monkeypatch.setattr(module.numa, "gpu_numa_nodes", lambda ids: {"GPU-A": 0, "GPU-B": 1})
    monkeypatch.setattr(module.numa, "resolve_effective_numa_nodes", lambda: (0, 1))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 1})
    root = tmp_path / "locks"
    _open_bundle(
        module, args, root, allow_cross_numa=True, numa_nodes=[0, 1], allowed_cpus=[0, 1]
    )
    lease = module.LaneLease.acquire(args, lock_root=root)
    try:
        assert bindings == [(0, 1)]
        assert lease.dist_init_ports == (12000, 12001)
        for port in lease.dist_init_ports:
            with (root / module._resource_filename(f"port:{port}")).open("r+") as other:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        lease.close()


def test_island_count_must_cover_requested_decode_groups(tmp_path, monkeypatch):
    module = _load_runtime_lease_module()
    args = _args(tmp_path, monkeypatch)
    args.world_size = 4
    args.decode_moe_ep = 2
    del args.num_islands
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A,GPU-B,GPU-C,GPU-D")
    root = tmp_path / "locks"
    fds = _open_bundle(module, args, root)
    try:
        with pytest.raises(module.LaneLeaseError, match="num_islands"):
            module.LaneLease.acquire(args, lock_root=root)
    finally:
        for fd in fds.values():
            os.close(fd)
