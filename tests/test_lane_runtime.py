"""Lane supervisor admission and ownership contracts."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "lane_runtime.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("lane_runtime_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


lane_runtime = _load_module()


def _load_core_lane_lease():
    package_name = "batchgen.server"
    module_name = "batchgen.server.runtime_lease"
    previous_package = sys.modules.get(package_name)
    previous_module = sys.modules.pop(module_name, None)
    package = types.ModuleType(package_name)
    package.__path__ = [str(ROOT / "batchgen" / "server")]
    sys.modules[package_name] = package
    try:
        return __import__(module_name, fromlist=["LaneLease"])
    finally:
        sys.modules.pop(module_name, None)
        if previous_module is not None:
            sys.modules[module_name] = previous_module
        if previous_package is None:
            sys.modules.pop(package_name, None)
        else:
            sys.modules[package_name] = previous_package


def _candidate(instance_id="lane-0", **overrides):
    value = {
        "instance_id": instance_id,
        "gpu_uuids": ["GPU-a"],
        "listen_port": 11000,
        "dist_init_port": 12000,
        "pynccl_port_base": 21000,
        "pynccl_port_span": 4,
        "paths": {"storage": f"/lanes/{instance_id}/storage"},
    }
    value.update(overrides)
    value.setdefault("dist_init_ports", [value["dist_init_port"]])
    return value


def test_overlap_checks_gpu_ports_ranges_and_writable_paths():
    active = [_candidate()]

    with pytest.raises(lane_runtime.LaneError, match="GPU UUID"):
        lane_runtime._check_no_overlap(
            _candidate("lane-1", listen_port=11001, dist_init_port=12001),
            active,
        )
    with pytest.raises(lane_runtime.LaneError, match="TCP port"):
        lane_runtime._check_no_overlap(
            _candidate("lane-1", gpu_uuids=["GPU-b"], dist_init_port=12001),
            active,
        )
    with pytest.raises(lane_runtime.LaneError, match="PyNccl"):
        lane_runtime._check_no_overlap(
            _candidate(
                "lane-1",
                gpu_uuids=["GPU-b"],
                listen_port=11001,
                dist_init_port=12001,
                pynccl_port_base=21002,
            ),
            active,
        )
    with pytest.raises(lane_runtime.LaneError, match="writable path"):
        lane_runtime._check_no_overlap(
            _candidate(
                "lane-1",
                gpu_uuids=["GPU-b"],
                listen_port=11001,
                dist_init_port=12001,
                pynccl_port_base=22000,
                paths={"storage": "/lanes/lane-0/storage"},
            ),
            active,
        )


def test_overlap_checks_nested_and_intra_lane_writable_paths():
    active = [
        _candidate(
            paths={"storage": "/lanes/lane-0/storage"},
        )
    ]
    with pytest.raises(lane_runtime.LaneError, match="active lane"):
        lane_runtime._check_no_overlap(
            _candidate(
                "lane-1",
                gpu_uuids=["GPU-b"],
                listen_port=11001,
                dist_init_port=12001,
                pynccl_port_base=22000,
                paths={"storage": "/lanes/lane-0/storage/nested"},
            ),
            active,
        )
    with pytest.raises(lane_runtime.LaneError, match="each other"):
        lane_runtime._check_no_overlap(
            _candidate(
                paths={
                    "storage": "/lanes/lane-0/storage",
                    "temp": "/lanes/lane-0/storage/tmp",
                }
            ),
            [],
        )


def test_overlap_checks_ports_against_other_lane_pynccl_range():
    active = [_candidate(gpu_uuids=["GPU-a", "GPU-b"])]
    with pytest.raises(lane_runtime.LaneError, match="PyNccl"):
        lane_runtime._check_no_overlap(
            _candidate(
                "lane-1",
                gpu_uuids=["GPU-c", "GPU-d"],
                listen_port=21001,
                dist_init_port=12001,
                pynccl_port_base=22000,
            ),
            active,
        )
    with pytest.raises(lane_runtime.LaneError, match="PyNccl"):
        lane_runtime._check_no_overlap(
            _candidate(
                "lane-1",
                gpu_uuids=["GPU-c", "GPU-d"],
                listen_port=11001,
                dist_init_port=13001,
                pynccl_port_base=12000,
            ),
            active,
        )
    lane_runtime._check_no_overlap(
        _candidate(
            "lane-1",
            gpu_uuids=["GPU-c", "GPU-d"],
            listen_port=21004,
            dist_init_port=13001,
            pynccl_port_base=22000,
        ),
        active,
    )


def test_gpu_admission_requires_present_and_idle_physical_uuids(monkeypatch):
    monkeypatch.setattr(lane_runtime, "_gpu_inventory", lambda: {"GPU-a"})
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    lane_runtime._check_gpus_free(["GPU-a"])

    with pytest.raises(lane_runtime.LaneError, match="not present"):
        lane_runtime._check_gpus_free(["GPU-b"])

    monkeypatch.setattr(
        lane_runtime,
        "_gpu_processes",
        lambda: [("GPU-a", 123)],
    )
    with pytest.raises(lane_runtime.LaneError, match="live compute"):
        lane_runtime._check_gpus_free(["GPU-a"])


def test_resource_names_match_core_lane_lease_contract():
    candidate = _candidate(
        gpu_uuids=["GPU-a", "GPU-b"],
        paths={
            "storage": "/lanes/lane-0/storage",
            "temp": "/lanes/lane-0/tmp",
        },
    )
    resources = lane_runtime._resource_names(candidate)

    assert "gpu:GPU-a" in resources
    assert "gpu:GPU-b" in resources
    assert "port:11000" in resources
    assert "port:12000" in resources
    assert "pynccl:21000:4" in resources
    for path in candidate["paths"].values():
        digest = lane_runtime.hashlib.sha256(path.encode()).hexdigest()
        resource = f"path:{digest}"
        assert resource in resources
        assert lane_runtime._resource_filename(resource) == (
            lane_runtime.hashlib.sha256(resource.encode()).hexdigest()
            + ".lock"
        )


def test_lock_conflict_is_non_destructive(tmp_path):
    path = tmp_path / "resource.lock"
    first = lane_runtime._open_lock(path, fcntl.LOCK_EX)
    try:
        with pytest.raises(BlockingIOError):
            lane_runtime._open_lock(path, fcntl.LOCK_EX)
    finally:
        lane_runtime._close_fd(first)

    replacement = lane_runtime._open_lock(path, fcntl.LOCK_EX)
    lane_runtime._close_fd(replacement)


def test_parent_close_does_not_unlock_child_open_file_description(tmp_path):
    path = tmp_path / "resource.lock"
    parent_fd = lane_runtime._open_lock(path, fcntl.LOCK_EX)
    child_fd = os.dup(parent_fd)
    lane_runtime._close_inherited_parent_fd(parent_fd)
    try:
        with pytest.raises(BlockingIOError):
            lane_runtime._open_lock(path, fcntl.LOCK_EX)
    finally:
        lane_runtime._close_fd(child_fd)


def test_exclusive_run_refuses_while_shared_lane_lease_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path)
    commands = []
    monkeypatch.setattr(
        lane_runtime.subprocess,
        "run",
        lambda command, check: commands.append(command)
        or SimpleNamespace(returncode=0),
    )
    args = SimpleNamespace(command=["--", "true"])
    parent_fd = lane_runtime._open_lock(tmp_path / "host.lock", fcntl.LOCK_SH)
    lane_fd = os.dup(parent_fd)
    lane_runtime._close_inherited_parent_fd(parent_fd)
    try:
        with pytest.raises(BlockingIOError):
            lane_runtime.exclusive_run(args)
        assert commands == []
    finally:
        lane_runtime._close_fd(lane_fd)

    assert lane_runtime.exclusive_run(args) == 0
    assert commands == [["true"]]


def test_pid_identity_uses_boot_id_start_time_group_and_command(
    tmp_path, monkeypatch
):
    proc_root = tmp_path / "proc"
    (proc_root / "sys/kernel/random").mkdir(parents=True)
    (proc_root / "sys/kernel/random/boot_id").write_text("boot-a\n")
    pid_dir = proc_root / "123"
    pid_dir.mkdir()
    prefix = "123 (batchgen worker) "
    fields = ["S"] + ["0"] * 18 + ["987"] + ["0"] * 4
    (pid_dir / "stat").write_text(prefix + " ".join(fields))
    command = [
        "/usr/bin/python3", "-m", "batchgen.launch_http_server",
        "--instance-id", "lane-0",
    ]
    (pid_dir / "cmdline").write_bytes(
        b"\0".join(arg.encode() for arg in command) + b"\0"
    )
    monkeypatch.setattr(lane_runtime.os, "getpgid", lambda pid: 456)
    manifest = {
        "pid": 123,
        "boot_id": "boot-a",
        "pid_start_time": 987,
        "process_group": 456,
        "command": command,
    }

    assert lane_runtime._pid_identity_matches(manifest, proc_root)
    manifest["command"] = [*command[:-1], "lane-1"]
    assert not lane_runtime._pid_identity_matches(manifest, proc_root)
    assert lane_runtime._pid_process_identity_matches(manifest, proc_root)
    manifest.pop("command")
    assert not lane_runtime._pid_identity_matches(manifest, proc_root)
    assert lane_runtime._pid_process_identity_matches(manifest, proc_root)
    manifest["command"] = command
    manifest["pid_start_time"] = 988
    assert not lane_runtime._pid_identity_matches(manifest, proc_root)


def test_process_group_liveness_does_not_depend_on_leader_pid(monkeypatch):
    def fake_killpg(process_group, sig):
        assert process_group == 456
        assert sig == 0

    monkeypatch.setattr(lane_runtime.os, "killpg", fake_killpg)
    assert lane_runtime._process_group_exists(456)

    def missing_group(process_group, sig):
        raise ProcessLookupError

    monkeypatch.setattr(lane_runtime.os, "killpg", missing_group)
    assert not lane_runtime._process_group_exists(456)


def test_pidfd_owner_change_after_open_refuses_signal(monkeypatch):
    source = os.open(os.devnull, os.O_RDONLY)
    opened = []

    def open_pidfd(pid):
        assert pid == 123
        fd = os.dup(source)
        opened.append(fd)
        return fd

    monkeypatch.setattr(lane_runtime.os, "pidfd_open", open_pidfd, raising=False)
    monkeypatch.setattr(
        lane_runtime.signal,
        "pidfd_send_signal",
        lambda *args: pytest.fail("unverified owner must not be signaled"),
        raising=False,
    )
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)

    try:
        with pytest.raises(lane_runtime.LaneError, match="identity changed"):
            lane_runtime._open_verified_owner_pidfd({"pid": 123})
        with pytest.raises(OSError):
            os.fstat(opened[0])
    finally:
        os.close(source)


@pytest.mark.skipif(
    not hasattr(os, "pidfd_open") or not hasattr(lane_runtime.signal, "pidfd_send_signal"),
    reason="Linux pidfd APIs are required",
)
def test_pidfd_signals_only_the_verified_process(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(60)"]
    process = subprocess.Popen(command, start_new_session=True)
    pidfd = None
    try:
        manifest = {
            "pid": process.pid,
            "boot_id": lane_runtime._boot_id(),
            "pid_start_time": lane_runtime._proc_start_time(process.pid),
            "process_group": os.getpgid(process.pid),
            "command": command,
        }
        with pytest.raises(lane_runtime.LaneError, match="identity changed"):
            lane_runtime._open_verified_owner_pidfd(
                {**manifest, "command": [*command[:-1], "import time; time.sleep(59)"]}
            )
        assert process.poll() is None
        stopped_manifest = {
            **_candidate(), **manifest, "state": "stopped", "command": ["wrong"],
        }
        lane_runtime._atomic_json(tmp_path / "lane-0.json", stopped_manifest)
        with pytest.raises(lane_runtime.LaneError, match="live owner"):
            lane_runtime._active_manifests(tmp_path)
        pidfd = lane_runtime._open_verified_owner_pidfd(manifest)
        lane_runtime._signal_pidfd(pidfd, lane_runtime.signal.SIGTERM)
        assert process.wait(timeout=5) == -lane_runtime.signal.SIGTERM
    finally:
        if process.poll() is None:
            if pidfd is not None:
                lane_runtime._signal_pidfd(pidfd, lane_runtime.signal.SIGKILL)
            else:
                process.kill()
            process.wait(timeout=5)
        if pidfd is not None:
            os.close(pidfd)


def test_live_lane_stop_requires_pidfd_support(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update({"state": "admitted", "pid": 123, "process_group": 456})
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: True)
    monkeypatch.delattr(lane_runtime.os, "pidfd_open", raising=False)
    monkeypatch.delattr(lane_runtime.signal, "pidfd_send_signal", raising=False)
    monkeypatch.setattr(
        lane_runtime.os,
        "kill",
        lambda *args: pytest.fail("numeric PID must not be signaled"),
    )
    monkeypatch.setattr(
        lane_runtime.os,
        "killpg",
        lambda *args: pytest.fail("process group must not be signaled"),
    )

    args = SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)
    with pytest.raises(lane_runtime.LaneError, match="requires Linux pidfd"):
        lane_runtime.stop_lane(args)
    assert lane_runtime._read_json(state_path)["state"] == "admitted"


@pytest.mark.parametrize("command", ["status", "stop", "verify"])
def test_lane_commands_reject_instance_id_path_traversal(tmp_path, command):
    state_root = tmp_path / "state"
    state_root.mkdir()
    (tmp_path / "foreign.json").write_text('{"unrelated": true}')
    args = SimpleNamespace(
        state_root=state_root,
        instance_id="../foreign",
        timeout=0,
    )
    operation = {
        "status": lane_runtime.lane_status,
        "stop": lane_runtime.stop_lane,
        "verify": lane_runtime.verify_lane,
    }[command]

    with pytest.raises(lane_runtime.LaneError, match="instance_id"):
        operation(args)


@pytest.mark.parametrize("owner_still_valid", [False, True])
def test_stop_pidfd_escalation_requires_current_owner_identity(
    tmp_path, monkeypatch, owner_still_valid
):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "pid": 123,
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    identity_checks = iter([True, True, owner_still_valid])
    monkeypatch.setattr(
        lane_runtime,
        "_pid_identity_matches",
        lambda value: next(identity_checks),
    )
    group_checks = iter([True, False, False])
    monkeypatch.setattr(
        lane_runtime,
        "_process_group_exists",
        lambda process_group: next(group_checks),
    )
    signals = []
    pidfd_source = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(
        lane_runtime.os,
        "pidfd_open",
        lambda pid: os.dup(pidfd_source),
        raising=False,
    )
    monkeypatch.setattr(
        lane_runtime.signal,
        "pidfd_send_signal",
        lambda fd, sig: signals.append(("pidfd", sig)),
        raising=False,
    )
    monkeypatch.setattr(
        lane_runtime.os,
        "kill",
        lambda pid, sig: pytest.fail("numeric PID must not be signaled"),
    )
    monkeypatch.setattr(
        lane_runtime.os,
        "killpg",
        lambda process_group, sig: pytest.fail("process group must not be signaled"),
    )
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    args = SimpleNamespace(
        state_root=state_root,
        instance_id="lane-0",
        timeout=0,
    )

    try:
        if owner_still_valid:
            assert lane_runtime.stop_lane(args)["state"] == "stopped"
        else:
            with pytest.raises(lane_runtime.LaneError, match="owner identity changed"):
                lane_runtime.stop_lane(args)
        assert lane_runtime._read_json(state_path)["state"] == (
            "stopped" if owner_still_valid else "failed"
        )
        assert ("pidfd", lane_runtime.signal.SIGTERM) in signals
        assert (("pidfd", lane_runtime.signal.SIGKILL) in signals) == owner_still_valid
    finally:
        os.close(pidfd_source)


def test_stop_reaps_dead_owner_without_signaling(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "pid": 123,
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    monkeypatch.setattr(
        lane_runtime.os,
        "kill",
        lambda *args: pytest.fail("dead owner must not be signaled"),
    )
    monkeypatch.setattr(
        lane_runtime.os,
        "killpg",
        lambda *args: pytest.fail("dead process group must not be signaled"),
    )
    args = SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)

    result = lane_runtime.stop_lane(args)

    assert result["state"] == "stopped"
    assert lane_runtime._read_json(state_path)["state"] == "stopped"


def test_stop_preserves_dead_owner_with_live_group(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update({"state": "admitted", "pid": 123, "process_group": 456})
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: True)
    monkeypatch.setattr(
        lane_runtime.os,
        "kill",
        lambda *args: pytest.fail("unverified owner must not be signaled"),
    )
    monkeypatch.setattr(
        lane_runtime.os,
        "killpg",
        lambda *args: pytest.fail("unverified group must not be signaled"),
    )
    args = SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)

    with pytest.raises(lane_runtime.LaneError, match="unverified lane owner"):
        lane_runtime.stop_lane(args)

    assert lane_runtime._read_json(state_path)["state"] == "admitted"


def test_stop_cannot_overwrite_manifest_during_admission(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    state_path = state_root / "lane-0.json"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path / "locks")
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    lock_root = lane_runtime._ensure_private_dir(lane_runtime.HOST_LOCK_ROOT)
    admission_fd = lane_runtime._open_lock(lock_root / "admission.lock", fcntl.LOCK_EX)
    try:
        args = SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)
        with pytest.raises(BlockingIOError):
            lane_runtime.stop_lane(args)
        assert lane_runtime._read_json(state_path) == manifest
    finally:
        lane_runtime._close_fd(admission_fd)
    assert lane_runtime.stop_lane(args)["state"] == "stopped"


def test_stop_preserves_dead_owner_with_residual_gpu(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "pid": 123,
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [("GPU-a", 789)])
    monkeypatch.setattr(
        lane_runtime.os,
        "kill",
        lambda *args: pytest.fail("dead owner must not be signaled"),
    )
    args = SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)

    with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
        lane_runtime.stop_lane(args)

    failed = lane_runtime._read_json(state_path)
    assert failed["state"] == "failed"
    assert failed["residual_gpu_processes"] == [["GPU-a", 789]]


def test_stop_preserves_state_when_assigned_gpu_still_has_a_process(
    tmp_path, monkeypatch
):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "pid": 123,
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: True)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    pidfd_source = os.open(os.devnull, os.O_RDONLY)
    monkeypatch.setattr(
        lane_runtime.os,
        "pidfd_open",
        lambda pid: os.dup(pidfd_source),
        raising=False,
    )
    monkeypatch.setattr(
        lane_runtime.signal,
        "pidfd_send_signal",
        lambda fd, sig: None,
        raising=False,
    )
    monkeypatch.setattr(
        lane_runtime,
        "_gpu_processes",
        lambda: [("GPU-a", 789)],
    )
    args = SimpleNamespace(
        state_root=state_root,
        instance_id="lane-0",
        timeout=0,
    )

    try:
        with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
            lane_runtime.stop_lane(args)
    finally:
        os.close(pidfd_source)

    failed = lane_runtime._read_json(state_path)
    assert failed["state"] == "failed"
    assert failed["residual_gpu_processes"] == [["GPU-a", 789]]


def test_verify_rejects_foreign_process_only_on_assigned_gpu(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update(
        {
            "state": "admitted",
            "pid": 123,
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    state_path = state_root / "lane-0.json"
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: True)
    monkeypatch.setattr(lane_runtime, "_resource_names", lambda value: ())
    monkeypatch.setattr(lane_runtime.os, "getpgid", lambda pid: 789)
    args = SimpleNamespace(state_root=state_root, instance_id="lane-0")

    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [("GPU-b", 999)])
    assert lane_runtime.verify_lane(args)["verified"] is True

    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [("GPU-a", 999)])
    with pytest.raises(lane_runtime.LaneError, match="foreign GPU processes"):
        lane_runtime.verify_lane(args)
    assert lane_runtime._read_json(state_path) == manifest


@pytest.mark.parametrize("same_lane", [False, True])
def test_dead_lane_closeout_matches_only_exact_instance_shm(
    tmp_path, monkeypatch, same_lane
):
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    shm_name = (
        f"batchgen_lane_{'a' * 32}.host_kv"
        if same_lane
        else f"batchgen_lane_{'a' * 32}_b_{'b' * 32}.host_kv"
    )
    shm_object = shm_dir / shm_name
    shm_object.touch()
    state_root = tmp_path / "state"
    manifest = _candidate("lane")
    manifest.update(
        {
            "state": "admitted",
            "process_group": 456,
            "paths": {"temp": str(tmp_path / "lane-tmp")},
        }
    )
    lane_runtime._atomic_json(state_root / "lane.json", manifest)
    monkeypatch.setattr(lane_runtime, "SHM_ROOT", shm_dir)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    args = SimpleNamespace(state_root=state_root, instance_id="lane")

    if same_lane:
        with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
            lane_runtime.stop_lane(args)
        assert lane_runtime._read_json(state_root / "lane.json")["state"] == "failed"
    else:
        assert lane_runtime.stop_lane(args)["state"] == "stopped"
    assert shm_object.exists()


def _proc_locks(tmp_path, *lines):
    proc_root = tmp_path / "proc"
    proc_root.mkdir(exist_ok=True)
    (proc_root / "locks").write_text("".join(f"{line}\n" for line in lines))
    return proc_root


def _lock_entry(path, pid, kind="FLOCK", access="WRITE"):
    metadata = path.stat()
    return (
        f"1: {kind}  ADVISORY  {access} {pid} "
        f"{os.major(metadata.st_dev):02x}:"
        f"{os.minor(metadata.st_dev):02x}:{metadata.st_ino} 0 EOF"
    )


def test_instance_lock_probe_observes_exact_owner_without_locking(tmp_path):
    path = tmp_path / "instance-lane-0.lock"
    missing_proc = _proc_locks(tmp_path)

    assert not lane_runtime._instance_lock_is_held(path, 123, missing_proc)
    assert not path.exists()

    held = lane_runtime._open_lock(path, fcntl.LOCK_EX)
    try:
        assert lane_runtime._instance_lock_is_held(
            path, 123, _proc_locks(tmp_path, _lock_entry(path, 123))
        )
        # A blocked waiter for the same file is not the holder.
        assert not lane_runtime._instance_lock_is_held(
            path,
            123,
            _proc_locks(tmp_path, "1: -> " + _lock_entry(path, 123)[3:]),
        )
        assert not lane_runtime._instance_lock_is_held(
            path, 999, _proc_locks(tmp_path, _lock_entry(path, 123))
        )
        assert not lane_runtime._instance_lock_is_held(
            path,
            123,
            _proc_locks(tmp_path, _lock_entry(path, 123, kind="POSIX")),
        )
        assert not lane_runtime._instance_lock_is_held(
            path,
            123,
            _proc_locks(tmp_path, _lock_entry(path, 123, access="READ")),
        )
        other = tmp_path / "instance-lane-1.lock"
        other.touch()
        assert not lane_runtime._instance_lock_is_held(
            path, 123, _proc_locks(tmp_path, _lock_entry(other, 123))
        )
        # Observing must not disturb the lock the server already holds.
        with pytest.raises(BlockingIOError):
            lane_runtime._open_lock(path, fcntl.LOCK_EX)
    finally:
        lane_runtime._close_fd(held)


def test_instance_lock_probe_fails_closed_without_proc_locks(tmp_path):
    path = tmp_path / "instance-lane-0.lock"
    path.touch()

    with pytest.raises(lane_runtime.LaneError, match="cannot observe"):
        lane_runtime._instance_lock_is_held(path, 123, tmp_path / "absent")

    directory = tmp_path / "instance-lane-1.lock"
    directory.mkdir()
    with pytest.raises(lane_runtime.LaneError, match="not a regular file"):
        lane_runtime._instance_lock_is_held(
            directory, 123, _proc_locks(tmp_path)
        )


def test_admission_wait_fails_closed_without_observed_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path)
    monkeypatch.setattr(
        lane_runtime, "_instance_lock_is_held", lambda *args: False
    )

    with pytest.raises(lane_runtime.LaneError, match="before timeout"):
        lane_runtime._wait_for_instance_lock(
            "lane-0", SimpleNamespace(pid=123, poll=lambda: None), 0.2
        )

    with pytest.raises(lane_runtime.LaneError, match="exited before admission"):
        lane_runtime._wait_for_instance_lock(
            "lane-0",
            SimpleNamespace(poll=lambda: 1, returncode=1),
            0.2,
        )

    monkeypatch.setattr(
        lane_runtime, "_instance_lock_is_held", lambda *args: True
    )
    lane_runtime._wait_for_instance_lock(
        "lane-0", SimpleNamespace(pid=123, poll=lambda: None), 0.2
    )


# Hold the run lock LOCK_SH exactly as every process of a live run does.
_HOLD_RUN_LOCK = (
    "import fcntl, os, sys, time;"
    "fd = os.open(sys.argv[1], os.O_RDWR);"
    "fcntl.flock(fd, fcntl.LOCK_SH);"
    "sys.stdout.write('held\\n');"
    "sys.stdout.flush();"
    "time.sleep(60)"
)


def _dead_lane_stop_fixture(tmp_path, monkeypatch):
    """A lane whose owner and process group are already gone."""
    temp_root = tmp_path / "lane-tmp"
    temp_root.mkdir()
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    state_root = tmp_path / "state"
    manifest = _candidate("lane")
    manifest.update(
        {
            "state": "admitted",
            "process_group": 456,
            "paths": {"temp": str(temp_root)},
        }
    )
    lane_runtime._atomic_json(state_root / "lane.json", manifest)
    monkeypatch.setattr(lane_runtime, "SHM_ROOT", shm_dir)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_process_group_exists", lambda value: False)
    monkeypatch.setattr(lane_runtime, "_gpu_processes", lambda: [])
    return SimpleNamespace(
        temp_root=temp_root,
        shm_dir=shm_dir,
        state_path=state_root / "lane.json",
        args=SimpleNamespace(state_root=state_root, instance_id="lane"),
    )


def _run_dir(temp_root, name, *, run_lock=True):
    directory = temp_root / name
    directory.mkdir()
    if run_lock:
        (directory / lane_runtime._RUN_LOCK_NAME).touch()
    return directory


def test_stop_reclaims_a_dead_run_and_leaves_other_instances_alone(
    tmp_path, monkeypatch
):
    fixture = _dead_lane_stop_fixture(tmp_path, monkeypatch)
    dead = _run_dir(fixture.temp_root, f"batchgen_lane_{'a' * 32}")
    dead_shm = fixture.shm_dir / f"{dead.name}.host_kv"
    dead_shm.touch()
    other = _run_dir(fixture.temp_root, f"batchgen_lane_b_{'a' * 32}")
    other_shm = fixture.shm_dir / f"{other.name}.host_kv"
    other_shm.touch()

    # The other instance's leftovers are not this lane's to reclaim, so they
    # stay residual exactly as before.
    with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
        lane_runtime.stop_lane(fixture.args)

    failed = lane_runtime._read_json(fixture.state_path)
    assert failed["state"] == "failed"
    assert failed["reclaimed"] == [dead.name]
    assert failed["residual_runtime_dirs"] == [str(other)]
    assert failed["residual_shm"] == []
    assert not dead.exists()
    assert not dead_shm.exists()
    assert (other / lane_runtime._RUN_LOCK_NAME).exists()
    assert other_shm.exists()


def test_stop_reclaims_the_last_dead_run_and_completes(tmp_path, monkeypatch):
    fixture = _dead_lane_stop_fixture(tmp_path, monkeypatch)
    dead = _run_dir(fixture.temp_root, f"batchgen_lane_{'a' * 32}")
    dead_shm = fixture.shm_dir / f"{dead.name}.host_kv"
    dead_shm.touch()
    unrelated = fixture.shm_dir / "nccl-abcdef"
    unrelated.touch()

    result = lane_runtime.stop_lane(fixture.args)

    assert result["state"] == "stopped"
    assert result["reclaimed"] == [dead.name]
    assert lane_runtime._read_json(fixture.state_path)["state"] == "stopped"
    assert list(fixture.temp_root.iterdir()) == []
    assert not dead_shm.exists()
    assert unrelated.exists()


def test_stop_keeps_a_run_whose_lock_a_live_process_holds(tmp_path, monkeypatch):
    fixture = _dead_lane_stop_fixture(tmp_path, monkeypatch)
    live = _run_dir(fixture.temp_root, f"batchgen_lane_{'a' * 32}")
    live_shm = fixture.shm_dir / f"{live.name}.host_kv"
    live_shm.touch()
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _HOLD_RUN_LOCK,
            str(live / lane_runtime._RUN_LOCK_NAME),
        ],
        stdout=subprocess.PIPE,
    )
    try:
        assert holder.stdout.readline() == b"held\n"
        with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
            lane_runtime.stop_lane(fixture.args)
    finally:
        holder.kill()
        holder.wait(timeout=5)
        holder.stdout.close()

    failed = lane_runtime._read_json(fixture.state_path)
    assert failed["state"] == "failed"
    assert "reclaimed" not in failed
    assert failed["residual_runtime_dirs"] == [str(live)]
    assert failed["residual_shm"] == [str(live_shm)]
    assert (live / lane_runtime._RUN_LOCK_NAME).exists()
    assert live_shm.exists()


@pytest.mark.parametrize("flaw", ["no_run_lock", "symlink"])
def test_stop_keeps_a_runtime_dir_whose_death_cannot_be_proven(
    tmp_path, monkeypatch, flaw
):
    fixture = _dead_lane_stop_fixture(tmp_path, monkeypatch)
    name = f"batchgen_lane_{'a' * 32}"
    if flaw == "no_run_lock":
        residual = _run_dir(fixture.temp_root, name, run_lock=False)
    else:
        target = tmp_path / "elsewhere"
        target.mkdir()
        (target / lane_runtime._RUN_LOCK_NAME).touch()
        residual = fixture.temp_root / name
        residual.symlink_to(target, target_is_directory=True)
    residual_shm = fixture.shm_dir / f"{name}.host_kv"
    residual_shm.touch()

    with pytest.raises(lane_runtime.LaneError, match="residual lane resources"):
        lane_runtime.stop_lane(fixture.args)

    failed = lane_runtime._read_json(fixture.state_path)
    assert failed["state"] == "failed"
    assert "reclaimed" not in failed
    assert failed["residual_runtime_dirs"] == [str(residual)]
    assert failed["residual_shm"] == [str(residual_shm)]
    assert residual.is_dir()
    assert residual.is_symlink() == (flaw == "symlink")
    assert residual_shm.exists()


def test_run_shm_removal_touches_only_this_run_regular_files(tmp_path):
    shm_dir = tmp_path / "shm"
    shm_dir.mkdir()
    prefix = f"batchgen_lane_{'a' * 32}."
    regular = shm_dir / f"{prefix}host_kv"
    regular.touch()
    nested = shm_dir / f"{prefix}dir"
    nested.mkdir()
    link = shm_dir / f"{prefix}link"
    link.symlink_to(tmp_path / "outside")
    other = shm_dir / f"batchgen_lane_{'b' * 32}.host_kv"
    other.touch()

    assert lane_runtime._unlink_run_shm(shm_dir, prefix) == [str(regular)]
    assert not regular.exists()
    assert nested.is_dir()
    assert link.is_symlink()
    assert other.exists()


def test_prepare_paths_pins_both_packages_to_one_worktree(tmp_path):
    worktree = tmp_path / "worktree"
    (worktree / "batchgen").mkdir(parents=True)
    (worktree / "batchgen_kernels").mkdir()
    lane_root = tmp_path / "lane"
    converted = lane_root / "converted"

    pyroot, paths, log_path = lane_runtime._prepare_paths(
        lane_root,
        worktree,
        converted,
    )

    assert (pyroot / "batchgen").resolve() == (worktree / "batchgen").resolve()
    assert (pyroot / "batchgen_kernels").resolve() == (
        worktree / "batchgen_kernels"
    ).resolve()
    assert Path(paths["converted_checkpoint"]).is_relative_to(lane_root)
    assert log_path == lane_root / "logs" / "server.log"


def test_lane_root_inside_worktree_is_rejected_before_creation(tmp_path):
    worktree = tmp_path / "worktree"
    (worktree / "batchgen").mkdir(parents=True)
    (worktree / "batchgen_kernels").mkdir()
    lane_root = worktree / "lane"

    with pytest.raises(lane_runtime.LaneError, match="worktree"):
        lane_runtime._prepare_paths(lane_root, worktree, lane_root / "converted")

    assert not lane_root.exists()


def _mountinfo(tmp_path, *mounts):
    """Write a fake mountinfo with (mount point, filesystem type) entries."""
    lines = []
    for index, (mount_point, fs_type) in enumerate(mounts):
        escaped = str(mount_point).replace("\\", "\\134").replace(" ", "\\040")
        lines.append(
            f"{20 + index} 1 0:{30 + index} / {escaped} rw,relatime "
            f"shared:{index + 1} - {fs_type} source rw"
        )
    path = tmp_path / "mountinfo"
    path.write_text("\n".join(lines) + "\n")
    return path


def _lane_worktree(tmp_path):
    worktree = tmp_path / "worktree"
    (worktree / "batchgen").mkdir(parents=True)
    (worktree / "batchgen_kernels").mkdir()
    return worktree


@pytest.mark.parametrize(
    "fs_type", ["ext4", "xfs", "btrfs", "overlay", "tmpfs", "fuseblk", "fuse.fuse-overlayfs"]
)
def test_lane_caches_on_a_local_filesystem_are_admitted(tmp_path, fs_type):
    worktree = _lane_worktree(tmp_path)
    lane_root = tmp_path / "lane"
    mountinfo = _mountinfo(tmp_path, ("/", fs_type))

    _, paths, _ = lane_runtime._prepare_paths(
        lane_root, worktree, lane_root / "converted", mountinfo_path=mountinfo
    )

    assert Path(paths["triton"]).is_dir()


@pytest.mark.parametrize(
    "fs_type",
    sorted(lane_runtime._NETWORK_FS_TYPES) + ["fuse", "fuse.sshfs", "fuse.unknown"],
)
def test_lane_caches_on_a_network_filesystem_are_refused_before_creation(
    tmp_path, fs_type
):
    worktree = _lane_worktree(tmp_path)
    shared = Path(os.path.realpath(tmp_path)) / "shared"
    lane_root = shared / "lanes" / "lane-0"
    mountinfo = _mountinfo(tmp_path, ("/", "ext4"), (shared, fs_type))

    with pytest.raises(lane_runtime.LaneError) as error:
        lane_runtime._prepare_paths(
            lane_root, worktree, lane_root / "converted", mountinfo_path=mountinfo
        )

    message = str(error.value)
    assert str(lane_root / "tmp") in message
    assert f"a {fs_type} filesystem" in message
    assert f"mounted at {shared}" in message
    assert "--lane-root" in message
    assert not shared.exists()


def test_required_network_filesystem_types_are_classified():
    for fs_type in ("nfs", "nfs4", "ceph", "cifs", "smb3", "lustre", "gpfs", "beegfs"):
        assert lane_runtime._is_network_fs(fs_type)
    for fs_type in ("ext4", "xfs", "tmpfs", "overlay", "nfsd", "fuseblk", "fusectl"):
        assert not lane_runtime._is_network_fs(fs_type)


def test_cache_filesystem_is_the_longest_mount_point_prefix(tmp_path):
    root = Path(os.path.realpath(tmp_path))
    mounts = [
        ("/", "ext4"),
        (root / "shared", "nfs4"),
        (root / "shared" / "local", "xfs"),
        (root / "shared-other", "ceph"),
        (root / "with space", "lustre"),
    ]
    parsed = lane_runtime._read_mounts(_mountinfo(tmp_path, *mounts))

    assert parsed == [(str(mount_point), fs_type) for mount_point, fs_type in mounts]
    assert lane_runtime._mount_of(root / "shared" / "lane", parsed)[1] == "nfs4"
    assert lane_runtime._mount_of(root / "shared" / "local" / "lane", parsed) == (
        str(root / "shared" / "local"),
        "xfs",
    )
    # A sibling whose name merely starts with a mount point is not inside it.
    assert lane_runtime._mount_of(root / "sharedx" / "lane", parsed)[1] == "ext4"
    assert lane_runtime._mount_of(root / "shared-other", parsed)[1] == "ceph"
    assert lane_runtime._mount_of(root / "with space" / "lane", parsed)[1] == "lustre"


def test_stacked_mounts_resolve_to_the_last_one_listed(tmp_path):
    root = Path(os.path.realpath(tmp_path))
    lanes = str(root / "lanes")
    mounts = [("/", "ext4"), (lanes, "nfs"), (lanes, "xfs")]

    assert lane_runtime._mount_of(root / "lanes" / "lane-0", mounts)[1] == "xfs"


def test_local_mount_under_a_network_lane_root_holds_only_part_of_the_caches(tmp_path):
    worktree = _lane_worktree(tmp_path)
    shared = Path(os.path.realpath(tmp_path)) / "shared"
    lane_root = shared / "lane-0"
    mountinfo = _mountinfo(
        tmp_path,
        ("/", "ext4"),
        (shared, "ceph"),
        *((lane_root / name, "xfs") for name in ("tmp", "triton-cache")),
    )

    with pytest.raises(lane_runtime.LaneError, match="torch-extensions is on a ceph"):
        lane_runtime._prepare_paths(
            lane_root, worktree, lane_root / "converted", mountinfo_path=mountinfo
        )

    every_cache_local = _mountinfo(
        tmp_path,
        ("/", "ext4"),
        (shared, "ceph"),
        *((lane_root / name, "xfs") for name in lane_runtime._CACHE_DIRS.values()),
    )
    _, paths, log_path = lane_runtime._prepare_paths(
        lane_root, worktree, lane_root / "converted", mountinfo_path=every_cache_local
    )
    assert Path(paths["cuda"]).is_dir()
    assert log_path.parent.is_dir()


def test_symlinked_lane_root_parent_is_classified_by_its_target(tmp_path):
    worktree = _lane_worktree(tmp_path)
    root = Path(os.path.realpath(tmp_path))
    shared = root / "shared"
    shared.mkdir()
    (root / "local").mkdir()
    (root / "local" / "lanes").symlink_to(shared, target_is_directory=True)
    lane_root = root / "local" / "lanes" / "lane-0"
    mountinfo = _mountinfo(tmp_path, ("/", "ext4"), (shared, "nfs"))

    with pytest.raises(lane_runtime.LaneError, match="is on a nfs filesystem"):
        lane_runtime._prepare_paths(
            lane_root, worktree, lane_root / "converted", mountinfo_path=mountinfo
        )

    assert not (shared / "lane-0").exists()


def test_cache_filesystem_check_fails_closed_on_unusable_mountinfo(tmp_path):
    worktree = _lane_worktree(tmp_path)
    lane_root = tmp_path / "lane"
    malformed = tmp_path / "malformed"
    malformed.write_text("21 1 0:31 / / rw,relatime ext4 source rw\n")
    empty = tmp_path / "empty"
    empty.write_text("")

    for mountinfo, pattern in (
        (malformed, "malformed"),
        (empty, "no mount contains"),
        (tmp_path, "cannot read"),
    ):
        with pytest.raises(lane_runtime.LaneError, match=pattern):
            lane_runtime._prepare_paths(
                lane_root, worktree, lane_root / "converted", mountinfo_path=mountinfo
            )
    assert not lane_root.exists()


def test_cache_filesystem_check_is_skipped_without_mountinfo(tmp_path):
    worktree = _lane_worktree(tmp_path)
    lane_root = tmp_path / "lane"

    lane_runtime._prepare_paths(
        lane_root,
        worktree,
        lane_root / "converted",
        mountinfo_path=tmp_path / "no-proc" / "mountinfo",
    )

    assert (lane_root / "triton-cache").is_dir()


def test_nested_lane_root_is_rejected_before_touching_active_lane(tmp_path, monkeypatch):
    monkeypatch.setattr(lane_runtime, "STATE_ROOT", tmp_path / "state")
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path / "host-locks")
    monkeypatch.setattr(lane_runtime, "LANE_LOCK_ROOT", tmp_path / "lane-locks")
    active_root = tmp_path / "lane-0"
    monkeypatch.setattr(
        lane_runtime,
        "_active_manifests",
        lambda state_root: [{"lane_root": str(active_root)}],
    )
    monkeypatch.setattr(
        lane_runtime,
        "_check_memory",
        lambda *args: pytest.fail("admission continued into memory checks"),
    )
    worktree = tmp_path / "worktree"
    (worktree / "batchgen").mkdir(parents=True)
    (worktree / "batchgen_kernels").mkdir()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    nested_root = active_root / "logs" / "lane-1"
    args = argparse.Namespace(
        instance_id="lane-1",
        model="openai/gpt-oss-120b",
        gpu_uuid=["GPU-b"],
        listen_port=11001,
        dist_port=12001,
        pynccl_port_base=22000,
        pynccl_port_span=4,
        host_kv_cache_gb=1,
        host_memory_gb=192,
        shm_gb=128,
        safety_gb=64,
        checkpoint=checkpoint,
        converted_ckpt_dir=nested_root / "converted",
        worktree=worktree,
        lane_root=nested_root,
        python="/usr/bin/python3",
    )

    with pytest.raises(lane_runtime.LaneError, match="lane root overlaps"):
        lane_runtime.start_lane(args)

    assert not nested_root.exists()


def test_lane_root_admission_fails_closed_on_unknown_or_parent_root(tmp_path):
    active_root = tmp_path / "lane-0"
    with pytest.raises(lane_runtime.LaneError, match="valid lane root"):
        lane_runtime._check_lane_root_available(tmp_path / "lane-1", [{}])
    with pytest.raises(lane_runtime.LaneError, match="lane root overlaps"):
        lane_runtime._check_lane_root_available(
            tmp_path, [{"lane_root": str(active_root)}]
        )
    lane_runtime._check_lane_root_available(
        tmp_path / "lane-1", [{"lane_root": str(active_root)}]
    )


def test_spawn_intent_survives_pidfd_acquisition_failure(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    monkeypatch.setattr(lane_runtime, "STATE_ROOT", state_root)
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path / "host-locks")
    monkeypatch.setattr(lane_runtime, "LANE_LOCK_ROOT", tmp_path / "lane-locks")
    worktree = tmp_path / "worktree"
    (worktree / "batchgen").mkdir(parents=True)
    (worktree / "batchgen_kernels").mkdir()
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    lane_root = tmp_path / "lane"
    args = argparse.Namespace(
        instance_id="lane-0",
        model="openai/gpt-oss-120b",
        gpu_uuid=["GPU-a"],
        listen_port=11000,
        dist_port=12000,
        pynccl_port_base=21000,
        pynccl_port_span=4,
        host_kv_cache_gb=1,
        host_memory_gb=160,
        allow_cross_numa=False,
        shm_gb=96,
        safety_gb=64,
        checkpoint=checkpoint,
        converted_ckpt_dir=lane_root / "converted",
        worktree=worktree,
        lane_root=lane_root,
        python="/usr/bin/python3",
        o200k_base_file=tmp_path / "o200k_base.tiktoken",
        admission_timeout=1,
    )
    monkeypatch.setattr(lane_runtime, "_placement", lambda args: ([0], [0]))
    monkeypatch.setattr(lane_runtime, "_check_memory", lambda *args: None)
    monkeypatch.setattr(lane_runtime, "_check_ports_free", lambda *args: None)
    monkeypatch.setattr(lane_runtime, "_check_gpus_free", lambda *args: None)
    monkeypatch.setattr(lane_runtime, "_seed_o200k_base", lambda *args: tmp_path)
    monkeypatch.setattr(lane_runtime, "_require_pidfd_signaling", lambda: None)
    monkeypatch.setattr(lane_runtime.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(lane_runtime, "_proc_start_time", lambda pid: 1234)
    monkeypatch.setattr(lane_runtime, "_boot_id", lambda: "boot-a")
    monkeypatch.setattr(
        lane_runtime.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="deadbeef\n"),
    )

    def fake_popen(*args, **kwargs):
        intent = lane_runtime._read_json(state_root / "lane-0.json")
        assert intent["state"] == "starting"
        assert intent["instance_id"] == "lane-0"
        assert "pid" not in intent
        return SimpleNamespace(pid=123)

    monkeypatch.setattr(lane_runtime.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        lane_runtime.os,
        "pidfd_open",
        lambda pid: (_ for _ in ()).throw(OSError("injected pidfd failure")),
        raising=False,
    )

    with pytest.raises(OSError, match="injected pidfd failure"):
        lane_runtime.start_lane(args)

    manifest = lane_runtime._read_json(state_root / "lane-0.json")
    assert manifest["state"] == "starting"
    assert manifest["pid"] == 123
    assert manifest["pid_start_time"] == 1234
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    with pytest.raises(lane_runtime.LaneError, match="ambiguous stale lane"):
        lane_runtime._active_manifests(state_root)


def test_stop_preserves_spawn_intent_without_verified_owner(tmp_path, monkeypatch):
    state_root = tmp_path / "state"
    state_path = state_root / "lane-0.json"
    manifest = {**_candidate(), "state": "starting"}
    lane_runtime._atomic_json(state_path, manifest)
    monkeypatch.setattr(lane_runtime, "HOST_LOCK_ROOT", tmp_path / "locks")

    with pytest.raises(lane_runtime.LaneError, match="owner identity is unavailable"):
        lane_runtime.stop_lane(
            SimpleNamespace(state_root=state_root, instance_id="lane-0", timeout=0)
        )

    assert lane_runtime._read_json(state_path) == manifest


def test_o200k_base_cache_is_verified_and_lane_local(tmp_path, monkeypatch):
    data = b"qualified-encoding-asset"
    monkeypatch.setattr(
        lane_runtime, "_O200K_BASE_SHA256", hashlib.sha256(data).hexdigest()
    )
    source = tmp_path / "o200k_base.tiktoken"
    source.write_bytes(data)
    first = lane_runtime._seed_o200k_base(tmp_path / "lane-0", source)
    second = lane_runtime._seed_o200k_base(tmp_path / "lane-1", source)

    assert first != second
    assert (first / lane_runtime._O200K_BASE_CACHE_KEY).read_bytes() == data
    assert (second / lane_runtime._O200K_BASE_CACHE_KEY).read_bytes() == data
    assert lane_runtime._seed_o200k_base(tmp_path / "lane-0", source) == first

    (first / lane_runtime._O200K_BASE_CACHE_KEY).write_bytes(b"corrupt")
    with pytest.raises(lane_runtime.LaneError, match="cache checksum mismatch"):
        lane_runtime._seed_o200k_base(tmp_path / "lane-0", source)

    source.write_bytes(b"wrong-source")
    with pytest.raises(lane_runtime.LaneError, match="encoding checksum mismatch"):
        lane_runtime._seed_o200k_base(tmp_path / "lane-1", source)


def test_server_command_carries_exact_shared_contract(tmp_path):
    args = argparse.Namespace(
        python="/env/bin/python",
        model="openai/gpt-oss-120b",
        instance_id="lane-0",
        checkpoint=tmp_path / "checkpoint",
        listen_port=11000,
        dist_port=12000,
        pynccl_port_base=21000,
        pynccl_port_span=4,
        host_kv_cache_gb=16,
        gpu_uuid=["GPU-a", "GPU-b"],
    )
    candidate = _candidate(
        gpu_uuids=args.gpu_uuid,
        paths={
            "logs": str(tmp_path / "logs"),
            "storage": str(tmp_path / "storage"),
            "converted_checkpoint": str(tmp_path / "converted"),
        },
    )
    command = lane_runtime._server_command(args, candidate, manifest_fd=17)

    assert command[:3] == ["/env/bin/python", "-m", "batchgen.launch_http_server"]
    assert command[command.index("--runtime-mode") + 1] == "shared"
    assert command[command.index("--lane-lease-manifest-fd") + 1] == "17"
    assert command[command.index("--world-size") + 1] == "2"
    assert "--fast-init" not in command
    assert "--enable-hugetlbfs" not in command

    args.enable_cuda_graph = True
    args.enable_ep_with_offloading = True
    args.ep_offloading_ratio = 0.25
    command = lane_runtime._server_command(args, candidate, manifest_fd=17)
    assert "--enable-cuda-graph" in command
    assert "--enable-ep-with-offloading" in command
    assert command[command.index("--ep-offloading-ratio") + 1] == "0.25"
    with pytest.raises(lane_runtime.LaneError, match="ep-offloading-ratio"):
        lane_runtime._validate_start_args(args)
    args.model = "unqualified"
    with pytest.raises(lane_runtime.LaneError, match="unqualified"):
        lane_runtime._validate_start_args(args)


def test_memory_formula_charges_shmem_as_nonreclaimable():
    gib = 1024**3
    meminfo = {
        "MemTotal": 100 * gib,
        "MemFree": 10 * gib,
        "Buffers": 2 * gib,
        "Cached": 30 * gib,
        "Shmem": 8 * gib,
        "SReclaimable": 5 * gib,
    }
    assert lane_runtime._nonreclaimable_bytes(meminfo) == 61 * gib


def test_memory_admission_keeps_active_lane_safety_reserve(monkeypatch):
    from batchgen.hardware import numa

    gib = 1024**3
    monkeypatch.setattr(numa, "numa_node_meminfo", lambda n: SimpleNamespace(
        mem_total_bytes=400 * gib, nonreclaimable_bytes=0,
    ))
    monkeypatch.setattr(
        lane_runtime,
        "_parse_meminfo",
        lambda path: {
            "MemTotal": 400 * gib,
            "MemFree": 400 * gib,
            "Buffers": 0,
            "Cached": 0,
            "Shmem": 0,
            "SReclaimable": 0,
        },
    )
    # The shared regions are memfds charged to host memory, so no filesystem
    # capacity may gate admission.
    monkeypatch.setattr(
        lane_runtime.os,
        "statvfs",
        lambda path: pytest.fail("lane admission must not consult a filesystem"),
    )
    lane_runtime._check_memory(
        {
            "numa_nodes": [0],
            "host_memory_reservation_bytes": 100 * gib,
            "shm_reservation_bytes": 100 * gib,
            "safety_reserve_bytes": 64 * gib,
        },
        [],
    )
    active = [
        {
            "numa_nodes": [0],
            "host_memory_reservation_bytes": 250 * gib,
            "shm_reservation_bytes": 100 * gib,
            "safety_reserve_bytes": 64 * gib,
        }
    ]
    candidate = {
        "numa_nodes": [0],
        "host_memory_reservation_bytes": 100 * gib,
        "shm_reservation_bytes": 100 * gib,
        "safety_reserve_bytes": 1 * gib,
    }

    with pytest.raises(lane_runtime.LaneError, match="host-memory reservations"):
        lane_runtime._check_memory(candidate, active)


def test_gptoss_admission_rejects_underreported_lane_memory(tmp_path):
    args = SimpleNamespace(
        instance_id="lane-0",
        model="openai/gpt-oss-120b",
        gpu_uuid=["GPU-a"],
        listen_port=11000,
        dist_port=12000,
        pynccl_port_base=21000,
        pynccl_port_span=4,
        host_kv_cache_gb=64,
        host_memory_gb=256,
        shm_gb=128,
        safety_gb=64,
        checkpoint=tmp_path,
    )
    with pytest.raises(lane_runtime.LaneError, match="SHM reservation"):
        lane_runtime._validate_start_args(args)

    args.shm_gb = 150
    args.host_memory_gb = 200
    with pytest.raises(lane_runtime.LaneError, match="host-memory reservation"):
        lane_runtime._validate_start_args(args)

    args.host_memory_gb = 223
    lane_runtime._validate_start_args(args)

    args.safety_gb = 1
    with pytest.raises(lane_runtime.LaneError, match="safety reserve"):
        lane_runtime._validate_start_args(args)


def test_supervisor_bundle_is_accepted_by_core_lane_lease(
    tmp_path, monkeypatch
):
    core_lease = _load_core_lane_lease()
    lock_root = tmp_path / "locks"
    lock_root.mkdir(mode=0o700)
    paths = lane_runtime._canonical_paths(tmp_path, tmp_path / "converted")
    monkeypatch.setattr(core_lease.numa, "gpu_numa_nodes", lambda ids: dict.fromkeys(ids, 0))
    monkeypatch.setattr(core_lease.numa, "node_cpulist", lambda n: (0,))
    monkeypatch.setattr(core_lease.numa, "resolve_effective_numa_nodes", lambda: (0,))
    monkeypatch.setattr(core_lease.numa, "bind_process_or_thread_to_numa", lambda nodes: True)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0}, raising=False)
    env_names = {
        "TMPDIR": "temp",
        "TORCH_EXTENSIONS_DIR": "torch_extensions",
        "TRITON_CACHE_DIR": "triton",
        "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
        "CUDA_CACHE_PATH": "cuda",
        "XDG_CACHE_HOME": "xdg",
        "DG_JIT_CACHE_DIR": "dg_jit",
        "FLASHINFER_WORKSPACE_DIR": "flashinfer",
    }
    for env_name, path_name in env_names.items():
        monkeypatch.setenv(env_name, paths[path_name])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a,GPU-b")
    candidate = _candidate(
        gpu_uuids=["GPU-a", "GPU-b"],
        paths=paths,
    )
    resources = {}
    for resource in lane_runtime._resource_names(candidate):
        path = lock_root / lane_runtime._resource_filename(resource)
        resources[resource] = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    manifest = {
        "version": 2,
        "numa_nodes": [0],
        "allowed_cpus": [0],
        "num_islands": 1,
        "allow_cross_numa": False,
        "dist_init_ports": [12000],
        "host_memory_reservation_bytes": 256 * 1024**3,
        "instance_id": "lane-0",
        "gpu_uuids": ["GPU-a", "GPU-b"],
        "listen_port": 11000,
        "dist_init_port": 12000,
        "pynccl_port_base": 21000,
        "pynccl_port_span": 4,
        "paths": paths,
        "resources": resources,
    }
    manifest_path = tmp_path / "lease.json"
    manifest_path.write_text(json.dumps(manifest))
    manifest_fd = os.open(manifest_path, os.O_RDONLY)
    args = SimpleNamespace(
        lane_lease_manifest_fd=manifest_fd,
        instance_id="lane-0",
        world_size=2,
        listen_port=11000,
        dist_init_addr="localhost:12000",
        pynccl_port_base=21000,
        pynccl_port_span=4,
        log_dir=Path(paths["logs"]),
        storage_path=Path(paths["storage"]),
        converted_ckpt_dir=Path(paths["converted_checkpoint"]),
    )

    lease = core_lease.LaneLease.acquire(args, lock_root=lock_root)
    lease.close()


def test_ambiguous_stale_manifest_blocks_without_ttl_takeover(
    tmp_path, monkeypatch
):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update({"state": "admitted", "pid": 123})
    lane_runtime._atomic_json(state_root / "lane-0.json", manifest)
    monkeypatch.setattr(
        lane_runtime,
        "_pid_identity_matches",
        lambda value: False,
    )

    with pytest.raises(lane_runtime.LaneError, match="ambiguous stale"):
        lane_runtime._active_manifests(state_root)


def test_stopped_manifest_cannot_hide_live_pid_with_mismatched_command(
    tmp_path, monkeypatch
):
    state_root = tmp_path / "state"
    manifest = _candidate()
    manifest.update({"state": "stopped", "pid": 123, "command": ["wrong"]})
    lane_runtime._atomic_json(state_root / "lane-0.json", manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: False)
    monkeypatch.setattr(
        lane_runtime, "_pid_process_identity_matches", lambda value: True,
        raising=False,
    )

    with pytest.raises(lane_runtime.LaneError, match="live owner"):
        lane_runtime._active_manifests(state_root)


@pytest.mark.parametrize(
    "corruption",
    [
        "valid",
        "missing_gpu_uuids",
        "unhashable_gpu",
        "missing_host_reservation",
        "missing_shm_reservation",
        "missing_safety_reservation",
        "missing_temp_path",
        "filename_mismatch",
        "stopped_live_owner",
    ],
)
def test_manifest_admission_validates_live_ownership(
    tmp_path, monkeypatch, corruption
):
    state_root = tmp_path / "state"
    lane_root = tmp_path / "lane-0"
    paths = lane_runtime._canonical_paths(lane_root, lane_root / "converted")
    manifest = _candidate(paths=paths)
    manifest.update(
        version=2,
        numa_nodes=[0],
        allowed_cpus=[0],
        allow_cross_numa=False,
        num_islands=1,
        state="admitted",
        lane_root=str(lane_root),
        host_memory_reservation_bytes=192 * 1024**3,
        shm_reservation_bytes=128 * 1024**3,
        safety_reserve_bytes=64 * 1024**3,
        pid=123,
        process_group=123,
    )
    if corruption == "missing_gpu_uuids":
        del manifest["gpu_uuids"]
    elif corruption == "unhashable_gpu":
        manifest["gpu_uuids"] = [{"uuid": "GPU-a"}]
    elif corruption == "missing_host_reservation":
        del manifest["host_memory_reservation_bytes"]
    elif corruption == "missing_shm_reservation":
        del manifest["shm_reservation_bytes"]
    elif corruption == "missing_safety_reservation":
        del manifest["safety_reserve_bytes"]
    elif corruption == "missing_temp_path":
        del manifest["paths"]["temp"]
    elif corruption == "stopped_live_owner":
        manifest["state"] = "stopped"
        monkeypatch.setattr(
            lane_runtime, "_pid_process_identity_matches", lambda value: True
        )
    name = "other.json" if corruption == "filename_mismatch" else "lane-0.json"
    lane_runtime._atomic_json(state_root / name, manifest)
    monkeypatch.setattr(lane_runtime, "_pid_identity_matches", lambda value: True)

    if corruption == "valid":
        assert lane_runtime._active_manifests(state_root) == [manifest]
    else:
        with pytest.raises(lane_runtime.LaneError, match="manifest"):
            lane_runtime._active_manifests(state_root)


@pytest.mark.parametrize("resident,credit", [(20, 20), (20, 0), (100, 100), (100, 0)])
def test_pending_reservations_cannot_spend_reclaimable_file_pss(resident, credit):
    live = 120 + resident
    assert live + 220 <= 512 and 250 + 220 <= 512
    with pytest.raises(lane_runtime.LaneError, match="outstanding"):
        lane_runtime._check_budget("test", 512, live, 220, [(250, credit)])
    if resident == 100:
        # Including 80 file-backed bytes would incorrectly admit this request.
        assert live + (250 - resident - 80) + 220 <= 512


@pytest.mark.parametrize("scope", ["NUMA", "host-memory"])
@pytest.mark.parametrize("resident", [20, 100])
def test_combined_limit_applies_to_both_scopes(monkeypatch, scope, resident):
    from batchgen.hardware import numa

    total = 576 if scope == "host-memory" else 1024
    live = 120 + resident
    monkeypatch.setattr(lane_runtime, "_parse_meminfo", lambda path: {
        "MemTotal": total, "MemFree": total - live - 80, "Cached": 80,
        "Buffers": 0, "Shmem": 0, "SReclaimable": 0,
    })
    monkeypatch.setattr(numa, "numa_node_meminfo", lambda node: SimpleNamespace(
        mem_total_bytes=576, nonreclaimable_bytes=live,
    ))
    candidate = dict(numa_nodes=[0], host_memory_reservation_bytes=220, safety_reserve_bytes=64)
    sibling = dict(candidate, host_memory_reservation_bytes=250, state="admitted")
    with pytest.raises(lane_runtime.LaneError, match=scope):
        lane_runtime._check_memory(candidate, [sibling])
    if scope == "NUMA":
        sibling["numa_nodes"] = [1]
        lane_runtime._check_memory(candidate, [sibling])
    else:
        sibling["numa_nodes"] = [1]
        with pytest.raises(lane_runtime.LaneError, match=scope):
            lane_runtime._check_memory(candidate, [sibling])


def test_split_numa_requires_opt_in(monkeypatch):
    from batchgen.hardware import numa

    args = SimpleNamespace(gpu_uuid=["GPU-a", "GPU-b"], allow_cross_numa=False)
    monkeypatch.setattr(numa, "gpu_numa_nodes", lambda ids: dict(zip(ids, [1, 0])))
    monkeypatch.setattr(numa, "resolve_effective_numa_nodes", lambda: (0, 1))
    monkeypatch.setattr(numa, "node_cpulist", lambda node: (node, node + 2))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0, 3}, raising=False)
    with pytest.raises(lane_runtime.LaneError, match="allow-cross-numa"):
        lane_runtime._placement(args)
    args.allow_cross_numa = True
    assert lane_runtime._placement(args) == ([0, 1], [0, 3])


@pytest.mark.parametrize("kv_dtype", ["bfloat16", "fp8_ds_mla"])
def test_flash_lane_launch_contract(tmp_path, monkeypatch, kv_dtype):
    from batchgen.hardware import numa
    from batchgen.runtime import host_memory_preflight as memory
    from batchgen.worker.engine import composition_root

    from batchgen.models.hy.hy_v4_flash import config

    monkeypatch.setattr(config, "load_serving_config", lambda directory: SimpleNamespace(
        layer_types=["deepseek_sparse_attention", "sliding_attention"] * 21,
    ))
    core = _load_core_lane_lease()
    lane = tmp_path / "lane"
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    flags = [
        "--prefill-moe-mode", "streamed", "--prefill-attention-tp", "1",
        "--decode-attention-tp", "1", "--prefill-moe-ep", "1",
        "--decode-moe-ep", "2", "--kv-dtype", kv_dtype,
    ]
    args = lane_runtime._parser().parse_args([
        "start", "--model", "tencent/Hy4-flash", "--instance-id", "lane",
        "--gpu-uuid", "GPU-a", "--gpu-uuid", "GPU-b",
        "--gpu-uuid", "GPU-c", "--gpu-uuid", "GPU-d",
        "--listen-port", "11000", "--dist-port", "12000",
        "--pynccl-port-base", "21000", "--host-kv-cache-gb", "16",
        "--shm-gb", "128", "--host-memory-gb", "256",
        "--checkpoint", str(checkpoint), "--converted-ckpt-dir", str(lane / "converted"),
        "--worktree", str(_lane_worktree(tmp_path)), "--lane-root", str(lane),
        "--python", sys.executable, *flags,
    ])
    with pytest.raises(lane_runtime.LaneError, match="config.json"):
        lane_runtime._check_offline_checkpoint(checkpoint)
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
        (checkpoint / name).write_text("{}")
    (checkpoint / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"w": "model.safetensors"}, "metadata": {"total_size": 50 * 1024**3},
    }))
    for key in ("STATE_ROOT", "HOST_LOCK_ROOT", "LANE_LOCK_ROOT"):
        monkeypatch.setattr(lane_runtime, key, tmp_path / key)
    monkeypatch.setattr(numa, "gpu_numa_nodes", lambda ids: dict.fromkeys(ids, 0))
    monkeypatch.setattr(numa, "resolve_effective_numa_nodes", lambda: (0,))
    monkeypatch.setattr(numa, "node_cpulist", lambda node: (0,))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: {0}, raising=False)
    monkeypatch.setattr(numa, "bind_process_or_thread_to_numa", lambda nodes: True)
    monkeypatch.setattr(numa, "numa_node_meminfo", lambda node: SimpleNamespace(
        mem_total_bytes=512 * 1024**3, nonreclaimable_bytes=0,
    ))
    monkeypatch.setattr(lane_runtime, "_parse_meminfo", lambda path: {
        "MemTotal": 512 * 1024**3, "MemFree": 512 * 1024**3, "Cached": 0,
        "Buffers": 0, "Shmem": 0, "SReclaimable": 0,
    })
    monkeypatch.setattr(lane_runtime, "_check_gpus_free", lambda ids: None)
    monkeypatch.setattr(lane_runtime, "_require_pidfd_signaling", lambda: None)
    checked = []
    monkeypatch.setattr(lane_runtime, "_check_ports_free", checked.extend)
    monkeypatch.setitem(sys.modules, "batchgen.server.process_utils", composition_root)
    monkeypatch.setitem(sys.modules, "batchgen.server.runtime_lease", core)
    monkeypatch.setattr(memory, "_log_gpu_plan", lambda args: None)

    resolve_aux = composition_root.get_model_aux_host_state
    supervisor_dtypes = []

    def record_aux(model, *, cache_dir, kv_dtype):
        supervisor_dtypes.append(kv_dtype)
        return resolve_aux(model, cache_dir=cache_dir, kv_dtype=kv_dtype)

    monkeypatch.setattr(composition_root, "get_model_aux_host_state", record_aux)

    class LaunchChecked(Exception):
        pass

    def inspect_launch(command, *, env, **kwargs):
        assert supervisor_dtypes == [kv_dtype]
        assert 12001 in checked
        assert "--enable-cuda-graph" not in command and "--disable-cuda-graphs" not in command
        assert "--disable-cuda-graphs" in lane_runtime._server_command(
            argparse.Namespace(**{**vars(args), "disable_cuda_graphs": True}),
            {"paths": lane_runtime._canonical_paths(lane, lane / "converted")}, 17,
        )
        for name, value in zip(flags[::2], flags[1::2]):
            assert command[command.index(name) + 1] == value
        assert command[command.index("--log-dir") + 1] == str(lane / "logs")
        for key in ("FLASHINFER_WORKSPACE_DIR", "DG_JIT_CACHE_DIR", "XDG_CACHE_HOME"):
            assert Path(env[key]).parent == lane
        assert env["HF_HUB_OFFLINE"] == "1"
        monkeypatch.setattr(os, "environ", env)
        fd = int(command[command.index("--lane-lease-manifest-fd") + 1])
        manifest = core.read_lane_manifest(fd)
        assert manifest["dist_init_ports"] == [12000, 12001]
        assert "port:12001" in manifest["resources"]
        other = _candidate("other", gpu_uuids=["GPU-z"], listen_port=12001)
        with pytest.raises(lane_runtime.LaneError, match="TCP port"):
            lane_runtime._check_no_overlap(other, [manifest])
        server = SimpleNamespace(
            runtime_mode="shared", lane_lease_manifest_fd=fd, model=args.model,
            cache_dir=checkpoint, world_size=4, host_kv_cache_size=16, kv_dtype=kv_dtype,
            instance_id="lane", listen_port=11000, dist_init_addr="localhost:12000",
            pynccl_port_base=21000, pynccl_port_span=8, decode_moe_ep=2,
            storage_path=lane / "storage", log_dir=lane / "logs",
            converted_ckpt_dir=lane / "converted",
        )
        assert memory.run_host_memory_preflight(server).aux_host_state_bytes > 0
        lease = core.LaneLease.acquire(server, lock_root=lane_runtime.LANE_LOCK_ROOT)
        assert lease.numa_nodes == (0,)
        # The fake child shares the parent FD table. start_lane closes it.
        raise LaunchChecked

    monkeypatch.setattr(subprocess, "Popen", inspect_launch)
    with pytest.raises(LaunchChecked):
        lane_runtime.start_lane(args)


def test_memfd_resident_lower_bound_enables_dual_numa_coexistence_without_overcredit(
    tmp_path, monkeypatch
):
    from batchgen.hardware import numa

    gib = 1024**3
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "9370"
    pid_dir.mkdir(parents=True)
    # 520 GiB resident across two /memfd: inodes on N1, plus a duplicate VMA
    # for the same inode (must not double-count) and a disk-backed file mapping
    # (must receive zero credit).
    pages_260g = (260 * gib) // 4096
    (pid_dir / "maps").write_text(
        "7ea664800000-7ee8c9e00000 rw-s 00000000 00:01 266870 /memfd:batchgen_weights (deleted)\n"
        "7ee93ea00000-7f293ee8d000 rw-s 00000000 00:01 133827 /memfd:batchgen_kv (deleted)\n"
        "7f3000000000-7f3100000000 rw-s 00000000 00:01 133827 /memfd:batchgen_kv (deleted)\n"
        "7f4000000000-7f5000000000 r--p 00000000 08:01 999999 /data/model.safetensors\n"
    )
    (pid_dir / "numa_maps").write_text(
        f"7ea664800000 bind:1 file=/memfd:batchgen_weights\\040(deleted) dirty={pages_260g} N1={pages_260g} kernelpagesize_kB=4\n"
        f"7ee93ea00000 bind:1 file=/memfd:batchgen_kv\\040(deleted) dirty={pages_260g} N1={pages_260g} kernelpagesize_kB=4\n"
        f"7f3000000000 bind:1 file=/memfd:batchgen_kv\\040(deleted) dirty={pages_260g} N1={pages_260g} kernelpagesize_kB=4\n"
        f"7f4000000000 default file=/data/model.safetensors N1={pages_260g} kernelpagesize_kB=4\n"
    )
    monkeypatch.setattr(lane_runtime, "_pid_process_identity_matches", lambda m: True)

    sibling = _candidate(
        "lane-numa1",
        numa_nodes=[1],
        host_memory_reservation_bytes=950 * gib,
        safety_reserve_bytes=64 * gib,
    )
    sibling.update({"state": "admitted", "pid": 9370})

    # Host-wide lower bound counts exactly 520 GiB (deduped inode, excludes file mapping).
    assert lane_runtime._memfd_resident_lower_bound(
        sibling, None, set(), proc_root=proc_root
    ) == 520 * gib
    # Per-node filter for NUMA 0 gets zero credit from N1 pages.
    assert lane_runtime._memfd_resident_lower_bound(
        sibling, {0}, set(), proc_root=proc_root
    ) == 0
    # Starting (not yet admitted) lane gets zero credit.
    starting = {**sibling, "state": "starting"}
    assert lane_runtime._memfd_resident_lower_bound(
        starting, None, set(), proc_root=proc_root
    ) == 0

    # Dual-NUMA 2265 GiB host with live_host = 636 GiB admits second 950 GiB lane on N0.
    meminfo_path = tmp_path / "meminfo"
    meminfo_path.write_text(
        f"MemTotal: {2265 * 1024 * 1024} kB\n"
        f"MemFree: {(2265 - 636) * 1024 * 1024} kB\n"
        "Buffers: 0 kB\nCached: 0 kB\nShmem: 0 kB\nSReclaimable: 0 kB\n"
    )
    monkeypatch.setattr(
        numa, "numa_node_meminfo",
        lambda node: SimpleNamespace(
            mem_total_bytes=1132 * gib,
            nonreclaimable_bytes=(20 if node == 0 else 616) * gib,
        ),
    )
    cand = _candidate(
        "lane-numa0",
        numa_nodes=[0],
        host_memory_reservation_bytes=950 * gib,
        safety_reserve_bytes=64 * gib,
    )
    lane_runtime._check_memory(
        cand, [sibling], meminfo_path=meminfo_path, proc_root=proc_root
    )

    # Round-2 counterexample with only file-backed pages (zero memfd credit) STILL refuses.
    file_only_dir = proc_root / "9999"
    file_only_dir.mkdir(parents=True)
    (file_only_dir / "maps").write_text(
        "7f4000000000-7f5000000000 r--p 00000000 08:01 888888 /data/weights.bin\n"
    )
    (file_only_dir / "numa_maps").write_text(
        f"7f4000000000 default file=/data/weights.bin N0={(80 * gib) // 4096} kernelpagesize_kB=4\n"
    )
    r2_sibling = _candidate(
        "lane-a", numa_nodes=[0], host_memory_reservation_bytes=250 * gib,
        safety_reserve_bytes=64 * gib,
    )
    r2_sibling.update({"state": "admitted", "pid": 9999})
    r2_cand = _candidate(
        "lane-b", numa_nodes=[0], host_memory_reservation_bytes=220 * gib,
        safety_reserve_bytes=64 * gib,
    )
    r2_meminfo = tmp_path / "meminfo_r2"
    r2_meminfo.write_text(
        f"MemTotal: {(512 + 64) * 1024 * 1024} kB\n"
        f"MemFree: {(512 + 64 - 220) * 1024 * 1024} kB\n"
        "Buffers: 0 kB\nCached: 0 kB\nShmem: 0 kB\nSReclaimable: 0 kB\n"
    )
    with pytest.raises(lane_runtime.LaneError, match="live use plus outstanding"):
        lane_runtime._check_memory(
            r2_cand, [r2_sibling], meminfo_path=r2_meminfo, proc_root=proc_root
        )


def test_check_ports_free_refuses_active_listener_and_allows_reuseaddr():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("localhost", 0))
        listener.listen(1)
        busy_port = listener.getsockname()[1]
        # Connect + close a client so closing listener leaves a TIME_WAIT socket.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as client:
            client.connect(("localhost", busy_port))
            peer, _ = listener.accept()
            peer.close()
        with pytest.raises(lane_runtime.LaneError, match=f"TCP port {busy_port}"):
            lane_runtime._check_ports_free([busy_port])
    # Once the active listener closes, rolling restart must not fail on TIME_WAIT.
    lane_runtime._check_ports_free([busy_port])
