"""Unit tests for HTTP server RLIMIT_NOFILE and uvicorn listen backlog sizing."""

from __future__ import annotations

import asyncio
import importlib
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
HTTP_SERVER = ROOT / "batchgen" / "server" / "http_server.py"


def _load_http_server_module(monkeypatch):
    from fastapi.dependencies import utils

    monkeypatch.setattr(utils, "ensure_multipart_is_installed", lambda: None)
    package = ModuleType("batchgen.server")
    package.__path__ = [str(HTTP_SERVER.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("http_server", "health", "io_struct", "restart_coordinator"):
        dotted = f"batchgen.server.{name}"
        monkeypatch.setitem(sys.modules, dotted, None)
        del sys.modules[dotted]

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub(
        "batchgen.config.model_registry",
        CONFIG_REGISTRY={"test": object()},
        DEBUG_KEY_REGISTRY=SimpleNamespace(empty=None),
        detect_model_type_from_identifier=lambda _: "test",
    )
    stub("batchgen.server.batch_scheduler", BatchScheduler=Mock, parse_batch_file=Mock())
    stub(
        "batchgen.server.worker_manager",
        WorkerManager=Mock,
        WorkerExitState=lambda: Mock(is_failed=lambda: False),
    )
    stub(
        "batchgen.server.server_args",
        ServerArgs=SimpleNamespace,
        validate_shared_runtime_capability=lambda _: None,
    )
    stub("batchgen.server.storage", StorageManager=Mock)
    stub("batchgen.server.turn_api", register_turn_routes=lambda _: None)
    return importlib.import_module("batchgen.server.http_server")


@pytest.fixture
def http_server(monkeypatch):
    policy = asyncio.get_event_loop_policy()
    try:
        yield _load_http_server_module(monkeypatch)
    finally:
        asyncio.set_event_loop_policy(policy)


class _FakeResource:
    RLIMIT_NOFILE = 7
    RLIM_INFINITY = -1

    def __init__(self, soft: int, hard: int, *, fail_set: Exception | None = None):
        self.soft = soft
        self.hard = hard
        self.fail_set = fail_set
        self.set_calls: list[tuple[int, tuple[int, int]]] = []

    def getrlimit(self, which: int) -> tuple[int, int]:
        assert which == self.RLIMIT_NOFILE
        return (self.soft, self.hard)

    def setrlimit(self, which: int, limits: tuple[int, int]) -> None:
        assert which == self.RLIMIT_NOFILE
        self.set_calls.append((which, limits))
        if self.fail_set is not None:
            raise self.fail_set
        self.soft, self.hard = limits


def test_raise_nofile_limit_raises_container_default_to_target(http_server, caplog) -> None:
    fake = _FakeResource(soft=1024, hard=1_000_000)
    with caplog.at_level(logging.INFO, logger=http_server.logger.name):
        soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)

    assert (soft, hard) == (65536, 1_000_000)
    assert fake.set_calls == [(fake.RLIMIT_NOFILE, (65536, 1_000_000))]
    assert "Raised RLIMIT_NOFILE soft limit from 1024 to 65536" in caplog.text
    assert not any(r.levelno >= logging.WARNING for r in caplog.records)


def test_raise_nofile_limit_handles_unlimited_hard_limit(http_server) -> None:
    fake = _FakeResource(soft=1024, hard=_FakeResource.RLIM_INFINITY)
    soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)

    assert (soft, hard) == (65536, _FakeResource.RLIM_INFINITY)
    assert fake.set_calls == [(fake.RLIMIT_NOFILE, (65536, _FakeResource.RLIM_INFINITY))]


def test_raise_nofile_limit_clamps_to_lower_hard_limit_and_warns(http_server, caplog) -> None:
    fake = _FakeResource(soft=1024, hard=4096)
    with caplog.at_level(logging.INFO, logger=http_server.logger.name):
        soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)

    assert (soft, hard) == (4096, 4096)
    assert fake.set_calls == [(fake.RLIMIT_NOFILE, (4096, 4096))]
    assert any(
        r.levelno == logging.WARNING and "below target 65536" in r.message
        for r in caplog.records
    )


def test_raise_nofile_limit_warns_when_hard_equals_low_soft(http_server, caplog) -> None:
    fake = _FakeResource(soft=1024, hard=1024)
    with caplog.at_level(logging.WARNING, logger=http_server.logger.name):
        soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)

    assert (soft, hard) == (1024, 1024)
    assert fake.set_calls == []
    assert any("prevents raising soft limit" in r.message for r in caplog.records)


def test_raise_nofile_limit_never_lowers_existing_high_soft_limit(http_server) -> None:
    for initial_soft in (65536, 131072, _FakeResource.RLIM_INFINITY):
        fake = _FakeResource(soft=initial_soft, hard=1_000_000)
        soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)
        assert (soft, hard) == (initial_soft, 1_000_000)
        assert fake.set_calls == []


def test_raise_nofile_limit_warns_and_keeps_limit_on_oserror(http_server, caplog) -> None:
    fake = _FakeResource(soft=1024, hard=1_000_000, fail_set=PermissionError("EPERM"))
    with caplog.at_level(logging.WARNING, logger=http_server.logger.name):
        soft, hard = http_server._raise_nofile_limit(65536, resource_mod=fake)

    assert (soft, hard) == (1024, 1_000_000)
    assert any("Failed to raise RLIMIT_NOFILE" in r.message for r in caplog.records)


def test_resolve_uvicorn_backlog_respects_somaxconn(http_server, tmp_path: Path, caplog) -> None:
    somax = tmp_path / "somaxconn"

    somax.write_text("8192\n", encoding="utf-8")
    assert http_server._resolve_uvicorn_backlog(8192, somaxconn_path=str(somax)) == 8192

    somax.write_text("16384\n", encoding="utf-8")
    assert http_server._resolve_uvicorn_backlog(8192, somaxconn_path=str(somax)) == 8192

    somax.write_text("4096\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger=http_server.logger.name):
        assert http_server._resolve_uvicorn_backlog(8192, somaxconn_path=str(somax)) == 4096
    assert any("clamping uvicorn backlog to 4096" in r.message for r in caplog.records)


def test_resolve_uvicorn_backlog_defaults_when_proc_absent(http_server, tmp_path: Path) -> None:
    missing = tmp_path / "missing_somaxconn"
    assert http_server._resolve_uvicorn_backlog(8192, somaxconn_path=str(missing)) == 8192


def test_launch_server_raises_nofile_and_sets_uvicorn_backlog(http_server, monkeypatch) -> None:
    order: list[str] = []
    captured_config: dict[str, object] = {}

    class _FakeConfig:
        def __init__(self, app, **kwargs):
            order.append("config")
            captured_config.update(kwargs)

    class _FakeServer:
        def __init__(self, config):
            self.started = True

        def handle_exit(self, sig, frame):
            return None

        def run(self):
            order.append("run")

    def _fake_raise_nofile():
        order.append("nofile")
        return (65536, 1_000_000)

    def _fake_backlog():
        order.append("backlog")
        return 8192

    fake_app = SimpleNamespace(state=SimpleNamespace())
    monkeypatch.setattr(http_server, "create_app", lambda *args, **kwargs: fake_app)
    monkeypatch.setattr(http_server, "_raise_nofile_limit", _fake_raise_nofile)
    monkeypatch.setattr(http_server, "_resolve_uvicorn_backlog", _fake_backlog)
    monkeypatch.setattr(http_server.uvicorn, "Config", _FakeConfig)
    monkeypatch.setattr(http_server.uvicorn, "Server", _FakeServer)
    monkeypatch.setattr(http_server, "install_bounded_exit_finalizer", MagicMock())

    args = SimpleNamespace(
        listen_ip="0.0.0.0",
        listen_port=10910,
        startup_timeout=None,
    )
    http_server.launch_server(args)

    assert order == ["nofile", "backlog", "config", "run"]
    assert captured_config["backlog"] == 8192
    assert captured_config["host"] == "0.0.0.0"
    assert captured_config["port"] == 10910
