"""Reject invalid budgets before waiting, loading models or starting threads."""
import importlib.util
import logging
import math
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from tests.test_server_args import server_args_module as args_module
from tests.worker_method_source import load_worker_methods

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_FIELDS = (
    "decode_step_timeout", "watchdog_timeout", "watchdog_heartbeat_interval",
    "watchdog_test_stuck_time", "startup_timeout", "startup_phase_timeout_scale",
)
INVALID = [float("nan"), float("inf"), float("-inf"), True, False, "10"]

spec = importlib.util.spec_from_file_location("timeout_watchdog", ROOT / "batchgen/server/watchdog.py")
watchdog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watchdog)


@pytest.mark.parametrize("field", TIMEOUT_FIELDS)
@pytest.mark.parametrize("value", INVALID)
def test_direct_server_args_reject_invalid_timeout(field, value):
    with pytest.raises(ValueError, match=field):
        args_module.ServerArgs(model="gpt-oss-120b", **{field: value})


@pytest.mark.parametrize("field", (*TIMEOUT_FIELDS, "host_kv_watermark", "gpu_memory_frac"))
@pytest.mark.parametrize("value", INVALID)
def test_validation_rejects_mutated_numeric_fields(monkeypatch, field, value):
    monkeypatch.setattr(args_module, "_ensure_local_port_free", lambda *a: None)
    args = args_module.ServerArgs(model="gpt-oss-120b", watchdog_timeout=30, host_kv_cache_size=1)
    setattr(args, field, value)
    with pytest.raises(ValueError, match=field):
        args_module.validate_server_args(args)


@pytest.mark.parametrize("field", TIMEOUT_FIELDS)
@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_cli_rejects_nonfinite_timeouts(field, value):
    with pytest.raises(ValueError, match=field):
        args_module.prepare_server_args([
            "--model=gpt-oss-120b", f"--{field.replace('_', '-')}={value}",
        ])


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_no_watchdog_does_not_hide_invalid_cli_timeout(value):
    with pytest.raises(ValueError, match="watchdog_timeout"):
        args_module.prepare_server_args([
            "--model=gpt-oss-120b", "--no-watchdog", f"--watchdog-timeout={value}",
        ])


@pytest.mark.parametrize("field", TIMEOUT_FIELDS)
@pytest.mark.parametrize("value", [0, -1])
def test_timeout_sign_contract(field, value):
    if value == 0 and field in ("watchdog_timeout", "watchdog_test_stuck_time"):
        assert getattr(args_module.ServerArgs(model="gpt-oss-120b", **{field: value}), field) == 0
    else:
        with pytest.raises(ValueError, match=field):
            args_module.ServerArgs(model="gpt-oss-120b", **{field: value})


def deadline_method(clock):
    return load_worker_methods(["_make_step_wait_deadline"], {
        "math": math, "time": NS(monotonic=clock), "logging": logging,
    })["_make_step_wait_deadline"]


@pytest.mark.parametrize("value", [*INVALID, 0, -1])
def test_worker_deadline_rejects_invalid_budget_immediately(value):
    clock = Mock(side_effect=AssertionError("clock read before validation"))
    with pytest.raises(ValueError, match="decode_step_timeout"):
        deadline_method(clock)(NS(_step_wait_timeout=value, rank=3), 7)
    clock.assert_not_called()


def test_deadline_is_monotonic_and_freezes_rank_step_and_budget():
    clock = Mock(side_effect=[100, 110, 111])
    worker = NS(_step_wait_timeout=10, rank=3)
    check = deadline_method(clock)(worker, 7)
    worker.rank, worker._step_wait_timeout = 9, 99
    check("first phase")  # Equality is allowed; the budget uses >, not >=.
    with pytest.raises(TimeoutError) as error:
        check("second phase")
    assert str(error.value) == (
        "Rank 3: second phase timed out after 11.0s at decode step 7 "
        "(decode_step_timeout=10s)"
    )


@pytest.mark.parametrize("factory", ["raw", "create", "real"])
@pytest.mark.parametrize("value", [*INVALID, 0, -1])
def test_watchdog_rejects_bad_timeout_before_thread_creation(monkeypatch, factory, value):
    thread = Mock(side_effect=AssertionError("thread creation before validation"))
    monkeypatch.setattr(watchdog.threading, "Thread", thread)
    with pytest.raises(ValueError, match="watchdog_timeout"):
        if factory == "raw":
            watchdog.WatchdogRaw("test", lambda: 0, lambda: True, value)
        elif factory == "create":
            watchdog.Watchdog.create("test", value)
        else:
            watchdog._WatchdogReal("test", value)
    thread.assert_not_called()


@pytest.mark.parametrize("factory", ["create", "real"])
@pytest.mark.parametrize("value", [*INVALID, -1])
def test_watchdog_rejects_bad_test_sleep_before_thread_creation(monkeypatch, factory, value):
    thread = Mock(side_effect=AssertionError("thread creation before validation"))
    monkeypatch.setattr(watchdog.threading, "Thread", thread)
    create = watchdog.Watchdog.create if factory == "create" else watchdog._WatchdogReal
    with pytest.raises(ValueError, match="test_stuck_time"):
        create("test", 10, test_stuck_time=value)
    thread.assert_not_called()


def test_valid_timeout_and_disabled_watchdog(monkeypatch):
    thread = Mock()
    monkeypatch.setattr(watchdog.threading, "Thread", thread)
    watchdog.WatchdogRaw("test", lambda: 0, lambda: True, 1.5)
    thread.return_value.start.assert_called_once_with()
    assert not watchdog.Watchdog.create("off", None).is_active
    assert args_module.ServerArgs(model="gpt-oss-120b").decode_step_timeout is None


@pytest.mark.parametrize("field,value,valid", [
    ("host_kv_watermark", 0, True), ("host_kv_watermark", 100, True),
    ("host_kv_watermark", -1, False), ("host_kv_watermark", 101, False),
    ("gpu_memory_frac", 0, False), ("gpu_memory_frac", -0.1, False),
    ("gpu_memory_frac", 1.01, False), ("gpu_memory_frac", 1, True),
])
def test_numeric_capacity_bounds(monkeypatch, field, value, valid):
    monkeypatch.setattr(args_module, "_ensure_local_port_free", lambda *a: None)
    args = args_module.ServerArgs(model="gpt-oss-120b", host_kv_cache_size=1, **{field: value})
    if valid:
        args_module.validate_server_args(args)
    else:
        with pytest.raises(ValueError, match=field):
            args_module.validate_server_args(args)
