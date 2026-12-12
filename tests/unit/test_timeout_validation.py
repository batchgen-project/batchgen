"""Reject invalid budgets before waiting, loading models or starting threads."""
import importlib.util
import logging
import threading
import time
from concurrent.futures import Future
from io import StringIO
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from batchgen.worker import decode_engine
from tests.test_server_args import server_args_module as args_module

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT_FIELDS = (
    "decode_step_timeout", "watchdog_timeout", "watchdog_heartbeat_interval",
    "watchdog_test_stuck_time", "startup_timeout", "startup_phase_timeout_scale",
)
INVALID = [float("nan"), float("inf"), float("-inf"), True, False, "10"]

spec = importlib.util.spec_from_file_location("timeout_watchdog", ROOT / "batchgen/contracts/watchdog.py")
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


def deadline_method(monkeypatch, clock):
    monkeypatch.setattr(decode_engine, "time", NS(monotonic=clock))
    return decode_engine.make_step_wait_deadline


@pytest.mark.parametrize("value", [*INVALID, 0, -1])
def test_worker_deadline_rejects_invalid_budget_immediately(monkeypatch, value):
    clock = Mock(side_effect=AssertionError("clock read before validation"))
    with pytest.raises(ValueError, match="decode_step_timeout"):
        deadline_method(monkeypatch, clock)(NS(step_timeout=value, rank_ctx=NS(rank=3)), 7)
    clock.assert_not_called()


def test_deadline_is_monotonic_and_freezes_rank_step_and_budget(monkeypatch):
    clock = Mock(side_effect=[100, 110, 111])
    worker = NS(step_timeout=10, rank_ctx=NS(rank=3))
    check = deadline_method(monkeypatch, clock)(worker, 7)
    worker.rank_ctx.rank, worker.step_timeout = 9, 99
    check("first phase")  # Equality is allowed; the budget uses >, not >=.
    with pytest.raises(TimeoutError) as error:
        check("second phase")
    assert str(error.value) == (
        "Rank 3: second phase timed out after 11.0s at decode step 7 "
        "(decode_step_timeout=10s)"
    )


@pytest.mark.parametrize("timeout", [None, 20])
def test_deadline_and_shutdown_survive_locked_logging_handler(monkeypatch, timeout):
    from batchgen.worker.completion_delivery import CompletionDeliveryChannel

    logger = logging.getLogger()
    handler = logging.StreamHandler(StringIO())
    locked = threading.Event()
    release = threading.Event()
    warning_attempted = threading.Event()
    finished = Future()
    real_thread = threading.Thread
    warning_threads = []

    def record_warning(record):
        warning_attempted.set()
        return True

    handler.addFilter(record_warning)

    def hold_handler_lock():
        handler.acquire()
        try:
            locked.set()
            release.wait()
        finally:
            handler.release()

    def warning_thread(*args, **kwargs):
        thread = real_thread(*args, **kwargs)
        warning_threads.append(thread)
        return thread

    monkeypatch.setattr(threading, "Thread", warning_thread)
    clock = Mock(return_value=100)
    check = deadline_method(monkeypatch, clock)(NS(step_timeout=timeout, rank_ctx=NS(rank=3)), 7)

    def poll_while_locked():
        try:
            clock.return_value = 106
            started = time.perf_counter()
            check("warning tick")
            assert time.perf_counter() - started < 0.3
            assert warning_attempted.wait(timeout=0.3)
            clock.return_value = 112
            check("next warning tick")
            assert len(warning_threads) == 1
            assert warning_threads[0].daemon and warning_threads[0].is_alive()

            # Exercise a real serving poll loop while its logging sink is wedged.
            channel = CompletionDeliveryChannel(rank=3, world_size=1, response_queue=None)
            channel._pending = Future()
            shutdown_probe = Mock(side_effect=[False, True])
            clock.return_value = 118
            assert channel.drain(deadline_check=check, shutdown_probe=shutdown_probe) is False
            assert shutdown_probe.call_count == 2
            assert len(warning_threads) == 1

            clock.return_value = 121
            if timeout is not None:
                with pytest.raises(TimeoutError, match="decode_step_timeout=20s"):
                    check("expired")
            else:
                check("timeout disabled")
            assert not release.is_set() and holder.is_alive()
        except BaseException as exc:
            finished.set_exception(exc)
        else:
            finished.set_result(None)

    holder = real_thread(target=hold_handler_lock, daemon=True)
    poller = real_thread(target=poll_while_locked, daemon=True)
    logger.addHandler(handler)
    try:
        holder.start()
        assert locked.wait(timeout=1)
        poller.start()
        # Bound the regression test itself if check() still blocks on logging.
        finished.result(timeout=1)
    finally:
        release.set()
        holder.join(timeout=1)
        if poller.ident is not None:
            poller.join(timeout=1)
        for thread in warning_threads:
            thread.join(timeout=1)
        logger.removeHandler(handler)
        handler.close()
    assert not holder.is_alive() and not poller.is_alive()
    assert all(not thread.is_alive() for thread in warning_threads)


@pytest.mark.parametrize("error", [RuntimeError, SystemExit, KeyboardInterrupt])
def test_stall_warning_errors_do_not_escape_or_disable_deadline(monkeypatch, error):
    warning = Mock(side_effect=error("logging failed"))
    monkeypatch.setattr(logging, "warning", warning)
    clock = Mock(side_effect=[100, 106, 111])
    check = deadline_method(monkeypatch, clock)(NS(step_timeout=10, rank_ctx=NS(rank=3)), 7)
    check("warning tick")
    warning.assert_called_once_with(
        "Rank %s: waiting %.1fs for %s at decode step %s", 3, 6, "warning tick", 7,
    )
    with pytest.raises(TimeoutError, match="decode_step_timeout=10s"):
        check("expired")
    assert warning.call_count == 1


def test_stall_warning_thread_start_failure_does_not_disable_deadline(monkeypatch):
    start = Mock(side_effect=RuntimeError("can't start new thread"))
    join = Mock()
    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Thread, "join", join)
    clock = Mock(side_effect=[100, 106, 112, 113, 121])
    check = deadline_method(monkeypatch, clock)(NS(step_timeout=20, rank_ctx=NS(rank=3)), 7)

    check("warning tick")
    start.assert_called_once_with()
    check("next warning tick")
    assert start.call_count == 2
    check("still polling")
    assert start.call_count == 2
    with pytest.raises(TimeoutError, match="decode_step_timeout=20s"):
        check("expired")
    assert start.call_count == 2
    join.assert_not_called()
    assert clock.call_count == 5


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
