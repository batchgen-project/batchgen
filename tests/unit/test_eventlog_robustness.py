"""Robustness cases for batchgen.eventlog: payload snapshots, strict JSON,
console quoting, failure rollback, fork detach, and concurrent producers.
"""

from __future__ import annotations

import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eventlog_testutil as tu  # noqa: E402

ev = tu.import_eventlog()


@pytest.fixture(autouse=True)
def _isolated():
    with tu.isolated_logging(ev):
        yield


def _configure(tmp_path: Path, **kwargs) -> None:
    kwargs.setdefault("console", False)
    ev.configure("server", node=0, run_id=tu.RUN_ID,
                 run_started_at=tu.RUN_STARTED_AT, log_dir=tmp_path,
                 **kwargs)


def _records() -> list[dict]:
    assert ev.flush()
    return tu.read_jsonl(ev.jsonl_path())


def test_payload_is_snapshotted_on_the_caller_thread(tmp_path):
    _configure(tmp_path)
    logger = ev.get_logger("batchgen.t")
    stats = {"done": 1}
    seen = [1]
    ev.log_event(logger, "batch.progress", stats=stats, seen=seen)
    stats["done"] = 2
    seen.append(2)
    (rec,) = _records()
    assert rec["data"] == {"stats": {"done": 1}, "seen": [1]}


def test_nested_nan_and_large_repr_stay_strict_json(tmp_path):
    _configure(tmp_path)
    logger = ev.get_logger("batchgen.t")

    class Big:
        def __repr__(self) -> str:
            return "x" * 5000

    ev.log_event(logger, "probe.values",
                 nested={"a": {"b": math.nan}, "ok": 1}, big=Big())
    (rec,) = _records()
    assert rec["data"]["nested"] == {"a": {"b": "nan"}, "ok": 1}
    assert rec["data"]["big"].endswith("...<truncated>")
    assert len(rec["data"]["big"]) < 1100


def test_lone_surrogate_does_not_lose_the_record(tmp_path):
    _configure(tmp_path)
    ev.get_logger("batchgen.t").info("bad \udcff text")
    (rec,) = _records()
    assert rec["msg"].startswith("bad ")


@pytest.mark.parametrize(
    "value, rendered",
    [
        ("", '""'),
        ("a\tb", '"a\\tb"'),
        ("a\nb", '"a\\nb"'),
        ("k=v", '"k=v"'),
        ('say "hi"', '"say \\"hi\\""'),
        ("plain", "plain"),
    ],
)
def test_default_event_body_quotes_ambiguous_strings(value, rendered):
    assert ev.console._default_body("probe.values", {"v": value}) == (
        f"probe.values v={rendered}"
    )


def test_renderer_returning_none_falls_back_to_default(tmp_path):
    ev.register_console_renderer("probe.values", lambda data: None)
    _configure(tmp_path)
    ev.log_event(ev.get_logger("batchgen.t"), "probe.values", n=3)
    (rec,) = _records()
    assert rec["msg"] == "probe.values n=3"


def test_configure_rolls_back_when_bind_fails(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("")
    with pytest.raises(OSError):
        _configure(blocker)
    assert ev.jsonl_path() is None
    assert not any(
        isinstance(h, ev.handlers.EventQueueHandler)
        for h in logging.getLogger().handlers
    )


def test_listener_survives_a_failing_sink(tmp_path, capsys):
    class Boom(logging.Handler):
        def emit(self, record):
            raise RuntimeError("sink failure")

        def handle(self, record):
            raise RuntimeError("sink failure")

    _configure(tmp_path)
    listener = ev._state.listener
    listener.handlers = (Boom(),) + tuple(listener.handlers)
    logger = ev.get_logger("batchgen.t")
    logger.info("first")
    assert ev.flush()
    assert listener.alive
    assert "listener error" in capsys.readouterr().err


def test_shutdown_reports_a_listener_that_does_not_stop(tmp_path, capsys,
                                                         monkeypatch):
    _configure(tmp_path)
    listener = ev._state.listener
    monkeypatch.setattr(listener, "stop", lambda timeout_s=0: False)
    ev.shutdown()
    assert "did not stop" in capsys.readouterr().err


def test_shutdown_returns_false_when_listener_blocks_on_real_full_stderr(tmp_path):
    script = r'''
import logging
import os
import sys
import time

sys.path.insert(0, sys.argv[1])
import eventlog_testutil as tu
ev = tu.import_eventlog()
ev.configure("server", node=0, run_id=tu.RUN_ID, run_started_at=tu.RUN_STARTED_AT,
             log_dir=sys.argv[2])
assert ev.flush(1)
os.set_blocking(2, False)
try:
    for chunk in (b"x" * 4096, b"x"):
        while True:
            try:
                os.write(2, chunk)
            except BlockingIOError:
                break
finally:
    os.set_blocking(2, True)
listener = ev._state.listener
lock = ev._state.console_handler.lock
logging.info("block the listener on stderr")
deadline = time.monotonic() + 1
while lock.acquire(blocking=False):
    lock.release()
    assert time.monotonic() < deadline
    time.sleep(0.001)
started = time.monotonic()
assert ev.shutdown(timeout_s=0.05) is False
assert time.monotonic() - started < 1
assert listener.alive
# This unit test covers shutdown()'s return; real server subprocess tests
# separately cover its policy for CPython's subsequent stdio flush.
os._exit(0)
'''
    proc = subprocess.Popen(
        [sys.executable, "-c", script, str(tu.TESTS_DIR), str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        # Do not drain stderr until the child has exited.
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


def test_shutdown_bounds_console_close_after_listener_stops(tmp_path, monkeypatch):
    _configure(tmp_path, console=True)
    state = ev._state
    assert state.listener.stop()
    release = threading.Event()
    monkeypatch.setattr(state.console_handler, "flush", release.wait)
    try:
        started = time.monotonic()
        assert ev.shutdown(timeout_s=0.05) is False
        assert time.monotonic() - started < 1
        assert state.jsonl_handler._stream is None
        assert state.handler._closed
    finally:
        release.set()


def test_shutdown_returns_true_for_stopped_and_unconfigured_logs(tmp_path):
    _configure(tmp_path, console=True)
    assert ev.shutdown(timeout_s=0.05) is True
    assert ev.shutdown(timeout_s=0.05) is True


def test_shutdown_deadline_includes_state_lock_and_preserves_state(tmp_path):
    _configure(tmp_path)
    state = ev._state
    held, release = threading.Event(), threading.Event()

    def hold():
        with ev._LOCK:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    try:
        assert held.wait(timeout=1)
        started = time.monotonic()
        assert ev.shutdown(timeout_s=0.05) is False
        assert time.monotonic() - started < 0.3
        assert ev._state is state
        assert state.handler in logging.getLogger().handlers
    finally:
        release.set()
        holder.join(timeout=1)
    assert not holder.is_alive()
    assert ev.shutdown() is True


def test_shutdown_bounds_real_logging_lock_without_holding_state_lock(tmp_path):
    _configure(tmp_path)
    state = ev._state
    # Keep this test focused on detachment, even after its deadline expires.
    assert state.listener.stop()
    held, release = threading.Event(), threading.Event()

    def hold():
        with logging._lock:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    workers = []
    try:
        assert held.wait(timeout=1)
        started = time.monotonic()
        assert ev.shutdown(timeout_s=0.05) is False
        assert time.monotonic() - started < 0.3
        assert ev._LOCK.acquire(blocking=False)
        ev._LOCK.release()
        assert ev._state is None
        workers = [thread for thread in threading.enumerate()
                   if thread.name.startswith("eventlog-")]
        detach = [thread for thread in workers
                  if thread.name == "eventlog-detach-logging"]
        assert len(detach) == 1
        assert detach[0].is_alive()
    finally:
        release.set()
        holder.join(timeout=1)
        for thread in workers:
            thread.join(timeout=1)
            assert not thread.is_alive()
    assert not holder.is_alive()
    assert state.handler not in logging.getLogger().handlers
    assert state.handler._closed


def test_shutdown_deadline_includes_jsonl_stream_flush(tmp_path, monkeypatch):
    _configure(tmp_path)
    state = ev._state
    assert ev.flush()
    assert state.listener.stop()
    entered, release, closed = (threading.Event() for _ in range(3))
    stream = state.jsonl_handler._stream
    original_close = stream.close

    def flush():
        entered.set()
        release.wait()

    def close():
        original_close()
        closed.set()

    monkeypatch.setattr(stream, "flush", flush)
    monkeypatch.setattr(stream, "close", close)
    try:
        started = time.monotonic()
        assert ev.shutdown(timeout_s=0.05) is False
        assert time.monotonic() - started < 0.3
        assert entered.is_set()
        # A blocked sink must no longer own the state lock.
        assert ev._LOCK.acquire(blocking=False)
        ev._LOCK.release()
    finally:
        release.set()
        assert closed.wait(timeout=1)


def test_internal_error_threads_are_capped_and_recover(monkeypatch):
    release = threading.Event()
    entered = []

    class BlockedStderr:
        def write(self, message):
            entered.append(threading.current_thread())
            release.wait()

    monkeypatch.setattr(ev.handlers.sys, "stderr", BlockedStderr())
    try:
        for _ in range(4):
            ev.handlers._report_internal_error(RuntimeError("sink"), timeout_s=0.01)
        assert len(entered) == 2
        assert all(t.daemon and t.is_alive() for t in entered)
    finally:
        release.set()
        for thread in entered:
            thread.join(timeout=1)
            assert not thread.is_alive()

    ev.handlers._report_internal_error(RuntimeError("recovered"), timeout_s=0.1)
    assert len(entered) == 3


def test_internal_error_skips_busy_registry_and_catches_baseexception(monkeypatch):
    class BrokenStderr:
        def write(self, message):
            raise SystemExit("broken stderr")

    monkeypatch.setattr(ev.handlers.sys, "stderr", BrokenStderr())
    with ev.handlers._error_lock:
        started = time.monotonic()
        ev.handlers._report_internal_error(RuntimeError("busy"))
        assert time.monotonic() - started < 0.5
    ev.handlers._report_internal_error(RuntimeError("broken"))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs fork")
def test_forked_child_detaches_from_the_dead_listener(tmp_path):
    _configure(tmp_path)
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:  # child
        try:
            attached = any(
                isinstance(h, ev.handlers.EventQueueHandler)
                for h in logging.getLogger().handlers
            )
            os.write(write_fd, b"1" if attached or ev._state else b"0")
        finally:
            os._exit(0)
    os.close(write_fd)
    result = os.read(read_fd, 1)
    os.close(read_fd)
    os.waitpid(pid, 0)
    assert result == b"0"
    assert ev._state is not None  # parent keeps its event log


def test_concurrent_producers_lose_nothing_and_keep_order(tmp_path):
    _configure(tmp_path)
    logger = ev.get_logger("batchgen.t")
    threads, per_thread = 8, 500

    def produce(t: int) -> None:
        for i in range(per_thread):
            ev.log_event(logger, "probe.seq", t=t, i=i)

    workers = [threading.Thread(target=produce, args=(t,))
               for t in range(threads)]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    recs = _records()
    assert len(recs) == threads * per_thread
    for t in range(threads):
        seq = [r["data"]["i"] for r in recs if r["data"]["t"] == t]
        assert seq == list(range(per_thread))


def test_disabled_library_logger_records_are_not_enqueued(tmp_path):
    _configure(tmp_path, level="INFO")
    lib = logging.getLogger("thirdparty.chatty")
    lib.setLevel(logging.DEBUG)
    try:
        lib.debug("noise")
        lib.info("kept")
        msgs = [r["msg"] for r in _records()]
        assert msgs == ["kept"]
    finally:
        lib.setLevel(logging.NOTSET)


def test_fixture_does_not_accumulate_root_handlers():
    # Runs after many configure()/shutdown() cycles in this module: only
    # pytest's own capture handlers for the current phase may be attached.
    handlers = logging.getLogger().handlers
    assert not [h for h in handlers
                if isinstance(h, ev.handlers.EventQueueHandler)]
    assert len([h for h in handlers
                if type(h).__module__ == "_pytest.logging"]) <= 2


def test_json_lines_parse_independently(tmp_path):
    _configure(tmp_path)
    ev.get_logger("batchgen.t").info("multi\nline")
    assert ev.flush()
    lines = ev.jsonl_path().read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["msg"] == "multi\nline"
