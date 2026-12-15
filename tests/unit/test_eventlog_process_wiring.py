"""``batchgen.eventlog.process``: how every BatchGen process wires the
event log -- CLI options, the run identity, per-process configuration, and the
flushing ``os._exit`` path -- plus source checks that no runtime module still
configures logging on its own.

CPU only; no CUDA, no torch.
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import io
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eventlog_testutil as tu  # noqa: E402

ev = tu.import_eventlog()


def _load_logging_setup():
    """Import ``eventlog.process`` and ``runtime_identity`` under stub packages.

    ``batchgen/__init__`` and ``batchgen/server/__init__`` pull in torch and
    the whole server, so both packages are stubbed for the import exactly as
    ``eventlog_testutil`` stubs ``batchgen``, and the stubs are removed again.
    """
    names = (
        "batchgen.eventlog.process",
        "batchgen.server.runtime_identity",
    )
    if all(name in sys.modules for name in names):
        return tuple(sys.modules[name] for name in names)
    stubs = []
    for name, path in (
        ("batchgen", tu.REPO_ROOT / "batchgen"),
        ("batchgen.server", tu.REPO_ROOT / "batchgen" / "server"),
    ):
        if name in sys.modules:
            continue
        stub = types.ModuleType(name)
        stub.__path__ = [str(path)]
        stub.__package__ = name
        sys.modules[name] = stub
        stubs.append((name, stub))
    try:
        return tuple(importlib.import_module(name) for name in names)
    finally:
        for name, stub in stubs:
            if sys.modules.get(name) is stub:
                del sys.modules[name]


ls, runtime_identity = _load_logging_setup()

RUN = ls.RunIdentity(tu.RUN_ID, tu.RUN_STARTED_AT.timestamp())


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(ls, "_run", None)
    monkeypatch.setattr(ls, "_settings", None)
    monkeypatch.setattr(ls, "_fallback_run_id", None)
    monkeypatch.setattr(ls, "_last_exit_code", None)
    with tu.isolated_logging(ev):
        yield


def _log(message: str) -> None:
    logging.getLogger("batchgen.test").info(message)


# ----------------------------------------------------------- CLI options


def test_add_logging_args_defaults_and_choices():
    parser = argparse.ArgumentParser()
    ls.add_logging_args(parser)

    defaults = parser.parse_args([])
    assert defaults.log_dir is None
    assert defaults.log_level == "INFO"
    assert parser.parse_args(["--log-level", "warning"]).log_level == "WARNING"
    with pytest.raises(SystemExit):
        parser.parse_args(["--log-level", "LOUD"])


def test_resolve_log_dir_relative_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cwd = os.getcwd()

    assert ls.resolve_log_dir(None) == os.path.join(cwd, "batchgen_logs")
    assert ls.resolve_log_dir("logs/x") == os.path.join(cwd, "logs", "x")
    absolute = os.path.join(cwd, "abs")
    assert ls.resolve_log_dir(absolute) == absolute


# ------------------------------------------------------ the run identity


def test_run_identity_json_roundtrip():
    payload = RUN.to_json()

    assert json.loads(payload) == {
        "run_id": tu.RUN_ID,
        "run_started_at": RUN.run_started_at,
    }
    assert ls.RunIdentity.from_json(payload) == RUN
    with pytest.raises(ValueError):
        ls.RunIdentity("not-a-run-id", RUN.run_started_at)


# ---------------------------------------------------- per-process config


def test_configure_server_with_run_writes_node0_server_jsonl(tmp_path):
    # Configuring twice replaces, never stacks, the root handler.
    for _ in range(2):
        ls.configure_process(
            "server", node=0, run=RUN, log_dir=str(tmp_path), level="INFO"
        )
    handlers = [
        handler for handler in logging.getLogger().handlers
        if isinstance(handler, ev.handlers.EventQueueHandler)
    ]
    assert len(handlers) == 1

    _log("hello")
    assert ev.flush(10.0)

    (rec,) = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node0" / "server.jsonl")
    assert rec["run_id"] == tu.RUN_ID
    assert rec["node"] == 0
    assert rec["proc"] == "server"
    assert rec["msg"] == "hello"
    assert ls.current_run() == RUN
    assert ls.current_settings() == (str(tmp_path), "INFO")


def test_configure_server_without_run_buffers_until_bind_run(tmp_path):
    ls.configure_process(
        "server", node=1, run=None, log_dir=str(tmp_path), level="INFO"
    )
    _log("before bind")
    assert ev.flush(10.0)
    assert not (tmp_path / tu.RUN_DIR).exists()
    assert ls.current_run() is None

    ls.bind_run(RUN)
    _log("after bind")
    assert ev.flush(10.0)

    recs = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node1" / "server.jsonl")
    assert [rec["msg"] for rec in recs] == ["before bind", "after bind"]
    assert {rec["node"] for rec in recs} == {1}
    assert {rec["run_id"] for rec in recs} == {tu.RUN_ID}
    assert ls.current_run() == RUN


def test_configure_rank_stamps_rank_local_rank_cohort(tmp_path):
    ls.configure_process(
        "rank",
        node=1,
        rank=9,
        local_rank=1,
        cohort=2,
        run=RUN,
        log_dir=str(tmp_path),
        level="INFO",
    )
    _log("rank record")
    assert ev.flush(10.0)

    (rec,) = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node1" / "rank9.jsonl")
    assert (rec["proc"], rec["node"], rec["rank"]) == ("rank", 1, 9)
    assert (rec["local_rank"], rec["cohort"]) == (1, 2)
    assert rec["run_id"] == tu.RUN_ID


def test_configure_paramserver_fresh_identity(tmp_path):
    run = ls.new_run_identity(
        runtime_identity.RuntimeIdentity.create("paramserver").run_id
    )
    assert re.fullmatch(r"[0-9a-f]{32}", run.run_id)
    assert abs(run.run_started_at - time.time()) < 60

    ls.configure_process(
        "paramserver", node=0, run=run, log_dir=str(tmp_path), level="INFO"
    )
    _log("param server up")
    assert ev.flush(10.0)

    path = Path(ev.jsonl_path())
    assert path.name == "paramserver.jsonl"
    assert path.parent.name == "node0"
    assert path.parent.parent.name.endswith("-" + run.run_id[:8])
    (rec,) = tu.read_jsonl(path)
    assert rec["run_id"] == run.run_id
    assert rec["proc"] == "paramserver"


def test_bind_run_same_run_noop_other_run_raises(tmp_path):
    ls.configure_process(
        "server", node=1, run=None, log_dir=str(tmp_path), level="INFO"
    )
    ls.bind_run(RUN)
    ls.bind_run(RUN)

    other = ls.RunIdentity("0" * 32, RUN.run_started_at)
    with pytest.raises(RuntimeError, match="already bound"):
        ls.bind_run(other)
    assert ls.current_run() == RUN


# ------------------------------------------------------- fallback run


FALLBACK_ID = "f" * 32


def _run_dirs(root: Path) -> list:
    return sorted(path.name for path in root.iterdir())


def test_ensure_run_bound_writes_the_buffer_under_the_fallback(tmp_path):
    ls.configure_process(
        "server", node=1, run=None, log_dir=str(tmp_path), level="INFO",
        fallback_run_id=FALLBACK_ID,
    )
    _log("startup failed before node 0 answered")
    ls.ensure_run_bound()
    assert ev.flush(10.0)

    (run_dir,) = _run_dirs(tmp_path)
    assert run_dir.endswith("-" + FALLBACK_ID[:8])
    (rec,) = tu.read_jsonl(tmp_path / run_dir / "node1" / "server.jsonl")
    assert rec["run_id"] == FALLBACK_ID
    assert rec["msg"] == "startup failed before node 0 answered"


def test_ensure_run_bound_keeps_an_existing_run(tmp_path):
    ls.configure_process(
        "server", node=0, run=RUN, log_dir=str(tmp_path), level="INFO",
        fallback_run_id=FALLBACK_ID,
    )
    ls.ensure_run_bound()
    assert ls.current_run() == RUN
    assert _run_dirs(tmp_path) == [tu.RUN_DIR]


def test_ensure_run_bound_is_a_noop_without_configuration():
    ls.ensure_run_bound(FALLBACK_ID)
    assert ls.current_run() is None


@pytest.mark.parametrize("run, settings, fallback", [
    (RUN, ("unused", "INFO"), FALLBACK_ID),
    (None, None, FALLBACK_ID),
    (None, ("unused", "INFO"), None),
])
def test_ensure_run_bound_bounded_noop_creates_no_thread(monkeypatch, run, settings, fallback):
    monkeypatch.setattr(ls, "_run", run)
    monkeypatch.setattr(ls, "_settings", settings)
    monkeypatch.setattr(ls, "_fallback_run_id", fallback)

    def unexpected(*args, **kwargs):
        pytest.fail("already bound or unconfigured processes must not start I/O")

    monkeypatch.setattr(ls, "_run_bounded_io", unexpected)
    assert ls.ensure_run_bound_bounded()


# ------------------------------------------------------------ exit path


_EXIT_SCRIPT = """
import logging
import sys
sys.path.insert(0, {tests!r})
import test_eventlog_process_wiring as t
ls = t.ls
{body}
"""


def _run_exit_script(body: str, *, timeout_s: float = 120) -> subprocess.CompletedProcess:
    script = _EXIT_SCRIPT.format(tests=str(tu.TESTS_DIR), body=body)
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )


def test_exit_process_critical_record_survives_os_exit(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=0, run=t.RUN, "
        f"log_dir={str(tmp_path)!r}, level='INFO')\n"
        "logging.getLogger('batchgen.test').info('still running')\n"
        "ls.exit_process(7, 'test exit')\n"
    )

    assert done.returncode == 7, done.stderr
    recs = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node0" / "server.jsonl")
    assert recs[0]["msg"] == "still running"
    last = recs[-1]
    assert last["event"] == "process.exit"
    assert last["level"] == "CRITICAL"
    assert last["data"] == {"code": 7, "reason": "test exit"}


def test_exit_process_binds_the_fallback_before_flushing(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=1, run=None, "
        f"log_dir={str(tmp_path)!r}, level='INFO', "
        f"fallback_run_id={FALLBACK_ID!r})\n"
        "logging.getLogger('batchgen.test').info('buffered')\n"
        "ls.exit_process(3, 'startup timeout')\n"
    )

    assert done.returncode == 3, done.stderr
    (run_dir,) = _run_dirs(tmp_path)
    recs = tu.read_jsonl(tmp_path / run_dir / "node1" / "server.jsonl")
    assert recs[0]["msg"] == "buffered"
    assert recs[-1]["event"] == "process.exit"
    assert recs[-1]["run_id"] == FALLBACK_ID


def test_exit_process_records_the_active_exception(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=0, run=t.RUN, "
        f"log_dir={str(tmp_path)!r}, level='INFO')\n"
        "try:\n"
        "    raise ValueError('boom')\n"
        "except ValueError:\n"
        "    ls.exit_process(1, 'unhandled', exc_info=True)\n"
    )

    assert done.returncode == 1, done.stderr
    recs = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node0" / "server.jsonl")
    assert "ValueError: boom" in recs[-1]["exc"]
    assert "boom" not in recs[-1]["msg"]


def test_recording_exit_records_a_failed_startup_under_the_fallback(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=1, run=None, "
        f"log_dir={str(tmp_path)!r}, level='INFO', "
        f"fallback_run_id={FALLBACK_ID!r})\n"
        "logging.getLogger('batchgen.test').info('waiting for node 0')\n"
        "with ls.recording_exit():\n"
        "    sys.exit(3)\n"
    )

    assert done.returncode == 3, done.stderr
    (run_dir,) = _run_dirs(tmp_path)
    recs = tu.read_jsonl(tmp_path / run_dir / "node1" / "server.jsonl")
    assert recs[0]["msg"] == "waiting for node 0"
    last = recs[-1]
    assert last["event"] == "process.exit"
    assert last["level"] == "CRITICAL"
    assert last["data"] == {"code": 3, "reason": "exit with an error"}
    assert last["run_id"] == FALLBACK_ID


def test_recording_exit_records_an_unhandled_exception(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=0, run=t.RUN, "
        f"log_dir={str(tmp_path)!r}, level='INFO')\n"
        "with ls.recording_exit():\n"
        "    raise ValueError('boom')\n"
    )

    assert done.returncode == 1
    last = tu.read_jsonl(tmp_path / tu.RUN_DIR / "node0" / "server.jsonl")[-1]
    assert last["event"] == "process.exit"
    assert last["data"] == {"code": 1, "reason": "unhandled exception"}
    assert "ValueError: boom" in last["exc"]


def test_recording_exit_bounds_fallback_binding_blocked_inside_record_exit(tmp_path):
    body = r'''
import threading
import time
from pathlib import Path

root = Path(sys.argv[0])  # Replaced below with the test's private directory.
ls.configure_process("server", node=1, run=None, log_dir=str(root), level="INFO",
                     fallback_run_id=t.FALLBACK_ID)
entered = threading.Event()

def blocked_mkdir(self, *args, **kwargs):
    assert threading.current_thread().name == "record-exit-flush"
    assert t.ev._LOCK._is_owned()
    entered.set()
    threading.Event().wait()

Path.mkdir = blocked_mkdir

def resolve_exit_code():
    code = ls.last_recorded_exit_code()
    (root / "finalizer-code").write_text(str(code))
    return code

ls.install_bounded_exit_finalizer(exit_code_resolver=resolve_exit_code, timeout_s=0.05)
started = time.monotonic()
try:
    with ls.recording_exit():
        raise RuntimeError("node 0 never answered")
except RuntimeError:
    assert entered.is_set()
    assert ls.last_recorded_exit_code() == 1
    assert time.monotonic() - started < 3
    (root / "recording-exit-returned").write_text("done")
    raise SystemExit(1)
'''
    body = body.replace('Path(sys.argv[0])', f'Path({str(tmp_path)!r})')
    started = time.monotonic()
    done = _run_exit_script(body, timeout_s=5)
    assert done.returncode == 1, done.stderr
    assert time.monotonic() - started < 5
    assert (tmp_path / "recording-exit-returned").read_text() == "done"
    assert (tmp_path / "finalizer-code").read_text() == "1"


def test_recording_exit_clean_exit_writes_no_exit_record(tmp_path):
    done = _run_exit_script(
        f"ls.configure_process('server', node=1, run=None, "
        f"log_dir={str(tmp_path)!r}, level='INFO', "
        f"fallback_run_id={FALLBACK_ID!r})\n"
        "logging.getLogger('batchgen.test').info('served')\n"
        "with ls.recording_exit():\n"
        "    sys.exit(0)\n"
    )

    assert done.returncode == 0, done.stderr
    (run_dir,) = _run_dirs(tmp_path)
    recs = tu.read_jsonl(tmp_path / run_dir / "node1" / "server.jsonl")
    assert [rec["msg"] for rec in recs] == ["served"]


def test_exit_process_unconfigured_exits_with_code():
    done = _run_exit_script("ls.exit_process(5, 'early exit')\n")

    assert done.returncode == 5, done.stderr
    assert "process.exit code=5 reason=early exit" in done.stderr


@pytest.mark.parametrize("abort_at", ["before_record", "after_record", None])
def test_exit_process_checks_abort_before_and_after_record(monkeypatch, abort_at):
    calls = []

    def record(*args, **kwargs):
        calls.append("record")

    def abort():
        return abort_at == ("after_record" if calls else "before_record")

    monkeypatch.setattr(ls, "record_exit", record)
    monkeypatch.setattr(ls.os, "_exit", lambda code: calls.append(("exit", code)))
    ls.exit_process(1, "startup timeout", abort_if=abort)
    assert calls == {
        "before_record": [],
        "after_record": ["record"],
        None: ["record", ("exit", 1)],
    }[abort_at]


@pytest.mark.parametrize("int_subclass", [False, True])
@pytest.mark.parametrize("eq_behavior", ["true", "blocking", "raising"])
@pytest.mark.parametrize("int_behavior", ["blocking", "raising"])
def test_exit_code_helpers_never_call_metaclass_or_payload_methods(
    int_subclass, eq_behavior, int_behavior,
):
    calls = []

    class ExitMeta(type):
        def __eq__(cls, other):
            calls.append("metaclass.__eq__")
            if eq_behavior == "true":
                return True
            if eq_behavior == "blocking":
                threading.Event().wait(timeout=0.05)
            raise AssertionError("must not compare the payload's type")

    class Payload(int if int_subclass else object, metaclass=ExitMeta):
        def __int__(self):
            calls.append("payload.__int__")
            if int_behavior == "blocking":
                threading.Event().wait(timeout=0.05)
            raise AssertionError("must not convert an exit payload")

        def __eq__(self, other):
            calls.append("payload.__eq__")
            raise AssertionError("must not compare an exit payload")

        def __bool__(self):
            calls.append("payload.__bool__")
            raise AssertionError("must not test an exit payload's truth value")

    payload = Payload()
    assert ls.is_plain_exit_code(payload) is False
    code = ls.normalize_exit_code(payload)
    assert type(code) is int and code == 1
    failure = ls.normalize_failure_exit_code(payload)
    assert type(failure) is int and failure == 1
    assert calls == []


@pytest.mark.parametrize("code, plain, expected", [
    (None, True, 0), (False, True, 0), (True, True, 1),
    (-(1 << 31), True, -(1 << 31)), ((1 << 31) - 1, True, (1 << 31) - 1),
    (0, True, 0), (1, True, 1), (2, True, 2), (3, True, 3), (-1, True, -1),
    (1 << 100, True, 1), (-(1 << 100), True, 1),
    (1 << 31, True, 1), (-(1 << 31) - 1, True, 1),
    (0.0, False, 1), ("", False, 1), (b"", False, 1), (object(), False, 1),
])
def test_exit_code_helpers_preserve_only_c_int_safe_builtin_values(code, plain, expected):
    assert ls.is_plain_exit_code(code) is plain
    normalized = ls.normalize_exit_code(code)
    assert type(normalized) is int
    assert normalized == expected
    assert ls._normalize_exit_code is ls.normalize_exit_code


@pytest.mark.parametrize("code, expected", [
    (0, 1), (None, 1), (False, 1), (256, 1), (-256, 1), (512, 1), (-(1 << 31), 1),
    (1, 1), (2, 2), (130, 130), (131, 131), (143, 143), (-1, -1),
    (1 << 100, 1), (-(1 << 100), 1), (True, 1), ("err", 1),
])
def test_normalize_failure_exit_code(code, expected):
    result = ls.normalize_failure_exit_code(code)
    assert type(result) is int
    assert result == expected
    assert (result & 0xFF) != 0


class BadBoolInt(int):
    def __bool__(self):
        raise AssertionError("must not call __bool__")

    def __int__(self):
        raise AssertionError("must not call __int__")

    def __eq__(self, other):
        raise AssertionError("must not call __eq__")


@pytest.mark.parametrize("code", [
    1 << 100, -(1 << 100), 1 << 31, -(1 << 31) - 1,
    pytest.param(BadBoolInt(7), id="int-subclass"),
])
def test_exit_process_normalizes_before_record_and_os_exit(monkeypatch, code):
    records = []
    exits = []
    monkeypatch.setattr(ls, "record_exit", lambda value, *args, **kwargs: records.append(value))
    monkeypatch.setattr(ls.os, "_exit", exits.append)
    ls.exit_process(code, "overflow")
    assert type(records[0]) is int
    assert type(exits[0]) is int
    assert records == exits == [1]


def test_record_exit_code_normalizes_and_resets():
    for code in (BadBoolInt(2), 1 << 100):
        ls.record_exit_code(code)
        recorded = ls.last_recorded_exit_code()
        assert type(recorded) is int
        assert recorded == 1
    ls.record_exit_code(None)
    assert ls.last_recorded_exit_code() is None


@pytest.mark.parametrize("int_subclass", [False, True])
def test_recording_exit_never_calls_payload_methods(monkeypatch, int_subclass):
    class BadPayload:
        def __eq__(self, other):
            raise AssertionError("must not compare an exit payload")

        def __int__(self):
            raise AssertionError("must not convert an exit payload")

        def __str__(self):
            raise AssertionError("must not format an exit payload")

    class BadInt(BadPayload, int):
        pass

    payload = BadInt(0) if int_subclass else BadPayload()
    records = []
    monkeypatch.setattr(ls, "record_exit", lambda *args, **kwargs: records.append(args))
    with pytest.raises(SystemExit) as raised:
        with ls.recording_exit():
            raise SystemExit(payload)
    assert raised.value.code is payload
    assert type(ls.last_recorded_exit_code()) is int
    assert ls.last_recorded_exit_code() == 1
    assert records == [(1, "exit with an error")]


@pytest.mark.parametrize("code, expected", [
    (None, 0), (0, 0), (3, 3), ("error", 1), (True, 1), (False, 0),
    (1 << 100, 1), (-(1 << 100), 1), (1 << 31, 1), (-(1 << 31) - 1, 1),
    (-(1 << 31), -(1 << 31)), ((1 << 31) - 1, (1 << 31) - 1),
])
def test_recording_exit_retains_status_and_resets_on_entry(monkeypatch, code, expected):
    monkeypatch.setattr(ls, "record_exit", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit):
        with ls.recording_exit():
            assert ls.last_recorded_exit_code() is None
            raise SystemExit(code)
    assert ls.last_recorded_exit_code() == expected
    assert type(ls.last_recorded_exit_code()) is int
    with ls.recording_exit():
        assert ls.last_recorded_exit_code() is None
    assert ls.last_recorded_exit_code() is None


def test_recording_exit_retains_unhandled_exception_status(monkeypatch):
    monkeypatch.setattr(ls, "record_exit", lambda *args, **kwargs: None)
    with pytest.raises(RuntimeError, match="failed"):
        with ls.recording_exit():
            raise RuntimeError("failed")
    assert ls.last_recorded_exit_code() == 1


def test_process_shutdown_helpers_forward_timeout_and_atexit_owner(monkeypatch):
    calls = []
    shutdown = lambda *, timeout_s: calls.append(timeout_s) or False
    with monkeypatch.context() as patch:
        patch.setattr(ev, "shutdown", shutdown)
        patch.setattr(ls.atexit, "unregister", calls.append)
        assert ls.shutdown_eventlog(0.05) is False
        ls.unregister_eventlog_atexit()
    assert calls == [0.05, shutdown]


@pytest.mark.parametrize("code", [None, 0, 1, 3, 143])
def test_record_exit_code_publishes_without_io(monkeypatch, code):
    def unexpected(*args, **kwargs):
        pytest.fail("status recording must not log or flush")

    monkeypatch.setattr(logging, "log", unexpected)
    monkeypatch.setattr(ev, "flush", unexpected)
    ls.record_exit_code(code)
    assert ls.last_recorded_exit_code() == code


def test_log_bounded_caps_concurrent_threads_and_recovers(monkeypatch):
    monkeypatch.setattr(ls, "_bounded_log_threads", [])
    release = threading.Event()
    ready = threading.Barrier(9)
    entered, results = [], []

    def blocked(*args):
        entered.append(threading.current_thread())
        release.wait()

    monkeypatch.setattr(logging, "log", blocked)

    def call():
        ready.wait(timeout=2)
        results.append(ls.log_bounded(logging.ERROR, "blocked", timeout_s=0.02))

    callers = [threading.Thread(target=call, daemon=True) for _ in range(8)]
    try:
        for caller in callers:
            caller.start()
        ready.wait(timeout=2)
        for caller in callers:
            caller.join(timeout=1)
            assert not caller.is_alive()
        assert results == [False] * 8
        for _ in range(3):
            assert not ls.log_bounded(logging.ERROR, "blocked", timeout_s=0.02)
        assert len(entered) == 2
        assert all(thread.daemon and thread.is_alive() for thread in entered)
    finally:
        release.set()
        for thread in [*callers, *ls._bounded_log_threads]:
            thread.join(timeout=1)
            assert not thread.is_alive()
    calls = []
    monkeypatch.setattr(logging, "log", lambda *args: calls.append(args))
    assert ls.log_bounded(logging.ERROR, "recovered %s", "sink")
    assert calls == [(logging.ERROR, "recovered %s", "sink")]


@pytest.mark.parametrize("behavior", ["blocking", "raising", "healthy", "empty"])
def test_write_formatted_stream_bounds_formatting(monkeypatch, behavior):
    monkeypatch.setattr(ls, "_bounded_log_threads", [])
    release = threading.Event()
    entered = threading.Event()
    calls = []

    class Stream(io.StringIO):
        def flush(self):
            calls.append("flush")
            super().flush()

    stream = Stream()

    def formatter():
        calls.append(threading.current_thread())
        entered.set()
        if behavior == "blocking":
            release.wait()
        elif behavior == "raising":
            raise RuntimeError("formatter failed")
        return "" if behavior == "empty" else "diagnostic\n"

    try:
        started = time.monotonic()
        result = ls.write_formatted_stream_bounded(stream, formatter, timeout_s=0.05)
        assert time.monotonic() - started < 1
        assert entered.wait(timeout=1)
        assert calls[0] is not threading.current_thread()
        assert calls[0].daemon and calls[0].name == "process-stdio"
        assert result is (behavior in ("healthy", "empty"))
        assert stream.getvalue() == ("diagnostic\n" if behavior == "healthy" else "")
        assert calls[1:] == (["flush"] if behavior == "healthy" else [])
    finally:
        release.set()
        for thread in ls._bounded_log_threads:
            thread.join(timeout=1)
            assert not thread.is_alive()


def test_capture_stdio_restores_streams_and_flushes_before_propagating(monkeypatch):
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(SystemExit) as raised:
        with ls.capture_and_flush_stdio_bounded():
            print("usage")
            print("missing --model", file=sys.stderr)
            assert stdout.getvalue() == stderr.getvalue() == ""
            raise SystemExit(2)
    assert raised.value.code == 2
    assert sys.stdout is stdout and sys.stderr is stderr
    assert stdout.getvalue() == "usage\n"
    assert stderr.getvalue() == "missing --model\n"


def test_stream_and_preflight_logging_share_thread_cap_and_restore_dispatch(monkeypatch):
    monkeypatch.setattr(ls, "_bounded_log_threads", [])
    release = threading.Event()
    entered = []

    class BlockedStream:
        def write(self, text):
            entered.append(threading.current_thread())
            release.wait()

        def flush(self):
            pass

    logger = logging.getLogger("batchgen.test.bounded-preflight")
    monkeypatch.setattr(logger, "handlers", [logging.StreamHandler(BlockedStream())])
    monkeypatch.setattr(logger, "propagate", False)
    logger.setLevel(logging.INFO)
    original = logger.callHandlers
    module = types.ModuleType(logger.name)
    module.logger = logger
    monkeypatch.setitem(sys.modules, module.__name__, module)
    try:
        assert not ls.write_stream_bounded(BlockedStream(), "stderr", timeout_s=0.01)
        with pytest.raises(RuntimeError, match="preflight failed"):
            with ls.bound_logger_emissions((module.__name__,), timeout_s=0.01):
                assert isinstance(module.logger, ls._BoundedLoggerProxy)
                module.logger.error("refusal")
                # The blocked stream and logger have used both slots.
                assert not ls.log_bounded(logging.ERROR, "third emission", timeout_s=0.01)
                raise RuntimeError("preflight failed")
        assert logger.callHandlers == original
        assert "callHandlers" not in logger.__dict__
        assert module.logger is logger
        assert len(entered) == 2
        assert all(thread.daemon and thread.is_alive() for thread in entered)
    finally:
        release.set()
        for thread in ls._bounded_log_threads:
            thread.join(timeout=1)
            assert not thread.is_alive()
        logger.setLevel(logging.NOTSET)
    stream = io.StringIO()
    assert ls.write_stream_bounded(stream, "recovered")
    assert stream.getvalue() == "recovered"


def test_bound_logger_emissions_restores_each_custom_dispatch(monkeypatch):
    targets = [types.ModuleType(f"batchgen.test.preflight.{index}") for index in range(2)]
    records = [[], []]
    originals = [records[0].append, records[1].append]
    loggers = []
    for target, original in zip(targets, originals):
        target.logger = logging.getLogger(target.__name__)
        loggers.append(target.logger)
        monkeypatch.setattr(target.logger, "callHandlers", original)
        monkeypatch.setitem(sys.modules, target.__name__, target)
    # Accept both module objects and names; unloaded/logger-less modules do
    # not require lookup in the logging registry.
    with ls.bound_logger_emissions((targets[0], targets[1].__name__,
                                    "batchgen.test.unloaded", types.ModuleType("no_logger"))):
        proxies = [target.logger for target in targets]
        assert all(isinstance(proxy, ls._BoundedLoggerProxy) for proxy in proxies)
        with ls.bound_logger_emissions(targets):
            assert all(target.logger is not proxy for target, proxy in zip(targets, proxies))
        assert all(target.logger is proxy for target, proxy in zip(targets, proxies))
        for target in targets:
            target.logger.warning("refused by %s", target.__name__)
    assert [[record.name for record in group] for group in records] == [
        [target.__name__] for target in targets
    ]
    assert all(target.logger is original for target, original in zip(targets, loggers))
    assert [target.logger.callHandlers for target in targets] == originals


@pytest.mark.parametrize("hold_when", ["before", "after"])
def test_bound_logger_emissions_never_waits_for_logging_lock(monkeypatch, hold_when):
    monkeypatch.setattr(ls, "_bounded_log_threads", [])
    module = types.ModuleType(f"batchgen.test.locked-preflight.{hold_when}")
    original = module.logger = logging.getLogger(module.__name__)
    original.setLevel(logging.INFO)
    monkeypatch.setattr(original, "handlers", [logging.NullHandler()])
    monkeypatch.setattr(original, "propagate", False)
    assert logging.INFO not in original._cache
    acquire, held, release, done = (threading.Event() for _ in range(4))
    errors = []

    def hold():
        acquire.wait()
        logging._lock.acquire()
        try:
            held.set()
            release.wait()
        finally:
            logging._lock.release()

    def call():
        try:
            with ls.bound_logger_emissions((module,), timeout_s=0.02):
                if hold_when == "after":
                    acquire.set()
                    assert held.wait(timeout=1)
                module.logger.info("first INFO with an empty level cache")
                assert module.logger.isEnabledFor(logging.INFO) is False
                module.logger.exception("no free diagnostic slot")
            assert module.logger is original
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    holder = threading.Thread(target=hold, daemon=True)
    caller = threading.Thread(target=call, daemon=True)
    holder.start()
    try:
        if hold_when == "before":
            acquire.set()
            assert held.wait(timeout=1)
        started = time.monotonic()
        caller.start()
        assert done.wait(timeout=0.5), "caller blocked on logging._lock"
        assert time.monotonic() - started < 0.5
        assert not errors
        assert held.is_set() and holder.is_alive()
        assert module.logger is original
    finally:
        # Even a regression/assertion failure must release the real global
        # lock before pytest or its own logging cleanup tries to acquire it.
        acquire.set()
        release.set()
        for thread in (holder, caller):
            if thread.ident is not None:
                thread.join(timeout=1)
                assert not thread.is_alive()
        for thread in ls._bounded_log_threads:
            thread.join(timeout=1)
            assert not thread.is_alive()
        original.setLevel(logging.NOTSET)


def test_bounded_logger_methods_and_exception_context(monkeypatch):
    module = types.ModuleType("batchgen.test.proxy-methods")
    original = module.logger = logging.getLogger(module.__name__)
    records = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(record)

    monkeypatch.setattr(original, "handlers", [Capture()])
    monkeypatch.setattr(original, "propagate", False)
    original.setLevel(logging.DEBUG)
    try:
        with ls.bound_logger_emissions((module,)):
            assert module.logger.isEnabledFor(logging.DEBUG) is True
            assert module.logger.isEnabledFor(logging.NOTSET) is False
            for method in ("debug", "info", "warning", "error", "critical"):
                getattr(module.logger, method)("%s message", method, extra={"probe": method})
            module.logger.log(logging.INFO, "generic %s", "message")
            try:
                raise ValueError("active preflight error")
            except ValueError as exc:
                snapshot = sys.exc_info()
                module.logger.exception("default")
                module.logger.exception("true", exc_info=True)
                module.logger.exception("tuple", exc_info=snapshot)
                module.logger.exception("instance", exc_info=exc)
                module.logger.exception("false", exc_info=False)
                module.logger.error("error with traceback", exc_info=True)
        assert module.logger is original
        assert [record.levelno for record in records[:6]] == [10, 20, 30, 40, 50, 20]
        assert [record.probe for record in records[:5]] == [
            "debug", "info", "warning", "error", "critical",
        ]
        assert records[5].getMessage() == "generic message"
        for record in [*records[6:10], records[11]]:
            assert record.exc_info == snapshot
            assert "ValueError: active preflight error" in logging.Formatter().format(record)
        assert records[10].exc_info is False
        assert all(record.thread != threading.get_ident() for record in records)
        # A failed level check must not look like an enabled logger.
        monkeypatch.setattr(original, "isEnabledFor", lambda _: 1 / 0)
        with ls.bound_logger_emissions((module,)):
            assert module.logger.isEnabledFor(logging.INFO) is False
    finally:
        original.setLevel(logging.NOTSET)


@pytest.mark.parametrize("failure", ["callback", "thread_start", "registry_lock"])
def test_log_bounded_catches_baseexception_and_skips_busy_lock(monkeypatch, failure):
    monkeypatch.setattr(ls, "_bounded_log_threads", [])

    def fail(*args):
        raise SystemExit("broken sink")

    if failure == "registry_lock":
        with ls._bounded_log_lock:
            assert not ls.log_bounded(logging.ERROR, "busy")
        assert not ls._bounded_log_threads
    else:
        if failure == "callback":
            monkeypatch.setattr(logging, "log", fail)
        else:
            monkeypatch.setattr(threading.Thread, "start", fail)
        assert not ls.log_bounded(logging.ERROR, "broken")
    assert ls._bounded_log_lock.acquire(blocking=False)
    ls._bounded_log_lock.release()


@pytest.fixture
def finalizer(monkeypatch):
    """Capture registration without installing cleanup in the pytest process."""
    registered, unregistered, exits = [], [], []
    monkeypatch.setattr(ls, "_exit_finalizer_config", None)
    monkeypatch.setattr(ls.atexit, "register", registered.append)
    monkeypatch.setattr(ls.atexit, "unregister", unregistered.append)
    monkeypatch.setattr(ls.os, "_exit", exits.append)
    return registered, unregistered, exits


def test_exit_finalizer_install_updates_one_callback_without_exiting(finalizer):
    registered, unregistered, exits = finalizer
    first, second, clean = lambda: 1, lambda: 3, lambda: None
    ls.install_bounded_exit_finalizer(exit_code_resolver=first)
    ls.install_bounded_exit_finalizer(
        exit_code_resolver=second, on_clean_exit=clean, timeout_s=0.05,
    )
    assert registered == [ls._finalize_process_io_at_exit]
    assert unregistered == [logging.shutdown, ev.shutdown] * 2
    assert ls._exit_finalizer_config == (second, clean, 0.05)
    assert exits == []


def test_configure_after_finalizer_keeps_raw_eventlog_hook_unregistered(
    tmp_path, monkeypatch, finalizer,
):
    registered, unregistered, _ = finalizer
    monkeypatch.setattr(ev, "_atexit_registered", False)
    monkeypatch.setattr(ev.os, "register_at_fork", lambda **kwargs: None)
    ls.install_bounded_exit_finalizer()
    ls.configure_process("server", node=0, run=RUN, log_dir=str(tmp_path), level="INFO")
    assert registered == [ls._finalize_process_io_at_exit, ev.shutdown]
    assert unregistered[-1] is ev.shutdown


@pytest.mark.parametrize("sink,failure", [
    (sink, failure)
    for sink in ("eventlog", "logging", "stdout", "stderr", None)
    for failure in ("timeout", "exception")
] + [("eventlog", "false")])
def test_exit_finalizer_bounds_each_sink_and_preserves_code(
    monkeypatch, finalizer, sink, failure,
):
    registered, _, exits = finalizer
    calls, clean, entered = [], [], []
    release = threading.Event()

    def action(name):
        def run(*, timeout_s=None):
            calls.append((name, timeout_s))
            if name == sink:
                entered.append(threading.current_thread())
                if failure == "timeout":
                    release.wait()
                elif failure == "exception":
                    raise SystemExit("broken sink")
                else:
                    return False
            return True
        return run

    with monkeypatch.context() as patch:
        patch.setattr(ev, "shutdown", action("eventlog"))
        patch.setattr(logging, "shutdown", action("logging"))
        patch.setattr(ls, "sys", types.SimpleNamespace(
            stdout=types.SimpleNamespace(flush=action("stdout")),
            stderr=types.SimpleNamespace(flush=action("stderr")),
        ))
        ls.record_exit_code(3)
        ls.install_bounded_exit_finalizer(on_clean_exit=lambda: clean.append(True), timeout_s=0.02)
        assert not calls and not exits and not clean
        try:
            started = time.monotonic()
            registered[0]()  # Simulate atexit; os._exit is intercepted by the fixture.
            assert time.monotonic() - started < 0.5
            assert calls == [("eventlog", 0.02), ("logging", None), ("stdout", None), ("stderr", None)]
            assert exits == ([] if sink is None else [3])
            assert clean == ([True] if sink is None else [])
        finally:
            release.set()
            for thread in entered:
                thread.join(timeout=1)


@pytest.mark.parametrize("recorded,resolved,expected", [
    (None, None, 0), (1, None, 1), (3, 1, 1),
    (1 << 100, None, 1), (-(1 << 100), None, 1),
    (3, 1 << 100, 1), (3, -(1 << 100), 1),
    (1 << 31, None, 1), (3, -(1 << 31) - 1, 1),
    (-(1 << 31), None, -(1 << 31)), (3, (1 << 31) - 1, (1 << 31) - 1),
])
def test_exit_finalizer_resolver_precedes_recorded_and_default_code(
    monkeypatch, finalizer, recorded, resolved, expected,
):
    registered, _, exits = finalizer
    monkeypatch.setattr(ls, "_run_bounded_io", lambda *args: False)
    ls.record_exit_code(recorded)
    ls.install_bounded_exit_finalizer(
        exit_code_resolver=None if resolved is None else lambda: resolved,
    )
    registered[0]()
    assert exits == [expected]


# ----------------------------------------------------- source invariants


_RUNTIME_MODULES = (
    "batchgen/launch_http_server.py",
    "batchgen/worker/engine/server_worker_main_loop.py",
    "batchgen/server/http_server.py",
)


def _calls(tree: ast.AST, name: str) -> list:
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == name
    ]


def test_runtime_modules_have_no_basicconfig_and_uvicorn_log_config_none():
    trees = {
        path: ast.parse((tu.REPO_ROOT / path).read_text(), filename=path)
        for path in _RUNTIME_MODULES
    }
    for path, tree in trees.items():
        assert not _calls(tree, "logging.basicConfig"), path

    (run_call,) = _calls(trees["batchgen/server/http_server.py"], "uvicorn.Config")
    keywords = {kw.arg: kw.value for kw in run_call.keywords}
    for name in ("log_config", "log_level"):
        value = keywords[name]
        assert isinstance(value, ast.Constant) and value.value is None, name


# ------------------------------------------------ process_lifecycle exit routing

PROCESS_LIFECYCLE = tu.REPO_ROOT / "batchgen" / "worker" / "process_lifecycle.py"


class _Exited(BaseException):
    pass


def _load_process_lifecycle():
    spec = importlib.util.spec_from_file_location(
        "process_lifecycle_exit_routing_under_test", PROCESS_LIFECYCLE
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_process_lifecycle_exit_uses_the_event_log_when_loaded(monkeypatch):
    module = _load_process_lifecycle()
    calls = []

    def fake_record_exit(code, reason, logger=None):
        calls.append((code, reason))

    def fake_exit(code):
        raise _Exited(code)

    monkeypatch.setitem(
        sys.modules,
        "batchgen.eventlog.process",
        types.SimpleNamespace(record_exit=fake_record_exit),
    )
    monkeypatch.setattr(module.os, "_exit", fake_exit)
    with pytest.raises(_Exited) as exc:
        module._exit_process(143, "worker received SIGTERM")
    assert exc.value.args == (143,)
    assert calls == [(143, "worker received SIGTERM")]


def test_process_lifecycle_exit_falls_back_when_not_loaded(monkeypatch, caplog):
    module = _load_process_lifecycle()
    monkeypatch.delitem(sys.modules, "batchgen.eventlog.process", raising=False)

    def fake_exit(code):
        raise _Exited(code)

    monkeypatch.setattr(module.os, "_exit", fake_exit)
    with caplog.at_level(logging.CRITICAL), pytest.raises(_Exited) as exc:
        module._exit_process(1, "parent died")
    assert exc.value.args == (1,)
    assert "process.exit code=1 reason=parent died" in caplog.text


def test_signal_handler_reaches_callback_and_exit_while_logging_lock_held(monkeypatch):
    """A real logging handler lock held by another thread must never block
    signal callback entry or os._exit on SIGTERM."""
    import io
    import signal
    import threading
    import time

    module = _load_process_lifecycle()
    monkeypatch.setattr(module, "_EXIT_LOG_TIMEOUT_S", 0.05)
    monkeypatch.delitem(sys.modules, "batchgen.eventlog.process", raising=False)

    # Use a real locking StreamHandler (not NullHandler, whose lock is None)
    # and permanently hold its RLock from a background thread during SIGTERM.
    blocking_handler = logging.StreamHandler(io.StringIO())
    assert blocking_handler.lock is not None
    module.logger.addHandler(blocking_handler)
    lock_acquired = threading.Event()
    release_lock = threading.Event()

    def hold_handler_lock():
        blocking_handler.acquire()
        try:
            lock_acquired.set()
            release_lock.wait(timeout=5.0)
        finally:
            blocking_handler.release()

    holder = threading.Thread(target=hold_handler_lock, daemon=True)
    holder.start()
    assert lock_acquired.wait(timeout=2.0)

    installed = {}
    monkeypatch.setattr(module.signal, "signal", lambda sig, fn: installed.setdefault(sig, fn))

    callback_entered = []

    def fake_exit(code):
        raise _Exited(code)

    monkeypatch.setattr(module.os, "_exit", fake_exit)
    try:
        module.install_worker_signal_handlers(lambda: callback_entered.append(True))
        handler = installed[signal.SIGTERM]
        started = time.monotonic()
        with pytest.raises(_Exited) as exc:
            handler(signal.SIGTERM, None)
        elapsed = time.monotonic() - started
        assert callback_entered == [True]
        assert exc.value.args == (128 + int(signal.SIGTERM),)
        assert elapsed < 1.0
    finally:
        release_lock.set()
        holder.join(timeout=2.0)
        module.logger.removeHandler(blocking_handler)


def test_signal_handler_reaches_callback_and_exit_with_full_stderr_pipe(monkeypatch):
    """A completely full fd 2 pipe must never block signal callback entry or
    os._exit on SIGTERM."""
    import os
    import signal
    import time

    module = _load_process_lifecycle()
    monkeypatch.setattr(module, "_EXIT_LOG_TIMEOUT_S", 0.05)
    monkeypatch.delitem(sys.modules, "batchgen.eventlog.process", raising=False)

    r_fd, w_fd = os.pipe()
    saved_stderr = os.dup(2)
    try:
        os.set_blocking(w_fd, False)
        chunk = b"x" * 4096
        while True:
            try:
                os.write(w_fd, chunk)
            except BlockingIOError:
                break
        os.set_blocking(w_fd, True)
        os.dup2(w_fd, 2)

        installed = {}
        monkeypatch.setattr(module.signal, "signal", lambda sig, fn: installed.setdefault(sig, fn))
        callback_entered = []

        def fake_exit(code):
            raise _Exited(code)

        monkeypatch.setattr(module.os, "_exit", fake_exit)
        module.install_worker_signal_handlers(lambda: callback_entered.append(True))
        handler = installed[signal.SIGTERM]
        started = time.monotonic()
        with pytest.raises(_Exited) as exc:
            handler(signal.SIGTERM, None)
        elapsed = time.monotonic() - started
        assert callback_entered == [True]
        assert exc.value.args == (128 + int(signal.SIGTERM),)
        assert elapsed < 1.0
    finally:
        os.dup2(saved_stderr, 2)
        os.close(saved_stderr)
        os.close(r_fd)
        os.close(w_fd)
