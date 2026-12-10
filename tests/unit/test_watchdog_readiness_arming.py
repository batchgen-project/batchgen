"""The worker hang watchdog arms at the READINESS boundary, never at spawn.

A real 4-node start was killed DURING weight load by ``worker-N watchdog
timeout (watchdog_timeout=300.0, soft=False)``: weight loading legitimately
exceeds the timeout with no heartbeats, and startup already has its own
independent guards (the server-side startup-phase watchdog, the
--startup-timeout whole-startup deadline, the restart coordinator's peer
heartbeats). The hang watchdog's job is the SERVING phase only.

Behaviour contract, run against the REAL batchgen/server/watchdog.py with
real timing in subprocesses (the watchdog kills by SIGQUIT to its parent, so
each lifecycle runs under a disposable parent-harness process):

(a) no heartbeats before readiness for longer than the timeout -> no kill;
(b) after readiness, a worker silent past the timeout -> killed exactly as
    today (SIGQUIT reaches the parent process);
(c) a worker-pool restart window is a new startup window: the old cohort's
    watchdog dies with its process, nothing fires for the whole window or
    during the next cohort's slow startup, and the watchdog re-arms when
    serving resumes (a post-readiness silence then fires again).

The subprocess children execute the arming lifecycle the production worker
main loop now uses; the ordering test at the bottom pins that lifecycle to
the production seam itself (``_server_worker_main_impl``): every
``Watchdog.create`` sits after the all-rank barrier and the ready signal,
before the serving loop. The decode-step watchdog is additionally proven to
start disabled and count only inside decode loops.
"""

import ast
import importlib.util
import io
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN_LOOP = ROOT / "batchgen" / "server_worker_main_loop.py"
WATCHDOG = ROOT / "batchgen" / "server" / "watchdog.py"
HTTP_SERVER = ROOT / "batchgen" / "server" / "http_server.py"

# Small enough for fast tests, large enough that scheduler jitter on a loaded
# CI host cannot starve a feeding loop past it.
TIMEOUT = 0.5
# Keep the original generous subprocess budget: diagnostics now have their
# own deadline and the pre-kill grace is capped by the watchdog timeout.
FIRE_BUDGET_S = TIMEOUT * 1.5 + 5.0 + 2.0


# --------------------------------------------------------------------------- #
#  subprocess harness: a disposable parent so SIGQUIT never reaches pytest
# --------------------------------------------------------------------------- #


_CHILD_PRELUDE = """\
import importlib.util, os, sys, time

spec = importlib.util.spec_from_file_location(
    "batchgen_server_watchdog", {watchdog_path!r})
wd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wd)
TIMEOUT = {timeout}
"""


def _write(tmp_path, name, body, **fmt):
    path = tmp_path / name
    path.write_text(body.format(
        watchdog_path=str(WATCHDOG), timeout=TIMEOUT, **fmt))
    return path


def _run(script, *args, timeout_s):
    return subprocess.run(
        [sys.executable, str(script), *[str(a) for a in args]],
        capture_output=True, text=True, timeout=timeout_s,
    )


# (a) -- a startup longer than the timeout, with no heartbeats, is never
# killed: the watchdog does not exist before the readiness boundary.
_PARENT_A = """\
import os, signal, subprocess, sys

def _on_quit(signum, frame):
    os._exit(9)  # a kill before/during startup is exactly the defect

signal.signal(signal.SIGQUIT, _on_quit)
child = subprocess.Popen([sys.executable, sys.argv[1]])
sys.exit(child.wait())
"""

_CHILD_A = _CHILD_PRELUDE + """\
# Startup window: three timeouts of silence, UNARMED (the production main
# loop creates the watchdog only at the readiness boundary).
time.sleep(3 * TIMEOUT)

# Readiness boundary: arm, then serve with heartbeats.
watchdog = wd.Watchdog.create(
    debug_name="worker-0", watchdog_timeout=TIMEOUT, soft=False)
for _ in range(5):
    watchdog.feed()
    time.sleep(TIMEOUT / 4)
os._exit(0)
"""


def test_no_heartbeats_before_readiness_longer_than_timeout_is_not_killed(
    tmp_path,
):
    child = _write(tmp_path, "child_a.py", _CHILD_A)
    parent = _write(tmp_path, "parent_a.py", _PARENT_A)

    done = _run(parent, child, timeout_s=60)

    assert done.returncode == 0, (done.returncode, done.stderr)


# (b) -- after readiness a silent worker is killed exactly as today: the
# watchdog SIGQUITs the parent process.
_PARENT_B = """\
import os, signal, subprocess, sys

child = None

def _on_quit(signum, frame):
    if child is not None:
        child.kill()
    os._exit(7)  # the kill arrived, as it must

signal.signal(signal.SIGQUIT, _on_quit)
child = subprocess.Popen([sys.executable, sys.argv[1]])
sys.exit(child.wait())
"""

_CHILD_B = _CHILD_PRELUDE + """\
# Readiness boundary: armed, one heartbeat, then silence forever.
watchdog = wd.Watchdog.create(
    debug_name="worker-0", watchdog_timeout=TIMEOUT, soft=False)
watchdog.feed()
time.sleep(3600)
"""


def test_silence_past_the_timeout_after_readiness_is_killed_as_today(tmp_path):
    child = _write(tmp_path, "child_b.py", _CHILD_B)
    parent = _write(tmp_path, "parent_b.py", _PARENT_B)

    started = time.monotonic()
    done = _run(parent, child, timeout_s=60)
    elapsed = time.monotonic() - started

    assert done.returncode == 7, (done.returncode, done.stderr)
    assert elapsed < FIRE_BUDGET_S + 10, elapsed


# (c) -- a restart window is a new startup window. The serving cohort's
# watchdog dies with its process at teardown; nothing fires through the
# whole window nor through the next cohort's slow (unarmed) startup; the
# watchdog re-arms at the new readiness and a silence then fires again.
_PARENT_C = """\
import os, signal, subprocess, sys, time

marker = sys.argv[2]
cohort = None

def _on_quit(signum, frame):
    if cohort is not None:
        cohort.kill()
    # Fired before the new cohort's readiness: the disarm contract is broken.
    os._exit(7 if os.path.exists(marker) else 9)

signal.signal(signal.SIGQUIT, _on_quit)

# Serving cohort: armed and feeding. Tear it down the way a restart does --
# the process is killed, and its watchdog must die with it.
ready1 = sys.argv[3]
cohort = subprocess.Popen([sys.executable, sys.argv[1], "serve", ready1])
deadline = time.monotonic() + 15
while not os.path.exists(ready1):
    if time.monotonic() > deadline:
        os._exit(8)
    time.sleep(0.05)
cohort.kill()
cohort.wait()
cohort = None

# Restart window: longer than the watchdog's detection and diagnostic budgets, so
# a watchdog that survived the teardown would land its SIGQUIT here (exit 9).
time.sleep({window})

# Respawned cohort: slow unarmed startup, marker at readiness, then silence.
cohort = subprocess.Popen([sys.executable, sys.argv[1], "restart", marker])
sys.exit(cohort.wait())
"""

_CHILD_C = _CHILD_PRELUDE + """\
mode, marker = sys.argv[1], sys.argv[2]

if mode == "serve":
    # First cohort: readiness, then keep serving (feeding) until killed.
    watchdog = wd.Watchdog.create(
        debug_name="worker-0", watchdog_timeout=TIMEOUT, soft=False)
    watchdog.feed()
    open(marker, "w").close()
    while True:
        watchdog.feed()
        time.sleep(TIMEOUT / 4)

# Respawned cohort: a slow startup, unarmed -- the restart window's weight
# reload. Then readiness (marker + arm), then silence, which must fire.
time.sleep(3 * TIMEOUT)
open(marker, "w").close()
watchdog = wd.Watchdog.create(
    debug_name="worker-0", watchdog_timeout=TIMEOUT, soft=False)
watchdog.feed()
time.sleep(3600)
"""


def test_restart_window_is_disarmed_and_rearms_when_serving_resumes(tmp_path):
    window = FIRE_BUDGET_S
    child = _write(tmp_path, "child_c.py", _CHILD_C)
    parent = _write(tmp_path, "parent_c.py", _PARENT_C, window=window)

    done = _run(
        parent, child, tmp_path / "ready2.marker", tmp_path / "ready1.marker",
        timeout_s=120,
    )

    assert done.returncode == 7, (done.returncode, done.stderr)


# --------------------------------------------------------------------------- #
#  decode-step watchdog: never counts outside a decode loop
# --------------------------------------------------------------------------- #


def _load_watchdog_module():
    spec = importlib.util.spec_from_file_location(
        "batchgen_server_watchdog_inproc", str(WATCHDOG))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_decode_step_watchdog_counts_only_inside_decode_loops(caplog):
    from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine

    wd = _load_watchdog_module()
    engine = WorkerLifecycleEngine()
    # Soft mode: the semantics under test are WHEN it counts, and a hard
    # watchdog would SIGQUIT the pytest process's parent.
    watchdog = wd.Watchdog.create(
        debug_name="decode-0", watchdog_timeout=TIMEOUT, soft=True)

    try:
        with caplog.at_level(logging.ERROR):
            # The production seam: set_decode_watchdog starts it DISABLED, so
            # the whole startup/restart window (and idle serving) is silent
            # for it without a single feed. D5: the engine owns the handle.
            engine.set_decode_watchdog(watchdog=watchdog)
            time.sleep(3 * TIMEOUT)
            assert "decode-0 watchdog timeout" not in caplog.text

            # Inside a decode loop it counts: enabled and then starved, it
            # fires. Enable/disable are worker-side ops that flip the
            # engine-owned handle's own flag (the worker-source ops are
            # covered by tests/worker/test_worker_lifecycle_engine.py).
            assert not watchdog.is_active
            watchdog.set_active(True)
            assert watchdog.is_active
            deadline = time.monotonic() + 3 * TIMEOUT + 30
            while "decode-0 watchdog timeout" not in caplog.text:
                assert time.monotonic() < deadline, caplog.text
                time.sleep(0.05)
    finally:
        # Quiesce the daemon thread's trigger for the rest of the session.
        watchdog.set_active(False)


# --------------------------------------------------------------------------- #
#  the production seam: arming sits at the readiness boundary, one code path
# --------------------------------------------------------------------------- #


def _calls(node, name):
    """Line numbers of every ``name(...)`` or ``*.name(...)`` call."""
    return [
        n.lineno
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and (
            (isinstance(n.func, ast.Attribute) and n.func.attr == name)
            or (isinstance(n.func, ast.Name) and n.func.id == name)
        )
    ]


def _watchdog_creates(node):
    return [
        n.lineno
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "create"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "Watchdog"
    ]


def test_main_loop_arms_both_watchdogs_at_the_readiness_boundary():
    tree = ast.parse(MAIN_LOOP.read_text())
    impl = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "_server_worker_main_impl"
    )

    # One code path: the module's only two Watchdog.create sites are the
    # hang and decode watchdogs inside the worker main impl.
    creates = _watchdog_creates(impl)
    assert len(creates) == 2
    assert sorted(_watchdog_creates(tree)) == sorted(creates)

    (ready,) = _calls(impl, "_signal_local_worker_manager_ready")
    (deploy,) = _calls(impl, "prepare_deployment")
    (probe,) = _calls(impl, "set_cohort_shutdown_probe")
    (set_hang,) = _calls(impl, "set_watchdog")
    (set_decode,) = _calls(impl, "set_decode_watchdog")

    # Not at spawn: nothing is created or attached until the weight load,
    # the all-rank barrier and the ready signal are all behind the cohort.
    barrier_before_ready = max(
        line for line in _calls(impl, "barrier") if line < ready
    )
    assert deploy < barrier_before_ready < ready < min(creates)

    # ...and armed before the serving loop begins, on every respawn (initial
    # start, worker-pool restart, debug-state rewarm all re-run this impl).
    assert max(creates) < probe
    assert ready < set_hang < probe
    assert ready < set_decode < probe


# --------------------------------------------------------------------------- #
#  disable()/__slots__ contract: stub raw backend, no watchdog thread
# --------------------------------------------------------------------------- #


class _StubWatchdogRaw:
    """WatchdogRaw stand-in: same wiring surface, never starts a thread."""

    def __init__(
        self,
        debug_name,
        get_counter,
        is_active,
        watchdog_timeout,
        soft=False,
        dump_info=None,
        diagnostic_timeout=None,
    ):
        self.debug_name = debug_name
        self.get_counter = get_counter
        self.is_active = is_active
        self.watchdog_timeout = watchdog_timeout
        self.soft = soft
        self.dump_info = dump_info
        self.diagnostic_timeout = diagnostic_timeout


def _stubbed_watchdog_module():
    wd = _load_watchdog_module()
    wd.WatchdogRaw = _StubWatchdogRaw
    return wd


def _make_real_watchdog(wd):
    watchdog = wd.Watchdog.create(
        debug_name="worker-0", watchdog_timeout=TIMEOUT, soft=False)
    assert isinstance(watchdog._raw, _StubWatchdogRaw)
    return watchdog


def test_disable_restores_activity_on_normal_exit():
    wd = _stubbed_watchdog_module()
    watchdog = _make_real_watchdog(wd)

    assert watchdog.is_active
    with watchdog.disable():
        assert not watchdog.is_active
        watchdog.feed()  # feeding while disabled is legal
    assert watchdog.is_active


def test_disable_restores_activity_when_the_body_raises():
    wd = _stubbed_watchdog_module()
    watchdog = _make_real_watchdog(wd)

    with pytest.raises(ValueError, match="body failure"):
        with watchdog.disable():
            raise ValueError("body failure")
    assert watchdog.is_active


def test_disable_rejects_entry_while_inactive():
    wd = _stubbed_watchdog_module()
    watchdog = _make_real_watchdog(wd)
    watchdog.set_active(False)

    with pytest.raises(RuntimeError, match="already inactive"):
        with watchdog.disable():
            raise AssertionError("the body must never run")
    assert not watchdog.is_active


def test_disable_rejects_reactivation_inside_the_context():
    wd = _stubbed_watchdog_module()
    watchdog = _make_real_watchdog(wd)

    with pytest.raises(RuntimeError, match="reactivated inside"):
        with watchdog.disable():
            watchdog.set_active(True)


def test_watchdog_instances_reject_stray_attributes():
    wd = _stubbed_watchdog_module()
    real = _make_real_watchdog(wd)
    noop = wd.Watchdog.create(debug_name="worker-0", watchdog_timeout=None)
    assert isinstance(noop, wd._WatchdogNoop)

    for instance in (real, noop):
        with pytest.raises(AttributeError):
            instance.stray_attribute = 1
        assert not hasattr(instance, "__dict__")


# The old guards were ``assert`` statements, stripped under ``python -O``;
# the RuntimeError checks must keep firing there.
_OPT_CHECK = """\
import importlib.util, sys

if __debug__:
    sys.exit(3)  # not running under -O: the check would prove nothing

spec = importlib.util.spec_from_file_location(
    "batchgen_server_watchdog_opt", {watchdog_path!r})
wd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wd)


class _StubRaw:
    def __init__(self, debug_name, get_counter, is_active, watchdog_timeout,
                 soft=False, dump_info=None, diagnostic_timeout=None):
        self.debug_name = debug_name


wd.WatchdogRaw = _StubRaw
watchdog = wd.Watchdog.create(
    debug_name="worker-0", watchdog_timeout={timeout}, soft=False)

watchdog.set_active(False)
try:
    with watchdog.disable():
        pass
except RuntimeError:
    pass
else:
    sys.exit(1)

watchdog.set_active(True)
try:
    with watchdog.disable():
        watchdog.set_active(True)
except RuntimeError:
    pass
else:
    sys.exit(2)

sys.exit(0)
"""


def test_disable_checks_survive_python_O(tmp_path):
    script = _write(tmp_path, "opt_check.py", _OPT_CHECK)

    done = subprocess.run(
        [sys.executable, "-O", str(script)],
        capture_output=True, text=True, timeout=60,
    )

    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr)


# --------------------------------------------------------------------------- #
#  diagnostics cannot prevent a hard watchdog from terminating its parent
# --------------------------------------------------------------------------- #


def _raw_without_thread(wd, monkeypatch, **kwargs):
    # Only suppress the perpetual watchdog loop; diagnostic threads remain real.
    with monkeypatch.context() as patch:
        patch.setattr(wd.threading.Thread, "start", lambda self: None)
        raw = wd.WatchdogRaw(
            "bounded", lambda: 0, lambda: True,
            kwargs.pop("watchdog_timeout", 0.02), **kwargs,
        )
    raw.parent_process = Mock()
    return raw


def _assert_sigquit_bounded(raw):
    errors = []

    def run():
        try:
            raw._watchdog_once()
        except BaseException as exc:
            errors.append(exc)

    # A regression must fail the test within a second, not hang pytest itself.
    runner = threading.Thread(target=run, daemon=True)
    started = time.monotonic()
    runner.start()
    runner.join(timeout=0.9)
    assert not runner.is_alive(), "watchdog failed to terminate within its budget"
    assert time.monotonic() - started < 1.0
    assert not errors, errors
    raw.parent_process.send_signal.assert_called_once_with(signal.SIGQUIT)


@pytest.mark.parametrize("failure", [
    None,
    subprocess.TimeoutExpired("py-spy", 0.03),
    FileNotFoundError("py-spy missing"),
    subprocess.CalledProcessError(1, "py-spy", stderr="permission denied"),
    RuntimeError("pyspy exploded"),
])
def test_pyspy_uses_direct_argv_and_bounded_subprocess(monkeypatch, caplog, failure):
    wd = _load_watchdog_module()
    monkeypatch.setattr(wd.psutil, "Process", Mock(return_value=SimpleNamespace(pid=123)))
    run = Mock(return_value=SimpleNamespace(stdout="stack trace"), side_effect=failure)
    monkeypatch.setattr(wd.subprocess, "run", run)

    with caplog.at_level(logging.ERROR):
        wd.pyspy_dump_schedulers(timeout=0.03)

    run.assert_called_once_with(
        ["py-spy", "dump", "--native", "--pid", "123"],
        shell=False, capture_output=True, text=True, check=True, timeout=0.03,
    )
    assert caplog.records
    assert all(record.levelno == logging.ERROR for record in caplog.records)
    assert (str(failure) if failure else "stack trace") in caplog.text or (
        isinstance(failure, subprocess.CalledProcessError)
        and failure.stderr in caplog.text
    )


@pytest.mark.parametrize("diagnostic", ["pyspy_dump_schedulers", "dump_info", "both"])
@pytest.mark.parametrize("failure", ["hang", "raise"])
def test_diagnostic_failure_cannot_block_sigquit(monkeypatch, caplog, diagnostic, failure):
    wd = _load_watchdog_module()
    release = threading.Event()
    diagnostic_threads = []

    def broken():
        diagnostic_threads.append(threading.current_thread())
        if failure == "raise":
            raise RuntimeError("pyspy exploded" if diagnostic == "pyspy_dump_schedulers"
                               else "dump_info exploded")
        release.wait()  # No timeout: only test cleanup can release this diagnostic.

    monkeypatch.setattr(
        wd, "pyspy_dump_schedulers",
        broken if diagnostic in ("pyspy_dump_schedulers", "both") else lambda: None,
    )
    raw = _raw_without_thread(
        wd, monkeypatch, diagnostic_timeout=0.03,
        dump_info=broken if diagnostic in ("dump_info", "both") else None,
    )
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        time.sleep(seconds)

    monkeypatch.setattr(wd, "time", SimpleNamespace(
        perf_counter=time.perf_counter, sleep=sleep,
    ))
    try:
        with caplog.at_level(logging.ERROR):
            _assert_sigquit_bounded(raw)
        assert diagnostic_threads
        assert all(thread.daemon for thread in diagnostic_threads)
        assert all(thread.name.startswith("watchdog-diag-") for thread in diagnostic_threads)
        if failure == "hang":
            assert any(thread.is_alive() for thread in raw._active_diag_threads.values())
        else:
            assert "exploded" in caplog.text
        # Polling sleeps use timeout / 2; only the termination grace uses timeout.
        assert (raw.watchdog_timeout in sleeps) == (failure == "raise")
    finally:
        release.set()
        for thread in diagnostic_threads:
            thread.join(timeout=1)


@pytest.mark.parametrize("value", [
    float("nan"), float("inf"), float("-inf"), 0, -1, True, False, "0.1",
])
@pytest.mark.parametrize("factory", ["raw", "create", "real", "disabled", "pyspy", "runner"])
def test_diagnostic_timeout_rejected_before_side_effects(monkeypatch, factory, value):
    wd = _load_watchdog_module()
    thread = Mock(side_effect=AssertionError("thread created before validation"))
    run = Mock(side_effect=AssertionError("subprocess started before validation"))
    monkeypatch.setattr(wd.threading, "Thread", thread)
    monkeypatch.setattr(wd.subprocess, "run", run)
    field = "timeout" if factory in ("pyspy", "runner") else "diagnostic_timeout"
    with pytest.raises(ValueError, match=field):
        if factory == "raw":
            wd.WatchdogRaw("invalid", lambda: 0, lambda: True, 1,
                           diagnostic_timeout=value)
        elif factory == "pyspy":
            wd.pyspy_dump_schedulers(timeout=value)
        elif factory == "runner":
            wd._run_bounded_diagnostic("invalid", "test", lambda: None, timeout=value)
        else:
            create = wd._WatchdogReal if factory == "real" else wd.Watchdog.create
            create("invalid", None if factory == "disabled" else 1,
                   diagnostic_timeout=value)
    thread.assert_not_called()
    run.assert_not_called()


@pytest.mark.parametrize("watchdog_timeout,diagnostic_timeout,expected", [
    (0.02, None, 0.02), (30, None, 5.0), (0.02, 0.1, 0.1),
])
@pytest.mark.parametrize("factory", ["raw", "create", "real"])
def test_diagnostic_budget_defaults_and_forwarding(
    monkeypatch, factory, watchdog_timeout, diagnostic_timeout, expected,
):
    wd = _load_watchdog_module()
    monkeypatch.setattr(wd.threading.Thread, "start", lambda self: None)
    dump = lambda: "debug info"
    if factory == "raw":
        raw = wd.WatchdogRaw("budget", lambda: 0, lambda: True,
                             watchdog_timeout, True, dump,
                             diagnostic_timeout=diagnostic_timeout)
    else:
        create = wd.Watchdog.create if factory == "create" else wd._WatchdogReal
        raw = create("budget", watchdog_timeout, True, 0, dump,
                     diagnostic_timeout=diagnostic_timeout)._raw
    assert raw.diagnostic_timeout == expected
    assert isinstance(raw.diagnostic_timeout, float)
    assert raw.dump_info is dump
    assert raw.soft


@pytest.mark.parametrize("accepts_timeout", [False, True])
def test_pyspy_internal_typeerror_is_logged_without_retry(monkeypatch, caplog, accepts_timeout):
    wd = _load_watchdog_module()
    calls = []

    def with_timeout(*, timeout):
        calls.append(timeout)
        raise TypeError("inside pyspy")

    def without_timeout():
        calls.append(None)
        raise TypeError("inside pyspy")

    monkeypatch.setattr(wd, "pyspy_dump_schedulers",
                        with_timeout if accepts_timeout else without_timeout)
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=0.03)
    with caplog.at_level(logging.ERROR):
        _assert_sigquit_bounded(raw)
    assert calls == [0.03 if accepts_timeout else None]
    assert "inside pyspy" in caplog.text


@pytest.mark.parametrize("watchdog_timeout,grace", [(0.02, 0.02), (30, 5.0)])
def test_successful_diagnostics_log_result_and_keep_capped_grace(
    monkeypatch, caplog, watchdog_timeout, grace,
):
    wd = _load_watchdog_module()
    raw = _raw_without_thread(wd, monkeypatch, watchdog_timeout=watchdog_timeout,
                              dump_info=lambda: "saved diagnostic info")
    pyspy = Mock()
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", pyspy)
    sleep = Mock()
    monkeypatch.setattr(wd, "time", SimpleNamespace(
        perf_counter=iter([0, watchdog_timeout + 1]).__next__, sleep=sleep,
    ))
    with caplog.at_level(logging.ERROR):
        raw._watchdog_once()
    pyspy.assert_called_once_with(timeout=raw.diagnostic_timeout)
    assert "saved diagnostic info" in caplog.text
    sleep.assert_called_once_with(grace)
    raw.parent_process.send_signal.assert_called_once_with(signal.SIGQUIT)


@pytest.mark.parametrize("failure", ["logger", "stderr", "stdout", "grace"])
def test_reporting_or_grace_failure_still_sends_sigquit(monkeypatch, failure):
    wd = _load_watchdog_module()
    raw = _raw_without_thread(wd, monkeypatch)
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    sleep = Mock(side_effect=RuntimeError("grace failed") if failure == "grace" else None)
    monkeypatch.setattr(wd, "time", SimpleNamespace(
        perf_counter=iter([0, 1]).__next__, sleep=sleep,
    ))
    if failure == "logger":
        monkeypatch.setattr(wd, "logger", Mock(error=Mock(side_effect=RuntimeError("log failed"))))
    elif failure in ("stderr", "stdout"):
        streams = SimpleNamespace(stderr=Mock(), stdout=Mock())
        getattr(streams, failure).flush.side_effect = ValueError("closed stream")
        monkeypatch.setattr(wd, "sys", streams)
    if failure == "grace":
        with pytest.raises(RuntimeError, match="failed"):
            raw._watchdog_once()
    else:
        raw._watchdog_once()
        if failure in ("stderr", "stdout"):
            streams.stderr.flush.assert_called_once_with()
            streams.stdout.flush.assert_called_once_with()
    raw.parent_process.send_signal.assert_called_once_with(signal.SIGQUIT)


@pytest.mark.parametrize("soft", [False, True])
def test_soft_watchdog_and_already_exited_parent(monkeypatch, soft):
    wd = _load_watchdog_module()
    raw = _raw_without_thread(wd, monkeypatch, soft=soft)
    raw.parent_process.send_signal.side_effect = wd.psutil.NoSuchProcess(123)
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    sleep = Mock()
    monkeypatch.setattr(wd, "time", SimpleNamespace(
        perf_counter=iter([0, 1]).__next__, sleep=sleep,
    ))
    raw._watchdog_once()
    if soft:
        sleep.assert_not_called()
        raw.parent_process.send_signal.assert_not_called()
    else:
        raw.parent_process.send_signal.assert_called_once_with(signal.SIGQUIT)


@pytest.mark.parametrize("lock_owner", ["other_thread", "diagnostic_thread"])
@pytest.mark.parametrize("dump_raises", [False, True])
def test_real_logging_handler_lock_cannot_block_sigquit(
    monkeypatch, lock_owner, dump_raises,
):
    wd = _load_watchdog_module()
    held = threading.Event()
    release = threading.Event()

    class StuckHandler(logging.StreamHandler):
        def emit(self, record):
            # Handler.handle() already acquired the real Handler RLock.
            held.set()
            release.wait()
            super().emit(record)

    handler_type = StuckHandler if lock_owner == "diagnostic_thread" else logging.StreamHandler
    handler = handler_type(io.StringIO())
    test_logger = logging.Logger("watchdog-lock", level=logging.ERROR)
    test_logger.addHandler(handler)
    monkeypatch.setattr(wd, "logger", test_logger)

    def hold_lock():
        with handler.lock:
            held.set()
            release.wait()

    def dump_info():
        if dump_raises:
            raise RuntimeError("diagnostic failed with the handler locked")
        return "diagnostic output"

    holder = None
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=0.03, dump_info=dump_info)
    # The second diagnostic must contend with the first on the SAME handler.
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: test_logger.error("pyspy output"))
    try:
        if lock_owner == "other_thread":
            holder = threading.Thread(target=hold_lock, daemon=True)
            holder.start()
            assert held.wait(timeout=1)
        _assert_sigquit_bounded(raw)
        assert held.is_set()
        assert not release.is_set()
        acquired = handler.lock.acquire(blocking=False)
        if acquired:
            handler.lock.release()
        assert not acquired, "SIGQUIT must arrive while the real handler lock is held"
        assert len(raw._active_diag_threads) == 2
        assert all(thread.is_alive() for thread in raw._active_diag_threads.values())
    finally:
        release.set()
        threads = list(raw._active_diag_threads.values())
        if holder is not None:
            threads.append(holder)
        for thread in threads:
            thread.join(timeout=1)
            assert not thread.is_alive()
        handler.close()


@pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
def test_real_full_pipe_flush_cannot_block_sigquit(monkeypatch, stream_name):
    wd = _load_watchdog_module()
    read_fd, write_fd = os.pipe()
    write_started = threading.Event()
    write_finished = threading.Event()

    class ObservedFileIO(io.FileIO):
        def write(self, data):
            write_started.set()
            result = super().write(data)  # A real blocking write to the full pipe.
            write_finished.set()
            return result

    os.set_blocking(write_fd, False)
    for chunk in (b"x" * 4096, b"x"):
        while True:
            try:
                os.write(write_fd, chunk)
            except BlockingIOError:
                break
    os.set_blocking(write_fd, True)
    stream = io.TextIOWrapper(io.BufferedWriter(ObservedFileIO(write_fd, "w")))
    stream.write("buffered watchdog output")
    assert not write_started.is_set(), "the bytes must remain buffered until flush"
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=0.03)
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    # Keep the logger independent of the deliberately blocked standard stream.
    test_logger = logging.Logger("watchdog-pipe", level=logging.ERROR)
    handler = logging.StreamHandler(io.StringIO())
    test_logger.addHandler(handler)
    monkeypatch.setattr(wd, "logger", test_logger)

    def drain():
        while os.read(read_fd, 65536):
            pass

    try:
        with monkeypatch.context() as patch:
            patch.setattr(sys, stream_name, stream)
            _assert_sigquit_bounded(raw)
            assert write_started.is_set()
            assert not write_finished.is_set(), "flush must still be blocked when SIGQUIT arrives"
            assert raw._active_diag_threads["timeout_report"].is_alive()
    finally:
        # Only now drain the pipe so the daemon can finish its actual os.write.
        drainer = threading.Thread(target=drain, daemon=True)
        drainer.start()
        try:
            for thread in raw._active_diag_threads.values():
                thread.join(timeout=1)
                assert not thread.is_alive()
            stream.close()
            drainer.join(timeout=1)
            assert not drainer.is_alive()
        finally:
            os.close(read_fd)
            handler.close()


def test_production_shutdown_handler_unwinds_under_real_sigquit_with_logging_locked():
    # Load the actual nested function without importing the GPU/HTTP stack.
    # os._exit avoids logging.shutdown() at interpreter exit: this test proves
    # the handler's unwind, not the subsequent HTTP teardown's logging policy.
    script = r'''
import ast
import logging
import os
import signal
import sys
import threading
import time
from pathlib import Path

tree = ast.parse(Path(sys.argv[1]).read_text())
launch = next(node for node in tree.body
              if isinstance(node, ast.FunctionDef) and node.name == "launch_server")
handler_node = next(node for node in launch.body
                    if isinstance(node, ast.FunctionDef) and node.name == "shutdown_handler")
wrapper = ast.parse("""
def exercise():
    shutdown_requested = False
    shutdown_signal_name = None
    def placeholder():
        pass
    signal.signal(signal.SIGQUIT, shutdown_handler)
    started = time.monotonic()
    try:
        os.kill(os.getpid(), signal.SIGQUIT)
    except KeyboardInterrupt:
        assert shutdown_requested is True
        assert shutdown_signal_name == "SIGQUIT"
        assert time.monotonic() - started < 1.0
        assert held.is_set() and holder.is_alive()
        os._exit(0)
    os._exit(4)
""")
wrapper.body[0].body[2] = handler_node
ast.fix_missing_locations(wrapper)
logger = logging.getLogger("production-shutdown-handler")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
logger.addHandler(handler)
logging.getLogger("uvicorn.error").addHandler(handler)
logging.getLogger("uvicorn.error").setLevel(logging.INFO)
held = threading.Event()

def hold_lock():
    with handler.lock:
        held.set()
        threading.Event().wait()  # Never released; only process exit ends it.

holder = threading.Thread(target=hold_lock, daemon=True)
holder.start()
assert held.wait(timeout=1)
exec(compile(wrapper, sys.argv[1], "exec"))
exercise()
'''
    started = time.monotonic()
    done = subprocess.run(
        [sys.executable, "-c", script, str(HTTP_SERVER)],
        capture_output=True, text=True, timeout=2,
    )
    assert time.monotonic() - started < 2
    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr)


@pytest.mark.parametrize("hung_label", ["dump_info", "pyspy_dump_schedulers", "timeout_report", "both"])
def test_soft_watchdog_repeated_timeouts_do_not_leak_diagnostic_threads(monkeypatch, hung_label):
    wd = _load_watchdog_module()
    release = threading.Event()
    entered = []

    def hang(label):
        entered.append(threading.current_thread())
        release.wait()

    dump = (lambda: hang("dump_info")) if hung_label in ("dump_info", "both") else None
    pyspy = (lambda: hang("pyspy_dump_schedulers")) if hung_label in (
        "pyspy_dump_schedulers", "both",
    ) else lambda: None
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", pyspy)
    if hung_label == "timeout_report":
        monkeypatch.setattr(wd, "logger", Mock(error=lambda *args: hang("timeout_report")))
    raw = _raw_without_thread(wd, monkeypatch, soft=True, diagnostic_timeout=0.02, dump_info=dump)
    expected = 2 if hung_label == "both" else 1
    try:
        for _ in range(6):
            raw._watchdog_once()
            assert len(entered) == expected
            assert all(thread.is_alive() and thread.daemon for thread in entered)
            assert sum(thread.is_alive() for thread in raw._active_diag_threads.values()) == expected
            assert len(raw._active_diag_threads) <= 2
        raw.parent_process.send_signal.assert_not_called()
    finally:
        release.set()
        for thread in raw._active_diag_threads.values():
            thread.join(timeout=1)
            assert not thread.is_alive()


def test_diagnostic_thread_registry_caps_skips_and_prunes(monkeypatch):
    wd = _load_watchdog_module()
    release = threading.Event()
    active = {}
    skipped = Mock(side_effect=AssertionError("skipped diagnostic ran"))
    try:
        for label in ("first", "second"):
            assert wd._run_bounded_diagnostic(
                "cap", label, release.wait, timeout=0.02, active_threads=active,
            ) == (None, True)
        original = dict(active)
        for label in ("first", "third"):
            assert wd._run_bounded_diagnostic(
                "cap", label, skipped, timeout=0.02, active_threads=active,
            ) == (None, True)
        assert active == original
        skipped.assert_not_called()
    finally:
        release.set()
        for thread in active.values():
            thread.join(timeout=1)
            assert not thread.is_alive()
    assert wd._run_bounded_diagnostic(
        "cap", "recovered", lambda: "ok", timeout=0.1, active_threads=active,
    ) == ("ok", False)
    assert set(active) == {"recovered"}


@pytest.mark.parametrize("failure", ["access_denied", "os_error"])
def test_parent_signal_failure_terminates_current_worker(monkeypatch, failure):
    wd = _load_watchdog_module()
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=0.03)
    raw.parent_process.send_signal.side_effect = (
        wd.psutil.AccessDenied(123) if failure == "access_denied" else OSError("parent inaccessible")
    )
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    kill = Mock()
    monkeypatch.setattr(wd.os, "kill", kill)
    _assert_sigquit_bounded(raw)
    kill.assert_called_once_with(os.getpid(), signal.SIGQUIT)


def test_pyspy_subprocess_timeout_finishes_within_outer_join_epsilon(monkeypatch, caplog):
    wd = _load_watchdog_module()
    budget = 0.2
    inner_finished = threading.Event()

    def subprocess_timeout(*args, timeout, **kwargs):
        time.sleep(timeout)
        inner_finished.set()
        raise subprocess.TimeoutExpired(args[0], timeout)

    run = Mock(side_effect=subprocess_timeout)
    monkeypatch.setattr(wd.subprocess, "run", run)
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=budget)
    real_runner = wd._run_bounded_diagnostic
    outcomes = {}

    def observe(debug_name, label, fn, *, timeout, active_threads=None):
        result = real_runner(debug_name, label, fn, timeout=timeout, active_threads=active_threads)
        outcomes[label] = (timeout, result[1], inner_finished.is_set())
        return result

    monkeypatch.setattr(wd, "_run_bounded_diagnostic", observe)
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        time.sleep(seconds)

    monkeypatch.setattr(wd, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=sleep))
    with caplog.at_level(logging.ERROR):
        _assert_sigquit_bounded(raw)
    assert run.call_args.kwargs["timeout"] == budget
    assert outcomes["pyspy_dump_schedulers"] == (budget + min(0.5, budget * 0.25), False, True)
    assert "Pyspy dump timed out" in caplog.text
    assert raw.watchdog_timeout in sleeps, "normal inner timeout must retain the termination grace"
