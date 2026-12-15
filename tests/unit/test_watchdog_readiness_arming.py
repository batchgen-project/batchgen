"""The worker hang watchdog arms at the READINESS boundary, never at spawn.

A real 4-node start was killed DURING weight load by ``worker-N watchdog
timeout (watchdog_timeout=300.0, soft=False)``: weight loading legitimately
exceeds the timeout with no heartbeats, and startup already has its own
independent guards (the server-side startup-phase watchdog, the
--startup-timeout whole-startup deadline, the restart coordinator's peer
heartbeats). The hang watchdog's job is the SERVING phase only.

Behaviour contract, run against the REAL batchgen/contracts/watchdog.py with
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
import asyncio
import gc
import importlib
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
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]
MAIN_LOOP = ROOT / "batchgen" / "worker" / "engine" / "server_worker_main_loop.py"
WATCHDOG = ROOT / "batchgen" / "contracts" / "watchdog.py"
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
    "batchgen_contracts_watchdog", {watchdog_path!r})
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
        "batchgen_contracts_watchdog_inproc", str(WATCHDOG))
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


@pytest.mark.parametrize("body_raises", [False, True])
def test_disable_rearms_real_monitor_after_long_silence(monkeypatch, body_raises):
    wd = _load_watchdog_module()
    parent = Mock()
    monkeypatch.setattr(wd.psutil, "Process", lambda: SimpleNamespace(parent=lambda: parent))
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    # Remove diagnostic grace so a stale re-arm fires inside the observation
    # window, rather than concealing the defect until another timeout passes.
    monkeypatch.setattr(wd, "DEFAULT_TERMINATION_GRACE_S", 0)
    stop = threading.Event()
    polling = threading.Event()
    monitor = []

    class StopMonitor(BaseException):
        pass

    def sleep(seconds):
        polling.set()
        if stop.wait(seconds):
            raise StopMonitor()

    def run(raw):
        monitor.append(threading.current_thread())
        try:
            raw._watchdog_once()
        except StopMonitor:
            pass

    monkeypatch.setattr(wd, "time", SimpleNamespace(perf_counter=time.perf_counter, sleep=sleep))
    monkeypatch.setattr(wd.WatchdogRaw, "_watchdog_thread", run)
    watchdog = wd.Watchdog.create("rearm", TIMEOUT)
    try:
        assert polling.wait(timeout=1)
        try:
            with watchdog.disable():
                time.sleep(1.5 * TIMEOUT)
                parent.send_signal.assert_not_called()
                if body_raises:
                    raise ValueError("body failure")
        except ValueError:
            assert body_raises
        assert watchdog.is_active
        time.sleep(0.75 * TIMEOUT)
        parent.send_signal.assert_not_called()
    finally:
        stop.set()
        for thread in monitor:
            thread.join(timeout=1)
            assert not thread.is_alive()


def test_set_active_feeds_before_publishing_activity():
    wd = _stubbed_watchdog_module()

    class ObservedWatchdog(wd._WatchdogReal):
        def feed(self):
            assert not self.is_active
            super().feed()
            assert not self.is_active

    watchdog = ObservedWatchdog("activation-order", TIMEOUT)
    watchdog.set_active(False)
    previous = watchdog._counter
    watchdog.set_active(True)
    assert watchdog._counter == previous + 1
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
    "batchgen_contracts_watchdog_opt", {watchdog_path!r})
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
    kill = Mock()
    monkeypatch.setattr(wd.os, "kill", kill)
    monkeypatch.setattr(wd, "pyspy_dump_schedulers", lambda: None)
    sleep = Mock()
    monkeypatch.setattr(wd, "time", SimpleNamespace(
        perf_counter=iter([0, 1]).__next__, sleep=sleep,
    ))
    raw._watchdog_once()
    if soft:
        sleep.assert_not_called()
        raw.parent_process.send_signal.assert_not_called()
        kill.assert_not_called()
    else:
        raw.parent_process.send_signal.assert_called_once_with(signal.SIGQUIT)
        kill.assert_called_once_with(os.getpid(), signal.SIGQUIT)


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
record_node = next(node for node in launch.body
                   if isinstance(node, ast.FunctionDef) and node.name == "_record_shutdown_signal")
wrapper = ast.parse("""
def exercise():
    shutdown_requested = False
    shutdown_signal_name = None
    shutdown_signum = 0
    shutdown_monotonic = 0.0
    def placeholder():
        pass
    signal.signal(signal.SIGQUIT, shutdown_handler)
    started = time.monotonic()
    try:
        os.kill(os.getpid(), signal.SIGQUIT)
    except KeyboardInterrupt:
        assert shutdown_requested is True
        assert shutdown_signal_name == "SIGQUIT"
        assert shutdown_signum == signal.SIGQUIT
        assert started <= shutdown_monotonic <= time.monotonic()
        assert time.monotonic() - started < 1.0
        assert held.is_set() and holder.is_alive()
        os._exit(0)
    os._exit(4)
""")
wrapper.body[0].body[4:5] = [record_node, handler_node]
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


def _load_http_server_module(monkeypatch):
    """Import the entire production HTTP module with CPU-only collaborators.

    FastAPI, uvicorn, logging and the actual create_app/lifespan/launch_server
    remain real. Only model/worker/scheduler wiring and storage are replaced.
    """
    from fastapi.dependencies import utils

    # File-upload routes are registered but never exercised here; the optional
    # multipart parser is unrelated to lifespan and may be absent on CPU CI.
    monkeypatch.setattr(utils, "ensure_multipart_is_installed", lambda: None)
    package = ModuleType("batchgen.server")
    package.__path__ = [str(HTTP_SERVER.parent)]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    # Restore even modules imported as a consequence of loading http_server.
    for name in ("http_server", "health", "io_struct", "restart_coordinator"):
        dotted = f"batchgen.server.{name}"
        monkeypatch.setitem(sys.modules, dotted, None)
        del sys.modules[dotted]

    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    stub("batchgen.config.model_registry", CONFIG_REGISTRY={"test": object()},
         DEBUG_KEY_REGISTRY=SimpleNamespace(empty=None),
         detect_model_type_from_identifier=lambda _: "test")
    stub("batchgen.server.batch_scheduler", BatchScheduler=Mock, parse_batch_file=Mock())
    stub("batchgen.server.worker_manager", WorkerManager=Mock,
         WorkerExitState=lambda: Mock(is_failed=lambda: False))
    stub("batchgen.server.server_args", ServerArgs=SimpleNamespace,
         validate_shared_runtime_capability=lambda _: None)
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


@pytest.mark.parametrize("kind", ["object", "intsubclass", "huge_positive", "huge_negative", "status_3"])
def test_launch_server_normalizes_payload_and_shutdown_escalation(http_server, monkeypatch, kind):
    calls = []

    class ExitMeta(type):
        def __eq__(cls, other):
            calls.append("metaclass.__eq__")
            raise AssertionError("must not compare the payload's type")

    class Payload(int if kind == "intsubclass" else object, metaclass=ExitMeta):
        def __int__(self):
            calls.append("payload.__int__")
            raise AssertionError("must not convert an exit payload")

        def __bool__(self):
            calls.append("payload.__bool__")
            raise AssertionError("must not call __bool__")

    payload = {"huge_positive": 1 << 100, "huge_negative": -(1 << 100),
               "status_3": 3}.get(kind, Payload())
    expected = 3 if kind == "status_3" else 1

    def run():
        raise SystemExit(payload)

    server = SimpleNamespace(run=run, handle_exit=Mock())
    threads = Mock()
    finalizer = Mock()
    monkeypatch.setattr(http_server, "create_app", lambda *args: SimpleNamespace(state=SimpleNamespace()))
    monkeypatch.setattr(http_server.uvicorn, "Config", Mock())
    monkeypatch.setattr(http_server.uvicorn, "Server", lambda _: server)
    monkeypatch.setattr(http_server, "_emit_shutdown_log", lambda *args: None)
    monkeypatch.setattr(http_server, "last_recorded_exit_code", lambda: None)
    monkeypatch.setattr(http_server, "install_bounded_exit_finalizer", finalizer)
    monkeypatch.setattr(threading, "Thread", threads)
    monkeypatch.setattr(signal, "signal", Mock())
    args = SimpleNamespace(startup_timeout=None, listen_ip="127.0.0.1", listen_port=0)
    with pytest.raises(SystemExit) as raised:
        http_server.launch_server(args)
    assert raised.value.code is payload
    assert calls == []
    resolved = finalizer.call_args.kwargs["exit_code_resolver"]()
    assert type(resolved) is int and resolved == expected

    # Exercise the guard even if the resolver returns an unnormalized payload.
    monkeypatch.setattr(http_server, "last_recorded_exit_code", lambda: payload)
    monkeypatch.setattr(http_server, "_SHUTDOWN_HARD_EXIT_TIMEOUT_S", 0)
    monkeypatch.setattr(http_server, "_SHUTDOWN_ESCALATION_POLL_S", 0)

    def exit_(code):
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", exit_)
    with pytest.raises(SystemExit) as escalated:
        threads.call_args.kwargs["target"]()
    assert type(escalated.value.code) is int
    assert escalated.value.code == expected
    assert calls == []


def test_lifespan_retains_real_storage_ownership_after_gc(http_server, monkeypatch, tmp_path):
    monkeypatch.delitem(sys.modules, "batchgen.server.storage")
    storage_module = importlib.import_module("batchgen.server.storage")
    monkeypatch.setattr(http_server, "StorageManager", storage_module.StorageManager)
    monkeypatch.setattr(http_server, "WorkerManager", Mock(return_value=Mock()))
    scheduler = Mock(
        start=AsyncMock(), stop=AsyncMock(), wait_for_deployment=AsyncMock(),
        max_model_len=128,
    )
    monkeypatch.setattr(http_server, "BatchScheduler", Mock(return_value=scheduler))
    args = SimpleNamespace(
        storage_path=tmp_path, node_rank=0, incremental_output_dir=None,
        prefix_cache_debug_stats=False, model="test",
    )
    app = http_server.create_app(args)

    async def exercise():
        async with app.router.lifespan_context(app):
            gc.collect()
            assert isinstance(app.state.storage, storage_module.StorageManager)
            assert http_server.BatchScheduler.call_args.args[0] is app.state.storage
            contender = storage_module.StorageManager(tmp_path)
            with pytest.raises(RuntimeError, match="owned by a live server process"):
                contender.acquire_storage_ownership()

    try:
        asyncio.run(exercise())
    finally:
        storage = getattr(app.state, "storage", None)
        handle = getattr(storage, "_owner_lock_handle", None)
        if handle is not None:
            handle.close()


def test_shutdown_log_threads_are_bounded_under_concurrent_calls(http_server):
    release = threading.Event()
    callers_ready = threading.Barrier(9)
    entered = []
    results = []

    def hang():
        entered.append(threading.current_thread())
        release.wait()

    def emit():
        callers_ready.wait(timeout=2)
        results.append(http_server._emit_shutdown_log(hang, timeout=0.03))

    callers = [threading.Thread(target=emit) for _ in range(8)]
    try:
        for thread in callers:
            thread.start()
        callers_ready.wait(timeout=2)
        for thread in callers:
            thread.join(timeout=1)
            assert not thread.is_alive()
        assert results == [False] * len(callers)
        # Fill any slot skipped because the registry was concurrently busy.
        for _ in range(2):
            assert not http_server._emit_shutdown_log(hang, timeout=0.03)
        assert len(entered) == 2
        assert all(thread.daemon and thread.is_alive() for thread in entered)
        skipped = Mock()
        assert not http_server._emit_shutdown_log(skipped, timeout=0.03)
        skipped.assert_not_called()
    finally:
        release.set()
        for thread in [*callers, *http_server._shutdown_log_threads]:
            thread.join(timeout=1)
            assert not thread.is_alive()
    recovered = Mock()
    assert http_server._emit_shutdown_log(recovered, timeout=0.1)
    recovered.assert_called_once_with()
    assert len(http_server._shutdown_log_threads) == 1


@pytest.mark.parametrize("failure", ["callback", "thread_start", "registry_lock"])
def test_shutdown_log_failures_cannot_escape_or_block(http_server, monkeypatch, failure):
    def fail(*args):
        raise SystemExit("broken log sink")

    if failure == "callback":
        assert http_server._emit_shutdown_log(fail, timeout=0.1)
    elif failure == "thread_start":
        monkeypatch.setattr(http_server.threading.Thread, "start", fail)
        assert not http_server._emit_shutdown_log(lambda: None, timeout=0.1)
        assert http_server._shutdown_log_lock.acquire(blocking=False)
        http_server._shutdown_log_lock.release()
    else:
        with http_server._shutdown_log_lock:
            skipped = Mock()
            assert not http_server._emit_shutdown_log(skipped, timeout=0.1)
            skipped.assert_not_called()


def test_entrypoint_exit_logging_is_bounded_without_eventlog(monkeypatch):
    import eventlog_testutil as tu
    process = tu.import_under_stub_packages("batchgen.eventlog.process")
    logger = logging.Logger("entrypoint-fallback", logging.INFO)
    handler = logging.StreamHandler(io.StringIO())
    logger.addHandler(handler)
    held, release = threading.Event(), threading.Event()

    def hold():
        with handler.lock:
            held.set()
            release.wait()

    holder = threading.Thread(target=hold, daemon=True)
    holder.start()
    assert held.wait(timeout=1)
    monkeypatch.setattr(process.logging, "log", logger.log)
    try:
        started = time.monotonic()
        assert not process.log_bounded(logging.ERROR, "server error: %s", "failure")
        assert time.monotonic() - started < 1
        assert holder.is_alive()
    finally:
        release.set()
        holder.join(timeout=1)


_LAUNCH_SHUTDOWN_SCRIPT = r'''
import ast
import atexit
import asyncio
import io
import logging
import os
import runpy
import signal
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

test_file, marker_dir, sink, wedge, port, failed, candidate = sys.argv[1:]
markers = Path(marker_dir)
namespace = runpy.run_path(test_file)
patch = pytest.MonkeyPatch()
http = namespace["_load_http_server_module"](patch)
from batchgen.eventlog import process
import batchgen.eventlog as eventlog


def record(name):
    (markers / name).write_text("done")


# This runs after the production atexit callback only on natural CPython exit.
atexit.register(lambda: record("natural_exit"))


def fill_pipe(fd):
    os.set_blocking(fd, False)
    try:
        for chunk in (b"x" * 4096, b"x"):
            while True:
                try:
                    os.write(fd, chunk)
                except BlockingIOError:
                    break
    finally:
        os.set_blocking(fd, True)


held = threading.Event()
holder = None


def wedge_logging():
    global holder, handler
    if sink == "lock":
        handler = logging.StreamHandler(io.StringIO())

        def hold():
            with handler.lock:
                held.set()
                threading.Event().wait()  # Never released, including at exit.

        holder = threading.Thread(target=hold, daemon=True)
        holder.start()
        assert held.wait(timeout=1)
    else:
        read_fd, write_fd = os.pipe()
        fill_pipe(write_fd)
        # Keep the reader alive without draining it, through interpreter exit.
        handler = logging.Handler()
        handler.read_fd = read_fd

        def emit(record):
            held.set()
            os.write(write_fd, b"shutdown log")
            raise AssertionError("the full pipe must never be drained")

        handler.emit = emit
    # Exercise BatchGen's bounded diagnostics and the global logging.shutdown
    # registry. Uvicorn's own synchronous logs are a separate guard case.
    logs = (http.logger, logging.getLogger("uvicorn.error")) if wedge == "uvicorn" else (http.logger,)
    for log in logs:
        log.setLevel(logging.INFO)
        log.addHandler(handler)


async def stop_scheduler():
    record("scheduler")
    if wedge == "scheduler":
        threading.Event().wait()
    if sink in ("lock", "full_pipe"):
        wedge_logging()


def stop_worker():
    record("worker")
    if wedge == "startup_race":
        # Teardown must cancel the startup watchdog before this slow cleanup.
        time.sleep(0.4)
        record("slow-teardown-finished")
    if wedge in ("worker", "startup_worker"):
        threading.Event().wait()


scheduler = Mock(start=AsyncMock(), wait_for_deployment=AsyncMock(),
                 stop=AsyncMock(side_effect=stop_scheduler), max_model_len=128)
if wedge in ("startup", "startup_worker", "startup_race"):
    scheduler.start.side_effect = RuntimeError("startup failed")
worker = Mock(stop=Mock(side_effect=stop_worker))
http.BatchScheduler = Mock(return_value=scheduler)
http.WorkerManager = Mock(return_value=worker)
http.StorageManager = Mock(return_value=Mock(fail_orphaned_batches=lambda _: []))
if failed == "yes":
    http.WorkerExitState = lambda: SimpleNamespace(is_failed=lambda: True, reason="worker failed")
args = SimpleNamespace(startup_timeout=None, listen_ip="127.0.0.1", listen_port=int(port),
                       storage_path=str(markers), node_rank=0, incremental_output_dir=None,
                       prefix_cache_debug_stats=False, model="test", watchdog_timeout=None)
if wedge == "startup_race":
    args.startup_timeout = 0.2
elif sink in ("ready_lock", "ready_pipe"):
    args.startup_timeout = 2
if sink in ("stdio", "eventlog"):
    eventlog.configure("server", node=0, run_id="a" * 32, run_started_at=time.time(),
                       log_dir=markers / "logs")


original_create_app = http.create_app

def create_app(*args):
    app = original_create_app(*args)

    if sink in ("ready_lock", "ready_pipe"):
        class ReadyLogFilter(logging.Filter):
            def filter(self, event):
                if not event.msg.startswith("[startup] End-to-end server ready"):
                    return False
                (markers / "ready-log-startup-complete").write_text(
                    str(app.state.health.is_startup_complete()))
                record("ready-log-entered")
                return True

        handler = logging.StreamHandler(sys.stderr)
        handler.addFilter(ReadyLogFilter())
        http.logger.handlers = [handler]
        http.logger.propagate = False
        http.logger.setLevel(logging.INFO)
        if sink == "ready_lock":
            def hold_ready_handler():
                with handler.lock:
                    held.set()
                    threading.Event().wait()

            threading.Thread(target=hold_ready_handler, daemon=True).start()
            assert held.wait(timeout=1)
            record("ready-handler-held")
        else:
            fill_pipe(sys.stderr.fileno())
            record("ready-pipe-full")

    @app.get("/test/prepare")
    async def prepare():
        # This endpoint runs only after the real Server has bound its socket
        # and installed capture_signals()' wrapped handle_exit callbacks.
        assert signal.getsignal(signal.SIGINT).__name__ == "handle_exit"
        assert signal.getsignal(signal.SIGTERM).__name__ == "handle_exit"
        assert signal.getsignal(signal.SIGQUIT).__name__ == "handle_exit"
        record("capturing")
        if sink in ("ready_lock", "ready_pipe"):
            assert app.state.health.is_startup_complete()
            assert any(thread.is_alive() for thread in http._shutdown_log_threads)
            record("ready-with-log-blocked")
        if sink == "stdio":
            assert eventlog.flush(1)
            fill_pipe(sys.stderr.fileno())
            fill_pipe(sys.stdout.fileno())
            assert not sys.stdout.write_through
            sys.stdout.write("pending buffered stdout")
            logging.info("listener must block on the real full stderr pipe")
            deadline = time.monotonic() + 1
            console_lock = eventlog._state.console_handler.lock
            while console_lock.acquire(blocking=False):
                console_lock.release()
                assert time.monotonic() < deadline, "listener never reached stderr"
                time.sleep(0.001)
            record("pipes_full")
        record("ready")
        return {"ready": True}

    return app

http.create_app = create_app
if wedge == "eventlog_false":
    eventlog.shutdown = lambda timeout_s: False
if candidate:
    http._SHUTDOWN_HARD_EXIT_TIMEOUT_S = 0.2
    http._SHUTDOWN_ESCALATION_POLL_S = 0.02
elif wedge not in ("none", "eventlog_false", "startup_race"):
    http._SHUTDOWN_HARD_EXIT_TIMEOUT_S = 0.4
    http._SHUTDOWN_ESCALATION_POLL_S = 0.05
original_handlers = {sig: signal.getsignal(sig)
                     for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGQUIT)}
# Execute the production entrypoint's error handling too. Only its preflight
# gates are replaced: these tests have no weights, native kernels or GPUs.
entrypoint = Path(http.__file__).parents[1] / "launch_http_server.py"
entry_tree = ast.parse(entrypoint.read_text())
entry_tree.body = [node for node in entry_tree.body if isinstance(node, ast.FunctionDef)
                   and node.name == "_serve"]
entry_globals = dict(logging=logging, sys=sys,
                     bound_logger_emissions=process.bound_logger_emissions,
                     log_bounded=process.log_bounded,
                     record_exit_code=process.record_exit_code,
                     install_bounded_exit_finalizer=process.install_bounded_exit_finalizer)
for name in ("run_launch_readiness", "run_runtime_preflight", "run_host_memory_preflight"):
    entry_globals[name] = lambda _: None
for name in ("LaunchReadinessError", "RuntimePreflightError", "HostMemoryPlanError"):
    entry_globals[name] = type(name, (Exception,), {})
exec(compile(entry_tree, str(entrypoint), "exec"), entry_globals)
with process.recording_exit():
    if candidate:
        class BadBoolInt(int):
            def __bool__(self):
                raise AssertionError("must not call __bool__")

        process.record_exit_code(BadBoolInt(7) if candidate == "bad-bool" else int(candidate))
    try:
        entry_globals["_serve"](args)
    finally:
        if wedge == "startup_race":
            # Keep the interpreter alive past the deadline after launch exits too.
            assert sys.exc_info()[1].code == 3
            time.sleep(0.4)
            record("post-failure-wait-finished")
    if wedge == "eventlog_false":
        sys.exit(3)  # The failed drain must preserve the recorded status.
assert wedge in ("none", "post_return"), "the guard must exit instead of returning from a wedged server"
if sink in ("lock", "full_pipe"):
    assert held.is_set()
    if holder is not None:
        assert holder.is_alive()
    acquired = handler.lock.acquire(blocking=False)
    if acquired:
        handler.lock.release()
    assert not acquired, "logging must remain wedged through launch_server's return"
assert all(signal.getsignal(sig) == original for sig, original in original_handlers.items())
record("returned")
if wedge == "post_return":
    threading.Event().wait()  # The guard must remain armed until atexit finishes.
# No test-side os._exit, stream drain, or logging.shutdown bypass: production
# must cover atexit and CPython's final buffered stdio flush as well.
'''


def _run_launch_shutdown(tmp_path, *, sink="lock", wedge="none", exit_budget,
                         sig=signal.SIGQUIT, failed=False, ready_budget=15, candidate=""):
    import socket
    import urllib.error
    import urllib.request

    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    proc = subprocess.Popen(
        [sys.executable, "-c", _LAUNCH_SHUTDOWN_SCRIPT, str(Path(__file__).resolve()),
         str(tmp_path), sink, wedge, str(port), "yes" if failed else "no", candidate],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        if sig is not None:
            deadline = time.monotonic() + ready_budget
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            while not (tmp_path / "ready").exists():
                if proc.poll() is not None:
                    pytest.fail(f"launch failed: {proc.communicate(timeout=1)}")
                assert time.monotonic() < deadline, "server never became ready"
                try:
                    with opener.open(f"http://127.0.0.1:{port}/test/prepare", timeout=1) as response:
                        assert response.status == 200
                except urllib.error.URLError:
                    time.sleep(0.01)
            assert (tmp_path / "capturing").exists()
        started = time.monotonic()
        if sig is not None:
            proc.send_signal(sig)
        # communicate() would drain the pipes and hide the regression. Wait
        # for process death first, then read whatever it managed to write.
        proc.wait(timeout=exit_budget)
        assert time.monotonic() - started < exit_budget
        stdout, stderr = proc.communicate(timeout=1)
        return proc.returncode, stdout, stderr
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


@pytest.mark.parametrize("sink", ["lock", "full_pipe"])
def test_production_launch_server_exits_with_logging_still_wedged(tmp_path, sink):
    result = _run_launch_shutdown(tmp_path, sink=sink, exit_budget=4)
    assert result[0] == 0, result
    for name in ("scheduler", "worker", "returned"):
        assert (tmp_path / name).read_text() == "done"
    assert not (tmp_path / "natural_exit").exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT])
@pytest.mark.parametrize("wedge", ["scheduler", "worker"])
def test_shutdown_guard_hard_exits_after_one_real_signal(tmp_path, wedge, sig):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", wedge=wedge, sig=sig, exit_budget=2)
    assert result[0] == 128 + sig, result
    assert not (tmp_path / "returned").exists()
    assert (tmp_path / "scheduler").exists()
    if wedge == "worker":
        assert (tmp_path / "worker").exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT])
def test_real_uvicorn_signal_shutdown_with_full_stdio_pipes(tmp_path, sig):
    result = _run_launch_shutdown(tmp_path, sink="stdio", sig=sig, exit_budget=5)
    assert result[0] == 0, result
    for name in ("pipes_full", "scheduler", "worker", "returned"):
        assert (tmp_path / name).exists()
    assert not (tmp_path / "natural_exit").exists()


def test_real_uvicorn_worker_failure_with_full_stdio_pipes(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="stdio", sig=signal.SIGTERM,
                                  failed=True, exit_budget=7)
    assert result[0] == 1, result
    for name in ("pipes_full", "scheduler", "worker"):
        assert (tmp_path / name).exists()
    assert not (tmp_path / "natural_exit").exists()


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGQUIT])
def test_real_uvicorn_healthy_sinks_exit_naturally(tmp_path, sig):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", sig=sig, exit_budget=4)
    assert result[0] == 0, result
    assert (tmp_path / "natural_exit").exists()


@pytest.mark.parametrize("sink", ["ready_lock", "ready_pipe"])
def test_real_uvicorn_ready_log_is_bounded_before_readiness(tmp_path, sink):
    result = _run_launch_shutdown(
        tmp_path, sink=sink, sig=signal.SIGTERM, ready_budget=3, exit_budget=3,
    )
    assert result[0] == 0, result
    assert (tmp_path / "ready-log-startup-complete").read_text() == "False"
    for name in ("ready-log-entered", "ready-with-log-blocked", "scheduler", "worker", "returned"):
        assert (tmp_path / name).exists(), name
    assert (tmp_path / ("ready-handler-held" if sink == "ready_lock" else "ready-pipe-full")).exists()


def test_real_uvicorn_startup_failure_cancels_watchdog_during_teardown(tmp_path):
    result = _run_launch_shutdown(
        tmp_path, sink="eventlog", wedge="startup_race", sig=None, exit_budget=3,
    )
    assert result[0] == 3, result
    for name in ("worker", "slow-teardown-finished", "post-failure-wait-finished", "natural_exit"):
        assert (tmp_path / name).exists(), name


def test_real_uvicorn_preserves_startup_failure_exit_code(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", wedge="startup",
                                  sig=None, exit_budget=5)
    assert result[0] == 3, result
    assert (tmp_path / "worker").exists()
    assert (tmp_path / "natural_exit").exists()


def test_non_signal_teardown_hang_arms_shutdown_guard(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", wedge="startup_worker",
                                  sig=None, exit_budget=5)
    assert result[0] == 1, result
    assert (tmp_path / "worker").exists()
    assert not (tmp_path / "natural_exit").exists()


@pytest.mark.parametrize("candidate, expected", [
    ("256", 1), ("-256", 1), (str(-(1 << 31)), 1), ("0", 1), ("7", 7), ("bad-bool", 1),
])
def test_non_signal_shutdown_escalation_parent_status(tmp_path, candidate, expected):
    status, _, stderr = _run_launch_shutdown(
        tmp_path, sink="eventlog", wedge="startup_worker", sig=None,
        exit_budget=5, candidate=candidate,
    )
    assert status == expected, stderr
    assert (tmp_path / "worker").exists()
    assert not (tmp_path / "natural_exit").exists()


def test_shutdown_guard_stays_armed_after_launch_server_returns(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", wedge="post_return",
                                  sig=signal.SIGTERM, exit_budget=2)
    assert result[0] == 128 + signal.SIGTERM, result
    assert (tmp_path / "returned").exists()
    assert not (tmp_path / "natural_exit").exists()


def test_shutdown_guard_bounds_uvicorn_logging_during_lifespan_shutdown(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="lock", wedge="uvicorn", exit_budget=2)
    assert result[0] == 128 + signal.SIGQUIT, result
    assert (tmp_path / "scheduler").exists()
    assert not (tmp_path / "returned").exists()


def test_false_eventlog_drain_preserves_recorded_exit_status(tmp_path):
    result = _run_launch_shutdown(tmp_path, sink="eventlog", wedge="eventlog_false",
                                  sig=signal.SIGTERM, exit_budget=4)
    assert result[0] == 3, result
    assert (tmp_path / "worker").exists()
    assert not (tmp_path / "natural_exit").exists()


_EARLY_EXIT_SCRIPT = r'''
import atexit
import importlib
import io
import logging
import os
import runpy
import sys
import threading
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

test_file, marker_dir, failure = sys.argv[1:]
markers = Path(marker_dir)
namespace = runpy.run_path(test_file)
patch = pytest.MonkeyPatch()
http = namespace["_load_http_server_module"](patch)
from batchgen import eventlog


def record(name):
    (markers / name).write_text("done")


atexit.register(lambda: record("natural_exit"))


def fill_pipe(fd):
    os.set_blocking(fd, False)
    try:
        for chunk in (b"x" * 4096, b"x"):
            while True:
                try:
                    os.write(fd, chunk)
                except BlockingIOError:
                    break
    finally:
        os.set_blocking(fd, True)


def fail(*args, **kwargs):
    record("failed")
    raise RuntimeError("early lifespan failure")


args = SimpleNamespace(startup_timeout=None, listen_ip="127.0.0.1", listen_port=0,
                       storage_path=str(markers), node_rank=0, incremental_output_dir=None,
                       prefix_cache_debug_stats=False, model="test", watchdog_timeout=None)
if failure in ("validate", "storage_init", "storage_ownership", "orphaned", "worker_init"):
    eventlog.configure("server", node=0, run_id="a" * 32, run_started_at=time.time(),
                       log_dir=markers / "logs")
    assert eventlog.flush(1)
    storage = Mock(fail_orphaned_batches=lambda _: [])
    http.StorageManager = Mock(return_value=storage)
    http.WorkerManager = Mock(side_effect=AssertionError("worker must not be reached"))
    if failure == "validate":
        http.validate_shared_runtime_capability = fail
    elif failure == "storage_init":
        http.StorageManager.side_effect = fail
    elif failure == "storage_ownership":
        storage.acquire_storage_ownership.side_effect = fail
    elif failure == "orphaned":
        storage.fail_orphaned_batches = fail
    else:
        http.WorkerManager.side_effect = fail
    fill_pipe(2)
    record("pipes_full")
    # Real FastAPI, uvicorn.Server, lifespan, eventlog and interpreter exit.
    http.launch_server(args)
else:
    # Import the entire entrypoint and real preflight exception types. Stub
    # only native/GPU initialization and the argument source.
    def stub(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        patch.setitem(sys.modules, name, module)

    stub("torch")
    stub("batchgen.runtime.kernel_compat", check_kernels_version=lambda: None,
         check_flashinfer_version=lambda: None)
    stub("batchgen.worker.engine.composition_root", ensure_kv_catalog_initialized=lambda: None)
    sys.modules["batchgen.server.server_args"].prepare_server_args = lambda: args
    entry = importlib.import_module("batchgen.launch_http_server")
    entry.run_launch_readiness = lambda _: None
    entry.run_runtime_preflight = lambda _: None
    entry.run_host_memory_preflight = lambda _: None
    fill_pipe(2)
    if failure.startswith("parse_"):
        fill_pipe(1)
        assert not sys.stdout.write_through
        sys.stdout.write("pending buffered stdout")

        def parse():
            record("failed")
            error = ValueError if failure == "parse_value" else OSError
            raise error("invalid arguments")

        entry.prepare_server_args = parse
        record("pipes_full")
        entry.main()
    else:
        handler = logging.StreamHandler(io.StringIO())
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.INFO)
        held = threading.Event()

        def hold():
            with handler.lock:
                held.set()
                threading.Event().wait()  # Never released, including at exit.

        threading.Thread(target=hold, daemon=True).start()
        assert held.wait(timeout=1)
        errors = {
            "readiness": ("run_launch_readiness", entry.LaunchReadinessError),
            "runtime": ("run_runtime_preflight", entry.RuntimePreflightError),
            "host_memory": ("run_host_memory_preflight", entry.HostMemoryPlanError),
        }
        gate, error = errors[failure]

        def preflight(_):
            record("failed")
            raise error("preflight refused launch")

        setattr(entry, gate, preflight)
        record("pipes_full")
        entry._serve(args)  # Deliberately bypass main() and recording_exit().
raise AssertionError("failure must exit")
'''


def _run_early_exit(tmp_path, failure, expected):
    started = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", _EARLY_EXIT_SCRIPT, str(Path(__file__).resolve()),
         str(tmp_path), failure],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        # Draining either pipe before death would hide the logging and
        # Py_FinalizeEx deadlocks. The budget includes interpreter startup.
        proc.wait(timeout=3)
        elapsed = time.monotonic() - started
        stdout, stderr = proc.communicate(timeout=1)
        assert proc.returncode == expected, (proc.returncode, stdout, stderr)
        assert elapsed < 3
        assert (tmp_path / "pipes_full").exists()
        assert (tmp_path / "failed").exists()
        assert not (tmp_path / "natural_exit").exists()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


@pytest.mark.parametrize("failure", ["validate", "storage_init", "storage_ownership", "orphaned", "worker_init"])
def test_real_uvicorn_early_lifespan_failure_with_full_stderr(tmp_path, failure):
    _run_early_exit(tmp_path, failure, 3)


@pytest.mark.parametrize("failure", ["parse_value", "parse_exception"])
def test_main_argument_failure_with_full_stderr_and_buffered_stdout(tmp_path, failure):
    _run_early_exit(tmp_path, failure, 1)


@pytest.mark.parametrize("failure", ["readiness", "runtime", "host_memory"])
def test_direct_serve_preflight_failure_with_held_handler_and_full_stderr(tmp_path, failure):
    _run_early_exit(tmp_path, failure, 1)


_REAL_ENTRYPOINT_SCRIPT = r'''
import contextlib
import importlib
import io
import logging
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

tests_dir, marker_dir, failure = sys.argv[1:]
sys.path.insert(0, tests_dir)
import eventlog_testutil as tu
markers = Path(marker_dir)

def stub(name, **attrs):
    module = ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module

# Only native/model discovery dependencies are replaced. The CLI parser,
# readiness probe, eventlog, entrypoint and interpreter cleanup are real.
stub("batchgen", __path__=[str(tu.REPO_ROOT / "batchgen")])
stub("batchgen.server", __path__=[str(tu.REPO_ROOT / "batchgen" / "server")])
stub("torch")
def check_kernels_version():
    assert process._exit_finalizer_config is not None
    assert "batchgen.server.server_args" not in sys.modules
    (markers / "kernel-checked").write_text("bounded finalizer armed before native imports")
    if failure == "check_kernels_version":
        (markers / "injected").write_text(failure)
        raise RuntimeError("stale kernels")

stub("batchgen.runtime.kernel_compat", check_kernels_version=check_kernels_version,
     check_flashinfer_version=lambda: None)
stub("batchgen.worker.engine.composition_root", ensure_kv_catalog_initialized=lambda: None,
     list_spec_algorithms=lambda: (), get_model_launch_capabilities=lambda _: None,
     require_cuda_graph_flag_supported=lambda *a: None,
     resolve_serving_spec_settings=lambda *a: None,
     validate_decode_options=lambda *a: None,
     verify_published_distributed_weight_store=lambda *a: None)
process = importlib.import_module("batchgen.eventlog.process")
entry = importlib.import_module("batchgen.launch_http_server")
assert entry.prepare_server_args is None
assert "batchgen.server.server_args" not in sys.modules
assert not (markers / "kernel-checked").exists()

def hold_handler(name):
    target = logging.getLogger(name)
    target.setLevel(logging.INFO)
    handler = logging.StreamHandler(io.StringIO())
    target.addHandler(handler)
    held = threading.Event()

    def hold():
        with handler.lock:
            held.set()
            threading.Event().wait()

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(timeout=1)

def fill_stderr():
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

def hold_logging_lock():
    held = threading.Event()

    def hold():
        logging._lock.acquire()
        held.set()
        threading.Event().wait()  # Intentionally never released, even at exit.

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(timeout=1)
    (markers / "logging-lock-held").write_text("held")

if failure.startswith("serve_payload_"):
    kind = failure.removeprefix("serve_payload_")

    class BlockedEqAndStrPayload:
        def __eq__(self, other):
            (markers / "eq-entered").write_text(threading.current_thread().name)
            threading.Event().wait()

        def __int__(self):
            (markers / "int-entered").write_text(threading.current_thread().name)
            threading.Event().wait()

        def __str__(self):
            (markers / "str-entered").write_text(threading.current_thread().name)
            os.write(2, b"payload formatting into full stderr")
            raise AssertionError("stderr must remain full")

    class BlockedIntPayload(BlockedEqAndStrPayload, int):
        pass

    if kind.startswith("meta_"):
        _, base, eq_behavior, int_behavior = kind.split("_")

        class ExitMeta(type):
            def __eq__(cls, other):
                (markers / "meta-eq-entered").write_text(threading.current_thread().name)
                if eq_behavior == "true":
                    return True
                if eq_behavior == "blocking":
                    threading.Event().wait()
                raise AssertionError("must not compare the payload's type")

        class MetaPayload(BlockedEqAndStrPayload, int if base == "intsubclass" else object,
                          metaclass=ExitMeta):
            def __int__(self):
                (markers / "int-entered").write_text(threading.current_thread().name)
                if int_behavior == "blocking":
                    threading.Event().wait()
                raise AssertionError("must not convert an exit payload")

        payload = MetaPayload()
    else:
        payload = {"object": BlockedEqAndStrPayload(), "int_subclass": BlockedIntPayload(0),
                   "true": True, "false": False,
                   "huge_positive": 1 << 100, "huge_negative": -(1 << 100)}[kind]
    args = SimpleNamespace(node_rank=0, log_dir=str(markers), log_level="INFO",
                           runtime_identity=SimpleNamespace(run_id="a" * 32),
                           model="test", listen_ip="127.0.0.1", listen_port=0,
                           watchdog_timeout=None)
    entry.prepare_server_args = lambda: args

    def fail_inside_serve(_):
        # The real _serve is already inside main's recording_exit context.
        assert process.last_recorded_exit_code() is None
        fill_stderr()
        if kind.startswith("huge_"):
            assert not sys.stdout.write_through
            sys.stdout.write("pending buffered stdout")
            (markers / "stdout-buffered").write_text("pending")
        (markers / "sink-ready").write_text("full unread stderr")
        (markers / "injected").write_text(failure)
        raise SystemExit(payload)

    entry.run_launch_readiness = fail_inside_serve
    try:
        entry.main()
    except SystemExit as exc:
        expected = 0 if kind == "false" else 1
        assert type(exc.code) is int
        assert type(process.last_recorded_exit_code()) is int
        assert exc.code == process.last_recorded_exit_code() == expected
        (markers / "body-code").write_text(str(exc.code))
        raise
elif failure.startswith("bad_message_"):
    _, _, exception_kind, behavior = failure.split("_")
    fill_stderr()
    (markers / "sink-ready").write_text("full unread stderr")

    class BadMessage:
        def __str__(self):
            (markers / "str-entered").write_text(threading.current_thread().name)
            if behavior == "blocking":
                os.write(2, b"__str__ writing to full stderr")
                raise AssertionError("stderr must never be drained while alive")
            raise RuntimeError("boom in __str__")

    def fail_with_bad_message():
        (markers / "injected").write_text(failure)
        if exception_kind == "systemexit":
            raise SystemExit(BadMessage())
        raise RuntimeError(BadMessage())

    entry.ensure_kv_catalog_initialized = fail_with_bad_message
    try:
        entry.main()
    except SystemExit as exc:
        assert exc.code == process.last_recorded_exit_code() == 1
        (markers / "body-code").write_text(str(exc.code))
        raise
elif failure == "argparse":
    sys.argv = ["launch_http_server"]
    fill_stderr()
    (markers / "sink-ready").write_text("full stderr")
    try:
        entry.main()
    except SystemExit as exc:
        parser = sys.modules["batchgen.server.server_args"].prepare_server_args
        assert parser.__module__ == "batchgen.server.server_args"
        (markers / "body-code").write_text(str(exc.code))
        raise
elif failure.startswith("readiness_"):
    assert entry.run_launch_readiness.__module__ == "batchgen.runtime.launch_readiness"
    # No GPUs or nvidia-smi are needed; the real probe reports the missing
    # executable, while a missing checkpoint path guarantees a refusal.
    os.environ["PATH"] = str(markers)
    readiness = sys.modules["batchgen.runtime.launch_readiness"]
    original_logger = readiness.logger
    if failure.startswith("readiness_logging_lock_"):
        # Keep the launcher's earlier INFO emissions healthy, with a warm
        # root cache. The preflight must exercise the proxy's own daemon
        # dispatch rather than merely skip an already exhausted thread cap.
        root = logging.getLogger()
        root.handlers = [logging.NullHandler()]
        root.setLevel(logging.INFO)
        assert root.isEnabledFor(logging.INFO)
        original_logger.setLevel(logging.INFO)
        original_logger._cache.clear()
        assert root.isEnabledFor(logging.INFO)
        if failure.endswith("before"):
            hold_logging_lock()
        else:
            original_bound = entry.bound_logger_emissions

            @contextlib.contextmanager
            def bound_then_hold(*args, **kwargs):
                with original_bound(*args, **kwargs):
                    assert isinstance(readiness.logger, process._BoundedLoggerProxy)
                    assert not any(thread.is_alive() for thread in process._bounded_log_threads)
                    assert logging.INFO not in original_logger._cache
                    hold_logging_lock()
                    yield

            entry.bound_logger_emissions = bound_then_hold
    else:
        name = "batchgen.runtime.launch_readiness" if failure.endswith("local") else ""
        hold_handler(name)
    fill_stderr()
    (markers / "sink-ready").write_text("held handler and full stderr")
    args = SimpleNamespace(model="test", listen_ip="127.0.0.1", listen_port=None,
                           watchdog_timeout=None, converted_ckpt_dir=markers / "missing")
    try:
        entry._serve(args)
    except SystemExit as exc:
        assert readiness.logger is original_logger
        (markers / "body-code").write_text(str(exc.code))
        raise
else:
    # Both the traceback printer and finalization face real blocked sinks.
    hold_handler("")
    fill_stderr()
    (markers / "sink-ready").write_text("held handler and full stderr")
    args = SimpleNamespace(node_rank=0, log_dir=str(markers), log_level="INFO",
                           runtime_identity=SimpleNamespace(run_id="a" * 32))
    entry.prepare_server_args = lambda: args

    def fail(*args, **kwargs):
        (markers / "injected").write_text(failure)
        if failure == "non_int_system_exit":
            raise SystemExit("bad startup config")
        raise PermissionError("initialization denied")

    if failure != "check_kernels_version":
        setattr(entry, "ensure_kv_catalog_initialized" if failure == "non_int_system_exit"
                else failure, fail)
    try:
        entry.main()
    except SystemExit as exc:
        assert exc.code == process.last_recorded_exit_code() == 1
        (markers / "body-code").write_text(str(exc.code))
        raise
raise AssertionError("entrypoint must not return")
'''


@pytest.mark.parametrize("failure, expected", [
    ("argparse", 2),
    ("readiness_local", 1),
    ("readiness_root", 1),
    ("readiness_logging_lock_before", 1),
    ("readiness_logging_lock_after", 1),
    ("check_kernels_version", 1),
    ("non_int_system_exit", 1),
    ("ensure_kv_catalog_initialized", 1),
    ("new_run_identity", 1),
    ("configure_process", 1),
    ("bad_message_runtimeerror_blocking", 1),
    ("bad_message_runtimeerror_raising", 1),
    ("bad_message_systemexit_blocking", 1),
    ("bad_message_systemexit_raising", 1),
    ("serve_payload_object", 1),
    ("serve_payload_int_subclass", 1),
    ("serve_payload_true", 1),
    ("serve_payload_false", 0),
    ("serve_payload_huge_positive", 1),
    ("serve_payload_huge_negative", 1),
] + [
    (f"serve_payload_meta_{base}_{eq_behavior}_{int_behavior}", 1)
    for base in ("object", "intsubclass")
    for eq_behavior in ("true", "blocking", "raising")
    for int_behavior in ("blocking", "raising")
])
def test_real_entrypoint_failure_exits_with_blocked_output(tmp_path, failure, expected):
    started = time.monotonic()
    # Object payloads use unbuffered stdio so the 3 s bound does not also
    # include a buffered-stream lock flush budget. Huge ints explicitly keep
    # buffered stdout; all cases leave the full stderr pipe unread until exit.
    huge_int = failure.startswith("serve_payload_huge_")
    python_flags = ["-u"] if failure.startswith("serve_payload_") and not huge_int else []
    proc = subprocess.Popen(
        [sys.executable, *python_flags, "-c", _REAL_ENTRYPOINT_SCRIPT, str(Path(__file__).parent),
         str(tmp_path), failure],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        # Reading stderr here would conceal the actual argparse/preflight hang.
        proc.wait(timeout=3)
        elapsed = time.monotonic() - started
        stdout, stderr = proc.communicate(timeout=1)
        assert proc.returncode == expected, (proc.returncode, stdout, stderr)
        assert elapsed < 3
        assert b"OverflowError" not in stderr
        assert (tmp_path / "sink-ready").exists()
        assert (tmp_path / "body-code").read_text() == str(expected)
        if failure.startswith("bad_message_"):
            assert (tmp_path / "str-entered").read_text() == "process-stdio"
        if failure.startswith("serve_payload_"):
            assert not (tmp_path / "meta-eq-entered").exists()
            assert not (tmp_path / "eq-entered").exists()
            assert not (tmp_path / "int-entered").exists()
            if (failure in ("serve_payload_object", "serve_payload_int_subclass")
                    or failure.startswith("serve_payload_meta_")):
                assert (tmp_path / "str-entered").read_text() == "process-stdio"
            if huge_int:
                assert (tmp_path / "stdout-buffered").read_text() == "pending"
                assert stdout == b"pending buffered stdout"
        if failure.startswith("readiness_logging_lock_"):
            assert (tmp_path / "logging-lock-held").exists()
        if not failure.startswith("readiness_"):
            assert (tmp_path / "kernel-checked").exists()
        if failure not in ("argparse",) and not failure.startswith("readiness_"):
            assert (tmp_path / "injected").read_text() == failure
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


_STARTUP_TIMEOUT_SCRIPT = r'''
import io
import logging
import os
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

test_file, marker_dir, blocked_log = sys.argv[1:]
markers = Path(marker_dir)
namespace = runpy.run_path(test_file)
patch = pytest.MonkeyPatch()
http = namespace["_load_http_server_module"](patch)

def record(name):
    (markers / name).write_text("done")

def stall_worker():
    record("worker-started")
    threading.Event().wait()  # The real watchdog must end this process.

http.WorkerManager = Mock(return_value=Mock(start=stall_worker))
http.StorageManager = Mock(return_value=Mock(fail_orphaned_batches=lambda _: []))
http.BatchScheduler = Mock(return_value=Mock())

if blocked_log == "application_startup":
    http.WorkerManager = Mock(return_value=Mock())
    http.BatchScheduler = Mock(return_value=Mock(
        start=AsyncMock(), wait_for_deployment=AsyncMock(), stop=AsyncMock(), max_model_len=128,
    ))
    servers = []
    real_server = http.uvicorn.Server

    def capture_server(config):
        server = real_server(config)
        servers.append(server)
        return server

    http.uvicorn.Server = capture_server

    class BlockApplicationStartup(logging.Handler):
        def emit(self, event):
            if event.getMessage() == "Application startup complete.":
                server = servers[0]
                (markers / "health-started").write_text(
                    str(server.config.app.state.health.is_startup_complete()))
                (markers / "listener-started").write_text(str(server.started))
                record("application-startup-log")
                os.write(2, b"uvicorn startup log into full stderr")
                raise AssertionError("stderr must remain full")

    uvicorn_logger = logging.getLogger("uvicorn.error")
    uvicorn_logger.handlers = [BlockApplicationStartup()]
    uvicorn_logger.propagate = False
    uvicorn_logger.setLevel(logging.INFO)

class TraceLogs(logging.Filter):
    def filter(self, event):
        if event.msg.startswith("Startup watchdog started"):
            record("initial-log")
        elif event.msg == "Starting BatchGen HTTP server.":
            record("pre-serve-log")
        return True

class BlockError(logging.Handler):
    def emit(self, event):
        if event.levelno >= logging.ERROR:
            record("timeout-log")
            os.write(2, b"timeout error into full stderr")
            raise AssertionError("stderr must remain full")

handler = logging.StreamHandler(io.StringIO()) if blocked_log == "initial" else BlockError()
handler.addFilter(TraceLogs())
http.logger.handlers = [handler]
http.logger.propagate = False
http.logger.setLevel(logging.INFO)
if blocked_log == "initial":
    held = threading.Event()

    def hold():
        with handler.lock:
            held.set()
            threading.Event().wait()  # Never released, including at exit.

    threading.Thread(target=hold, daemon=True).start()
    assert held.wait(timeout=1)
    record("handler-held")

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
record("pipes-full")
args = SimpleNamespace(startup_timeout=0.3, listen_ip="127.0.0.1", listen_port=0,
                       storage_path=str(markers), node_rank=0, incremental_output_dir=None,
                       prefix_cache_debug_stats=False, model="test", watchdog_timeout=None)
if blocked_log == "application_startup":
    args.startup_timeout = 0.2
# Real FastAPI/uvicorn/lifespan, watchdog timing, bounded diagnostics and
# process exit; no signal, test-side os._exit, or shortened diagnostic budget.
http.launch_server(args)
raise AssertionError("stalled startup must not return")
'''


@pytest.mark.parametrize("blocked_log", ["initial", "timeout"])
def test_real_startup_watchdog_exits_with_blocked_log_and_full_stderr(tmp_path, blocked_log):
    started = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", _STARTUP_TIMEOUT_SCRIPT, str(Path(__file__).resolve()),
         str(tmp_path), blocked_log],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        proc.wait(timeout=5)  # No pipe reader or external termination signal.
        elapsed = time.monotonic() - started
        stdout, stderr = proc.communicate(timeout=1)
        assert proc.returncode == 1, (proc.returncode, stdout, stderr)
        assert elapsed < 5
        for marker in ("pipes-full", "worker-started"):
            assert (tmp_path / marker).exists(), marker
        # Concurrent startup emissions may skip one diagnostic under the
        # registry's nonblocking lock. At least one must actually hit the sink.
        assert (tmp_path / "initial-log").exists() or (tmp_path / "pre-serve-log").exists()
        assert (tmp_path / ("handler-held" if blocked_log == "initial" else "timeout-log")).exists()
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


def test_real_startup_watchdog_waits_for_http_listener_with_full_stderr(tmp_path):
    started = time.monotonic()
    proc = subprocess.Popen(
        [sys.executable, "-c", _STARTUP_TIMEOUT_SCRIPT, str(Path(__file__).resolve()),
         str(tmp_path), "application_startup"],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        proc.wait(timeout=4)  # Keep stderr full until production exits.
        elapsed = time.monotonic() - started
        stdout, stderr = proc.communicate(timeout=1)
        assert proc.returncode == 1, (proc.returncode, stdout, stderr)
        assert elapsed < 4
        assert (tmp_path / "health-started").read_text() == "True"
        assert (tmp_path / "listener-started").read_text() == "False"
        for marker in ("pipes-full", "application-startup-log", "timeout-log"):
            assert (tmp_path / marker).exists(), marker
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


_STARTUP_FLUSH_RACE_SCRIPT = r'''
import asyncio
import logging
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

test_file, marker_dir = sys.argv[1:]
markers = Path(marker_dir)
namespace = runpy.run_path(test_file)
patch = pytest.MonkeyPatch()
http = namespace["_load_http_server_module"](patch)
from batchgen.eventlog import process

flushing = threading.Event()
release_flush = threading.Event()
watchdogs = []
original_record_exit = process.record_exit

def delayed_record_exit(code, reason, **kwargs):
    if reason == "startup timeout":
        watchdogs.append(threading.current_thread())
        (markers / "flush-entered").write_text(str(code))
        flushing.set()
        assert release_flush.wait(timeout=2), "teardown must finish while flush waits"
        original_record_exit(code, reason, **kwargs)
        (markers / "flush-returned").write_text("done")
    else:
        original_record_exit(code, reason, **kwargs)

# Patch the shared implementation as well to exercise the previous
# exit_process -> record_exit -> os._exit call chain when reproducing the bug.
process.record_exit = delayed_record_exit
http.record_exit = delayed_record_exit

async def fail_during_flush():
    while not flushing.is_set():
        await asyncio.sleep(0.005)
    (markers / "startup-failed").write_text("during watchdog flush")
    raise RuntimeError("startup failed during timeout flush")

http.BatchScheduler = Mock(return_value=Mock(
    start=AsyncMock(side_effect=fail_during_flush), wait_for_deployment=AsyncMock(),
    stop=AsyncMock(), max_model_len=128,
))
http.WorkerManager = Mock(return_value=Mock())
http.StorageManager = Mock(return_value=Mock(fail_orphaned_batches=lambda _: []))
logging.getLogger().handlers = [logging.NullHandler()]
args = SimpleNamespace(startup_timeout=0.2, listen_ip="127.0.0.1", listen_port=0,
                       storage_path=str(markers), node_rank=0, incremental_output_dir=None,
                       prefix_cache_debug_stats=False, model="test", watchdog_timeout=None)
with process.recording_exit():
    try:
        http.launch_server(args)  # Real uvicorn startup and lifespan failure.
    except SystemExit as exc:
        assert exc.code == http.STARTUP_FAILURE == 3
        (markers / "teardown-finished").write_text(str(exc.code))
        release_flush.set()
        watchdogs[0].join(timeout=2)
        assert not watchdogs[0].is_alive(), "cancelled watchdog must return"
        (markers / "watchdog-aborted").write_text("done")
        raise
raise AssertionError("failed startup must raise SystemExit")
'''


def test_real_startup_watchdog_aborts_after_flush_when_teardown_started(tmp_path):
    proc = subprocess.Popen(
        [sys.executable, "-c", _STARTUP_FLUSH_RACE_SCRIPT, str(Path(__file__).resolve()),
         str(tmp_path)],
        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        proc.wait(timeout=4)
        stdout, stderr = proc.communicate(timeout=1)
        assert proc.returncode == 3, (proc.returncode, stdout, stderr)
        for marker in ("flush-entered", "startup-failed", "teardown-finished",
                       "flush-returned", "watchdog-aborted"):
            assert (tmp_path / marker).exists(), marker
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.communicate(timeout=2)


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


@pytest.mark.parametrize("failure", ["no_such_process", "access_denied", "os_error"])
def test_parent_signal_failure_terminates_current_worker(monkeypatch, failure):
    wd = _load_watchdog_module()
    raw = _raw_without_thread(wd, monkeypatch, diagnostic_timeout=0.03)
    raw.parent_process.send_signal.side_effect = {
        "no_such_process": wd.psutil.NoSuchProcess(123),
        "access_denied": wd.psutil.AccessDenied(123),
        "os_error": OSError("parent inaccessible"),
    }[failure]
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
