"""Per-process wiring of :mod:`batchgen.eventlog` for the BatchGen processes.

Every BatchGen process configures the event log exactly once, here:

* the HTTP server (``proc="server"``) right after its arguments parse;
* every GPU worker (``proc="rank"``) at the top of its spawned entry;
* the standalone parameter server (``proc="paramserver"``).

All processes of one run write under one run directory, named from a
:class:`RunIdentity`. Node 0's server creates it; every other node learns it
over the restart control store and binds to it once known, buffering its
earlier records until then. Workers receive it in their spawn arguments.

This module imports only the standard library and :mod:`batchgen.eventlog`,
so it loads without the server stack and without torch.
"""

from __future__ import annotations

import atexit
import contextlib
import io
import json
import logging
import os
import queue
import sys
import threading
import time
import types
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Optional, Tuple

from batchgen import eventlog
from batchgen.eventlog import schema

_logger = logging.getLogger(__name__)

DEFAULT_LOG_DIR = eventlog.DEFAULT_LOG_DIR
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
DEFAULT_LOG_LEVEL = "INFO"

# Python level -> the spdlog level name the native (C++) loggers take, most
# severe first. ``native_log_level`` walks it, so a non-standard numeric level
# resolves to the nearest standard one instead of failing.
_NATIVE_LEVEL_BY_PYTHON_LEVEL = (
    (logging.CRITICAL, "critical"),
    (logging.ERROR, "error"),
    (logging.WARNING, "warning"),
    (logging.INFO, "info"),
    (logging.DEBUG, "debug"),
)

EXIT_EVENT = "process.exit"
_C_INT_MIN = -(1 << 31)
_C_INT_MAX = (1 << 31) - 1

# ---- the worker exit protocol (shared by the worker supervisor in
# server_worker_main_loop and the worker's own quiesce self-exit) ----------

# Exit status for a worker that ends itself (os._exit) instead of letting a
# wedged rank hold the cohort teardown open.  It must be distinguishable from
# every status a worker can otherwise produce, because the manager reports a worker's
# exitcode verbatim as the reason a cohort went down:
#   0        the clean pool-shutdown exit (batchgen_worker.py)
#   1        every fatal path in the worker supervisor
#   128+n    process_utils' signal translation (SIGINT 130, SIGKILL 137, ...)
#   -n       multiprocessing's own rendering of a signal death (SIGKILL -9)
# 86 is outside all of those ranges, so a self-exit can never be read back as a
# fatal error, a clean exit, or a signal.  The manager needs no change to reap
# it: it interprets no status value specially (it only formats exitcode into its
# exit reason), proc.join returns on death like any other exit, and a worker
# that is already dead when the fallback leg runs is filtered out of it before
# the signal-fallback marker is logged, so that marker correctly does not claim
# a worker that ended itself.
WORKER_SELF_EXIT_CODE = 86

# Exit-path markers.  Every worker that reaches its ordered teardown emits
# exactly one of these, so a teardown can be read back per worker instead of
# inferred from timings.  The signal-fallback path has no marker here: a
# force-killed worker never runs Python again, so WorkerManager emits that one.
EXIT_PATH_SENTINEL = "ordered-via-sentinel"
EXIT_PATH_FLAG = "ordered-via-flag"
EXIT_PATH_ABORT = "ordered-via-abort"
EXIT_PATH_DECODE_BOUNDARY = "ordered-via-decode-boundary"

# Not an ordered teardown: this worker ended itself rather than let a wedged
# rank hold the cohort's teardown open (the supervisor's shutdown watchdog, or
# the worker's quiesce deadline).  The watchdog logs it from its own thread,
# which owns the GIL while the main thread is stuck below Python, so unlike the
# signal fallback this marker CAN come from the worker itself.
EXIT_PATH_SELF_EXIT = "self-exit"



def native_log_level() -> str:
    """The level the native (C++/spdlog) loggers of this process are built at.

    The core components take their level as a string argument because they
    have no access to the Python logging configuration. Rather than letting
    each call site hard-code one, this reads back the level the Python
    handlers were already configured with (``--log-level``), so one knob
    drives both logging stacks. ``core/utils.cpp``'s ``init_logger`` accepts
    these names case-insensitively.
    """
    effective = logging.getLogger().getEffectiveLevel()
    for threshold, native_name in _NATIVE_LEVEL_BY_PYTHON_LEVEL:
        if effective >= threshold:
            return native_name
    return "trace"


@dataclass(frozen=True)
class RunIdentity:
    """Names the run directory every process of one run writes under.

    ``run_started_at`` is node 0's server wall clock (POSIX seconds) at the
    moment it configured logging. It is published verbatim so every node and
    every worker derives the same directory name from it.
    """

    run_id: str
    run_started_at: float

    def __post_init__(self) -> None:
        schema.validate_run_id(self.run_id)
        if isinstance(self.run_started_at, bool) or not isinstance(
            self.run_started_at, (int, float)
        ):
            raise TypeError("run_started_at must be POSIX seconds")

    def to_json(self) -> str:
        return json.dumps(
            {"run_id": self.run_id, "run_started_at": self.run_started_at},
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> "RunIdentity":
        values = json.loads(payload)
        return cls(
            run_id=values["run_id"],
            run_started_at=float(values["run_started_at"]),
        )


def new_run_identity(run_id: str) -> RunIdentity:
    """A run identity for ``run_id`` that starts now."""
    return RunIdentity(run_id=run_id, run_started_at=time.time())


def add_logging_args(parser) -> None:
    """Add ``--log-dir`` and ``--log-level`` to an argparse parser."""
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None,
        help=(
            "Root directory of the structured event log; each run writes "
            "<log-dir>/<UTC start>-<run id prefix>/node<N>/<process>.jsonl. "
            "Relative paths resolve against the launch directory. "
            f"Default: {DEFAULT_LOG_DIR}"
        ),
    )
    parser.add_argument(
        "--log-level",
        type=str.upper,
        choices=LOG_LEVELS,
        default=DEFAULT_LOG_LEVEL,
        help=f"Minimum level of both the console and the JSONL log "
             f"(default: {DEFAULT_LOG_LEVEL})",
    )


def resolve_log_dir(value: Optional[str]) -> str:
    """The absolute log root, resolved against the current directory."""
    return os.path.abspath(value or DEFAULT_LOG_DIR)


_run: Optional[RunIdentity] = None
_settings: Optional[Tuple[str, str]] = None
_fallback_run_id: Optional[str] = None
_last_exit_code: Optional[int] = None
_bounded_log_threads: list[threading.Thread] = []
_bounded_log_lock = threading.Lock()
_exit_finalizer_config: Optional[Tuple[
    Optional[Callable[[], int]], Optional[Callable[[], None]], float,
]] = None
_STARTUP_LOG_DEFER_LOCK = threading.Lock()
_STARTUP_LOG_DEFER_DEPTH: int = 0
_STANDARD_LOG_LEVELS = (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL)
_DEFERRED_STARTUP_LOGS: list[tuple[Callable[[], None], Optional[Callable[[], None]], Optional[str]]] = []
_FAILED_STARTUP_LOGS: list[Callable[[], None]] = []
_DEFERRED_FLUSH_QUEUE: queue.Queue[tuple[list[Callable[[], None]], threading.Event]] = queue.Queue()
_DEFERRED_FLUSH_THREAD: Optional[threading.Thread] = None
_DEFERRED_FLUSH_LOCK = threading.Lock()
_LAST_DEFERRED_FLUSH_EVENT: Optional[threading.Event] = None
_SAVED_STARTUP_LOGGERS: list[tuple[logging.Logger, list[logging.Handler], bool]] = []


class _DeferredStartupLogSink:
    """In-memory sink deferring LogRecord formatting and handler I/O without acquiring
    logging._lock or handler locks (uses only the private _STARTUP_LOG_DEFER_LOCK)."""

    level = logging.NOTSET

    def __init__(self, target_logger: logging.Logger) -> None:
        self._target_logger = target_logger

    def handle(self, record: logging.LogRecord) -> bool:
        target = self._target_logger
        with _STARTUP_LOG_DEFER_LOCK:
            _DEFERRED_STARTUP_LOGS.append((lambda t=target, r=record: t.callHandlers(r), None, None))
        return True


@contextlib.contextmanager
def defer_startup_logs() -> Iterator[None]:
    """Hold all startup diagnostics (explicit and arbitrary loggers) until flush/discard."""
    global _STARTUP_LOG_DEFER_DEPTH
    with _STARTUP_LOG_DEFER_LOCK:
        if _STARTUP_LOG_DEFER_DEPTH == 0:
            _FAILED_STARTUP_LOGS.clear()
            root = logging.getLogger()
            existing_loggers = [
                v for v in list(logging.Logger.manager.loggerDict.values())
                if isinstance(v, logging.Logger)
            ]
            for lg in [root, *existing_loggers]:
                # A cold isEnabledFor() takes logging._lock, even on a child
                # logger that simply propagates its records to the root.
                dis = lg.manager.disable
                eff = lg.getEffectiveLevel()
                for lvl in _STANDARD_LOG_LEVELS:
                    if lvl not in lg._cache:
                        lg._cache[lvl] = False if dis >= lvl else (lvl >= eff)
                if lg is root or lg.handlers:
                    _SAVED_STARTUP_LOGGERS.append((lg, list(lg.handlers), lg.propagate))
                    lg.handlers = [_DeferredStartupLogSink(lg)]
                    if lg is not root:
                        lg.propagate = False
        _STARTUP_LOG_DEFER_DEPTH += 1
    try:
        yield
    finally:
        with _STARTUP_LOG_DEFER_LOCK:
            _STARTUP_LOG_DEFER_DEPTH -= 1
            if _STARTUP_LOG_DEFER_DEPTH == 0:
                while _SAVED_STARTUP_LOGGERS:
                    lg, orig_handlers, orig_propagate = _SAVED_STARTUP_LOGGERS.pop()
                    extra = [h for h in lg.handlers if not isinstance(h, _DeferredStartupLogSink)]
                    lg.handlers = orig_handlers + extra
                    lg.propagate = orig_propagate


def emit_or_defer_startup_log(
    emit_fn: Callable[[], None], *, on_discard: Optional[Callable[[], None]] = None,
    tag: Optional[str] = None,
) -> None:
    with _STARTUP_LOG_DEFER_LOCK:
        if _STARTUP_LOG_DEFER_DEPTH:
            _DEFERRED_STARTUP_LOGS.append((emit_fn, on_discard, tag))
            return
    emit_fn()


def _run_deferred_emits(emits: list[Callable[[], None]]) -> None:
    for fn in emits:
        try:
            fn()
        except BaseException:
            # Even SystemExit from a sink must leave the FIFO drainer alive.
            pass


def _ensure_deferred_flush_worker_locked() -> bool:
    global _DEFERRED_FLUSH_THREAD
    if _DEFERRED_FLUSH_THREAD is not None and _DEFERRED_FLUSH_THREAD.is_alive():
        return True

    def drain() -> None:
        while True:
            emits, done = _DEFERRED_FLUSH_QUEUE.get()
            try:
                _run_deferred_emits(emits)
            finally:
                emits.clear()
                done.set()

    thread = threading.Thread(
        target=drain, name="batchgen-startup-log-flush", daemon=True,
    )
    try:
        thread.start()
    except RuntimeError:
        _DEFERRED_FLUSH_THREAD = None
        return False
    _DEFERRED_FLUSH_THREAD = thread
    return True


def _dispatch_deferred_batch(
    pending: list[Callable[[], None]], *, timeout_s: Optional[float],
    restore_on_start_failure: Optional[tuple[list, list]] = None,
) -> bool:
    """Queue behind earlier batches and restore original entries if startup fails."""
    global _LAST_DEFERRED_FLUSH_EVENT
    if not pending:
        return True
    done = None
    with _DEFERRED_FLUSH_LOCK:
        previous = _LAST_DEFERRED_FLUSH_EVENT
        in_flight = previous is not None and not previous.is_set()
        if (timeout_s is not None or in_flight) and _ensure_deferred_flush_worker_locked():
            done = threading.Event()
            _DEFERRED_FLUSH_QUEUE.put((pending, done))
            _LAST_DEFERRED_FLUSH_EVENT = done

    if done is not None:
        return done.wait(None if timeout_s is None else max(0.0, float(timeout_s)))
    if timeout_s is None:
        if in_flight:
            previous.wait()
        _run_deferred_emits(pending)
        return True
    if restore_on_start_failure is not None:
        destination, entries = restore_on_start_failure
        with _STARTUP_LOG_DEFER_LOCK:
            destination[:0] = entries
    return False


def flush_deferred_startup_logs(*, timeout_s: Optional[float] = None) -> bool:
    with _STARTUP_LOG_DEFER_LOCK:
        if _STARTUP_LOG_DEFER_DEPTH:
            return False
        entries = list(_DEFERRED_STARTUP_LOGS)
        _DEFERRED_STARTUP_LOGS.clear()
    return _dispatch_deferred_batch(
        [fn for fn, _, _ in entries], timeout_s=timeout_s,
        restore_on_start_failure=(_DEFERRED_STARTUP_LOGS, entries),
    )


def flush_failed_startup_logs(*, timeout_s: float = 0.05) -> bool:
    """Emit diagnostics saved during startup failure after notifying the supervisor."""
    with _STARTUP_LOG_DEFER_LOCK:
        pending = list(_FAILED_STARTUP_LOGS)
        _FAILED_STARTUP_LOGS.clear()
    return _dispatch_deferred_batch(
        pending, timeout_s=timeout_s,
        restore_on_start_failure=(_FAILED_STARTUP_LOGS, pending),
    )


def wait_deferred_startup_log_flushes(timeout_s: float = 5.0) -> bool:
    with _DEFERRED_FLUSH_LOCK:
        evt = _LAST_DEFERRED_FLUSH_EVENT
    return evt is None or evt.wait(timeout=timeout_s)


def startup_log_checkpoint() -> int:
    with _STARTUP_LOG_DEFER_LOCK:
        return len(_DEFERRED_STARTUP_LOGS)


def discard_deferred_startup_logs_since(checkpoint: int) -> None:
    """Roll back only entries appended since an attempted startup operation."""
    with _STARTUP_LOG_DEFER_LOCK:
        idx = max(0, min(int(checkpoint), len(_DEFERRED_STARTUP_LOGS)))
        removed = _DEFERRED_STARTUP_LOGS[idx:]
        del _DEFERRED_STARTUP_LOGS[idx:]
    for _, on_discard, _ in reversed(removed):
        if on_discard is not None:
            on_discard()


def discard_deferred_startup_logs(
    *, tag: Optional[str] = None, retain_diagnostics: bool = False,
) -> None:
    with _STARTUP_LOG_DEFER_LOCK:
        if tag is None:
            removed = list(_DEFERRED_STARTUP_LOGS)
            _DEFERRED_STARTUP_LOGS.clear()
            if retain_diagnostics:
                _FAILED_STARTUP_LOGS.extend(
                    fn for fn, on_discard, _ in removed if on_discard is None
                )
        else:
            removed, kept = [], []
            for entry in _DEFERRED_STARTUP_LOGS:
                (removed if entry[2] == tag else kept).append(entry)
            _DEFERRED_STARTUP_LOGS[:] = kept
    for _, on_discard, _ in reversed(removed):
        if on_discard is not None:
            on_discard()


def record_exit_code(code: Optional[int]) -> None:
    """Publish the process body's status without touching any log sink."""
    global _last_exit_code
    _last_exit_code = None if code is None else normalize_exit_code(code)


def last_recorded_exit_code() -> Optional[int]:
    """The current process body's exit status, before interpreter cleanup."""
    return _last_exit_code


def shutdown_eventlog(timeout_s: float) -> bool:
    """Drain the event log within the caller's shutdown policy."""
    return eventlog.shutdown(timeout_s=timeout_s)


def unregister_eventlog_atexit() -> None:
    """Transfer event-log cleanup to the server's bounded exit callback."""
    atexit.unregister(eventlog.shutdown)


def run_bounded_diagnostic(
    fn: Callable[[], None], *, name: str, timeout_s: float = 0.25,
) -> bool:
    """Run diagnostic I/O with at most two live, bounded daemon threads."""
    completed = False

    def emit() -> None:
        nonlocal completed
        try:
            fn()
            completed = True
        except BaseException:
            pass  # A failing sink cannot safely report itself.

    try:
        if not _bounded_log_lock.acquire(blocking=False):
            return False
        try:
            _bounded_log_threads[:] = [
                thread for thread in _bounded_log_threads if thread.is_alive()
            ]
            if len(_bounded_log_threads) >= 2:
                return False
            thread = threading.Thread(target=emit, name=name, daemon=True)
            _bounded_log_threads.append(thread)
            thread.start()
        finally:
            _bounded_log_lock.release()
        thread.join(timeout=max(0.0, timeout_s))
        return completed and not thread.is_alive()
    except BaseException:
        return False


def log_bounded(
    level: int, message: str, *args, timeout_s: float = 0.25, **kwargs,
) -> bool:
    """Emit an exit diagnostic within the shared diagnostic thread cap."""
    return run_bounded_diagnostic(
        lambda: logging.log(level, message, *args, **kwargs),
        name="process-exit-log", timeout_s=timeout_s,
    )


def write_stream_bounded(stream, text: str, *, timeout_s: float = 0.25) -> bool:
    """Write and flush a diagnostic without waiting forever on its stream."""
    def write() -> None:
        stream.write(text)
        stream.flush()

    return run_bounded_diagnostic(write, name="process-stdio", timeout_s=timeout_s)


def write_formatted_stream_bounded(
    stream, formatter: Callable[[], str], *, timeout_s: float = 0.25,
) -> bool:
    """Format and write a diagnostic without blocking the caller."""
    def format_and_write() -> None:
        text = formatter()
        if text:
            stream.write(text)
            stream.flush()

    return run_bounded_diagnostic(
        format_and_write, name="process-stdio", timeout_s=timeout_s,
    )


@contextlib.contextmanager
def capture_and_flush_stdio_bounded(*, timeout_s: float = 0.25) -> Iterator[None]:
    """Capture startup CLI output, then restore and flush streams boundedly."""
    stdout, stderr = sys.stdout, sys.stderr
    captured_out, captured_err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(captured_out), contextlib.redirect_stderr(captured_err):
            yield
    finally:
        for stream, captured in ((stdout, captured_out), (stderr, captured_err)):
            text = captured.getvalue()
            if text:
                write_stream_bounded(stream, text, timeout_s=timeout_s)


class _BoundedLoggerProxy:
    """Keep all logging locks, including logger lookup and level caches, off callers."""

    def __init__(self, logger_name: str, *, timeout_s: float = 0.25):
        self._name = logger_name
        self._timeout_s = max(0.0, timeout_s)

    def _emit(self, method_name: str, *args, **kwargs) -> None:
        # Exception state is thread-local. Preserve explicit tuples/instances
        # and capture True here, before moving the emission to a daemon.
        if kwargs.get("exc_info") is True:
            kwargs = {**kwargs, "exc_info": sys.exc_info()}
        run_bounded_diagnostic(
            lambda: getattr(logging.getLogger(self._name), method_name)(*args, **kwargs),
            name="preflight-log", timeout_s=self._timeout_s,
        )

    def log(self, level, msg, *args, **kwargs) -> None:
        self._emit("log", level, msg, *args, **kwargs)

    def debug(self, msg, *args, **kwargs) -> None:
        self._emit("debug", msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs) -> None:
        self._emit("info", msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs) -> None:
        self._emit("warning", msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs) -> None:
        self._emit("error", msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs) -> None:
        self._emit("critical", msg, *args, **kwargs)

    def exception(self, msg, *args, **kwargs) -> None:
        kwargs.setdefault("exc_info", True)
        self._emit("exception", msg, *args, **kwargs)

    def isEnabledFor(self, level) -> bool:
        enabled = False

        def check() -> None:
            nonlocal enabled
            enabled = logging.getLogger(self._name).isEnabledFor(level)

        completed = run_bounded_diagnostic(
            check, name="preflight-log", timeout_s=self._timeout_s,
        )
        return enabled if completed else False


@contextlib.contextmanager
def bound_logger_emissions(
    targets: Iterable[types.ModuleType | str], *, timeout_s: float = 0.25,
) -> Iterator[None]:
    """Temporarily bound each loaded preflight module's entire logging operation."""
    with contextlib.ExitStack() as restore:
        for target in targets:
            module = target if isinstance(target, types.ModuleType) else sys.modules.get(target)
            if module is None or "logger" not in module.__dict__:
                continue
            restore.callback(setattr, module, "logger", module.logger)
            module.logger = _BoundedLoggerProxy(module.__name__, timeout_s=timeout_s)
        yield


def _run_bounded_io(name: str, fn: Callable[[], None], timeout_s: float) -> bool:
    """Return true only when cleanup finishes successfully within its bound."""
    completed = False

    def run() -> None:
        nonlocal completed
        try:
            fn()
            completed = True
        except BaseException:
            pass  # No reliable diagnostic sink remains during finalization.

    try:
        thread = threading.Thread(target=run, name=name, daemon=True)
        thread.start()
        thread.join(timeout=timeout_s)
        return completed and not thread.is_alive()
    except BaseException:
        return False


def install_bounded_exit_finalizer(
    *, exit_code_resolver: Optional[Callable[[], int]] = None,
    on_clean_exit: Optional[Callable[[], None]] = None, timeout_s: float = 0.25,
) -> None:
    """Own interpreter I/O cleanup; repeated installs update one exit callback.

    Installation never finalizes or hard-exits a live interpreter. The private
    callback is invoked only by atexit, after the process body records its code.
    """
    global _exit_finalizer_config
    atexit.unregister(logging.shutdown)
    unregister_eventlog_atexit()
    prev = _exit_finalizer_config
    if prev is None:
        atexit.register(_finalize_process_io_at_exit)
        merged_on_clean = on_clean_exit
    else:
        prev_on_clean = prev[1]
        if on_clean_exit is None:
            merged_on_clean = prev_on_clean
        elif prev_on_clean is None or prev_on_clean is on_clean_exit:
            merged_on_clean = on_clean_exit
        else:
            def merged_on_clean() -> None:
                prev_on_clean()
                on_clean_exit()
    _exit_finalizer_config = (exit_code_resolver, merged_on_clean, max(0.0, timeout_s))


def _finalize_process_io_at_exit() -> None:
    """Finish I/O or exit before CPython retries a wedged buffered-stream lock."""
    exit_code_resolver, on_clean_exit, timeout_s = _exit_finalizer_config
    eventlog_result = False

    def drain_eventlog() -> None:
        nonlocal eventlog_result
        eventlog_result = eventlog.shutdown(timeout_s=timeout_s)

    eventlog_ok = (
        _run_bounded_io("process-eventlog-shutdown", drain_eventlog, timeout_s + 0.15)
        and eventlog_result
    )
    logging_ok = _run_bounded_io("process-logging-shutdown", logging.shutdown, timeout_s)
    stdout_ok = _run_bounded_io("process-stdout-flush", sys.stdout.flush, timeout_s)
    stderr_ok = _run_bounded_io("process-stderr-flush", sys.stderr.flush, timeout_s)
    recorded = last_recorded_exit_code()
    exit_code = (
        exit_code_resolver() if exit_code_resolver is not None
        else recorded if recorded is not None else 0
    )
    if eventlog_ok and logging_ok and stdout_ok and stderr_ok:
        if on_clean_exit is not None:
            on_clean_exit()
        return
    os._exit(normalize_exit_code(exit_code))


def configure_process(
    proc: str,
    *,
    node: int,
    log_dir: Optional[str],
    level: str,
    run: Optional[RunIdentity] = None,
    rank: Optional[int] = None,
    local_rank: Optional[int] = None,
    cohort: Optional[int] = None,
    fallback_run_id: Optional[str] = None,
) -> None:
    """Install the event log for this process.

    With ``run=None`` file records are buffered until :func:`bind_run`;
    ``fallback_run_id`` names the run :func:`ensure_run_bound` binds if the
    process ends before that.
    """
    global _run, _settings, _fallback_run_id
    resolved = resolve_log_dir(log_dir)
    eventlog.configure(
        proc,
        node=node,
        run_id=None if run is None else run.run_id,
        run_started_at=None if run is None else run.run_started_at,
        rank=rank,
        local_rank=local_rank,
        cohort=cohort,
        log_dir=resolved,
        level=level,
    )
    if _exit_finalizer_config is not None:
        # configure() may register its first raw hook after main() has already
        # installed protection for argument parsing. Keep the unified owner.
        unregister_eventlog_atexit()
    _settings = (resolved, level)
    _run = run
    _fallback_run_id = fallback_run_id


def bind_run(run: RunIdentity) -> None:
    """Open this process's JSONL file under ``run`` and write the buffer.

    Binding again to the same run is a no-op; a different run raises.
    """
    global _run
    eventlog.bind_run(run.run_id, run.run_started_at)
    _run = run


def ensure_run_bound(fallback_run_id: Optional[str] = None) -> None:
    """Bind a run of this process's own if none is bound yet.

    A node other than 0 buffers its records until node 0 names the run; when
    it ends before that, this writes the buffer under ``fallback_run_id``
    (default: the one given to :func:`configure_process`) instead of losing
    it at exit. Never raises.
    """
    run_id = fallback_run_id or _fallback_run_id
    if _run is not None or _settings is None or run_id is None:
        return
    try:
        bind_run(new_run_identity(run_id))
    except BaseException:
        try:
            _logger.exception("Binding a fallback log run failed")
        except BaseException:
            pass


def ensure_run_bound_bounded(
    fallback_run_id: Optional[str] = None, *, timeout_s: float = 2.0,
) -> bool:
    """Bound fallback binding when a failing node has not learned the run ID."""
    if _run is not None or _settings is None or (fallback_run_id or _fallback_run_id) is None:
        return True
    return _run_bounded_io(
        "ensure-run-bound", lambda: ensure_run_bound(fallback_run_id), timeout_s,
    )


def current_run() -> Optional[RunIdentity]:
    return _run


def current_settings() -> Optional[Tuple[str, str]]:
    """``(log_dir, level)`` of the last :func:`configure_process` call."""
    return _settings


def flush_logs_before_exit(timeout_s: float = 2.0) -> None:
    """Push buffered log records out before an exit that runs no handlers.

    ``os._exit`` is the only way out of a process whose main thread is stuck
    below Python, and it bypasses interpreter shutdown entirely: no atexit
    hooks, no ``logging.shutdown()``, no stream flush.  Anything still sitting
    in a handler's buffer at that moment is lost, which would make the
    self-exit marker -- the one line that attributes the exit -- the most likely
    record to disappear.  Every flush is individually guarded and bounded by
    ``timeout_s`` on a daemon thread: this runs on the way out of a failing
    teardown and must never raise or block indefinitely there.

    The event log's root handler only queues records, so its ``flush()`` is a
    no-op; ``eventlog.flush`` waits until the listener thread has written
    everything queued so far.
    """
    try:
        eventlog.flush(timeout_s)
    except BaseException:
        pass

    def _flush_handlers_and_streams() -> None:
        try:
            handlers = list(logging.getLogger().handlers)
        except BaseException:
            handlers = []
        for handler in handlers:
            try:
                handler.flush()
            except BaseException:
                pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except BaseException:
                pass

    try:
        flusher = threading.Thread(
            target=_flush_handlers_and_streams,
            name="flush-logs-before-exit",
            daemon=True,
        )
        flusher.start()
        flusher.join(timeout=timeout_s)
    except BaseException:
        pass


def record_exit(
    code: int,
    reason: str,
    *,
    logger: Optional[logging.Logger] = None,
    exc_info: bool = False,
    flush_timeout_s: float = 2.0,
    stacklevel: int = 2,
) -> None:
    """Log a CRITICAL ``process.exit`` record and flush every sink.

    For a caller about to ``os._exit``, which runs no atexit hook and flushes
    nothing. Never raises. Unconfigured, the record reaches stderr through
    ``logging.lastResort``.
    """
    resolved_exc_info = sys.exc_info() if exc_info is True else exc_info

    def _emit_and_flush() -> None:
        try:
            target = logger if logger is not None else _logger
            target.critical(
                "%s code=%s reason=%s",
                EXIT_EVENT,
                code,
                reason,
                exc_info=resolved_exc_info,
                extra={
                    schema.ATTR_EVENT: EXIT_EVENT,
                    schema.ATTR_DATA: {"code": code, "reason": reason},
                },
                stacklevel=stacklevel,
            )
            ensure_run_bound()
            eventlog.flush(flush_timeout_s)
        except BaseException:
            pass
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except BaseException:
                pass

    try:
        worker = threading.Thread(
            target=_emit_and_flush,
            name="record-exit-flush",
            daemon=True,
        )
        worker.start()
        worker.join(timeout=flush_timeout_s)
    except BaseException:
        pass


def exit_process(
    code: int,
    reason: str,
    *,
    logger: Optional[logging.Logger] = None,
    exc_info: bool = False,
    flush_timeout_s: float = 2.0,
    abort_if: Optional[Callable[[], bool]] = None,
) -> None:
    """Record and exit, unless cancelled before recording or after the flush."""
    if abort_if is not None and abort_if():
        return
    normalized = normalize_exit_code(code)
    record_exit(
        normalized,
        reason,
        logger=logger,
        exc_info=exc_info,
        flush_timeout_s=flush_timeout_s,
        stacklevel=3,
    )
    if abort_if is not None and abort_if():
        return
    os._exit(normalized)


def is_plain_exit_code(code: object) -> bool:
    """True only for None, exact built-in int, or exact built-in bool (pure identity checks)."""
    code_type = type(code)
    return code is None or code_type is int or code_type is bool


def normalize_exit_code(code: object) -> int:
    """Normalize any SystemExit payload to a C-int-safe exit code via pure identity checks."""
    if code is None:
        return 0
    code_type = type(code)
    if code_type is bool:
        return 1 if code else 0
    if code_type is int:
        if code == 0:
            return 0
        if _C_INT_MIN <= code <= _C_INT_MAX:
            return code
        return 1
    return 1


_normalize_exit_code = normalize_exit_code


def normalize_failure_exit_code(code: object) -> int:
    """Normalize a forced-failure exit code so POSIX waitpid sees a nonzero status."""
    normalized = normalize_exit_code(code)
    if (normalized & 0xFF) == 0:
        return 1
    return normalized


@contextlib.contextmanager
def recording_exit() -> Iterator[None]:
    """Run a process body; leave a ``process.exit`` record when it fails.

    A nonzero ``SystemExit`` or an unhandled exception is recorded at CRITICAL
    before it propagates. Either way, a process that never bound a run binds
    its fallback run, so its buffered records reach disk.
    """
    # Leave time for diagnostics and the bounded exit finalizer when a sink
    # stalls. Use the same failure budget for the record and fallback binding.
    failure_timeout_s = 0.5
    record_exit_code(None)
    try:
        yield
    except SystemExit as exc:
        code = _normalize_exit_code(exc.code)
        record_exit_code(code)
        if code != 0:
            record_exit(code, "exit with an error", flush_timeout_s=failure_timeout_s, stacklevel=3)
        raise
    except Exception:
        record_exit_code(1)
        record_exit(1, "unhandled exception", exc_info=True, flush_timeout_s=failure_timeout_s, stacklevel=3)
        raise
    finally:
        ensure_run_bound_bounded(timeout_s=failure_timeout_s if _last_exit_code not in (None, 0) else 2.0)
