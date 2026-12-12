"""Manage worker termination and parent-death signals.

Responsibility: Arm parent-death protection and handle worker termination signals.
Owns: Worker signal handlers and the Linux parent-death signal setting.
Depends on: Standard library process APIs and the exit recorder when already loaded.
Out of scope: Server process supervision and shared memory cleanup.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "Install worker signal handlers and guard against parent death.",
    "state_lifetime": "process",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

import ctypes
import logging
import multiprocessing
import os
import signal
import sys
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

_EXIT_LOG_TIMEOUT_S = 2.0


def _exit_process(code: int, reason: str) -> None:
    """Write the event log's ``process.exit`` record, then ``os._exit``.

    Callers run in signal handlers and before the worker configured logging,
    so nothing is imported here: a BatchGen worker has loaded
    ``batchgen.eventlog.process`` by then (its entry module imports it). This
    module loaded on its own, by path, logs the plain way on a bounded daemon
    thread instead so a held logging lock or full stderr pipe can never block
    ``os._exit``. The exit itself is always this module's ``os._exit``.
    """
    events = sys.modules.get("batchgen.eventlog.process")
    if events is not None:
        try:
            events.record_exit(code, reason, logger=logger)
        except BaseException:
            pass
    else:
        done = threading.Event()

        def _log_critical() -> None:
            try:
                logger.critical("process.exit code=%s reason=%s", code, reason)
            except BaseException:
                pass
            finally:
                done.set()

        try:
            threading.Thread(
                target=_log_critical,
                name="process-exit-log",
                daemon=True,
            ).start()
            done.wait(timeout=_EXIT_LOG_TIMEOUT_S)
        except BaseException:
            pass
    os._exit(code)


def install_worker_signal_handlers(
    shutdown_callback: Optional[Callable[[], None]] = None,
) -> None:
    """Install signal handlers for worker processes.

    This enables workers to respond to Ctrl+C and other termination signals
    even when blocked in NCCL operations.  The handler performs zero
    synchronous logging and zero synchronous fd I/O before entering
    ``shutdown_callback`` or ``_exit_process``, so neither a held logging
    handler lock nor a full stderr pipe can block callback entry or
    ``os._exit``.  The terminal exit reason is still recorded on the bounded
    daemon thread inside ``_exit_process``.

    Args:
        shutdown_callback: Optional callback to execute before exiting.
    """
    def signal_handler(signum, frame):
        sig_name = signal.Signals(signum).name
        if shutdown_callback:
            try:
                shutdown_callback()
            except BaseException:
                pass
        # Use os._exit to force exit even if blocked in NCCL
        _exit_process(128 + signum, f"worker received {sig_name}")

    # Install handlers for common termination signals
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.debug("Worker signal handlers installed")


# prctl(2) option number; identical on every Linux architecture.
PR_SET_PDEATHSIG = 1


def _set_pdeathsig() -> None:
    """Arm the kernel parent-death signal (SIGKILL) for this process."""
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    if libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"prctl(PR_SET_PDEATHSIG) failed: {os.strerror(errno)}")


def die_with_parent() -> None:
    """Make the kernel SIGKILL this process when its parent process dies.

    GPU workers must never outlive the server process that spawned them: an
    orphaned worker keeps its CUDA context and shared memory alive.  The signal
    is SIGKILL rather than a catchable one because a Python-level handler cannot
    run while the worker's main thread is inside a native collective (NCCL), so
    a handler-based death signal is not reliable.

    The parent-death signal is delivered when the *thread* that created this
    process exits, so the caller must be spawned from the parent's main thread.

    No-op on platforms without PR_SET_PDEATHSIG.
    """
    if not sys.platform.startswith("linux"):
        return

    _set_pdeathsig()

    # Close the race where the parent died before prctl ran: the kernel would
    # then never deliver the death signal, leaving this process an orphan.
    parent = multiprocessing.parent_process()
    if parent is not None and os.getppid() != parent.pid:
        _exit_process(
            1,
            f"parent process {parent.pid} exited before the parent-death "
            "signal was armed",
        )
