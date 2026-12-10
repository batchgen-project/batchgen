"""Watchdog utilities for detecting stuck worker processes."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Lock-free watchdog timers for detecting hung worker processes.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        "_WatchdogReal._watchdog_active",
        "_WatchdogReal._counter",
    ),
    "allowed_collaborators": (),
}

import inspect
import logging
import math
import signal
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional

import psutil

logger = logging.getLogger(__name__)

DEFAULT_DIAGNOSTIC_TIMEOUT_S: float = 5.0
DEFAULT_TERMINATION_GRACE_S: float = 5.0


def _require_watchdog_number(value, name, *, allow_zero=False):
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0)):
        bound = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {bound} number")


def pyspy_dump_schedulers(timeout: float = DEFAULT_DIAGNOSTIC_TIMEOUT_S) -> None:
    """Run py-spy dump on the current process."""
    _require_watchdog_number(timeout, "timeout")
    try:
        pid = psutil.Process().pid
        cmd = ["py-spy", "dump", "--native", "--pid", str(pid)]
        result = subprocess.run(
            cmd, shell=False, capture_output=True, text=True, check=True,
            timeout=timeout,
        )
        logger.error("Pyspy dump for PID %s:\n%s", pid, result.stdout)
    except subprocess.TimeoutExpired as exc:
        logger.error("Pyspy dump timed out after %.2fs: %s", timeout, exc)
    except FileNotFoundError as exc:
        logger.error("Pyspy is not available: %s", exc)
    except subprocess.CalledProcessError as exc:
        logger.error("Pyspy failed to dump PID %s. Error: %s", pid, exc.stderr)
    except Exception as exc:
        logger.error("Pyspy dump failed: %s", exc, exc_info=True)


def _invoke_pyspy_dump(timeout: float) -> None:
    """Support zero-argument diagnostic hooks without retrying their failures."""
    dump = pyspy_dump_schedulers
    signature = inspect.signature(dump)
    try:
        signature.bind(timeout=timeout)
    except TypeError:
        signature.bind()  # Refuse incompatible signatures before invoking them.
        dump()
    else:
        dump(timeout=timeout)


def _run_bounded_diagnostic(
    debug_name: str, label: str, fn: Callable[[], object], *, timeout: float,
) -> tuple[object, bool]:
    """Return (result, timed_out); a stuck diagnostic must not hold up SIGQUIT."""
    _require_watchdog_number(timeout, "timeout")
    result = None
    error = None

    def run() -> None:
        nonlocal result, error
        try:
            result = fn()
        except BaseException as exc:
            # Even a diagnostic's SystemExit must not escape its daemon thread.
            error = exc

    thread = threading.Thread(
        target=run, name=f"watchdog-diag-{label}", daemon=True,
    )
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        logger.error(
            "%s watchdog diagnostic '%s' timed out after %.2fs; proceeding",
            debug_name, label, timeout,
        )
        return None, True
    if error is not None:
        logger.error(
            "%s watchdog diagnostic '%s' failed: %s",
            debug_name, label, error,
            exc_info=(type(error), error, error.__traceback__),
        )
        return None, False
    return result, False


class Watchdog:
    """Base watchdog interface."""

    __slots__ = ()

    @staticmethod
    def create(
        debug_name: str,
        watchdog_timeout: Optional[float],
        soft: bool = False,
        test_stuck_time: float = 0,
        dump_info: Optional[Callable[[], str]] = None,
        diagnostic_timeout: Optional[float] = None,
    ) -> Watchdog:
        _require_watchdog_number(test_stuck_time, "test_stuck_time", allow_zero=True)
        if diagnostic_timeout is not None:
            _require_watchdog_number(diagnostic_timeout, "diagnostic_timeout")
        if watchdog_timeout is None:
            assert (
                test_stuck_time == 0
            ), "stuck tester can be enabled only if watchdog is enabled."
            return _WatchdogNoop()
        return _WatchdogReal(
            debug_name=debug_name,
            watchdog_timeout=watchdog_timeout,
            soft=soft,
            test_stuck_time=test_stuck_time,
            dump_info=dump_info,
            diagnostic_timeout=diagnostic_timeout,
        )

    def set_active(self, active: bool) -> None:
        raise NotImplementedError

    @property
    def is_active(self) -> bool:
        raise NotImplementedError

    def feed(self) -> None:
        pass

    @contextmanager
    def disable(self):
        yield


class _WatchdogReal(Watchdog):
    __slots__ = ("_counter", "_watchdog_active", "_test_stuck_time", "_raw")

    def __init__(
        self,
        debug_name: str,
        watchdog_timeout: float,
        soft: bool = False,
        test_stuck_time: float = 0,
        dump_info: Optional[Callable[[], str]] = None,
        diagnostic_timeout: Optional[float] = None,
    ) -> None:
        _require_watchdog_number(test_stuck_time, "test_stuck_time", allow_zero=True)
        self._counter = 0
        self._watchdog_active = True
        self._test_stuck_time = test_stuck_time
        self._raw = WatchdogRaw(
            debug_name=debug_name,
            get_counter=lambda: self._counter,
            is_active=lambda: self._watchdog_active,
            watchdog_timeout=watchdog_timeout,
            soft=soft,
            dump_info=dump_info,
            diagnostic_timeout=diagnostic_timeout,
        )
        logger.info("Watchdog %s initialized.", self._raw.debug_name)
        if self._test_stuck_time > 0:
            logger.info(
                "Watchdog %s is configured to use test_stuck_time=%s.",
                self._raw.debug_name,
                self._test_stuck_time,
            )

    def set_active(self, active: bool) -> None:
        self._watchdog_active = active
        if active:
            self.feed()

    @property
    def is_active(self) -> bool:
        return self._watchdog_active

    def feed(self) -> None:
        if self._test_stuck_time > 0:
            logger.info(
                "Watchdog %s start deliberately stuck for %ss",
                self._raw.debug_name,
                self._test_stuck_time,
            )
            time.sleep(self._test_stuck_time)
            logger.info(
                "Watchdog %s end deliberately stuck for %ss",
                self._raw.debug_name,
                self._test_stuck_time,
            )
        self._counter += 1

    @contextmanager
    def disable(self):
        if not self._watchdog_active:
            raise RuntimeError(
                f"Watchdog {self._raw.debug_name}: disable() entered while "
                "already inactive; disable() requires an active watchdog."
            )
        self._watchdog_active = False
        try:
            yield
        finally:
            if self._watchdog_active:
                raise RuntimeError(
                    f"Watchdog {self._raw.debug_name}: reactivated inside a "
                    "disable() context; only disable() may restore it."
                )
            self._watchdog_active = True


class _WatchdogNoop(Watchdog):
    __slots__ = ()

    def set_active(self, active: bool) -> None:
        pass

    @property
    def is_active(self) -> bool:
        return False

    def feed(self) -> None:
        return

    @contextmanager
    def disable(self):
        yield


class WatchdogRaw:
    def __init__(
        self,
        debug_name: str,
        get_counter: Callable[[], int],
        is_active: Callable[[], bool],
        watchdog_timeout: float,
        soft: bool = False,
        dump_info: Optional[Callable[[], str]] = None,
        diagnostic_timeout: Optional[float] = None,
    ) -> None:
        _require_watchdog_number(watchdog_timeout, "watchdog_timeout")
        if diagnostic_timeout is not None:
            _require_watchdog_number(diagnostic_timeout, "diagnostic_timeout")
        self.debug_name = debug_name
        self.get_counter = get_counter
        self.is_active = is_active
        self.watchdog_timeout = watchdog_timeout
        self.diagnostic_timeout = float(
            diagnostic_timeout if diagnostic_timeout is not None
            else min(DEFAULT_DIAGNOSTIC_TIMEOUT_S, self.watchdog_timeout)
        )
        self.soft = soft
        self.dump_info = dump_info

        parent = psutil.Process().parent()
        self.parent_process = parent or psutil.Process()
        t = threading.Thread(target=self._watchdog_thread, daemon=True)
        t.start()

    def _watchdog_thread(self) -> None:
        try:
            while True:
                self._watchdog_once()
        except Exception as exc:
            logger.error(
                "%s watchdog thread crashed: %s",
                self.debug_name,
                exc,
                exc_info=True,
            )

    def _watchdog_once(self) -> None:
        watchdog_last_counter = 0
        watchdog_last_time = time.perf_counter()

        while True:
            current = time.perf_counter()
            if self.is_active():
                current_counter = self.get_counter()
                if watchdog_last_counter == current_counter:
                    if current > watchdog_last_time + self.watchdog_timeout:
                        break
                else:
                    watchdog_last_counter = current_counter
                    watchdog_last_time = current
            time.sleep(self.watchdog_timeout / 2)

        diagnostics_timed_out = False
        try:
            diag_budget = self.diagnostic_timeout
            if self.dump_info is not None:
                info_msg, diagnostics_timed_out = _run_bounded_diagnostic(
                    self.debug_name, "dump_info", self.dump_info,
                    timeout=diag_budget,
                )
                if info_msg:
                    logger.error("%s debug info:\n%s", self.debug_name, info_msg)

            _, pyspy_timed_out = _run_bounded_diagnostic(
                self.debug_name, "pyspy_dump_schedulers",
                lambda: _invoke_pyspy_dump(diag_budget), timeout=diag_budget,
            )
            diagnostics_timed_out |= pyspy_timed_out
            logger.error(
                "%s watchdog timeout (watchdog_timeout=%s, soft=%s)",
                self.debug_name,
                self.watchdog_timeout,
                self.soft,
            )
            for stream in (sys.stderr, sys.stdout):
                try:
                    stream.flush()
                except Exception as exc:
                    logger.error(
                        "%s watchdog stream flush failed: %s",
                        self.debug_name, exc, exc_info=True,
                    )
        finally:
            if not self.soft:
                try:
                    if not diagnostics_timed_out:
                        time.sleep(min(
                            DEFAULT_TERMINATION_GRACE_S, self.watchdog_timeout,
                        ))
                finally:
                    try:
                        self.parent_process.send_signal(signal.SIGQUIT)
                    except psutil.NoSuchProcess:
                        return
