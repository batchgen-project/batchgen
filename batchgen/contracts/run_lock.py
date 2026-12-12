"""Shared file locks for runtime liveness.

Responsibility: Hold a shared lock while a process participates in a run.
Owns: None (stateless). The caller owns the open lock file.
Depends on: Standard library file operations and POSIX advisory locks.
Out of scope: Runtime admission, directory creation and stale run cleanup.
"""

from __future__ import annotations

import fcntl
import os
from pathlib import Path
from typing import BinaryIO, Optional

MODULE_CONTRACT = {
    "purpose": "Acquire and release a process's share of the run lock.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

# Name of the per-run liveness lock inside a run's runtime directory. Every
# process of the run holds it LOCK_SH for its whole life, so a later run of the
# same instance proves the previous run is dead by taking it LOCK_EX.
RUN_LOCK_NAME = "run.lock"


class RuntimeLockError(RuntimeError):
    """Raised when a conflicting runtime already owns an admission lock."""


def close_lock_file(file_obj: BinaryIO | None) -> None:
    """Best-effort unlock and close for admission and run lock files."""
    if file_obj is None or file_obj.closed:
        return
    try:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    try:
        file_obj.close()
    except OSError:
        pass


def hold_run_lock(runtime_dir: Path | str, *, create: bool = False) -> BinaryIO:
    """Take this run's liveness lock LOCK_SH and return the open file.

    The caller must keep the returned file alive for its whole process life: the
    kernel drops the lock when the last descriptor closes, however the process
    died, so a successful LOCK_EX by a later run proves every process of this
    run is gone.  Only the server process creates the file; a worker that cannot
    find it is looking at a runtime directory its server never prepared.
    """
    path = Path(runtime_dir) / RUN_LOCK_NAME
    flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    if create:
        flags |= os.O_CREAT
    try:
        fd = os.open(path, flags, 0o600)
    except FileNotFoundError as exc:
        raise RuntimeLockError(f"run lock is missing: {path}") from exc
    file_obj = os.fdopen(fd, "r+b", buffering=0)
    try:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_SH)
    except BaseException:
        file_obj.close()
        raise
    return file_obj


def release_run_lock(file_obj: Optional[BinaryIO]) -> None:
    """Drop this process's share of the run lock before the dir is removed."""
    close_lock_file(file_obj)
