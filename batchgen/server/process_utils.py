"""Process management utilities."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Process lifecycle helpers and host-weight budget lookup via the composition root.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.worker.engine.composition_root",
        "batchgen.worker.process_lifecycle",
    ),
}

import logging
import os
import signal
import sys
import threading
from pathlib import Path
from typing import Optional

import psutil

from batchgen.worker.process_lifecycle import (
    PR_SET_PDEATHSIG,
    _exit_process,
    _set_pdeathsig,
    die_with_parent,
    install_worker_signal_handlers,
)

__all__ = (
    "BATCHGEN_SHM_PREFIXES",
    "DEFAULT_HUGEPAGE_SIZE",
    "MODEL_BYTE_SIZES",
    "PR_SET_PDEATHSIG",
    "UnknownModelByteSizeError",
    "_exit_process",
    "_set_pdeathsig",
    "calculate_hugepages",
    "cleanup_shm_files",
    "die_with_parent",
    "get_declared_host_weight_budgets",
    "get_hugepage_size",
    "get_model_aux_host_state",
    "get_model_byte_size",
    "install_worker_signal_handlers",
    "kill_process_tree",
)

logger = logging.getLogger(__name__)

# Known BatchGen shared memory prefixes
# These are used for safe cleanup to avoid deleting files from other applications
BATCHGEN_SHM_PREFIXES = (
    "shm_",           # Parameter server main memory: /shm_<uuid>
    "skel_",          # Skeleton state dict: skel_<timestamp>_<random>
    "batchgen_skel_", # Temp skeleton files: batchgen_skel_*.pt
    "batchgen_",      # General BatchGen prefix
)

# The model weight and tensor-metadata regions are anonymous memfds in every
# mode, hugetlbfs included, so this run creates no named model region for a
# supervisor to attribute and records no model SHM provenance.

# Default hugepage size (2MB) used as fallback if detection fails
DEFAULT_HUGEPAGE_SIZE = 2 * 1024 * 1024

# Model byte_size lookup table declared by the model layer and resolved via
# composition_root so the server layer carries no hardcoded model names.
from batchgen.worker.engine.composition_root import (
    UnknownModelByteSizeError,
    get_declared_host_weight_budgets,
)
from batchgen.worker.engine.composition_root import (
    get_model_aux_host_state as _get_model_aux_host_state,
    get_model_byte_size as _get_model_byte_size,
)

MODEL_BYTE_SIZES = get_declared_host_weight_budgets()


def get_model_byte_size(model_name: str) -> int:
    """Resolve the model-layer host weight byte budget for ``model_name``."""
    return _get_model_byte_size(model_name)


def get_model_aux_host_state(
    model_name: str, *, cache_dir=None, kv_dtype: str = "bfloat16"
):
    """Resolve the model-layer auxiliary host arena model for ``model_name``."""
    return _get_model_aux_host_state(model_name, cache_dir=cache_dir, kv_dtype=kv_dtype)


def get_hugepage_size() -> int:
    """Get system hugepage size in bytes from /proc/meminfo.

    Hugepage sizes vary by architecture:
    - x86_64: 2 MB (default) or 1 GB
    - ARM64: 2 MB (default) or 1 GB
    - ARM64 (64K pages): 512 MB

    Returns:
        Hugepage size in bytes. Defaults to 2MB if detection fails.
    """
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("Hugepagesize:"):
                    # Format: "Hugepagesize:     2048 kB"
                    parts = line.split()
                    size_kb = int(parts[1])
                    return size_kb * 1024  # Convert KB to bytes
    except (IOError, ValueError, IndexError) as e:
        logger.debug(f"Failed to read hugepage size from /proc/meminfo: {e}")

    # Default to 2MB if detection fails
    return DEFAULT_HUGEPAGE_SIZE


def calculate_hugepages(byte_size: int) -> int:
    """Calculate required hugepages for given model size.

    NOTE: byte_size values from model configs (70GB, 675GB, etc.)
    already include buffer, so no additional buffer is added.

    Args:
        byte_size: Model size in bytes (already includes buffer)

    Returns:
        Number of hugepages required
    """
    hugepage_size = get_hugepage_size()
    num_pages = (byte_size + hugepage_size - 1) // hugepage_size  # ceil division

    logger.info(
        f"Hugepages: {byte_size / (1024**3):.1f} GB model, "
        f"{hugepage_size / (1024**2):.0f} MB pages, "
        f"{num_pages} pages required"
    )
    return num_pages


def kill_process_tree(
    parent_pid, include_parent: bool = True, skip_pid: int = None
):
    """Kill the process and all its child processes."""
    # Remove sigchld handler to avoid spammy logs.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGCHLD, signal.SIG_DFL)

    if parent_pid is None:
        parent_pid = os.getpid()
        include_parent = False

    try:
        itself = psutil.Process(parent_pid)
    except psutil.NoSuchProcess:
        return

    children = itself.children(recursive=True)
    for child in children:
        if child.pid == skip_pid:
            continue
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass

    if include_parent:
        try:
            if parent_pid == os.getpid():
                itself.kill()
                sys.exit(0)

            itself.kill()

            # Sometime processes cannot be killed with SIGKILL (e.g, PID=1 launched by kubernetes),
            # so we send an additional signal to kill them.
            itself.send_signal(signal.SIGQUIT)
        except psutil.NoSuchProcess:
            pass


def cleanup_shm_files(
    shm_prefix: Optional[str] = "batchgen",
    shm_dir: Optional[Path] = None,
) -> int:
    """Clean up shared memory files in /dev/shm safely using Python.

    This function only deletes files matching known BatchGen prefixes,
    avoiding the unsafe 'rm -rf /dev/shm/*' pattern that could affect
    other applications.

    Args:
        shm_prefix: Prefix to match shared memory files. If None, matches all
                   known BATCHGEN_SHM_PREFIXES. Default is 'batchgen'.
        shm_dir: Directory holding the POSIX shared-memory objects. Defaults to
                 /dev/shm; the dead-run reclaim tests inject a temporary dir.

    Returns:
        Number of files removed.
    """
    shm_dir = Path("/dev/shm") if shm_dir is None else Path(shm_dir)
    if not shm_dir.exists():
        logger.debug("%s does not exist", shm_dir)
        return 0

    # Determine which prefixes to match
    if shm_prefix is not None:
        prefixes = (shm_prefix,)
    else:
        # Clean all known BatchGen prefixes (NOT all files in /dev/shm)
        prefixes = BATCHGEN_SHM_PREFIXES

    removed = 0

    try:
        for entry in shm_dir.iterdir():
            # Skip non-files (directories, sockets, etc.)
            if not entry.is_file():
                continue

            # Only delete files matching our prefixes
            if not any(entry.name.startswith(p) for p in prefixes):
                continue

            try:
                entry.unlink()
                logger.debug(f"Removed {entry}")
                removed += 1
            except PermissionError:
                logger.warning(f"Permission denied: {entry}")
            except OSError as e:
                logger.warning(f"Failed to remove {entry}: {e}")

    except (PermissionError, OSError) as e:
        logger.warning(f"Error accessing {shm_dir}: {e}")

    if removed > 0:
        logger.info(f"Cleaned up {removed} shared memory files from {shm_dir}")

    return removed
