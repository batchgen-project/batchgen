"""Node-local shared memory for CPU tensors.

Responsibility: Map shared CPU tensor storage across worker processes on a node.
Owns: Linux memfd descriptors and their memory mappings.
Depends on: Shared file descriptors, query book coordination and PyTorch tensor views.
Out of scope: Choosing pool sizes or managing tensor contents.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Allocate and map anonymous node-shared CPU tensors backed by Linux "
        "memfd descriptors shared across local worker processes."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "NodeSharedMemfd.fd",
        "NodeSharedMemfd.mapping",
    ),
    "allowed_collaborators": (
        "batchgen.runtime.memfd",
        "batchgen.worker.state.query_book",
    ),
}

import logging
import mmap
import os
from typing import Callable, Tuple

import torch

from batchgen.runtime.memfd import create_memfd
from batchgen.worker.state.query_book import QueryBookPoolCapacityError


class NodeSharedMemfd:
    """Owns one process's view of an anonymous node-shared memfd region.

    Keeps the mmap alive for the lifetime of the tensor pointing into it, and
    holds the fd open just until every local rank has opened its own view via
    ``/proc/<creator_pid>/fd/<N>``; ``release_fd()`` drops the fd while the
    mapping stays valid so an already-released fd never shortens the region's
    life.
    """

    def __init__(self, fd: int, mapping):
        self.fd = fd
        self.mapping = mapping

    def release_fd(self) -> None:
        if self.fd < 0:
            return
        try:
            os.close(self.fd)
        except OSError as exc:
            logging.warning(
                "NodeSharedMemfd.release_fd: os.close(%d) failed: %s",
                self.fd,
                exc,
            )
        self.fd = -1


def allocate_node_shared_int64(
    label: str,
    rows: int,
    width: int,
    is_creator: bool,
    exchange: Callable[[int, int], Tuple[int, int]],
    barrier: Callable[[], None],
) -> Tuple[torch.Tensor, NodeSharedMemfd]:
    """Map ONE int64 ``[rows, width]`` CPU tensor per node into every worker.

    ``is_creator`` must be true on exactly one rank per node. The creator makes
    an UNNAMED memfd (``ftruncate`` guarantees it is zero-filled) and the rest
    open it through ``/proc/<creator_pid>/fd/<N>``. ``label`` is only the
    ``memfd:`` tag visible in ``/proc/<pid>/fd`` and ``/proc/<pid>/maps``.

    ``exchange(pid, fd) -> (creator_pid, creator_fd)`` publishes this rank's
    identity and returns the node creator's. ``barrier`` guards the other end:
    no fd may be released until every rank has mapped the region.
    """
    nbytes = rows * width * 8
    fd = -1
    if is_creator:
        fd = create_memfd(label)
        os.ftruncate(fd, nbytes)
    creator_pid, creator_fd = exchange(os.getpid(), fd)
    if not is_creator:
        if creator_pid < 0 or creator_fd < 0:
            raise RuntimeError(
                f"no rank published a memfd for the '{label}' input_ids region "
                f"(got pid={creator_pid}, fd={creator_fd})"
            )
        fd = os.open(
            f"/proc/{creator_pid}/fd/{creator_fd}", os.O_RDWR | os.O_CLOEXEC
        )
    try:
        size = os.fstat(fd).st_size
        if size < nbytes:
            raise QueryBookPoolCapacityError(
                f"shared input_ids memfd '{label}' is {size} bytes, "
                f"need {nbytes} ({rows} rows x {width} tokens x 8B)"
            )
        mapping = mmap.mmap(
            fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )
    except BaseException:
        os.close(fd)
        raise
    # Admissions can later mutate this persistent mapping outside InferenceMode.
    with torch.inference_mode(False):
        buf = torch.frombuffer(
            mapping, dtype=torch.int64, count=rows * width
        ).view(rows, width)
    # Nobody may release an fd until every rank has mapped it.
    barrier()
    return buf, NodeSharedMemfd(fd, mapping)


def allocate_node_shared_tensor(
    label: str,
    rows: int,
    width: int,
    dtype: torch.dtype,
    is_creator: bool,
    exchange: Callable[[int, int], Tuple[int, int]],
    barrier: Callable[[], None],
) -> Tuple[torch.Tensor, NodeSharedMemfd]:
    """Map one anonymous node-shared CPU tensor into every local worker.

    The creator publishes its memfd identity through ``exchange``. All ranks
    then map the same fixed-size region and wait at ``barrier`` before any
    caller can release its descriptor.
    """
    if dtype not in (torch.uint8, torch.int32, torch.int64):
        raise ValueError(f"unsupported shared tensor dtype: {dtype}")
    if rows <= 0 or width <= 0:
        raise ValueError(f"shared tensor shape must be positive, got ({rows}, {width})")
    element_bytes = torch.empty((), dtype=dtype).element_size()
    nbytes = rows * width * element_bytes
    fd = -1
    if is_creator:
        fd = create_memfd(label)
        os.ftruncate(fd, nbytes)
    creator_pid, creator_fd = exchange(os.getpid(), fd)
    if not is_creator:
        if creator_pid < 0 or creator_fd < 0:
            raise RuntimeError(
                f"no rank published a memfd for '{label}' "
                f"(got pid={creator_pid}, fd={creator_fd})"
            )
        fd = os.open(
            f"/proc/{creator_pid}/fd/{creator_fd}", os.O_RDWR | os.O_CLOEXEC
        )
    try:
        size = os.fstat(fd).st_size
        if size < nbytes:
            raise QueryBookPoolCapacityError(
                f"shared memfd '{label}' is {size} bytes, need {nbytes}"
            )
        mapping = mmap.mmap(
            fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
        )
        with torch.inference_mode(False):
            buf = torch.frombuffer(
                mapping, dtype=dtype, count=rows * width
            ).view(rows, width)
    except BaseException:
        os.close(fd)
        raise
    barrier()
    return buf, NodeSharedMemfd(fd, mapping)
