# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
#  you may not use this file except in compliance with the license.             #
#  see the license at                                                           #
#                                                                               #
#                  http://www.apache.org/licenses/license-2.0                   #
# ---------------------------------------------------------------------------- #

"""NUMA topology, placement policy and per-node memory facts.

Responsibility: Read the host's NUMA topology (online nodes, the cpuset's
memory nodes, the task mempolicy, per-node CPUs and memory, GPU PCIe
affinity), resolve the node set a host allocation may use, and apply a task
placement (CPU affinity plus mempolicy).
Owns: None (stateless; every call reads the kernel's current facts).
Depends on: Linux sysfs/procfs, the ``set_mempolicy(2)``/``get_mempolicy(2)``
syscalls through libc, and NVML or ``nvidia-smi`` for GPU PCIe bus ids.
Out of scope: Allocating or first-touching memory (the C++ parameter server
and host KV backend do that with the node set resolved here).

Every reader degrades to "no NUMA facts" (an empty tuple or ``None``) on a
host without NUMA sysfs -- macOS, or a kernel built without NUMA -- so a
caller can tell "no restriction" from "restricted to these nodes". Every
request that names nodes explicitly is validated and refused loudly instead:
an allocation the operator pinned to a node must never silently land on
another one.

Raw syscalls are used because the runtime images ship ``libnuma.so.1``
without its development headers (see ``core/numa_compat.h``), and the Python
``os`` module exposes CPU affinity but no mempolicy.
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Iterator, Mapping, Optional, Sequence, Tuple, Union

MODULE_CONTRACT = {
    "purpose": "Read NUMA topology, resolve allowed host-allocation nodes, and apply task CPU/mempolicy placement.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

logger = logging.getLogger(__name__)

# set_mempolicy(2) modes (uapi/linux/mempolicy.h).
MPOL_DEFAULT = 0
MPOL_PREFERRED = 1
MPOL_BIND = 2
MPOL_INTERLEAVE = 3
MPOL_LOCAL = 4
# get_mempolicy(2) flags.
MPOL_F_NODE = 1 << 0
MPOL_F_ADDR = 1 << 1
MPOL_F_MEMS_ALLOWED = 1 << 2
# Mode flags the kernel ORs into the returned mode (STATIC_NODES,
# RELATIVE_NODES, NUMA_BALANCING); the mode itself is what remains.
_MPOL_MODE_FLAGS = (1 << 15) | (1 << 14) | (1 << 13)

_SYS_SET_MEMPOLICY = {"x86_64": 238, "amd64": 238, "aarch64": 237, "arm64": 237}
_SYS_GET_MEMPOLICY = {"x86_64": 239, "amd64": 239, "aarch64": 236, "arm64": 236}

# A nodemask buffer of this many bits covers every MAX_NUMNODES a distro
# kernel is built with (CONFIG_NODES_SHIFT <= 10); get_mempolicy(2) refuses
# a buffer smaller than the kernel's node id range with EINVAL.
_GET_MEMPOLICY_MASK_BITS = 1024

# Read at call time so tests can point them at a fake tree.
SYSFS_NODE_ROOT = "/sys/devices/system/node"
SYSFS_PCI_DEVICES_ROOT = "/sys/bus/pci/devices"
PROC_SELF_STATUS = "/proc/self/status"

#: Bound on the ``nvidia-smi`` query, so a wedged driver cannot hang a launch.
NVIDIA_SMI_TIMEOUT_S = 30.0

#: /sys/devices/system/node/node<N>/meminfo fields every NumaMemInfo carries.
_REQUIRED_MEMINFO_FIELDS = ("MemTotal", "MemFree", "FilePages", "SReclaimable", "Shmem")


class NumaPlacementError(RuntimeError):
    """A NUMA placement request cannot be honoured on this host."""


# --------------------------------------------------------------------------- #
#  Low-level readers                                                          #
# --------------------------------------------------------------------------- #


def parse_cpulist(text: str) -> Tuple[int, ...]:
    """Parse a kernel list format (``"0-3,8,10-11"``) into sorted ids.

    The same format serves cpulists, node lists and ``*_allowed_list``.
    An empty string (a CPU-less memory node) is the empty tuple.
    """

    ids = set()
    for part in filter(None, (piece.strip() for piece in text.strip().split(","))):
        low, sep, high = part.partition("-")
        try:
            first = int(low)
            last = int(high) if sep else first
        except ValueError as error:
            raise ValueError(f"malformed kernel list entry {part!r} in {text!r}") from error
        if first < 0 or last < first:
            raise ValueError(f"malformed kernel list range {part!r} in {text!r}")
        ids.update(range(first, last + 1))
    return tuple(sorted(ids))


_WARNED_UNREADABLE_PATHS: set[str] = set()
_WARNED_NVML_IMPORT = False


def _read_text(path: Union[str, Path]) -> Optional[str]:
    try:
        return Path(path).read_text()
    except OSError as error:
        key = str(path)
        if key not in _WARNED_UNREADABLE_PATHS:
            _WARNED_UNREADABLE_PATHS.add(key)
            logger.warning("Failed to read NUMA sysfs/procfs path %s: %s", key, error)
        return None
        return None


def _numa_syscall_number(table: Mapping[str, int]) -> Optional[int]:
    if not sys.platform.startswith("linux"):
        return None
    return table.get(platform.machine())


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL(None, use_errno=True)


def _nodemask(nodes: Iterable[int]) -> Tuple[ctypes.Array, int]:
    """A ``unsigned long`` nodemask holding ``nodes`` and its word count."""

    nodes = tuple(nodes)
    words = (max(nodes) // 64 + 1) if nodes else 1
    mask = (ctypes.c_ulong * words)()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    return mask, words


def _nodes_of_mask(mask: ctypes.Array) -> Tuple[int, ...]:
    return tuple(
        word_index * 64 + bit
        for word_index, word in enumerate(mask)
        for bit in range(64)
        if word >> bit & 1
    )


def _sched_getaffinity() -> Tuple[int, ...]:
    """The calling thread's CPU affinity (the inherited cpuset), or ``()``."""

    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return ()
    return tuple(sorted(getter(0)))


def _sched_setaffinity(cpus: Iterable[int]) -> None:
    os.sched_setaffinity(0, set(cpus))


def _get_mempolicy(flags: int = 0) -> Optional[Tuple[int, Tuple[int, ...]]]:
    """``get_mempolicy(2)`` of the calling thread: ``(mode, nodes)``.

    With ``flags=0`` this is the thread's task policy (``MPOL_BIND`` with its
    nodemask after ``numactl --membind``); with ``MPOL_F_MEMS_ALLOWED`` the
    mode is meaningless and the nodes are the cpuset's memory nodes. ``None``
    when the syscall is unavailable (not Linux, unknown architecture) or
    fails; the reason of a failure is logged.
    """

    number = _numa_syscall_number(_SYS_GET_MEMPOLICY)
    if number is None:
        return None
    mode = ctypes.c_int(0)
    mask = (ctypes.c_ulong * (_GET_MEMPOLICY_MASK_BITS // 64))()
    libc = _libc()
    if libc.syscall(
        ctypes.c_long(number),
        ctypes.byref(mode),
        mask,
        ctypes.c_ulong(_GET_MEMPOLICY_MASK_BITS),
        None,
        ctypes.c_ulong(flags),
    ) != 0:
        logger.warning(
            "get_mempolicy(flags=%#x) failed: %s; the task mempolicy is unknown",
            flags,
            os.strerror(ctypes.get_errno()),
        )
        return None
    return mode.value & ~_MPOL_MODE_FLAGS, _nodes_of_mask(mask)


# --------------------------------------------------------------------------- #
#  Topology facts                                                             #
# --------------------------------------------------------------------------- #


def online_numa_nodes() -> Tuple[int, ...]:
    """Online NUMA node ids, or ``()`` on a host without NUMA sysfs."""

    text = _read_text(Path(SYSFS_NODE_ROOT) / "online")
    return parse_cpulist(text) if text is not None else ()


def node_cpulist(node_id: int) -> Tuple[int, ...]:
    """CPUs of ``node_id`` (``()`` for a CPU-less node or a missing node)."""

    text = _read_text(Path(SYSFS_NODE_ROOT) / f"node{int(node_id)}" / "cpulist")
    return parse_cpulist(text) if text is not None else ()


def cpuset_mems_allowed() -> Optional[Tuple[int, ...]]:
    """Memory nodes the task's cpuset allows (``Mems_allowed_list``).

    ``None`` when ``/proc/self/status`` does not carry the field (not Linux),
    which means the cpuset imposes no known restriction.
    """

    text = _read_text(PROC_SELF_STATUS)
    if text is None:
        return None
    for line in text.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() == "Mems_allowed_list":
            return parse_cpulist(value)
    return None


def active_membind_nodes() -> Optional[Tuple[int, ...]]:
    """The nodemask of an active ``MPOL_BIND`` task policy, else ``None``.

    A launcher started under ``numactl --membind=<nodes>`` has already
    narrowed where this process may allocate; resolving placement from the
    cpuset alone would widen it back to every node the cpuset allows.
    """

    policy = _get_mempolicy(0)
    if policy is None:
        return None
    mode, nodes = policy
    if mode != MPOL_BIND or not nodes:
        return None
    return nodes


def numa_syscalls_available() -> bool:
    """Whether this process can set a task mempolicy at all."""

    return _numa_syscall_number(_SYS_SET_MEMPOLICY) is not None


# --------------------------------------------------------------------------- #
#  Per-node memory                                                            #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class NumaMemInfo:
    """One node's ``/sys/devices/system/node/node<N>/meminfo``, in bytes.

    ``fields`` carries every line of the file: ``kB`` values scaled to
    bytes, unitless values (``HugePages_*`` counts) as read.
    """

    node: int
    mem_total_bytes: int
    mem_free_bytes: int
    file_pages_bytes: int
    sreclaimable_bytes: int
    shmem_bytes: int
    fields: Mapping[str, int] = field(default_factory=dict)

    @property
    def nonreclaimable_bytes(self) -> int:
        """Bytes in use that the kernel cannot reclaim on demand.

        ``FilePages`` includes ``Shmem`` (tmpfs and memfd pages are page
        cache that can never be dropped), so only the non-shmem part of the
        page cache and ``SReclaimable`` slab count as reclaimable.
        """

        reclaimable = max(0, self.file_pages_bytes - self.shmem_bytes) + self.sreclaimable_bytes
        return max(0, self.mem_total_bytes - self.mem_free_bytes - reclaimable)


def numa_node_meminfo(node_id: int) -> NumaMemInfo:
    """Parse ``node<node_id>/meminfo``. Raises :class:`NumaPlacementError`
    when the node has no meminfo or the file lacks a required field."""

    node_id = int(node_id)
    path = Path(SYSFS_NODE_ROOT) / f"node{node_id}" / "meminfo"
    text = _read_text(path)
    if text is None:
        raise NumaPlacementError(f"NUMA node {node_id} has no readable meminfo at {path}")
    fields: Dict[str, int] = {}
    for line in text.splitlines():
        # "Node 0 MemTotal:       263842800 kB" / "Node 0 HugePages_Free:     0"
        head, sep, value = line.partition(":")
        if not sep:
            continue
        words = head.split()
        if len(words) != 3 or words[0] != "Node":
            continue
        if int(words[1]) != node_id:
            raise NumaPlacementError(
                f"{path} reports node {words[1]} in line {line.strip()!r}"
            )
        parts = value.split()
        if not parts:
            continue
        amount = int(parts[0])
        if len(parts) > 1 and parts[1] == "kB":
            amount *= 1024
        fields[words[2]] = amount
    missing = [name for name in _REQUIRED_MEMINFO_FIELDS if name not in fields]
    if missing:
        raise NumaPlacementError(f"{path} lacks {', '.join(missing)}")
    return NumaMemInfo(
        node=node_id,
        mem_total_bytes=fields["MemTotal"],
        mem_free_bytes=fields["MemFree"],
        file_pages_bytes=fields["FilePages"],
        sreclaimable_bytes=fields["SReclaimable"],
        shmem_bytes=fields["Shmem"],
        fields=dict(fields),
    )


# --------------------------------------------------------------------------- #
#  GPU PCIe affinity                                                          #
# --------------------------------------------------------------------------- #


def sysfs_pci_address(bus_id: str) -> str:
    """NVML/``nvidia-smi`` bus id (``00000000:3B:00.0``) as the sysfs device
    name (``0000:3b:00.0``): a 4-hex-digit domain, lower case."""

    text = bus_id.strip()
    domain, sep, rest = text.partition(":")
    if not sep or rest.count(":") != 1 or "." not in rest:
        raise NumaPlacementError(f"unrecognized PCI bus id {bus_id!r}")
    try:
        domain_value = int(domain, 16)
    except ValueError as error:
        raise NumaPlacementError(f"unrecognized PCI bus id {bus_id!r}") from error
    return f"{domain_value:04x}:{rest.lower()}"


def _nvml_bus_ids(identifiers: Sequence[str]) -> Optional[Dict[str, str]]:
    """Bus ids through NVML, or ``None`` when ``pynvml`` is unavailable."""

    global _WARNED_NVML_IMPORT
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError as error:
        if not _WARNED_NVML_IMPORT:
            _WARNED_NVML_IMPORT = True
            logger.warning(
                "pynvml is unavailable (%s); resolving GPU PCIe affinity via nvidia-smi",
                error,
            )
        return None
        return None
    try:
        pynvml.nvmlInit()
    except Exception as error:  # noqa: BLE001 - fall back to nvidia-smi
        logger.info("NVML unavailable (%s); resolving GPU PCIe affinity with nvidia-smi", error)
        return None
    try:
        result: Dict[str, str] = {}
        for identifier in identifiers:
            if identifier.isdigit():
                handle = pynvml.nvmlDeviceGetHandleByIndex(int(identifier))
            else:
                handle = pynvml.nvmlDeviceGetHandleByUUID(identifier)
            bus_id = pynvml.nvmlDeviceGetPciInfo(handle).busId
            result[identifier] = bus_id.decode() if isinstance(bus_id, bytes) else str(bus_id)
        return result
    except Exception as error:  # noqa: BLE001 - name the GPU NVML refused
        raise NumaPlacementError(f"NVML cannot resolve the PCIe bus id of GPU(s) {list(identifiers)}: {error}") from error
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _run_nvidia_smi(argv: Sequence[str]) -> str:
    return subprocess.run(
        list(argv), check=True, capture_output=True, text=True, timeout=NVIDIA_SMI_TIMEOUT_S
    ).stdout


def _nvidia_smi_bus_ids(identifiers: Sequence[str]) -> Dict[str, str]:
    argv = ("nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader")
    try:
        output = _run_nvidia_smi(argv)
    except (OSError, subprocess.SubprocessError) as error:
        raise NumaPlacementError(
            f"cannot resolve GPU PCIe affinity: {' '.join(argv)} failed: {error}"
        ) from error
    by_key: Dict[str, str] = {}
    for line in output.splitlines():
        fields = [piece.strip() for piece in line.split(",")]
        if len(fields) != 3:
            continue
        index, uuid, bus_id = fields
        by_key[index] = bus_id
        by_key[uuid] = bus_id
    unknown = [identifier for identifier in identifiers if identifier not in by_key]
    if unknown:
        raise NumaPlacementError(
            f"nvidia-smi lists no GPU {unknown}; known GPUs: "
            f"{sorted(key for key in by_key if not key.isdigit())}"
        )
    return {identifier: by_key[identifier] for identifier in identifiers}


def gpu_numa_nodes(gpu_uuids_or_indices: Iterable[Union[str, int]]) -> Dict[str, int]:
    """The NUMA node each GPU's PCIe device attaches to, keyed by ``str(gpu)``.

    GPUs are named by UUID (``GPU-...``) or by physical ``nvidia-smi``
    index (not a ``CUDA_VISIBLE_DEVICES``-relative ordinal). A device whose
    ``numa_node`` reads ``-1`` (firmware gave no affinity) is placed on node
    0 only on a single-node host; on a multi-node host that guess could put
    every page on the wrong socket, so it is refused by name.
    """

    identifiers = [str(gpu).strip() for gpu in gpu_uuids_or_indices]
    if not identifiers:
        return {}
    bus_ids = _nvml_bus_ids(identifiers)
    if bus_ids is None:
        bus_ids = _nvidia_smi_bus_ids(identifiers)
    online = online_numa_nodes()
    single_numa_host = len(online) <= 1
    result: Dict[str, int] = {}
    for identifier in identifiers:
        address = sysfs_pci_address(bus_ids[identifier])
        path = Path(SYSFS_PCI_DEVICES_ROOT) / address / "numa_node"
        text = _read_text(path)
        node = int(text.strip()) if text is not None and text.strip() else -1
        if node < 0:
            if single_numa_host:
                node = online[0] if online else 0
            else:
                raise NumaPlacementError(
                    f"GPU {identifier} (PCI {address}) reports no NUMA affinity "
                    f"({path} is {'missing' if text is None else text.strip()!r}) on a "
                    f"{len(online)}-node host; refusing to guess a node -- name the "
                    "NUMA nodes explicitly or fix the platform's PCIe affinity table"
                )
        elif online and node not in online:
            raise NumaPlacementError(
                f"GPU {identifier} (PCI {address}) attaches to NUMA node {node}, "
                f"which is not online (online: {list(online)})"
            )
        result[identifier] = node
    return result


# --------------------------------------------------------------------------- #
#  Resolving and validating a node set                                        #
# --------------------------------------------------------------------------- #


def _normalize_nodes(node_ids: Iterable[int]) -> Tuple[int, ...]:
    nodes = []
    for node in node_ids:
        if isinstance(node, bool) or int(node) != node or int(node) < 0:
            raise NumaPlacementError(f"NUMA node id {node!r} is not a non-negative integer")
        nodes.append(int(node))
    if len(set(nodes)) != len(nodes):
        raise NumaPlacementError(f"NUMA node list {nodes} names a node more than once")
    return tuple(sorted(nodes))


def _usable_cpus(node_id: int, affinity: Tuple[int, ...]) -> Tuple[int, ...]:
    cpus = node_cpulist(node_id)
    if not affinity:
        return cpus
    allowed = set(affinity)
    return tuple(cpu for cpu in cpus if cpu in allowed)


def validate_allowed_numa_nodes(node_ids: Iterable[int]) -> Tuple[int, ...]:
    """Validate an explicit node set and return it sorted.

    Every node must be online, allowed by the cpuset's ``Mems_allowed``, and
    own at least one CPU this thread may run on (first-touch placement pins
    its threads to those CPUs). Every problem is named in one refusal.
    """

    nodes = _normalize_nodes(node_ids)
    if not nodes:
        raise NumaPlacementError("an explicit NUMA node set must name at least one node")
    online = online_numa_nodes()
    if not online:
        raise NumaPlacementError(
            f"NUMA nodes {list(nodes)} were requested, but this host exposes no "
            f"NUMA topology ({SYSFS_NODE_ROOT}/online is unreadable)"
        )
    mems_allowed = cpuset_mems_allowed()
    affinity = _sched_getaffinity()
    problems = []
    for node in nodes:
        if node not in online:
            problems.append(f"node {node} is not online (online: {list(online)})")
            continue
        if mems_allowed is not None and node not in mems_allowed:
            problems.append(
                f"node {node} is outside the cpuset's Mems_allowed {list(mems_allowed)}"
            )
            continue
        if not _usable_cpus(node, affinity):
            problems.append(
                f"node {node} has no CPU in this process's affinity "
                f"(node CPUs {list(node_cpulist(node))})"
            )
    if problems:
        raise NumaPlacementError(
            f"NUMA node set {list(nodes)} cannot be used: " + "; ".join(problems)
        )
    return nodes


def resolve_effective_numa_nodes(
    explicit_nodes: Optional[Iterable[int]] = None,
) -> Tuple[int, ...]:
    """The node set host allocations of this process may use.

    * ``explicit_nodes`` given: validated (:func:`validate_allowed_numa_nodes`)
      and returned.
    * Otherwise: online nodes ∩ the cpuset's ``Mems_allowed`` ∩ an active
      ``MPOL_BIND`` nodemask, keeping only nodes with a CPU in this thread's
      affinity.
    * ``()`` on a host without NUMA sysfs: no restriction applies.

    Raises :class:`NumaPlacementError` when the constraints leave no node.
    """

    if explicit_nodes is not None:
        return validate_allowed_numa_nodes(explicit_nodes)
    online = online_numa_nodes()
    if not online:
        return ()
    nodes = set(online)
    constraints = [f"online {list(online)}"]
    mems_allowed = cpuset_mems_allowed()
    if mems_allowed is not None:
        nodes &= set(mems_allowed)
        constraints.append(f"Mems_allowed {list(mems_allowed)}")
    membind = active_membind_nodes()
    if membind is not None:
        nodes &= set(membind)
        constraints.append(f"MPOL_BIND {list(membind)}")
    affinity = _sched_getaffinity()
    with_cpus = {node for node in nodes if _usable_cpus(node, affinity)}
    if not with_cpus:
        raise NumaPlacementError(
            "no NUMA node is usable for host allocations: "
            + " ∩ ".join(constraints)
            + f" leaves {sorted(nodes)}, and none of them has a CPU in this "
            f"process's affinity {list(affinity)}"
        )
    return tuple(sorted(with_cpus))


# --------------------------------------------------------------------------- #
#  Applying a placement                                                       #
# --------------------------------------------------------------------------- #


def set_mempolicy(mode: int, nodes: Sequence[int] = ()) -> None:
    """``set_mempolicy(2)`` for the calling thread.

    ``MPOL_DEFAULT`` and ``MPOL_LOCAL`` take no nodes (nor does an empty
    ``MPOL_PREFERRED``, which means local allocation). Raises
    :class:`NumaPlacementError` when the syscall is unavailable or a binding
    mode names no node, and ``OSError`` when the kernel refuses it.
    A thread started afterwards inherits the policy (the kernel copies it on
    clone); threads that already exist keep their own.
    """

    number = _numa_syscall_number(_SYS_SET_MEMPOLICY)
    if number is None:
        raise NumaPlacementError(
            f"set_mempolicy is unavailable on {sys.platform}/{platform.machine()}"
        )
    libc = _libc()
    if not nodes:
        if mode not in (MPOL_DEFAULT, MPOL_LOCAL, MPOL_PREFERRED):
            raise NumaPlacementError(f"mempolicy mode {mode} needs at least one node")
        result = libc.syscall(ctypes.c_long(number), ctypes.c_int(mode), None, ctypes.c_ulong(0))
    else:
        mask, words = _nodemask(nodes)
        result = libc.syscall(
            ctypes.c_long(number), ctypes.c_int(mode), mask, ctypes.c_ulong(words * 64 + 1)
        )
    if result != 0:
        errno = ctypes.get_errno()
        raise OSError(errno, f"set_mempolicy(mode={mode}, nodes={list(nodes)}) failed: {os.strerror(errno)}")


@contextlib.contextmanager
def task_mempolicy(mode: int, nodes: Sequence[int]) -> Iterator[bool]:
    """Run the body under a task mempolicy, then restore the previous one.

    Yields whether the policy is in force. Without the syscalls the body
    runs under the policy it already had (yields ``False``); a refused
    ``set_mempolicy`` is logged and likewise yields ``False``. The previous
    policy is restored rather than reset to ``MPOL_DEFAULT``, so a thread
    started under ``numactl --membind`` keeps its binding afterwards.
    """

    if not numa_syscalls_available():
        yield False
        return
    previous = _get_mempolicy(0)
    try:
        set_mempolicy(mode, nodes)
    except OSError as error:
        logger.warning("%s; the body runs under the existing mempolicy", error)
        yield False
        return
    try:
        yield True
    finally:
        restore_mode, restore_nodes = previous if previous is not None else (MPOL_DEFAULT, ())
        if restore_mode in (MPOL_DEFAULT, MPOL_LOCAL):
            restore_nodes = ()
        try:
            set_mempolicy(restore_mode, restore_nodes)
        except (OSError, NumaPlacementError) as error:
            logger.warning("restoring the previous mempolicy failed: %s", error)


def placement_mode(node_ids: Sequence[int]) -> int:
    """``MPOL_BIND`` for one node, ``MPOL_INTERLEAVE`` across several."""

    if not node_ids:
        raise NumaPlacementError("a placement needs at least one NUMA node")
    return MPOL_BIND if len(node_ids) == 1 else MPOL_INTERLEAVE


def bind_process_or_thread_to_numa(node_ids: Iterable[int], *, strict: bool = True) -> bool:
    """Confine the calling thread (and every thread it starts) to ``node_ids``.

    CPU affinity becomes the union of the nodes' CPUs ∩ the inherited
    affinity, and the mempolicy becomes ``MPOL_BIND`` (one node) or
    ``MPOL_INTERLEAVE`` (several). Called on the main thread before any
    other thread exists, that is the whole process.

    ``strict`` raises :class:`NumaPlacementError` on any failure; otherwise
    the failure is logged, the thread keeps whatever part of the placement
    was applied, and ``False`` is returned. ``True`` means both halves hold.
    """

    try:
        nodes = validate_allowed_numa_nodes(node_ids)
        affinity = _sched_getaffinity()
        cpus = sorted({cpu for node in nodes for cpu in _usable_cpus(node, affinity)})
        try:
            _sched_setaffinity(cpus)
        except OSError as error:
            raise NumaPlacementError(
                f"sched_setaffinity({cpus}) for NUMA nodes {list(nodes)} failed: {error}"
            ) from error
        mode = placement_mode(nodes)
        try:
            set_mempolicy(mode, nodes)
        except OSError as error:
            raise NumaPlacementError(str(error)) from error
    except NumaPlacementError as error:
        if strict:
            raise
        logger.warning("NUMA binding not applied: %s", error)
        return False
    logger.info(
        "Bound to NUMA nodes %s: %d CPU(s), mempolicy %s",
        list(nodes),
        len(cpus),
        "MPOL_BIND" if mode == MPOL_BIND else "MPOL_INTERLEAVE",
    )
    return True


__all__ = [
    "MPOL_BIND",
    "MPOL_DEFAULT",
    "MPOL_INTERLEAVE",
    "MPOL_LOCAL",
    "MPOL_PREFERRED",
    "NumaMemInfo",
    "NumaPlacementError",
    "active_membind_nodes",
    "bind_process_or_thread_to_numa",
    "cpuset_mems_allowed",
    "gpu_numa_nodes",
    "node_cpulist",
    "numa_node_meminfo",
    "numa_syscalls_available",
    "online_numa_nodes",
    "parse_cpulist",
    "placement_mode",
    "resolve_effective_numa_nodes",
    "set_mempolicy",
    "sysfs_pci_address",
    "task_mempolicy",
    "validate_allowed_numa_nodes",
]
