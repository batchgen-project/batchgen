"""Worker lifecycle management and inference bridging for the FastAPI server."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Server-side worker pool process supervisor, parameter-server/host-KV bootstrap, restart and teardown orchestrator.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        'WorkerManager.worker_process',
        'WorkerManager.parameter_server_instance',
        'WorkerManager.host_kv_manager',
        'WorkerManager._generation',
        'WorkerManager._islands',
        'WorkerManager.request_queues',
        'WorkerManager.debug_state',
    ),
    "allowed_collaborators": (
        'batchgen.contracts.parallel_declaration',
        'batchgen.hardware.numa',
        'batchgen.worker.engine.batchgen_worker',
        'batchgen.worker.engine.composition_root',
        'batchgen.kv_cache.dual_host_kv_coordinator',
        'batchgen.kv_cache.host_kv_mananger_config',
        'batchgen.runtime.memfd',
        'batchgen.server.parameter_server_client',
        'batchgen.prefix_reuse.config',
        'batchgen.server.gpu_arch',
        'batchgen.server.process_utils',
        'batchgen.server.restart_coordinator',
        'batchgen.server.runtime_lease',
        'batchgen.server.runtime_locks',
        'batchgen.server.server_args',
        'batchgen.server.weight_store_staging',
        'batchgen.worker.engine.server_worker_main_loop',
        'batchgen.worker.code_identity',
        'batchgen.worker.server_config',
        'batchgen.worker.startup_phases',
    ),
}

import contextlib
from collections import deque
from dataclasses import dataclass
import queue
import gc
import json
import logging
import os
import pickle
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.multiprocessing as mp

from batchgen.contracts.server_debug_state import DebugState
from batchgen.eventlog import process as eventlog_process
from batchgen.kv_cache.host_kv_mananger_config import KVProfileSource, build_host_kv_config
from batchgen.runtime.memfd import create_memfd
from batchgen.runtime.native_loader import core_engine as bg_lib
from batchgen.runtime.utils import config_torch_module_initializer
from batchgen.server.gpu_arch import detect_gpu_arch  # noqa: F401  (re-export)
from batchgen.server.parameter_server_client import ParameterServerClient
from batchgen.server.process_utils import (
    cleanup_shm_files,
    get_hugepage_size,
    get_model_byte_size,
)
from batchgen.server.restart_coordinator import RestartCoordinator
from batchgen.server.runtime_lease import LaneLease
from batchgen.server.runtime_locks import (
    RuntimeLocks,
    hold_run_lock,
    list_run_named_objects,
    reclaim_dead_runs,
    release_run_lock,
)
from batchgen.server.server_args import (
    ServerArgs,
    cluster_fail_fast_enabled,
    parse_host_port,
    validate_shared_runtime_capability,
)
from batchgen.worker.code_identity import CodeIdentity
from batchgen.worker.engine.batchgen_worker import BatchGenWorkerArgs
from batchgen.worker.server_config import ServerConfig
from batchgen.worker.startup_phases import (
    PHASE_STORE_STAGING,
    StartupPhaseRecord,
    StartupPhaseWatchdog,
)

logger = logging.getLogger(__name__)

PARAMETER_SERVER_ENDPOINT_ENV = "BATCHGEN_PARAMETER_SERVER_ENDPOINT"
# A sentinel reaches the worker's ordered C++/Python teardown path.  That path
# must be allowed to finish before the signal fallback can invoke os._exit and
# skip the destructors it exists to run.  The bound still keeps a blocked
# worker from holding server shutdown indefinitely.  Releasing a large
# cudaHostRegister'd weight footprint takes on the order of minutes, so the
# grace must cover that or the fallback kills workers mid-unpin into
# uninterruptible D state.
_WORKER_SENTINEL_GRACE_S = 180.0
# A cohort still parked in its rendezvous has built no engine and mapped no
# weights -- BatchGenWorker is constructed only after the process group and the
# NCCL warmup are done -- so there is nothing for an ordered teardown to
# release and nothing the sentinel can reach: the ranks are inside
# init_process_group, not reading the queue.  Waiting the full grace there buys
# nothing and makes every peer-failure abort cost minutes.
_PRE_RENDEZVOUS_SENTINEL_GRACE_S = 5.0
# A SIGKILL'd worker still cannot be reaped until the kernel finishes
# unpinning its registered pages, which again takes minutes for a large
# cohort.  Proceeding while an owned PID is alive is never safe, so the
# reap wait is long and loud rather than short and fatal.  Observed
# teardowns of a large pinned footprint finished only just inside the
# previous budget, leaving no usable margin, so the budget now covers
# several times the time such a teardown is expected to need.
_WORKER_KILL_REAP_TIMEOUT_S = 900.0
# A worker that needed SIGTERM/SIGKILL cannot name its own exit path: it is
# force-killed while a native collective holds its thread, so no Python runs in
# it again.  The marker is therefore emitted here, by the only process that
# knows a signal replaced an ordered exit.
_WORKER_EXIT_PATH_SIGNAL = "signal-fallback"


def _resolve_local_world_size(
    world_size: int,
    nnodes: int,
    visible_device_count: int,
    *,
    require_exact_visibility: bool = False,
) -> int:
    if nnodes <= 0 or world_size <= 0:
        raise ValueError("world_size and nnodes must be positive")
    if world_size % nnodes != 0:
        raise ValueError(
            f"world_size ({world_size}) must be divisible by nnodes ({nnodes})"
        )
    local_world_size = world_size // nnodes
    if local_world_size > visible_device_count:
        raise ValueError(
            f"world_size ({world_size}) requires {local_world_size} GPUs per "
            f"node, but only {visible_device_count} GPUs are visible"
        )
    if require_exact_visibility and local_world_size != visible_device_count:
        raise ValueError(
            f"shared mode requires exactly {local_world_size} visible GPUs, "
            f"got {visible_device_count}"
        )
    return local_world_size


def _validate_shmem_enabled() -> None:
    """Check that THP shmem is enabled for --fast-init. Raises RuntimeError if not."""
    import re
    sysfs_path = "/sys/kernel/mm/transparent_hugepage/shmem_enabled"
    try:
        with open(sysfs_path) as f:
            line = f.read().strip()
        match = re.search(r'\[(\w+)\]', line)
        active = match.group(1) if match else "unknown"
        if active not in ("always", "within_size"):
            raise RuntimeError(
                f"--fast-init requires shmem_enabled='always' or 'within_size', "
                f"got '{active}'. Fix: echo always > {sysfs_path}"
            )
        logger.info("THP shmem_enabled=%s (OK for --fast-init)", active)
    except FileNotFoundError:
        raise RuntimeError(
            f"--fast-init requires THP support. {sysfs_path} not found."
        )


@dataclass
class _Island:
    index: int
    devices: tuple
    nodes: tuple
    dist_addr: str
    port_base: int
    port_span: int
    kv: Any = None
    aux: Any = None
    prefix: Any = None
    weights: Any = None
    flash_fd: int = -1
    kda_fd: int = -1

    def close(self):
        self.prefix = self.kv = self.aux = self.weights = None
        for name in ("flash_fd", "kda_fd"):
            fd = getattr(self, name)
            if fd >= 0:
                os.close(fd)
                setattr(self, name, -1)


def _port_slices(args, count, lease):
    host, port = args.dist_init_addr.rsplit(":", 1)
    ports = range(int(port), int(port) + count)
    base = args.pynccl_port_base
    end = base + args.pynccl_port_span
    span = args.pynccl_port_span // count
    if (not span or min(base, ports.start) < 1 or max(end, ports.stop) > 65536
            or args.listen_port in ports or args.listen_port in range(base, end)
            or any(p in range(base, end) for p in ports)):
        raise ValueError("invalid or overlapping island listen/dist/PyNccl ports")
    if args.runtime_mode == "shared" and not set(ports).issubset(
        getattr(lease, "dist_init_ports", ())
    ):
        raise ValueError("LaneLease.dist_init_ports must cover every island")
    return [(f"{host}:{p}", base + i * span, span) for i, p in enumerate(ports)]


@contextlib.contextmanager
def _placement(nodes):
    from batchgen.hardware.numa import node_cpulist, placement_mode, task_mempolicy

    original = os.sched_getaffinity(0)
    cpus = original.intersection(cpu for n in nodes for cpu in node_cpulist(n))
    with task_mempolicy(placement_mode(nodes), nodes) as active:
        if not active or not cpus:
            raise RuntimeError(f"cannot bind island to NUMA nodes {nodes}")
        os.sched_setaffinity(0, cpus)
        try:
            yield
        finally:
            os.sched_setaffinity(0, original)


class _Broadcast:
    def __init__(self, queues):
        self.queues = queues

    def put(self, item):
        for channel in self.queues:
            channel.put(item)


def _startup_transient_contract(raw):
    """Extract structural startup-transient contract for cross-island equality.

    Live CUDA counters (allocator_gib, external_gib, retained_gib) vary by a
    few MiB across physical GPUs/islands (matching ``reduce_across_ranks`` in
    ``batchgen.worker.startup_transient``). Islands must still agree on flavor,
    seam, padding_bsz, and availability, with finite non-negative measured
    counters when available.
    """
    if not isinstance(raw, (list, tuple)):
        return raw
    contract = []
    for entry in raw:
        if not isinstance(entry, dict):
            contract.append(entry)
            continue
        unavailable = entry.get("unavailable")
        if unavailable is None and ("allocator_gib" in entry or "external_gib" in entry):
            for key in ("allocator_gib", "external_gib", "retained_gib"):
                val = entry.get(key)
                if val is not None and (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or val < 0
                    or val != val  # NaN
                    or val == float("inf")
                ):
                    raise ValueError(f"invalid startup_transient {key}={val!r}")
        contract.append((
            entry.get("flavor"),
            entry.get("seam"),
            entry.get("padding_bsz"),
            unavailable,
        ))
    return tuple(contract)


class _Responses:
    """Replay startup publications in wire order to the scheduler pump."""

    def __init__(self, wire):
        self.wire = wire
        self.pending = deque()

    def get(self, timeout=None):
        if self.pending:
            return self.pending.popleft()
        return self.wire.get(timeout=timeout)

    def close(self):
        self.wire.close()

    def cancel_join_thread(self):
        self.wire.cancel_join_thread()


class _RankResponses:
    def __init__(self, wire, args, rank):
        self.wire = wire
        self.identity = dict(generation=args.log_cohort, island_id=args.island_id,
                             local_rank=rank)

    def put(self, message, *args, **kwargs):
        self.wire.put(dict(message, **self.identity), *args, **kwargs)


def _island_worker(rank, devices, requests, responses, args, *signals):
    # Only the child changes CUDA visibility. The parent can serve other
    # threads throughout a restart without temporarily exposing a subset.
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    from batchgen.hardware.numa import bind_process_or_thread_to_numa
    bind_process_or_thread_to_numa(args.allowed_numa_nodes)
    from batchgen.worker.engine.server_worker_main_loop import server_worker_main
    server_worker_main(rank, requests, _RankResponses(responses, args, rank), args, *signals)


class _ProcessGroup:
    """One teardown and failure domain for all local spawn contexts."""

    def __init__(self):
        self.contexts = []
        self.processes = []
        self.error_files = []

    def add(self, context):
        self.contexts.append(context)
        self.processes.extend(context.processes)
        self.error_files.extend(getattr(context, "error_files", ()))


class WorkerExitState:
    """Tracks worker failures that require the main process to exit."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._reason: Optional[str] = None
        self._exception: Optional[BaseException] = None

    def set_failure(
        self, reason: str, exc: Optional[BaseException] = None
    ) -> bool:
        with self._lock:
            if self._event.is_set():
                return False
            self._reason = reason
            self._exception = exc
            self._event.set()
            return True

    def is_failed(self) -> bool:
        return self._event.is_set()

    def clear(self) -> None:
        with self._lock:
            self._reason = None
            self._exception = None
            self._event.clear()

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    @property
    def exception(self) -> Optional[BaseException]:
        return self._exception


class WorkerManager:
    """Starts GPU workers and exposes a thread-safe inference API."""

    # Bound on draining the distributed-weight daemon's in-flight remote
    # fetches during a cohort swap. A fetch that does not land within it is a
    # stalled transport, which the daemon latches as fatal.
    _DISTRIBUTED_WEIGHT_SWAP_TIMEOUT_S = 120.0

    # Phases of the coordinated restart, named as in restart_coordinator. Every
    # node runs them in this order and leaves each one only once every peer has
    # acked it: P0 the cohort is quiesced and armed for teardown, P1 the old
    # cohort is reaped and the daemon swap is closed, P2 the new cohort is
    # ready. No node may spawn before P1 is global, or the fresh ranks would
    # rendezvous with a world that still contains a peer's dying ranks.
    _RESTART_PHASE_ARMED = "P0"
    _RESTART_PHASE_TORN_DOWN = "P1"
    _RESTART_PHASE_READY = "P2"

    # Where the kernel ring buffer is read from when an unexpected worker exit
    # is reaped. A container without CAP_SYSLOG cannot open it; the
    # attribution below is then simply unavailable, and the failure path is
    # exactly what it was before.
    _KERNEL_RING_BUFFER_PATH = "/dev/kmsg"
    # Bound on the records one reap reads: the ring buffer holds minutes of
    # history, which is what the attribution needs (the OOM kill is noticed
    # only when the next collective touches the dead rank, which on the
    # 2026-11-03 incident was 2.5 minutes later), and the bound keeps a noisy
    # buffer from holding the monitor thread.
    _KERNEL_RING_BUFFER_MAX_RECORDS = 20000
    # Set once per cohort by _attribute_host_oom: the kernel OOM killer takes
    # exactly ONE process, and everything the server sees afterwards --
    # aborted NCCL communicators on every peer rank, TCPStore broken pipes --
    # is that rank's absence reported by the next collective. Held so the
    # cascade is logged as secondary to it instead of as a cause of its own.
    _host_oom_root_cause: Optional[str] = None
    # Worker pids already looked up in the ring buffer. The monitor hands the
    # same dead cohort over on every poll, so the buffer is read once per
    # newly reaped pid rather than once per poll. Immutable, and replaced
    # rather than mutated, so the class default is safe to share.
    _host_oom_checked_pids = frozenset()
    # This start-up's phase record and the thread that enforces its per-phase
    # budgets, bound for the whole of one start-up (see
    # _start_startup_phase_watchdog). Class defaults, like the two above, so
    # the teardown path can always ask whether a watchdog is running --
    # including on a manager whose construction never reached __init__.
    _startup_phases: Optional[StartupPhaseRecord] = None
    _startup_phase_watchdog: Optional[StartupPhaseWatchdog] = None

    def __init__(
        self,
        server_args: ServerArgs,
        worker_exit_state: Optional[WorkerExitState] = None,
        *,
        debug_state: DebugState,
    ):
        from batchgen.worker.engine.composition_root import (
            ensure_kv_catalog_initialized,
        )

        ensure_kv_catalog_initialized()
        self.args = server_args
        self._islands = []
        self.island_layout = None
        if (getattr(server_args, "decode_moe_ep", None) is not None
                or (getattr(server_args, "prefill_moe_mode", None) == "resident_ep"
                    and getattr(server_args, "prefill_moe_ep", None) is not None)):
            from batchgen.contracts.parallel_declaration import plan_island_layout
            self.island_layout = plan_island_layout(server_args)
            self.num_islands = self.island_layout.num_islands
        if getattr(server_args, "numa_replicated_weights", False) and self.num_islands == 1:
            raise ValueError("NUMA weight replication requires multi-island serving")
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            # Start method may already be set by the parent process.
            pass
        self._mp_ctx = mp.get_context("spawn")
        self.request_queue: Optional[mp.Queue] = None
        self.response_queue: Optional[mp.Queue] = None
        # Cohort-scoped teardown flag; bound with the channels below.
        self._cohort_shutdown_flag: Optional[Any] = None
        self._create_worker_channels()
        self.worker_process = None
        self.started = False
        # The server's debug state (node 0 owns it). Every pool start carries
        # it in the workers' launch arguments; a change on a running pool is
        # published on the admission queue and adopted at a phase entry.
        self.debug_state: DebugState = debug_state
        self.model_info: Dict[str, Any] = {}
        self.args_dict: Dict[str, Any] = {}
        self.parameter_server_instance = None
        self.host_kv_manager = None
        self.host_kv_aux_manager = None
        self.primary_kv_layout: Any = None
        self.distributed_weight_daemon = None
        self.distributed_weight_config = None
        # The server-owned staged copy of the distributed weight store, and
        # the config the daemon and every worker receive: the effective
        # config naming that copy, or the builder's config when it is legacy.
        self._staged_weight_store = None
        self._distributed_weight_config_path: Optional[Path] = None
        self.skeleton_state_dict = None
        # The skeleton state dict lives in an anonymous memfd this process
        # holds open; workers read it back through /proc/<our pid>/fd/<N>.
        self.skeleton_state_dict_file = None
        self.skeleton_memfd_fd = -1
        self._lock = threading.Lock()
        self._worker_exit_state = worker_exit_state or WorkerExitState()
        self._monitor_stop_event = threading.Event()
        self._monitor_thread: Optional[threading.Thread] = None
        self._join_lock = threading.Lock()
        # One owner per cohort teardown: see _handle_worker_failure.
        self._teardown_lock = threading.Lock()
        self._stopping = False
        self._monitor_interval_s = 1.0
        self._ready_event = self._mp_ctx.Event()
        self._fatal_ack_event = self._mp_ctx.Event()
        self.prefix_cache_runtime_config = None
        self.prefix_cache_coordinator = None
        # Durable KDA record map region: an anonymous memfd THIS process
        # owns, like the host-KV and prefix regions, so the per-sequence
        # record store's sequence-id -> pages map survives every worker
        # pool restart. Created lazily on the first spawn, size zero; the
        # first cohort whose model keeps recurrent state sizes it, so a
        # stateless model leaves it empty.
        self._kda_record_map_memfd_fd = -1
        # hy_v4_flash FlashHostPages side-state arena: an anonymous memfd
        # THIS process owns (created lazily on the first spawn, size zero;
        # the first hy_v4_flash cohort sizes it), so the arena survives a
        # worker-pool restart exactly like the host KV pages it indexes.
        self._flash_host_pages_memfd_fd = -1
        # Worker island this manager runs (0 = the single whole-node island
        # every launch uses today) and the NUMA nodes its host allocations
        # may use, resolved once in the common init (empty until then).
        self._island_id = 0
        self._allowed_numa_nodes: Tuple[int, ...] = ()
        self._local_world_size: Optional[int] = None
        self._runtime_dir_created = False
        self._runtime_namespace_owned = False
        self._runtime_locks: Optional[RuntimeLocks] = None
        self._lane_lease: Optional[LaneLease] = None
        # Held LOCK_SH for this process's whole life; see hold_run_lock.
        self._run_lock = None
        self._state = "serving"
        # The cohort this node serves, or is starting, named by the restart
        # epoch that brought it up (_generation_of_epoch); 0 before start-up.
        self._generation = 0
        # (generation, identity) of the newest cohort that published its code
        # identity; see record_code_identity.
        self._code_identity: Optional[Tuple[int, CodeIdentity]] = None
        # The epoch of the cohort being spawned, which its ranks log under.
        self._spawning_epoch = 0
        self._first_ready = False
        self._reconciled_failure = False
        self._main_thread_dispatcher: Optional[Callable[[Callable[[], Any], float], Any]] = None
        self._quiesce_hook: Optional[Callable[[], Any]] = None
        self._resume_hook: Optional[Callable[[], Any]] = None
        self._fail_in_flight_hook: Optional[Callable[[str], int]] = None
        self._scheduler_generation_hook: Optional[Callable[[], Any]] = None
        self._pool_init_params_hook: Optional[Callable[[], Dict[str, Any]]] = None
        self._retire_channels_hook: Optional[Callable[[], Any]] = None
        self._restart_timeout_s = 600.0
        self._last_restart_error: Optional[str] = None
        # (epoch, phase) of the coordinated restart this node is inside, so a
        # shutdown can tell the peers before it drops the control store.
        self._coordinated_phase: Optional[Tuple[int, str]] = None
        # Multi-node only: a fatal error on any node, or a node lost, ends
        # this process after the ordered teardown instead of in workers_down.
        self._cluster_fail_fast = cluster_fail_fast_enabled(server_args)
        self._restart_coordinator = self._build_restart_coordinator()
        if self.args.nnodes > 1:
            logger.info(
                "Cluster fail-fast is %s on node %d of %d",
                "on" if self._cluster_fail_fast else "off",
                self.args.node_rank,
                self.args.nnodes,
            )

    num_islands = 1

    @property
    def response_generation(self):
        return self._spawning_epoch

    def _build_restart_coordinator(self) -> RestartCoordinator:
        """One coordinator per server, inert on a single-node launch.

        The address is only ever read with ``nnodes > 1``; a single-node
        coordinator opens no store, so a server that will never coordinate
        anything also never binds a port for it.
        """
        host, port = "", 0
        if self.args.nnodes > 1:
            host, port = parse_host_port(self.args.restart_control_addr)
        return RestartCoordinator(
            self.args.nnodes, self.args.node_rank, host, port
        )

    def _store_skeleton_state_dict(self, skeleton_state_dict: Dict[str, Any]) -> None:
        """Serialize the skeleton state dict into an anonymous memfd.

        A named file in the runtime dir survives a forced exit of the serving
        processes; a memfd cannot — the kernel reclaims it with its last
        reference however this process died. Workers ``torch.load`` it through
        ``/proc/<our pid>/fd/<N>``, so the descriptor stays open for this
        process's life, well past the point where the last worker has loaded
        it. MFD_CLOEXEC keeps an exec'd child from holding it open instead.
        """
        self._close_skeleton_memfd()
        fd = create_memfd("batchgen_skeleton")
        try:
            # dup so closing the wrapper does not close the descriptor the
            # workers will reach through /proc.
            with os.fdopen(os.dup(fd), "wb") as handle:
                torch.save(skeleton_state_dict, handle)
            size = os.fstat(fd).st_size
        except BaseException:
            os.close(fd)
            raise
        self.skeleton_memfd_fd = fd
        self.skeleton_state_dict_file = f"/proc/{os.getpid()}/fd/{fd}"
        logger.info(
            "Skeleton state dict held in an anonymous memfd, readable at %s "
            "(%d keys, %.2f MB)",
            self.skeleton_state_dict_file,
            len(skeleton_state_dict),
            size / (1024**2),
        )

    def _close_skeleton_memfd(self) -> None:
        """Release the skeleton memfd. Nothing is left behind to unlink."""
        if self.skeleton_memfd_fd >= 0:
            try:
                os.close(self.skeleton_memfd_fd)
            except OSError as e:
                logging.warning(f"Failed to close skeleton memfd: {e}")
            self.skeleton_memfd_fd = -1
        self.skeleton_state_dict_file = None

    def _close_kda_record_map_memfd(self) -> None:
        """Release the durable KDA record map memfd."""
        fd = getattr(self, "_kda_record_map_memfd_fd", -1)
        if fd >= 0:
            try:
                os.close(fd)
            except OSError as e:
                logging.warning(f"Failed to close KDA record map memfd: {e}")
            self._kda_record_map_memfd_fd = -1

    def _prepare_runtime_dir(self) -> None:
        runtime_dir = self.args.runtime_identity.runtime_dir
        runtime_dir.mkdir(mode=0o700, exist_ok=False)
        self._runtime_dir_created = True
        # Create the run's liveness lock before anything else can use the
        # directory: every worker opens this exact file, and only a run whose
        # processes are all gone can be reclaimed by a later start.
        self._run_lock = hold_run_lock(runtime_dir, create=True)
        shm_dir = Path("/dev/shm")
        prefix = self.args.runtime_identity.shm_prefix
        if shm_dir.is_dir() and any(
            entry.name.startswith(prefix) for entry in shm_dir.iterdir()
        ):
            raise RuntimeError(
                f"runtime namespace {prefix!r} already has shared-memory objects"
            )
        self._runtime_namespace_owned = True

    # ---------------------- Public API ----------------------
    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @staticmethod
    def _generation_of_epoch(epoch: int) -> int:
        """The generation of the cohort a restart epoch brings up.

        A cohort is one ``torch.distributed`` world over every node, and a
        peer polls cohort-down keys under the generation it holds, so every
        node must name a cohort alike or a failure one node publishes is never
        read by the others. The restart epoch is that shared name: node 0's
        control store hands it to every node (a single-node coordinator
        counts it locally), and the start-up cohort is epoch 0's. Whichever
        epochs a node failed or never joined, the cohort it serves next is
        named by the epoch that brought it up.
        """
        return int(epoch) + 1

    def record_code_identity(self, cohort: int, identity: Dict[str, Any]) -> None:
        """Record what a cohort runs, as its local rank 0 published it.

        ``cohort`` is the restart epoch that spawned it, so the record names
        the generation the cohort serves even while the restart that brings
        it up is still running. Logged as that generation's one line on this
        node (``CodeIdentity.log_line``), which precedes every request the
        generation serves: the scheduler records it before it marks the
        deployment ready.
        """
        parsed = CodeIdentity.from_dict(identity)
        generation = self._generation_of_epoch(cohort)
        with self._lock:
            self._code_identity = (generation, parsed)
        logger.info("%s", parsed.log_line(generation, self.args.node_rank))

    def record_server_config(self, cohort: int, config: Dict[str, Any]) -> None:
        """Log what a cohort serves with, as its local rank 0 published it.

        The same seam as ``record_code_identity``: ``cohort`` is the restart
        epoch that spawned it, the line is this generation's one
        ``[SERVER_CONFIG]`` line on this node, and the scheduler records it
        before it marks the deployment ready, so it precedes every request
        the generation serves. A multi-node deployment prints one line per
        node, each under its own ``node=`` value.
        """
        parsed = ServerConfig.from_dict(config)
        generation = self._generation_of_epoch(cohort)
        logger.info("%s", parsed.log_line(generation, self.args.node_rank))

    @property
    def code_identity(self) -> Optional[Dict[str, Any]]:
        """The current generation's code identity; None until its cohort
        published one, and after a failed restart (no cohort serves). While a
        restart is in flight the outgoing generation is still the current one
        and its identity stays reported, next to state ``restarting``."""
        with self._lock:
            recorded, generation = self._code_identity, self._generation
        if recorded is None or recorded[0] != generation:
            return None
        return recorded[1].as_dict()

    @property
    def coordinator_error(self) -> Optional[str]:
        """Why the restart control store is unreachable now, if it is."""
        coordinator = self._restart_coordinator
        return coordinator.control_error if coordinator is not None else None

    def set_lifecycle_hooks(
        self,
        *,
        quiesce: Optional[Callable[[], Any]] = None,
        resume: Optional[Callable[[], Any]] = None,
        fail_in_flight: Optional[Callable[[str], int]] = None,
        generation_ready: Optional[Callable[[], Any]] = None,
        pool_init_params: Optional[Callable[[], Dict[str, Any]]] = None,
        retire_channels: Optional[Callable[[], Any]] = None,
    ) -> None:
        self._quiesce_hook = quiesce
        self._resume_hook = resume
        self._fail_in_flight_hook = fail_in_flight
        self._scheduler_generation_hook = generation_ready
        self._pool_init_params_hook = pool_init_params
        self._retire_channels_hook = retire_channels

    def set_main_thread_dispatcher(
        self,
        dispatcher: Optional[Callable[[Callable[[], Any], float], Any]],
    ) -> None:
        """Install the event-loop bridge used when restart starts off-main-thread."""
        self._main_thread_dispatcher = dispatcher

    def status(self) -> Dict[str, Any]:
        coordinator = self._restart_coordinator
        status = {
            "state": self.state,
            "generation": self.generation,
            "code_identity": self.code_identity,
            "workers": len(getattr(self.worker_process, "processes", ()) or ()),
            "node_rank": self.args.node_rank,
            "nnodes": self.args.nnodes,
            "restart_epoch": coordinator.epoch if coordinator is not None else 0,
            "last_restart_error": self._last_restart_error,
            "coordinator_error": (
                coordinator.control_error if coordinator is not None else None
            ),
        }
        # Only node 0 drives the phases, so only there does a per-node ack view
        # describe anything a reader can act on.
        if (
            coordinator is not None
            and coordinator.enabled
            and self.args.node_rank == 0
        ):
            status["peers"] = coordinator.peer_acks()
        daemon = self.distributed_weight_daemon
        if daemon is not None:
            status["distributed_weights"] = json.loads(daemon.status())
        return status

    def _acquire_runtime_admission(self) -> None:
        if self._runtime_locks is not None:
            return
        validate_shared_runtime_capability(self.args)
        if (
            self.args.runtime_mode == "shared"
            and os.getenv(PARAMETER_SERVER_ENDPOINT_ENV)
        ):
            raise ValueError("shared mode rejects an external parameter server")

        self._local_world_size = _resolve_local_world_size(
            self.args.world_size,
            self.args.nnodes,
            torch.cuda.device_count(),
            require_exact_visibility=self.args.runtime_mode == "shared",
        )
        if self.args.runtime_mode == "shared":
            self._lane_lease = LaneLease.acquire(self.args)
        self._runtime_locks = RuntimeLocks.acquire(self.args.runtime_identity)
        # The instance lock is held and this run has no runtime directory yet, so
        # every other directory of this instance belongs to a previous run. Its
        # run id is fresh random hex, so nothing but this scan can ever remove it.
        reclaim_dead_runs(self.args.runtime_identity)

    # ---------------------- Startup phase watchdog ----------------------
    def _startup_phase_slot_labels(self) -> List[str]:
        """One label per slot of the record, as the CRIT line names it.

        Slot 0 is this process, which runs the phases that precede the
        workers; the local ranks follow it, named by their GLOBAL rank so a
        multi-node log names the same rank the launch does. Workers find
        their slot with ``startup_phase_slot(island_id, local_rank, ...)``;
        this manager runs the single island 0, whose ranks take slots
        ``1 + local_rank``.
        """
        local_world_size = self._local_world_size or 0
        if self.num_islands > 1:
            return [f"node {self.args.node_rank} server"] + [
                f"island {i} local_rank {rank}"
                for i in range(self.num_islands)
                for rank in range(self.island_layout.island_size)
            ]
        first_global_rank = self.args.node_rank * local_world_size
        return [f"node {self.args.node_rank} server"] + [
            f"node {self.args.node_rank} rank {first_global_rank + local_rank}"
            for local_rank in range(local_world_size)
        ]

    def _server_startup_phase(self, phase: str):
        """Report one of THIS process's startup phases into slot 0."""
        record = self._startup_phases
        if record is None:
            return contextlib.nullcontext()
        return record.reporter(0).phase(phase)

    def _start_startup_phase_watchdog(self) -> None:
        """Bind this start-up's phase record and watch it until readiness.

        Started before the first long phase and before any worker exists: the
        record carries this process's own staging phase as well as every
        rank's, and the workers inherit it through ``mp.spawn``.
        """
        labels = self._startup_phase_slot_labels()
        self._startup_phases = StartupPhaseRecord.create(len(labels), self._mp_ctx)
        watchdog = StartupPhaseWatchdog(
            self._startup_phases,
            labels,
            self._fail_startup_phase_breach,
            scale=self.args.startup_phase_timeout_scale,
        )
        self._startup_phase_watchdog = watchdog
        watchdog.start()
        logger.info(
            "Startup phase watchdog armed over %d slots (budget scale %.2f)",
            len(labels),
            self.args.startup_phase_timeout_scale,
        )

    def _stop_startup_phase_watchdog(self) -> None:
        watchdog, self._startup_phase_watchdog = self._startup_phase_watchdog, None
        if watchdog is None:
            return
        watchdog.stop()

    def _fail_startup_phase_breach(self, reason: str) -> None:
        """End a start-up that has stopped inside one phase.

        The watchdog has already logged one CRITICAL line per stuck slot, so
        the evidence is in the log BEFORE anything is torn down -- that is the
        whole point of this path. The failure itself then takes the ordinary
        worker-fatal route: before readiness it publishes this node's reason
        to the peers, which are waiting in the same rendezvous, and ends this
        process, so the whole multi-node group aborts instead of spinning.
        """
        self.report_worker_fatal(reason)

    def start(self) -> None:
        if self.started:
            return
        try:
            self._start_impl()
        except BaseException as exc:
            # The peers' ranks wait in the same rendezvous, so they hear why
            # this node failed rather than only that its heartbeat stopped. A
            # failure the exit state already holds was published where it was
            # set, or came from a peer and needs no echo.
            if (
                isinstance(exc, Exception)
                and not self._worker_exit_state.is_failed()
            ):
                self._restart_coordinator.publish_down(
                    self.generation, f"startup failed: {exc}"
                )
            try:
                self.stop()
            except BaseException:
                logger.exception("Runtime rollback failed after startup error")
            raise

    def _exchange_run_identity(self) -> None:
        """Give every node node 0's run directory name before any worker exists.

        Node 0 named the run when it configured logging; the other nodes have
        buffered their records since and bind to that name here. A node that
        never learns it still writes its buffered records, under a directory of
        its own, and then fails startup: it cannot serve without node 0.
        """
        coordinator = self._restart_coordinator
        if not coordinator.enabled:
            return
        if self.args.node_rank == 0:
            run = eventlog_process.current_run()
            if run is None:
                raise RuntimeError("node 0 configured logging without a run identity")
            coordinator.publish_run_identity(run.to_json())
            return
        try:
            run = eventlog_process.RunIdentity.from_json(
                coordinator.wait_run_identity()
            )
        except Exception as exc:
            fallback = eventlog_process.RunIdentity(
                self.args.runtime_identity.run_id, time.time()
            )
            try:
                eventlog_process.bind_run(fallback)
            except Exception:
                # Never hide why startup fails behind a logging problem.
                logger.exception("Binding the fallback log run failed")
            logger.critical(
                "Node %d did not receive the run identity from node 0; logs of "
                "this node are under run %s instead: %s",
                self.args.node_rank,
                fallback.run_id,
                exc,
            )
            raise
        eventlog_process.bind_run(run)
        logger.info(
            "Node %d joined run %s for logging", self.args.node_rank, run.run_id
        )

    def _start_impl(self) -> None:
        import time as _time

        self.primary_kv_layout = BatchGenWorkerArgs.resolve_primary_kv_layout(
            self.args.model, self.args.kv_dtype
        )
        startup_start = _time.monotonic()
        # The start-up cohort is restart epoch 0's on every node, named before
        # any of it exists: a failure this node publishes while it is still
        # starting must carry the name a peer that is already ready polls
        # under.
        with self._lock:
            self._generation = self._generation_of_epoch(0)
        self._spawning_epoch = 0
        self._acquire_runtime_admission()

        self._stopping = False
        self._monitor_stop_event.clear()
        self._ready_event.clear()
        self._fatal_ack_event.clear()
        self._prepare_runtime_dir()
        # Armed before the first long phase below, and stopped once the cohort
        # is ready (or by stop() on a failed start-up).
        self._start_startup_phase_watchdog()

        # Opened before the long model-loading phases: a peer connects to node
        # 0's store as soon as its own process starts, and every node spends
        # minutes loading weights before it would otherwise be reachable.
        self._restart_coordinator.start()
        self._exchange_run_identity()
        # Watched from here on, not from readiness: a peer that fails or
        # vanishes during the minutes of loading below must abort this
        # start-up too, and this node's heartbeat must cover those minutes.
        self._start_restart_follower()

        from batchgen.hardware.numa import resolve_effective_numa_nodes

        self._allowed_numa_nodes = resolve_effective_numa_nodes()
        logger.info("Server NUMA nodes: %s", self._allowed_numa_nodes or "unrestricted")

        if self.args.fast_init:
            _validate_shmem_enabled()
            self._compact_memory()

        if self.args.distributed_weight_config is not None:
            self._stage_distributed_weight_store()
            self._start_distributed_weight_daemon()

        if self.args.enable_hugetlbfs:
            byte_size = get_model_byte_size(self.args.model)
            self._config_hugepages(byte_size)

        import sys as _diag_sys
        def _diag(msg):
            print(f"[DIAG {_time.time():.3f}] {msg}", flush=True)
            _diag_sys.stdout.flush()

        _diag(">>> config_torch_module_initializer")
        config_torch_module_initializer()
        _diag("<<< config_torch_module_initializer")
        if self.num_islands > 1:
            self._prepare_islands()
        elif self.args.host_kv_cache_size:
            kv_start = _time.monotonic()
            try:
                _diag(">>> allocate_host_kv_cache")
                result = self.allocate_host_kv_cache(
                    self.args.host_kv_cache_size,
                    self.args.model,
                    kv_dtype=self.args.kv_dtype,
                    primary_shm_name=self.args.runtime_identity.host_kv_shm_name,
                    aux_shm_name=self.args.runtime_identity.host_kv_aux_shm_name,
                    enable_thp=self.args.fast_init,
                    allowed_numa_nodes=self._allowed_numa_nodes,
                    primary_kv_layout=self.primary_kv_layout,
                )
                _diag("<<< allocate_host_kv_cache")
                if isinstance(result, tuple):
                    self.host_kv_manager, self.host_kv_aux_manager = result
                else:
                    self.host_kv_manager = result
                    self.host_kv_aux_manager = None
            except Exception as exc:
                # --host-kv-cache-size asked for a host KV cache; serving
                # without it (or, for a DSA model, without its indexer
                # region) would be a different server than the one launched.
                raise RuntimeError(
                    f"Host KV cache allocation failed for --model "
                    f"{self.args.model!r}: {exc}"
                ) from exc
            logger.info("[startup] Host KV cache allocated in %.2fs",
                        _time.monotonic() - kv_start)

        model_start = _time.monotonic()
        _diag(">>> _load_model_resources")
        if self.num_islands > 1 and self.args.numa_replicated_weights:
            self._load_socket_weights()
        else:
            self._load_model_resources()
        _diag("<<< _load_model_resources")
        logger.info("[startup] Model resources loaded in %.2fs",
                    _time.monotonic() - model_start)

        if self.args.enable_prefix_cache and self.num_islands == 1:
            self._initialize_prefix_cache_owner()

        spawn_start = _time.monotonic()
        _diag(">>> _spawn_workers")
        if self.distributed_weight_daemon is not None:
            _diag(">>> distributed_weight_daemon.wait_ready")
            # Shared deadline with the daemon's peer-connect budget: the
            # Python wait outlasts bootstrap_timeout_s by a 420 s margin.
            # load_distributed_weight_config always normalizes the key in.
            bootstrap_timeout_s = int(
                self.distributed_weight_config["bootstrap_timeout_s"]
            )
            self.distributed_weight_daemon.wait_ready(
                float(bootstrap_timeout_s + 420)
            )
            _diag("<<< distributed_weight_daemon.wait_ready")
        try:
            self._spawn_workers()
            _diag("<<< _spawn_workers")
            _diag(">>> _start_worker_monitor")
            self._start_worker_monitor()
            _diag("<<< _start_worker_monitor")
            _diag(">>> _wait_for_workers_ready")
            self._wait_for_workers_ready()
            _diag("<<< _wait_for_workers_ready")
        except Exception:
            self._shutdown_prefix_cache_owner()
            raise
        finally:
            # Every phase this watchdog covers is behind the cohort now,
            # whether it became ready or failed.
            self._stop_startup_phase_watchdog()
        logger.info("[startup] Workers ready in %.2fs",
                    _time.monotonic() - spawn_start)

        self.started = True
        with self._lock:
            self._state = "serving"
            self._first_ready = True
            self._reconciled_failure = False
            # A fresh cohort owns no earlier cohort's root cause, and its pids
            # have not been looked up in the ring buffer.
            self._host_oom_root_cause = None
            self._host_oom_checked_pids = frozenset()
        logger.info(
            "[startup] Total server startup: %.2fs (fast_init=%s, GPUs=%s)",
            _time.monotonic() - startup_start,
            self.args.fast_init,
            torch.cuda.device_count(),
        )

    def stop(self) -> None:
        if self._stopping:
            return
        # A start-up that failed before readiness never reached the stop above,
        # so its watchdog is still polling a record nothing will advance again.
        self._stop_startup_phase_watchdog()
        has_partial_runtime = any(
            (
                self.started,
                self._runtime_dir_created,
                self._runtime_namespace_owned,
                self._runtime_locks is not None,
                self._lane_lease is not None,
                self._run_lock is not None,
                self.worker_process is not None,
                self.distributed_weight_daemon is not None,
                getattr(self, "_staged_weight_store", None) is not None,
                bool(self.model_info.get("shm_name")),
                bool(self.model_info.get("tensor_meta_shm_name")),
                self.skeleton_state_dict_file is not None,
            )
        )
        if not has_partial_runtime:
            return
        self._stopping = True
        worker_teardown_safe = self.worker_process is None
        artifacts_cleaned = False
        shutdown_start = time.monotonic()
        try:
            self._monitor_stop_event.set()
            # A coordinated restart in flight here would otherwise leave every
            # peer waiting at its next barrier until the shared deadline.
            self._publish_restart_stopping()
            # Before any teardown: the follower must not start a coordinated
            # restart, or report a peer's cohort as down, while this node is
            # shutting down. Also releases node 0's hold on the control port.
            self._restart_coordinator.close()
            logger.info("Stopping WorkerManager...")

            # Stop the monitor thread
            if self._monitor_thread is not None:
                self._monitor_thread.join(timeout=5)
                self._monitor_thread = None

            # Worker teardown closes the daemon control sockets. Mark the daemon as
            # stopping first so those expected disconnects are not recorded as a
            # transport failure; full daemon teardown still follows worker exit.
            if self.distributed_weight_daemon is not None:
                self.distributed_weight_daemon.prepare_stop()

            if self.worker_process is not None:
                try:
                    self._stop_workers()
                finally:
                    logging.getLogger("uvicorn.error").info(
                        "[shutdown] worker processes elapsed=%.3fs",
                        time.monotonic() - shutdown_start,
                    )
            worker_teardown_safe = True

            if self.distributed_weight_daemon is not None:
                self.distributed_weight_daemon.stop()
                self.distributed_weight_daemon = None
        finally:
            try:
                # Clean only resources owned by this immutable run. The model
                # regions are outside this run's SHM namespace, so they are
                # released through their C++ owner instead.
                if worker_teardown_safe:
                    # Drop the prefix-cache owner (an anonymous memfd) before
                    # the namespace sweep. Only a real owner has a runtime
                    # config; isolated test managers have neither.
                    if getattr(self, "prefix_cache_runtime_config", None) is not None:
                        self._shutdown_prefix_cache_owner()
                    if self._runtime_namespace_owned:
                        cleanup_shm_files(self.args.runtime_identity.shm_prefix)
                    if self.parameter_server_instance is not None:
                        model_release_start = time.monotonic()
                        self.parameter_server_instance = None
                        gc.collect()
                        logging.getLogger("uvicorn.error").info(
                            "[shutdown] model SHM owner release elapsed=%.3fs",
                            time.monotonic() - model_release_start,
                        )
                    # Both model regions are anonymous memfds in every mode, so
                    # dropping the owner above is the whole release: the labels
                    # name no object a supervisor could find afterwards.
                    self.model_info.pop("shm_name", None)
                    self.model_info.pop("tensor_meta_shm_name", None)

                    self._close_skeleton_memfd()
                    # Workers are gone, so nothing maps the Flash host-page
                    # arena any more; this was its last holder.
                    self._close_flash_host_pages_memfd()
                    for island in getattr(self, "_islands", ()):
                        island.close()
                    self._close_kda_record_map_memfd()
                    self._release_staged_weight_store()
                    runtime_dir = self.args.runtime_identity.runtime_dir
                    # Last holder of this run's liveness lock, and the lock file
                    # lives in the directory removed next.
                    release_run_lock(self._run_lock)
                    self._run_lock = None
                    if self._runtime_dir_created and runtime_dir.is_dir():
                        import shutil
                        shutil.rmtree(runtime_dir)
                    artifacts_cleaned = True
                else:
                    logger.error(
                        "Preserving runtime artifacts because owned worker "
                        "termination was not confirmed"
                    )
            finally:
                if artifacts_cleaned:
                    self._runtime_dir_created = False
                    self._runtime_namespace_owned = False
                    self.worker_process = None
                self.started = False
                self._stopping = False
                if artifacts_cleaned:
                    if self._lane_lease is not None:
                        self._lane_lease.close()
                        self._lane_lease = None
                    if self._runtime_locks is not None:
                        self._runtime_locks.close()
                        self._runtime_locks = None
                if artifacts_cleaned:
                    logger.info("WorkerManager stopped")
                else:
                    logger.error(
                        "WorkerManager stop incomplete; admission locks remain held"
                    )
                logging.getLogger("uvicorn.error").info(
                    "[shutdown] worker manager elapsed=%.3fs clean=%s",
                    time.monotonic() - shutdown_start,
                    artifacts_cleaned,
                )

    def _publish_restart_stopping(self) -> None:
        """Fail this node's remaining phases of the restart it is inside.

        The current phase's ack may already be ``ok`` (written on entering
        its barrier, which ``fail_phase`` never overwrites), so every later
        phase is failed too: the peers then stop at their very next barrier
        instead of waiting for an ack this node will never write.
        """
        current = self._coordinated_phase
        if current is None:
            return
        epoch, phase = current
        phases = (
            self._RESTART_PHASE_ARMED,
            self._RESTART_PHASE_TORN_DOWN,
            self._RESTART_PHASE_READY,
        )
        for remaining in phases[phases.index(phase):]:
            try:
                self._restart_coordinator.fail_phase(epoch, remaining, "stopping")
            except Exception:
                logger.warning(
                    "Could not publish the shutdown to restart peers",
                    exc_info=True,
                )
                return

    def _cohort_past_rendezvous(self) -> bool:
        """Whether this cohort's ranks completed their process-group join.

        The rendezvous completes for all ranks at once, so the first rank to
        store the flag speaks for the whole cohort.  An absent flag (a manager
        with no cohort bound) is treated as past it, which keeps the long,
        safe grace.
        """
        flag = self._cohort_rendezvous_flag
        return flag is None or flag.value != 0

    def _stop_workers(self) -> None:
        """Signal only the original child processes, never a reused numeric PID."""
        stop_start = time.monotonic()
        processes = self.worker_process.processes
        if not processes:
            raise RuntimeError("worker process context has no child processes")
        pidfds = []
        # Some Python builds (e.g. conda's) lack the pidfd APIs. The workers are
        # our own unreaped children, whose PIDs cannot be reused, and
        # Process.terminate()/kill() signal only a child not yet reaped, so
        # they are an equally safe fallback.
        use_pidfd = hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal")

        def send(proc, pidfd, sig):
            if pidfd is None:
                (proc.kill if sig == signal.SIGKILL else proc.terminate)()
                return
            try:
                signal.pidfd_send_signal(pidfd, sig)
            except ProcessLookupError:
                pass

        with self._join_lock:
            try:
                # An unjoined child cannot have its PID reused. Open handles
                # before joining; the handles remain bound to these children.
                for proc in processes:
                    if proc.exitcode is None:
                        pidfds.append(
                            (proc, os.pidfd_open(proc.pid) if use_pidfd else None)
                        )

                # Let an idle worker leave its main loop normally first.  This
                # gives its C++ storage objects a chance to release CUDA
                # registrations and mappings before the signal fallback uses
                # os._exit().  Workers blocked in NCCL or otherwise unable to
                # consume the sentinel still follow the existing pidfd path.
                #
                # The out-of-band flag goes first, before the sentinel: a rank
                # blocked in a collective consumes neither the sentinel (only
                # rank 0 reads the queue) nor the status broadcast (itself a
                # collective), so the flag is the only signal that reaches it.
                # Its watchdog gives the graceful path a short window and then
                # aborts this worker's communicators, which frees the blocked
                # collective so the rank can leave its loop and run the same
                # ordered teardown.  The grace and signal fallback below are
                # unchanged and remain the safety net.
                #
                # This is a plain store into lock-free shared memory, so it
                # cannot block.  That matters because this runs under
                # _teardown_lock: anything that could block here would strand
                # the teardown owner, which is exactly how the Event-based
                # version of this signal failed.
                if self._cohort_shutdown_flag is not None:
                    self._cohort_shutdown_flag.value = 1
                sentinel_sent = False
                try:
                    self.request_queue.put(None)
                    sentinel_sent = True
                except Exception:
                    logger.warning("Failed to signal worker shutdown", exc_info=True)

                grace_s = _WORKER_SENTINEL_GRACE_S if sentinel_sent else 0.0
                # A cohort that never got past its rendezvous holds nothing an
                # ordered exit has to release, and no rank is reading the
                # queue, so the sentinel cannot be consumed at all.  See
                # _PRE_RENDEZVOUS_SENTINEL_GRACE_S; the post-rendezvous grace
                # above is unchanged.
                if sentinel_sent and not self._cohort_past_rendezvous():
                    grace_s = _PRE_RENDEZVOUS_SENTINEL_GRACE_S
                deadline = time.monotonic() + grace_s
                for proc in processes:
                    proc.join(timeout=max(0, deadline - time.monotonic()))

                remaining = [
                    (proc, fd) for proc, fd in pidfds if proc.exitcode is None
                ]
                # Any worker that needs a signal did not run its ordered
                # teardown, so this shutdown is abnormal and what it leaves
                # behind has to be named in the log.
                signal_fallback_used = bool(remaining)
                # Name the exit path per worker here rather than in the worker.
                # A force-killed worker is stopped while a native collective
                # owns its thread, so it never runs Python again and can never
                # log its own marker; this process is the only one that knows a
                # signal replaced an ordered exit, and for which rank.
                positions = {id(proc): index for index, proc in enumerate(processes)}
                for proc, _ in remaining:
                    logging.getLogger("uvicorn.error").info(
                        "[shutdown] worker exit path=%s rank-idx=%s pid=%s",
                        _WORKER_EXIT_PATH_SIGNAL,
                        positions.get(id(proc), "unknown"),
                        proc.pid,
                    )
                for proc, pidfd in remaining:
                    send(proc, pidfd, signal.SIGTERM)

                deadline = time.monotonic() + 5
                for proc, _ in remaining:
                    proc.join(timeout=max(0, deadline - time.monotonic()))

                # A child may finish during the SIGTERM grace period. Reap
                # only handles that are still live; sending SIGKILL to a
                # child that already exited obscures the shutdown result and
                # breaks fake-pidfd tests.
                remaining = [
                    (proc, fd) for proc, fd in remaining if proc.exitcode is None
                ]

                logging.getLogger("uvicorn.error").info(
                    "[shutdown] worker SIGTERM grace elapsed=%.3fs remaining=%d",
                    time.monotonic() - stop_start,
                    len(remaining),
                )
                if remaining:
                    logger.warning("Workers did not exit gracefully, force-killing...")
                for proc, pidfd in remaining:
                    send(proc, pidfd, signal.SIGKILL)
                deadline = time.monotonic() + _WORKER_KILL_REAP_TIMEOUT_S
                next_progress_log = time.monotonic() + 30
                while remaining and time.monotonic() < deadline:
                    for proc, _ in remaining:
                        proc.join(timeout=1)
                    remaining = [
                        (proc, fd) for proc, fd in remaining if proc.exitcode is None
                    ]
                    if remaining and time.monotonic() >= next_progress_log:
                        next_progress_log = time.monotonic() + 30
                        logging.getLogger("uvicorn.error").info(
                            "[shutdown] waiting for SIGKILL'd workers to be "
                            "reaped (page unpin in progress) elapsed=%.3fs "
                            "remaining=%d",
                            time.monotonic() - stop_start,
                            len(remaining),
                        )
                logging.getLogger("uvicorn.error").info(
                    "[shutdown] worker SIGKILL/reap elapsed=%.3fs remaining=%d",
                    time.monotonic() - stop_start,
                    sum(proc.exitcode is None for proc in processes),
                )

                if signal_fallback_used:
                    identity = self.args.runtime_identity
                    # The runtime dir is still ours here; stop() removes it once
                    # teardown is confirmed, so only name it as a leftover when
                    # something else of this run also survives.
                    leftovers = [
                        name
                        for name in list_run_named_objects(
                            identity.shm_prefix, identity.runtime_dir
                        )
                        if name != str(identity.runtime_dir)
                    ]
                    if leftovers:
                        remains = "Left behind for this run: " + ", ".join(leftovers)
                    else:
                        remains = (
                            "Nothing named remains for this run beyond its runtime "
                            "directory, which stop() removes; the model and KV "
                            "regions are anonymous memfds the kernel reclaims."
                        )
                    logger.warning(
                        "Workers exited abnormally: the SIGTERM/SIGKILL fallback "
                        "replaced their ordered teardown. %s",
                        remains,
                    )

                surviving_pids = [
                    proc.pid for proc in processes if proc.exitcode is None
                ]
                if surviving_pids:
                    raise RuntimeError(
                        "worker teardown left live owned PIDs; preserving runtime "
                        f"artifacts for investigation: {surviving_pids}"
                    )
            finally:
                for _, pidfd in pidfds:
                    if pidfd is not None:
                        os.close(pidfd)

    def get_worker_exit_state(self) -> WorkerExitState:
        return self._worker_exit_state

    def report_worker_fatal(self, reason: str, *, persisted: bool = False) -> None:
        """Enter workers_down after the existing pool_shutdown fatal path."""
        self._fatal_ack_event.set()
        if persisted:
            self._reconciled_failure = True
        self._handle_worker_failure(reason, None)

    def _set_state(self, expected: str, new: str) -> None:
        with self._lock:
            if self._state != expected:
                raise RuntimeError(
                    f"invalid worker state transition {self._state!r} -> {new!r}; "
                    f"expected {expected!r}"
                )
            self._state = new

    def _call_spawn_on_main_thread(self, fn: Callable[[], Any], timeout_s: float) -> Any:
        if threading.current_thread() is threading.main_thread():
            return fn()
        if self._main_thread_dispatcher is None:
            raise RuntimeError("worker respawn requires a main-thread dispatcher")
        return self._main_thread_dispatcher(fn, timeout_s)

    def _create_worker_channels(self) -> None:
        """Bind a fresh request/response queue pair for the next cohort.

        The channels are cohort-scoped: every worker generation gets its own
        pair, so nothing a previous cohort wrote is ever read again.

        The cohort's shutdown flag is bound here for the same reason.  It is
        the out-of-band teardown signal: the queue sentinel below reaches only
        rank 0, and the status tensor the other ranks learn shutdown from is
        itself a collective, so a rank blocked in NCCL is reachable by
        neither.  The flag reaches every local rank directly, and rotating it
        with the cohort keeps a new generation from ever starting up already
        holding the previous teardown's flag.

        It is deliberately a ``RawValue``, i.e. shared memory with NO lock and
        NO wake handshake.  ``multiprocessing.Event`` cannot be used here: its
        ``set()`` goes through ``Condition.notify``, which blocks on
        ``_woken_count`` while any registered waiter is a dead process, so the
        teardown owner itself would deadlock on the very failure this signal
        exists for.  Setting this flag is a plain store that cannot block, and
        the worker side polls it.

        The cohort's rendezvous flag is bound here for the same reasons, in the
        opposite direction: each rank stores 1 once its ``init_process_group``
        returns, and the teardown owner LOADS it to size the sentinel grace.
        That load happens under ``_teardown_lock`` while ranks may already be
        dead, so it must not be an ``mp.Event`` either -- ``is_set()`` takes the
        Event's condition lock, which a rank killed inside ``set()`` can still
        hold.
        """
        self.request_queues = [self._mp_ctx.Queue() for _ in range(self.num_islands)]
        self.request_queue = self.request_queues[0]
        self.response_queue = self._mp_ctx.Queue()
        if self.num_islands > 1:
            self.request_queue = _Broadcast(self.request_queues)
            self.response_queue = _Responses(self.response_queue)
            self._island_ready = [self._mp_ctx.Event() for _ in self.request_queues]
            self._ready_event = self._mp_ctx.Event()
            self._fatal_ack_event = self._mp_ctx.Event()
        self._cohort_shutdown_flag = self._mp_ctx.RawValue("b", 0)
        self._cohort_rendezvous_flag = self._mp_ctx.RawValue("b", 0)

    def _abandon_worker_channels(self) -> None:
        """Release the previous cohort's queues WITHOUT reading them.

        A worker killed mid-write leaves a frame whose length header is
        readable but whose payload never arrives.  Any later read of that
        queue -- including a nominally non-blocking ``get_nowait()``, which
        polls the pipe and only then reads it -- therefore blocks forever
        inside ``recv_bytes()``, with no timeout and no exception.  Teardown
        force-kills the cohort, so a partial frame is an expected outcome and
        the only safe handling is to abandon the channel unread.

        The feeder thread may already be broken, so both steps are advisory:
        ``cancel_join_thread()`` keeps a half-written buffer from blocking
        this process, and ``close()`` releases the descriptors.
        """
        for label, channel in (
            *(("request", q) for q in getattr(self, "request_queues", [self.request_queue])),
            ("response", self.response_queue),
        ):
            if channel is None:
                continue
            for step in ("cancel_join_thread", "close"):
                action = getattr(channel, step, None)
                if action is None:
                    continue
                try:
                    action()
                except Exception:
                    logger.warning(
                        "Abandoning the %s channel: %s failed",
                        label,
                        step,
                        exc_info=True,
                    )
        self.request_queues = []
        self.request_queue = None
        self.response_queue = None
        # The flags belong to the cohort that was just torn down; the next
        # one's are created with its channels.
        self._cohort_shutdown_flag = None
        self._cohort_rendezvous_flag = None

    def _reset_prefix_cache_state(self) -> None:
        coordinator = getattr(self, "prefix_cache_coordinator", None)
        if coordinator is None:
            return
        reset = getattr(coordinator, "reset", None)
        if reset is None:
            raise RuntimeError("prefix-cache coordinator lacks reset")
        reset()

    def _reset_kda_record_map(self) -> None:
        fd = getattr(self, "_kda_record_map_memfd_fd", -1)
        if fd < 0:
            return
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            os.ftruncate(fd, 0)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)

    def _release_host_kv_sequences(self) -> None:
        managers = [self.host_kv_manager, self.host_kv_aux_manager]
        if self.num_islands > 1:
            managers = [m for island in self._islands for m in (island.kv, island.aux)]
        for manager in managers:
            if manager is None:
                continue
            release_all = getattr(manager, "release_all_sequences", None)
            if release_all is None:
                raise RuntimeError("host-KV manager lacks release_all_sequences")
            release_all()

    def _verify_post_reconcile_state(self) -> None:
        log = logging.getLogger("uvicorn.error")
        for label, manager in (
            ("primary", self.host_kv_manager),
            ("aux", self.host_kv_aux_manager),
        ):
            if manager is None:
                continue
            get_audited = getattr(manager, "get_audited_stats", None)
            if get_audited is None:
                continue
            stats = get_audited()
            audit = getattr(stats, "audit", None)
            prefix_resident = (
                int(audit.prefix_resident_pages) if audit is not None else 0
            )
            live_pages = (
                int(audit.live_sequence_pages) if audit is not None else 0
            )
            delta = int(audit.page_identity_delta) if audit is not None else 0
            if (
                int(stats.num_free_pages) != int(stats.num_total_pages)
                or int(getattr(stats, "num_used_pages", 0)) != 0
                or int(getattr(stats, "num_active_sequences", 0)) != 0
                or live_pages != 0
                or prefix_resident != 0
                or delta != 0
            ):
                raise RuntimeError(
                    f"post-reconcile host-KV ({label}) invariant violated: "
                    f"free={stats.num_free_pages}/{stats.num_total_pages} "
                    f"used={getattr(stats, 'num_used_pages', 0)} "
                    f"active_seqs={getattr(stats, 'num_active_sequences', 0)} "
                    f"live_pages={live_pages} "
                    f"prefix_resident={prefix_resident} delta={delta}"
                )
            log.info(
                "[reconcile] host-KV (%s) free=%d/%d prefix_resident=%d delta=%d",
                label,
                int(stats.num_free_pages),
                int(stats.num_total_pages),
                prefix_resident,
                delta,
            )

        coordinator = getattr(self, "prefix_cache_coordinator", None)
        if coordinator is not None:
            get_stats = getattr(coordinator, "get_stats", None)
            if get_stats is not None:
                pstats = get_stats()
                if (
                    int(pstats.resident_nodes) != 0
                    or int(pstats.active_attachments) != 0
                    or int(pstats.pending_load_entries) != 0
                    or int(pstats.pending_load_refs) != 0
                ):
                    raise RuntimeError(
                        "post-reconcile prefix-cache invariant violated: "
                        f"resident_nodes={pstats.resident_nodes} "
                        f"active_attachments={pstats.active_attachments} "
                        f"pending_load_entries={pstats.pending_load_entries} "
                        f"pending_load_refs={pstats.pending_load_refs}"
                    )
                log.info(
                    "[reconcile] prefix-cache resident_nodes=%d "
                    "active_attachments=%d",
                    int(pstats.resident_nodes),
                    int(pstats.active_attachments),
                )

    def _reconcile(self, reason: str, *, fail_in_flight: bool) -> Dict[str, Any]:
        failed_batches = 0
        if fail_in_flight and not self._reconciled_failure:
            if self._fail_in_flight_hook is not None:
                failed_batches = int(self._fail_in_flight_hook(reason) or 0)
            self._reconciled_failure = True
        # Strict idempotent cohort-boundary reset under _teardown_lock with
        # zero live workers: clear prefix-cache coordinator metadata (healing
        # any orphaned pins or EOWNERDEAD mutex), truncate the durable KDA
        # record map, then reclaim 100% of primary & aux Host KV pages
        # (including prefix-resident pages) without touching data_base.
        self._reset_prefix_cache_state()
        self._reset_kda_record_map()
        self._release_host_kv_sequences()
        self._verify_post_reconcile_state()
        # Reconciliation never reads the worker queues.  The cohort it cleans
        # up after was force-killed, so a read could block forever on a
        # truncated frame; the channels are abandoned unread instead, see
        # _abandon_worker_channels.
        # The run prefix covers named QueryBook and token-store objects.  Host
        # KV, prefix cache, KDA record map, weights, tensor metadata, and
        # skeleton state are server-owned memfds and therefore intentionally
        # remain open across this cleanup.
        cleanup_shm_files(self.args.runtime_identity.shm_prefix)
        return {"failed_batches": failed_batches}

    def _abort_restart_if_stopping(self) -> None:
        """Raise when server shutdown has begun or already finished.

        ``stop()`` sets ``_stopping`` first and clears it again when it
        returns, while ``started`` stays False from then on; checking both
        covers a restart phase that outlasted the whole of ``stop()``.
        """
        if self._stopping or not self.started:
            raise RuntimeError("worker restart aborted: server is stopping")

    @staticmethod
    def _restart_failure_reason(exc: BaseException) -> str:
        """What the peers are told about a local failure.

        A shutdown abort is named by the single word the peers can act on:
        this node is going away, so no retry of this epoch can succeed.
        """
        text = str(exc) or type(exc).__name__
        if "server is stopping" in text:
            return "stopping"
        return text

    def _spawn_unless_stopping(self) -> None:
        """Spawn the next cohort on the main thread unless shutdown has begun.

        The restart thread checks for shutdown before dispatching, but the
        spawn runs later on the event loop, which may by then be running the
        lifespan shutdown (a SIGTERM cancels the open restart request after
        the graceful-shutdown bound). Checking again here, on the thread that
        runs ``stop()``, means no cohort is ever spawned once ``stop()`` has
        begun.
        """
        self._abort_restart_if_stopping()
        self._spawn_workers()

    def _start_restart_follower(self) -> None:
        # A restart epoch needs a pool that is already serving; until then the
        # follower only watches the peers.
        self._restart_coordinator.start_follower(
            state=lambda: self.state,
            generation=lambda: self.generation,
            ready=lambda: self._first_ready,
            on_peer_restart=self._run_followed_restart,
            on_peer_down=self._handle_peer_cohort_down,
            on_peer_lost=self._handle_peer_lost,
            on_control_lost=self._handle_control_lost,
        )

    def _run_followed_restart(self, request: Any) -> None:
        """Run node 0's restart epoch here, under node 0's shared deadline."""
        logging.getLogger("uvicorn.error").info(
            "[restart] node %d following restart epoch %d",
            self.args.node_rank,
            request.epoch,
        )
        self.restart_workers(
            timeout_s=request.timeout_s,
            epoch=request.epoch,
            deadline=request.deadline,
        )

    def _handle_peer_cohort_down(
        self, node: int, reason: str, generation: Optional[int] = None
    ) -> None:
        """A peer's cohort is gone, so this node's ranks cannot serve either.

        Publishing this node's own down key here would only echo a failure the
        store already names, so the reaction stays silent on the store.
        """
        self._handle_cluster_failure(
            f"peer node {node} worker cohort failed: {reason}",
            exit_reason=f"peer node {node} fatal: {reason}",
            generation=generation,
        )

    def _handle_peer_lost(self, node: int, age_s: float) -> None:
        """A peer stopped beating: killed hard, or never started at all."""
        reason = f"peer node {node} heartbeat lost ({age_s:.0f}s)"
        self._handle_cluster_failure(reason, exit_reason=reason)

    def _handle_control_lost(self, failing_for_s: float) -> None:
        """Node 0's store has failed without a break: node 0 is gone."""
        reason = "control store unreachable (node 0 down?)"
        logger.error("%s: failing for %.0fs", reason, failing_for_s)
        self._handle_cluster_failure(reason, exit_reason=reason)

    def _handle_cluster_failure(
        self,
        reason: str,
        *,
        exit_reason: str,
        generation: Optional[int] = None,
    ) -> None:
        """React to a failure another node caused, in whatever state this is.

        Before readiness it aborts start-up; afterwards a serving pool goes
        down like a local cohort failure, and with fail-fast on the process
        then exits whatever state the pool was already in. ``generation`` is
        the cohort a down key named, so one read before a restart never takes
        down the cohort that restart brought up.

        Runs on the coordinator's follower. Only node 0 restarts off that
        thread, so only there can this find a restart in flight; it waits the
        restart out, which its own shared deadline bounds.
        """
        while self.state == "restarting":
            if self._stopping:
                return
            time.sleep(self._monitor_interval_s)
        if generation is not None and generation != self.generation:
            logger.info(
                "Ignoring a failure of cohort generation %d; generation %d "
                "is current: %s",
                generation, self.generation, reason,
            )
            return
        self._handle_worker_failure(
            reason, None, publish_down=False, exit_reason=exit_reason
        )
        if not self._cluster_fail_fast or not self._first_ready or self._stopping:
            return
        # The pool was already down -- a failed restart left it so, or a
        # concurrent failure owns the teardown and exits when it is done.
        # Waiting for the teardown also keeps any restart from starting.
        self._teardown_lock.acquire()
        self._exit_cluster(exit_reason)

    def _exit_cluster(self, reason: str) -> None:
        """Fail-fast end of this node: the ordered teardown, then exit 1.

        ``stop()`` is the same teardown a server shutdown runs -- the cohort
        through its sentinel and grace, then the daemon, SHM namespace, run
        directory and admission locks -- so nothing is left behind for the
        next start to reclaim. Whatever it raises, the process still exits,
        and the exit names the node and reason that caused it.
        """
        logging.getLogger("uvicorn.error").error(
            "[shutdown] cluster fail-fast: %s", reason
        )
        if self._monitor_thread is threading.current_thread():
            # stop() joins the monitor, which cannot join itself.
            self._monitor_thread = None
        try:
            self.stop()
        except BaseException:
            logger.exception("Teardown before the cluster fail-fast exit failed")
        eventlog_process.exit_process(1, reason, logger=logger)

    def publish_debug_state(self, state: DebugState) -> None:
        """Make ``state`` the server's debug state and send it to the workers.

        The message travels on the admission queue, so rank 0 broadcasts it to
        every rank exactly like an admission; a pool that has not been
        initialised yet takes it before its init message.
        """
        with self._lock:
            self.debug_state = state
            queue = self.request_queue
        if queue is not None:
            queue.put({"type": "debug_state", "state": state.to_wire()})

    def restart_workers(
        self,
        timeout_s: Optional[float] = None,
        *,
        epoch: Optional[int] = None,
        deadline: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Replace one worker cohort while retaining server-owned resources.

        The restart runs on a worker thread (``asyncio.to_thread``), which
        neither request cancellation nor server shutdown can interrupt.  It
        therefore checks for shutdown at its phase boundaries -- on entry,
        after teardown, and immediately before the respawn -- and aborts to
        ``workers_down`` there, so it never spawns a cohort once ``stop()``
        has begun.  Residual window: a phase already in flight when shutdown
        begins (a teardown, or a spawn already dispatched) runs to completion
        before the next boundary sees the shutdown; ``stop()`` tears down
        whatever cohort is live when it reaches the worker processes.

        On a multi-node server the same function runs on every node: node 0
        reaches it from the HTTP route and claims the epoch, the peers reach it
        from the coordinator's follower with that ``epoch`` and ``deadline``.
        The local phases are unchanged; each one additionally waits for every
        peer's ack before the next begins, and any local failure is published
        so the peers abort instead of waiting out the deadline.
        """
        timeout_s = self._restart_timeout_s if timeout_s is None else float(timeout_s)
        started_at = time.monotonic()
        coordinator = self._restart_coordinator
        coordinated = coordinator is not None and coordinator.enabled
        following = epoch is not None
        conflict: Optional[str] = None
        with self._lock:
            if self._state not in {"serving", "workers_down"}:
                conflict = f"worker restart conflict: state={self._state}"
            else:
                self._state = "restarting"
        if conflict is not None:
            # A follower has no caller to report the conflict to while node 0
            # waits on this node's ack, so it publishes it rather than
            # skipping the epoch silently -- outside _lock, which /health and
            # the monitor also take.
            if coordinated and following:
                coordinator.fail_phase(epoch, self._RESTART_PHASE_ARMED, conflict)
            raise RuntimeError(conflict)

        # Every phase runs inside one recovery scope: a restart that fails at
        # ANY point leaves the manager in the retryable workers_down state,
        # never stuck in "restarting".
        spawning = False
        teardown_owned = False
        ready_everywhere = False
        phase = self._RESTART_PHASE_ARMED
        try:
            if not following:
                # Every restart claims an epoch, coordinated or not: the epoch
                # names the cohort it brings up (_generation_of_epoch).
                request = coordinator.begin_restart(timeout_s)
                epoch = request.epoch
                deadline = request.deadline
            if coordinated:
                self._coordinated_phase = (epoch, phase)
            self._abort_restart_if_stopping()
            quiesce_start = time.monotonic()
            if self._quiesce_hook is not None:
                self._quiesce_hook()
            quiesce_s = time.monotonic() - quiesce_start
            teardown_start = time.monotonic()
            # Teardown of a cohort has one owner at a time: a monitor that
            # claimed a failure holds this lock through its reconcile, and a
            # restart from workers_down waits for it here rather than tearing
            # down beside it.  Held through the channel rotation below.
            self._teardown_lock.acquire()
            teardown_owned = True
            self._monitor_stop_event.set()
            monitor = self._monitor_thread
            if monitor is not None and monitor is not threading.current_thread():
                monitor.join(timeout=5)
                self._monitor_thread = None
            # The teardown below closes every worker's control socket to the
            # distributed-weight daemon; open the cohort swap first so those
            # disconnects are expected rather than a failure.
            self._begin_distributed_weight_swap()

            # P0 is global from here: every node has quiesced and is about to
            # reap its ranks.
            armed_failure: Optional[BaseException] = None
            if coordinated:
                try:
                    coordinator.barrier(
                        epoch, self._RESTART_PHASE_ARMED, deadline
                    )
                except BaseException as exc:
                    # Ranks cannot serve without their peers, so a cohort whose
                    # peers are not arming is dead either way: tear it down
                    # locally rather than leave it holding GPUs, then fail.
                    armed_failure = exc
            phase = self._RESTART_PHASE_TORN_DOWN
            if coordinated:
                self._coordinated_phase = (epoch, phase)

            if self.worker_process is not None:
                self._stop_workers()
                self.worker_process = None
            teardown_s = time.monotonic() - teardown_start
            if armed_failure is None:
                self._abort_restart_if_stopping()

            reconcile_start = time.monotonic()
            # In-flight batches are persisted as failed exactly once:
            # _reconciled_failure stays True from the fatal path until a
            # restart succeeds, while a restart that failed before reaching
            # reconcile leaves it False so the retry still persists them.
            reconciliation = self._reconcile(
                "Worker pool restarted; in-flight batches were failed.",
                fail_in_flight=True,
            )
            reconcile_s = time.monotonic() - reconcile_start

            # The old cohort is reaped and reconciled: release what it held in
            # the daemon and admit the next cohort's epoch. A transport failure
            # raises here, before anything is spawned.
            weight_swap_start = time.monotonic()
            weight_swap = self._finish_distributed_weight_swap()
            weight_swap_s = time.monotonic() - weight_swap_start

            # The cohort that owned the previous channels has been killed, so
            # those queues can never be read again -- a partial frame left by
            # a killed writer makes any read block forever.  Abandon them
            # unread and give the next cohort a fresh pair.  Everything that
            # reaches a worker from here on (the init message below and the
            # queues _spawn_workers hands the children) reads these
            # attributes at call time, so it picks up the new pair.
            # Tell the scheduler to retire its reader first: a pump still
            # blocked on the old response queue must see its stop event
            # before close() makes that read fail, so the failure is an
            # expected retirement rather than a reported channel error.
            if self._retire_channels_hook is not None:
                self._retire_channels_hook()
            self._abandon_worker_channels()
            self._create_worker_channels()
            teardown_owned = False
            self._teardown_lock.release()

            # The local side is fully reconciled and retryable, which is the
            # most a node whose peers never armed can reach.
            if armed_failure is not None:
                raise armed_failure
            # P1 is global from here: no node spawns before every node's old
            # cohort is reaped and its daemon swap is closed, or the fresh
            # ranks would rendezvous into a world that still holds dying ones.
            if coordinated:
                coordinator.barrier(epoch, self._RESTART_PHASE_TORN_DOWN, deadline)
            phase = self._RESTART_PHASE_READY
            if coordinated:
                self._coordinated_phase = (epoch, phase)

            spawn_start = time.monotonic()
            self._monitor_stop_event.clear()
            self._ready_event.clear()
            self._fatal_ack_event.clear()
            # The previous cohort's fatal is fully handled by this point; a
            # stale failure reason must not abort the readiness wait of the
            # cohort spawned below.
            self._worker_exit_state.clear()
            self._abort_restart_if_stopping()
            self._spawning_epoch = epoch
            spawning = True
            self._call_spawn_on_main_thread(self._spawn_unless_stopping, timeout_s)
            self._start_worker_monitor()
            if coordinated:
                # A peer that failed to spawn leaves this node's ranks waiting
                # for a rendezvous that can never complete, so the readiness
                # wait watches for that instead of waiting out its timeout.
                self._wait_for_workers_ready(
                    timeout_s=timeout_s,
                    peer_check=lambda: coordinator.raise_if_peer_failed(
                        epoch, self._RESTART_PHASE_READY
                    ),
                )
            else:
                self._wait_for_workers_ready(timeout_s=timeout_s)
            # Pool capacity params live with the scheduler (it accumulated them
            # across batch submissions); re-init with the same values, never
            # with hardcoded defaults.
            if self._pool_init_params_hook is None:
                raise RuntimeError("worker restart requires a pool_init_params hook")
            if self.num_islands == 1:
                init_params = self._pool_init_params_hook()
                self.request_queue.put({
                    "type": "init",
                    "max_output_len": init_params.get("max_output_len", 4096),
                })
            spawn_to_ready_s = time.monotonic() - spawn_start
            if coordinated:
                # P2 is the last ack, taken before the node-local scheduler
                # hooks: a peer that fails here must not leave this node with
                # a resumed scheduler under a workers_down state its monitor
                # then ignores.
                coordinator.barrier(epoch, self._RESTART_PHASE_READY, deadline)
                ready_everywhere = True
            # The scheduler side of the new generation (completion pump,
            # listener re-arm, then resume) is part of the restart: neither
            # hook needs the serving state, and if either fails the restart
            # failed, so it must end in workers_down rather than in a serving
            # state with a quiesced scheduler or no completion consumer.
            if self._scheduler_generation_hook is not None:
                self._scheduler_generation_hook()
            if self._resume_hook is not None:
                self._resume_hook()
        except BaseException as exc:
            reason = self._restart_failure_reason(exc)
            self._last_restart_error = reason
            if self.num_islands > 1 and spawning and not self._stopping:
                # The monitor deliberately defers to the restart owner while
                # restarting. Reap the entire partial generation here.
                self._monitor_stop_event.set()
                with self._teardown_lock:
                    if self.worker_process is not None and not self._stopping:
                        try:
                            self._stop_workers()
                            self.worker_process = None
                        except Exception:
                            logger.exception("Could not reap failed island restart")
            self._coordinated_phase = None
            if teardown_owned:
                self._teardown_lock.release()
            with self._lock:
                self._state = "workers_down"
            # Published so the peers abort at their next barrier instead of
            # waiting out the deadline. Best effort: the control store may be
            # the very thing that failed, and the local recovery above must
            # never depend on it.
            if coordinated and epoch is not None:
                try:
                    coordinator.fail_phase(epoch, phase, reason)
                    if not following:
                        coordinator.publish_result(
                            epoch, {"state": "workers_down", "error": reason}
                        )
                    # Past P2 every peer is about to serve this epoch's cohort,
                    # so the failure must reach them as that cohort's down
                    # key, not as a phase ack nobody is waiting on any more.
                    if ready_everywhere:
                        coordinator.publish_down(
                            self._generation_of_epoch(epoch), reason
                        )
                except Exception:
                    logger.warning(
                        "Could not publish restart epoch %s failure to peers",
                        epoch,
                        exc_info=True,
                    )
            # A failed restart leaves the pool down like any local fatal, so
            # with fail-fast it ends the node too -- after the peers were told
            # above. A shutdown that aborted the restart is already ending it.
            if self._cluster_fail_fast and self.started and not self._stopping:
                self._teardown_lock.acquire()
                self._exit_cluster(f"restart failed: {reason}")
            raise
        self._coordinated_phase = None
        with self._lock:
            self._generation = self._generation_of_epoch(epoch)
            self._state = "serving"
            self._first_ready = True
            self._worker_exit_state.clear()
            self._reconciled_failure = False
            self._last_restart_error = None
            # As in start(): the replacement cohort starts with no root cause.
            self._host_oom_root_cause = None
            self._host_oom_checked_pids = frozenset()
        result = {
            "generation": self.generation,
            "failed_batches": reconciliation["failed_batches"],
            "elapsed_s": time.monotonic() - started_at,
            "phase_timings": {
                "quiesce_s": quiesce_s,
                "teardown_s": teardown_s,
                "reconcile_s": reconcile_s,
                "weight_swap_s": weight_swap_s,
                "spawn_to_ready_s": spawn_to_ready_s,
            },
            "distributed_weight_swap": weight_swap,
            "epoch": epoch if epoch is not None else 0,
        }
        if coordinated and not following:
            result["nodes"] = coordinator.nnodes
            # Every node already acked P2, so the restart succeeded whatever
            # happens to this informational record.
            try:
                coordinator.publish_result(epoch, {
                    "state": "serving",
                    "generation": result["generation"],
                    "elapsed_s": result["elapsed_s"],
                })
            except Exception:
                logger.warning(
                    "Could not publish restart epoch %s result", epoch,
                    exc_info=True,
                )
        return result

    # ---------------------- Startup helpers ----------------------
    def _compact_memory(self) -> None:
        """Drop page cache and compact memory for stable THP allocation."""
        import subprocess
        import time as _time
        t0 = _time.monotonic()
        try:
            subprocess.run(["sh", "-c", "echo 3 > /proc/sys/vm/drop_caches"], check=True)
            subprocess.run(["sh", "-c", "echo 1 > /proc/sys/vm/compact_memory"], check=True)
            logger.info("[fast-init] Memory compaction completed in %.2fs (drop_caches + compact_memory)",
                        _time.monotonic() - t0)
        except (subprocess.CalledProcessError, PermissionError) as e:
            logger.warning("[fast-init] Memory compaction failed (requires root): %s", e)

    def _config_hugepages(self, byte_size: int = None) -> None:
        """Reserve the host huge page pool the weights memfd draws from.

        MFD_HUGETLB needs no hugetlbfs mount, only the reservation, so this
        configures the pool size and nothing else.

        Args:
            byte_size: Model size in bytes. If None, uses default 700GB.
        """
        hugepage_size = get_hugepage_size()

        if byte_size is not None:
            # Model byte_size already includes buffer
            num_hugepages = (byte_size + hugepage_size - 1) // hugepage_size
        else:
            # Fallback to old default (for backwards compatibility)
            num_hugepages = 350000

        logger.info(
            f"Configuring hugepages: {num_hugepages} pages "
            f"({num_hugepages * hugepage_size / (1024**3):.1f} GB, "
            f"{hugepage_size / (1024**2):.0f} MB pages)"
        )

        cmd = ["sysctl", "-w", f"vm.nr_hugepages={num_hugepages}"]
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except Exception as exc:
            logger.warning(
                "Hugepages configuration failed (%s): %s", cmd, exc
            )

    def _load_model_resources(self) -> None:
        import sys as _diag_sys
        import time as _diag_time
        def _diag(msg):
            print(f"[DIAG {_diag_time.time():.3f}] {msg}", flush=True)
            _diag_sys.stdout.flush()

        _diag(f"  _load_model_resources entered, model={self.args.model}")
        logger.info("Loading model resources for %s", self.args.model)
        endpoint = os.getenv(PARAMETER_SERVER_ENDPOINT_ENV)
        hf_cache_dir = self.args.hf_cache_dir or Path(
            os.path.expanduser("~/.cache/huggingface")
        )
        self.args.hf_cache_dir = hf_cache_dir
        converted_ckpt_dir = (
            self.args.converted_ckpt_dir
            or Path(self.args.cache_dir or ".") / "converted_ckpt"
        )
        self.args.converted_ckpt_dir = converted_ckpt_dir
        _diag(f"  paths resolved: endpoint={endpoint!r}, cache_dir={self.args.cache_dir!r}")

        if not endpoint and self.args.cache_dir is None:
            if os.path.isdir(self.args.model):
                # --model is a local checkpoint directory: use it directly as the
                # cache dir. Avoids treating a filesystem path as an HF repo id
                # (which fails HFValidationError) and skips any network download.
                _diag(f"  local model dir -> cache_dir={self.args.model}")
                self.args.cache_dir = Path(self.args.model)
            else:
                _diag("  >>> _download_model_snapshot")
                self.args.cache_dir = self._download_model_snapshot(hf_cache_dir)
                _diag("  <<< _download_model_snapshot")

        if endpoint:
            _diag("  >>> _load_model_from_remote_server")
            self._load_model_from_remote_server(
                endpoint, hf_cache_dir, converted_ckpt_dir
            )
            _diag("  <<< _load_model_from_remote_server")
        elif self.args.distributed_weight_config is not None:
            _diag("  >>> _load_model_from_distributed_store")
            self._load_model_from_distributed_store()
            _diag("  <<< _load_model_from_distributed_store")
        else:
            _diag("  >>> _load_model_locally")
            self._load_model_locally(hf_cache_dir, converted_ckpt_dir)
            _diag("  <<< _load_model_locally")

        _diag("  >>> _configure_host_kv_cache_budget")
        self._configure_host_kv_cache_budget()
        _diag("  <<< _configure_host_kv_cache_budget")
        logger.info("Model Loaded. SHM: %s", self.model_info.get("shm_name"))

    def _prepare_islands(self):
        from batchgen.hardware.numa import gpu_numa_nodes, validate_allowed_numa_nodes
        from batchgen.worker.server_config import island_layout_log_line

        ports = _port_slices(self.args, self.num_islands, self._lane_lease)
        width = self.island_layout.island_size
        # Use CUDA's actual enumeration, including any inherited visibility
        # mask. Physical NVML indices need not match CUDA ordinals.
        devices = [str(torch.cuda.get_device_properties(i).uuid)
                   for i in range(self._local_world_size)]
        devices = [d if d.startswith("GPU-") else f"GPU-{d}" for d in devices]
        if len(set(devices)) != width * self.num_islands:
            raise ValueError("island GPU UUIDs must be distinct")
        topology = gpu_numa_nodes(devices)
        devices.sort(key=topology.__getitem__)
        budget = self.args.host_kv_cache_size / self.num_islands
        identity = self.args.runtime_identity
        for i, section in enumerate(ports):
            members = tuple(devices[i * width:(i + 1) * width])
            nodes = validate_allowed_numa_nodes(sorted({topology[d] for d in members}))
            island = _Island(i, members, nodes, *section)
            self._islands.append(island)
            with _placement(nodes):
                result = self.allocate_host_kv_cache(
                    budget, self.args.model,
                    primary_shm_name=identity.host_kv_shm_name,
                    aux_shm_name=identity.host_kv_aux_shm_name,
                    enable_thp=self.args.fast_init, allowed_numa_nodes=nodes,
                )
                island.kv, island.aux = result if isinstance(result, tuple) else (result, None)
                if self.args.enable_prefix_cache:
                    _, island.prefix = self._create_prefix_owner(budget)
                island.flash_fd = create_memfd(f"flash_host_pages_{i}")
                island.kda_fd = create_memfd(f"kda_record_map_{i}")
        logger.info("%s", island_layout_log_line(self.island_layout, self.args.host_kv_cache_size))

    def _load_socket_weights(self):
        from batchgen.hardware.numa import numa_node_meminfo
        from batchgen.server.process_utils import get_model_aux_host_state

        if os.getenv(PARAMETER_SERVER_ENDPOINT_ENV):
            raise ValueError("replicated weights require a local parameter server")
        aux = get_model_aux_host_state(self.args.model, cache_dir=self.args.cache_dir)
        budget = int(self.args.host_kv_cache_size * (1 << 30) / self.num_islands)
        query = int(self.args.input_ids_pool_size_gb * (1 << 30) / self.num_islands)
        # KV and prefix regions already exist. Reserve outstanding worker
        # allocations once per island and the parameter server once per node.
        by_node = {}
        for island in self._islands:
            if len(island.nodes) != 1:
                raise ValueError("replicated weights require one NUMA node per island")
            by_node.setdefault(island.nodes[0], []).append(island)
        # The launch preflight already covers one copy. Use its actual
        # allocator lengths (including metadata), never the checkpoint
        # tensor sum or an envelope, to admit all additional copies.
        def load_node(node):
            with _placement((node,)):
                original = self._allowed_numa_nodes
                try:
                    self._allowed_numa_nodes = (node,)
                    self._load_model_resources()
                finally:
                    self._allowed_numa_nodes = original
                for island in by_node[node]:
                    island.weights = self.parameter_server_instance

        first = next(iter(by_node))
        load_node(first)
        weight_bytes = sum(os.fstat(fd).st_size for fd in (
            self._get_weights_memfd_fd(), self._get_tensor_meta_memfd_fd()
        ))
        for node, islands in by_node.items():
            required = (0 if node == first else weight_bytes) + len(islands) * (
                query + (aux.bytes_for(budget) if aux else 0)
            )
            if required > numa_node_meminfo(node).mem_free_bytes:
                raise MemoryError(f"NUMA node {node} needs {required} bytes for replicated serving")
        for node in by_node:
            if node != first:
                load_node(node)

    def _spawn_workers(self) -> None:
        local_device_count = torch.cuda.device_count()
        if local_device_count == 0:
            raise RuntimeError("No CUDA devices found.")

        # Respect user-specified world_size (following vLLM/SGLang best practice)
        # Users should use CUDA_VISIBLE_DEVICES to limit visible GPUs
        world_size = self.args.world_size
        if world_size is None or world_size <= 0:
            # Auto-detect only if not explicitly specified
            world_size = local_device_count * self.args.nnodes

        local_world_size = self._local_world_size
        if local_world_size is None:
            raise RuntimeError("runtime topology was not validated before startup")

        logger.info(
            "Spawning %d DDP workers (world_size=%d, nnodes=%d)",
            local_world_size, world_size, self.args.nnodes
        )

        # Auto-detect GPU architecture if not specified
        gpu_arch = self.args.gpu_arch or detect_gpu_arch()

        # Workers write under this node's run directory, which is bound by now
        # on every node (node 0 at configure time, the others at startup).
        run = eventlog_process.current_run()
        if run is None:
            raise RuntimeError(
                "workers cannot be spawned before this node's log run is bound"
            )

        args = BatchGenWorkerArgs(
            model_name=self.args.model,
            hf_cache_dir=self.args.hf_cache_dir,
            cache_dir=self.args.cache_dir,
            converted_ckpt_dir=self.args.converted_ckpt_dir,
            kv_dtype=self.args.kv_dtype,
            primary_kv_layout=self.primary_kv_layout,
            dist_init_addr=self.args.dist_init_addr,
            world_size=world_size,
            local_world_size=local_world_size,
            nnode_rank=self.args.node_rank,
            nnodes=self.args.nnodes,
            gpu_arch=gpu_arch,
            shm_name=self.model_info["shm_name"],
            tensor_meta_shm_name=self.model_info["tensor_meta_shm_name"],
            enable_hugetlbfs=self.args.enable_hugetlbfs,
            weight_byte_size=self.model_info["parameter_server_size"],
            host_kv_cache_size=self.args_dict.get(
                "host_kv_cache_size_per_rank"
            ),
            global_host_kv_cache_size_gb=self.args.host_kv_cache_size,
            enable_prefix_cache=self.args.enable_prefix_cache,
            prefix_cache_debug_stats=self.args.prefix_cache_debug_stats,
            shared_prefix_admission=getattr(
                self.args, "shared_prefix_admission", True
            ),
            skeleton_state_dict_file=self.skeleton_state_dict_file,
            # placeholders
            local_rank=-1,
            global_rank=-1,
            device=-1,
            watchdog_timeout=self.args.watchdog_timeout,
            watchdog_test_stuck_time=self.args.watchdog_test_stuck_time,
            watchdog_heartbeat_interval=self.args.watchdog_heartbeat_interval,
            decode_step_timeout=self.args.decode_step_timeout,
            enable_prepack=self.args.enable_prepack,
            glm5_disable_decode_host_kv_staging=self.args.glm5_disable_decode_host_kv_staging,
            host_kv_watermark=self.args.host_kv_watermark,
            enable_decode_preemption=self.args.enable_decode_preemption,
            gpu_memory_frac=self.args.gpu_memory_frac,
            max_model_len=self.args.max_model_len,
            speculative_algorithm=self.args.speculative_algorithm,
            speculative_draft_model=self.args.speculative_draft_model,
            speculative_num_tokens=self.args.speculative_num_tokens,
            speculative_kda_checkpoint_budget_bytes=self.args.speculative_kda_checkpoint_budget_bytes,
            decode_page_crossing_reserve=self.args.decode_page_crossing_reserve,
            enable_ep_with_offloading=self.args.enable_ep_with_offloading,
            ep_offloading_ratio=self.args.ep_offloading_ratio,
            pre_dequantize_weights=self.args.pre_dequantize_weights,
            enable_deepep=getattr(self.args, "enable_deepep", False),
            prefill_moe_mode=getattr(self.args, "prefill_moe_mode", None),
            decode_eplb_mode=self.args.decode_eplb_mode,
            decode_eplb_map=(
                str(self.args.decode_eplb_map)
                if self.args.decode_eplb_map is not None
                else None
            ),
            prefill_attention_tp=self.args.prefill_attention_tp,
            prefill_moe_ep=self.args.prefill_moe_ep,
            prefill_moe_tp=self.args.prefill_moe_tp,
            prefill_wave_micro_batches=self.args.prefill_wave_micro_batches,
            decode_attention_tp=self.args.decode_attention_tp,
            decode_moe_ep=self.args.decode_moe_ep,
            decode_moe_tp=self.args.decode_moe_tp,
            decode_attention_cp=self.args.decode_attention_cp,
            decode_custom_allreduce=self.args.decode_custom_allreduce,
            decode_comm_backend=self.args.decode_comm_backend,
            prefix_rank_assignment_mode=self.args.prefix_rank_assignment_mode,
            prefix_rank_cost_profile=self.args.prefix_rank_cost_profile,
            # The pool starts under the server's current debug state.
            debug_state=self.debug_state.to_wire(),
            debug_num_layers=getattr(self.args, "debug_num_layers", None),
            k3_moe_decode_impl=getattr(self.args, "k3_moe_decode_impl", None),
            expert_weight_layout=self.args.expert_weight_layout,
            # Handoff 2 of 4 (ServerArgs -> BatchGenWorkerArgs): read directly,
            # never through a getattr default that would mask a dropped field.
            num_kda_slots=self.args.num_kda_slots,
            planned_row_context=self.args.planned_row_context,
            enable_cuda_graph=self.args.enable_cuda_graph,
            disable_cuda_graphs=self.args.disable_cuda_graphs,
            cuda_graph_max_bucket_size=self.args.cuda_graph_max_bucket_size,
            cuda_graph_num_buckets=self.args.cuda_graph_num_buckets,
            persistent_phase_instances=self.args.persistent_phase_instances,
            detokenization_include_special_tokens=self.args.detokenization_include_special_tokens,
            host_kv_chunk_size=self.args.host_kv_chunk_size,
            enable_host_kv_eviction=self.args.enable_host_kv_eviction,
            adaptive_chunk=self.args.adaptive_chunk,
            adaptive_chunk_min=self.args.adaptive_chunk_min,
            adaptive_chunk_max=self.args.adaptive_chunk_max,
            adaptive_chunk_ema_alpha=self.args.adaptive_chunk_ema_alpha,
            adaptive_chunk_multiplier=self.args.adaptive_chunk_multiplier,
            fast_init=self.args.fast_init,
            max_pool_size=self.args.max_pool_size,
            input_ids_pool_size_gb=self.args.input_ids_pool_size_gb,
            prefix_memfd_pid=self._get_prefix_memfd_pid(),
            prefix_memfd_fd=self._get_prefix_memfd_fd(),
            kda_record_map_memfd_pid=os.getpid(),
            kda_record_map_memfd_fd=-1 if getattr(self, "_islands", None) else self._get_kda_record_map_memfd_fd(),
            kv_memfd_pid=self._get_kv_memfd_pid(),
            kv_memfd_fd=self._get_kv_memfd_fd(),
            kv_aux_memfd_fd=self._get_kv_aux_memfd_fd(),
            weights_memfd_pid=self._get_weights_memfd_pid(),
            weights_memfd_fd=self._get_weights_memfd_fd(),
            tensor_meta_memfd_fd=self._get_tensor_meta_memfd_fd(),
            flash_host_pages_memfd_pid=os.getpid(),
            flash_host_pages_memfd_fd=-1 if getattr(self, "_islands", None) else self._get_flash_host_pages_memfd_fd(),
            island_id=self._island_id,
            allowed_numa_nodes=self._allowed_numa_nodes,
            distributed_weight_config=(
                str(self._distributed_weight_config_path)
                if self.args.distributed_weight_config is not None
                else None
            ),
            distributed_weight_cohort=self._distributed_weight_cohort(),
            host_kv_shm_name=self.args.runtime_identity.host_kv_shm_name,
            host_kv_aux_shm_name=self.args.runtime_identity.host_kv_aux_shm_name,
            prefix_cache_shm_name=self.args.runtime_identity.prefix_cache_shm_name,
            query_book_shm_prefix=(
                self.args.runtime_identity.query_book_shm_prefix
            ),
            runtime_dir=str(self.args.runtime_identity.runtime_dir),
            pynccl_port_base=self.args.pynccl_port_base,
            pynccl_port_span=self.args.pynccl_port_span,
            log_dir=self.args.log_dir,
            log_level=self.args.log_level,
            run_id=run.run_id,
            run_started_at=run.run_started_at,
            # The epoch that brings this cohort up: 0 for start-up, and the
            # same number on every node, failed restarts included.
            log_cohort=self._spawning_epoch,
        )
        from batchgen.worker.engine.server_worker_main_loop import (
            server_worker_main,
        )
        # Each worker arms PR_SET_PDEATHSIG, which the kernel delivers when the
        # THREAD that created it exits -- not when this process exits.  Spawning
        # from a helper thread would therefore kill every worker as soon as that
        # thread finished.
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError(
                "GPU workers must be spawned from the main thread: the worker "
                "parent-death signal is tied to the spawning thread, so workers "
                f"spawned from {threading.current_thread().name!r} would be "
                "killed when that thread exits."
            )
        if self._startup_phases is not None:
            self._startup_phases.reset(range(1, self._startup_phases.slots))
        # Match torchrun/vLLM/SGLang: default each spawned GPU worker rank to 1
        # OpenMP thread unless the caller explicitly configured OMP_NUM_THREADS,
        # preventing N_ranks * N_cores OpenMP barrier/mutex thrashing on
        # many-core hosts (e.g. BuildPageTable during decode page boundaries).
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        if not getattr(self, "_islands", None):
            self.worker_process = mp.spawn(
                server_worker_main,
                args=(
                    self.request_queue,
                    self.response_queue,
                    args,
                    self._ready_event,
                    self._fatal_ack_event,
                    self._cohort_shutdown_flag,
                    self._cohort_rendezvous_flag,
                    self._startup_phases,
                ),
                nprocs=local_world_size,
                join=False,
                daemon=True,
            )
            return

        # Own each context immediately, including during a partial spawn.
        group = _ProcessGroup()
        for island in self._islands:
            group.add(self._spawn_island(island, args))
            self.worker_process = group

    def _spawn_island(self, island, template):
        from copy import copy

        args = copy(template)
        layout = self.island_layout.cohort_layout
        args.local_world_size = args.world_size = local_world_size = self.island_layout.island_size
        args.island_id = island.index
        args.allowed_numa_nodes = island.nodes
        args.dist_init_addr = island.dist_addr
        args.pynccl_port_base = island.port_base
        args.pynccl_port_span = island.port_span
        args.prefill_attention_tp = layout.prefill.attention.group_size
        args.decode_attention_tp = layout.decode.attention.group_size
        args.prefill_moe_ep = layout.prefill.moe.group_size
        args.decode_moe_ep = layout.decode.moe.group_size
        args.host_kv_cache_size = args.global_host_kv_cache_size_gb = (
            self.args.host_kv_cache_size / self.num_islands
        )
        args.input_ids_pool_size_gb /= self.num_islands
        args.query_book_shm_prefix += f"i{island.index}_"
        args.kda_record_map_memfd_fd = island.kda_fd
        args.flash_host_pages_memfd_fd = island.flash_fd
        args.kv_memfd_pid = os.getpid()
        args.kv_memfd_fd = island.kv.memfd_fd()
        if island.aux is not None:
            args.kv_aux_memfd_fd = island.aux.memfd_fd()
        if island.prefix is not None:
            args.prefix_memfd_pid = os.getpid()
            args.prefix_memfd_fd = island.prefix.memfd_fd()
        if island.weights is not None:
            ps = island.weights.parameter_server
            args.weights_memfd_fd = ps.weights_memfd_fd()
            args.tensor_meta_memfd_fd = ps.tensor_meta_memfd_fd()
        # Set CUDA_VISIBLE_DEVICES in the spawn environment before child Python
        # starts: spawn imports worker_manager (and CUDA-probing extensions)
        # before calling _island_worker, so setting the env var inside the
        # child entrypoint is too late and causes every island to bind GPUs 0..k-1.
        # _spawn_workers runs exclusively on the main thread, and mp.spawn
        # executes posix_spawn/execve for all nprocs synchronously before returning.
        previous_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(island.devices)
        try:
            return mp.spawn(
                _island_worker,
                args=(island.devices, self.request_queues[island.index],
                      self.response_queue.wire, args, self._island_ready[island.index],
                      self._fatal_ack_event, self._cohort_shutdown_flag,
                      self._cohort_rendezvous_flag, self._startup_phases),
                nprocs=local_world_size,
                join=False,
                daemon=True,
            )
        finally:
            if previous_cuda_visible is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = previous_cuda_visible

    # The durable KDA record map region is an anonymous memfd owned by this
    # process, published to the workers like the host-KV regions below. It is
    # created empty on the first spawn and sized by the first cohort that
    # builds the record store; the fd stays open here for the server's life,
    # which is exactly what carries the map across pool restarts.
    def _get_kda_record_map_memfd_fd(self) -> int:
        if self._kda_record_map_memfd_fd < 0:
            from batchgen.runtime.memfd import create_memfd

            self._kda_record_map_memfd_fd = create_memfd("kda_record_map")
        return self._kda_record_map_memfd_fd

    # The hy_v4_flash FlashHostPages side-state arena is an anonymous memfd
    # owned by this process, published like the KDA record map above. It is
    # created empty on the first spawn and sized (or size-checked) by the
    # first hy_v4_flash cohort that builds its host arena; the fd stays open
    # here for the server's life, so the arena survives a worker-pool restart
    # together with the host KV pages whose IDs index it.
    def _get_flash_host_pages_memfd_fd(self) -> int:
        if self._flash_host_pages_memfd_fd < 0:
            self._flash_host_pages_memfd_fd = create_memfd("batchgen_hy4_host_pages")
        return self._flash_host_pages_memfd_fd

    def _close_flash_host_pages_memfd(self) -> None:
        """Release the Flash host-page arena memfd at final server shutdown."""
        fd = getattr(self, "_flash_host_pages_memfd_fd", -1)
        if fd >= 0:
            try:
                os.close(fd)
            except OSError as e:
                logging.warning(f"Failed to close Flash host-page memfd: {e}")
            self._flash_host_pages_memfd_fd = -1

    # The prefix-cache coordinator region is an anonymous memfd owned by this
    # process, published to the workers like the host-KV regions below.
    def _get_prefix_memfd_pid(self) -> int:
        if getattr(self, 'prefix_cache_coordinator', None) is not None:
            return os.getpid()
        return -1

    def _get_prefix_memfd_fd(self) -> int:
        if getattr(self, 'prefix_cache_coordinator', None) is not None:
            return self.prefix_cache_coordinator.memfd_fd()
        return -1

    # Host KV regions are always anonymous memfds owned by this process, so the
    # creator pid and fds are published to the workers in every mode.
    def _get_kv_memfd_pid(self) -> int:
        if getattr(self, 'host_kv_manager', None) is not None:
            return os.getpid()
        return -1

    def _get_kv_memfd_fd(self) -> int:
        if getattr(self, 'host_kv_manager', None) is not None:
            return self.host_kv_manager.memfd_fd()
        return -1

    def _get_kv_aux_memfd_fd(self) -> int:
        if getattr(self, 'host_kv_aux_manager', None) is not None:
            return self.host_kv_aux_manager.memfd_fd()
        return -1

    # The local parameter server owns both the weights and the tensor-metadata
    # memfd, so its pid and fds are published to the workers in every mode,
    # hugetlbfs included: that mode only changes the memfd's page size.
    def _get_weights_memfd_pid(self) -> int:
        ps = getattr(self, 'parameter_server_instance', None)
        if ps is None:
            return -1
        if (
            ps.parameter_server.weights_memfd_fd() >= 0
            or ps.parameter_server.tensor_meta_memfd_fd() >= 0
        ):
            return os.getpid()
        return -1

    def _get_weights_memfd_fd(self) -> int:
        ps = getattr(self, 'parameter_server_instance', None)
        if ps is not None:
            return ps.parameter_server.weights_memfd_fd()
        return -1

    def _get_tensor_meta_memfd_fd(self) -> int:
        ps = getattr(self, 'parameter_server_instance', None)
        if ps is not None:
            return ps.parameter_server.tensor_meta_memfd_fd()
        return -1

    def _start_island_consumer(self):
        # Only this generation's daemon ever blocks on its startup wire.
        # On worker death a truncated frame can hang get() even with timeout.
        responses = self.response_queue
        events = self._island_ready
        epoch = self.response_generation
        errors = queue.Queue()
        cancelled = threading.Event()
        done = threading.Event()

        def consume():
            deployments = {}
            capacities = set()
            try:
                while not cancelled.is_set():
                    if len(deployments) == len(capacities) == len(events):
                        return
                    try:
                        item = responses.wire.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    i = item["island_id"]
                    if item["generation"] != epoch or i not in range(len(events)):
                        raise ValueError("invalid island startup identity")
                    kind = item["type"]
                    if kind == "pool_shutdown":
                        raise RuntimeError(item.get("error") or "island stopped during startup")
                    if kind in ("deployment_capacity", "trajectory_pool_capacity"):
                        if item["local_rank"] != 0:
                            raise ValueError("capacity publication requires island leader")
                    if kind == "deployment_capacity":
                        signature = (
                            item["max_model_len"],
                            item["code_identity"],
                            _startup_transient_contract(item["startup_transient"]),
                        )
                        if deployments and signature != next(iter(deployments.values())):
                            raise ValueError(
                                f"island {i} deployment capacity mismatch: "
                                "('max_model_len', 'code_identity', 'startup_transient')"
                            )
                        deployments[i] = signature
                        config = ServerConfig.from_dict(item["server_config"])
                        logger.info("%s", config.log_line(epoch + 1, self.args.node_rank, island_id=i))
                    elif kind == "trajectory_pool_capacity":
                        if (item.get("capacity_semantics_version") != 1
                                or type(item.get("total_capacity")) is not int
                                or item["total_capacity"] <= 0):
                            raise ValueError(f"invalid trajectory_pool_capacity for island {i}")
                        capacities.add(i)
                    responses.pending.append(item)
            except BaseException as error:
                errors.put(error)
            finally:
                done.set()

        params = self._pool_init_params_hook() if self._pool_init_params_hook else {}
        threading.Thread(target=consume, name="island-readiness", daemon=True).start()
        self.request_queue.put({"type": "init", "max_output_len": params.get("max_output_len", 4096)})
        return done, errors, cancelled

    def _wait_for_workers_ready(
        self,
        timeout_s: Optional[float] = None,
        peer_check: Optional[Callable[[], None]] = None,
    ) -> None:
        if self.worker_process is None:
            return
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        if self.num_islands > 1:
            done, errors, cancelled = self._start_island_consumer()
        try:
            while True:
                if self.num_islands == 1:
                    if self._ready_event.wait(timeout=self._monitor_interval_s):
                        return
                elif done.wait(timeout=self._monitor_interval_s):
                    if not errors.empty():
                        raise errors.get()
                    if all(event.is_set() for event in self._island_ready):
                        self._ready_event.set()
                        return
                    time.sleep(0.01)
                # A local rank blocked in a rendezvous its peers will never join
                # shows no failure of its own, so the peers' verdict is polled
                # beside the local one rather than waited out.
                if peer_check is not None:
                    peer_check()
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("worker cohort did not become ready before restart timeout")
                if self._worker_exit_state.is_failed():
                    reason = (
                        self._worker_exit_state.reason
                        or "Worker failed during startup"
                    )
                    raise RuntimeError(reason)
                exit_reason = self._collect_worker_exit_reason()
                if exit_reason:
                    self._worker_exit_state.set_failure(exit_reason)
                    raise RuntimeError(exit_reason)
        finally:
            if self.num_islands > 1:
                cancelled.set()

    def _start_worker_monitor(self) -> None:
        if self.worker_process is None:
            return
        self._monitor_thread = threading.Thread(
            target=self._monitor_worker_processes,
            name="worker-monitor",
            daemon=True,
        )
        self._monitor_thread.start()

    def _monitor_worker_processes(self) -> None:
        # A failure is handed to _handle_worker_failure on every poll until
        # this monitor is stopped or the cohort is gone, not just once: the
        # handler declines while a restart owns the pool, and a cohort that
        # dies just before that restart flips to serving must still be caught
        # on the first poll after the flip.  Each reason is logged once.
        #
        # The distributed-weight daemon is polled here too, and its failure
        # fails the pool exactly as a worker exit does.  It is acted on only
        # once two consecutive polls report it with no worker exit in
        # either: a worker's death closes its daemon socket before the
        # process is reapable, so the daemon names it first, and waiting one
        # poll lets the exit (the root cause, with its traceback) lead.
        reported = None
        daemon_failure_seen = False
        while not self._monitor_stop_event.is_set():
            if self.worker_process is None:
                return
            try:
                with self._join_lock:
                    for proc in self.worker_process.processes:
                        proc.join(timeout=0)
            except Exception as exc:
                if self._stopping:
                    return
                reason = f"Worker process crashed: {exc}"
                if reason != reported:
                    logger.exception("Worker process join failed")
                    reported = reason
                self._handle_worker_failure(reason, exc)
            else:
                if self._monitor_stop_event.is_set():
                    return
                exit_reason = self._collect_worker_exit_reason()
                if exit_reason:
                    daemon_failure_seen = False
                else:
                    daemon_reason = self._distributed_weight_failure_reason()
                    if daemon_reason is not None and daemon_failure_seen:
                        exit_reason = daemon_reason
                    daemon_failure_seen = daemon_reason is not None
                if exit_reason:
                    if self._stopping:
                        return
                    if exit_reason != reported:
                        logger.error(exit_reason)
                        reported = exit_reason
                    self._handle_worker_failure(exit_reason, None)
            self._monitor_stop_event.wait(self._monitor_interval_s)

    @classmethod
    def _read_kernel_ring_buffer(cls, path: Optional[str] = None) -> List[str]:
        """Records currently in the kernel ring buffer, oldest first.

        A fresh ``open`` of ``/dev/kmsg`` starts at the oldest record the
        buffer still holds, which is what an after-the-fact attribution needs:
        the OOM kill happened before the server noticed the dead rank. The
        descriptor is non-blocking, so the read loop ends at ``EAGAIN``
        instead of waiting for the next kernel message.

        Returns an empty list when the buffer cannot be read at all -- an
        unprivileged container hides it, and a diagnostic may never change the
        failure path it is describing.
        """

        import errno

        try:
            fd = os.open(
                path or cls._KERNEL_RING_BUFFER_PATH, os.O_RDONLY | os.O_NONBLOCK
            )
        except OSError as exc:
            logger.debug("Kernel ring buffer is unreadable: %s", exc)
            return []
        records: List[str] = []
        try:
            for _ in range(cls._KERNEL_RING_BUFFER_MAX_RECORDS):
                try:
                    chunk = os.read(fd, 8192)
                except BlockingIOError:
                    break  # EAGAIN: no unread record left in the buffer
                except OSError as exc:
                    if exc.errno == errno.EPIPE:
                        # This record was overwritten while being read; the
                        # read position already moved to the next one.
                        continue
                    logger.debug("Kernel ring buffer read failed: %s", exc)
                    break
                if not chunk:
                    break
                records.append(chunk.decode("utf-8", "replace"))
        finally:
            os.close(fd)
        return records

    @staticmethod
    def _parse_oom_kill_records(records: List[str]) -> Dict[int, str]:
        """Victim pid -> the kernel's own OOM-kill line, for each kill found.

        Matches the ``Killed process <pid>`` the OOM killer prints, under
        either of its headings (``Out of memory:`` for the global killer,
        ``Memory cgroup out of memory:`` for a cgroup limit). Each ``/dev/kmsg``
        record carries a ``prio,seq,timestamp,flags;`` prefix before the text;
        a line captured from ``dmesg`` has no prefix and parses the same way.
        """

        import re

        killed: Dict[int, str] = {}
        for record in records:
            for line in record.splitlines():
                head, separator, tail = line.partition(";")
                message = (tail if separator and "," in head else line).strip()
                match = re.search(r"Killed process (\d+)", message)
                if match is not None:
                    # Later records win: the buffer is chronological, so the
                    # newest kill of a pid is the one being reaped now.
                    killed[int(match.group(1))] = message
        return killed

    def _attribute_host_oom(self, exited: Dict[int, int]) -> Optional[str]:
        """Name the kernel OOM killer as the root cause, if it took a worker.

        ``exited`` maps the pid of each reaped worker to its rank index. Every
        reaped pid is looked up, not only the signal-killed ones: this manager
        deliberately interprets no exit status (it compares ``exitcode``
        against None and nothing else, pinned by
        ``test_the_manager_interprets_no_exit_status_specially``), and the
        kernel's record is keyed by pid regardless of how multiprocessing
        reported the death.

        Returns the root-cause line, or None when no reaped worker matches an
        OOM-kill record -- in which case nothing about the existing failure
        path changes.

        Logged once per cohort: the NCCL/TCPStore cascade that follows reports
        the same event from every surviving rank, and only this line knows why.
        """

        if self._host_oom_root_cause is not None:
            return self._host_oom_root_cause
        pending = frozenset(exited) - self._host_oom_checked_pids
        if not pending:
            return None
        self._host_oom_checked_pids = self._host_oom_checked_pids | pending
        killed = self._parse_oom_kill_records(self._read_kernel_ring_buffer())
        if not killed:
            return None
        for pid, idx in sorted(exited.items(), key=lambda item: item[1]):
            kernel_line = killed.get(pid)
            if kernel_line is None:
                continue
            node_rank = getattr(self.args, "node_rank", 0)
            self._host_oom_root_cause = (
                f"worker rank-idx={idx} (node={node_rank} pid={pid}) was "
                "killed by the kernel OOM killer -- host memory exhausted; "
                "see the [MEM-PLAN host] block at startup"
            )
            logger.error(
                "ROOT CAUSE: %s. Kernel record: %s",
                self._host_oom_root_cause,
                kernel_line,
            )
            return self._host_oom_root_cause
        return None

    def _as_secondary_to_host_oom(self, reason: str) -> str:
        """Prefix a failure reason with the host-OOM root cause, once known.

        Every consumer of the reason -- this node's log, the peers' down
        notice, the process exit record -- then carries the cause rather than
        the first symptom a collective happened to report.
        """

        root_cause = self._host_oom_root_cause
        if root_cause is None or root_cause in reason:
            return reason
        return f"secondary to host-OOM root cause [{root_cause}]: {reason}"

    def _collect_worker_exit_reason(self) -> Optional[str]:
        if self.worker_process is None:
            return None
        processes = getattr(self.worker_process, "processes", None)
        if not processes:
            return None
        exited = []
        exited_pids: Dict[int, int] = {}
        error_files = getattr(self.worker_process, "error_files", ())
        for idx, proc in enumerate(processes):
            if proc.exitcode is None:
                continue
            detail = f"idx={idx} pid={proc.pid} exitcode={proc.exitcode}"
            if (
                idx < len(error_files)
                and error_files[idx]
                and os.path.isfile(error_files[idx])
            ):
                with open(error_files[idx], "rb") as error_file:
                    detail += " Python traceback:\n" + pickle.load(error_file)
            exited.append(detail)
            exited_pids[int(proc.pid)] = idx
        if not exited:
            return None
        # Before the reason is built, so the root cause leads it rather than
        # trailing whichever rank the collective happened to report first.
        root_cause = self._attribute_host_oom(exited_pids)
        reason = "Detected worker process exit: " + ", ".join(exited)
        if root_cause is not None:
            return f"{root_cause}. {reason}"
        return reason

    def _handle_worker_failure(
        self,
        reason: str,
        exc: Optional[BaseException],
        *,
        publish_down: bool = True,
        exit_reason: Optional[str] = None,
    ) -> None:
        if self._stopping:
            return
        # A host-OOM root cause, once named, leads every later report of this
        # cohort's death: the reason reaches this node's log, the peers'
        # down notice and the process exit record from here.
        reason = self._as_secondary_to_host_oom(reason)
        exit_reason = exit_reason or f"worker fatal: {reason}"
        # Teardown and reconciliation of a cohort have exactly one owner.  The
        # ownership check and the transition that claims it share one critical
        # section, so an explicit restart cannot take the cohort between them:
        # a restart that already set "restarting" owns the teardown (its own
        # reap and reconcile cover the dead cohort), and a cohort already in
        # "workers_down" is owned by whoever entered that state or by the
        # next restart.  The claim also takes the teardown lock, held through
        # the end of this reconcile: a restart requested from workers_down
        # waits on it instead of racing this teardown and its SHM cleanup.
        # Only a restart (state "restarting") or a claimed failure (state
        # "workers_down") ever holds that lock, so it is free whenever the
        # state is "serving".
        with self._lock:
            if self._state != "serving":
                return
            startup = not self._first_ready
            # The cohort this failure belongs to, named while the state lock
            # still pins it: the down key is keyed by generation so a peer
            # cannot mistake it for a later cohort's failure.
            failed_generation = self._generation
            if not startup:
                if not self._teardown_lock.acquire(blocking=False):
                    logger.error(
                        "Worker failure not claimed: the cohort teardown is "
                        "already owned while the pool is serving (%s)",
                        reason,
                    )
                    return
                if not self._worker_exit_state.set_failure(reason, exc):
                    self._teardown_lock.release()
                    return
                self._state = "workers_down"
        if startup:
            if self._worker_exit_state.set_failure(reason, exc):
                logging.getLogger("uvicorn.error").error(
                    "[shutdown] worker failure during startup epoch=%.6f: %s",
                    time.time(),
                    reason,
                )
                # The peers are starting the same cohort and cannot finish
                # without this node; tell them before this node goes.
                if publish_down and self._restart_coordinator is not None:
                    self._restart_coordinator.publish_down(
                        failed_generation, reason
                    )
                # The shutdown below ends the process through uvicorn, which
                # knows nothing of why; the record names it first.
                eventlog_process.record_exit(1, exit_reason, logger=logger)
                self._request_server_shutdown()
            return
        logging.getLogger("uvicorn.error").error(
            "Worker cohort failed after readiness; entering workers_down: %s",
            reason,
        )
        # The cohort spans every node, so a peer that is still serving is
        # serving into a broken world. Published right after the claim, before
        # the teardown that takes minutes, so the peers quiesce early.
        if publish_down and self._restart_coordinator is not None:
            self._restart_coordinator.publish_down(failed_generation, reason)
        try:
            if self._quiesce_hook is not None:
                self._quiesce_hook()
            self._monitor_stop_event.set()
            monitor = self._monitor_thread
            if monitor is not None and monitor is not threading.current_thread():
                monitor.join(timeout=5)
                self._monitor_thread = None
            # As in restart_workers: the surviving workers' sockets close in
            # the teardown, which is part of this cohort's swap. Failing to
            # open it must not skip the teardown and reconcile below; those
            # disconnects then only mark this already-failed cohort failed.
            try:
                self._begin_distributed_weight_swap()
            except Exception:
                logger.exception(
                    "Could not begin the distributed weight cohort swap"
                )
            try:
                if self.worker_process is not None:
                    self._stop_workers()
                    self.worker_process = None
                self._reconcile(reason, fail_in_flight=True)
            except Exception:
                logger.exception("Worker failure reconciliation failed")
            else:
                # The dead cohort is reaped: clear the latch its failure set in
                # the daemon now, so the next restart starts from a clean
                # cohort. If this fails the swap stays open and that restart
                # retries it.
                try:
                    self._finish_distributed_weight_swap()
                except Exception:
                    if self._stopping:
                        # An intentional shutdown reached the daemon while the
                        # swap was finishing. Expected: the daemon refuses new
                        # work once it is stopping, and no restart follows to
                        # retry anything, so this is a one-line reason rather
                        # than a failure with a traceback.
                        logger.info(
                            "Distributed weight cohort swap after the worker "
                            "failure was interrupted by the shutdown"
                        )
                    else:
                        logger.exception(
                            "Distributed weight cohort swap after the worker "
                            "failure did not complete; the next restart "
                            "retries it"
                        )
        finally:
            if self._cluster_fail_fast:
                # Still holding the teardown, so no restart can begin between
                # it and the exit.
                self._exit_cluster(exit_reason)
            self._teardown_lock.release()

    @staticmethod
    def _request_server_shutdown() -> None:
        try:
            os.kill(os.getpid(), signal.SIGINT)
        except Exception:
            logger.error("Failed to signal server shutdown", exc_info=True)

    # ---------------------- Distributed-weight cohort swap ----------------------
    # The daemon outlives worker cohorts. Every path that tears a cohort down
    # while the server keeps running (restart_workers and the monitor's
    # failure path) brackets that teardown with a swap: begin before the
    # workers' sockets close, finish once they are reaped. stop() instead
    # tears the daemon down with the cohort (prepare_stop, then stop).
    def _distributed_weight_cohort(self) -> int:
        """The cohort epoch the next spawned workers must name in their hello."""
        if self.distributed_weight_daemon is None:
            return 0
        return int(self.distributed_weight_daemon.cohort_epoch())

    def _distributed_weight_failure_reason(self) -> Optional[str]:
        """Why this node's distributed-weight daemon cannot serve the current
        cohort, or None while it can.

        The daemon lives in this process and never calls back into Python, so
        its two latches are read here: the transport (permanent, a cold
        restart is required) and the current cohort (cleared by the next
        cohort swap, so a worker restart recovers). Unread, an idle pool kept
        answering /health 200 and admitting batches until the next streamed
        prefill reached the latch. A probe that fails leaves the daemon's
        state unknown, which is a failure too: serving on it is not safe.
        """
        daemon = self.distributed_weight_daemon
        if daemon is None:
            return None
        node = self.args.node_rank
        # Everything read from the report is inside the guard: an exception
        # escaping here would end the monitor thread, and with it the
        # detection of worker exits too.
        try:
            status = json.loads(daemon.status())
            if status["failed"]:
                return (
                    f"distributed weight daemon on node {node} failed "
                    f"({status['failure_class']}, cold restart required): "
                    f"{status['failure']}"
                )
            cohort = status["cohort"]
            if cohort["faulted"]:
                return (
                    f"distributed weight daemon on node {node} failed worker "
                    f"cohort {cohort['epoch']} ({cohort['fault_class']}, "
                    f"worker restart required): {cohort['fault']}"
                )
            return None
        except Exception as exc:
            return (
                f"distributed weight daemon on node {node} could not report "
                f"its status: {type(exc).__name__}: {exc}"
            )

    def _begin_distributed_weight_swap(self) -> None:
        if self.distributed_weight_daemon is None:
            return
        epoch = int(self.distributed_weight_daemon.begin_cohort_swap())
        logging.getLogger("uvicorn.error").info(
            "[restart] distributed weight cohort swap begun: cohort=%d", epoch
        )

    def _finish_distributed_weight_swap(self) -> Optional[Dict[str, Any]]:
        if self.distributed_weight_daemon is None:
            return None
        report = json.loads(
            self.distributed_weight_daemon.finish_cohort_swap(
                self._DISTRIBUTED_WEIGHT_SWAP_TIMEOUT_S
            )
        )
        logging.getLogger("uvicorn.error").info(
            "[restart] distributed weight cohort swap finished: %s",
            json.dumps(report, sort_keys=True),
        )
        return report

    # ---------------------- Model loading helpers ----------------------
    def _stage_distributed_weight_store(self) -> None:
        """Map a server-owned tmpfs copy of the store when the config sets
        ``store_residency``; a legacy config maps ``store_path`` directly.

        Runs before the daemon starts, so the daemon and every worker of
        every cohort receive the same effective config. Released by
        :meth:`_release_staged_weight_store` once both are gone; a worker
        restart never touches it.

        Reported as the ``store-staging`` phase: the copy reads every byte of
        the source store, so it is the one phase of THIS process that a
        filesystem which stops answering can park in, and the startup phase
        watchdog bounds it exactly as it bounds a worker's phases.
        """
        from batchgen.server.weight_store_staging import (
            stage_distributed_weight_store,
        )

        with self._server_startup_phase(PHASE_STORE_STAGING):
            staged = stage_distributed_weight_store(
                self.args.distributed_weight_config,
                self.args.runtime_identity.runtime_dir,
                fast_init=self.args.fast_init,
            )
        self._staged_weight_store = staged
        self._distributed_weight_config_path = (
            staged.effective_config_path
            if staged is not None
            else Path(self.args.distributed_weight_config)
        )

    def _release_staged_weight_store(self) -> None:
        """Drop this server's hold on the staged store (removing a ``run``
        copy). Only after the daemon is stopped and the workers are reaped:
        until then something still maps it, so an incomplete stop keeps the
        hold until this process exits."""
        staged = getattr(self, "_staged_weight_store", None)
        if staged is None or self.distributed_weight_daemon is not None:
            return
        self._staged_weight_store = None
        try:
            staged.release()
        except Exception:
            logger.exception(
                "Releasing the staged distributed weight store %s failed",
                staged.directory,
            )

    def _start_distributed_weight_daemon(self) -> None:
        from batchgen.worker.engine.composition_root import (
            get_model_launch_capabilities,
            load_distributed_weight_store_config,
        )

        caps = get_model_launch_capabilities(self.args.model)
        if not caps.supports_distributed_weight_store:
            raise ValueError(caps.distributed_store_unsupported_message)

        config_path = self._distributed_weight_config_path
        config = load_distributed_weight_store_config(config_path)
        if int(config["num_nodes"]) != int(self.args.nnodes):
            raise ValueError(
                "distributed weight config lists "
                f"{config['num_nodes']} node IPs, which does not match "
                f"--nnodes {self.args.nnodes}"
            )
        if int(config["node_rank"]) != int(self.args.node_rank):
            raise ValueError(
                "distributed weight config node_rank does not match "
                f"--node-rank: {config['node_rank']} != {self.args.node_rank}"
            )
        self.distributed_weight_config = config
        self.distributed_weight_daemon = bg_lib.DistributedWeightDaemon(
            str(config_path)
        )
        self.distributed_weight_daemon.start()
        logger.info(
            "Distributed weight daemon started for node %d: store=%s",
            self.args.node_rank,
            config["store_path"],
        )

    def _load_model_from_distributed_store(self) -> None:
        from batchgen.worker.engine.composition_root import (
            get_distributed_weight_store_adapter,
        )

        config = self.distributed_weight_config
        if config is None:
            raise RuntimeError("distributed weight config is not loaded")
        adapter = get_distributed_weight_store_adapter()
        self._close_skeleton_memfd()
        self.skeleton_state_dict = None
        self.parameter_server_instance = None
        self.model_info = {
            "huggingface_ckpt_name": self.args.model,
            "shm_name": adapter.node_shm_label(self.args.node_rank),
            "tensor_meta_shm_name": "",
            "converted_ckpt_dir": self.args.converted_ckpt_dir,
            "parameter_server_size": int(config["store_bytes"]),
        }

    def _download_model_snapshot(self, hf_cache_dir: Path) -> Path:
        logger.info("Downloading model artifacts to %s", hf_cache_dir)
        from huggingface_hub import snapshot_download

        return Path(
            snapshot_download(
                self.args.model,
                cache_dir=hf_cache_dir,
                ignore_patterns=["flax*", "tf*"],
            )
        )

    def _load_model_locally(
        self, _hf_cache_dir: Path, converted_ckpt_dir: Path
    ) -> None:
        from batchgen.contracts.parameter_server import (
            LocalParameterServerRequest,
        )
        from batchgen.worker.engine.composition_root import (
            create_local_parameter_server,
        )

        parameter_server = create_local_parameter_server(
            LocalParameterServerRequest(
                model_name=self.args.model,
                cache_dir=getattr(self.args, "cache_dir", None),
                converted_ckpt_dir=converted_ckpt_dir,
                enable_hugetlbfs=getattr(self.args, "enable_hugetlbfs", False),
                enable_thp=getattr(self.args, "fast_init", False),
                allowed_numa_nodes=getattr(self, "_allowed_numa_nodes", ()),
                debug_num_layers=getattr(self.args, "debug_num_layers", None),
                speculative_algorithm=getattr(self.args, "speculative_algorithm", None),
            )
        )
        logger.info("Calling parameter_server.Init() for %s", self.args.model)
        shm_name, tensor_meta_shm_name = parameter_server.Init()
        # Publish the owner before anything else can fail: a startup rollback
        # has to be able to release the regions Init just created.
        self.parameter_server_instance = parameter_server
        ps_size = parameter_server.parameter_server.byte_size()
        logger.info(
            "Local parameter server size=%.2f GB; fetching skeleton_state_dict",
            ps_size / 1024**3,
        )

        # Stash skeleton_state_dict in a memfd to avoid passing tensors through mp.spawn
        skeleton_state_dict = parameter_server.parameter_server.get_skeleton_state_dict()
        self._store_skeleton_state_dict(skeleton_state_dict)
        self.skeleton_state_dict = None  # Don't keep tensors in memory
        self.model_info = {
            "huggingface_ckpt_name": self.args.model,
            "shm_name": shm_name,
            "tensor_meta_shm_name": tensor_meta_shm_name,
            "converted_ckpt_dir": converted_ckpt_dir,
            "parameter_server_size": ps_size,
        }
        logger.info("Local parameter server initialized: %s", self.model_info)

    def _load_model_from_remote_server(
        self, endpoint: str, hf_cache_dir: Path, converted_ckpt_dir: Path
    ) -> None:
        host, port = self._parse_parameter_server_endpoint(endpoint)
        logger.info("Using external parameter server at %s:%d", host, port)
        client = ParameterServerClient(host=host, port=port)
        client.load_model(
            huggingface_ckpt_name=self.args.model,
            hf_cache_dir=hf_cache_dir,
            cache_dir=self.args.cache_dir,
            converted_ckpt_dir=converted_ckpt_dir,
        )
        info = client.get_model_info()
        for required in (
            "shm_name",
            "tensor_meta_shm_name",
            "parameter_server_size",
        ):
            if required not in info:
                raise RuntimeError(
                    f"Remote parameter server response missing '{required}'"
                )
        skeleton = info.get("skeleton_state_dict")
        if skeleton is None:
            raise RuntimeError(
                "Remote parameter server did not return a skeleton_state_dict"
            )

        # Stash skeleton_state_dict in a memfd to avoid passing tensors through mp.spawn
        self._store_skeleton_state_dict(skeleton)
        self.skeleton_state_dict = None  # Don't keep tensors in memory
        self.parameter_server_instance = None
        self.model_info = {
            "huggingface_ckpt_name": info.get(
                "huggingface_ckpt_name", self.args.model
            ),
            "shm_name": info["shm_name"],
            "tensor_meta_shm_name": info["tensor_meta_shm_name"],
            "converted_ckpt_dir": info.get("converted_ckpt_dir", converted_ckpt_dir),
            "parameter_server_size": info["parameter_server_size"],
        }
        self.args.converted_ckpt_dir = Path(self.model_info["converted_ckpt_dir"])
        if not self.args.cache_dir:
            self.args.cache_dir = info.get("cache_dir") or self.args.converted_ckpt_dir
        logger.info(
            "Fetched shared memory handles from remote parameter server"
        )

    def _configure_host_kv_cache_budget(self) -> None:
        if self.args.host_kv_cache_size is not None:
            available_mem = self.args.host_kv_cache_size
        else:
            import shutil

            import psutil

            # Calculate host memory based budget: host_mem * 0.9 - model_size
            mem = psutil.virtual_memory()
            model_size_gb = self.model_info.get("parameter_server_size", 0) / (1024**3)
            host_mem_budget = int(mem.total * 0.9 / (1024**3) - model_size_gb)

            # Check /dev/shm free space
            try:
                shm_stat = shutil.disk_usage("/dev/shm")
                shm_free_gb = shm_stat.free // (1024**3)
            except (OSError, FileNotFoundError):
                shm_free_gb = host_mem_budget  # Fallback if /dev/shm not available

            # Use minimum of host memory budget and /dev/shm free space
            available_mem = min(host_mem_budget, shm_free_gb)

            # Warn if /dev/shm is limiting
            if shm_free_gb < host_mem_budget:
                from batchgen.server.weight_store_staging import (
                    shm_remount_command,
                )

                logger.warning(
                    "Host KV cache size limited by /dev/shm free space (%d GB). "
                    "For full utilization, size /dev/shm to host memory minus "
                    "the OS reserve: sudo %s",
                    shm_free_gb,
                    shm_remount_command("/dev/shm", mem.total),
                )

            logger.info(
                "Auto-detected host KV cache size: %d GB "
                "(host_mem=%.1f GB, model_size=%.1f GB, /dev/shm_free=%d GB)",
                available_mem,
                mem.total / (1024**3),
                model_size_gb,
                shm_free_gb,
            )

        if available_mem <= 0:
            raise RuntimeError("Unable to determine host KV cache budget")
        # Host KV cache is per-node shared - no division needed
        self.args_dict = vars(self.args)
        self.args_dict["host_kv_cache_size_per_rank"] = available_mem

    @staticmethod
    def allocate_host_kv_cache(
        host_kv_cache_size_gb: int, model_name: str,
        primary_shm_name: str,
        aux_shm_name: str,
        enable_thp: bool = False,
        kv_dtype: str = "bfloat16",
        allowed_numa_nodes: Tuple[int, ...] = (),
        *,
        primary_kv_layout: Any | None = None,
    ) -> Any:
        from batchgen.kv_cache.dual_host_kv_coordinator import create_dual_host_kv_managers
        from batchgen.kv_cache.host_kv_mananger_config import build_server_host_kv_config

        # DSA models: split budget into primary + auxiliary
        dual = create_dual_host_kv_managers(
            model_name=(KVProfileSource(model_name, primary_kv_layout)
                        if primary_kv_layout is not None else model_name),
            host_kv_cache_size=int(host_kv_cache_size_gb * (1024**3)),
            enable_thp=enable_thp,
            allowed_numa_nodes=allowed_numa_nodes,
            primary_shm_name=primary_shm_name,
            aux_shm_name=aux_shm_name,
        )
        if dual is not None:
            primary_mgr, aux_mgr = dual
            logger.info(
                "Allocated dual host KV cache: primary + auxiliary (DSA indexer)"
            )
            return primary_mgr, aux_mgr

        config = build_server_host_kv_config(
            host_kv_cache_size=int(host_kv_cache_size_gb * (1024**3)),
            model_name=model_name,
            shm_name=primary_shm_name,
            kv_dtype=kv_dtype,
            allowed_numa_nodes=allowed_numa_nodes,
            primary_kv_layout=primary_kv_layout,
        )
        config.enable_thp = enable_thp
        # Select manager based on model's KV cache configuration
        # MLA models (num_v_heads=0) don't have V cache, GQA/MHA models (num_v_heads>0) do
        if config.num_v_heads == 0:
            host_paged_kv_manager = bg_lib.MLAHostPagedKVManager(config)
        else:
            host_paged_kv_manager = bg_lib.MHAHostPagedKVManager(config)
        host_paged_kv_manager.initialize(True)
        return host_paged_kv_manager

    def _initialize_prefix_cache_owner(self) -> None:
        self.prefix_cache_runtime_config, self.prefix_cache_coordinator = (
            self._create_prefix_owner(self.args.host_kv_cache_size)
        )

    def _create_prefix_owner(self, budget_gib):
        from batchgen.kv_cache.dual_host_kv_coordinator import (
            DualHostKVCoordinator,
        )
        from batchgen.prefix_reuse.config import (
            build_prefix_cache_runtime_config,
            create_host_prefix_cache_coordinator,
        )

        # Size the index from the same Host-KV split the workers use.
        host_budget = int(budget_gib * (1024**3))
        identity = self.args.runtime_identity
        configs = DualHostKVCoordinator.build_host_configs(
            (KVProfileSource(self.args.model, self.primary_kv_layout)
             if self.primary_kv_layout is not None else self.args.model),
            host_budget,
            identity.host_kv_shm_name, identity.host_kv_aux_shm_name,
        )
        if configs is None:
            host_config = build_host_kv_config(
                model_name=self.args.model, host_kv_cache_size=host_budget,
                kv_dtype=self.args.kv_dtype,
                primary_kv_layout=self.primary_kv_layout,
            )
            aux_config = None
        else:
            host_config, aux_config = configs
        config = build_prefix_cache_runtime_config(
            model_name=self.args.model,
            kv_dtype=self.args.kv_dtype,
            host_kv_config=host_config,
            aux_host_kv_config=aux_config,
            shm_name=self.args.runtime_identity.prefix_cache_shm_name,
            debug_stats=self.args.prefix_cache_debug_stats,
        )
        return config, create_host_prefix_cache_coordinator(
            core_engine_module=bg_lib,
            runtime_config=config,
            create_region=True,
        )

    def _shutdown_prefix_cache_owner(self) -> None:
        if self.prefix_cache_runtime_config is None:
            return
        # The region is an anonymous memfd: dropping the owner coordinator
        # closes the last creator-side reference and the kernel reclaims the
        # memory once the final worker mapping disappears. Nothing is named,
        # so there is nothing to unlink.
        self.prefix_cache_coordinator = None
        self.prefix_cache_runtime_config = None

    @staticmethod
    def _parse_parameter_server_endpoint(endpoint: str) -> tuple[str, int]:
        value = (endpoint or "").strip()
        if not value:
            raise ValueError("BATCHGEN_PARAMETER_SERVER_ENDPOINT is empty")
        if ":" in value:
            host, port_str = value.rsplit(":", 1)
            host = host or "localhost"
            port = int(port_str)
        else:
            host = value
            port = 10900
        return host, port
