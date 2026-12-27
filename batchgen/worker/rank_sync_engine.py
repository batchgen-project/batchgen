"""Cross-rank synchronization and communicator lifecycle.

Responsibility:
    Coordinate rank shutdown, reconcile sequence metadata and agree on MoE token counts.
Owns:
    Communicator handles, port configuration, the shutdown probe and the sync coordinator.
Depends on:
    Distributed backends, decode state, admission context and local shutdown contracts.
Out of scope:
    Draining pending transfers and deciding when to exit the process.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        'Own rank synchronization, communicator lifecycle, and reconciliation of replicated sequence metadata.'
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "RankSyncEngine._rank",
        "RankSyncEngine._world_size",
        "RankSyncEngine._nccl_port",
        "RankSyncEngine._pynccl_port_base",
        "RankSyncEngine._pynccl_port_span",
        "RankSyncEngine._nccl_group",
        "RankSyncEngine._gloo_migration_group",
        "RankSyncEngine.comm",
        "RankSyncEngine._sync_coordinator",
        "RankSyncEngine._nvshmem_initialized_this_run",
        "RankSyncEngine._cohort_shutdown_probe_value",
        "RankSyncEngine._cohort_shutdown_observed",
        "RankSyncEngine._decode_local_count_cpu",
        "RankSyncEngine._decode_all_rank_counts_cpu",
        "RankSyncEngine._decode_all_rank_counts_gpu",
    ),
    "allowed_collaborators": (
        "batchgen.worker.bounded_collective",
        "batchgen.distributed.decode_dp_group",
        "batchgen.distributed.device_communicators.pynccl",
        "batchgen.distributed.utils",
        "batchgen.worker.admission.context",
        "batchgen.worker.server_config",
        "batchgen.worker.decode_state",
        "batchgen.worker.quiesce_types",
        "batchgen.worker.sync",
        "batchgen.sequence.lifespan",
        "batchgen.eventlog.process",
    ),
    "reads": (
        "collective.all_gather_object",
        "context.global_batch",
        "context.rank",
        "context.torch_device",
        "context.uuid_to_local",
        "ctx.facts",
        "ctx.parallel_manager",
        "decode_state.current_decode_max_rank_batch_size",
        "decode_state.decode_all_rank_counts",
        "decode_state.decode_all_rank_counts.detach",
        "decode_state.decode_all_rank_counts.max",
        "decode_state.decode_all_rank_counts.split",
        "decode_state.decode_all_rank_counts.tolist",
        "decode_state.decode_local_count_tensor",
        "decode_state.decode_local_count_tensor.fill_",
        "decode_state.record_rank_counts",
        "decode_state.update_batch_sizing",
        "parallel_manager.set_num_tokens_per_rank",
        "layout.decode",
        "layout.prefill",
        "layout.prefill.moe.group_size",
        "layout.prefill.moe.residency",
        "layout.prefill.moe.scheme",
        "pending_tasks[].done",
        "pool.get_sequence",
        "pool.get_sequence().current_context_length",
        "pool.get_sequence().decode_dp_group",
        "pool.get_sequence().decoded_length",
        "pool.get_sequence().eos_reached",
        "pool.get_sequence().gpu_pages_allocated",
        "pool.get_sequence().host_owned_pages",
        "pool.get_sequence().host_pages_allocated",
        "pool.get_sequence().host_token_capacity",
        "pool.get_sequence().kda_record_pages",
        "pool.get_sequence().log_event",
        "pool.get_sequence().max_decode_length",
        "pool.get_sequence().mirror_decode_state",
        "pool.get_sequence().mirror_host_counters",
        "pool.get_sequence().mirror_prompt_length",
        "pool.get_sequence().original_max_decode_length",
        "pool.get_sequence().original_prompt_length",
        "pool.get_sequence().prompt_length",
        "pool.get_sequence().reentry_decoded_baseline",
        "pool.get_sequence().repair_context_identity",
        "pool.get_sequence().total_decoded_before_eviction",
        "pool.get_sequence().validate_metadata",
        "trajectories.has_sequence",
        "trajectories.metadata",
        "trajectories.slot_for",
    ),
    "writes": (),
    "writes_via_local": (
        "pool.get_sequence()._rep_detected",
        "pool.get_sequence().eos_reached",
        "pool.get_sequence().kda_record_pages",
        "pool.get_sequence().max_decode_length",
        "pool.get_sequence().original_max_decode_length",
        "pool.get_sequence().reentry_decoded_baseline",
        "pool.get_sequence().total_decoded_before_eviction",
    ),
    "mutates": (
        "decode_state.decode_local_count_tensor.fill_()",
    ),
    "orderings": (
        "every rank issues the same collective in the same order; communicator cleanup and its barrier precede collective recreation.",
        "quiesce polls task completion and the device event before ordered teardown; a missed deadline returns a self-exit outcome to the caller.",
        "Gather sequence reports before merging host counters from the host-KV owner.",
    ),
}

import gc
import logging
import os
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, List, Set, Tuple

import torch
import torch.distributed as dist

from batchgen.distributed.device_communicators.pynccl import PyNcclCommunicator
from batchgen.distributed.utils import StatelessProcessGroup
from batchgen.worker.admission.context import DecodePhaseContext
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_gather,
    drain_cuda_stream_bounded,
    make_wait_probe,
)
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.quiesce_types import (
    COHORT_QUIESCE_DEADLINE_S,
)
from batchgen.worker.quiesce_types import (
    QuiesceOutcome as QuiesceOutcome,
)
from batchgen.worker.quiesce_types import (
    QuiesceProbeProtocol as QuiesceProbeProtocol,
)
from batchgen.worker.server_config import BATCHGEN_MULTI_BATCH_DIAG
from batchgen.worker.sync import (
    SyncContext,
    SyncCoordinator,
    TorchDistCollectiveBackend,
)

BATCHGEN_ENABLE_ALL_TO_ALL = os.environ.get("BATCHGEN_ENABLE_ALL_TO_ALL")
if BATCHGEN_ENABLE_ALL_TO_ALL == "1":
    try:
        from pplx_kernels import nvshmem_init
    except ImportError as exc:
        logging.warning("Failed to import pplx_kernels.nvshmem_init: %s", exc)
        nvshmem_init = None
else:
    nvshmem_init = None


_COHORT_QUIESCE_DEADLINE_S = COHORT_QUIESCE_DEADLINE_S
_COHORT_QUIESCE_POLL_INTERVAL_S = 1e-3
_COHORT_QUIESCE_DEADLINE_REASON = "quiesce-deadline"
_COHORT_SELF_EXIT_DIAG_TIMEOUT_S = 2.0


def _is_port_available(host: str, port: int) -> bool:
    """Check if a port is available for binding on the given host."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((host, port))
            return True
    except (OSError, socket.error):
        return False


def _find_available_port(host: str, start_port: int, max_attempts: int = 100) -> int:
    """Find an available port starting from start_port.

    Args:
        host: Host address to bind to
        start_port: Starting port number to check
        max_attempts: Maximum number of ports to try

    Returns:
        An available port number

    Raises:
        RuntimeError: If no available port is found within max_attempts
    """
    for offset in range(max_attempts):
        port = start_port + offset
        if _is_port_available(host, port):
            return port
    raise RuntimeError(f"No available port found in range [{start_port}, {start_port + max_attempts})")


def require_phase_group(group, *, size: int, world_size: int, name: str):
    """NCCL's default group is valid only for a world-wide layout slot."""
    if group is None:
        if size != world_size:
            raise RuntimeError(f"{name} requires a process group of size {size}")
    elif dist.get_world_size(group) != size:
        raise RuntimeError(f"{name} process group does not match declared size {size}")
    return group


@dataclass(frozen=True)
class StreamedPrefillSync:
    """Agree on a pass count per wave and one padded row count per pass."""

    device: Any
    group: Any
    set_rows: Callable
    empty_pass: Callable
    world_transport: bool

    @classmethod
    def from_layout(cls, layout, manager, *, device, world_size, replica=False):
        from batchgen.contracts.parallel_declaration import RESIDENCY_STREAMED, SCHEME_EP

        attention = layout.prefill.attention.group_size
        if attention >= layout.decode.attention.group_size:
            return None
        moe = layout.prefill.moe
        if (moe.scheme != SCHEME_EP or moe.residency != RESIDENCY_STREAMED
                or attention >= moe.group_size):
            return None
        if moe.group_size % attention:
            raise ValueError("streamed expert group must contain whole attention groups")
        setter = getattr(manager, "set_streamed_sp8_local_rows_pad", None)
        empty = getattr(manager, "run_streamed_sp8_empty_prefill_pass", None)
        if not callable(setter) or not callable(empty):
            raise RuntimeError(
                "cross-group streamed EP prefill requires "
                "set_streamed_sp8_local_rows_pad and run_streamed_sp8_empty_prefill_pass"
            )
        group = require_phase_group(
            getattr(manager, "_weight_tp_group", None),
            size=moe.group_size, world_size=world_size, name="streamed prefill EP",
        )
        hierarchical = getattr(manager, "streamed_sp8_requires_global_pass_alignment", None)
        world_transport = moe.group_size < world_size and (
            replica or (hierarchical is not None and hierarchical())
        )
        return cls(device, group, setter, empty, world_transport)

    def maximum(self, local: int, *, world: bool = False) -> int:
        value = torch.tensor([local], dtype=torch.int64, device=self.device)
        dist.all_reduce(value, op=dist.ReduceOp.MAX, group=None if world else self.group)
        # Both the pass loop and the model's collective shapes are host-sized.
        return int(value.item())

    def forward(self, local_rows: int, forward=None, *args, **kwargs):
        padded = self.maximum(local_rows)
        if not local_rows:
            if padded:
                self.empty_pass(padded)
            return None
        try:
            self.set_rows(padded)
            return forward(*args, **kwargs)
        finally:
            self.set_rows(None)


class RankSyncEngine:
    """Cross-rank coordination and its communication-service lifecycle."""

    def __init__(
        self,
        *,
        nccl_port: int = 0,
        pynccl_port_base: int = 0,
        pynccl_port_span: int = 0,
    ) -> None:
        self._nccl_group = None
        self._nccl_port = nccl_port
        self._pynccl_port_base = pynccl_port_base
        self._pynccl_port_span = pynccl_port_span
        self.comm = None
        self._sync_coordinator = None
        self._gloo_migration_group = None
        self._nvshmem_initialized_this_run = False
        self._cohort_shutdown_probe_value = None
        self._cohort_shutdown_observed = False
        # Persistent host/device buffers for _sync_decode_moe_rank_counts so
        # decode boundaries never allocate pinned host memory per call.
        self._decode_local_count_cpu = None
        self._decode_all_rank_counts_cpu = None
        self._decode_all_rank_counts_gpu = None

    # ---- Cohort shutdown and the bounded local quiesce ---------------------

    @property
    def cohort_shutdown_observed(self) -> bool:
        """Whether this rank has observed cohort shutdown during the active run."""
        return self._cohort_shutdown_observed

    def mark_cohort_shutdown_observed(self) -> None:
        """Record that cohort shutdown has been observed on this rank."""
        self._cohort_shutdown_observed = True

    def reset_cohort_shutdown_observed(self) -> None:
        """Clear the observed cohort-shutdown latch."""
        self._cohort_shutdown_observed = False

    def set_cohort_shutdown_probe(self, *, probe) -> None:
        """Install the zero-argument cohort-teardown probe.

        ``probe()`` answers one question -- has this cohort's teardown begun --
        and the supervisor owns what backs it (a plain load from a lock-free
        shared byte the manager stores to).  Keeping it a callable is what keeps
        the flag's shape, and the no-handshake contract that goes with it, out
        of this class.
        """
        self._cohort_shutdown_probe_value = probe

    def _cohort_shutdown_requested(self) -> bool:
        """Has this cohort's teardown begun?

        Called once per decode step on the hot path, so it stays a single
        attribute load and, when armed, one shared-byte load behind the probe:
        no lock, no allocation, no logging.  Unarmed (no supervisor, or a code
        path that never serves a pool) it is a ``None`` test and nothing else.
        """
        probe = self._cohort_shutdown_probe_value
        return probe is not None and probe()

    def poll_until(self, *, rank: int, ready: Callable[[], bool], deadline: float) -> bool:
        """Poll one NON-BLOCKING readiness probe until the shared deadline.

        ``ready()`` must answer "is this work finished?" without waiting:
        ``KVAsyncTask.done()`` (a ``wait_for(0s)`` status test) and
        ``cudaEventQuery`` behind ``torch.cuda.Event.query()`` are the two
        shapes used here.  That is the whole point of this helper.  The waits
        themselves may NOT be bounded this way, nor on a helper thread: the
        append task's ``wait`` holds the GIL while it blocks, so one such call
        anywhere in the process freezes the deadline that is supposed to bound
        it, the abort watchdog and the supervisor's self-exit net along with it.

        The probe is read once before the clock, so work that is already
        finished proves itself even if the budget is gone -- readiness is
        readiness, and self-exiting a rank whose readers have all returned would
        throw away a perfectly ordered unwind.

        Returns True only if the probe answered True.  Anything else, including
        a probe that raises (a task type with no non-blocking ``done()``), is
        reported as not-quiesced: this runs during teardown, and the caller's
        safe answer to "I cannot prove the local readers are done" is to end the
        process rather than unwind.  It never raises, for the same reason the
        quiesce itself never raises.
        """
        try:
            while True:
                if ready():
                    return True
                if time.perf_counter() >= deadline:
                    return False
                time.sleep(_COHORT_QUIESCE_POLL_INTERVAL_S)
        except BaseException:
            # Never perform synchronous logging on the deadline-critical quiesce
            # path: a blocked handler would defeat the shared budget. The caller
            # routes failure diagnostics through the bounded self-exit path.
            return False

    def pending_kv_appends_done(self, *, pending_tasks) -> bool:
        """Has every pending host-KV append task finished?  Never waits.

        ``done()`` is ``future_.wait_for(0s) == ready`` in the native task
        (``core/KV_Storage/host_paged_kv_worker_view.h:93-99``, bound at
        ``core/batchgen_Binding.cpp:969``), so this is a status read per task and
        nothing else.  ``None`` entries are skipped exactly as the real drain
        skips them, and a worker that never created the list (the drain's own
        ``hasattr`` guard admits that case) has nothing in flight.
        """
        for task in pending_tasks:
            if task is not None and not task.done():
                return False
        return True

    def record_quiesce_device_event(self, *, torch_device: Any) -> Any:
        """A non-blocking probe for the device work this rank already queued.

        This replaces the ``torch.cuda.synchronize(torch_device)`` the load
        drain used to end in: on an abandoned step that sync is unbounded, and
        it is the last thing standing between the teardown and the unwakeable
        state one level down.  An event recorded on the worker's current stream
        (the stream the decode step records its token event on) is ready exactly
        once the work queued ahead of it has run, and ``query()`` reads that
        with ``cudaEventQuery`` -- no wait, no GIL hazard.

        Returns the event, or ``None`` if it could not even be recorded, which
        the caller treats as "the device state cannot be proven" and self-exits.
        """
        try:
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(torch_device))
            return event
        except BaseException:
            # Never perform synchronous logging on the deadline-critical quiesce
            # path; diagnostics are emitted on the bounded self-exit path.
            return None

    def self_exit_on_quiesce_deadline(
        self,
        *,
        rank: int,
        diagnostics: Tuple[str, ...] = (),
    ) -> int:
        """End this process instead of unwinding past a quiesce that did not land.

        The ordered teardown releases the very mappings the parked waits hold
        raw pointers into -- the host-KV appends are std::async threads reading
        the worker view's page table unlocked -- so an unwind that cannot prove
        they finished is a use-after-free during teardown.  That is the one
        hazard this whole exit path exists to avoid, so when the bound expires
        the rank takes the supervisor's own bounded outcome directly.

        The marker keeps the ``path=self-exit`` grep key the supervisor's safety
        net emits, so marker accounting still sums, and adds a reason so the two
        causes stay distinguishable in the logs.  ``os._exit`` runs no atexit
        hook and no stream flush, so the marker is flushed first or it is lost.

        The status, the path marker and the pre-exit flush are the worker exit
        protocol the supervisor uses too; both take them from
        ``batchgen.eventlog.process``, so there is one definition of each.
        """
        from batchgen.eventlog.process import (
            EXIT_PATH_SELF_EXIT,
            WORKER_SELF_EXIT_CODE,
            flush_logs_before_exit,
            record_exit,
        )

        def _emit_self_exit_diagnostics() -> None:
            for msg in diagnostics:
                try:
                    logging.warning("%s", msg)
                except BaseException:
                    pass
            try:
                logging.error(
                    "[shutdown] worker exit path=%s rank=%s pid=%s reason=%s",
                    EXIT_PATH_SELF_EXIT,
                    rank,
                    os.getpid(),
                    _COHORT_QUIESCE_DEADLINE_REASON,
                )
            except BaseException:
                pass
            try:
                flush_logs_before_exit()
            except BaseException:
                pass
            try:
                record_exit(WORKER_SELF_EXIT_CODE, _COHORT_QUIESCE_DEADLINE_REASON)
            except BaseException:
                pass

        try:
            diag = threading.Thread(
                target=_emit_self_exit_diagnostics,
                name=f"worker-quiesce-self-exit-diag-{rank}",
                daemon=True,
            )
            diag.start()
            diag.join(timeout=_COHORT_SELF_EXIT_DIAG_TIMEOUT_S)
        except BaseException:
            pass
        return WORKER_SELF_EXIT_CODE

    @staticmethod
    def _safe_abort_pending_kda_restore(pending_async_task, *, rank: int) -> None:
        try:
            abort_kda = getattr(pending_async_task, "abort_kda_restore", None)
            if callable(abort_kda):
                abort_kda()
        except BaseException:
            logging.warning(
                "Rank %s: aborting pending async KDA restores at the decode "
                "teardown boundary failed; continuing the ordered teardown",
                rank,
                exc_info=True,
            )

    # ---- Communicator handles ----------------------------------------------

    def bind_runtime(self, *, rank: int, world_size: int) -> None:
        """Bind the process identity before creating migration communicators."""
        self._rank = rank
        self._world_size = world_size

    def get_or_create_gloo_group(self):
        """Get or create a Gloo process group for CPU tensor migrations.

        Gloo backend supports CPU tensors and can use RDMA if available.
        This is more memory efficient than NCCL (which requires GPU staging).

        Returns:
            The Gloo process group for CPU tensor operations.
        """
        if self._gloo_migration_group is None:
            rank = self._rank
            logging.debug(f"Rank {rank}: Creating Gloo process group for CPU migrations")
            # Create a new group with Gloo backend including all ranks
            self._gloo_migration_group = dist.new_group(
                ranks=list(range(self._world_size)),
                backend="gloo"
            )
            logging.debug(f"Rank {rank}: Gloo process group created")
        return self._gloo_migration_group

    def ensure_pynccl_communicator(
        self,
        *,
        rank: int,
        world_size: int,
        local_rank: int,
        torch_device: Any,
    ) -> Any:
        """Create the PyNccl communicator unless every rank already holds one.

        Collective and idempotent: the need-init vote, the port broadcast and
        the pre-TCPStore barrier are all torch.distributed collectives, so every
        rank must call this together. Once all ranks have a communicator the
        vote fails and nothing is created.
        """
        if os.getenv("BATCHGEN_ENABLE_ALL_TO_ALL", "0") != "0":
            return self.comm

        # Verify rank consistency
        if dist.is_initialized():
            assert rank == dist.get_rank(), \
                f"Rank mismatch: self.rank={rank}, dist.get_rank()={dist.get_rank()}"

        # Skip PyNccl initialization for single GPU (no inter-GPU communication needed)
        if world_size == 1:
            logging.debug("Single GPU mode: skipping PyNccl communicator initialization")
            return self.comm

        comm_master_addr = os.getenv("COMM_MASTER_ADDR")

        # Coordinate PyNccl initialization across all ranks
        # Use all_reduce to check if ANY rank needs to (re)init the communicator
        need_init = 1 if self.comm is None else 0
        need_init_tensor = torch.tensor([need_init], dtype=torch.int32, device=torch_device)
        dist.all_reduce(need_init_tensor, op=dist.ReduceOp.MAX)
        any_rank_needs_init = need_init_tensor.item() > 0

        if not any_rank_needs_init:
            return self.comm

        # All ranks must participate in init - destroy any existing comm first
        if self.comm is not None:
            logging.info(f"Rank {rank}: Destroying existing comm for coordinated reinit")
            try:
                self.comm.destroy()
            except Exception:
                pass
            self.comm = None
            if hasattr(self, '_nccl_group') and self._nccl_group is not None:
                del self._nccl_group
                self._nccl_group = None

        device = torch.device("cuda", local_rank)

        if comm_master_addr is None:
            logging.warning(f"Rank {rank}: COMM_MASTER_ADDR not set, skipping PyNccl init")
        elif StatelessProcessGroup is not None and PyNcclCommunicator is not None:
            # Rank 0 finds an available port, then broadcasts to all ranks
            selected_port = self._nccl_port
            if rank == 0:
                try:
                    selected_port = self.find_available_pynccl_port(
                        host=comm_master_addr,
                        start_port=self._nccl_port,
                    )
                    logging.debug(f"Rank 0: Found available port {selected_port} for PyNccl")
                except RuntimeError as e:
                    logging.error(f"Rank 0: Failed to find available port: {e}")
                    selected_port = -1

            # Broadcast the chosen port from rank 0 to all ranks
            port_tensor = torch.tensor([selected_port], dtype=torch.int32, device=torch_device)
            dist.broadcast(port_tensor, src=0)
            self._nccl_port = port_tensor.item()
            if self._nccl_port < 0:
                raise RuntimeError(
                    "No available port remains in this runtime's PyNccl range"
                )

            # CRITICAL: Barrier before TCPStore creation to ensure rank 0 (the server)
            # is ready before other ranks try to connect. Different ranks may reach
            # this point at very different times due to tokenization workload.
            logging.debug(f"Rank {rank}: Waiting for all ranks before PyNccl init...")
            dist.barrier()

            try:
                logging.debug(f"Rank {rank}: Creating PyNccl communicator on port {self._nccl_port}")

                # Store group separately so we can properly destroy it on reinit
                self._nccl_group = StatelessProcessGroup.create(
                    host=comm_master_addr,
                    port=self._nccl_port,
                    rank=rank,
                    world_size=world_size,
                    data_expiration_seconds=36000,  # 10 hours
                )
                self.comm = PyNcclCommunicator(
                    group=self._nccl_group,
                    device=device
                )
                # Only rank 0 logs at INFO level to reduce verbosity
                if rank == 0:
                    logging.info(f"PyNccl communicator initialized on port {self._nccl_port}")
                else:
                    logging.debug(f"Rank {rank}: PyNccl communicator initialized on port {self._nccl_port}")
            except Exception as e:
                logging.error(f"Rank {rank}: PyNccl communicator initialization failed - {e}")
                raise RuntimeError(f"Rank {rank}: PyNccl communicator initialization failed - {e}") from e

        return self.comm

    def find_available_pynccl_port(self, *, host: str, start_port: int) -> int:
        end_port = self._pynccl_port_base + self._pynccl_port_span
        start_port = max(start_port, self._pynccl_port_base)
        remaining = end_port - start_port
        if remaining <= 0:
            raise RuntimeError(
                "PyNccl port range exhausted: "
                f"[{self._pynccl_port_base}, {end_port})"
            )
        return _find_available_port(host, start_port, remaining)

    def check_and_reinit_pynccl(
        self,
        *,
        rank: int,
        world_size: int,
        local_rank: int,
        torch_device: Any,
    ) -> bool:
        """
        Check if PyNccl communicator is healthy. If not, attempt to reinitialize.
        Returns True if communicator is healthy (or was successfully reinitialized).
        """
        if self.comm is None:
            # Will be lazily initialized in generate()
            return True

        # Skip health check if communicator is not available (e.g., single GPU)
        if not self.comm.available:
            logging.debug(f"Rank {rank}: PyNccl communicator not available, skipping health check")
            return True

        try:
            # Quick health check using PyNccl all_reduce
            # CRITICAL: Must enable the communicator first - it's disabled by default after init
            health_tensor = torch.ones(1, device=torch_device, dtype=torch.float32)
            with self.comm.change_state(enable=True):
                self.comm.all_reduce(health_tensor, op=dist.ReduceOp.SUM, stream=torch.cuda.current_stream())
            torch.cuda.synchronize(torch_device)

            expected = float(world_size)
            if abs(health_tensor.item() - expected) > 1e-6:
                raise RuntimeError(f"PyNccl health check mismatch: got {health_tensor.item()}, expected {expected}")

            logging.debug(f"Rank {rank}: PyNccl health check passed")
            return True

        except Exception as e:
            logging.warning(f"Rank {rank}: PyNccl health check failed: {e}")
            logging.info(f"Rank {rank}: Attempting to reinitialize PyNccl communicator...")

            # Destroy old communicator
            try:
                if self.comm is not None:
                    self.comm.destroy()
                    self.comm = None
                    logging.info(f"Rank {rank}: NCCL communicator destroyed successfully")
            except Exception as destroy_e:
                logging.warning(f"Rank {rank}: Error destroying PyNccl communicator: {destroy_e}")
                self.comm = None

            # Destroy old group (releases TCPStore and port)
            try:
                if self._nccl_group is not None:
                    # The group's store should be garbage collected when group is deleted
                    del self._nccl_group
                    self._nccl_group = None
                    # Force garbage collection to release TCPStore socket
                    gc.collect()
                    logging.info(f"Rank {rank}: NCCL group destroyed successfully")
            except Exception as group_e:
                logging.warning(f"Rank {rank}: Error destroying NCCL group: {group_e}")
                self._nccl_group = None

            # Synchronize all ranks before any tries to recreate (uses torch.distributed)
            # This ensures all ranks have released their connections before rank 0
            # tries to create a new TCPStore server
            try:
                if dist.is_initialized():
                    dist.barrier()
                    logging.debug(f"Rank {rank}: Barrier after NCCL cleanup passed")
            except Exception as barrier_e:
                logging.warning(f"Rank {rank}: Barrier after NCCL cleanup failed: {barrier_e}")

            # Find next available port for reinitialization
            # Rank 0 finds the port, then broadcasts to all ranks
            comm_master_addr = os.getenv("COMM_MASTER_ADDR", "127.0.0.1")
            selected_port = self._nccl_port
            if rank == 0:
                try:
                    selected_port = self.find_available_pynccl_port(
                        host=comm_master_addr,
                        start_port=self._nccl_port + 1,
                    )
                    logging.debug(f"Rank 0: Found available port {selected_port} for PyNccl reinit")
                except RuntimeError as e:
                    logging.error(f"Rank 0: Failed to find available port: {e}")
                    selected_port = -1
            # Broadcast port to all ranks
            port_tensor = torch.tensor([selected_port], dtype=torch.int32, device=torch_device)
            dist.broadcast(port_tensor, src=0)
            self._nccl_port = port_tensor.item()
            if self._nccl_port < 0:
                return False
            logging.debug(f"Rank {rank}: Next PyNccl port will be {self._nccl_port}")

            # Delay to allow OS to fully release resources
            # Rank 0 needs extra time since it's the TCPStore server
            if rank == 0:
                time.sleep(1.0)
            else:
                time.sleep(0.5)

            # Will be reinitialized lazily in generate()
            return True

    def init_nvshmem(self, *, rank: int):
        """Initialize NVSHMEM only once per batch, not per decode iteration."""
        if BATCHGEN_ENABLE_ALL_TO_ALL != "1" or nvshmem_init is None:
            if rank == 0:
                logging.debug("Skipping NVSHMEM initialization; BATCHGEN_ENABLE_ALL_TO_ALL is disabled")
            return
    
        # Check if already initialized this run
        if getattr(self, '_nvshmem_initialized_this_run', False):
            logging.debug(f"Rank {rank}: NVSHMEM already initialized this run, skipping")
            return
        
        import nvshmem.core as nvshmem
        from cuda.core.experimental import Device
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        local_rank = rank % torch.cuda.device_count()
        torch.cuda.set_device(local_rank)

        dev = Device(local_rank)
        dev.set_current()
        dist.barrier()
        nvshmem_init(
            global_rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            device=dev
        )
        self._nvshmem_initialized_this_run = True
        print(f"Rank {rank}: NVSHMEM initialized and Symmetric Heap allocated.")

    # ---- SyncCoordinator facade --------------------------------------------

    def _make_sync_coordinator(self) -> SyncCoordinator:
        if self._sync_coordinator is None:
            self._sync_coordinator = SyncCoordinator(backend=TorchDistCollectiveBackend())
        return self._sync_coordinator

    def _make_sync_context(self, context: SyncContext) -> SyncContext:
        return SyncContext(
            rank=context.rank,
            uuid_to_local=context.uuid_to_local,
            global_batch=context.global_batch,
            torch_device=context.torch_device,
        )

    def _sync_completion_status_tensor(
        self, context: SyncContext, *,
        decode_uuids: List[str],
    ) -> Tuple[Set[str], List[str]]:
        return self._make_sync_coordinator().sync_completion_status_tensor(
            self._make_sync_context(context), decode_uuids
        )

    def _sync_decode_uuids_tensor(
        self, context: SyncContext, *,
        decode_uuids: List[str],
    ) -> List[str]:
        return self._make_sync_coordinator().sync_decode_uuids_tensor(
            self._make_sync_context(context), decode_uuids
        )

    # ---- Rank agreement on per-step MoE token counts -----------------------

    def sync_decode_moe_rank_counts(
        self,
        ctx: DecodePhaseContext,
        batch: List[int],
        *,
        reason: str,
        decode_state: DecodeRuntimeState,
        deadline_check=None,
        shutdown_probe=None,
    ) -> int:
        """Synchronize per-rank decode row counts for 3D MoE padding masks."""
        probe = make_wait_probe(
            "boundary MoE rank counts", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        local_count = int(len(batch))
        if decode_state.decode_local_count_tensor is None:
            with torch.inference_mode(False):
                decode_state.update_batch_sizing(
                    local_count_tensor=torch.empty((1,), dtype=torch.int64, device=ctx.facts.device)
                )
        if (
            not isinstance(decode_state.decode_all_rank_counts, torch.Tensor)
            or decode_state.decode_all_rank_counts.shape[0] != ctx.facts.world_size
        ):
            with torch.inference_mode(False):
                decode_state.update_batch_sizing(
                    all_rank_counts=torch.empty(
                        (ctx.facts.world_size,), dtype=torch.int64, device=ctx.facts.device
                    )
                )
        local_count_tensor = decode_state.decode_local_count_tensor
        all_rank_counts = decode_state.decode_all_rank_counts
        all_rank_counts_cpu = None
        _G = int(
            getattr(ctx.parallel_manager, "attn_tp_size", None)
            or getattr(ctx.facts, "attn_tp_size", 1)
        )
        if (
            ctx.facts.world_size > 1
            and callable(getattr(dist, "new_group", None))
            and callable(getattr(dist, "is_initialized", None))
            and dist.is_initialized()
        ):
            _use_pinned = (
                torch.cuda.is_available()
                and str(ctx.facts.device).startswith("cuda")
            )
            if (
                self._decode_all_rank_counts_cpu is None
                or self._decode_all_rank_counts_cpu.shape[0] != ctx.facts.world_size
                or bool(self._decode_all_rank_counts_cpu.is_pinned()) != bool(_use_pinned)
            ):
                with torch.inference_mode(False):
                    self._decode_all_rank_counts_cpu = torch.empty(
                        (ctx.facts.world_size,),
                        dtype=torch.int64,
                        pin_memory=_use_pinned,
                    )
            all_rank_counts_cpu = self._decode_all_rank_counts_cpu
            if _G == ctx.facts.world_size:
                if probe is not None and probe():
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary MoE rank counts")
                with torch.inference_mode(False):
                    all_rank_counts_cpu.fill_(local_count)
                max_batch_size = local_count
            else:
                if self._rank is None or self._world_size is None:
                    self.bind_runtime(
                        rank=ctx.facts.rank, world_size=ctx.facts.world_size
                    )
                gloo_group = self.get_or_create_gloo_group()
                if self._decode_local_count_cpu is None:
                    with torch.inference_mode(False):
                        self._decode_local_count_cpu = torch.empty(
                            (1,), dtype=torch.int64
                        )
                local_cpu = self._decode_local_count_cpu
                with torch.inference_mode(False):
                    local_cpu[0] = local_count
                if probe is None:
                    dist.all_gather_into_tensor(
                        all_rank_counts_cpu, local_cpu, group=gloo_group
                    )
                elif not bounded_all_gather(
                    list(all_rank_counts_cpu.split(1)),
                    local_cpu,
                    probe=probe,
                    group=gloo_group,
                ):
                    raise BoundedCollectiveShutdown("cohort shutdown during boundary MoE rank counts")
                max_batch_size = int(all_rank_counts_cpu.max().item())
            target_device = torch.device(ctx.facts.device)
            if (
                self._decode_all_rank_counts_gpu is None
                or self._decode_all_rank_counts_gpu.shape[0] != ctx.facts.world_size
                or self._decode_all_rank_counts_gpu.device != target_device
            ):
                with torch.inference_mode(False):
                    self._decode_all_rank_counts_gpu = torch.empty(
                        (ctx.facts.world_size,),
                        dtype=torch.int64,
                        device=ctx.facts.device,
                    )
            with torch.inference_mode(False):
                self._decode_all_rank_counts_gpu.copy_(
                    all_rank_counts_cpu, non_blocking=_use_pinned
                )
            self._decode_all_rank_counts_gpu._host_counts = tuple(
                [int(c) for c in all_rank_counts_cpu.tolist()]
            )
            all_rank_counts = self._decode_all_rank_counts_gpu
            decode_state.update_batch_sizing(all_rank_counts=all_rank_counts)
        else:
            if probe is not None and str(ctx.facts.device).startswith("cuda"):
                if not drain_cuda_stream_bounded(ctx.facts.device, probe=probe):
                    raise BoundedCollectiveShutdown("cohort shutdown before boundary MoE rank counts")
            local_count_tensor.fill_(local_count)
            if probe is None:
                dist.all_gather_into_tensor(all_rank_counts, local_count_tensor)
            elif not bounded_all_gather(
                list(all_rank_counts.split(1)), local_count_tensor, probe=probe,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary MoE rank counts")
            max_batch_size = int(all_rank_counts.max().item())
        # The max this sync replaces: its unit is the one the phase ran at
        # until now, so a changed unit is reported once, here, not per step.
        previous_max_batch_size = int(
            decode_state.current_decode_max_rank_batch_size or 0
        )

        decode_state.record_rank_counts(
            local_count=local_count,
            max_batch_size=max_batch_size,
            all_rank_counts=all_rank_counts,
        )

        if max_batch_size > 0 and ctx.parallel_manager is not None:
            # M2b: under DP-(world/G) x TP-G decode the 32-way max above is the
            # per-GROUP batch B_grp (the G ranks of a group hold identical
            # sequences). Decode scatters those rows across the group's G ranks
            # before the DP-32 resident MoE, so the padded all_gather/all_reduce
            # layout is sized by the POST-scatter share ceil(B_grp/G), not B_grp.
            # G==1 -> ceil(max/1)==max, byte-identical to the pure-DP path.
            from batchgen.distributed.decode_dp_group import (
                decode_group_rows,
                decode_groups_log_due,
                format_decode_groups_line,
                moe_ntp_from_group_max,
            )
            _G = getattr(ctx.parallel_manager, "attn_tp_size", 1)
            moe_ntp = moe_ntp_from_group_max(max_batch_size, _G)
            if hasattr(ctx.parallel_manager, 'set_num_tokens_per_rank'):
                ctx.parallel_manager.set_num_tokens_per_rank(moe_ntp)
            if (
                hasattr(ctx.parallel_manager, "set_rank_token_counts_host")
                and all_rank_counts_cpu is not None
            ):
                ctx.parallel_manager.set_rank_token_counts_host(all_rank_counts_cpu)
            elif hasattr(ctx.parallel_manager, 'set_rank_token_counts'):
                ctx.parallel_manager.set_rank_token_counts(all_rank_counts)
            # Per-group rows behind this unit, stated by rank 0 at decode-phase
            # entry and when an in-phase sync changes the unit. The count
            # vector is read back only when the line is due.
            if _G > 1 and ctx.facts.rank == 0 and decode_groups_log_due(
                reason, moe_ntp, moe_ntp_from_group_max(previous_max_batch_size, _G)
            ):
                _counts_list = (
                    all_rank_counts_cpu.tolist()
                    if all_rank_counts_cpu is not None
                    else all_rank_counts.tolist()
                )
                logging.info(format_decode_groups_line(
                    reason,
                    decode_group_rows(_counts_list, _G),
                    _G,
                    moe_ntp,
                ))

        if BATCHGEN_MULTI_BATCH_DIAG:
            try:
                counts_list = (
                    all_rank_counts_cpu.tolist()
                    if all_rank_counts_cpu is not None
                    else all_rank_counts.detach().cpu().tolist()
                )
            except RuntimeError:
                counts_list = ["<unavailable>"]
            logging.info(
                f"[DECODE_MOE_COUNTS] Rank {ctx.facts.rank}: reason={reason} "
                f"local={local_count} max={max_batch_size} counts={counts_list}"
            )
        return max_batch_size

    def sync_prefill_moe_rank_counts(
        self,
        *,
        rank: int,
        world_size: int,
        torch_device: Any,
        parallel_manager: Any,
        local_token_count: int,
        reason: str,
        decode_attn_tp_size: int,
    ) -> int:
        """Size resident-EP prefill collectives after TP-group row scattering."""
        local = torch.tensor(
            [int(local_token_count)],
            dtype=torch.int64,
            device=torch_device,
        )
        counts = torch.empty(
            (world_size,), dtype=torch.int64, device=torch_device
        )
        dist.all_gather_into_tensor(counts, local)
        G = decode_attn_tp_size
        counts_list = [int(value) for value in counts.cpu().tolist()]
        for start in range(0, world_size, G):
            group = counts_list[start:start + G]
            if len(set(group)) != 1:
                raise RuntimeError(
                    "resident-EP prefill requires identical token rows within "
                    f"each TP group; ranks {start}:{start + G} reported {group}"
                )
        max_group_tokens = max(counts_list)
        from batchgen.distributed.decode_dp_group import moe_ntp_from_group_max
        moe_ntp = moe_ntp_from_group_max(max_group_tokens, G)
        parallel_manager.set_num_tokens_per_rank(moe_ntp)
        if rank == 0:
            logging.info(
                "[PREFILL_MOE] reason=%s group_token_counts=%s "
                "post_scatter_ntp=%s",
                reason,
                [counts_list[start] for start in range(0, world_size, G)],
                moe_ntp,
            )
        return moe_ntp


def sync_sequence_metadata(
    decode_uuids, pool, uuid_to_local, trajectories, rank, world_size, *,
    decode_group_size: int | Callable[[], int],
    sync_trajectory_metadata, owns_host_kv, collective, owner_reports,
    deadline_check=None, shutdown_probe=None, device=None,
):
    """Exchange sequence metadata and reconcile host counters from their owning rank."""
    from batchgen.sequence.lifespan import SeqEvent

    if not decode_uuids:
        return

    # Step 1: Each rank reports state for sequences it owns
    # CRITICAL FIX: Also compute and send prompt_length so receivers can validate ctx_len
    local_state = {}
    for uuid in decode_uuids:
        if uuid in uuid_to_local:
            seq = pool.get_sequence(uuid)
            # CRITICAL: Ensure current_context_length is consistent before sending
            # The invariant is: current_context_length = prompt_length + decoded_length
            expected_ctx = seq.original_prompt_length + seq.decoded_length
            if seq.current_context_length != expected_ctx:
                logging.warning(
                    f"Rank {rank}: Correcting ctx_len for {uuid[:8]} before sync: "
                    f"{seq.current_context_length} → {expected_ctx}"
                )
                seq.log_event(SeqEvent.CTX_REPAIR, rank,
                    f"old={seq.current_context_length}, new={expected_ctx}")
                seq.repair_context_identity()
            seq.validate_metadata(f"rank {rank} _sync_sequence_metadata/send")

            metadata = (
                trajectories.metadata(trajectories.slot_for(uuid))
                if trajectories.has_sequence(uuid) else None
            )
            local_state[uuid] = {
                'decoded_length': seq.decoded_length,
                'current_context_length': seq.current_context_length,
                'gpu_pages_allocated': seq.gpu_pages_allocated,
                'eos_reached': seq.eos_reached,
                'rep_detected': getattr(seq, '_rep_detected', False),
                'prompt_length': seq.prompt_length,  # Include for validation
                'reentry_decoded_baseline': seq.reentry_decoded_baseline,
                'max_decode_length': seq.max_decode_length,
                'original_max_decode_length': seq.original_max_decode_length,
                'host_pages_allocated': seq.host_pages_allocated,
                'host_owned_pages': seq.host_owned_pages,
                # KDA state record pages in the combined host budget
                # (表 B); a Host chain counter like host_owned_pages,
                # with the same single writer (the host-KV owner).
                'kda_record_pages': seq.kda_record_pages,
                'host_token_capacity': seq.host_token_capacity,
                # G>1: names the serve group, whose leader's Host counters
                # are the canonical ones (host_kv_owner_reports).
                'decode_dp_group': seq.decode_dp_group,
                # QueryBook metadata is process-local even though its token
                # pages are node-shared.  Publish the owner's lengths so
                # non-owning ranks can repair their mirror before re-entry.
                'trajectory_token_length': (
                    metadata.token_length if metadata is not None else None
                ),
                'trajectory_decoded_length': (
                    metadata.decoded_length if metadata is not None else None
                ),
                # total_decoded_before_eviction: needed so non-owning ranks
                # sort eviction candidates consistently in _prepare_prefill_batch.
                'total_decoded_before_eviction': seq.total_decoded_before_eviction,
            }

    # Step 2: All-gather state from all ranks
    all_states = [None] * world_size
    probe = make_wait_probe("sequence metadata", deadline_check=deadline_check, shutdown_probe=shutdown_probe)
    if probe is None:
        collective.all_gather_object(all_states, local_state)
    else:
        from batchgen.worker.bounded_collective import bounded_all_gather_object
        completed, all_states = bounded_all_gather_object(local_state, world_size=world_size, device=device, probe=probe)
        if not completed:
            raise BoundedCollectiveShutdown("cohort shutdown during sequence metadata exchange")

    # Host chain counters have ONE writer per sequence, its host-KV owner.
    # At G>1 every rank of the serve group holds and reports the row, but
    # only the leader deducts attached and retained prefix pages from
    # host_owned_pages, so every other rank -- followers included -- takes
    # the counters from the leader's report, never from whichever group
    # rank merged last. At G==1 the single reporter is the owner.
    # Decode rounds supply a deferred lookup, while the worker has the layout.
    group_size = decode_group_size() if callable(decode_group_size) else decode_group_size
    host_kv_reports = owner_reports(all_states, group_size=group_size)

    # Step 3: Merge and update local SequenceEntry objects
    for rank_state in all_states:
        if rank_state:
            for uuid, state in rank_state.items():
                if uuid not in uuid_to_local:
                    # This sequence belongs to another rank - update our local copy
                    seq = pool.get_sequence(uuid)
                    if seq is not None:
                        seq.mirror_decode_state(
                            state['decoded_length'],
                            state['current_context_length'],
                            state['gpu_pages_allocated'],
                        )
                        seq.eos_reached = state['eos_reached']
                        if state.get('rep_detected', False):
                            seq._rep_detected = True
                        # Sync prompt_length too. For EVICTED sequences the
                        # owner rewrites prompt_length at eviction time to
                        # the reconstructed re-entry length; non-owners must
                        # pick that up or prefill selection under-counts.
                        if 'prompt_length' in state:
                            seq.mirror_prompt_length(state['prompt_length'])
                        if 'reentry_decoded_baseline' in state:
                            seq.reentry_decoded_baseline = state['reentry_decoded_baseline']
                        if 'max_decode_length' in state:
                            seq.max_decode_length = state['max_decode_length']
                        if 'original_max_decode_length' in state:
                            seq.original_max_decode_length = state['original_max_decode_length']
                        # Sync host KV fields for consistent migration planning
                        host_state = host_kv_reports[uuid]
                        seq.mirror_host_counters(
                            host_state['host_pages_allocated'],
                            host_state['host_owned_pages'],
                            host_state['host_token_capacity'],
                        )
                        seq.kda_record_pages = host_state['kda_record_pages']
                        # Eviction-related fields
                        if 'total_decoded_before_eviction' in state:
                            seq.total_decoded_before_eviction = state['total_decoded_before_eviction']

                        # VALIDATION: Ensure received ctx_len is consistent
                        expected_ctx = seq.original_prompt_length + seq.decoded_length
                        if seq.current_context_length != expected_ctx:
                            logging.error(
                                f"Rank {rank}: [SYNC-VALIDATE] Received inconsistent ctx_len for {uuid[:8]}: "
                                f"received={seq.current_context_length}, expected={expected_ctx} "
                                f"(prompt={seq.prompt_length}, decoded={seq.decoded_length})"
                            )
                            seq.log_event(SeqEvent.CTX_REPAIR, rank,
                                f"sync_recv old={seq.current_context_length}, new={expected_ctx}")
                            seq.repair_context_identity()
                        seq.validate_metadata(
                            f"rank {rank} _sync_sequence_metadata/recv",
                            require_owner_tensors=False,
                        )
                # Keep the local QueryBook mirror aligned with the owner even
                # when this rank also holds a replicated decode entry.
                seq = pool.get_sequence(uuid)
                if seq is not None:
                    sync_trajectory_metadata(seq, state)

    # A G>1 follower holds the row locally, so the merge above skipped it;
    # it still never writes the Host chain, so it adopts the leader's
    # counters here. This is what carries the leader's prefix attach and
    # commit-retain deductions to the followers before the decode boundary
    # requires the group to agree. A no-op on the owner and at G==1.
    for uuid, host_state in host_kv_reports.items():
        if uuid not in uuid_to_local:
            continue
        seq = pool.get_sequence(uuid)
        if seq is None or owns_host_kv(seq):
            continue
        seq.mirror_host_counters(
            host_state['host_pages_allocated'],
            host_state['host_owned_pages'],
            host_state['host_token_capacity'],
        )
        seq.kda_record_pages = host_state['kda_record_pages']
        seq.validate_metadata(
            f"rank {rank} _sync_sequence_metadata/host_kv_owner"
        )
