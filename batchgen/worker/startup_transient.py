"""Startup decode transient: device memory a decode step costs above steady state.

Responsibility: Measure temporary decode memory use and combine startup samples across ranks.
Owns: The startup probe's deployment result.
Depends on: CUDA memory statistics, measured workloads and distributed collectives.
Out of scope: Sizing or allocating the KV pool.

The GPU KV pool is sized from what is free once the decode model is resident;
the memory fraction's slack is what currently absorbs everything a decode
step or a graph capture allocates later. This module measures that transient
at the startup decode configure -- after ``configure_decoding`` at the
per-rank cap and after the pool is sized, before the worker reports ready --
so it can be published and, later, reserved by name.

Report-only: the measured value is logged and published with the deployment
capacity; nothing reads it for sizing.

Two quantities per execution flavor, both exact byte counts:

``allocator``
    Peak bytes the caching allocator handed out during the step, above what
    was allocated when it started (``max_memory_allocated`` after a peak
    reset, minus ``memory_allocated`` before).
``external``
    Growth of device memory the allocator does not own: the driver's used
    bytes minus the allocator's reserved bytes, after the step against before
    (communicator buffers, library workspaces, lazily loaded modules). The
    driver counter is instantaneous, so this is what the step leaves held,
    not an intra-step peak. Graph pools are allocator memory and land in
    ``reserved``, not here.

Flavors: ``eager`` runs a cap-sized synthetic decode step the model layer
provides (``startup_decode_probe_step(padding_bsz)`` on the parallel strategy
manager) twice, so the two runs can be checked against each other.
``capture`` wraps the decode graph capture the lifecycle already performs at
startup; a capture runs once per process, so it is measured once.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Measure startup decode memory overhead and publish the deployment result before the phase switch.',
    "state_lifetime": 'process',
    "owned_mutable_state": ("StartupProbe.deployment", "_probe_gloo_group"),
    "allowed_collaborators": ("batchgen.eventlog.process",),
    "reads": (
        "after.peak_allocated",
        "before.allocated",
        "cuda.max_memory_allocated",
        "cuda.mem_get_info",
        "cuda.memory_allocated",
        "cuda.memory_reserved",
        "cuda.reset_peak_memory_stats",
        "cuda.synchronize",
        "dist.all_gather_object",
        "dist.is_initialized",
        "exc.__traceback__",
        "exc.__traceback__.tb_frame",
        "exc.__traceback__.tb_frame.f_code.co_filename",
        "exc.__traceback__.tb_frame.f_code.co_name",
        "exc.__traceback__.tb_lineno",
        "exc.__traceback__.tb_next",
        "torch.cuda",
        "transients[].allocator_gib",
        "transients[].deterministic",
        "transients[].external_gib",
        "transients[].flavor",
        "transients[].retained_gib",
        "transients[].unavailable",
    ),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "Reset peak memory stats before each probe step and synchronize before reading after-step counters; publish deployment summary before switching phase.",
    ),
}

import dataclasses
import logging
from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Sequence

import torch.distributed as dist

from batchgen.eventlog import process as eventlog_process

logger = logging.getLogger(__name__)

GIB = 1024 ** 3

# The caching allocator rounds every large request up to a 2 MiB multiple, so
# two runs of one deterministic step may land at most one such block apart.
ALLOCATOR_BLOCK_BYTES = 2 * 1024 * 1024

FLAVOR_EAGER = "eager"
FLAVOR_CAPTURE = "capture"
FLAVORS = (FLAVOR_EAGER, FLAVOR_CAPTURE)

# Where the probe ran. Both are the startup decode configure; they differ only
# in which lifecycle reached it.
SEAM_PERSISTENT_BUILD = "startup-persistent-phase-build"
SEAM_DEPLOYMENT_PREPARE = "startup-deployment-prepare"


_probe_gloo_group = None


def prepare_probe_consensus_group(*, world_size: int, group: Any = None) -> Any:
    """Create or return the CPU/Gloo group before local probe CUDA allocations."""
    global _probe_gloo_group
    if world_size <= 1 or not dist.is_initialized():
        return None
    if group is None:
        world = dist.group.WORLD
        if dist.get_backend(world) == "gloo":
            group = world
        else:
            if _probe_gloo_group is None or _probe_gloo_group[0] is not world:
                _probe_gloo_group = (world, dist.new_group(backend="gloo"))
            group = _probe_gloo_group[1]
    if dist.get_backend(group) != "gloo":
        raise RuntimeError("startup probe preparation consensus requires a CPU/Gloo group")
    return group


def probe_prepare_consensus(
    local_error: Optional[str], *, world_size: int, group: Any = None,
) -> Optional[str]:
    """Agree on local preparation failures before any rank enters the model."""
    if world_size <= 1 or not dist.is_initialized():
        return local_error
    group = prepare_probe_consensus_group(world_size=world_size, group=group)
    gathered = [None] * world_size
    dist.all_gather_object(gathered, local_error, group=group)
    failures = [f"rank {rank}: {error}" for rank, error in enumerate(gathered) if error is not None]
    return "; ".join(failures) if failures else None


@dataclass(frozen=True)
class MemorySample:
    """Device memory counters at one instant, in bytes."""

    allocated: int
    peak_allocated: int
    reserved: int
    driver_used: int

    @property
    def external(self) -> int:
        """Driver-used bytes the caching allocator does not hold."""
        return self.driver_used - self.reserved


@dataclass(frozen=True)
class StartupTransient:
    """One flavor's measured transient on one rank, or why it is absent.

    ``deterministic`` is None when the flavor ran once (no second run to
    compare), and the two GiB fields are None exactly when ``unavailable``
    names a reason. GiB values are bytes / 2**30, exact in a float.
    """

    flavor: str
    seam: str
    padding_bsz: int
    allocator_gib: Optional[float] = None
    external_gib: Optional[float] = None
    retained_gib: Optional[float] = None
    deterministic: Optional[bool] = None
    unavailable: Optional[str] = None

    def __post_init__(self) -> None:
        if self.flavor not in FLAVORS:
            raise ValueError(f"unknown startup transient flavor {self.flavor!r}")
        measured = self.allocator_gib is not None and self.external_gib is not None
        if measured == (self.unavailable is not None):
            raise ValueError(
                "a startup transient is either measured (allocator_gib and "
                "external_gib) or unavailable with a reason, not both or neither"
            )

    @classmethod
    def missing(
        cls, flavor: str, seam: str, padding_bsz: int, reason: str
    ) -> "StartupTransient":
        return cls(flavor=flavor, seam=seam, padding_bsz=padding_bsz, unavailable=reason)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def sample_device(cuda: Any, device: int) -> MemorySample:
    """Read the allocator and driver counters of ``device`` (no synchronize)."""
    free, total = cuda.mem_get_info(device)
    return MemorySample(
        allocated=int(cuda.memory_allocated(device)),
        peak_allocated=int(cuda.max_memory_allocated(device)),
        reserved=int(cuda.memory_reserved(device)),
        driver_used=int(total) - int(free),
    )


def _run_measured(cuda: Any, device: int, step: Callable[[], None]):
    """Run ``step`` once between synchronized samples; peak reset first."""
    cuda.synchronize(device)
    cuda.reset_peak_memory_stats(device)
    before = sample_device(cuda, device)
    step()
    cuda.synchronize(device)
    after = sample_device(cuda, device)
    return before, after


def allocator_transient_bytes(before: MemorySample, after: MemorySample) -> int:
    """Allocator peak during a run above what was allocated at its start."""
    return after.peak_allocated - before.allocated


def transient_runs_agree(
    first_bytes: int, second_bytes: int, block_bytes: int = ALLOCATOR_BLOCK_BYTES
) -> bool:
    """Determinism gate: two runs' allocator peaks within one allocator block.

    Only the allocator peak is compared. The external term of the first run
    includes one-time lazy creation (communicator buffers, workspaces) that
    the second run finds already present, so it differs between the runs by
    construction.
    """
    return abs(int(first_bytes) - int(second_bytes)) <= int(block_bytes)


def measure_eager(
    step: Callable[[], None], *, cuda: Any, device: int, seam: str, padding_bsz: int
) -> StartupTransient:
    """Warm the step once, then run it twice and gate the two allocator peaks.

    The first-ever execution creates one-time state the later runs find
    already present (library workspaces, communicator buffers), so it is run
    unmeasured and what it leaves allocated is published as ``retained``: a
    permanent occupancy the budget must also cover, distinct from the
    per-step transient. The two measured runs are steady state, so their
    peaks must agree; published allocator value: the larger of the two.
    External value: non-allocator growth across the warm run and both
    measured runs together.

    A mismatch is logged at ERROR and the
    struct records ``deterministic=False``; it does not fail startup, because
    nothing sizes from this value yet. Once the reservation feeds the pool
    budget, a mismatch must fail startup.
    """
    warm_before, warm_after = _run_measured(cuda, device, step)
    retained = warm_after.allocated - warm_before.allocated
    first_before, first_after = _run_measured(cuda, device, step)
    second_before, second_after = _run_measured(cuda, device, step)
    first = allocator_transient_bytes(first_before, first_after)
    second = allocator_transient_bytes(second_before, second_after)
    agree = transient_runs_agree(first, second)
    if not agree:
        eventlog_process.emit_or_defer_startup_log(lambda: logger.error(
            "[STARTUP_TRANSIENT] eager probe is not deterministic at seam=%s "
            "padding_bsz=%d: allocator peaks %d B and %d B differ by more than "
            "one allocator block (%d B); report-only, startup continues",
            seam, padding_bsz, first, second, ALLOCATOR_BLOCK_BYTES,
        ))
    return StartupTransient(
        flavor=FLAVOR_EAGER,
        seam=seam,
        padding_bsz=padding_bsz,
        allocator_gib=max(first, second) / GIB,
        external_gib=(second_after.external - warm_before.external) / GIB,
        retained_gib=retained / GIB,
        deterministic=agree,
    )


def measure_capture(
    capture: Callable[[], None], *, cuda: Any, device: int, seam: str, padding_bsz: int
) -> StartupTransient:
    """Measure the lifecycle's startup graph capture; it runs exactly once."""
    before, after = _run_measured(cuda, device, capture)
    return StartupTransient(
        flavor=FLAVOR_CAPTURE,
        seam=seam,
        padding_bsz=padding_bsz,
        allocator_gib=allocator_transient_bytes(before, after) / GIB,
        external_gib=(after.external - before.external) / GIB,
    )


def reduce_across_ranks(
    per_rank: Sequence[Sequence[StartupTransient]],
) -> List[StartupTransient]:
    """Deployment value per flavor: the maximum over ranks.

    The tightest rank governs, as for the pool budget. A flavor absent on any
    rank is absent for the deployment (its maximum is unknown), with that
    rank's reason. Ranks must agree on the flavor order, seam and padding;
    a disagreement means they probed different configurations.
    """
    if not per_rank:
        raise ValueError("startup transient reduction needs at least one rank")
    reference = per_rank[0]
    reduced: List[StartupTransient] = []
    for index, head in enumerate(reference):
        column = []
        for rank, transients in enumerate(per_rank):
            if len(transients) != len(reference):
                raise ValueError(
                    f"rank {rank} reported {len(transients)} startup transient "
                    f"flavors, rank 0 reported {len(reference)}"
                )
            item = transients[index]
            if (item.flavor, item.seam, item.padding_bsz) != (
                head.flavor, head.seam, head.padding_bsz
            ):
                raise ValueError(
                    f"rank {rank} probed {item.flavor}/{item.seam}/"
                    f"padding_bsz={item.padding_bsz}, rank 0 probed "
                    f"{head.flavor}/{head.seam}/padding_bsz={head.padding_bsz}"
                )
            column.append((rank, item))
        absent = [(rank, item) for rank, item in column if item.unavailable is not None]
        if absent:
            rank, item = absent[0]
            reason = item.unavailable if rank == 0 else f"rank {rank}: {item.unavailable}"
            reduced.append(StartupTransient.missing(
                head.flavor, head.seam, head.padding_bsz, reason
            ))
            continue
        gates = [item.deterministic for _, item in column if item.deterministic is not None]
        reduced.append(StartupTransient(
            flavor=head.flavor,
            seam=head.seam,
            padding_bsz=head.padding_bsz,
            allocator_gib=max(item.allocator_gib for _, item in column),
            external_gib=max(item.external_gib for _, item in column),
            retained_gib=(
                max(values) if (values := [
                    item.retained_gib for _, item in column
                    if item.retained_gib is not None
                ]) else None
            ),
            deterministic=all(gates) if gates else None,
        ))
    return reduced


def format_ledger_line(scope: str, transients: Sequence[StartupTransient]) -> str:
    """One memory-ledger line for a rank (``rank=N``) or the deployment."""
    parts = []
    for item in transients:
        if item.unavailable is not None:
            parts.append(f"{item.flavor}=unavailable({item.unavailable})")
        else:
            retained = (
                f"retained_gib:{item.retained_gib:.6f},"
                if item.retained_gib is not None else ""
            )
            parts.append(
                f"{item.flavor}=allocator_gib:{item.allocator_gib:.6f},"
                f"external_gib:{item.external_gib:.6f},"
                f"{retained}"
                f"deterministic:{item.deterministic}"
            )
    head = transients[0] if transients else None
    seam = head.seam if head is not None else "none"
    padding = head.padding_bsz if head is not None else -1
    return (
        f"[STARTUP_TRANSIENT] {scope} seam={seam} padding_bsz={padding} "
        f"reserved_for_sizing=no {' '.join(parts)}"
    )


def log_ledger_line(scope: str, transients: Sequence[StartupTransient]) -> None:
    logger.info("%s", format_ledger_line(scope, transients))


def _summarize_and_clear_exception(exc: BaseException) -> tuple[str, str]:
    import traceback

    name = type(exc).__name__ if type(type(exc)) is type else "Exception"
    tag = name if type(name) is str and name.isascii() else "Exception"
    frames = []
    tb = exc.__traceback__
    while tb is not None and len(frames) < 16:
        code = tb.tb_frame.f_code
        frames.append(f"{code.co_filename}:{tb.tb_lineno}:{code.co_name}")
        tb = tb.tb_next

    pending = [exc]
    seen = set()
    while pending:
        cur = pending.pop()
        if id(cur) in seen:
            continue
        seen.add(id(cur))
        if cur.__traceback__ is not None:
            traceback.clear_frames(cur.__traceback__)
            cur.__traceback__ = None
        for linked in (cur.__cause__, cur.__context__):
            if linked is not None:
                pending.append(linked)
    return tag, " -> ".join(frames)


class StartupProbe:
    """Publish the most recent startup measurement for the deployment."""

    def __init__(self):
        self.deployment = None

    def measure(self, phase, padding_bsz, pm, rank, local_rank, world_size, *,
                seam, capture, snapshot_server_config, torch, dist):
        from contextlib import ExitStack

        if phase != "decode" or not padding_bsz:
            raise RuntimeError(
                f"Rank {rank}: startup transient probe requires the decode "
                f"phase configured at its padding; phase={phase!r} "
                f"padding_bsz={padding_bsz!r}"
            )
        cuda = torch.cuda if torch.cuda.is_available() else None
        step = getattr(pm, "startup_decode_probe_step", None)
        prepare_probe = getattr(pm, "prepare_startup_decode_probe", None)
        multi_rank = dist.is_initialized() and world_size > 1
        try:
            with eventlog_process.defer_startup_logs():
                probe_group = (
                    prepare_probe_consensus_group(world_size=world_size)
                    if cuda is not None and multi_rank else None
                )
                if cuda is None:
                    eager = StartupTransient.missing(
                        FLAVOR_EAGER, seam, padding_bsz, "CUDA is unavailable"
                    )
                elif step is None and prepare_probe is None:
                    eager = StartupTransient.missing(
                        FLAVOR_EAGER, seam, padding_bsz,
                        f"{type(pm).__name__} provides no cap-sized synthetic decode step",
                    )
                else:
                    consensus_error = None
                    local_trace_summary: Optional[str] = None
                    with ExitStack() as preparation:
                        if prepare_probe is None:
                            def run_step():
                                step(padding_bsz)
                        else:
                            local_error = None
                            try:
                                run_step = preparation.enter_context(prepare_probe(padding_bsz))
                            except Exception as exc:
                                tag, local_trace_summary = _summarize_and_clear_exception(exc)
                                local_error = f"probe prepare failed ({tag})"
                            consensus_error = probe_prepare_consensus(
                                local_error, world_size=world_size, group=probe_group,
                            )
                        if consensus_error is None:
                            eager_log_mark = eventlog_process.startup_log_checkpoint()
                            try:
                                eager = measure_eager(
                                    run_step, cuda=cuda, device=local_rank, seam=seam, padding_bsz=padding_bsz,
                                )
                            except Exception as exc:
                                if multi_rank:
                                    raise
                                eventlog_process.discard_deferred_startup_logs_since(eager_log_mark)
                                tag, trace_summary = _summarize_and_clear_exception(exc)
                                eventlog_process.emit_or_defer_startup_log(
                                    lambda rank=rank, tag=tag, trace=trace_summary: logger.error(
                                        "[STARTUP_TRANSIENT] rank=%s eager probe step failed (%s: %s)",
                                        rank, tag, trace,
                                    )
                                )
                                eager = StartupTransient.missing(
                                    FLAVOR_EAGER, seam, padding_bsz, f"probe step failed ({tag})",
                                )
                    if consensus_error is not None:
                        eventlog_process.emit_or_defer_startup_log(
                            lambda msg=consensus_error, trace=local_trace_summary: (
                                logger.warning("[STARTUP_TRANSIENT] %s (local_trace=%s)", msg, trace)
                                if trace is not None else logger.warning("[STARTUP_TRANSIENT] %s", msg)
                            )
                        )
                        eager = StartupTransient.missing(FLAVOR_EAGER, seam, padding_bsz, consensus_error)
                if capture is None:
                    captured = StartupTransient.missing(
                        FLAVOR_CAPTURE, seam, padding_bsz,
                        "this lifecycle captures no decode graph at startup",
                    )
                elif cuda is None:
                    capture()
                    captured = StartupTransient.missing(
                        FLAVOR_CAPTURE, seam, padding_bsz, "CUDA is unavailable"
                    )
                else:
                    captured = measure_capture(
                        capture, cuda=cuda, device=local_rank, seam=seam,
                        padding_bsz=padding_bsz,
                    )
                local = [eager, captured]
                if cuda is not None and multi_rank:
                    gathered = [None] * world_size
                    if probe_group is None:
                        dist.all_gather_object(gathered, local)
                    else:
                        dist.all_gather_object(gathered, local, group=probe_group)
                    deployment = reduce_across_ranks(gathered)
                else:
                    deployment = local
                self.deployment = [item.as_dict() for item in deployment]
                # Snapshot while the pool and captured graphs are still resident.
                snapshot_server_config()
                eventlog_process.emit_or_defer_startup_log(
                    lambda lbl=f"rank={rank}", items=local: log_ledger_line(lbl, items)
                )
                if rank == 0:
                    eventlog_process.emit_or_defer_startup_log(
                        lambda items=deployment: log_ledger_line("deployment", items)
                    )
        except BaseException:
            eventlog_process.discard_deferred_startup_logs(retain_diagnostics=True)
            raise
        eventlog_process.flush_deferred_startup_logs(timeout_s=0.05)
