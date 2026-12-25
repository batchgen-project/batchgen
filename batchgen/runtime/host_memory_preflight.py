"""Fail-closed host memory plan for the production server.

A launch commits its host memory in two large, non-swappable pieces before it
serves anything: the parameter server's weight region and the host KV pool,
both anonymous shmem.  Nothing checked whether the two fit the machine, so a
budget that overcommits MemTotal was only discovered by the kernel OOM killer
taking one worker in the middle of warmup -- after which the cohort died in a
NCCL/TCPStore cascade that names nothing about host memory (2026-11-03,
8-GPU 2 TiB node, host KV 796 GiB).

This module runs at the same stage as :mod:`batchgen.runtime.runtime_preflight`,
before any memfd, SHM region or weight byte exists, and keeps the same
contract: it prints every number it used, it refuses a plan that cannot fit,
and it has no bypass.  The refusal names the largest
``--host-kv-cache-size`` the machine can hold, which is the one thing the
operator has to change.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from batchgen.contracts.server_launch import (
    HOST_TERM_EXACT,
    HOST_TERM_RESERVE,
    HostAuxStateModel,
    HostMemoryTerm,
)

MODULE_CONTRACT = {
    "purpose": "Validate host memory budgets for weights and host KV pools before server launch.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.hardware.meminfo",
        "batchgen.hardware.numa",
        "batchgen.server.process_utils",
        "batchgen.server.runtime_lease",
        "batchgen.contracts.server_launch",
    ),
}

logger = logging.getLogger(__name__)

GIB = 1024 ** 3

# Transient host memory one worker holds on top of the shared regions, at
# steady state: the Python/Torch runtime, CUDA host-side allocations, and the
# per-rank staging buffers.  MEASURED ~19 GiB per rank on the 2026-11-03
# 8-GPU run.  Scaled by the node's local rank count, never by world size: a
# peer node's workers spend a different machine's memory.
_PER_RANK_TRANSIENT_BYTES = 19 * GIB

# Host memory that is neither a shared region nor per-rank anon, and that the
# kernel cannot hand over fast enough while the shmem regions fault in: the
# 700+ GiB checkpoint is streamed through the page cache as the weight region
# is filled, plus the prefix-cache index region, the unidentified shm segments
# the incident measured, and kernel structures for ~1.5 TiB of shmem.
#
# Basis (2026-11-03 incident, bug_log.md; 8 local ranks, MemTotal 2113 GB =
# 1967 GiB).  Resident weights + host KV at the kill were 1501 GiB, exactly
# the OOM victim's shmem-rss (`Out of memory: Killed process ...
# shmem-rss:1573723116kB oom_score_adj:999`), leaving 466 GiB outside Shmem --
# not enough, so the kernel took one worker during warmup.  The same launch at
# host KV 700 GiB served, with 562 GiB outside Shmem and MemFree bottoming at
# ~148 GiB.  The peak transient therefore sits in (466, 562] GiB; this slack
# puts the planned total at 8 x 19 + 384 = 536 GiB, inside that window, so the
# configuration that served stays admissible and the one that died is refused.
# It is calibrated to that window, not measured on its own, and the meminfo
# sampler the bug log mentions is what would sharpen it.
#
# The slack is capped by the weight bytes themselves: the page cache this term
# mostly stands for is the checkpoint streaming through it, which can never
# exceed the checkpoint's size, so a small model on a small-memory node is not
# refused by a slack calibrated on a 700-GiB-class checkpoint.
_PAGE_CACHE_SLACK_CAP_BYTES = 384 * GIB


def _page_cache_slack_bytes(weights_bytes: int) -> int:
    return min(_PAGE_CACHE_SLACK_CAP_BYTES, max(0, weights_bytes))


def worker_private_rss_reserve_bytes(local_world_size: int) -> int:
    """Calibrated host RSS this node's workers hold outside the shared
    regions (Python/Torch runtime, CUDA host allocations, staging buffers).

    A conservative reserve, never an allocator identity: it is the measured
    per-rank steady state times the node's local rank count.
    """

    return _PER_RANK_TRANSIENT_BYTES * int(local_world_size)


#: Weight sources whose byte count is what the allocator fills exactly; any
#: other source (the per-model envelope) is a conservative upper bound.
EXACT_WEIGHT_SOURCES = frozenset({"distributed-store", "checkpoint-index"})

_PLAN_TAG = "[MEM-PLAN host]"
_GPU_PLAN_TAG = "[MEM-PLAN gpu]"


class HostMemoryPlanError(RuntimeError):
    """Raised when the host memory this launch commits cannot fit MemTotal."""


def _gib(byte_count: int) -> int:
    """Whole GiB, rounded down (negative headroom rounds away from zero).

    Every figure the plan prints is derived from exact byte counts; only the
    rendering is rounded, and it is rounded so that a plan can never look
    larger than it is.
    """

    return byte_count // GIB


@dataclass(frozen=True)
class HostMemoryPlan:
    """The host memory one launch commits, against one machine's MemTotal.

    Every term is either an exact allocator identity (the byte count the
    allocator commits, from a published manifest, the checkpoint index or an
    exact layout formula) or a conservative reserve (a calibrated or
    upper-bound figure); :meth:`terms` labels each one.
    """

    mem_total_bytes: int
    weights_bytes: int
    host_kv_bytes: int
    transient_bytes: int
    local_world_size: int
    weights_source: str
    #: A model's auxiliary host arena that scales with the host KV pool
    #: (hy_v4_flash ``FlashHostPages``); None for every other model.
    aux_host_state: Optional[HostAuxStateModel] = None

    @property
    def aux_host_state_bytes(self) -> int:
        if self.aux_host_state is None:
            return 0
        return self.aux_host_state.bytes_for(self.host_kv_bytes)

    @property
    def worker_private_rss_reserve_bytes(self) -> int:
        return worker_private_rss_reserve_bytes(self.local_world_size)

    @property
    def page_cache_slack_bytes(self) -> int:
        return self.transient_bytes - self.worker_private_rss_reserve_bytes

    @property
    def weights_exact(self) -> bool:
        return self.weights_source in EXACT_WEIGHT_SOURCES

    def terms(self) -> Tuple[HostMemoryTerm, ...]:
        """Every term the verdict sums, labelled exact or reserve."""

        terms = [
            HostMemoryTerm(
                "weights",
                self.weights_bytes,
                HOST_TERM_EXACT if self.weights_exact else HOST_TERM_RESERVE,
                self.weights_source,
            ),
            HostMemoryTerm(
                "host_kv", self.host_kv_bytes, HOST_TERM_EXACT, "--host-kv-cache-size"
            ),
        ]
        if self.aux_host_state is not None:
            terms.append(
                HostMemoryTerm(
                    self.aux_host_state.name,
                    self.aux_host_state_bytes,
                    HOST_TERM_EXACT if self.aux_host_state.exact else HOST_TERM_RESERVE,
                    self.aux_host_state.source,
                )
            )
        terms.extend((
            HostMemoryTerm(
                "worker_private_rss",
                self.worker_private_rss_reserve_bytes,
                HOST_TERM_RESERVE,
                f"{self.local_world_size} ranks x {_gib(_PER_RANK_TRANSIENT_BYTES)}GiB",
            ),
            HostMemoryTerm(
                "page_cache_slack",
                self.page_cache_slack_bytes,
                HOST_TERM_RESERVE,
                f"min(weights, {_gib(_PAGE_CACHE_SLACK_CAP_BYTES)}GiB)",
            ),
        ))
        return tuple(terms)

    @property
    def required_bytes(self) -> int:
        return (
            self.weights_bytes
            + self.host_kv_bytes
            + self.aux_host_state_bytes
            + self.transient_bytes
        )

    @property
    def headroom_bytes(self) -> int:
        return self.mem_total_bytes - self.required_bytes

    @property
    def fits(self) -> bool:
        return self.headroom_bytes >= 0

    @property
    def verdict(self) -> str:
        return "OK" if self.fits else "REFUSE"

    def _fits_host_kv(self, host_kv_bytes: int) -> bool:
        aux = (
            0
            if self.aux_host_state is None
            else self.aux_host_state.bytes_for(host_kv_bytes)
        )
        return (
            self.weights_bytes + host_kv_bytes + aux + self.transient_bytes
            <= self.mem_total_bytes
        )

    @property
    def max_host_kv_gib(self) -> int:
        """Largest ``--host-kv-cache-size`` (whole GiB) this machine holds.

        Zero means the weight region plus the transient term already exceed
        MemTotal, so no host KV pool fits at all. An auxiliary arena that
        grows with the host KV pool is charged at every candidate size.
        """

        available = self.mem_total_bytes - self.weights_bytes - self.transient_bytes
        best = max(0, _gib(available))
        # The arena only shrinks what fits, and it is monotone in the budget,
        # so step down from the no-arena bound to the first size that fits.
        while best > 0 and not self._fits_host_kv(best * GIB):
            best -= 1
        return best

    def render(self) -> str:
        """The one-line plan block, carrying every number the verdict used.

        The trailing ``exact=``/``reserve=`` lists say which terms are
        allocator identities and which are conservative reserves.
        """

        terms = self.terms()
        aux = (
            ""
            if self.aux_host_state is None
            else (
                f"aux_host={self.aux_host_state.name}:"
                f"{self.aux_host_state_bytes // (1 << 20)}MiB "
            )
        )
        exact = ",".join(t.name for t in terms if t.kind == HOST_TERM_EXACT) or "-"
        reserve = ",".join(t.name for t in terms if t.kind == HOST_TERM_RESERVE) or "-"
        return (
            f"{_PLAN_TAG} MemTotal={_gib(self.mem_total_bytes)}GiB "
            f"weights={_gib(self.weights_bytes)}GiB "
            f"host_kv={_gib(self.host_kv_bytes)}GiB "
            f"{aux}"
            f"transient>={_gib(self.transient_bytes)}GiB "
            f"headroom={_gib(self.headroom_bytes)}GiB "
            f"verdict={self.verdict} "
            f"weights_src={self.weights_source} "
            f"ranks={self.local_world_size} "
            f"max_host_kv={self.max_host_kv_gib}GiB "
            f"exact={exact} reserve={reserve}"
        )

    def refusal(self) -> str:
        """The actionable refusal: what overcommits, and the flag value that fits."""

        transient_terms = (
            f"{self.local_world_size} ranks x "
            f"{_gib(_PER_RANK_TRANSIENT_BYTES)}GiB + "
            f"{_gib(self.page_cache_slack_bytes)}GiB page-cache slack"
        )
        aux = (
            ""
            if self.aux_host_state is None
            else (
                f" + {self.aux_host_state.name} "
                f"{self.aux_host_state_bytes // (1 << 20)}MiB "
                f"({self.aux_host_state.source})"
            )
        )
        max_host_kv = self.max_host_kv_gib
        if max_host_kv <= 0:
            return (
                f"host memory plan does not fit: weights "
                f"{_gib(self.weights_bytes)}GiB + transient "
                f"{_gib(self.transient_bytes)}GiB ({transient_terms}) already "
                f"needs more than MemTotal {_gib(self.mem_total_bytes)}GiB, so "
                f"no --host-kv-cache-size fits this machine. Run this model "
                f"on a node with more host memory. See the {_PLAN_TAG} line "
                f"above for every figure used (weights from "
                f"{self.weights_source})."
            )
        return (
            f"host memory plan does not fit: weights "
            f"{_gib(self.weights_bytes)}GiB + host KV "
            f"{_gib(self.host_kv_bytes)}GiB{aux} + transient "
            f"{_gib(self.transient_bytes)}GiB ({transient_terms}) exceeds "
            f"MemTotal {_gib(self.mem_total_bytes)}GiB by "
            f"{_gib(-self.headroom_bytes)}GiB. Relaunch with "
            f"--host-kv-cache-size {max_host_kv} or less (that is the maximum "
            f"this machine holds for these weights), or use a node with more "
            f"host memory. See the {_PLAN_TAG} line above for every figure used."
        )


def build_plan(
    *,
    mem_total_bytes: int,
    weights_bytes: int,
    host_kv_bytes: int,
    local_world_size: int,
    weights_source: str,
    aux_host_state: Optional[HostAuxStateModel] = None,
) -> HostMemoryPlan:
    """Assemble the plan. Pure arithmetic: every input is already resolved.

    ``host_kv_bytes`` is the whole host KV budget.  A DSA model's auxiliary
    pool is carved out of that same budget by ``DualHostKVCoordinator``, and
    so is the prefix-cache index, so neither is a separate term here.  An
    arena allocated OUTSIDE that budget but sized by it (``aux_host_state``,
    hy_v4_flash's ``FlashHostPages``) is a separate term.
    """

    if mem_total_bytes <= 0:
        raise HostMemoryPlanError(
            f"MemTotal reported as {mem_total_bytes} bytes; refusing to plan "
            "host memory against an unreadable machine"
        )
    if local_world_size <= 0:
        raise HostMemoryPlanError(
            f"local world size reported as {local_world_size}; refusing to "
            "plan host memory for an empty cohort"
        )
    transient_bytes = (
        _PER_RANK_TRANSIENT_BYTES * local_world_size
        + _page_cache_slack_bytes(weights_bytes)
    )
    return HostMemoryPlan(
        mem_total_bytes=mem_total_bytes,
        weights_bytes=weights_bytes,
        host_kv_bytes=host_kv_bytes,
        transient_bytes=transient_bytes,
        local_world_size=local_world_size,
        weights_source=weights_source,
        aux_host_state=aux_host_state,
    )


def _shared_memory_limit(server_args: object) -> int:
    from batchgen.hardware.numa import NumaPlacementError, numa_node_meminfo

    from batchgen.server.runtime_lease import (
        LaneLeaseError, read_lane_manifest, read_lane_memory_budget,
    )

    try:
        manifest = read_lane_manifest(getattr(server_args, "lane_lease_manifest_fd", None))
        nodes, reservation = read_lane_memory_budget(manifest)
    except LaneLeaseError as exc:
        raise HostMemoryPlanError(str(exc)) from exc
    try:
        capacity = sum(numa_node_meminfo(n).mem_total_bytes for n in nodes)
    except (NumaPlacementError, ValueError, OSError) as exc:
        raise HostMemoryPlanError(f"cannot read NUMA capacity for {nodes}: {exc}") from exc
    if reservation > capacity:
        raise HostMemoryPlanError(
            f"lane host_memory_reservation_bytes={reservation} exceeds "
            f"NUMA capacity {capacity} bytes for numa_nodes={nodes}"
        )
    logger.info(
        "Shared host limit: numa_nodes=%s capacity_bytes=%d host_memory_reservation_bytes=%d",
        nodes, capacity, reservation,
    )
    return reservation


def read_mem_total_bytes() -> int:
    """MemTotal of this machine, through the shared ``/proc/meminfo`` reader.

    ``meminfo.get_physical_memory_info`` reports a failure by returning its
    message instead of a mapping; a gate cannot continue on that, so the
    non-mapping case is a refusal rather than a default.
    """

    from batchgen.hardware.meminfo import get_physical_memory_info

    info = get_physical_memory_info()
    if not isinstance(info, dict) or not info.get("total_physical"):
        raise HostMemoryPlanError(
            f"cannot read MemTotal from /proc/meminfo ({info}); the host "
            "memory plan has no machine to plan against"
        )
    # The reader divides the kB /proc/meminfo reports by 1024 twice, so its
    # "GB" are GiB and this scaling is the right one. A double holds a 2 TiB
    # MemTotal to far better than the kB the kernel itself reports, and the
    # plan's smallest term is a whole GiB, so the round-trip through the
    # reader's float is exact at the plan's resolution.
    return int(round(info["total_physical"] * GIB))


def _checkpoint_index_bytes(cache_dir: Optional[Path]) -> Optional[int]:
    """``metadata.total_size`` from the checkpoint's safetensors index, or None.

    One JSON read through the reader the model side already uses. No weight
    file is opened and no tensor is stat'ed.
    """

    if cache_dir is None:
        return None
    index_path = Path(cache_dir) / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    try:
        with open(index_path, "r", encoding="utf-8") as handle:
            return int(json.load(handle)["metadata"]["total_size"])
    except Exception as exc:  # noqa: BLE001 - a malformed index is not fatal here
        # The plan falls back to the per-model envelope, which is an upper
        # bound; say so rather than dropping the exact figure silently.
        logger.warning(
            "%s checkpoint index %s is unreadable (%s); planning from the "
            "host weight envelope instead",
            _PLAN_TAG,
            index_path,
            exc,
        )
        return None


def resolve_weights_bytes(server_args: object, *, model_api=None) -> Tuple[int, str]:
    """Host weight footprint this launch reserves, and where the number is from.

    Never stats the weight files; every source is a number the loader already
    has, in the order of how exactly it describes what will be resident:

    * ``--distributed-weight-config``: the node config's ``store_bytes``, the
      exact size of this node's share of the compact store, already validated
      by ``prepare_server_args``.
    * the checkpoint's safetensors index: ``metadata.total_size``, the exact
      byte total the parameter server fills its region with.  This is the
      resident figure -- the region is an anonymous memfd created at the
      per-model envelope size but charged per faulted page, which is why the
      2026-11-03 OOM victim's shmem-rss matched checkpoint + host KV and not
      envelope + host KV.
    * otherwise the per-model host weight envelope from
      ``process_utils.MODEL_BYTE_SIZES``, the same number
      ``_config_hugepages`` reserves against.  It is an upper bound (it
      carries the table's buffer), which is the safe direction to plan in
      when the exact total is not on this machine.
    """

    config_path = getattr(server_args, "distributed_weight_config", None)
    if config_path is not None:
        # The node config is validated by ``prepare_server_args`` before this
        # runs; ``store_bytes`` is read directly so this launch-layer module
        # does not import the model package.
        with open(config_path, "r", encoding="utf-8") as handle:
            return int(json.load(handle)["store_bytes"]), "distributed-store"

    model = str(getattr(server_args, "model", ""))
    index_bytes = _checkpoint_index_bytes(
        getattr(server_args, "cache_dir", None)
        or (Path(model) if Path(model).is_dir() else None)
    )
    if index_bytes is not None:
        return index_bytes, "checkpoint-index"

    # The supervisor supplies the composition root without importing the HTTP stack.
    if model_api is None:
        from batchgen.server.process_utils import get_model_byte_size
    else:
        get_model_byte_size = model_api.get_model_byte_size

    return int(get_model_byte_size(model)), "host-weight-envelope"


def resolve_aux_host_state(server_args: object, *, model_api=None) -> Optional[HostAuxStateModel]:
    """The model's auxiliary host arena outside the host KV budget, or None.

    Declared by the model layer (``get_model_aux_host_state``) from the same
    checkpoint directory the weights figure reads, so the plan charges the
    arena with the exact allocator formula the workers size it by.
    """

    # The supervisor supplies the composition root without importing the HTTP stack.
    if model_api is None:
        from batchgen.server.process_utils import get_model_aux_host_state
    else:
        get_model_aux_host_state = model_api.get_model_aux_host_state

    model = str(getattr(server_args, "model", ""))
    cache_dir = getattr(server_args, "cache_dir", None) or (
        Path(model) if model and Path(model).is_dir() else None
    )
    kv_dtype = getattr(server_args, "kv_dtype", None)
    return get_model_aux_host_state(
        model, cache_dir=cache_dir, kv_dtype="bfloat16" if kv_dtype is None else kv_dtype
    )


def _log_gpu_plan(server_args: object) -> None:
    """Print the GPU side of the budget. Print-only: this slice refuses nothing.

    The GPU arena is sized as ``total * gpu_memory_frac - model_shard``, and
    the model shard is not known until the weights are loaded, so only the
    device total and the fraction are printable here.
    """

    frac = getattr(server_args, "gpu_memory_frac", None)
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device is visible to this process")
        device_count = torch.cuda.device_count()
        total = int(
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        )
    except Exception as exc:  # noqa: BLE001 - a print-only block never refuses
        logger.info(
            "%s unavailable (%s); the host plan above is unaffected",
            _GPU_PLAN_TAG,
            exc,
        )
        return
    budget = int(total * frac) if isinstance(frac, (int, float)) else None
    logger.info(
        "%s devices=%d per_dev_total=%dGiB frac=%s per_dev_arena_budget=%s",
        _GPU_PLAN_TAG,
        device_count,
        _gib(total),
        frac,
        f"{_gib(budget)}GiB" if budget is not None else "unknown",
    )


def run_host_memory_preflight(server_args: object) -> HostMemoryPlan:
    """Print this launch's host memory plan, and refuse one that cannot fit.

    Called from the server entry point before any worker, SHM region or
    weight byte exists, so a refusal costs nothing and leaves nothing behind.
    """

    world_size = int(getattr(server_args, "world_size", 1) or 1)
    nnodes = int(getattr(server_args, "nnodes", 1) or 1)
    if nnodes <= 0 or world_size % nnodes != 0:
        raise HostMemoryPlanError(
            f"world_size {world_size} is not divisible by nnodes {nnodes}; "
            "the per-node rank count the plan needs is undefined"
        )
    host_kv_gib = getattr(server_args, "host_kv_cache_size", None)
    if not host_kv_gib:
        raise HostMemoryPlanError(
            "--host-kv-cache-size is unset at the host memory plan; it is "
            "required before any host KV pool is created"
        )
    shared = getattr(server_args, "runtime_mode", "exclusive") == "shared"
    limit = _shared_memory_limit(server_args) if shared else read_mem_total_bytes()
    weights_bytes, weights_source = resolve_weights_bytes(server_args)
    plan = build_plan(
        mem_total_bytes=limit,
        weights_bytes=weights_bytes,
        host_kv_bytes=int(host_kv_gib) * GIB,
        local_world_size=world_size // nnodes,
        weights_source=weights_source,
        aux_host_state=resolve_aux_host_state(server_args),
    )
    # One block, from the server process only: every worker would print the
    # same machine's plan, and this runs before the workers exist.
    logger.info("%s", plan.render())
    _log_gpu_plan(server_args)
    if not plan.fits:
        if shared:
            raise HostMemoryPlanError(
                f"shared host memory plan requires {plan.required_bytes} bytes, "
                f"exceeds lane host_memory_reservation_bytes={limit}, "
                f"maximum --host-kv-cache-size {plan.max_host_kv_gib} GiB"
            )
        raise HostMemoryPlanError(plan.refusal())
    return plan


__all__ = [
    "EXACT_WEIGHT_SOURCES",
    "GIB",
    "HostMemoryPlan",
    "HostMemoryPlanError",
    "build_plan",
    "read_mem_total_bytes",
    "resolve_aux_host_state",
    "resolve_weights_bytes",
    "run_host_memory_preflight",
    "worker_private_rss_reserve_bytes",
]
