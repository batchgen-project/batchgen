"""Cross-rank synchronization helpers.

Responsibility: Coordinate cross-rank completion/UUID sync and provide the
shared persistent CPU Gloo control-plane process group for page boundaries.
Owns: Process-lifetime cache of the CPU Gloo control group handle.
Depends on: Tensor collectives, sequence batches and status transition plans.
Out of scope: GPU KV allocation, CUDA stream management, and scheduling policy.

All ranks must issue collectives in the same order with matching shapes.
Completion updates follow the collective so they reflect the agreed result.
"""

from __future__ import annotations

# Declared contract, checked against this module's source by
# tests/worker/test_admission_module_contracts.py: what this module reads
# off the objects it is given, what it writes on them directly, what it
# writes on an object it reached THROUGH one of them, what it mutates in
# place, and the orderings it relies on. A change here that the source
# does not match, or a source change this does not cover, fails that test.
MODULE_CONTRACT = {
    "purpose": "Cross-rank decode completion/UUID sync and CPU Gloo control-plane group helper.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "CollectiveBackend",
        "SequenceBatch",
        "batchgen.sequence",
        "batchgen.worker.admission.plan",
        "batchgen.worker.bounded_collective",
        "torch.distributed",
    ),
    "reads": (
        "ctx.global_batch",
        "ctx.global_batch.get_sequence().eos_reached",
        "ctx.global_batch.get_sequence().global_idx",
        "ctx.global_batch.get_sequence().status",
        "ctx.global_batch[].global_idx",
        "ctx.global_batch[].uuid",
        "ctx.rank",
        "ctx.torch_device",
        "ctx.uuid_to_local",
        "dist_mod.ReduceOp",
        "dist_mod.all_gather_object",
        "dist_mod.all_reduce",
        "dist_mod.is_initialized",
        "dist_mod.new_group",
    ),
    "writes": (),
    "writes_via_local": (
        "ctx.global_batch.get_sequence().eos_reached",
    ),
    "mutates": (),
    "orderings": (
        "every rank issues the same collective, in the same order, with the same shapes: the handler takes a backend rather than calling the collective library itself, so the order is the caller's and is the same on every rank.",
        "the local end-of-sequence flag is set only after the collective has returned, so it reflects the agreed result and not this rank's guess; the write is idempotent, which is what makes a compare-mode run end in the same state.",
    ),
}

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Protocol, Set, Tuple

import torch

if TYPE_CHECKING:
    from batchgen.sequence import SequenceBatch


logger = logging.getLogger(__name__)


_CPU_CONTROL_GROUP_CACHE: Dict[int, Tuple[object, object, object]] = {}


def get_cpu_control_group(world_size: int, dist_mod=None):
    """Return a lazily initialized persistent world-wide CPU Gloo group.

    All page-boundary control-plane collectives (barriers, capacity snapshots,
    preflight votes, digest checks, decision broadcasts) share this single CPU
    Gloo group so control-plane synchronization never touches CUDA stream 0 or
    synchronously drains async H2D copy streams.

    Returns ``None`` for single-rank runs, uninitialized process groups, or
    lightweight mock ``dist`` modules without ``new_group``. Real multi-rank
    group-creation failures propagate loudly.
    """
    if world_size <= 1:
        return None
    if dist_mod is None:
        import torch.distributed as dist_mod
    if not (
        callable(getattr(dist_mod, "is_initialized", None))
        and dist_mod.is_initialized()
        and callable(getattr(dist_mod, "new_group", None))
    ):
        return None
    world_group = getattr(getattr(dist_mod, "group", None), "WORLD", None)
    size_key = int(world_size)
    cached = _CPU_CONTROL_GROUP_CACHE.get(size_key)
    if (
        cached is not None
        and cached[0] is dist_mod
        and cached[1] is world_group
    ):
        return cached[2]
    group = dist_mod.new_group(
        ranks=list(range(size_key)),
        backend="gloo",
    )
    _CPU_CONTROL_GROUP_CACHE[size_key] = (dist_mod, world_group, group)
    return group


# ---------------------------------------------------------------------------
# CollectiveBackend Protocol — operations used for rank synchronization
# ---------------------------------------------------------------------------


class CollectiveBackend(Protocol):
    """Cross-rank primitive ops used by ``SyncCoordinator``.

    Production wires a thin wrapper around ``torch.distributed``. Tests
    that don't have a process group can stub this Protocol structurally.
    """

    def all_reduce_max(self, tensor: torch.Tensor) -> None: ...

    def all_reduce_min(self, tensor: torch.Tensor) -> None: ...


class TorchDistCollectiveBackend:
    """Production ``CollectiveBackend`` impl backed by ``torch.distributed``."""

    def __init__(self) -> None:
        # Lazy import so unit tests on machines without a working
        # torch.distributed installation can still import this module.
        import torch.distributed as dist
        self._dist = dist

    def all_reduce_max(self, tensor: torch.Tensor) -> None:
        self._dist.all_reduce(tensor, op=self._dist.ReduceOp.MAX)

    def all_reduce_min(self, tensor: torch.Tensor) -> None:
        self._dist.all_reduce(tensor, op=self._dist.ReduceOp.MIN)


# ---------------------------------------------------------------------------
# Snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SyncContext:
    """Frozen snapshot passed to each ``SyncCoordinator`` call.

    Worker constructs one from its canonical fields (``self.rank``,
    ``self._uuid_to_local_map``, ``self.global_batch``,
    ``self.torch_device``) per call site.
    """

    rank: int
    uuid_to_local: "object"  # Mapping[str, int]; "object" avoids Mapping import bloat
    global_batch: "SequenceBatch"
    torch_device: torch.device


# ---------------------------------------------------------------------------
# SyncCoordinator
# ---------------------------------------------------------------------------


class SyncCoordinator:
    """Tensor-based cross-rank sync handlers.

    The instance holds a ``CollectiveBackend`` so the worker can inject
    a fake during tests. Each method takes a frozen ``SyncContext``
    snapshot built fresh per call.
    """

    def __init__(self, *, backend: CollectiveBackend) -> None:
        self._backend = backend

    # ------------------------------------------------------------------
    # sync_completion_status_tensor
    # ------------------------------------------------------------------
    def sync_completion_status_tensor(
        self,
        ctx: SyncContext,
        decode_uuids: List[str],
    ) -> Tuple[Set[str], List[str]]:
        """Synchronize completion status across all ranks using tensor ops.

        Replaces the expensive ``all_gather_object`` with a tensor-based
        ``all_reduce(MAX)``. On any rank that marks a sequence complete,
        ALL ranks observe completion and mark the sequence accordingly.

        Side effects on completed sequences: ``seq.eos_reached = True``;
        ``seq.status`` transitions to ``COMPLETED`` when not already there.
        Both mutations are idempotent.

        Returns:
            ``(global_completed_uuids, active_decode_uuids)`` — both
            sorted by ``global_idx``.
        """
        from batchgen.sequence import SequenceStatus  # local import to avoid module-load cost
        from batchgen.worker.admission.plan import StatusEdge, Transition, TransitionPlan

        if not decode_uuids:
            return set(), []

        # Build global_idx ↔ uuid mapping for decode candidates
        idx_to_uuid = {}
        uuid_to_idx = {}
        for uuid in decode_uuids:
            seq = ctx.global_batch.get_sequence(uuid)
            if seq is not None:
                idx_to_uuid[seq.global_idx] = uuid
                uuid_to_idx[uuid] = seq.global_idx

        if not idx_to_uuid:
            return set(), []

        max_idx = max(idx_to_uuid.keys())

        # Completion tensor: 1 = completed, 0 = not. Each rank marks its
        # LOCAL sequences' completion status.
        completion_tensor = torch.zeros(max_idx + 1, dtype=torch.int32, device=ctx.torch_device)
        for uuid in decode_uuids:
            if uuid in ctx.uuid_to_local:
                seq = ctx.global_batch.get_sequence(uuid)
                if seq is not None and uuid in uuid_to_idx:
                    is_completed = (seq.status == SequenceStatus.COMPLETED or seq.eos_reached)
                    if is_completed:
                        completion_tensor[uuid_to_idx[uuid]] = 1

        # all_reduce MAX: if ANY rank marks a sequence complete, result is 1
        self._backend.all_reduce_max(completion_tensor)

        global_completed: Set[str] = set()
        active_uuids: List[str] = []
        to_complete: List[Transition] = []
        for global_idx in sorted(idx_to_uuid.keys()):
            uuid = idx_to_uuid[global_idx]
            if completion_tensor[global_idx].item() == 1:
                global_completed.add(uuid)
                seq = ctx.global_batch.get_sequence(uuid)
                if seq is not None:
                    seq.eos_reached = True
                    if seq.status != SequenceStatus.COMPLETED:
                        to_complete.append(Transition(uuid, SequenceStatus.COMPLETED))
            else:
                active_uuids.append(uuid)

        rejected = ctx.global_batch.apply(
            TransitionPlan(StatusEdge.COMPLETION, tuple(to_complete))
        )
        for rejection in rejected:
            logger.debug(
                f"Rank {ctx.rank}: Could not update {rejection.transition.uuid[:8]} "
                f"to COMPLETED: {rejection.reason}"
            )

        return global_completed, active_uuids

    # ------------------------------------------------------------------
    # sync_decode_uuids_tensor
    # ------------------------------------------------------------------
    def sync_decode_uuids_tensor(
        self,
        ctx: SyncContext,
        decode_uuids: List[str],
    ) -> List[str]:
        """Synchronize ``decode_uuids`` across all ranks using tensor ops.

        Uses ``global_idx`` as the common identifier and ``all_reduce(MIN)``
        to find the intersection. Only sequences present on ALL ranks
        survive. No state mutation.

        Returns:
            Sorted list of UUIDs that ALL ranks agree on.
        """
        if not decode_uuids:
            return []

        # Build global_idx ↔ uuid mapping for the FULL batch (not just decode_uuids)
        # because the presence tensor is indexed by global_idx and we want a
        # well-defined dimension regardless of which slice of the batch is in
        # decode_uuids on this rank.
        idx_to_uuid = {}
        uuid_to_idx = {}
        for seq in ctx.global_batch:
            idx_to_uuid[seq.global_idx] = seq.uuid
            uuid_to_idx[seq.uuid] = seq.global_idx

        max_idx = max(idx_to_uuid.keys()) if idx_to_uuid else 0

        # Presence tensor: 1 = uuid is in this rank's decode_uuids, 0 = not
        presence_tensor = torch.zeros(max_idx + 1, dtype=torch.int32, device=ctx.torch_device)
        for uuid in decode_uuids:
            if uuid in uuid_to_idx:
                presence_tensor[uuid_to_idx[uuid]] = 1

        # all_reduce MIN: only sequences present on ALL ranks survive
        self._backend.all_reduce_min(presence_tensor)

        synced_uuids: List[str] = []
        for global_idx in sorted(idx_to_uuid.keys()):
            if presence_tensor[global_idx].item() == 1:
                synced_uuids.append(idx_to_uuid[global_idx])

        return synced_uuids


def verify_decode_set_agreement(
    dist_mod,
    torch_device,
    rank: int,
    world_size: int,
    decode_uuids: List[str],
    *,
    probe=None,
) -> None:
    """Verify every rank entered a page boundary with the exact same decode UUID set.

    Uses a single 32-byte int64 all-reduce(MAX) over a 124-bit blake2b digest on
    the persistent CPU Gloo control group (falling back to CUDA all-reduce only
    when no Gloo group is available, and to full ``all_gather_object`` on any
    digest mismatch or mock distributed backend) so desync errors always report
    the exact per-rank sets without touching CUDA stream 0.
    """
    if world_size <= 1:
        return
    import hashlib
    from batchgen.worker.bounded_collective import (
        BoundedCollectiveShutdown,
        bounded_all_gather_object,
        bounded_all_reduce,
    )

    local_decode_set = tuple(sorted(set(decode_uuids)))
    gloo_group = get_cpu_control_group(world_size, dist_mod=dist_mod)
    can_all_reduce = (
        callable(getattr(dist_mod, "all_reduce", None))
        and callable(getattr(dist_mod, "is_initialized", None))
        and dist_mod.is_initialized()
    )
    fast_sync_gloo = gloo_group is not None and can_all_reduce
    fast_sync_cuda = (
        not fast_sync_gloo
        and can_all_reduce
        and getattr(torch_device, "type", None) == "cuda"
    )
    if fast_sync_gloo or fast_sync_cuda:
        digest = hashlib.blake2b(
            "\0".join(local_decode_set).encode("utf-8"),
            digest_size=16,
        ).digest()
        mask = (1 << 62) - 1
        d0 = int.from_bytes(digest[:8], "little") & mask
        d1 = int.from_bytes(digest[8:], "little") & mask
        if fast_sync_gloo:
            vec = torch.tensor([d0, d1, -d0, -d1], dtype=torch.int64)
            if probe is None:
                dist_mod.all_reduce(vec, op=dist_mod.ReduceOp.MAX, group=gloo_group)
            elif not bounded_all_reduce(
                vec, op=dist_mod.ReduceOp.MAX, probe=probe, group=gloo_group,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary UUID hash check")
        else:
            vec = torch.tensor(
                [d0, d1, -d0, -d1], dtype=torch.int64, device=torch_device
            )
            if probe is None:
                dist_mod.all_reduce(vec, op=dist_mod.ReduceOp.MAX)
            elif not bounded_all_reduce(
                vec, op=dist_mod.ReduceOp.MAX, probe=probe,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary UUID hash check")
        vals = vec.tolist()
        if vals[0] == -vals[2] and vals[1] == -vals[3]:
            return
    if probe is not None:
        completed, all_decode_sets = bounded_all_gather_object(
            local_decode_set,
            world_size=world_size,
            device=torch_device,
            probe=probe,
            group=gloo_group,
        )
        if not completed:
            raise BoundedCollectiveShutdown("cohort shutdown during boundary UUID gather")
    else:
        all_decode_sets = [None] * world_size
        if gloo_group is not None:
            dist_mod.all_gather_object(
                all_decode_sets, local_decode_set, group=gloo_group
            )
        else:
            dist_mod.all_gather_object(all_decode_sets, local_decode_set)
    all_sets_equal = all(s == local_decode_set for s in all_decode_sets if s is not None)
    if not all_sets_equal:
        logger.error(
            f"Rank {rank}: decode_uuids DESYNC detected at boundary start: "
            f"rank_sets={all_decode_sets}"
        )
        raise RuntimeError(
            "[SCHED_INVARIANT] decode UUID set diverged before boundary "
            "pending-load/empty handling"
        )
