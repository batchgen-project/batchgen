"""Responsibility: Select the initial decode batch and verify decode groups.
Owns: Candidate ordering and the collective shared-prefix gather.
Depends on: Decode context, injected KV capacity queries and decode scheduling.
Out of scope: Model-specific admission guards and rank-zero summary logging."""

from __future__ import annotations

# Declared contract, checked against this module's source by
# tests/worker/test_admission_module_contracts.py: what this module reads
# off the objects it is given, what it writes on them directly, what it
# writes on an object it reached THROUGH one of them, what it mutates in
# place, and the orderings it relies on. A change here that the source
# does not match, or a source change this does not cover, fails that test.
MODULE_CONTRACT = {
    "purpose": (
        'Assign and verify decode serve groups and select the initial decode wave against collective GPU-KV capacity.'
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.distributed.decode_dp_group",
        "batchgen.ops.attention.mla.context_parallel",
        "batchgen.sequence",
        "batchgen.worker.admission.intake",
        "batchgen.worker.decode",
        "batchgen.worker.protocols",
        "batchgen.worker.shared_prefix_charge",
    ),
    "reads": (
        "capacity.free_pages",
        "capacity.total_pages",
        "ctx.facts",
        "ctx.gpu_kv",
        "ctx.gpu_kv.is_initialized",
        "ctx.sched",
        "ctx.sched.pool.get_sequence().assigned_rank",
        "ctx.sched.pool.get_sequence().current_context_length",
        "ctx.sched.pool.get_sequence().decode_dp_group",
        "ctx.sched.pool.get_sequence().get_gpu_pages_for_initial_load",
        "ctx.sched.pool.get_sequence().global_idx",
        "ctx.sched.pool.get_sequence().gpu_pages_allocated",
        "kv_engine._shared_page_identity_sources",
        "kv_engine._snapshot_decode_capacity",
        "pool.get_sequence",
        "pool.get_sequence().assign_decode_group",
        "pool.get_sequence().assigned_rank",
        "pool.get_sequence().decode_dp_group",
        "pool.get_sequence().evicted_from_dp_group",
        "pool.get_sequence().global_idx",
        "pool.get_sequence().uuid",
        "pool[].assign_decode_group",
        "pool[].assigned_rank",
        "pool[].decode_dp_group",
        "pool[].evicted_from_dp_group",
        "pool[].status",
        "pool[].uuid",
        "rank_ctx.decode_group_size",
        "rank_ctx.rank",
        "rank_ctx.world_size",
        "shared_segments.get",
    ),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "the candidate list is sorted before it is cut, so the batch is a prefix of one order and not of whichever order arrived.",
        "Stamp group assignments before checking agreement across ranks.",
    ),
}

from typing import AbstractSet, Dict, List, Optional, Tuple

import logging

import torch
import torch.distributed as dist

try:
    from batchgen.ops.attention.mla.context_parallel import pages_on_rank
except ModuleNotFoundError:
    def pages_on_rank(num_pages, page_size, ownership, rank):
        if ownership is not None:
            raise ModuleNotFoundError(
                "context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
            )
        return int(num_pages)
from batchgen.sequence import SequenceStatus
from batchgen.worker.decode import (
    DecodeBatchRequest,
    DecodeCandidate,
    DecodeCapacitySnapshot,
    DecodeScheduler,
)
from batchgen.worker.protocols import KVDecodeEntryProtocol
from batchgen.worker.shared_prefix_charge import plan_shared_runs


def _decode_shared_prefix_credit_enabled(ctx, *, kv_engine: Optional[KVDecodeEntryProtocol] = None) -> bool:
    """Whether decode admission may charge a shared GPU prefix once.

    The credit is only honest where the ALLOCATOR shares: GPU pages are
    deduplicated by Host page id inside
    ``allocate_pages_for_sequences_with_page_keys``, which
    ``_allocate_gpu_pages_with_host_identity`` reaches exactly when
    ``_shared_page_identity_sources`` names the pools to key. A dual-region
    coordinator is one of those: both of its pools deduplicate, each
    on its own Host region's page ids. Everywhere else each row really
    does load its own copy, so each row must pay for it -- the same
    condition ``_host_identity_page_keys`` tests before returning page
    keys at all.
    """
    if kv_engine is None:
        raise ValueError("Decode admission requires kv_engine")
    if not ctx.facts.shared_prefix_admission:
        return False
    if not ctx.facts.enable_prefix_cache:
        return False
    manager = ctx.gpu_kv
    if manager is None or not manager.is_initialized:
        return False
    if getattr(manager, "kv_ownership", None) is not None:
        return False
    return kv_engine._shared_page_identity_sources(ctx, manager) is not None


def _local_decode_shared_prefix_runs(
    ctx, all_candidates: List[str], *, kv_engine: Optional[KVDecodeEntryProtocol] = None
) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """Shared leading page runs among the candidates THIS rank owns.

    Grouped per owner because sharing only pays inside one GPU pool: the
    pool belongs to one DP rank (or one replicated TP group whose Host-KV
    leader owns every row), so two rows loading onto different pools each
    need their own physical copy.

    The identity is the HOST page id, which is what the allocator dedups
    on, so a run here means those rows provably reference one physical
    copy -- not merely equal tokens, which two distinct Host copies can
    also have.

    The view comes from ``_shared_page_identity_sources``, so the runs are
    read from exactly the key space the allocator will dedup on. On a dual
    coordinator that is the PRIMARY pool (the latent region): the
    auxiliary pool shares the same rows page for page, and the charge is
    counted in primary-pool pages, so one pool's identity describes the
    credit for both.
    """
    if kv_engine is None:
        raise ValueError("Decode admission requires kv_engine")
    sources = kv_engine._shared_page_identity_sources(
        ctx, ctx.gpu_kv
    )
    if not sources:
        return {}
    worker_view = sources[0][2]
    mine = []
    for uuid in all_candidates:
        if uuid not in ctx.sched.seq_table.uuid_to_local:
            continue
        seq = ctx.sched.pool.get_sequence(uuid)
        req_pages = int(seq.get_gpu_pages_for_initial_load(
            max_step_tokens=ctx.facts.max_step_tokens,
            crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
        ))
        if req_pages <= 1:
            continue
        mine.append((uuid, seq, req_pages))
    if len(mine) < 2:
        return {}
    host_tables = worker_view.build_page_table(
        [int(seq.global_idx) for _, seq, _ in mine]
    )
    tables: Dict[int, List[int]] = {}
    for (_uuid, seq, req_pages), host_pages in zip(mine, host_tables):
        # Credit only pages that exist, and never the row's whole
        # reservation: one page stays private so no row is charged zero.
        # A Host table shorter than the reservation is named loudly by
        # _host_identity_page_keys at allocation time; admission must not
        # credit pages it cannot see.
        usable = max(0, min(
            seq.current_context_length // ctx.facts.page_size,
            req_pages - 1, len(host_pages),
        ))
        if usable <= 0:
            continue
        tables[int(seq.global_idx)] = [
            int(page) for page in host_pages[:usable]
        ]
    runs = plan_shared_runs(tables)
    local: Dict[str, Tuple[Tuple[int, int], ...]] = {}
    for uuid, seq, _req_pages in mine:
        run = runs.get(int(seq.global_idx))
        if run is None:
            continue
        local[uuid] = ((int(run[0]), int(run[1])),)
    return local


def _gather_decode_shared_prefix_segments(
    ctx, all_candidates: List[str], *, kv_engine: Optional[KVDecodeEntryProtocol] = None
) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """Collect every rank's shared runs so selection stays rank-identical.

    ``select_decode_batch`` is pure and runs on every rank; a rank that
    credited a run its peers did not would admit a different batch and the
    next collective would deadlock. Only an owner can read its rows' Host
    page tables, so the ground truth is gathered rather than re-derived.
    ``all_candidates`` is already rank-uniform (it comes from replicated
    sequence status), so every rank reaches this gather together.
    """
    if not _decode_shared_prefix_credit_enabled(ctx, kv_engine=kv_engine):
        return {}
    local = _local_decode_shared_prefix_runs(ctx, all_candidates, kv_engine=kv_engine)
    if ctx.facts.world_size == 1:
        return local
    if not dist.is_initialized():
        raise RuntimeError(
            "distributed process group is required to gather decode "
            "shared-prefix runs"
        )
    gathered: List[Optional[Dict[str, Tuple[Tuple[int, int], ...]]]] = (
        [None] * ctx.facts.world_size
    )
    dist.all_gather_object(gathered, local)
    merged: Dict[str, Tuple[Tuple[int, int], ...]] = {}
    for part in gathered:
        if part:
            merged.update(part)
    return merged


def _snapshot_free_state_slots(ctx) -> Tuple[int, ...]:
    """Live free recurrent-state slots per capacity group, or ``()`` if none."""
    manager = ctx.sched.trajectories.kda_state_manager()
    if manager is None:
        return ()
    local_free = int(manager.get_stats().num_free_state_items)
    world_size = ctx.facts.world_size
    if world_size == 1:
        per_rank = [local_free]
    else:
        gathered: List[Optional[int]] = [None] * world_size
        dist.all_gather_object(gathered, local_free)
        per_rank = [int(v) for v in gathered]
    group_size = ctx.facts.attn_tp_size
    num_groups = world_size // group_size
    return tuple(
        min(per_rank[g * group_size:(g + 1) * group_size])
        for g in range(num_groups)
    )


def _make_decode_batch_request(
    ctx, all_candidates: List[str], capacity: DecodeCapacitySnapshot,
    max_rank_bsz: int,
    shared_segments: Optional[Dict[str, Tuple[Tuple[int, int], ...]]] = None,
    onhold_uuids: AbstractSet[str] = frozenset(),
    free_state_slots: Tuple[int, ...] = (),
) -> DecodeBatchRequest:
    """Snapshot the candidate metadata `select_decode_batch` consumes.

    Decode context parallel: the sequence-side page numbers are GLOBAL; the
    selector compares them against the group's physical free pages, so each
    is converted to the group's BINDING per-rank demand (rank 0 of the group
    holds the most pages of every sequence). Identity under replicated KV.
    """
    shared_segments = shared_segments or {}
    kv_ownership = getattr(ctx.gpu_kv, "kv_ownership", None)

    def binding_pages(pages: int) -> int:
        return pages_on_rank(
            int(pages), ctx.facts.page_size, kv_ownership, 0
        )

    attn_tp_size = ctx.facts.attn_tp_size
    num_capacity_groups = ctx.facts.world_size // attn_tp_size
    existing_pages = [0] * num_capacity_groups
    existing_sequence_counts = [0] * num_capacity_groups
    for uuid in ctx.sched.pool.get_sequences_by_status(SequenceStatus.IN_DECODE):
        seq = ctx.sched.pool.get_sequence(uuid)
        if attn_tp_size > 1:
            r = seq.decode_dp_group
            if r is None:
                raise ValueError(
                    f"sequence {uuid[:8]} has no decode_dp_group for "
                    f"attn_tp_size={attn_tp_size}"
                )
        else:
            r = seq.assigned_rank
        if not 0 <= r < num_capacity_groups:
            raise ValueError(
                f"sequence {uuid[:8]} has invalid decode capacity group {r}"
            )
        existing_pages[r] += binding_pages(max(0, seq.gpu_pages_allocated))
        existing_sequence_counts[r] += 1

    candidates = []
    for uuid in all_candidates:
        seq = ctx.sched.pool.get_sequence(uuid)
        candidates.append(DecodeCandidate(
            uuid=uuid,
            assigned_rank=seq.assigned_rank,
            global_idx=seq.global_idx,
            req_pages=binding_pages(seq.get_gpu_pages_for_initial_load(
                max_step_tokens=ctx.facts.max_step_tokens,
                crossing_reserve_pages=ctx.facts.crossing_reserve_pages,
            )) + ctx.facts.draft_kv_pages_per_seq,
            decode_dp_group=seq.decode_dp_group,
            shared_prefix_segments=shared_segments.get(uuid, ()),
            is_on_hold=(uuid in onhold_uuids),
        ))
    return DecodeBatchRequest(
        candidates=tuple(candidates),
        total_pages=capacity.total_pages,
        world_size=ctx.facts.world_size,
        max_rank_bsz=max_rank_bsz,
        attn_tp_size=attn_tp_size,
        existing_pages=tuple(existing_pages),
        free_pages=capacity.free_pages,
        existing_sequence_counts=tuple(existing_sequence_counts),
        free_state_slots=free_state_slots,
    )


class DecodeEntry:
    """Stateless: everything it touches comes in through ``select``."""

    def select(self, ctx, max_rank_bsz: int, *, kv_engine: Optional[KVDecodeEntryProtocol] = None) -> List[str]:
        """
        Select sequences for decode phase from PREFILLED sequences.
        Greedily fill the current physical GPU-KV free capacity.
        """
        if kv_engine is None:
            raise ValueError("Decode admission requires kv_engine")
        prefilled_uuids = ctx.sched.pool.get_sequences_by_status(SequenceStatus.PREFILLED)
        onhold_uuids = ctx.sched.pool.get_sequences_by_status(SequenceStatus.ON_HOLD)
        onhold_set = frozenset(onhold_uuids)

        # Combine and sort deterministically: resume ON_HOLD rows (which
        # already hold live recurrent-state slots and partial decode work)
        # before admitting new PREFILLED rows.
        all_candidates = prefilled_uuids + onhold_uuids
        all_candidates.sort(
            key=lambda uuid: (
                0 if uuid in onhold_set else 1,
                ctx.sched.pool.get_sequence(uuid).global_idx,
            )
        )

        # Get a collective live capacity snapshot.  The old implementation used
        # only one rank's total_pages and a metadata-derived resident count, which
        # could admit against stale state or strand a candidate at the 90% guard.
        capacity = kv_engine._snapshot_decode_capacity(ctx)
        if not all_candidates:
            return []

        # Candidate enumeration stays here; pure physical-capacity
        # selection is delegated.
        # Owner-reported shared GPU prefixes, gathered before the pure
        # selection so every rank charges the same marginal cost: rows that
        # reference one Host page get ONE physical GPU page, so charging each
        # row its whole context would bound decode by the logical page sum.
        shared_segments = _gather_decode_shared_prefix_segments(
            ctx, all_candidates, kv_engine=kv_engine
        )
        free_state_slots = _snapshot_free_state_slots(ctx)
        decode_batch = DecodeScheduler.select_decode_batch(
            _make_decode_batch_request(
                ctx, all_candidates, capacity, max_rank_bsz,
                shared_segments=shared_segments,
                onhold_uuids=onhold_set,
                free_state_slots=free_state_slots,
            )
        )

        return decode_batch


def assign_decode_dp_groups(
    uuids,
    pool,
    rank=None,
    world_size=None,
    group_size=None,
    trajectories=None,
    *,
    rank_ctx=None,
    traj_store=None,
    prefix_reuse=None,
    enable_prefix_cache: bool = False,
    debug_values=None,
    get_cost_profile=None,
    page_tokens: Optional[int] = None,
    chunk_tokens: Optional[int] = None,
    session_residency=None,
    prefix_enabled=False,
    packing_mode=None,
    pack_for_sharing=None,
):
    """Assign ungrouped rows before prefill, preserving eviction and trajectory affinity."""
    resolved_rank = rank if rank is not None else rank_ctx.rank
    resolved_world_size = world_size if world_size is not None else rank_ctx.world_size
    resolved_group_size = (
        group_size if group_size is not None else rank_ctx.decode_group_size
    )
    resolved_traj = traj_store if traj_store is not None else trajectories

    G = resolved_group_size
    if G <= 1 or not uuids:
        return
    # With disjoint prefill, the rank packer already placed every prompt.
    # Its enclosing decode group owns the physical pages and the query
    # slots. An independent second placement could strand the writer.
    if rank_ctx is not None and getattr(rank_ctx, "cross_group_prefill", False):
        for uuid in uuids:
            seq = pool.get_sequence(uuid)
            if seq is None:
                continue
            assigned = seq.assigned_rank
            if assigned is None or not 0 <= assigned < resolved_world_size:
                raise ValueError(f"sequence {uuid} has invalid prefill rank {assigned}")
            group = assigned // G
            if seq.decode_dp_group is None:
                if seq.evicted_from_dp_group not in (None, group):
                    raise RuntimeError(f"sequence {uuid} lost its evicted decode group")
                seq.assign_decode_group(group)
            elif seq.decode_dp_group != group:
                raise RuntimeError(f"sequence {uuid} changed its assigned decode group")
        return
    from batchgen.distributed.decode_dp_group import (
        assign_decode_dp_groups as balance_groups,
        count_rows_per_group,
        format_decode_group_plan_line,
        num_decode_dp_groups,
    )
    num_dp = num_decode_dp_groups(resolved_world_size, G)
    # Free and byte-identical whenever no session map exists, which is
    # every run that never turned the trajectory flag on.
    if session_residency is not None:
        residency = session_residency(uuids, num_groups=num_dp)
    elif resolved_traj is not None and resolved_traj.trajectory_session_groups:
        residency = resolved_traj.session_residency(
            uuids,
            num_groups=num_dp,
            enable_prefix_cache=bool(enable_prefix_cache),
            global_batch=pool,
            rank_ctx=rank_ctx,
            prefix_reuse=prefix_reuse,
            debug_values=debug_values,
            rank=resolved_rank,
        )
    else:
        residency = {}
    prior = [0.0] * num_dp
    to_assign = set(uuids)
    for seq in pool:
        if seq.uuid in to_assign or seq.decode_dp_group is None:
            continue
        L = getattr(seq, "prompt_length", 0) or 0
        prior[seq.decode_dp_group] += float(L) * float(L)
    lengths, seqs = [], []
    for uuid in uuids:
        seq = pool.get_sequence(uuid)
        # Idempotent: only FIRST entry (PREFILLED->IN_DECODE). A re-entry
        # (ON_HOLD->IN_DECODE) keeps its group — its head-sharded KDA state
        # already lives on that group's ranks, so re-grouping would strand it.
        if seq is None or seq.decode_dp_group is not None:
            continue
        lengths.append(getattr(seq, "prompt_length", 0) or 0)
        seqs.append(seq)
    if not seqs:
        return
    is_prefix_enabled = (
        prefix_enabled() if callable(prefix_enabled) else bool(prefix_enabled)
    )
    is_packing_mode = (
        packing_mode(seqs) if callable(packing_mode) else bool(packing_mode)
    )
    if (
        num_dp > 1
        and (
            residency
            or (is_prefix_enabled and is_packing_mode)
        )
    ):
        if residency:
            seqs.sort(key=lambda seq: seq.uuid)
        placement = "packer"
        if pack_for_sharing is not None:
            groups = pack_for_sharing(seqs, num_dp, residency)
        else:
            from batchgen.worker.admission.intake import IntakePolicy

            profile = get_cost_profile(seqs) if callable(get_cost_profile) else get_cost_profile
            groups = IntakePolicy.pack_decode_dp_groups_for_sharing(
                None,
                seqs,
                num_dp,
                residency,
                profile=profile,
                page_tokens=page_tokens,
                chunk_tokens=chunk_tokens,
                pool=pool,
                traj_store=resolved_traj,
                prefix_reuse=prefix_reuse,
            )
    else:
        placement = "l2"
        # An evicted re-entry returns to the group it decoded on: its
        # decoded suffix lives only in that group's node's trajectory book.
        # It loads that group like any grouped sequence; the rest balance.
        groups = [seq.evicted_from_dp_group for seq in seqs]
        fresh = [i for i, g in enumerate(groups) if g is None]
        for i, g in enumerate(groups):
            if g is not None:
                prior[g] += float(lengths[i]) * float(lengths[i])
        placed = balance_groups(
            [lengths[i] for i in fresh], num_dp, prior_load=prior
        )
        for i, g in zip(fresh, placed):
            groups[i] = g
    for seq, g in zip(seqs, groups):
        # Grouped again: the eviction record has served its purpose, and
        # a later eviction records the then-current group afresh.
        seq.assign_decode_group(g)
    if resolved_rank == 0:
        # Rows per group after this stamp: the rows just placed and every
        # grouped row still to decode. The fullest group sets the decode
        # graph bucket, so equal totals can decode on different buckets.
        logging.info(format_decode_group_plan_line(
            placement,
            count_rows_per_group(groups, num_dp),
            count_rows_per_group(
                (other.decode_dp_group for other in pool
                 if other.status != SequenceStatus.COMPLETED),
                num_dp,
            ),
        ))
    for uuid in sorted(residency):
        owner, boundary = residency[uuid]
        seq = pool.get_sequence(uuid)
        honored = seq.decode_dp_group == owner
        resolved_traj.trajectory_session_groups.record_pin(placed_on_owner=honored)
        logging.info(
            "[TRAJECTORY_FRONTIER] Rank %s sequence %s owner_group=%s "
            "placed_group=%s boundary=%s honored_on_owner=%s placed_offgroup=%s",
            resolved_rank, seq.uuid, owner, seq.decode_dp_group, boundary,
            honored, not honored,
        )


def check_decode_dp_group_plan_identical(
    uuids,
    pool,
    rank=None,
    world_size=None,
    group_size=None,
    device=None,
    collective=None,
    *,
    rank_ctx=None,
):
    """Check replicated serve-group assignments before any group binds its rows."""
    resolved_rank = rank if rank is not None else rank_ctx.rank
    resolved_world_size = world_size if world_size is not None else rank_ctx.world_size
    resolved_group_size = (
        group_size if group_size is not None else rank_ctx.decode_group_size
    )
    resolved_collective = collective if collective is not None else dist

    if resolved_group_size <= 1 or resolved_world_size <= 1:
        return
    from batchgen.distributed.decode_dp_group import (
        decode_group_plan_digest,
        first_group_disagreement,
    )

    pairs = []
    for uuid in uuids:
        seq = pool.get_sequence(uuid)
        if seq is None:
            continue
        pairs.append((int(seq.global_idx), seq.decode_dp_group))
    pairs.sort(key=lambda item: item[0])
    check = torch.tensor(
        [decode_group_plan_digest(pairs), len(pairs)],
        dtype=torch.int64, device=device,
    )
    gathered = [torch.zeros_like(check) for _ in range(resolved_world_size)]
    resolved_collective.all_gather(gathered, check)
    # This rank's own digest joins the comparison explicitly rather than
    # through ``gathered[rank]``: the check must hold on what this
    # rank actually stamped, not on the slot the collective happened to
    # fill for it.
    digests = {int(item[0].item()) for item in gathered}
    digests.add(int(check[0].item()))
    if len(digests) == 1:
        return
    counts = {int(item[1].item()) for item in gathered}
    counts.add(len(pairs))
    named = None
    if len(counts) == 1:
        # Same sequences everywhere, so the group vectors are comparable
        # column by column. Every rank reaches this second collective: they
        # all saw the same differing digests.
        groups = torch.tensor(
            [-1 if group is None else int(group) for _, group in pairs],
            dtype=torch.int64, device=device,
        )
        views = [torch.zeros_like(groups) for _ in range(resolved_world_size)]
        resolved_collective.all_gather(views, groups)
        named = first_group_disagreement(
            [global_idx for global_idx, _ in pairs],
            # This rank's own vector is compared explicitly, for the same
            # reason its digest is.
            [groups.tolist()] + [view.tolist() for view in views],
        )
    raise RuntimeError(
        "decode serve-group map diverged across ranks: rank "
        f"{resolved_rank} digest {int(check[0].item())} over {len(pairs)} "
        f"sequences; per-rank sequence counts {sorted(counts)}"
        + (
            f"; first disagreement global_idx={named[0]} "
            f"groups_by_rank={named[1]}" if named is not None else ""
        )
    )
