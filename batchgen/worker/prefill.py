"""Responsibility: Select prefill waves within per-node host KV budgets.
Owns: Page accounting, candidate ordering and progress checks.
Depends on: Candidate snapshots and per-node capacity totals.
Out of scope: Cross-rank collection and allocation of host pages.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Pure host-KV-capacity-bounded prefill wave selection and wave cap records.',
    "state_lifetime": 'stateless',
    "owned_mutable_state": (),
    "allowed_collaborators": ('batchgen.contracts.decode_step', 'batchgen.worker.shared_prefix_charge'),
}

import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from batchgen.worker.shared_prefix_charge import (
    SharedPrefixLedger,
    segments_from_pairs,
)


def host_kv_eviction_enabled(host_kv_chunk_size: int) -> bool:
	"""Return whether bounded chunked host-KV mode requires re-entry."""
	return int(host_kv_chunk_size) > 0


def compute_prefill_host_reservation(
    *,
    prompt_length: int,
    kv_token_budget: int,
    page_size: int,
    chunk_size: int,
    max_step_tokens: int = 1,
    crossing_reserve_pages: int = 0,
) -> Tuple[int, int]:
	"""Return ``(pages, rounded_tokens)`` for one prefill reservation.

	The selector and the worker allocator must use the same reservation
	formula.  Keeping the arithmetic here makes the capacity snapshot and the
	actual allocation one contract instead of two copies that can drift.
	"""
	if prompt_length < 0:
		raise ValueError("prompt_length must be >= 0")
	if kv_token_budget <= 0:
		raise ValueError("kv_token_budget must be > 0")
	if page_size <= 0:
		raise ValueError("page_size must be > 0")
	if chunk_size < 0:
		raise ValueError("chunk_size must be >= 0")

	# GPU admission and host reservations share the same exact write endpoint.
	from batchgen.contracts.decode_step import DecodeAdmissionConfig
	gpu_initial_pages = DecodeAdmissionConfig(
		page_size, max_step_tokens, crossing_reserve_pages
	).initial_pages(prompt_length + 1, kv_token_budget)
	capacity = min(
		max(prompt_length + chunk_size, gpu_initial_pages * page_size),
		kv_token_budget,
	)
	pages = (capacity + page_size - 1) // page_size
	return pages, pages * page_size


# host_owned_pages_after_sharing lives in batchgen.sequence now: the
# HOST_OWNED_PAGE invariant guards a SequenceEntry scalar, and the owner's
# SequenceEntry.share_owned_pages enforces it there (the cross-cutting layer
# may not import worker modules).  Re-exported here for the existing callers.
from batchgen.sequence import (  # noqa: F401
	host_owned_pages_after_sharing as host_owned_pages_after_sharing,
)


@dataclass(frozen=True)
class PrefillCandidate:
    """A sequence eligible for prefill admission (EVICTED or QUEUEING).

    ``is_evicted`` selects the priority group: evicted sequences are
    admitted first (ordered by most-decoded-first to minimise wasted
    recompute), then queueing sequences (ordered by ``prefill_order``,
    defaulting to arrival ``global_idx``).
    """

    uuid: str
    assigned_rank: int
    node_id: int
    is_evicted: bool
    global_idx: int
    total_decoded_before_eviction: int
    prompt_length: int
    kv_token_budget: int
    page_size: int
    # TP attention can replicate one sequence's host KV allocation on every
    # rank in its serve group.  The node-level allocator therefore consumes
    # this many copies of ``req_pages`` for one admitted sequence.
    host_kv_replication_factor: int = 1
    # Read-only prefix estimate used only when physical free pages cannot
    # admit any candidate. Attached pages already occupy the Host pool.
    cached_prefix_pages: int = 0
    # Queueing admission order. ``None`` means "use ``global_idx``" (arrival).
    # The worker stamps it so prompts sharing a prefix stay adjacent and land
    # in one wave, instead of being split by a capacity cut and recomputing
    # their shared prefix.
    prefill_order: Optional[int] = None
    # ``(segment_key, pages)`` runs this candidate reads from a copy SHARED
    # with other candidates of the same wave, outermost first. The reservation
    # plan allocates one Host copy per pooled segment and every member attaches
    # that copy (``_prefill_pool_segment_host_pages`` plus per-member private
    # remainders), so charging each row the whole prompt bounds the wave by the
    # logical page sum instead of the physical one. Empty means "charge this
    # row in full", which is every non-pooled caller.
    shared_prefix_segments: Tuple[Tuple[int, int], ...] = ()
    # Tokens this candidate's prefill computes (clause C7): its prompt minus
    # the prefix restored from cache. ``None`` means the whole prompt. A
    # prefix shared with an earlier candidate of the same attention group in this
    # wave is credited by the walk (``shared_prefix_segments``), not here.
    computed_tokens: Optional[int] = None
    # The candidate must run on ``assigned_rank``: an EVICTED re-entry, or any
    # sequence whose state already lives on that rank. Read only under
    # ``PrefillSelectionRequest.free_rank_placement``; a candidate that is not
    # pinned there takes whichever rank the wave's placement gives it.
    rank_pinned: bool = False


@dataclass(frozen=True)
class PrefillSelectionRequest:
    """Frozen snapshot for ``select_prefill_batch``.

    ``per_node_host_free`` is indexed by node id (gathered across ranks).
    """

    candidates: Tuple[PrefillCandidate, ...]
    per_node_host_free: Tuple[int, ...]
    chunk_size: int
    num_nodes: int
    gpus_per_node: int
    max_step_tokens: int = 1
    crossing_reserve_pages: int = 0
    # Persistent model state is a separate constraint from the token cap.
    # KDA keeps one state slot for a sequence until completion/eviction.
    # Free capacity can differ after prior work, so carry the gathered
    # rank/node vectors rather than one caller-local scalar.
    per_rank_sequence_free: Optional[Tuple[int, ...]] = None
    per_node_sequence_free: Optional[Tuple[int, ...]] = None
    # Retained prefix pages a node can reclaim right now (resident, no
    # attachment, no pending load), indexed by node id. They join the host
    # budget because a retained prefix either gets attached -- dropping demand
    # and supply by the same page count -- or stays evictable for the
    # reserve-time reclaim. ``None`` means "do not count them" and keeps every
    # non-prefix caller on physical free pages alone.
    per_node_host_reclaimable: Optional[Tuple[int, ...]] = None
    # Host pages ONE sequence's per-sequence KDA state record reserves at
    # admission (方案甲), in the SAME combined host budget as KV. A model
    # constant at fixed unit count; exactly 0 for a model without recurrent
    # state. Never shared between sequences, so the shared-prefix ledger
    # must not discount it.
    kda_record_pages: int = 0
    # Clause C7: the planner's compute-token budget of ONE prefill attention
    # group for one wave (N x the per-micro-batch token cap; the group's ranks
    # share one micro-batch plan). A candidate that would take its group past
    # the budget is skipped for this wave, like a row that does not fit the
    # Host pages; a group's first candidate is always taken (an oversized
    # prompt is split into micro-batches, never starved). ``None`` sets no
    # wave budget, which only capacity unit tests use; the engine always
    # passes one.
    group_compute_token_budget: Optional[int] = None
    # Ranks in one prefill attention group: a candidate belongs to group
    # ``assigned_rank // prefill_attn_group_size``.
    prefill_attn_group_size: int = 1
    decode_attn_group_size: int = 1
    # Single-node DP prefill whose ranks all belong to ONE decode group: a
    # candidate that is not ``rank_pinned`` has no rank yet, because the wave
    # places it after selection (``rank_packing.pack_wave_ranks`` with
    # per-rank item caps). Such a candidate is admitted against the WAVE's
    # aggregates -- every prefill group's compute-token budget together and
    # every rank's free sequence slots together -- instead of against the
    # rank it happened to be stamped with at admission. Pinned candidates keep
    # their rank's own limits. See ``_admit``.
    free_rank_placement: bool = False
    # True when at least one sequence is already buffered for decode
    # (PREFILLED, ON_HOLD, or IN_DECODE) across any rank. Guarantees strict
    # deadlock-freedom when deferring an undersized host_kv_pages tail wave
    # into decode so decode frees Host KV pages before streaming full weights.
    has_buffered_decode_work: bool = False
    # Total Host KV page capacity per node when known. Used to bound the
    # undersized-wave deferral threshold by what an empty Host KV pool can
    # actually admit for these candidates, so short prompts with large
    # per-sequence reservations cannot defer forever against an unachievable
    # token-budget floor.
    per_node_host_total: Optional[Tuple[int, ...]] = None


# Binding-cap names (design-contract clause C7): the quantity that stopped
# wave formation from taking the next candidate, recorded once per wave by
# the worker. One name per actual exit path -- the three ``_admit`` skip
# branches (token budget, sequence slots, host pages), the
# exhausted-candidates walk, and the two selected-nothing early exits of
# ``_prepare_prefill_batch``.
PREFILL_CAP_HOST_KV_PAGES = "host_kv_pages"
# The attention group's wave compute-token budget was full: the clause's intended
# binding cap in a correctly planned configuration.
PREFILL_CAP_TOKEN_BUDGET = "token_budget"
PREFILL_CAP_SEQUENCE_SLOTS = "sequence_slots"
# The wave admitted every candidate offered. Not a cap at all; named so a
# run summary can tell "took everything" from every capacity verdict.
PREFILL_CAP_ALL_CANDIDATES_ADMITTED = "all_candidates_admitted"
# Wave formation ran with no QUEUEING or EVICTED candidate: the scheduling
# pool offered this wave nothing.
PREFILL_CAP_SCHEDULING_POOL_EMPTY = "scheduling_pool_empty"
# The wave selected nothing because oversized QUEUEING requests were failed
# on the per-request error channel and the candidate set changed under the
# snapshot (``_reject_unsatisfiable_prefill_requests``). Not a capacity
# verdict; the next scheduler iteration rebuilds the wave.
PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED = "oversized_requests_rejected"


@dataclass(frozen=True)
class PrefillWaveCapRecord:
    """Why one prefill wave stopped taking the next candidate (clause C7).

    Produced by the selection walk itself at wave formation -- each cap name
    corresponds to one actual exit path, never re-derived from logs.
    Observability only: no admission decision reads it.

    ``first_blocked_*`` describe the FIRST candidate (priority order) the
    binding cap refused: what it needed (Host pages for
    ``host_kv_pages``, one slot for ``sequence_slots``) and the capacity the
    refusal saw (``available``). They stay ``None``/-1 for the exhausted
    cases, where nothing was refused.
    """

    cap: str
    candidates_offered: int
    candidates_admitted: int
    # Sum of ``prompt_length`` over the admitted candidates (full prompts;
    # cached prefix tokens are not subtracted here).
    admitted_prompt_tokens: int
    first_blocked_uuid: Optional[str] = None
    first_blocked_node: int = -1
    first_blocked_needed: int = -1
    first_blocked_available: int = -1

    def describe(self) -> str:
        """One-line summary, used verbatim in the per-wave log line."""
        text = (
            f"{self.cap} (admitted={self.candidates_admitted}/"
            f"{self.candidates_offered}, "
            f"admitted_prompt_tokens={self.admitted_prompt_tokens})"
        )
        if self.first_blocked_uuid is not None:
            text += (
                f"; first blocked seq {self.first_blocked_uuid[:8]} on node "
                f"{self.first_blocked_node}: needed={self.first_blocked_needed}, "
                f"available={self.first_blocked_available}"
            )
        return text


# Minimum shared-prefix fraction of a candidate's prompt (1 / 4 = 25%) for a
# prefix segment to qualify as an atomic family key in
# ``_balance_free_grouped_wave``. Excludes incidental boilerplate headers so
# distinct long prompts are never dropped as an incomplete family.
_ATOMIC_PREFIX_MIN_PROMPT_RATIO_DENOM = 4


@dataclass(frozen=True)
class PrefillWaveSelection:
    """``select_prefill_wave`` result: admitted uuids plus the cap record."""

    admitted_uuids: Tuple[str, ...]
    cap_record: PrefillWaveCapRecord
    deferred_undersized_host_kv_wave: bool = False
    deferred_admitted_count: int = 0
    deferred_admitted_prompt_tokens: int = 0
    deferred_threshold: Optional[int] = None


def free_placement_rank_caps(
    per_rank_sequence_free: Optional[Sequence[int]],
    pinned_ranks: Sequence[int],
) -> Optional[Tuple[int, ...]]:
    """Per-rank item caps for placing a free-placement wave's free members.

    ``per_rank_sequence_free`` is the slot vector the wave was selected with
    and ``pinned_ranks`` holds the rank of every pinned member the wave
    admitted. What is left on each rank is what the placement may give that
    rank (``pack_wave_ranks(max_items_per_rank=...)``). ``_admit`` admitted
    no more free members than these caps sum to, so the placement is always
    feasible. ``None`` (no slot limit) stays ``None``.
    """
    if per_rank_sequence_free is None:
        return None
    caps = [int(value) for value in per_rank_sequence_free]
    for rank in pinned_ranks:
        if not 0 <= int(rank) < len(caps):
            raise ValueError(f"pinned rank {rank} outside {len(caps)} ranks")
        caps[int(rank)] -= 1
    if any(value < 0 for value in caps):
        raise ValueError(
            f"pinned members exceed per-rank sequence slots: free="
            f"{list(per_rank_sequence_free)}, pinned={sorted(pinned_ranks)}"
        )
    return tuple(caps)


def record_prefill_binding_cap(
    *, wave_ordinal: int, binding_cap_counts: Dict[str, int], rank: int,
    record: PrefillWaveCapRecord,
) -> int:
    """Record one wave's binding cap: a cumulative counter and ONE log line.

    Design-contract clause C7 (gate ``c7-binding-cap-recorded``): every
    prefill wave records the quantity that stopped it from taking the next
    candidate. The record is produced by the selection's own exit path at
    wave formation (``PrefillScheduler._admit`` / the engine's
    ``_prepare_prefill_batch`` early exits), never re-derived from logs.
    Observability only: nothing reads the counter or the ordinal back into
    admission.

    ``wave_ordinal`` numbers wave formations; ``binding_cap_counts`` counts
    waves per cap name in place on every rank. The caller returns the updated
    ordinal in its outcome and the worker applies it, remaining the only
    writer of its attributes. The line is logged once, on rank 0, like the
    other per-wave admission lines.
    """
    wave_ordinal += 1
    binding_cap_counts[record.cap] = binding_cap_counts.get(record.cap, 0) + 1
    if rank == 0:
        logging.info(
            "[PREFILL] Wave %d binding cap: %s",
            wave_ordinal,
            record.describe(),
        )
    return wave_ordinal


class PrefillScheduler:
    """Prefill admission decision — pure, deterministic across ranks."""

    @staticmethod
    def required_host_pages(
        candidate: PrefillCandidate, req: PrefillSelectionRequest
    ) -> int:
        """Return the same initial Host-KV reservation used by admission.

        Delegates to ``compute_prefill_host_reservation`` so the selector and
        the worker allocator stay one formula, then discounts pages already
        resident in the prefix cache and multiplies the node replication
        factor.
        """
        pages_per_replica, _ = compute_prefill_host_reservation(
            prompt_length=candidate.prompt_length,
            kv_token_budget=candidate.kv_token_budget,
            page_size=candidate.page_size,
            chunk_size=req.chunk_size,
            max_step_tokens=req.max_step_tokens,
            crossing_reserve_pages=req.crossing_reserve_pages,
        )
        if not 0 <= candidate.cached_prefix_pages <= pages_per_replica:
            raise ValueError(
                f"candidate {candidate.uuid} has invalid cached_prefix_pages="
                f"{candidate.cached_prefix_pages} for reservation {pages_per_replica}"
            )
        # The per-sequence KDA record is reserved once per sequence in the
        # same host budget (方案甲): it joins the standalone cost here, so
        # the "can this ever fit" rejection, the reclaim target and the
        # blocker text all see it.
        return (
            pages_per_replica - candidate.cached_prefix_pages
        ) * candidate.host_kv_replication_factor + int(req.kda_record_pages)

    @staticmethod
    def marginal_host_pages(
        candidate: PrefillCandidate,
        req: PrefillSelectionRequest,
        ledger: SharedPrefixLedger,
    ) -> int:
        """Host pages this candidate costs GIVEN what the node already holds.

        ``required_host_pages`` is the standalone cost -- what the candidate
        needs when nothing of its prompt is in the pool.  It stays the number
        the "can this ever fit?" rejection, the reclaim target and the blocker
        text use, because each of those asks about the candidate alone.

        Admission asks a different question: what does ADDING this row cost a
        node that may already hold its shared prefix?  The first row of a
        distinct shared prefix pays prefix + tail; a later row of the same
        prefix pays only its tail, because the reservation plan gives the wave
        one Host copy of that prefix and attaches it to every member.  Charging
        the marginal cost is what lets prefix sharing raise admitted
        concurrency instead of only saving compute.

        Never zero: the ledger floors the charge at one page, so a prompt that
        is shared end to end still pays for the private page holding the token
        it produces logits for.
        """
        standalone = PrefillScheduler.required_host_pages(candidate, req)
        if not candidate.shared_prefix_segments:
            return standalone
        # The KDA record is per sequence, never shared: it stays OUTSIDE the
        # shared-prefix ledger preview and is re-added to the marginal cost.
        record_pages = int(req.kda_record_pages)
        factor = candidate.host_kv_replication_factor
        per_replica = (standalone - record_pages) // factor
        if per_replica <= 0:
            # The cross-wave estimate already discounted the whole
            # reservation; there is nothing left for sharing to credit.
            return standalone
        result = ledger.preview(
            total_pages=per_replica,
            segments=segments_from_pairs(candidate.shared_prefix_segments),
        )
        return result.marginal_pages * factor + record_pages

    @staticmethod
    def wave_computed_tokens(candidate: PrefillCandidate, group_segments) -> int:
        """Tokens ``candidate`` adds to its attention group's wave (clause C7).

        Its computed tokens (prompt minus the cached prefix), less the shared
        prefix segments its group already computes in this wave: a prefix
        shared inside the wave counts once. Never below one token, the row's
        own last position.
        """
        computed = (
            candidate.prompt_length
            if candidate.computed_tokens is None
            else int(candidate.computed_tokens)
        )
        if not 0 <= computed <= candidate.prompt_length:
            raise ValueError(
                f"candidate {candidate.uuid} has computed_tokens={computed} "
                f"outside [0, {candidate.prompt_length}]")
        shared = sum(
            int(pages) * int(candidate.page_size)
            for key, pages in candidate.shared_prefix_segments
            if key in group_segments
        )
        return max(1, computed - shared)

    @staticmethod
    def select_prefill_batch(req: PrefillSelectionRequest) -> List[str]:
        """Select which candidate sequences to prefill, bounded by host KV.

        Priority order: EVICTED sequences first (most decoded → least
        wasted recompute, ``global_idx`` tie-break), then QUEUEING (by
        ``prefill_order`` where set, else arrival ``global_idx``, with
        ``global_idx`` as tie-break). Each candidate is admitted iff its
        node still has room for its initial page reservation.

        Initial reservation (matches the worker's dynamic host-KV sizing):
        ``max(prompt_length + chunk_size, gpu_initial_tokens)`` capped at
        ``kv_token_budget``, rounded up to whole pages — where
        ``gpu_initial_tokens`` covers ``prompt_length + 1`` plus the GPU
        page buffer. No safety margin: selection and allocation use the
        same formula by design.

        Pure: reads only the candidate snapshots + per-node free pages.
        The NCCL gather and the ``global_batch`` enumeration stay on the
        worker. Deterministic across ranks (stable sort keys), so every
        rank produces the identical batch without communication.
        """
        return list(
            PrefillScheduler.select_prefill_wave(req).admitted_uuids
        )

    @staticmethod
    def host_kv_tail_deferral_token_threshold(
        group_compute_token_budget: Optional[int],
    ) -> Optional[int]:
        """Return the minimum prompt-token floor for a host_kv_pages tail wave."""
        if (
            group_compute_token_budget is None
            or int(group_compute_token_budget) <= 0
        ):
            return None
        return max(1, int(group_compute_token_budget) // 4)

    @staticmethod
    def defer_undersized_host_kv_wave(
        wave_selection: PrefillWaveSelection,
        req: PrefillSelectionRequest,
    ) -> PrefillWaveSelection:
        """Defer an undersized ``host_kv_pages`` tail wave into decode.

        Only triggers when ALL invariants hold:
        1. ``cap_record.cap == PREFILL_CAP_HOST_KV_PAGES`` (Host KV is the
           binding cap and unadmitted candidates remain),
        2. ``req.has_buffered_decode_work`` is True (strict deadlock-freedom:
           decode has buffered work that will run and release Host KV pages),
        3. ``req.group_compute_token_budget`` is positive,
        4. the wave is non-empty and its ``admitted_prompt_tokens`` falls below
           ``effective_threshold``, where ``effective_threshold`` is
           ``max(1, group_compute_token_budget // 4)`` capped at half the
           prompt tokens an empty Host KV pool (``per_node_host_total``) could
           admit for the same candidates, and
        5. waiting for an empty Host KV pool would admit strictly more prompt
           tokens than the current wave.
        """
        cap_record = wave_selection.cap_record
        threshold = PrefillScheduler.host_kv_tail_deferral_token_threshold(
            req.group_compute_token_budget
        )
        if (
            cap_record.cap == PREFILL_CAP_HOST_KV_PAGES
            and req.has_buffered_decode_work
            and threshold is not None
            and wave_selection.admitted_uuids
            and cap_record.admitted_prompt_tokens < threshold
        ):
            effective_threshold = threshold
            if req.per_node_host_total is not None:
                if len(req.per_node_host_total) != req.num_nodes:
                    raise ValueError(
                        "per_node_host_total must have one value per node"
                    )
                if all(int(total) > 0 for total in req.per_node_host_total):
                    full_req = replace(
                        req,
                        per_node_host_free=tuple(
                            int(total) for total in req.per_node_host_total
                        ),
                        per_node_host_reclaimable=None,
                    )
                    _, full_cap = PrefillScheduler._admit(
                        full_req, bound_by_host_pages=True
                    )
                    if (
                        full_cap.admitted_prompt_tokens
                        <= cap_record.admitted_prompt_tokens
                    ):
                        return wave_selection
                    effective_threshold = min(
                        threshold,
                        max(1, full_cap.admitted_prompt_tokens // 2),
                    )
                    if cap_record.admitted_prompt_tokens >= effective_threshold:
                        return wave_selection
            deferred_count = len(wave_selection.admitted_uuids)
            deferred_tokens = cap_record.admitted_prompt_tokens
            deferred_record = PrefillWaveCapRecord(
                cap=cap_record.cap,
                candidates_offered=cap_record.candidates_offered,
                candidates_admitted=0,
                admitted_prompt_tokens=0,
                first_blocked_uuid=cap_record.first_blocked_uuid,
                first_blocked_node=cap_record.first_blocked_node,
                first_blocked_needed=cap_record.first_blocked_needed,
                first_blocked_available=cap_record.first_blocked_available,
            )
            return PrefillWaveSelection(
                admitted_uuids=(),
                cap_record=deferred_record,
                deferred_undersized_host_kv_wave=True,
                deferred_admitted_count=deferred_count,
                deferred_admitted_prompt_tokens=deferred_tokens,
                deferred_threshold=effective_threshold,
            )
        return wave_selection

    @staticmethod
    def select_prefill_wave(
        req: PrefillSelectionRequest,
    ) -> PrefillWaveSelection:
        """``select_prefill_batch`` plus the wave's binding-cap record.

        Same walk, same admitted set: the record (clause C7) is produced by
        the walk's own exit paths, so the caller that logs the wave takes
        this entry and callers that only need the uuids keep
        ``select_prefill_batch``.
        """
        admitted, cap_record = PrefillScheduler._admit(
            req, bound_by_host_pages=True
        )
        selection = PrefillWaveSelection(
            admitted_uuids=tuple(candidate.uuid for candidate in admitted),
            cap_record=cap_record,
        )
        return PrefillScheduler.defer_undersized_host_kv_wave(selection, req)

    @staticmethod
    def slot_admissible_candidates(
        req: PrefillSelectionRequest,
    ) -> List[PrefillCandidate]:
        """Candidates the persistent sequence-slot limits alone would admit.

        The same priority walk as ``select_prefill_batch`` with the Host-page
        bound lifted, so the result is exactly the set a fully reclaimed Host
        pool could admit right now. Without slot limits it is every candidate.
        Admission reclaim targets this set: Host pages reclaimed for a
        candidate that has no free KDA slot would buy nothing, and a model
        with slot limits is not exempt from reclaim (a full pool of retained
        prefixes otherwise starves admission forever).
        """
        return PrefillScheduler._admit(req, bound_by_host_pages=False)[0]

    @staticmethod
    def _admit(
        req: PrefillSelectionRequest, *, bound_by_host_pages: bool
    ) -> Tuple[List[PrefillCandidate], PrefillWaveCapRecord]:
        evicted = [c for c in req.candidates if c.is_evicted]
        queueing = [c for c in req.candidates if not c.is_evicted]
        evicted.sort(key=lambda c: (-c.total_decoded_before_eviction, c.global_idx))
        queueing.sort(
            key=lambda c: (
                c.global_idx if c.prefill_order is None else c.prefill_order,
                c.global_idx,
            )
        )
        all_candidates = evicted + queueing
        if not all_candidates:
            return [], PrefillWaveCapRecord(
                cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
                candidates_offered=0,
                candidates_admitted=0,
                admitted_prompt_tokens=0,
            )

        if (
            req.per_rank_sequence_free is not None
            and req.per_node_sequence_free is not None
        ):
            raise ValueError(
                "prefill sequence capacity must be scoped to rank or node, "
                "not both"
            )
        if req.per_rank_sequence_free is not None:
            if len(req.per_rank_sequence_free) == 0:
                raise ValueError("per_rank_sequence_free must not be empty")
            if any(value < 0 for value in req.per_rank_sequence_free):
                raise ValueError("per_rank_sequence_free values must be >= 0")
        if req.per_node_sequence_free is not None:
            if len(req.per_node_sequence_free) != req.num_nodes:
                raise ValueError(
                    "per_node_sequence_free must have one value per node"
                )
            if any(value < 0 for value in req.per_node_sequence_free):
                raise ValueError("per_node_sequence_free values must be >= 0")
        if req.per_node_host_reclaimable is not None:
            if len(req.per_node_host_reclaimable) != req.num_nodes:
                raise ValueError(
                    "per_node_host_reclaimable must have one value per node"
                )
            if any(value < 0 for value in req.per_node_host_reclaimable):
                raise ValueError(
                    "per_node_host_reclaimable values must be >= 0"
                )

        per_node_effective_free = list(req.per_node_host_free)
        if bound_by_host_pages and req.per_node_host_reclaimable is not None:
            per_node_effective_free = [
                free + reclaimable
                for free, reclaimable in zip(
                    per_node_effective_free, req.per_node_host_reclaimable
                )
            ]
        node_pages_used = [0] * req.num_nodes
        slots_used: dict[int, int] = {}
        node_sequences_used = [0] * req.num_nodes
        admitted: List[PrefillCandidate] = []
        # Clause C7: the FIRST candidate (priority order) a capacity refused,
        # as ``(cap_name, candidate, needed, available)``. Each assignment
        # sits on the exit path it names, so the binding cap is the walk's own
        # verdict, never re-derived. Later refusals do not overwrite it: the
        # binding cap is the quantity that stopped the wave from taking the
        # NEXT candidate.
        first_blocked: Optional[Tuple[str, PrefillCandidate, int, int]] = None
        # Host capacity is per node. When a decode group contains independent
        # prefill pools, even identical segments use separate physical pages.
        cross_group = req.prefill_attn_group_size < req.decode_attn_group_size
        prefix_ledgers = defaultdict(SharedPrefixLedger)
        budget = req.group_compute_token_budget
        if budget is not None and int(budget) <= 0:
            raise ValueError(
                f"group_compute_token_budget must be > 0, got {budget}")
        if int(req.prefill_attn_group_size) <= 0:
            raise ValueError(
                f"prefill_attn_group_size must be > 0, got {req.prefill_attn_group_size}")
        # A rank-scoped recurrent slot must be available on every rank that
        # executes the sequence. Node-scoped decode limits stay node-scoped.
        slot_width = req.prefill_attn_group_size if cross_group else 1
        slots_free = req.per_rank_sequence_free
        if slots_free is not None and slot_width > 1:
            if len(slots_free) % slot_width:
                raise ValueError("incomplete prefill group in per_rank_sequence_free")
            slots_free = tuple(
                min(slots_free[i:i + slot_width]) for i in range(0, len(slots_free), slot_width)
            )
        # Clause C7: computed tokens taken per attention group, and the shared
        # prefix segments that group already computes in this wave (counted
        # once, at the first candidate that brings them).
        group_tokens_used: dict[int, int] = {}
        group_segments: dict[int, set] = {}
        # ``free_rank_placement``: a free candidate has no rank until the wave
        # is placed, so it is admitted against wave-wide aggregates. They are
        # exactly what the placement can honour: it packs with per-rank item
        # caps that sum to the slots left after the pinned candidates, and it
        # balances computed tokens across every prefill group.
        free_mode = bool(req.free_rank_placement)
        if free_mode:
            if req.num_nodes != 1:
                raise ValueError("free_rank_placement needs a single node")
            if int(req.prefill_attn_group_size) != 1:
                raise ValueError("free_rank_placement needs DP prefill (group size 1)")
            if req.per_node_sequence_free is not None:
                raise ValueError(
                    "free_rank_placement places by rank; its sequence slots "
                    "must be rank-scoped"
                )
        wave_groups = 1
        wave_budget = None
        if free_mode:
            wave_groups = int(req.num_nodes) * int(req.gpus_per_node)
            if slots_free is not None:
                wave_groups = len(slots_free)
            if budget is not None:
                wave_budget = int(budget) * wave_groups
        wave_tokens_used = 0
        wave_segments: set = set()
        wave_slots_free = (
            sum(slots_free) if free_mode and slots_free is not None else None
        )
        wave_slots_used = 0

        for c in all_candidates:
            seq_node = c.node_id
            if seq_node < 0 or seq_node >= req.num_nodes:
                raise ValueError(
                    f"candidate {c.uuid} has invalid node_id={seq_node} "
                    f"for num_nodes={req.num_nodes}"
                )
            free = free_mode and not c.rank_pinned
            # Clause C7: the wave's compute-token budget is the first
            # admission constraint; state capacities follow.
            group = c.assigned_rank // int(req.prefill_attn_group_size)
            if free:
                # A shared prefix counts once per wave: the placement keeps a
                # family on one rank unless splitting it lowers the busiest.
                computed = PrefillScheduler.wave_computed_tokens(c, wave_segments)
                if (
                    wave_budget is not None
                    and wave_tokens_used > 0
                    and wave_tokens_used + computed > wave_budget
                ):
                    if first_blocked is None:
                        first_blocked = (
                            PREFILL_CAP_TOKEN_BUDGET, c, computed,
                            wave_budget - wave_tokens_used,
                        )
                    continue
            else:
                computed = PrefillScheduler.wave_computed_tokens(
                    c, group_segments.get(group, set()))
            if budget is not None and not free:
                used = group_tokens_used.get(group, 0)
                if used > 0 and used + computed > int(budget):
                    if first_blocked is None:
                        first_blocked = (
                            PREFILL_CAP_TOKEN_BUDGET, c, computed,
                            int(budget) - used,
                        )
                    continue
            if (
                req.per_rank_sequence_free is not None
                and c.assigned_rank >= len(req.per_rank_sequence_free)
            ):
                raise ValueError(
                    f"candidate {c.uuid} has assigned_rank={c.assigned_rank} "
                    "outside per_rank_sequence_free"
                )
            slot_group = c.assigned_rank // slot_width
            # A pinned candidate needs a slot on its own rank; under free
            # placement every admitted candidate also needs one of the wave's
            # slots, or the free ones admitted earlier would lose theirs.
            if (
                wave_slots_free is not None
                and wave_slots_used >= wave_slots_free
            ):
                if first_blocked is None:
                    first_blocked = (
                        PREFILL_CAP_SEQUENCE_SLOTS, c, 1,
                        wave_slots_free - wave_slots_used,
                    )
                continue
            if (
                not free
                and slots_free is not None
                and slots_used.get(slot_group, 0) >= slots_free[slot_group]
            ):
                if first_blocked is None:
                    first_blocked = (
                        PREFILL_CAP_SEQUENCE_SLOTS,
                        c,
                        1,
                        slots_free[slot_group] - slots_used.get(slot_group, 0),
                    )
                continue
            if (
                req.per_node_sequence_free is not None
                and node_sequences_used[seq_node]
                >= req.per_node_sequence_free[seq_node]
            ):
                if first_blocked is None:
                    first_blocked = (
                        PREFILL_CAP_SEQUENCE_SLOTS,
                        c,
                        1,
                        req.per_node_sequence_free[seq_node]
                        - node_sequences_used[seq_node],
                    )
                continue
            if c.host_kv_replication_factor <= 0:
                raise ValueError(
                    f"candidate {c.uuid} has invalid host_kv_replication_factor="
                    f"{c.host_kv_replication_factor}"
                )
            ledger = prefix_ledgers[group if cross_group else seq_node]
            if free:
                # Each prefill rank owns its pool, so a shared copy is credited
                # only to rows on one rank, and a free row has no rank yet. It
                # pays its standalone reservation: placement may split its
                # family, and an under-charged wave would fail the Host
                # reservation and re-form unchanged.
                req_pages = PrefillScheduler.required_host_pages(c, req)
            else:
                req_pages = PrefillScheduler.marginal_host_pages(c, req, ledger)

            if (
                not bound_by_host_pages
                or node_pages_used[seq_node] + req_pages
                <= per_node_effective_free[seq_node]
            ):
                admitted.append(c)
                node_pages_used[seq_node] += req_pages
                node_sequences_used[seq_node] += 1
                wave_slots_used += 1
                wave_tokens_used += computed
                wave_segments.update(key for key, _ in c.shared_prefix_segments)
                if free:
                    continue
                # Charge only now: the ledger must record exactly the rows this
                # wave admits, so the next row of the same prefix sees it as
                # paid for and a row the greedy skipped leaves no credit behind.
                ledger.charge(
                    total_pages=max(
                        1,
                        PrefillScheduler.required_host_pages(c, req)
                        // c.host_kv_replication_factor,
                    ),
                    segments=segments_from_pairs(c.shared_prefix_segments),
                )
                slots_used[slot_group] = slots_used.get(slot_group, 0) + 1
                group_tokens_used[group] = (
                    group_tokens_used.get(group, 0) + computed
                )
                group_segments.setdefault(group, set()).update(
                    key for key, _ in c.shared_prefix_segments
                )
            elif first_blocked is None:
                # The Host-page check above is the only way to reach here:
                # ``bound_by_host_pages`` was true and the node lacked
                # ``req_pages`` of its remaining effective budget.
                first_blocked = (
                    PREFILL_CAP_HOST_KV_PAGES,
                    c,
                    req_pages,
                    per_node_effective_free[seq_node]
                    - node_pages_used[seq_node],
                )

        if (
            free_mode
            and first_blocked is not None
            and wave_groups > 1
        ):
            admitted = PrefillScheduler._balance_free_grouped_wave(
                admitted=admitted,
                all_candidates=all_candidates,
                wave_groups=wave_groups,
                per_rank_sequence_free=slots_free,
                group_compute_token_budget=budget,
            )

        admitted_prompt_tokens = sum(c.prompt_length for c in admitted)
        if first_blocked is None:
            cap_record = PrefillWaveCapRecord(
                cap=PREFILL_CAP_ALL_CANDIDATES_ADMITTED,
                candidates_offered=len(all_candidates),
                candidates_admitted=len(admitted),
                admitted_prompt_tokens=admitted_prompt_tokens,
            )
        else:
            cap, blocked, needed, available = first_blocked
            cap_record = PrefillWaveCapRecord(
                cap=cap,
                candidates_offered=len(all_candidates),
                candidates_admitted=len(admitted),
                admitted_prompt_tokens=admitted_prompt_tokens,
                first_blocked_uuid=blocked.uuid,
                first_blocked_node=blocked.node_id,
                first_blocked_needed=needed,
                first_blocked_available=available,
            )
        return admitted, cap_record

    @staticmethod
    def _balance_free_grouped_wave(
        *,
        admitted: List[PrefillCandidate],
        all_candidates: Sequence[PrefillCandidate],
        wave_groups: int,
        per_rank_sequence_free: Optional[Sequence[int]] = None,
        group_compute_token_budget: Optional[int] = None,
        micro_batch_token_cap: Optional[int] = None,
    ) -> List[PrefillCandidate]:
        """Balance a multi-wave free-placement selection across DP ranks.

        General prefix-family-aware wave sizing (clauses K2, C7, K9): runs
        whenever ``free_rank_placement`` is active, ``wave_groups > 1``, and
        unadmitted candidates remain for subsequent waves.

        1. **Tree-aware atomic family key**: exclude wave-spanning or
           unplaceable ancestor segments (spanning all admitted rows when
           ``len(admitted) > wave_groups``, exceeding one rank's slot cap, or
           splitting into ``>= wave_groups`` child segments across more than
           one rank's share), and ignore incidental segments covering less than
           25% of the candidate's prompt tokens. Among remaining segments on a
           candidate's chain, pick the heaviest rank-placeable segment by
           ``(pages, -seg_index)`` (tie-breaking toward the shallower ancestor,
           never by hash). Rows with no remaining material shared segment form
           their own 1-member units.
        2. **Complete-family integrity**: drop every free shared-prefix family
           whose atomic key still has unadmitted members in ``all_candidates``,
           as long as at least one complete unit (free or pinned) remains and
           trimming does not shrink a multi-rank wave from ``>= wave_groups``
           candidates down to ``< wave_groups`` candidates.
        3. **General pass-skew trimming**: keep ``rank_pinned`` candidates
           fixed on their ``assigned_rank``, pack the ordered free atomic
           units onto ``wave_groups`` ranks via LPT (respecting per-rank slot
           caps), and if ``max(passes) > min(passes)`` and ``max(passes) > 1``,
           keep the largest prefix ``U_0 .. U_{k-1}`` (``k >= 1``) whose LPT
           pack strictly lowers ``max(passes)`` without shrinking a
           ``>= wave_groups`` wave below ``wave_groups`` candidates.
        """
        if (
            wave_groups <= 1
            or not admitted
            or len(admitted) >= len(all_candidates)
        ):
            return admitted

        all_seg_count: Dict[int, int] = defaultdict(int)
        child_keys: Dict[int, set[int]] = defaultdict(set)
        for candidate in all_candidates:
            chain = candidate.shared_prefix_segments
            for idx, (raw_key, raw_pages) in enumerate(chain):
                if int(raw_pages) <= 0:
                    continue
                key = int(raw_key)
                all_seg_count[key] += 1
                if idx + 1 < len(chain) and int(chain[idx + 1][1]) > 0:
                    child_keys[key].add(int(chain[idx + 1][0]))

        adm_seg_count: Dict[int, int] = defaultdict(int)
        for candidate in admitted:
            for raw_key, raw_pages in candidate.shared_prefix_segments:
                if int(raw_pages) > 0:
                    adm_seg_count[int(raw_key)] += 1

        rank_caps = (
            tuple(int(v) for v in per_rank_sequence_free)
            if per_rank_sequence_free is not None
            else None
        )
        max_rank_cap = max(rank_caps) if rank_caps is not None else None
        per_rank_share = max(1, len(all_candidates) // wave_groups)

        excluded_segments: set[int] = set()
        for key, total_count in all_seg_count.items():
            adm_count = adm_seg_count.get(key, 0)
            if len(admitted) > wave_groups and adm_count >= len(admitted):
                excluded_segments.add(key)
            elif max_rank_cap is not None and total_count > max_rank_cap:
                excluded_segments.add(key)
            elif (
                len(child_keys.get(key, ())) >= wave_groups
                and total_count > per_rank_share
            ):
                excluded_segments.add(key)

        def _atomic_unit_key(
            candidate: PrefillCandidate,
        ) -> Tuple[str, object]:
            best_key: Optional[int] = None
            best_rank: Optional[Tuple[int, int]] = None
            prompt_tokens = max(1, int(candidate.prompt_length))
            page_size = int(candidate.page_size)
            for seg_index, (raw_key, raw_pages) in enumerate(
                candidate.shared_prefix_segments
            ):
                pages = int(raw_pages)
                key = int(raw_key)
                if pages <= 0 or key in excluded_segments:
                    continue
                if (
                    pages * page_size * _ATOMIC_PREFIX_MIN_PROMPT_RATIO_DENOM
                    < prompt_tokens
                ):
                    continue
                rank = (pages, -seg_index)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best_key = key
            if best_key is not None:
                return ("seg", best_key)
            return ("seq", candidate.uuid)

        pinned: List[PrefillCandidate] = []
        free_admitted: List[PrefillCandidate] = []
        for candidate in admitted:
            if candidate.rank_pinned:
                pinned.append(candidate)
            else:
                free_admitted.append(candidate)

        if not free_admitted:
            return admitted

        units: List[Tuple[Tuple[str, object], List[PrefillCandidate]]] = []
        unit_index: Dict[Tuple[str, object], int] = {}
        for candidate in free_admitted:
            ukey = _atomic_unit_key(candidate)
            idx = unit_index.get(ukey)
            if idx is None:
                unit_index[ukey] = len(units)
                units.append((ukey, [candidate]))
            else:
                units[idx][1].append(candidate)

        admitted_uuids = {c.uuid for c in admitted}
        unadmitted_seg_keys: set[Tuple[str, object]] = set()
        for candidate in all_candidates:
            if candidate.uuid in admitted_uuids:
                continue
            ukey = _atomic_unit_key(candidate)
            if ukey[0] == "seg":
                unadmitted_seg_keys.add(ukey)

        complete_units = [
            unit for unit in units if unit[0] not in unadmitted_seg_keys
        ]
        complete_candidate_count = len(pinned) + sum(
            len(members) for _, members in complete_units
        )
        min_required = wave_groups if len(admitted) >= wave_groups else 1
        if complete_candidate_count >= min_required:
            units = complete_units

        if not units:
            kept_uuids = {c.uuid for c in pinned}
            return [c for c in admitted if c.uuid in kept_uuids]

        def _members_compute_tokens(
            members: Sequence[PrefillCandidate],
        ) -> int:
            seen_segments: set[int] = set()
            total = 0
            for member in members:
                total += PrefillScheduler.wave_computed_tokens(
                    member, seen_segments
                )
                seen_segments.update(
                    int(key)
                    for key, pages in member.shared_prefix_segments
                    if int(pages) > 0
                )
            return total

        pinned_loads = [0] * wave_groups
        pinned_counts = [0] * wave_groups
        pinned_segments: List[set[int]] = [set() for _ in range(wave_groups)]
        pinned_seq_lengths: List[List[int]] = [[] for _ in range(wave_groups)]
        for candidate in pinned:
            rank = int(candidate.assigned_rank)
            if not 0 <= rank < wave_groups:
                raise ValueError(
                    f"pinned candidate {candidate.uuid} has assigned_rank="
                    f"{rank} outside {wave_groups} wave groups"
                )
            computed = PrefillScheduler.wave_computed_tokens(
                candidate, pinned_segments[rank]
            )
            pinned_loads[rank] += computed
            pinned_seq_lengths[rank].append(computed)
            pinned_segments[rank].update(
                int(key)
                for key, pages in candidate.shared_prefix_segments
                if int(pages) > 0
            )
            pinned_counts[rank] += 1

        unit_specs: List[Tuple[int, int, int, List[PrefillCandidate]]] = [
            (
                _members_compute_tokens(members),
                len(members),
                order_idx,
                members,
            )
            for order_idx, (_, members) in enumerate(units)
        ]

        def _pack_rank_seq_lengths(prefix_len: int) -> Tuple[List[int], List[List[int]]]:
            loads = list(pinned_loads)
            counts = list(pinned_counts)
            rank_segments = [set(s) for s in pinned_segments]
            rank_seqs = [list(s) for s in pinned_seq_lengths]
            ordered_items = sorted(
                unit_specs[:prefix_len],
                key=lambda item: (-item[0], -item[1], item[2]),
            )

            def _assign_members(rank_idx: int, piece: Sequence[PrefillCandidate]) -> None:
                segs = rank_segments[rank_idx]
                seqs = rank_seqs[rank_idx]
                for member in piece:
                    computed = PrefillScheduler.wave_computed_tokens(member, segs)
                    loads[rank_idx] += computed
                    seqs.append(computed)
                    segs.update(
                        int(key)
                        for key, pages in member.shared_prefix_segments
                        if int(pages) > 0
                    )
                counts[rank_idx] += len(piece)

            for _, count, _, members in ordered_items:
                best_rank: Optional[int] = None
                best_key: Optional[Tuple[int, int, int]] = None
                for rank in range(wave_groups):
                    if (
                        rank_caps is not None
                        and counts[rank] + count > rank_caps[rank]
                    ):
                        continue
                    rkey = (loads[rank], counts[rank], rank)
                    if best_key is None or rkey < best_key:
                        best_key = rkey
                        best_rank = rank
                if best_rank is not None:
                    _assign_members(best_rank, members)
                    continue
                # Unit exceeds every single rank's remaining slot cap: model
                # the prefix-order split across the ranks with largest room.
                offset = 0
                remaining = count
                while remaining > 0:
                    split_rank = max(
                        range(wave_groups),
                        key=lambda r: (
                            (rank_caps[r] - counts[r])
                            if rank_caps is not None
                            else remaining,
                            -loads[r],
                            -r,
                        ),
                    )
                    room = (
                        rank_caps[split_rank] - counts[split_rank]
                        if rank_caps is not None
                        else remaining
                    )
                    if room <= 0:
                        break
                    take = min(remaining, room)
                    piece = members[offset : offset + take]
                    _assign_members(split_rank, piece)
                    offset += take
                    remaining -= take
            return loads, rank_seqs

        initial_loads, initial_rank_seqs = _pack_rank_seq_lengths(len(unit_specs))
        max_unit_cost = max(item[0] for item in unit_specs)
        max_initial_load = max(initial_loads)
        if max_unit_cost > 0 and max_initial_load > 0:
            budget_pass = (
                max(1, int(micro_batch_token_cap))
                if micro_batch_token_cap is not None and int(micro_batch_token_cap) > 0
                else (
                    max(1, int(group_compute_token_budget) // 4)
                    if group_compute_token_budget is not None
                    else None
                )
            )
            pass_tokens = budget_pass if budget_pass is not None else max_unit_cost

            def _count_micro_batch_passes(seq_lens: Sequence[int]) -> int:
                # Exact pure-Python pass count matching
                # batchgen.prefill.prepack.build_prefill_micro_batches
                # (keeps batchgen.worker.prefill torch-free and K15-pure).
                num_seqs = len(seq_lens)
                if num_seqs == 0:
                    return 0
                total_tokens = sum(seq_lens)
                total_l2 = sum(s * s for s in seq_lens)
                est_num_mb = max(1, (total_tokens + pass_tokens - 1) // pass_tokens)
                l2_cap = int(1.2 * total_l2 / est_num_mb) if est_num_mb > 0 else 0
                passes = 0
                batch_start = 0
                cur_tokens = 0
                cur_l2 = 0
                for seq_idx, seq_len in enumerate(seq_lens):
                    seq_l2 = seq_len * seq_len
                    over_tokens = cur_tokens + seq_len > pass_tokens
                    over_l2 = (l2_cap > 0) and (cur_l2 + seq_l2 > l2_cap)
                    if (over_tokens or over_l2) and cur_tokens > 0:
                        passes += 1
                        batch_start = seq_idx
                        cur_tokens = 0
                        cur_l2 = 0
                    cur_tokens += seq_len
                    cur_l2 += seq_l2
                if batch_start < num_seqs:
                    passes += 1
                return passes

            def _rank_passes(rank_seqs: Sequence[Sequence[int]]) -> List[int]:
                return [_count_micro_batch_passes(seq_lens) for seq_lens in rank_seqs]

            initial_passes = _rank_passes(initial_rank_seqs)
            initial_max_passes = max(initial_passes)
            initial_min_passes = min(initial_passes)
            if (
                initial_max_passes > initial_min_passes
                and initial_max_passes > 1
            ):
                for keep in range(len(unit_specs) - 1, 0, -1):
                    kept_count = len(pinned) + sum(
                        item[1] for item in unit_specs[:keep]
                    )
                    if (
                        len(admitted) >= wave_groups
                        and kept_count < wave_groups
                    ):
                        break
                    _, candidate_seqs = _pack_rank_seq_lengths(keep)
                    candidate_passes = _rank_passes(candidate_seqs)
                    if max(candidate_passes) < initial_max_passes:
                        units = units[:keep]
                        break

        kept_uuids = {c.uuid for c in pinned}
        for _, members in units:
            for member in members:
                kept_uuids.add(member.uuid)
        return [c for c in admitted if c.uuid in kept_uuids]


# Consecutive scheduler iterations that may admit nothing, with nothing live
# and no change in the gathered admission state, before the worker fails by
# name. Such an iteration cannot make progress (no decode runs, no pages or
# slots come back), so any small bound is correct; this one sits well above
# transient retries, which the state components reset anyway -- a rejected
# reservation snapshot, an in-flight prefix load and a changed candidate set
# are each their own component (see ``PrefillProgressGuard``).
PREFILL_NO_PROGRESS_LIMIT = 64

# Candidates one admission reclaim buys room for. Minimal-progress reclaim:
# one is enough to unblock the wave, and the next wave reclaims again if it
# still cannot admit. See ``prefill_reclaim_target_pages``.
PREFILL_RECLAIM_TARGET_CANDIDATES = 1


def prefill_reclaim_target_pages(
    *,
    fitting_requirements: Sequence[int],
    free_pages: int,
    max_candidates: int = PREFILL_RECLAIM_TARGET_CANDIDATES,
) -> Tuple[int, int]:
	"""Return ``(required_pages, page_target)`` for a minimal-progress reclaim.

	``fitting_requirements`` are the Host-page reservations of this node's
	slot-admissible candidates that the pool can hold at all, in admission
	priority order. The target covers the first ``max_candidates`` of them --
	the minimum that lets the HIGHEST-PRIORITY admissible candidate proceed --
	rather than the sum over the whole admissible set.

	Policy (minimal-progress reclaim): a wave only has to admit something.
	Reclaiming for the sum evicts retained prefixes the wave will not use, and
	every evicted prefix is a hot prefix some later prompt must recompute; if
	one wave's admission is still not enough, the next wave reclaims again from
	the same LRU order. Taking the first requirement rather than the smallest
	also keeps the priority walk honest: targeting the cheapest candidate can
	admit later arrivals forever while the head of the queue never fits.

	Returns ``(0, 0)`` when no candidate fits the pool at all.
	"""
	if int(max_candidates) <= 0:
		raise ValueError("max_candidates must be > 0")
	head = [int(pages) for pages in fitting_requirements[: int(max_candidates)]]
	if not head:
		return 0, 0
	required = sum(head)
	return required, max(0, required - int(free_pages))


def prefill_host_reserve_page_deficit(
    node_rows: Mapping[int, Tuple[int, int]],
    node_id: int,
) -> int:
	"""Return the Host pages one node is short of the wave's gathered demand.

	``node_rows`` maps node id to the ``(need, free)`` pair the reservation
	capacity collective gathered. The deficit is what the reserve-time reclaim
	has to release on this node for the SAME wave to pass the collective a
	second time; it is exactly the part of the admission budget that was
	reclaimable rather than free.

	Zero means this node is not the short one -- it then evicts nothing and the
	second collective decides on whichever node is. A missing or negative row
	is a broken snapshot, not a zero deficit, so it is named here instead of
	silently reclaiming nothing.
	"""
	row = node_rows.get(int(node_id))
	if row is None:
		raise ValueError(f"no gathered host-KV capacity row for node {node_id}")
	need, free = int(row[0]), int(row[1])
	if need < 0 or free < 0:
		raise ValueError(
			f"invalid host-KV capacity row for node {node_id}: "
			f"need={need}, free={free}"
		)
	return max(0, need - free)


class PrefillAdmissionStalled(RuntimeError):
	"""Queued sequences remain, none is admissible, and nothing can free room.

	Raised instead of returning an empty wave forever: with no live sequence
	nothing decodes, completes, or releases Host pages or sequence slots, so an
	empty selection would repeat unchanged on every scheduler iteration.

	NOTHING handles it. It leaves ``_prepare_prefill_batch`` through
	``generate()`` / ``generate_persistent()`` into the worker fatal boundary,
	which exits the rank and fails every active batch. That is the right
	mapping for an engine invariant violation (pages pinned with nothing live;
	an EVICTED sequence that no longer fits a pool it did fit) and it is
	exactly why a single impossible REQUEST must not come here: an oversized
	queued prompt is failed on the per-request error channel instead, by
	``_reject_unsatisfiable_prefill_requests``.
	"""


class PrefillAdmissionNoProgress(PrefillAdmissionStalled):
	"""The scheduler loop's hard guard tripped: repeated identical empty waves."""


class PrefillAdmissionStateDivergence(RuntimeError):
	"""Ranks disagree about the prefill admission candidate set.

	Admission reclaim and the no-progress guard both branch on the candidate
	snapshot, which every rank derives independently from a ``global_batch``
	that is supposed to be replicated. A divergence sends ranks down different
	branches -- one reclaiming and gathering while another walks on to the next
	collective -- so it is named here instead of deadlocking or raising on a
	single rank later.
	"""


def describe_prefill_blockers(
    req: PrefillSelectionRequest,
    *,
    total_pages_by_node: Optional[Sequence[int]] = None,
    limit: int = 4,
) -> str:
	"""Name why the first unadmitted candidates do not fit, in priority order.

	Pure and deterministic: the same request yields the same text on every
	rank. ``total_pages_by_node`` (when known) separates a request that can
	never fit the pool from one waiting for pages.
	"""
	selected = set(PrefillScheduler.select_prefill_batch(req))
	slot_admissible = {
		candidate.uuid
		for candidate in PrefillScheduler.slot_admissible_candidates(req)
	}
	ordered = sorted(
		req.candidates,
		key=lambda c: (
			0 if c.is_evicted else 1,
			-c.total_decoded_before_eviction if c.is_evicted else 0,
			c.global_idx if c.is_evicted or c.prefill_order is None
			else c.prefill_order,
			c.global_idx,
		),
	)
	parts: List[str] = []
	blocked = [c for c in ordered if c.uuid not in selected]
	for candidate in blocked[: max(0, int(limit))]:
		if candidate.uuid not in slot_admissible:
			if req.per_node_sequence_free is not None:
				free = req.per_node_sequence_free[candidate.node_id]
				scope = f"node {candidate.node_id}"
			elif req.per_rank_sequence_free is not None:
				free = req.per_rank_sequence_free[candidate.assigned_rank]
				scope = f"rank {candidate.assigned_rank}"
			else:  # pragma: no cover - slot_admissible is every candidate
				free, scope = -1, "?"
			parts.append(
				f"seq {candidate.uuid[:8]} (idx {candidate.global_idx}): "
				f"no free sequence slot on {scope} (free={free})"
			)
			continue
		needed = PrefillScheduler.required_host_pages(candidate, req)
		text = (
			f"seq {candidate.uuid[:8]} (idx {candidate.global_idx}): needs "
			f"{needed} Host pages on node {candidate.node_id}, free="
			f"{req.per_node_host_free[candidate.node_id]}"
		)
		if total_pages_by_node is not None:
			total = int(total_pages_by_node[candidate.node_id])
			text += f", total={total}"
			if needed > total:
				text += " (can never fit)"
		parts.append(text)
	more = len(blocked) - len(parts)
	if more > 0:
		parts.append(f"... {more} more")
	return (
		f"{len(blocked)} of {len(req.candidates)} candidates unadmitted: "
		+ "; ".join(parts)
	)


class PrefillProgressGuard:
	"""Fail by name instead of spinning on identical empty prefill waves.

	``observe`` runs once per scheduler iteration, after the wave's Host
	reservation. An iteration is DEAD when it admitted nothing and no sequence
	is live (so the decode phase will not run either). A dead iteration whose
	admission ``state`` equals the previous one extends the streak; a change in
	ANY component resets it. ``limit`` consecutive identical dead iterations
	raise ``PrefillAdmissionNoProgress``.

	``state`` must distinguish "waiting on something in flight" from "truly
	stuck", or a recoverable wait repeats an identical snapshot until the limit
	and the guard fails a healthy worker. The worker therefore builds it from
	(see ``_prefill_admission_state``):

	  - gathered per-node Host free AND total pages,
	  - the gathered per-rank / per-node sequence-slot vectors,
	  - a digest of the candidate IDENTITIES and their required pages, not just
	    the candidate count,
	  - the prefix-cache pressure counters that move while a load or an
	    attachment release is in flight (resident nodes, active attachments,
	    pending loads),
	  - the admission reclaim's own outcome (whether it ran, pages released),
	  - the last Host reservation outcome: not attempted / committed /
	    rejected by the fresh capacity snapshot.

	Every component is rank-uniform -- gathered, reduced, or derived from a
	cross-rank-verified candidate digest -- and ``live`` is the OR across
	ranks, so every rank raises on the same iteration instead of diverging on
	the failure path.
	"""

	def __init__(self, limit: int = PREFILL_NO_PROGRESS_LIMIT) -> None:
		if int(limit) <= 0:
			raise ValueError("PrefillProgressGuard limit must be > 0")
		self._limit = int(limit)
		self._state: object = None
		self._streak = 0

	@property
	def streak(self) -> int:
		return self._streak

	def observe(
	    self,
	    *,
	    admitted: int,
	    live: bool,
	    state: object,
	    describe=None,
	    describe_args=(),
	) -> None:
		if int(admitted) > 0 or live or state is None:
			self._state = None
			self._streak = 0
			return
		if self._streak and state == self._state:
			self._streak += 1
		else:
			self._state = state
			self._streak = 1
		if self._streak >= self._limit:
			detail = describe(*describe_args) if describe is not None else ""
			raise PrefillAdmissionNoProgress(
				f"prefill admission made no progress for {self._streak} "
				"consecutive scheduler iterations: no sequence admitted, none "
				"live, and the Host KV / sequence-slot state unchanged"
				+ (f"; {detail}" if detail else "")
			)
