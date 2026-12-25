"""Responsibility: Track prefix reuse and report cache metrics for a worker rank.
Owns: Sequence states, pool membership, digests and credit latches.
Depends on: Prefix cache operations, metrics and the decode phase context.
Out of scope: Worker identity resolution and profiling windows.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own one worker rank's prefix-reuse sequence states, pool pseudo-sid "
        "namespace/refcounts, digest cache, and shared-prefix credit latches."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "PrefixReuseState.tap_store",
        "PrefixReuseState.prefix_sequence_states",
        "PrefixReuseState.pool_member_sids",
        "PrefixReuseState.pool_sid_members",
        "PrefixReuseState.pool_sid_counter",
        "PrefixReuseState.prefix_page_digest_cache",
        "PrefixReuseState.prefix_drain_metric_emitted",
        "PrefixReuseState.active_prefix_materializations",
        "PrefixReuseState.shared_prefix_credit_applied",
        "PrefixReuseState.shared_prefix_credit_suspended",
        "PrefixReuseState.prefix_cache_coordinator",
        "PrefixReuseState.prefix_cache_debug_stats",
        "PrefixReuseState.prefix_cache_runtime_config",
        "PrefixReuseState.shared_prefix_admission",
        "PrefixReuseState.prefix_rank_cost_profiles",
    ),
    "allowed_collaborators": (
        "batchgen.sequence.multimodal",
        "batchgen.prefix_reuse.commit",
        "batchgen.prefix_reuse.config",
        "batchgen.prefix_reuse.eviction",
        "batchgen.prefix_reuse.metrics",
        "batchgen.prefix_reuse.prefill",
        "batchgen.worker.admission.context",
    ),
}

import hashlib
import logging
import time
from dataclasses import replace
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from batchgen.sequence.multimodal import digest_bytes, planning_tokens, prefix_namespace
from batchgen.worker.admission.context import DecodePhaseContext

_UNSET: Any = object()


def emit_prefix_cache_metric_for_ctx(
    ctx: DecodePhaseContext, phase: str, **fields
) -> None:
    """Stateless helper emitting one prefix-cache metric row for ``ctx``."""
    if not ctx.facts.prefix_cache_debug_stats:
        return
    from batchgen.prefix_reuse.metrics import emit_prefix_cache_metric

    emit_prefix_cache_metric(
        phase=phase,
        rank=ctx.facts.rank,
        **fields,
    )


def prefix_host_resource_fields_for_ctx(
    ctx: DecodePhaseContext,
) -> dict[str, int]:
    """Stateless helper collecting host prefix-cache resource counters."""
    from batchgen.prefix_reuse.metrics import host_resource_fields

    return host_resource_fields(
        coordinator=ctx.prefix_coordinator,
        worker_view=ctx.core_engine.host_paged_kv_worker_view,
    )


class PrefixSequenceStateMissingError(KeyError):
    """A prefix commit handle arrived for a global id with no installed state.

    Raised by ``PrefixReuseState.append_commit_handle``.  The prefix-cache
    coordinator call site keeps its own get()+release+raise precheck (it must
    release the handle it holds before failing); this named error is the
    owner-side backstop for every other appender.
    """


class PrefixReuseState:
    """State owner for prefix reuse; identity resolution stays with callers."""

    def __init__(self, *, rank: int = 0, world_size: int = 1, tap_store=None) -> None:
        self.tap_store = tap_store
        self.rank = int(rank)
        self.world_size = int(world_size)
        # Edge trigger for the prefix_drain metric: set when the row is
        # emitted (``mark_drain_metric_emitted``), cleared when admission adds
        # new sequences (``rearm_drain_metric``).
        self.prefix_drain_metric_emitted = False
        self.prefix_sequence_states = {}
        self.active_prefix_materializations = []
        # A7: this seed is unconditional and eager, at the same construction
        # point as the former worker field.
        self.pool_sid_counter = time.time_ns() // 1000
        self.pool_sid_members = {}
        self.pool_member_sids = {}
        # Shared-prefix admission credit: charge an in-wave shared prefix once
        # per node instead of once per row. Suspended for the NEXT admission
        # round whenever a credited wave is rejected by the reservation
        # transaction -- the wave planner may decline to pool (a budget too
        # small for the chain, the threshold ladder), and then each member
        # really does compute and allocate its own prefix. Re-admitting the
        # same credited wave would then repeat the same rejection forever, so
        # the retry falls back to the full charge, makes progress, and the
        # latch clears on the next committed reservation
        # (``resume_shared_prefix_credit``). Rank-uniform: both the rejection
        # and the commit are decided by a collective.
        self.shared_prefix_credit_suspended = False
        self.shared_prefix_credit_applied = False
        # global_idx -> cumulative per-page prompt digests, one entry per
        # SHAREABLE page (a prompt's last page is private by construction, so
        # every row keeps a tail). Cached because a digest is a property of the
        # prompt, not of the round: recomputing it on every scheduler iteration
        # would re-hash the whole candidate set each time.
        self.prefix_page_digest_cache = {}
        self.prefix_cache_coordinator = None
        self.prefix_cache_debug_stats: bool = False
        self.prefix_cache_runtime_config = None
        self.shared_prefix_admission: bool = True
        self.prefix_rank_cost_profiles = {}

    def bind_tap_store(self, tap_store) -> None:
        """Attach the worker's tap store once the target model is known."""
        self.tap_store = tap_store

    def next_pool_segment_sid(self) -> int:
        self.pool_sid_counter += 1
        return -(self.rank + 1 + self.world_size * self.pool_sid_counter)

    def update_prefix_cache_state(
        self,
        *,
        coordinator: Optional[Any] = None,
        debug_stats: Optional[bool] = None,
        runtime_config: Optional[Any] = None,
        shared_prefix_admission: Optional[bool] = None,
        rank_cost_profiles: Optional[dict] = None,
    ) -> None:
        if coordinator is not None:
            self.prefix_cache_coordinator = coordinator
        if debug_stats is not None:
            self.prefix_cache_debug_stats = bool(debug_stats)
        if runtime_config is not None:
            self.prefix_cache_runtime_config = runtime_config
        if shared_prefix_admission is not None:
            self.shared_prefix_admission = bool(shared_prefix_admission)
        if rank_cost_profiles is not None:
            self.prefix_rank_cost_profiles = dict(rank_cost_profiles)

    @staticmethod
    def new_sequence_state(**kwargs):
        """Construct the canonical prefix state without making this a leaf."""
        from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

        return PrefixCacheSequenceState(**kwargs)

    def rearm_drain_metric(self) -> None:
        """Re-arm the prefix_drain edge trigger: newly admitted live work
        makes the next drain a new edge, so the row may be emitted again."""
        self.prefix_drain_metric_emitted = False

    def mark_drain_metric_emitted(self) -> None:
        """Latch the prefix_drain edge trigger: one row per drain, until
        admission re-arms it."""
        self.prefix_drain_metric_emitted = True

    def note_wave_credit(self, applied: bool) -> None:
        """Record whether this wave's selection applied the shared-prefix credit.

        A bare setter by design: the value is derived from the rank-identical
        selection request (collective-sourced), written once per rank per
        admission round, so there is nothing local to validate it against.
        """
        self.shared_prefix_credit_applied = applied

    def resume_shared_prefix_credit(self) -> None:
        """Clear the one-round credit latch; pair of
        ``suspend_shared_prefix_credit``. The caller decides the round
        boundary (a committed reservation)."""
        self.shared_prefix_credit_suspended = False

    def suspend_shared_prefix_credit(
        self,
        reason: str,
        *,
        rank_ctx=None,
        rank: Optional[int] = None,
    ) -> bool:
        """Trip the one-round credit latch; return whether it changed state."""
        resolved_rank = (
            rank if rank is not None else (rank_ctx.rank if rank_ctx is not None else self.rank)
        )
        if not self.shared_prefix_credit_applied:
            return False
        self.shared_prefix_credit_applied = False
        if self.shared_prefix_credit_suspended:
            return False
        self.shared_prefix_credit_suspended = True
        if resolved_rank == 0:
            logging.warning(
                "[PREFILL] shared-prefix admission credit suspended for the "
                "next round: a credited wave was %s, so the next wave is "
                "charged per row",
                reason,
            )
        return True

    def shared_prefix_credit_enabled(
        self,
        *,
        enable_prefix_cache: bool,
        pool_enabled: Any,
        prefill_state=None,
        shared_prefix_admission: Optional[bool] = None,
        prefill_pool_page_budget: Any = _UNSET,
    ) -> bool:
        admission_flag = (
            self.shared_prefix_admission
            if shared_prefix_admission is None
            else shared_prefix_admission
        )
        if not admission_flag or not enable_prefix_cache:
            return False
        if self.shared_prefix_credit_suspended:
            return False
        is_pool_enabled = pool_enabled() if callable(pool_enabled) else bool(pool_enabled)
        if not is_pool_enabled:
            return False
        budget = (
            getattr(prefill_state, "pool_page_budget", None)
            if prefill_pool_page_budget is _UNSET and prefill_state is not None
            else (None if prefill_pool_page_budget is _UNSET else prefill_pool_page_budget)
        )
        return budget is not None

    def prefix_page_digests(
        self,
        *,
        global_id: int,
        prompt_length: int,
        page_size: int,
        tokens_for: Callable[[], Iterable[int]],
        image_digest: Optional[bytes] = None,
    ) -> Tuple[int, ...]:
        cached = self.prefix_page_digest_cache.get(global_id) if image_digest is None else None
        if cached is not None:
            return cached
        shareable = (int(prompt_length) - 1) // int(page_size)
        if shareable <= 0:
            if image_digest is None:
                self.prefix_page_digest_cache[global_id] = ()
            return ()
        token_array = np.ascontiguousarray(np.asarray(list(tokens_for()), dtype=np.int64))
        digests = []
        running = image_digest or b"\x00" * 16
        for page in range(shareable):
            block = token_array[page * int(page_size):(page + 1) * int(page_size)]
            running = hashlib.blake2b(running + block.tobytes(), digest_size=16).digest()
            digests.append(int.from_bytes(running[:8], "big", signed=False))
        chain = tuple(digests)
        if image_digest is None:
            self.prefix_page_digest_cache[global_id] = chain
        return chain

    def prune_prefix_page_digest_cache(
        self,
        live_global_ids: Optional[Collection[int]] = None,
        *,
        global_batch=None,
    ) -> None:
        if not self.prefix_page_digest_cache:
            return
        if live_global_ids is None:
            if global_batch is None:
                return
            live_global_ids = [
                int(seq.global_idx) for seq in global_batch.sequences.values()
            ]
        live = {int(value) for value in live_global_ids}
        for global_id in list(self.prefix_page_digest_cache):
            if global_id not in live:
                del self.prefix_page_digest_cache[global_id]

    def admission_shared_prefix_segments(
        self,
        all_candidates: List[str],
        *,
        global_batch=None,
        traj_store=None,
        prefill_state=None,
        enable_prefix_cache: Optional[bool] = None,
        pool_enabled: Any = False,
        sequence_for: Optional[Callable[[str], object]] = None,
        tokens_for: Optional[Callable[[object], Iterable[int]]] = None,
        credit_enabled: Optional[bool] = None,
    ) -> Dict[str, Tuple[Tuple[int, int], ...]]:
        if credit_enabled is None:
            credit_enabled = self.shared_prefix_credit_enabled(
                enable_prefix_cache=bool(enable_prefix_cache),
                pool_enabled=pool_enabled,
                prefill_state=prefill_state,
            )
            if credit_enabled and global_batch is not None:
                self.prune_prefix_page_digest_cache(global_batch=global_batch)
        if not credit_enabled:
            return {}
        if sequence_for is None:
            sequence_for = global_batch.get_sequence
        if tokens_for is None:
            tokens_for = lambda seq: traj_store.tokens(
                seq, length=seq.prompt_length
            ).tolist()
        ordered = sorted(
            all_candidates,
            key=lambda uuid: (
                self.admission_order_key(sequence_for(uuid)),
                int(sequence_for(uuid).global_idx),
            ),
        )
        digests = [
            self.prefix_page_digests(
                global_id=int(sequence_for(uuid).global_idx),
                prompt_length=int(sequence_for(uuid).prompt_length),
                page_size=int(sequence_for(uuid).PAGE_SIZE),
                image_digest=digest_bytes(sequence_for(uuid)),
                tokens_for=lambda uuid=uuid: tokens_for(sequence_for(uuid)),
            )
            for uuid in ordered
        ]

        def shared_pages(left: int, right: int) -> int:
            if left < 0 or right >= len(digests):
                return 0
            first, second = digests[left], digests[right]
            limit = min(len(first), len(second))
            index = 0
            while index < limit and first[index] == second[index]:
                index += 1
            return index

        segments: Dict[str, Tuple[Tuple[int, int], ...]] = {}
        for position, uuid in enumerate(ordered):
            run = max(shared_pages(position - 1, position), shared_pages(position, position + 1))
            if run > 0:
                segments[uuid] = ((digests[position][run - 1], run),)
        return segments

    @staticmethod
    def admission_order_key(seq) -> int:
        order = getattr(seq, "prefill_order", None)
        return int(seq.global_idx if order is None else order)

    def stamp_prefix_prefill_order(
        self,
        uuids: List[str],
        *,
        global_batch,
        traj_store,
        packing_mode_enabled: Callable[[List[Any]], bool],
    ) -> None:
        """Order a pool-served admission by prompt prefix, not by arrival."""
        seqs = [global_batch.get_sequence(uuid) for uuid in uuids]
        seqs = [seq for seq in seqs if seq is not None]
        if not seqs or not packing_mode_enabled(seqs):
            return
        base = min(seq.global_idx for seq in seqs)
        ordered = sorted(
            seqs,
            key=lambda seq: (
                planning_tokens(seq, traj_store.tokens(seq, length=seq.prompt_length).tolist()),
                seq.global_idx,
            ),
        )
        for offset, seq in enumerate(ordered):
            seq.prefill_order = base + offset
        if self.rank == 0:
            logging.info(
                f"[PREFIX_ORDER] Stamped prefill_order on {len(ordered)} sequences"
            )

    def pop_state(self, global_id: int):
        return self.prefix_sequence_states.pop(int(global_id), None)

    def install_state(self, global_id: int, state) -> None:
        """Install (or overwrite) one sequence's prefix-cache state.

        A bare item setter by design, with NO validation: overwriting an
        existing entry is LEGAL.  The pool lookup-replacement path releases
        the old state's attachment handles at its call site before
        overwriting, and the G>1 mirror installs wire values from the
        serve-group leader that this rank cannot validate locally.
        """
        self.prefix_sequence_states[int(global_id)] = state

    def append_commit_handle(self, global_id: int, handle: int) -> None:
        """Append one commit attachment handle to an installed state.

        Raises ``PrefixSequenceStateMissingError`` when no state is installed
        for ``global_id``: a commit handle without a live sequence state has
        no release lane.  A call site that holds the handle itself keeps its
        own get()+release+raise precheck; this error is the backstop.
        """
        gid = int(global_id)
        state = self.prefix_sequence_states.get(gid)
        if state is None:
            raise PrefixSequenceStateMissingError(gid)
        self.prefix_sequence_states[gid] = replace(
            state,
            commit_attachment_handles=(
                *state.commit_attachment_handles, handle
            ),
        )

    def begin_materialization(self, materialization) -> None:
        """Track one live prefix materialization until it is closed."""
        self.active_prefix_materializations.append(materialization)

    def end_materialization(self, materialization) -> None:
        """Stop tracking a materialization that was closed in place.

        ``list.remove`` raising ``ValueError`` on an untracked object is the
        fail-loud contract: ending something this owner never began means the
        begin/end pairing is broken.
        """
        self.active_prefix_materializations.remove(materialization)

    def drain_materializations(self) -> Iterator[object]:
        """Hand out every tracked materialization, newest first.

        Each item is removed from the tracking list BEFORE it is yielded, so
        a close that raises cannot see the same materialization again on the
        next drain.

        It is an iterator: nothing is popped until it is consumed.
        """
        while self.active_prefix_materializations:
            yield self.active_prefix_materializations.pop()

    def drop_wave_refs(
        self, global_ids: Iterable[int], segment_sids: Iterable[int]
    ) -> Iterator[int]:
        """Unconditionally drop one failed wave's member chains and segments.

        The rollback counterpart of ``release_pool_segment_refs``, and
        deliberately distinct from it: release decrements one member's counts
        and frees a segment only when its last member leaves, while this drop
        removes the given member chains and segment entries OUTRIGHT -- the
        wave never committed, so only this wave's members can reference its
        segments, and other waves' entries survive because only the given ids
        are popped.  All member chains are popped first, then each segment
        sid is yielded exactly once (after its count entry is popped) so the
        caller can release and unregister that segment's Host pages before
        the next one.

        It is an iterator: nothing happens until it is consumed.
        """
        for global_id in global_ids:
            self.pool_member_sids.pop(int(global_id), None)
        for sid in set(segment_sids):
            self.pool_sid_members.pop(sid, None)
            yield sid

    def add_pool_member_refs(self, global_id: int, sids: Iterable[int]) -> None:
        """Record one member's pseudo-sid chain and increment each refcount."""
        chain = tuple(int(sid) for sid in sids)
        self.pool_member_sids[int(global_id)] = chain
        for sid in chain:
            self.pool_sid_members[sid] = self.pool_sid_members.get(sid, 0) + 1

    def release_pool_segment_refs(self, global_id: int) -> Iterator[int]:
        """Drop one member's segment references, one segment at a time.

        Yields, in the member's chain order, each pseudo sequence id that no
        member references any more. The caller releases that segment's Host
        pages (``release_pool_segments``) before asking for the next one, so a
        segment is released as soon as its count is gone and a failure on a
        later segment cannot strand it. This component only keeps the counts.

        It is an iterator: nothing happens until it is consumed.
        """
        for sid in self.pool_member_sids.pop(int(global_id), ()):
            left = self.pool_sid_members[sid] - 1
            if left:
                self.pool_sid_members[sid] = left
                continue
            del self.pool_sid_members[sid]
            yield sid

    def attach_for_prefill(
        self,
        prefill_uuids: List[str],
        *,
        global_batch,
        rank_ctx=None,
        traj_store=None,
        kv_state=None,
        prefill_state=None,
        core_engine=None,
        debug_values=None,
        huggingface_ckpt_name: str = "",
        pool_enabled: Any = False,
        plan_prefill_pool_wave: Optional[Callable[[List[str], dict], object]] = None,
        replace_prefix_lookup_hits: Optional[Callable[[list, dict, List[int]], None]] = None,
        settle_trajectory_restore_plan: Optional[Callable[[list, dict, str], None]] = None,
        owns_local_sequence: Optional[Callable[[object], bool]] = None,
        owns_host_kv: Optional[Callable[[object], bool]] = None,
        trajectory_tokens: Optional[Callable[..., object]] = None,
        coordinator=None,
        runtime=None,
        commit_requested: Optional[Callable[[list], bool]] = None,
        lookup_trajectory_frontiers: Optional[Callable[[List[str]], None]] = None,
    ):
        """Attach page-aligned cached prefixes and plan any in-wave pool."""
        from batchgen.prefix_reuse.prefill import (
            PrefixCacheSequenceState,
            lookup_prefix_cache_for_prefill,
        )

        if prefill_state is not None:
            prefill_state.clear_pool_wave()
        resolved_coordinator = (
            coordinator if coordinator is not None else self.prefix_cache_coordinator
        )
        resolved_runtime = (
            runtime if runtime is not None else self.prefix_cache_runtime_config
        )
        resolved_owns_local = (
            owns_local_sequence if owns_local_sequence is not None else rank_ctx.owns_sequence
        )
        resolved_owns_host = (
            owns_host_kv if owns_host_kv is not None else rank_ctx.owns_host_kv
        )
        resolved_tokens = (
            trajectory_tokens if trajectory_tokens is not None else traj_store.tokens
        )
        resolved_commit_requested = (
            commit_requested
            if commit_requested is not None
            else (
                lambda _seqs: traj_store.commit_requested(debug_values)
                if traj_store is not None
                else False
            )
        )
        resolved_lookup_frontiers = (
            lookup_trajectory_frontiers
            if lookup_trajectory_frontiers is not None
            else (
                lambda owned_uuids: traj_store.lookup_frontiers(
                    owned_uuids,
                    rank_ctx=rank_ctx,
                    global_batch=global_batch,
                    kv_state=kv_state,
                    prefix_reuse=self,
                    core_engine=core_engine,
                )
            )
        )

        served = [
            uuid for uuid in prefill_uuids
            if resolved_owns_local(global_batch.get_sequence(uuid))
        ]
        owned = [
            uuid for uuid in served
            if resolved_owns_host(global_batch.get_sequence(uuid))
        ]
        if not served:
            return None
        prefix_states = {}
        if owned:
            prompt_token_ids = []
            namespaces = []
            for uuid in owned:
                seq = global_batch.get_sequence(uuid)
                namespaces.append(prefix_namespace(seq, resolved_runtime.namespace_digest))
                prompt_token_ids.append(
                    resolved_tokens(seq, length=seq.prompt_length).tolist()
                )
            lookup = lookup_prefix_cache_for_prefill(
                coordinator=resolved_coordinator,
                namespace_digest=resolved_runtime.namespace_digest,
                prompt_token_ids=prompt_token_ids,
                namespaces=namespaces,
                page_size_tokens=resolved_runtime.group_specs[0].raw_page_tokens,
                num_groups=len(resolved_runtime.group_specs),
                max_cached_tokens=(
                    [self.tap_store.seed_prefix(
                        uuid, tokens, image_digest=digest_bytes(global_batch.get_sequence(uuid))
                    ) for uuid, tokens in zip(owned, prompt_token_ids)]
                    if self.tap_store is not None else None
                ),
            )
            for uuid, result, attached, compute_cached in zip(
                owned,
                lookup.lookup_results,
                lookup.attached_tokens,
                lookup.compute_cached_tokens,
            ):
                seq = global_batch.get_sequence(uuid)
                state = PrefixCacheSequenceState(
                    lookup_result=result,
                    attached_tokens=int(attached),
                    compute_cached_tokens=int(compute_cached),
                )
                self.install_state(seq.global_idx, state)
                prefix_states[seq.global_idx] = state
        if owned and resolved_commit_requested(
            [global_batch.get_sequence(uuid) for uuid in served]
        ):
            resolved_lookup_frontiers(owned)
        pool_wave = None
        is_pool_enabled = pool_enabled() if callable(pool_enabled) else bool(pool_enabled)
        if is_pool_enabled:
            pool_wave = (
                plan_prefill_pool_wave(served, prefix_states)
                if plan_prefill_pool_wave is not None
                else None
            )
            if pool_wave is None:
                from batchgen.prefix_reuse.config import (
                    prefix_reuse_requires_prefill_pool,
                    require_prefix_cache_model_support,
                )
                if prefix_reuse_requires_prefill_pool(
                    require_prefix_cache_model_support(huggingface_ckpt_name)
                ):
                    seqs = [global_batch.get_sequence(uuid) for uuid in served]
                    if replace_prefix_lookup_hits is not None:
                        replace_prefix_lookup_hits(
                            seqs, prefix_states, [0] * len(seqs)
                        )
        else:
            if settle_trajectory_restore_plan is not None:
                settle_trajectory_restore_plan(
                    [global_batch.get_sequence(uuid) for uuid in served],
                    {},
                    "the prefill prefix pool is off, so no plan materializes a "
                    "frontier",
                )
        if prefill_state is not None:
            prefill_state.update_pool_state(pool_wave=pool_wave)
        return pool_wave

    def commit_for_prefill(
        self,
        local_sequence_ids,
        *,
        enable_prefix_cache: bool,
        global_batch,
        traj_store,
        rank_ctx=None,
        seq_table=None,
        kv_state=None,
        core_engine=None,
        parallel_manager=None,
        debug_values=None,
        obs=None,
        decode_ctx=None,
        rank: Optional[int] = None,
        host_views: Optional[Mapping[int, object]] = None,
        runtime=None,
        local_to_uuid: Optional[Mapping[int, str]] = None,
        owns_host_kv: Optional[Callable[[object], bool]] = None,
        trajectory_tokens: Optional[Callable[..., object]] = None,
        commit_requested: Optional[Callable[[list], bool]] = None,
        group_geometry: Optional[tuple] = None,
        get_committer: Optional[Callable[[], object]] = None,
        coordinator=None,
        get_frontier_eviction_hook: Optional[Callable[[], object]] = None,
        commit_trajectory_frontier: Optional[Callable[..., None]] = None,
        prefix_cache_debug_stats: Optional[bool] = None,
        emit_prefix_cache_metric: Optional[Callable[..., None]] = None,
        prefix_host_resource_fields: Optional[Callable[[], dict]] = None,
        logger=logging,
    ) -> None:
        """Publish completed prompt pages after every D2H offload retires."""
        if not enable_prefix_cache or not local_sequence_ids:
            return
        from batchgen.prefix_reuse.commit import (
            build_prefix_commit_request,
            collect_group_pages_for_commit,
            retain_inserted_prefix_pages,
        )
        from batchgen.prefix_reuse.eviction import (
            commit_prefix_pages_with_capacity_retry,
        )

        resolved_coordinator = (
            coordinator if coordinator is not None else self.prefix_cache_coordinator
        )
        resolved_runtime = (
            runtime if runtime is not None else self.prefix_cache_runtime_config
        )
        resolved_debug_stats = (
            bool(self.prefix_cache_debug_stats)
            if prefix_cache_debug_stats is None
            else bool(prefix_cache_debug_stats)
        )
        resolved_rank = (
            rank if rank is not None else (rank_ctx.rank if rank_ctx is not None else self.rank)
        )
        resolved_local_to_uuid = (
            local_to_uuid if local_to_uuid is not None else seq_table.local_to_uuid
        )
        resolved_owns_host_kv = (
            owns_host_kv if owns_host_kv is not None else rank_ctx.owns_host_kv
        )
        resolved_tokens = (
            trajectory_tokens if trajectory_tokens is not None else traj_store.tokens
        )
        resolved_host_views = (
            host_views
            if host_views is not None
            else traj_store.host_views_by_group(
                kv_state=kv_state,
                prefix_reuse=self,
                core_engine=core_engine,
            )
        )
        resolved_geom = (
            group_geometry
            if group_geometry is not None
            else traj_store.group_geometry(
                decode_attn_tp_size=rank_ctx.decode_group_size,
                rank=resolved_rank,
            )
        )
        resolved_get_committer = (
            get_committer
            if get_committer is not None
            else (
                lambda: traj_store.get_or_build_committer(
                    rank_ctx=rank_ctx,
                    kv_state=kv_state,
                    prefix_reuse=self,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                )
            )
        )
        resolved_eviction_hook = (
            get_frontier_eviction_hook
            if get_frontier_eviction_hook is not None
            else traj_store.trajectory_frontier_eviction_hook
        )
        resolved_commit_requested = (
            commit_requested
            if commit_requested is not None
            else (lambda _seqs: traj_store.commit_requested(debug_values))
        )
        resolved_commit_frontier = (
            commit_trajectory_frontier
            if commit_trajectory_frontier is not None
            else (
                lambda *, seq, token_ids, commit_tokens: traj_store.commit_frontier(
                    seq=seq,
                    token_ids=token_ids,
                    commit_tokens=commit_tokens,
                    rank_ctx=rank_ctx,
                    kv_state=kv_state,
                    prefix_reuse=self,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                    logger=logger,
                )
            )
        )
        resolved_emit_metric = (
            emit_prefix_cache_metric
            if emit_prefix_cache_metric is not None
            else (
                lambda phase, **fields: (
                    obs._emit_prefix_cache_metric(decode_ctx, phase, **fields)
                    if obs is not None
                    else None
                )
            )
        )
        resolved_resource_fields = (
            prefix_host_resource_fields
            if prefix_host_resource_fields is not None
            else (
                lambda: (
                    obs._prefix_host_resource_fields(decode_ctx)
                    if obs is not None
                    else {}
                )
            )
        )

        page_tokens_by_group = {
            int(spec.group_id): int(spec.raw_page_tokens)
            for spec in resolved_runtime.group_specs
        }
        commit_sequences = [
            global_batch.get_sequence(resolved_local_to_uuid[local_idx])
            for local_idx in local_sequence_ids
        ]
        trajectory_frontier = resolved_commit_requested(commit_sequences)
        if trajectory_frontier:
            traj_store.write_units(
                local_sequence_ids,
                group_geometry=resolved_geom,
                rank=resolved_rank,
                get_committer=resolved_get_committer,
                local_to_uuid=resolved_local_to_uuid,
                global_batch=global_batch,
                runtime=resolved_runtime,
                trajectory_tokens=resolved_tokens,
            )
        for local_idx in local_sequence_ids:
            uuid = resolved_local_to_uuid[local_idx]
            seq = global_batch.get_sequence(uuid)
            if not resolved_owns_host_kv(seq):
                continue
            token_ids = resolved_tokens(
                seq, length=seq.prompt_length
            ).tolist()
            commit_tokens = (
                len(token_ids) // resolved_runtime.publish_boundary_tokens
            ) * resolved_runtime.publish_boundary_tokens
            if commit_tokens == 0:
                continue
            pages = collect_group_pages_for_commit(
                worker_views_by_group=resolved_host_views,
                sequence_id=seq.global_idx,
                commit_tokens=commit_tokens,
                raw_page_tokens_by_group=page_tokens_by_group,
            )
            request = build_prefix_commit_request(
                namespace_digest=prefix_namespace(seq, resolved_runtime.namespace_digest),
                token_ids=token_ids,
                publish_boundary_tokens=resolved_runtime.publish_boundary_tokens,
                pages_by_group=pages,
            )
            if request is None:
                continue

            commit_outcome = commit_prefix_pages_with_capacity_retry(
                request=request,
                coordinator=resolved_coordinator,
                worker_views_by_group=resolved_host_views,
                max_scan_nodes=resolved_runtime.max_nodes,
                frontier_hook=resolved_eviction_hook(),
            )
            result = commit_outcome.commit_result
            commit_handle = int(result.active_attachment_handle)
            if result.inserted_nodes and not commit_handle:
                raise RuntimeError(
                    "prefix commit inserted pages without protecting the active sequence"
                )
            if commit_handle:
                state = self.prefix_sequence_states.get(seq.global_idx)
                if state is None:
                    resolved_coordinator.release_attachment(commit_handle)
                    raise RuntimeError(
                        "prefix commit has no active sequence state"
                    )
                self.append_commit_handle(seq.global_idx, commit_handle)
            retained = retain_inserted_prefix_pages(
                commit_result=result,
                request=request,
                worker_views_by_group=resolved_host_views,
                sequence_id=seq.global_idx,
            )
            seq.share_owned_pages(
                len(retained.get(0, ())), where="prefix commit retain"
            )
            if trajectory_frontier:
                resolved_commit_frontier(
                    seq=seq,
                    token_ids=token_ids,
                    commit_tokens=commit_tokens,
                )
            logger.info(
                "[PREFIX_CACHE] Rank %s committed sequence=%s tokens=%s "
                "inserted_nodes=%s retained_pages=%s",
                resolved_rank,
                seq.global_idx,
                result.committed_tokens,
                result.inserted_nodes,
                sum(len(value) for value in retained.values()),
            )
            if resolved_debug_stats:
                eviction = commit_outcome.eviction_result
                resolved_emit_metric(
                    "prefix_host_commit",
                    sequence_id=int(seq.global_idx),
                    committed_tokens=int(result.committed_tokens),
                    inserted_nodes=int(result.inserted_nodes),
                    existing_nodes=int(result.existing_nodes),
                    retained_pages=sum(
                        len(value) for value in retained.values()
                    ),
                    retry_evicted_nodes=(
                        int(eviction.evicted_nodes)
                        if eviction is not None
                        else 0
                    ),
                    retry_protected_nodes=(
                        int(eviction.protected_nodes)
                        if eviction is not None
                        else 0
                    ),
                    retry_freed_group_entries=(
                        int(eviction.freed_group_entries)
                        if eviction is not None
                        else 0
                    ),
                    retry_freed_page_handles=(
                        int(eviction.freed_page_handles)
                        if eviction is not None
                        else 0
                    ),
                    **resolved_resource_fields(),
                )


def release_pool_segments(
    host_views: Mapping[int, object], sids: Iterable[int]
) -> None:
    """Release and unregister freed pool segments on every Host view.

    One segment at a time, and for each segment one view at a time: release its
    pages, then unregister it.
    """
    for sid in sids:
        for view in host_views.values():
            view.release_sequence_pages([sid])
            view.unregister_sequences([sid])
