"""Owned prefix-reuse state and admission digest helpers.

``PrefixReuseState`` is a non-leaf worker component by design.  It owns the
prefix sequence states, pool pseudo-sid namespace/refcounts, digest cache and
credit latches.  It imports ``PrefixCacheSequenceState`` because that object is
the prefix-cache state representation, so this component is deliberately not
an invariant-5 leaf.  It never resolves worker identities: callers pass plain
global ids, candidate ids, live-id collections and token accessors.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own one worker rank's prefix-reuse sequence states, pool pseudo-sid "
        "namespace/refcounts, digest cache, and shared-prefix credit latches."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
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
        "batchgen.prefix_reuse.commit",
        "batchgen.prefix_reuse.config",
        "batchgen.prefix_reuse.eviction",
        "batchgen.prefix_reuse.prefill",
    ),
}

import hashlib
import logging
import time
from dataclasses import replace
from typing import Callable, Collection, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import numpy as np


class PrefixSequenceStateMissingError(KeyError):
    """A prefix commit handle arrived for a global id with no installed state.

    Raised by ``PrefixReuseState.append_commit_handle``.  The prefix-cache
    coordinator call site keeps its own get()+release+raise precheck (it must
    release the handle it holds before failing); this named error is the
    owner-side backstop for every other appender.
    """


class PrefixReuseState:
    """State owner for prefix reuse; identity resolution stays with callers."""

    def __init__(self, *, rank: int = 0, world_size: int = 1) -> None:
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
        self.prefix_cache_debug_stats = {}
        self.prefix_cache_runtime_config = None
        self.shared_prefix_admission = None
        self.prefix_rank_cost_profiles = {}

    def next_pool_segment_sid(self) -> int:
        self.pool_sid_counter += 1
        return -(self.rank + 1 + self.world_size * self.pool_sid_counter)

    def update_prefix_cache_state(
        self,
        *,
        coordinator: Optional[Any] = None,
        debug_stats: Optional[dict] = None,
        runtime_config: Optional[Any] = None,
        shared_prefix_admission: Optional[Any] = None,
        rank_cost_profiles: Optional[dict] = None,
    ) -> None:
        if coordinator is not None:
            self.prefix_cache_coordinator = coordinator
        if debug_stats is not None:
            self.prefix_cache_debug_stats = dict(debug_stats)
        if runtime_config is not None:
            self.prefix_cache_runtime_config = runtime_config
        if shared_prefix_admission is not None:
            self.shared_prefix_admission = shared_prefix_admission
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

    def suspend_shared_prefix_credit(self, reason: str, *, rank: Optional[int] = None) -> bool:
        """Trip the one-round credit latch; return whether it changed state."""
        if not self.shared_prefix_credit_applied:
            return False
        self.shared_prefix_credit_applied = False
        if self.shared_prefix_credit_suspended:
            return False
        self.shared_prefix_credit_suspended = True
        if rank == 0:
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
        shared_prefix_admission: bool,
        enable_prefix_cache: bool,
        pool_enabled: bool,
        prefill_pool_page_budget,
    ) -> bool:
        return bool(
            shared_prefix_admission
            and enable_prefix_cache
            and not self.shared_prefix_credit_suspended
            and pool_enabled
            and prefill_pool_page_budget is not None
        )

    def prefix_page_digests(
        self,
        *,
        global_id: int,
        prompt_length: int,
        page_size: int,
        tokens_for: Callable[[], Iterable[int]],
    ) -> Tuple[int, ...]:
        cached = self.prefix_page_digest_cache.get(global_id)
        if cached is not None:
            return cached
        shareable = (int(prompt_length) - 1) // int(page_size)
        if shareable <= 0:
            self.prefix_page_digest_cache[global_id] = ()
            return ()
        token_array = np.ascontiguousarray(np.asarray(list(tokens_for()), dtype=np.int64))
        digests = []
        running = b"\x00" * 16
        for page in range(shareable):
            block = token_array[page * int(page_size):(page + 1) * int(page_size)]
            running = hashlib.blake2b(running + block.tobytes(), digest_size=16).digest()
            digests.append(int.from_bytes(running[:8], "big", signed=False))
        chain = tuple(digests)
        self.prefix_page_digest_cache[global_id] = chain
        return chain

    def prune_prefix_page_digest_cache(self, live_global_ids: Collection[int]) -> None:
        live = {int(value) for value in live_global_ids}
        for global_id in list(self.prefix_page_digest_cache):
            if global_id not in live:
                del self.prefix_page_digest_cache[global_id]

    def admission_shared_prefix_segments(
        self,
        all_candidates: List[str],
        *,
        sequence_for: Callable[[str], object],
        tokens_for: Callable[[object], Iterable[int]],
        credit_enabled: bool,
    ) -> Dict[str, Tuple[Tuple[int, int], ...]]:
        if not credit_enabled:
            return {}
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
        owns_local_sequence: Callable[[object], bool],
        owns_host_kv: Callable[[object], bool],
        trajectory_tokens: Callable[..., object],
        coordinator,
        runtime,
        commit_requested: Callable[[list], bool],
        lookup_trajectory_frontiers: Callable[[List[str]], None],
        pool_enabled: Callable[[], bool],
        plan_prefill_pool_wave: Callable[[List[str], dict], object],
        huggingface_ckpt_name: str,
        replace_prefix_lookup_hits: Callable[[list, dict, List[int]], None],
        settle_trajectory_restore_plan: Callable[[list, dict, str], None],
    ):
        """Attach page-aligned cached prefixes and plan any in-wave pool."""
        from batchgen.prefix_reuse.prefill import (
            PrefixCacheSequenceState,
            lookup_prefix_cache_for_prefill,
        )

        served = [
            uuid for uuid in prefill_uuids
            if owns_local_sequence(global_batch.get_sequence(uuid))
        ]
        owned = [
            uuid for uuid in served
            if owns_host_kv(global_batch.get_sequence(uuid))
        ]
        if not served:
            return None
        prefix_states = {}
        if owned:
            prompt_token_ids = []
            for uuid in owned:
                seq = global_batch.get_sequence(uuid)
                prompt_token_ids.append(
                    trajectory_tokens(seq, length=seq.prompt_length).tolist()
                )
            lookup = lookup_prefix_cache_for_prefill(
                coordinator=coordinator,
                namespace_digest=runtime.namespace_digest,
                prompt_token_ids=prompt_token_ids,
                page_size_tokens=runtime.group_specs[0].raw_page_tokens,
                num_groups=len(runtime.group_specs),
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
        if owned and commit_requested(
            [global_batch.get_sequence(uuid) for uuid in served]
        ):
            lookup_trajectory_frontiers(owned)
        pool_wave = None
        if pool_enabled():
            pool_wave = plan_prefill_pool_wave(served, prefix_states)
            if pool_wave is None:
                from batchgen.prefix_reuse.config import (
                    prefix_reuse_requires_prefill_pool,
                    require_prefix_cache_model_support,
                )
                if prefix_reuse_requires_prefill_pool(
                    require_prefix_cache_model_support(huggingface_ckpt_name)
                ):
                    seqs = [global_batch.get_sequence(uuid) for uuid in served]
                    replace_prefix_lookup_hits(
                        seqs, prefix_states, [0] * len(seqs)
                    )
        else:
            settle_trajectory_restore_plan(
                [global_batch.get_sequence(uuid) for uuid in served],
                {},
                "the prefill prefix pool is off, so no plan materializes a "
                "frontier",
            )
        return pool_wave

    def commit_for_prefill(
        self,
        local_sequence_ids,
        *,
        enable_prefix_cache: bool,
        rank: int,
        host_views: Mapping[int, object],
        runtime,
        global_batch,
        local_to_uuid: Mapping[int, str],
        owns_host_kv: Callable[[object], bool],
        trajectory_tokens: Callable[..., object],
        commit_requested: Callable[[list], bool],
        traj_store,
        group_geometry: tuple,
        get_committer: Callable[[], object],
        coordinator,
        get_frontier_eviction_hook: Callable[[], object],
        commit_trajectory_frontier: Callable[..., None],
        prefix_cache_debug_stats: bool,
        emit_prefix_cache_metric: Callable[..., None],
        prefix_host_resource_fields: Callable[[], dict],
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

        page_tokens_by_group = {
            int(spec.group_id): int(spec.raw_page_tokens)
            for spec in runtime.group_specs
        }
        commit_sequences = [
            global_batch.get_sequence(local_to_uuid[local_idx])
            for local_idx in local_sequence_ids
        ]
        trajectory_frontier = commit_requested(commit_sequences)
        if trajectory_frontier:
            traj_store.write_units(
                local_sequence_ids,
                group_geometry=group_geometry,
                rank=rank,
                get_committer=get_committer,
                local_to_uuid=local_to_uuid,
                global_batch=global_batch,
                runtime=runtime,
                trajectory_tokens=trajectory_tokens,
            )
        for local_idx in local_sequence_ids:
            uuid = local_to_uuid[local_idx]
            seq = global_batch.get_sequence(uuid)
            if not owns_host_kv(seq):
                continue
            token_ids = trajectory_tokens(
                seq, length=seq.prompt_length
            ).tolist()
            commit_tokens = (
                len(token_ids) // runtime.publish_boundary_tokens
            ) * runtime.publish_boundary_tokens
            if commit_tokens == 0:
                continue
            pages = collect_group_pages_for_commit(
                worker_views_by_group=host_views,
                sequence_id=seq.global_idx,
                commit_tokens=commit_tokens,
                raw_page_tokens_by_group=page_tokens_by_group,
            )
            request = build_prefix_commit_request(
                namespace_digest=runtime.namespace_digest,
                token_ids=token_ids,
                publish_boundary_tokens=runtime.publish_boundary_tokens,
                pages_by_group=pages,
            )
            if request is None:
                continue

            commit_outcome = commit_prefix_pages_with_capacity_retry(
                request=request,
                coordinator=coordinator,
                worker_views_by_group=host_views,
                max_scan_nodes=runtime.max_nodes,
                frontier_hook=get_frontier_eviction_hook(),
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
                    coordinator.release_attachment(commit_handle)
                    raise RuntimeError(
                        "prefix commit has no active sequence state"
                    )
                self.append_commit_handle(seq.global_idx, commit_handle)
            retained = retain_inserted_prefix_pages(
                commit_result=result,
                request=request,
                worker_views_by_group=host_views,
                sequence_id=seq.global_idx,
            )
            seq.share_owned_pages(
                len(retained.get(0, ())), where="prefix commit retain"
            )
            if trajectory_frontier:
                commit_trajectory_frontier(
                    seq=seq,
                    token_ids=token_ids,
                    commit_tokens=commit_tokens,
                )
            logger.info(
                "[PREFIX_CACHE] Rank %s committed sequence=%s tokens=%s "
                "inserted_nodes=%s retained_pages=%s",
                rank,
                seq.global_idx,
                result.committed_tokens,
                result.inserted_nodes,
                sum(len(value) for value in retained.values()),
            )
            if prefix_cache_debug_stats:
                eviction = commit_outcome.eviction_result
                emit_prefix_cache_metric(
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
                    **prefix_host_resource_fields(),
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
