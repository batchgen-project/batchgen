"""State owner for the worker's node-shared trajectory and frontier state.

``TrajectoryStore`` is a non-leaf worker component by design.  It owns the
trajectory book, frontier lifecycle objects and their small pieces of lazy
state; orchestration, collectives, allocator transactions and identity
resolution deliberately remain on ``BatchGenWorker``.  In particular this
module never resolves worker-owned identities.

The per-sequence recurrent (KDA) state is model-owned, so this module never
imports a model package: the worker injects ``recurrent_state_owner``, a
callable returning the owner the served model declares through its parallel
strategy manager, or ``None`` for a model that keeps no such state.  The owner
exposes ``state_manager`` and ``slot_manager`` (both ``None`` until the pools
exist) and ``free_sequences(ids)``; every call site resolves it lazily, so a
model without the state is a no-op or a raise exactly where it was.  The
trajectory modules are imported inside the builders, matching the old lazy
timing.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Single-writer owner of the worker rank's node-shared trajectory book, "
        "frontier committer/restorer, KDA record store, and per-pass frontier "
        "mirror state."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "TrajectoryStore._parallel_manager",
        "TrajectoryStore.trajectory_book",
        "TrajectoryStore.trajectory_memfd",
        "TrajectoryStore.trajectory_pool_capacity_signature",
        "TrajectoryStore.trajectory_frontier_committer",
        "TrajectoryStore.trajectory_restorer",
        "TrajectoryStore.kda_record_store",
        "TrajectoryStore.trajectory_attachments",
        "TrajectoryStore.trajectory_arena_payload",
        "TrajectoryStore.trajectory_mirrored_restores",
        "TrajectoryStore.trajectory_session_groups",
        "TrajectoryStore.kda_record_map_memfd_identity",
        "TrajectoryStore.buffer_pool",
        "TrajectoryStore.buffer_pool_generation",
        "TrajectoryStore.retired_buffer_pools",
        "TrajectoryStore.query_book_shm_prefix",
        "TrajectoryStore.max_pool_size",
        "TrajectoryStore.input_ids_pool_size_gb",
    ),
    "allowed_collaborators": (
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.prefix_reuse.kda_record_map",
        "batchgen.prefix_reuse.kda_record_store",
        "batchgen.prefix_reuse.trajectory_commit",
        "batchgen.prefix_reuse.trajectory_frontier",
        "batchgen.prefix_reuse.trajectory_restore",
    ),
}

import logging
from typing import Any, Callable, Iterable, Optional


class TrajectoryStore:
    """Owned trajectory state; deliberately not an invariant-5 leaf.

    The release contract is intentionally split across owners: attachment
    release, arena rollback, pool-segment release, prefix-state pop and
    coordinator release stay separate and are ordered by the worker.
    """

    def __init__(self, recurrent_state_owner: Optional[Callable[[], Any]] = None) -> None:
        self._recurrent_state_owner = recurrent_state_owner
        self._parallel_manager = None
        # The spelling mirrors the old worker fields, minus the leading
        # underscore.  ``None`` is the eager sentinel required by S1.
        self.trajectory_book = None
        self.trajectory_memfd = None
        self.trajectory_pool_capacity_signature = None
        self.trajectory_frontier_committer = None
        self.trajectory_restorer = None
        # The per-sequence KDA record store (the DEFAULT host lifecycle,
        # 方案甲) -- a different store from the frontier committer above,
        # which serves the optional prefix-reuse channel. None until built,
        # and permanently None for a model without recurrent state.
        self.kda_record_store = None
        self.trajectory_attachments = {}
        self.trajectory_arena_payload = {}
        self.trajectory_mirrored_restores = {}
        self.trajectory_session_groups = None
        self.kda_record_map_memfd_identity = None
        self.buffer_pool = None
        self.buffer_pool_generation = 0
        self.retired_buffer_pools = []
        self.query_book_shm_prefix = None
        self.max_pool_size = 0
        self.input_ids_pool_size_gb = 0.0
        # Kept as a field rather than a module import so flag-off construction
        # does not load the optional frontier implementation.
        try:
            from batchgen.prefix_reuse.trajectory_commit import PREFIX
        except ImportError:
            PREFIX = "TRAJECTORY_FRONTIER"
        self.FRONTIER_PREFIX = PREFIX

    # ------------------------------ token-book accessors -----------------

    def install_book(self, *, book, memfd) -> None:
        """Bind the node-shared trajectory book and its backing memfd."""
        self.trajectory_memfd = memfd
        self.trajectory_book = book

    def update_trajectory_buffer_state(
        self,
        *,
        kda_record_map_memfd_identity: Optional[Any] = None,
        buffer_pool: Optional[Any] = None,
        buffer_pool_generation: Optional[int] = None,
        retired_buffer_pools: Optional[list] = None,
        query_book_shm_prefix: Optional[str] = None,
        max_pool_size: Optional[int] = None,
        input_ids_pool_size_gb: Optional[float] = None,
    ) -> None:
        if kda_record_map_memfd_identity is not None:
            self.kda_record_map_memfd_identity = kda_record_map_memfd_identity
        if buffer_pool is not None:
            self.buffer_pool = buffer_pool
        if buffer_pool_generation is not None:
            self.buffer_pool_generation = int(buffer_pool_generation)
        if retired_buffer_pools is not None:
            self.retired_buffer_pools = list(retired_buffer_pools)
        if query_book_shm_prefix is not None:
            self.query_book_shm_prefix = str(query_book_shm_prefix)
        if max_pool_size is not None:
            self.max_pool_size = int(max_pool_size)
        if input_ids_pool_size_gb is not None:
            self.input_ids_pool_size_gb = float(input_ids_pool_size_gb)

    def record_capacity_signature(self, signature) -> bool:
        """Store a new capacity signature; return False when unchanged."""
        if self.trajectory_pool_capacity_signature == signature:
            return False
        self.trajectory_pool_capacity_signature = signature
        return True

    def record_attachment(self, global_id: int, attachment) -> None:
        """Attach a live frontier restore handle to a sequence."""
        self.trajectory_attachments[int(global_id)] = attachment

    def pop_attachment(self, global_id: int, default=None):
        """Remove and return a sequence's live frontier attachment."""
        return self.trajectory_attachments.pop(int(global_id), default)

    def reset_pass_mirror(self) -> None:
        """Clear per-pass mirrored frontier arenas and restore decisions."""
        self.trajectory_arena_payload = {}
        self.trajectory_mirrored_restores = {}

    def set_pass_mirror(self, *, arena_payload: dict, mirrored_restores: dict) -> None:
        """Adopt the serve-group leader's per-pass mirrored frontier payloads."""
        self.trajectory_arena_payload = dict(arena_payload)
        self.trajectory_mirrored_restores = dict(mirrored_restores)

    def clear_arena_payload(self) -> None:
        """Clear per-pass arena payloads after frontier finalization."""
        self.trajectory_arena_payload = {}

    def slot_for(self, uuid: str) -> int:
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        return self.trajectory_book.slot_for(uuid)

    def has_sequence(self, uuid: str) -> bool:
        return bool(self.trajectory_book is not None and self.trajectory_book.has_sequence(uuid))

    def metadata(self, slot: int):
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        return self.trajectory_book.metadata(slot)

    def append_token(self, slot: int, token_id: int) -> int:
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        return self.trajectory_book.append_token(slot, int(token_id))

    def append_tokens(self, slots, token_ids) -> None:
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        self.trajectory_book.append_tokens(slots, token_ids)

    def generated_tokens(self, slot):
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        return self.trajectory_book.generated_tokens(slot)

    def decoded_tokens_for_sequence(self, uuid: str):
        """Return generated tokens for ``uuid`` from its active trajectory reservation."""
        if self.trajectory_book is None:
            raise RuntimeError(f"sequence {uuid} has no active trajectory slot")
        try:
            slot = self.trajectory_book.slot_for(uuid)
        except KeyError as exc:
            raise RuntimeError(
                f"sequence {uuid} has no active trajectory reservation"
            ) from exc
        return self.trajectory_book.generated_tokens(slot)

    def copy_span_to(self, slot, out, *, start: int, length: int) -> None:
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        self.trajectory_book.copy_span_to(slot, out, start=int(start), length=int(length))

    def release(self, slot: int) -> None:
        if self.trajectory_book is not None:
            self.trajectory_book.release(slot)

    def synchronize_metadata(self, slot: int, **fields: int) -> None:
        if self.trajectory_book is not None:
            self.trajectory_book.synchronize_metadata(slot, **fields)

    def reservation_total_capacity(self, model_context_length: int) -> int:
        return self.trajectory_book.reservation_total_capacity(model_context_length)

    def reservation_free_count(self, model_context_length: int) -> int:
        return self.trajectory_book.reservation_free_count(model_context_length)

    def trajectory_frontier_eviction_hook(self):
        """The frontier eviction seam, or None when no frontier is committed."""
        committer = self.trajectory_frontier_committer
        if committer is None:
            return None
        return committer.on_prefix_pages_released

    def bind_parallel_manager(self, parallel_manager) -> None:
        """Bind the model's parallel strategy manager for recurrent-state lookup.

        Replaces passing a bound worker method into ``TrajectoryStore.__init__``
        so the store never holds a reference back to ``BatchGenWorker``.
        """
        self._parallel_manager = parallel_manager

    def publish_pool_capacity(
        self, *, response_queue, rank: int, model_context_length: int
    ) -> None:
        """Publish derived scheduling capacity once rank zero has a response queue."""
        if rank != 0 or response_queue is None or self.trajectory_book is None:
            return
        signature = (
            self.trajectory_book.reservation_total_capacity(model_context_length),
            self.trajectory_book.reservation_free_count(model_context_length),
            self.trajectory_book.free_page_count,
            self.trajectory_book.active_count,
            self.trajectory_book.largest_free_extent_pages,
        )
        if self.trajectory_pool_capacity_signature == signature:
            return
        self.trajectory_pool_capacity_signature = signature
        response_queue.put({
            "type": "trajectory_pool_capacity",
            "capacity_semantics_version": 1,
            "total_capacity": signature[0],
            "capacity": signature[0],
            "free_reservations": signature[1],
            "free_pages": signature[2],
            "active_count": signature[3],
            "largest_free_extent_pages": signature[4],
        })

    # ------------------------------- optional KDA state -------------------

    def _state_owner(self):
        """The model's recurrent-state owner, or ``None`` when it keeps none."""
        if self._recurrent_state_owner is not None:
            return self._recurrent_state_owner()
        declares = getattr(self._parallel_manager, "recurrent_state_owner", None)
        return None if declares is None else declares()

    def _owner_state_manager(self):
        """The owner's state manager as it is now, pools built or not."""
        owner = self._state_owner()
        return None if owner is None else owner.state_manager

    def kda_state_manager(self):
        """Return the optional KDA state manager, or ``None`` when absent."""
        owner = self._state_owner()
        if owner is None or owner.slot_manager is None:
            return None
        return owner.state_manager

    def free_kda_sequences(self, global_sequence_ids: Iterable[int]) -> None:
        """Free KDA slots; a no-op for a model that keeps no such state."""
        ids = list(global_sequence_ids)
        if not ids:
            return
        owner = self._state_owner()
        if owner is not None and owner.slot_manager is not None:
            owner.free_sequences(ids)

    def kda_stats(self) -> tuple[int, int]:
        """Return ``(configured_slots, live_slots)`` for memory diagnostics."""
        kda_slots = kda_live = -1
        try:
            manager = self._owner_state_manager()
            if manager is not None:
                # The pools are deliberately kept across a rebuild, so their
                # slot count must stay FLAT; a growing one would mean the
                # reuse decision stopped matching.
                kda_slots = int(manager.config.num_state_items)
                kda_live = len(manager.sequence_state_items)
        except Exception:
            # Observability must not take down the switch it observes: a
            # half-initialized manager raises AttributeError/TypeError here,
            # and the -1 sentinel is a readable "unknown" in the line. A value
            # read before the failure is kept.
            pass
        return kda_slots, kda_live

    def fold_session_groups(self, gathered, *, rank: int = 0, logger=logging) -> None:
        """Fold the rank-identical frontier summaries, preserving lazy timing."""
        summaries = [
            entry.get("frontier_sessions")
            for entry in gathered
            if isinstance(entry, dict) and entry.get("frontier_sessions")
        ]
        if not summaries and self.trajectory_session_groups is None:
            return
        from batchgen.prefix_reuse.trajectory_frontier import TrajectorySessionGroupIndex

        index = self.trajectory_session_groups
        if index is None:
            index = TrajectorySessionGroupIndex()
            self.trajectory_session_groups = index
        changed = index.fold(summaries)
        if changed:
            logger.info(
                "[TRAJECTORY_FRONTIER] Rank %s folded %s session-group "
                "change(s) from %s leader summary/summaries: %s session(s) "
                "now pinnable",
                rank,
                changed,
                len(summaries),
                len(index),
            )

    # ------------------------------- frontier builders -------------------

    def build_committer(
        self,
        *,
        rank: int,
        runtime,
        group_geometry: tuple,
        unit_count: int,
        host_views_provider: Callable[[], Any],
        next_pseudo_sid: Callable[[], int],
    ):
        """Lazily build the frontier committer, including its optional imports.

        ``group_geometry`` is the live attention group (size, rank-in-group,
        leader) and ``unit_count`` is the RECORD's head-unit count -- a
        property of the model (its largest implemented attention group size),
        owned by ``parallel_declaration.max_supported_attention_group_size``
        and passed in by the worker, never re-derived here.
        """
        if self.trajectory_frontier_committer is not None:
            return self.trajectory_frontier_committer
        from batchgen.prefix_reuse.trajectory_commit import (
            HostKVSnapshotArenaAllocator,
            KDAStateSnapshotReader,
            TrajectoryFrontierCommitter,
            TrajectoryStateUnavailable,
            profile_from_kda_state_config,
        )

        manager = self._owner_state_manager()
        if manager is None:
            raise TrajectoryStateUnavailable(
                "prefix_trajectory_commit needs a live KDA state pool; this "
                "deployment has none"
            )
        page_tokens = int(runtime.group_specs[0].raw_page_tokens)
        page_bytes = int(runtime.host_page_bytes_all_layers)
        group_size, group_rank, is_leader = group_geometry
        self.trajectory_frontier_committer = TrajectoryFrontierCommitter(
            rank=rank,
            page_tokens=page_tokens,
            host_page_bytes_all_layers=page_bytes,
            group_size=group_size,
            group_rank=group_rank,
            unit_count=int(unit_count),
            owns_registry=is_leader,
            arena_allocator=HostKVSnapshotArenaAllocator(
                host_views_provider=host_views_provider,
                page_tokens=page_tokens,
                host_page_bytes_all_layers=page_bytes,
                next_pseudo_sid=next_pseudo_sid,
            ),
            snapshot_reader=KDAStateSnapshotReader(
                state_manager_provider=self._owner_state_manager,
                profile=profile_from_kda_state_config(manager.config),
            ),
        )
        return self.trajectory_frontier_committer

    def build_restorer(
        self,
        *,
        rank: int,
        host_views_provider: Callable[[], Any],
        next_pseudo_sid: Callable[[], int],
    ):
        """Lazily build the restorer after a committer exists."""
        if self.trajectory_frontier_committer is None:
            return None
        if self.trajectory_restorer is not None:
            return self.trajectory_restorer
        from batchgen.prefix_reuse.trajectory_restore import (
            HostKVSnapshotArenaReader,
            KDAStateSnapshotWriter,
            TrajectoryRestorer,
        )

        committer = self.trajectory_frontier_committer
        self.trajectory_restorer = TrajectoryRestorer(
            rank=rank,
            committer=committer,
            arena_reader=HostKVSnapshotArenaReader(
                host_views_provider=host_views_provider,
                next_pseudo_sid=next_pseudo_sid,
            ),
            state_writer=KDAStateSnapshotWriter(
                state_manager_provider=self._owner_state_manager,
                profile=committer.rank_profile,
            ),
            attention_group_size=committer.group_size,
            group_rank=committer.group_rank,
        )
        return self.trajectory_restorer

    def build_kda_record_store(
        self,
        *,
        rank: int,
        group_geometry: tuple,
        unit_count: int,
        host_views_provider: Callable[[], Any],
        next_pseudo_sid: Callable[[], int],
        page_tokens: int,
        host_page_bytes_all_layers: int,
        shared_map_factory: Callable[[int], Any],
    ):
        """Lazily build the per-sequence KDA record store (one per rank).

        ``None`` for a model that keeps no recurrent state: the lifecycle has
        no state to carry, which is the structural absence of the pools, not
        a configuration gate.  The store shares the pool-segment negative
        pseudo-sid namespace and the Host-KV page machinery with the frontier
        committer, but keeps its own records: lifecycle and prefix reuse
        never share a record.

        ``shared_map_factory(record_pages)`` attaches the node's durable
        sequence-id -> pages map (the restart-survival home of the store's
        map), sized to exactly ``record_pages`` Host pages per record; it is
        called only here, after the model proved it keeps recurrent state.
        """
        if self.kda_record_store is not None:
            return self.kda_record_store
        manager = self._owner_state_manager()
        if manager is None:
            return None
        from batchgen.prefix_reuse.kda_record_store import (
            KDARecordStore,
            record_page_count,
        )
        from batchgen.prefix_reuse.trajectory_commit import (
            HostKVSnapshotArenaAllocator,
            KDAStateSnapshotReader,
            profile_from_kda_state_config,
        )
        from batchgen.prefix_reuse.trajectory_restore import (
            HostKVSnapshotArenaReader,
            KDAStateSnapshotWriter,
        )

        group_size, group_rank, _is_leader = group_geometry
        rank_profile = profile_from_kda_state_config(manager.config)
        shared_map = shared_map_factory(
            record_page_count(
                rank_profile=rank_profile,
                group_size=int(group_size),
                unit_count=int(unit_count),
                host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            )
        )
        self.kda_record_store = KDARecordStore(
            rank=int(rank),
            group_size=int(group_size),
            group_rank=int(group_rank),
            unit_count=int(unit_count),
            rank_profile=rank_profile,
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
            arena_allocator=HostKVSnapshotArenaAllocator(
                host_views_provider=host_views_provider,
                page_tokens=int(page_tokens),
                host_page_bytes_all_layers=int(host_page_bytes_all_layers),
                next_pseudo_sid=next_pseudo_sid,
            ),
            arena_reader=HostKVSnapshotArenaReader(
                host_views_provider=host_views_provider,
                next_pseudo_sid=next_pseudo_sid,
            ),
            snapshot_reader=KDAStateSnapshotReader(
                state_manager_provider=self._owner_state_manager,
                profile=rank_profile,
            ),
            state_writer=KDAStateSnapshotWriter(
                state_manager_provider=self._owner_state_manager,
                profile=rank_profile,
            ),
            shared_map=shared_map,
        )
        return self.kda_record_store

    def arena_from_payload(self, entry: dict):
        from batchgen.prefix_reuse.trajectory_commit import SnapshotArena

        return SnapshotArena(
            storage_handle=0,
            pseudo_sid=int(entry["pseudo_sid"]),
            page_ids_by_group={
                int(group_id): tuple(int(page) for page in pages)
                for group_id, pages in entry["pages"].items()
            },
            pages_per_group=int(entry["pages_per_group"]),
            capacity_bytes=int(entry["capacity_bytes"]),
            payload_bytes=0,
            unit_count=int(entry["unit_count"]),
        )

    def restore_fields(self) -> dict:
        fields = {}
        if self.trajectory_restorer is not None:
            fields.update(self.trajectory_restorer.counters())
        # Placement telemetry is replicated even on ranks without a restorer.
        index = self.trajectory_session_groups
        if index is not None:
            fields["trajectory_group_honored_on_owner"] = int(index.honored_on_owner)
            fields["trajectory_group_placed_offgroup"] = int(index.placed_offgroup)
        return fields

    def commit_requested(self, debug_payload) -> bool:
        """Resolve the batch debug flag without importing it in the worker."""
        from batchgen.prefix_reuse.trajectory_commit import trajectory_commit_enabled

        return trajectory_commit_enabled(debug_payload)

    @staticmethod
    def group_geometry(*, decode_attn_tp_size: int, rank: int) -> tuple:
        G = int(decode_attn_tp_size)
        group_rank = int(rank % G) if G > 1 else 0
        return G, group_rank, group_rank == 0

    @staticmethod
    def commit_tokens(runtime, seq) -> int:
        if runtime is None:
            return 0
        boundary = int(runtime.publish_boundary_tokens)
        prompt_length = int(getattr(seq, "prompt_length", 0) or 0)
        commit_tokens = (prompt_length // boundary) * boundary
        if commit_tokens == 0 or commit_tokens != prompt_length:
            return 0
        return commit_tokens

    def release_attachments(self, global_sequence_ids: Iterable[int], *, rank: int = 0) -> None:
        """Release only trajectory attachments; coordinator ordering stays outside."""
        if not self.trajectory_attachments:
            return
        restorer = self.trajectory_restorer
        for sequence_id in global_sequence_ids:
            attachment = self.trajectory_attachments.pop(int(sequence_id), None)
            if attachment is None or restorer is None:
                continue
            try:
                restorer.release(attachment)
            except Exception:
                logging.exception(
                    "Rank %s: releasing the trajectory attachment of sequence "
                    "%s failed; its frontier stays pinned",
                    rank,
                    int(sequence_id),
                )

    def rollback_reservations(self, global_sequence_ids: Iterable[int], *, rank: int = 0) -> None:
        """Rollback only trajectory arenas; pool/prefix release stays separate."""
        committer = self.trajectory_frontier_committer
        if committer is None:
            return
        for sequence_id in global_sequence_ids:
            sequence_id = int(sequence_id)
            self.trajectory_arena_payload.pop(sequence_id, None)
            self.trajectory_mirrored_restores.pop(sequence_id, None)
            try:
                committer.rollback_reservation(sequence_id=sequence_id)
            except Exception:
                logging.exception(
                    "[TRAJECTORY_FRONTIER] Rank %s: could not give back the "
                    "reserved snapshot arena of sequence %s",
                    rank,
                    sequence_id,
                )

    def restore_payload(
        self, *, group_size: int, is_leader: bool, planned_boundary_for
    ) -> dict:
        if group_size <= 1 or not is_leader or not self.trajectory_attachments:
            return {}
        committer = self.trajectory_frontier_committer
        if committer is None:
            return {}
        payload = {}
        for global_id, attachment in sorted(self.trajectory_attachments.items()):
            # Only attachments the wave plan actually restores ride the mirror:
            # a planned boundary that disagrees with the attachment is stale.
            if planned_boundary_for(int(global_id)) != int(attachment.boundary_tokens):
                continue
            arena = committer.arena_for(attachment.storage_handle)
            if arena is None:
                continue
            payload[int(global_id)] = {
                "session_key": str(attachment.session_key),
                "boundary_tokens": int(attachment.boundary_tokens),
                "lcp_tokens": int(attachment.lcp_tokens),
                "owning_group_id": int(attachment.owning_group_id),
                "unit_count": int(arena.unit_count),
                "pseudo_sid": int(arena.pseudo_sid),
                "pages_per_group": int(arena.pages_per_group),
                "capacity_bytes": int(arena.capacity_bytes),
                "pages": {
                    int(group_id): [int(page) for page in pages]
                    for group_id, pages in arena.page_ids_by_group.items()
                },
            }
        return payload

    def session_summary(self, *, group_size: int, is_leader: bool, rank: int) -> dict:
        if group_size <= 1 or not is_leader:
            return {}
        committer = self.trajectory_frontier_committer
        if committer is None or not committer.owns_registry:
            return {}
        sessions = committer.registry.session_group_summary()
        return {
            "group_id": int(rank // group_size),
            "sessions": {
                str(session_key): [
                    int(owning_group_id),
                    int(boundary_tokens),
                    str(index_key),
                ]
                for session_key, (
                    owning_group_id,
                    boundary_tokens,
                    index_key,
                ) in sessions.items()
            },
        }

    def adopt_mirrored_arenas(self, arenas: dict, *, committer) -> None:
        if not arenas:
            return
        for global_id, entry in arenas.items():
            committer.adopt_arena(
                sequence_id=int(global_id),
                arena=self.arena_from_payload(entry),
            )

    def reserve_arenas(
        self,
        uuids,
        *,
        group_geometry: tuple,
        get_committer: Callable[[], Any],
        runtime,
        global_batch,
        owns_host_kv: Callable[[Any], bool],
        trajectory_tokens: Callable[..., Any],
    ) -> dict:
        """Pre-allocate each committing sequence's U-unit snapshot arena."""
        group_size, _group_rank, is_leader = group_geometry
        if group_size <= 1 or not is_leader:
            return {}
        committer = get_committer()
        page_tokens = int(runtime.group_specs[0].raw_page_tokens)
        payload = {}
        for uuid in uuids:
            seq = global_batch.get_sequence(uuid)
            if seq is None or not owns_host_kv(seq):
                continue
            commit_tokens = self.commit_tokens(runtime, seq)
            if commit_tokens == 0:
                continue
            global_id = int(seq.global_idx)
            if global_id in committer.reserved_sequence_ids():
                continue
            arena = committer.reserve_arena(
                sequence_id=global_id,
                prefix_page_count=commit_tokens // page_tokens,
                namespace_digest=runtime.namespace_digest,
                frontier_token_ids=trajectory_tokens(
                    seq, length=int(commit_tokens)
                ).tolist(),
            )
            if arena is None:
                continue
            payload[global_id] = {
                "pseudo_sid": int(arena.pseudo_sid),
                "unit_count": int(arena.unit_count),
                "pages_per_group": int(arena.pages_per_group),
                "capacity_bytes": int(arena.capacity_bytes),
                "pages": {
                    int(group_id): [int(page) for page in pages]
                    for group_id, pages in arena.page_ids_by_group.items()
                },
            }
        return payload

    def session_residency(
        self,
        uuids,
        *,
        num_groups: int,
        enable_prefix_cache: bool,
        runtime,
        global_batch,
        commit_requested: Callable[[list], bool],
        trajectory_tokens: Callable[..., Any],
        rank: int,
    ) -> dict:
        """Return ``{uuid: (owning_group, boundary_tokens)}`` for continuations."""
        index = self.trajectory_session_groups
        if not index or not enable_prefix_cache:
            return {}
        if runtime is None or self.trajectory_book is None:
            return {}
        sequences = [global_batch.get_sequence(uuid) for uuid in sorted(uuids)]
        if not commit_requested([seq for seq in sequences if seq is not None]):
            return {}
        namespace_digest = runtime.namespace_digest
        residency = {}
        for seq in sequences:
            if seq is None or seq.decode_dp_group is not None:
                continue
            if seq.evicted_from_dp_group is not None:
                continue
            if not self.trajectory_book.has_sequence(seq.uuid):
                continue
            entry = index.resolve(
                namespace_digest=namespace_digest,
                prompt_token_ids=trajectory_tokens(
                    seq, length=seq.prompt_length
                ).tolist(),
            )
            if entry is None:
                continue
            if not 0 <= int(entry.owning_group_id) < int(num_groups):
                raise RuntimeError(
                    f"Rank {rank}: session {entry.session_key} is owned "
                    f"by serve group {entry.owning_group_id}, which does not "
                    f"exist in a {int(num_groups)}-group world"
                )
            residency[seq.uuid] = (
                int(entry.owning_group_id),
                int(entry.boundary_tokens),
            )
        return residency

    def restore_mirrored_units(
        self,
        local_indices,
        *,
        local_to_uuid,
        global_batch,
        prefix_states,
        rank: int,
        get_committer: Callable[[], Any],
        get_restorer: Callable[[], Any],
    ) -> None:
        """Follower side of the restore: this rank's units, leader's decision."""
        mirrored = self.trajectory_mirrored_restores
        if not mirrored:
            return
        committer = get_committer()
        restorer = get_restorer()
        if restorer is None:
            raise RuntimeError(
                f"Rank {rank}: its serve-group leader mirrored "
                f"{len(mirrored)} trajectory restore(s) but this rank has no "
                "restorer; the group's prefill would diverge"
            )
        for local_idx in local_indices:
            uuid = local_to_uuid.get(local_idx)
            seq = (
                global_batch.get_sequence(uuid) if uuid is not None else None
            )
            if seq is None:
                continue
            entry = mirrored.pop(int(seq.global_idx), None)
            if entry is None:
                continue
            state = prefix_states.get(int(seq.global_idx))
            restorer.restore_mirrored_units(
                sequence_id=int(seq.global_idx),
                arena=self.arena_from_payload(entry),
                layout=committer.unit_layout,
                session_key=str(entry["session_key"]),
                boundary_tokens=int(entry["boundary_tokens"]),
                lcp_tokens=int(entry["lcp_tokens"]),
                owning_group_id=int(entry["owning_group_id"]),
                serving_group_id=int(seq.decode_dp_group or 0),
                compute_cached_tokens=(
                    int(state.compute_cached_tokens) if state is not None else 0
                ),
            )

    def restore_frontiers(
        self,
        local_indices,
        *,
        local_to_uuid,
        global_batch,
        prefix_states,
        rank: int,
        get_restorer: Callable[[], Any],
        get_committer: Optional[Callable[[], Any]] = None,
        restore_mirrored: Optional[Callable[[Any], None]] = None,
    ) -> None:
        """Restore every pinned snapshot into its KDA slot before prefill."""
        from batchgen.prefix_reuse.trajectory_restore import (
            DECLINE_NOT_PLANNED,
            FAIL_NO_RESTORE_SOURCE,
            TrajectoryPlannedRestoreFailed,
        )

        for local_idx in local_indices:
            uuid = local_to_uuid.get(local_idx)
            seq = (
                global_batch.get_sequence(uuid) if uuid is not None else None
            )
            if seq is None:
                continue
            global_id = int(seq.global_idx)
            state = prefix_states.get(global_id)
            planned = 0 if state is None else int(state.trajectory_restore_boundary)
            if (
                planned
                and global_id not in self.trajectory_attachments
                and global_id not in self.trajectory_mirrored_restores
            ):
                raise TrajectoryPlannedRestoreFailed(
                    reason=FAIL_NO_RESTORE_SOURCE,
                    detail=(
                        "the wave plan restores this row but the restore seam "
                        "holds neither its live attachment nor a mirrored "
                        "leader decision for it"
                    ),
                    rank=rank,
                    sequence_id=global_id,
                    session_key="unknown",
                    boundary_tokens=planned,
                )
        if self.trajectory_mirrored_restores:
            if restore_mirrored is not None:
                restore_mirrored(local_indices)
            else:
                if get_committer is None:
                    raise ValueError(
                        "restore_frontiers requires get_committer when "
                        "restore_mirrored is omitted"
                    )
                self.restore_mirrored_units(
                    local_indices,
                    local_to_uuid=local_to_uuid,
                    global_batch=global_batch,
                    prefix_states=prefix_states,
                    rank=rank,
                    get_committer=get_committer,
                    get_restorer=get_restorer,
                )
        if not self.trajectory_attachments:
            return
        restorer = get_restorer()
        if restorer is None:
            raise RuntimeError(
                f"Rank {rank}: {len(self.trajectory_attachments)} live "
                "trajectory attachment(s) reached the restore seam but this "
                "rank has no restorer; their planned rows would run without "
                "their restored state"
            )

        for local_idx in local_indices:
            uuid = local_to_uuid.get(local_idx)
            seq = (
                global_batch.get_sequence(uuid) if uuid is not None else None
            )
            if seq is None:
                continue
            attachment = self.pop_attachment(int(seq.global_idx))
            if attachment is None:
                continue
            state = prefix_states.get(int(seq.global_idx))
            if state is None or not int(state.trajectory_restore_boundary):
                restorer.decline(
                    attachment,
                    reason=DECLINE_NOT_PLANNED,
                    detail="reached the restore seam with no planned restore",
                )
                raise RuntimeError(
                    f"Rank {rank}: sequence {int(seq.global_idx)} reached "
                    "the trajectory restore with a live attachment its wave "
                    "plan never planned; the plan must decline it"
                )
            restorer.restore(
                attachment,
                serving_group_id=int(seq.decode_dp_group or 0),
                compute_cached_tokens=int(state.compute_cached_tokens),
            )

    def write_units(
        self,
        local_sequence_ids,
        *,
        group_geometry: tuple,
        rank: int,
        get_committer: Callable[[], Any],
        local_to_uuid,
        global_batch,
        runtime,
        trajectory_tokens: Callable[..., Any],
        logger=logging,
    ) -> None:
        """Follower side of the commit boundary: write this rank's units."""
        group_size, group_rank, is_leader = group_geometry
        if group_size <= 1 or is_leader or not self.trajectory_arena_payload:
            return
        committer = get_committer()
        for local_idx in local_sequence_ids:
            uuid = local_to_uuid.get(local_idx)
            seq = (
                global_batch.get_sequence(uuid) if uuid is not None else None
            )
            if seq is None:
                continue
            global_id = int(seq.global_idx)
            if global_id not in self.trajectory_arena_payload:
                continue
            commit_tokens = self.commit_tokens(runtime, seq)
            if commit_tokens == 0:
                continue
            token_ids = trajectory_tokens(
                seq, length=seq.prompt_length
            ).tolist()
            try:
                committer.write_units(
                    sequence_id=global_id,
                    frontier_token_ids=token_ids[:commit_tokens],
                    prompt_token_count=len(token_ids),
                )
            except Exception:
                logger.exception(
                    "[TRAJECTORY_FRONTIER] Rank %s group_rank=%s/%s FAILED to "
                    "write its snapshot units for sequence %s; the group's "
                    "frontier must not be installed",
                    rank,
                    group_rank,
                    group_size,
                    global_id,
                )
                raise


def make_host_views_provider(*, host_view, core_engine, prefix_runtime) -> Callable[[], dict]:
    """Return a worker-free callable resolving ``{group_id: host_view}``."""
    def _views_by_group() -> dict:
        from batchgen.kv_cache.dual_host_kv_coordinator import DualHostKVCoordinator

        if isinstance(host_view, DualHostKVCoordinator):
            views = host_view.views_by_group()
        else:
            view = host_view
            if view is None and core_engine is not None:
                view = core_engine.host_paged_kv_worker_view
            views = {0: view}
        if prefix_runtime is not None and len(prefix_runtime.group_specs) != len(views):
            raise RuntimeError(
                "prefix cache groups do not match the Host KV regions: "
                f"groups={len(prefix_runtime.group_specs)}, views={len(views)}"
            )
        return views

    return _views_by_group


def make_kda_record_shared_map_factory(
    *,
    traj: TrajectoryStore,
    model_context_length: int,
    memfd_identity: tuple,
    host_views_provider: Callable[[], dict],
    unit_count: int,
    host_page_bytes_all_layers: int,
) -> Callable[[int], Any]:
    """Return a worker-free factory attaching the durable KDA record shared map."""
    def _open_shared_map(record_pages: int):
        from batchgen.prefix_reuse.kda_record_map import (
            KDARecordMapGeometry,
            KDARecordSharedMap,
            attach_kda_record_map_region,
        )

        creator_pid, memfd_fd = memfd_identity
        if traj.trajectory_book is None:
            raise RuntimeError(
                "the KDA record map is sized from the trajectory book's "
                "sequence capacity, which must exist before the first "
                "record store build"
            )
        geometry = KDARecordMapGeometry(
            capacity=int(
                traj.trajectory_book.reservation_total_capacity(model_context_length)
            ),
            group_ids=tuple(sorted(int(g) for g in host_views_provider())),
            pages_per_group=int(record_pages),
            unit_count=int(unit_count),
            host_page_bytes_all_layers=int(host_page_bytes_all_layers),
        )
        region = attach_kda_record_map_region(
            creator_pid=creator_pid,
            memfd_fd=memfd_fd,
            required_bytes=KDARecordSharedMap.required_bytes(geometry),
        )
        return KDARecordSharedMap(region.buffer, geometry=geometry, lock=region)

    return _open_shared_map
