"""State owner for the worker's node-shared trajectory and frontier state.

Responsibility: Manage shared sequence trajectories and coordinate frontier commit and restoration.
Owns: The trajectory book, shared buffers, attachments, frontier helpers, mirrors and KDA records.
Depends on: Host KV views, parallel layout, prefix reuse and recurrent state storage.
Out of scope: Scheduling batches or running model forwards.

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
exist) and ``free_sequences(ids)``.  Models with distinct prefill and decode
pools expose phase-specific providers through the parallel strategy manager.
The providers are resolved lazily so a phase switch may replace a pool.  The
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
        "batchgen.sequence.multimodal",
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.contracts.parallel_declaration",
        "batchgen.prefix_reuse.kda_record_map",
        "batchgen.prefix_reuse.kda_record_store",
        "batchgen.prefix_reuse.trajectory_commit",
        "batchgen.prefix_reuse.trajectory_frontier",
        "batchgen.prefix_reuse.trajectory_restore",
    ),
}

import logging
from typing import Any, Callable, Iterable, Optional

from batchgen.sequence.multimodal import prefix_namespace


class TrajectoryStore:
    """Owned trajectory state; deliberately not an invariant-5 leaf.

    The release contract is intentionally split across owners: attachment
    release, arena rollback, pool-segment release, prefix-state pop and
    coordinator release stay separate and are ordered by the worker.
    """

    def __init__(self, recurrent_state_owner: Optional[Callable[[], Any]] = None) -> None:
        self._recurrent_state_owner = recurrent_state_owner
        self._parallel_manager = None
        self._prefill_kda_provider = None
        self._decode_kda_provider = None
        # Use None until the corresponding resource is installed.
        self.trajectory_book = None
        self.trajectory_memfd = None
        self.trajectory_pool_capacity_signature = None
        self.trajectory_frontier_committer = None
        self.trajectory_restorer = None
        # The per-sequence KDA record store is separate from the frontier committer,
        # which serves the optional prefix-reuse channel. None until built,
        # and permanently None for a model without recurrent state.
        self.kda_record_store = None
        self.trajectory_attachments = {}
        self.trajectory_arena_payload = {}
        self.trajectory_mirrored_restores = {}
        self.trajectory_session_groups = None
        self.kda_record_map_memfd_identity = None
        self.kda_host_configs = (None, None)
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

    def drop_refs_for_shutdown(self) -> None:
        """Drop buffer pools, trajectory handles, and parallel_manager before teardown."""
        self._parallel_manager = None
        self.buffer_pool = None
        self.retired_buffer_pools = []
        self.trajectory_book = None
        self.trajectory_memfd = None
        self.trajectory_frontier_committer = None
        self.trajectory_restorer = None
        self.kda_record_store = None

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

    def slot_for_sequence(self, seq) -> int:
        """Resolve ``seq.uuid`` to its node-local trajectory slot."""
        if self.trajectory_book is None:
            raise RuntimeError(f"sequence {seq.uuid} has no active trajectory slot")
        try:
            # Slot numbers are local to a node's allocator, so the same UUID holds
            # different slots on different nodes; never trust the process-global
            # ``_buffer_slot`` field as the lookup key.
            return self.trajectory_book.slot_for(seq.uuid)
        except KeyError as exc:
            raise RuntimeError(
                f"sequence {seq.uuid} has no active trajectory reservation"
            ) from exc

    def tokens(
        self,
        seq,
        *,
        start: int = 0,
        length: Optional[int] = None,
        dtype=None,
    ):
        """Materialize a trajectory span; no persistent storage view escapes."""
        import torch

        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        if dtype is None:
            dtype = torch.int32
        if dtype not in (torch.int32, torch.int64):
            raise ValueError(f"unsupported trajectory dtype: {dtype}")
        slot = self.slot_for_sequence(seq)
        valid = self.metadata(slot).token_length
        if length is None:
            length = valid - start
        out = torch.empty(int(length), dtype=torch.int32)
        self.copy_span_to(slot, out, start=int(start), length=int(length))
        return out if dtype == torch.int32 else out.to(dtype=torch.int64)

    def _commit_logprobs_for_slot(
        self,
        seq,
        token_id: int,
        slot: int,
        *,
        rank_ctx=None,
        batch_logprobs=None,
    ) -> None:
        if not batch_logprobs:
            return
        history = batch_logprobs.get(seq.uuid)
        if history is not None and (rank_ctx is None or rank_ctx.owns_host_kv(seq)):
            history.commit(self.metadata(slot).decoded_length - 1, token_id)

    def append_token_for_seq(
        self,
        seq,
        token_id: int,
        *,
        rank_ctx=None,
        batch_logprobs=None,
    ) -> int:
        """Append one token to ``seq`` and commit optional logprob readback."""
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        slot = self.slot_for_sequence(seq)
        index = self.append_token(slot, int(token_id))
        self._commit_logprobs_for_slot(
            seq,
            int(token_id),
            slot,
            rank_ctx=rank_ctx,
            batch_logprobs=batch_logprobs,
        )
        return index

    def append_tokens_for_batch(
        self,
        batch_or_seqs,
        token_ids,
        *,
        seq_table=None,
        global_batch=None,
        rank_ctx=None,
        batch_logprobs=None,
    ) -> None:
        """Append one host-side token per sequence through a single call.

        Accepts either ``(local_indices, token_ids_tensor_or_seq)`` when
        ``seq_table`` and ``global_batch`` are provided, or
        ``(sequences, token_ids)`` directly.
        """
        if self.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        if seq_table is not None and global_batch is not None:
            if hasattr(token_ids, "numel"):
                if int(token_ids.numel()) != len(batch_or_seqs):
                    raise ValueError(
                        f"trajectory append batch mismatch: {len(batch_or_seqs)} != {token_ids.numel()}"
                    )
                ids_list = token_ids.reshape(-1).to(device="cpu").tolist()
            else:
                ids_list = list(token_ids)
                if len(batch_or_seqs) != len(ids_list):
                    raise ValueError(
                        f"trajectory append batch mismatch: {len(batch_or_seqs)} != {len(ids_list)}"
                    )
            local_to_uuid = seq_table.local_to_uuid
            sequences = []
            for local_idx in batch_or_seqs:
                uuid = local_to_uuid[local_idx]
                seq = global_batch.get_sequence(uuid)
                if seq is None:
                    raise KeyError(f"missing sequence for local_idx={local_idx}")
                sequences.append(seq)
        else:
            sequences = list(batch_or_seqs)
            ids_list = (
                token_ids.reshape(-1).to(device="cpu").tolist()
                if hasattr(token_ids, "numel")
                else list(token_ids)
            )
            if len(sequences) != len(ids_list):
                raise ValueError(
                    f"trajectory append batch mismatch: {len(sequences)} != {len(ids_list)}"
                )
        if not sequences:
            return
        slots = [self.slot_for_sequence(seq) for seq in sequences]
        self.append_tokens(slots, ids_list)
        if batch_logprobs:
            for slot, seq, token_id in zip(slots, sequences, ids_list):
                self._commit_logprobs_for_slot(
                    seq,
                    int(token_id),
                    slot,
                    rank_ctx=rank_ctx,
                    batch_logprobs=batch_logprobs,
                )

    def sync_seq_metadata(self, seq, state: dict) -> None:
        """Refresh a local QueryBook mirror from the owning rank's lengths."""
        if not self.has_sequence(seq.uuid):
            return
        token_length = state.get("trajectory_token_length")
        if token_length is None:
            return
        self.synchronize_metadata(
            self.slot_for_sequence(seq),
            prompt_length=int(state["prompt_length"]),
            token_length=int(token_length),
            decoded_length=int(
                state.get("trajectory_decoded_length", state["decoded_length"])
            ),
        )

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
        """The persistent KDA pool used for decode admission."""
        if self._decode_kda_provider is not None:
            return self._decode_kda_provider()
        owner = self._state_owner()
        if owner is None or owner.slot_manager is None:
            return None
        return owner.state_manager

    def prefill_kda_state_manager(self):
        """The current prefill pool, including slots for pooled segments."""
        if self._prefill_kda_provider is not None:
            return self._prefill_kda_provider()
        return self.kda_state_manager()

    def free_kda_sequences(self, global_sequence_ids: Iterable[int]) -> None:
        """Release decode slots, including ON_HOLD rows evicted during prefill."""
        self._free_kda_sequences(global_sequence_ids, self._decode_kda_provider)

    def free_prefill_kda_sequences(self, global_sequence_ids: Iterable[int]) -> None:
        """Release prefill slots without disturbing the persistent decode pool."""
        self._free_kda_sequences(global_sequence_ids, self._prefill_kda_provider)

    def _free_kda_sequences(self, global_sequence_ids, provider) -> None:
        ids = list(global_sequence_ids)
        if not ids:
            return
        if provider is not None:
            manager = provider()
            if manager is None:
                raise RuntimeError("cannot release KDA slots after their pool was dropped")
            manager.release_sequence_states(ids)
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
        from batchgen.prefix_reuse.trajectory_frontier import (
            TrajectorySessionGroupIndex,
        )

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

    def host_views_provider(
        self,
        *,
        kv_state,
        prefix_reuse=None,
        core_engine=None,
    ) -> Callable[[], dict]:
        """Build a worker-free host-views provider from explicit state owners."""
        host_view = getattr(kv_state, "host_paged_kv_worker_view", None) if kv_state is not None else None
        prefix_runtime = (
            getattr(prefix_reuse, "prefix_cache_runtime_config", None)
            if prefix_reuse is not None
            else None
        )
        return make_host_views_provider(
            host_view=host_view,
            core_engine=core_engine,
            prefix_runtime=prefix_runtime,
        )

    def host_views_by_group(
        self,
        *,
        kv_state,
        prefix_reuse=None,
        core_engine=None,
    ) -> dict:
        """Resolve ``{group_id: host_view}`` from explicit state owners."""
        return self.host_views_provider(
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            core_engine=core_engine,
        )()

    def record_unit_count(self, *, rank_ctx, parallel_manager=None) -> int:
        """Resolve U: the head-unit count every trajectory/KDA record splits into."""
        from batchgen.contracts.parallel_declaration import (
            max_supported_attention_group_size,
            read_supported_layouts,
        )

        pm = parallel_manager if parallel_manager is not None else self._parallel_manager
        return max_supported_attention_group_size(
            read_supported_layouts(pm),
            int(rank_ctx.world_size),
        )

    def get_or_build_committer(
        self,
        *,
        rank_ctx,
        kv_state,
        prefix_reuse,
        core_engine=None,
        parallel_manager=None,
    ):
        """Lazily build the frontier committer directly from state owners."""
        if self.trajectory_frontier_committer is not None:
            return self.trajectory_frontier_committer
        runtime = prefix_reuse.prefix_cache_runtime_config
        return self.build_committer(
            rank=rank_ctx.rank,
            runtime=runtime,
            group_geometry=self.group_geometry(
                decode_attn_tp_size=rank_ctx.decode_group_size,
                rank=rank_ctx.rank,
            ),
            unit_count=self.record_unit_count(
                rank_ctx=rank_ctx,
                parallel_manager=parallel_manager,
            ),
            host_views_provider=self.host_views_provider(
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
            ),
            next_pseudo_sid=prefix_reuse.next_pool_segment_sid,
        )

    def get_or_build_restorer(
        self,
        *,
        rank_ctx,
        kv_state,
        prefix_reuse,
        core_engine=None,
    ):
        """Lazily build the frontier restorer directly from state owners."""
        if self.trajectory_frontier_committer is None:
            return None
        if self.trajectory_restorer is not None:
            return self.trajectory_restorer
        return self.build_restorer(
            rank=rank_ctx.rank,
            host_views_provider=self.host_views_provider(
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
            ),
            next_pseudo_sid=prefix_reuse.next_pool_segment_sid,
        )

    def get_or_build_kda_record_store(
        self,
        *,
        rank_ctx,
        kv_state,
        prefix_reuse,
        model_context_length: int,
        core_engine=None,
        parallel_manager=None,
    ):
        """Lazily build the per-sequence KDA record store directly from owners."""
        if self.kda_record_store is not None:
            return self.kda_record_store
        if self._owner_state_manager() is None:
            return None
        views_provider = self.host_views_provider(
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            core_engine=core_engine,
        )
        from batchgen.prefix_reuse.trajectory_commit import snapshot_host_views

        snapshot_provider = snapshot_host_views(
            views_provider, getattr(self, "kda_host_configs", (None, None))
        )
        unit_count = self.record_unit_count(
            rank_ctx=rank_ctx,
            parallel_manager=parallel_manager,
        )
        page_tokens = int(kv_state.host_kv_page_tokens)
        host_page_bytes_all_layers = int(kv_state.host_kv_page_bytes_all_layers)
        memfd_identity = self.kda_record_map_memfd_identity
        prefill_size = int(getattr(rank_ctx, "prefill_group_size", rank_ctx.decode_group_size))
        prefill_rank = int(rank_ctx.rank) % prefill_size
        return self.build_kda_record_store(
            rank=rank_ctx.rank,
            group_geometry=self.group_geometry(
                decode_attn_tp_size=rank_ctx.decode_group_size,
                rank=rank_ctx.rank,
            ),
            prefill_group_geometry=(prefill_size, prefill_rank, prefill_rank == 0),
            parallel_manager=parallel_manager,
            unit_count=unit_count,
            host_views_provider=snapshot_provider,
            next_pseudo_sid=prefix_reuse.next_pool_segment_sid,
            page_tokens=page_tokens,
            host_page_bytes_all_layers=host_page_bytes_all_layers,
            shared_map_factory=make_kda_record_shared_map_factory(
                traj=self,
                model_context_length=int(model_context_length),
                memfd_identity=memfd_identity,
                host_views_provider=views_provider,
                unit_count=unit_count,
                host_page_bytes_all_layers=host_page_bytes_all_layers,
            ),
        )

    def kda_record_pages_per_sequence(
        self,
        *,
        rank_ctx=None,
        kv_state=None,
        prefix_reuse=None,
        model_context_length: Optional[int] = None,
        core_engine=None,
        parallel_manager=None,
    ) -> int:
        """Host pages one sequence's KDA record reserves; 0 when stateless."""
        store = self.kda_record_store
        if (
            store is None
            and rank_ctx is not None
            and kv_state is not None
            and model_context_length is not None
        ):
            store = self.get_or_build_kda_record_store(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                model_context_length=model_context_length,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        return 0 if store is None else int(store.record_pages)

    def reserve_kda_records(
        self,
        owner_uuids,
        *,
        global_batch,
        rank_ctx=None,
        kv_state=None,
        prefix_reuse=None,
        model_context_length: Optional[int] = None,
        core_engine=None,
        parallel_manager=None,
    ) -> None:
        """Reserve each owned sequence's KDA record pages at prefill admission."""
        store = self.kda_record_store
        if (
            store is None
            and rank_ctx is not None
            and kv_state is not None
            and model_context_length is not None
        ):
            store = self.get_or_build_kda_record_store(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                model_context_length=model_context_length,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        if store is None:
            return
        for uuid in owner_uuids:
            seq = global_batch.get_sequence(uuid)
            store.reserve(int(seq.global_idx))

    def rollback_kda_record_reservations(self, global_ids: Iterable[int]) -> None:
        """Give back this wave's KDA record reservations after a failed admission."""
        store = self.kda_record_store
        if store is None:
            return
        store.rollback_reserved([int(gid) for gid in global_ids])

    def kda_mirror_payload(self, uuids, *, global_batch) -> dict:
        """The owner's KDA record arenas for the G>1 host-KV mirror."""
        store = self.kda_record_store
        if store is None:
            return {}
        return store.mirror_payload([
            int(global_batch.get_sequence(uuid).global_idx)
            for uuid in uuids
        ])

    def adopt_kda_mirror(
        self,
        payload: dict,
        *,
        rank_ctx,
        kv_state=None,
        prefix_reuse=None,
        model_context_length: Optional[int] = None,
        core_engine=None,
        parallel_manager=None,
    ) -> None:
        """Follower side of the mirror: install the owner's KDA record arenas."""
        if not payload:
            return
        store = self.kda_record_store
        if (
            store is None
            and kv_state is not None
            and model_context_length is not None
        ):
            store = self.get_or_build_kda_record_store(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                model_context_length=model_context_length,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        if store is None:
            raise RuntimeError(
                f"Rank {rank_ctx.rank}: the serve-group leader mirrored "
                f"{len(payload)} KDA record arena(s) but this rank has no "
                "KDA state pool to serve them with"
            )
        store.adopt(payload)

    def retain_written_kda_records(self) -> None:
        """Post-barrier: the owner makes every written KDA record resident."""
        store = self.kda_record_store
        if store is None:
            return
        store.retain_written()

    def lookup_frontiers(
        self,
        uuids,
        *,
        rank_ctx,
        global_batch,
        kv_state,
        prefix_reuse,
        core_engine=None,
    ) -> None:
        """Admission lookup of committed trajectory frontiers on host-KV owners."""
        restorer = self.get_or_build_restorer(
            rank_ctx=rank_ctx,
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            core_engine=core_engine,
        )
        if restorer is None:
            return
        namespace_digest = prefix_reuse.prefix_cache_runtime_config.namespace_digest
        for uuid in uuids:
            seq = global_batch.get_sequence(uuid)
            if seq is None or not rank_ctx.owns_host_kv(seq):
                continue
            global_id = int(seq.global_idx)
            if global_id in self.trajectory_attachments:
                continue
            attachment = restorer.lookup(
                namespace_digest=prefix_namespace(seq, namespace_digest),
                prompt_token_ids=self.tokens(
                    seq, length=seq.prompt_length
                ).tolist(),
                sequence_id=global_id,
            )
            if attachment is not None:
                self.record_attachment(global_id, attachment)

    def finalize_frontiers(self, *, rank_ctx, logger=logging) -> None:
        """Post-barrier: install every pending frontier; give back unused arenas."""
        committer = self.trajectory_frontier_committer
        if committer is None:
            return
        group_size, _group_rank, _is_leader = self.group_geometry(
            decode_attn_tp_size=rank_ctx.decode_group_size,
            rank=rank_ctx.rank,
        )
        if group_size <= 1:
            return
        try:
            outcome = committer.finalize()
        except Exception:
            logger.exception(
                "[TRAJECTORY_FRONTIER] Rank %s: finalizing the pass's frontier "
                "records failed; previously committed frontiers are unchanged",
                rank_ctx.rank,
            )
            return
        self.clear_arena_payload()
        if (
            outcome.installed
            or outcome.rolled_back_sequence_ids
            or outcome.failed_sequence_ids
        ):
            logger.info(
                "[TRAJECTORY_FRONTIER] Rank %s finalize: installed=%s "
                "rolled_back=%s deduped=%s failed=%s dedup_total=%s",
                rank_ctx.rank,
                [item.session_key for item in outcome.installed],
                list(outcome.rolled_back_sequence_ids),
                list(outcome.deduped_sequence_ids),
                list(outcome.failed_sequence_ids),
                committer.dedup_skips(),
            )

    def resident_frontier_page_ids(
        self,
        *,
        token_ids,
        commit_tokens: int,
        prefix_reuse,
        seq=None,
    ):
        """Resident Host pages backing a committed prefix, per KV group."""
        runtime = prefix_reuse.prefix_cache_runtime_config
        coordinator = prefix_reuse.prefix_cache_coordinator
        estimate = coordinator.estimate_lookup(
            list(prefix_namespace(seq, runtime.namespace_digest)),
            [int(token_id) for token_id in token_ids[: int(commit_tokens)]],
        )
        if int(estimate.common_cached_tokens) != int(commit_tokens):
            return None
        pages = {}
        for span in estimate.materialization_spans:
            pages[int(span.group_id)] = [
                int(getattr(page, "page_id", page)) for page in span.pages
            ]
        if len(pages) != len(runtime.group_specs):
            return None
        return pages

    def commit_frontier(
        self,
        *,
        seq,
        token_ids,
        commit_tokens: int,
        rank_ctx,
        kv_state,
        prefix_reuse,
        core_engine=None,
        parallel_manager=None,
        logger=logging,
    ):
        """Snapshot the KDA slot into Host KV pages inside the retention transaction."""
        pages = self.resident_frontier_page_ids(
            seq=seq,
            token_ids=token_ids,
            commit_tokens=commit_tokens,
            prefix_reuse=prefix_reuse,
        )
        if pages is None:
            logger.info(
                "[%s] rank=%s seq=%s SKIPPED frontier commit: the coordinator "
                "does not hold all %s committed tokens as resident pages in "
                "every KV group",
                self.FRONTIER_PREFIX,
                rank_ctx.rank,
                seq.global_idx,
                int(commit_tokens),
            )
            return None
        committer = self.get_or_build_committer(
            rank_ctx=rank_ctx,
            kv_state=kv_state,
            prefix_reuse=prefix_reuse,
            core_engine=core_engine,
            parallel_manager=parallel_manager,
        )
        return committer.commit(
            namespace_digest=prefix_namespace(seq, prefix_reuse.prefix_cache_runtime_config.namespace_digest),
            frontier_token_ids=token_ids[: int(commit_tokens)],
            page_ids_by_group=pages,
            owning_group_id=int(seq.decode_dp_group or 0),
            sequence_id=seq.global_idx,
            prompt_token_count=len(token_ids),
        )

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
            rank_unit_window,
        )

        manager = (
            self._owner_state_manager()
            if self._decode_kda_provider is None
            else self._decode_kda_provider()
        )
        if manager is None:
            raise TrajectoryStateUnavailable(
                "prefix_trajectory_commit needs a live KDA state pool; this "
                "deployment has none"
            )
        page_tokens = int(runtime.group_specs[0].raw_page_tokens)
        page_bytes = int(runtime.host_page_bytes_all_layers)
        group_size, group_rank, is_leader = group_geometry
        profile = profile_from_kda_state_config(manager.config)
        if self._decode_kda_provider is None:
            reader = KDAStateSnapshotReader(
                state_manager_provider=self._owner_state_manager,
                profile=profile,
            )
        else:
            # The frontier registry follows the host-KV allocator. Its ranks
            # can read their shards only after the prefill writers have
            # published and retained the sequence's complete host record.
            from batchgen.prefix_reuse.kda_record_store import (
                KDARecordSnapshotReader,
            )

            reader = KDARecordSnapshotReader(
                store=self.kda_record_store,
                profile=profile,
                unit_indices=rank_unit_window(
                    unit_count=unit_count, group_size=group_size, group_rank=group_rank
                ),
            )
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
            snapshot_reader=reader,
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
        # Frontier hits feed suffix prefill, so both leader and mirrored
        # restores must bind the prefill shard, not the registry's shard.
        if self._prefill_kda_provider is None:
            group_size, group_rank = committer.group_size, committer.group_rank
            profile = committer.rank_profile
            provider = self._owner_state_manager
        else:
            group_size, group_rank, profile = self.kda_record_store.prefill_shard
            provider = self._prefill_kda_provider
        self.trajectory_restorer = TrajectoryRestorer(
            rank=rank,
            committer=committer,
            arena_reader=HostKVSnapshotArenaReader(
                host_views_provider=host_views_provider,
                next_pseudo_sid=next_pseudo_sid,
            ),
            state_writer=KDAStateSnapshotWriter(
                state_manager_provider=provider,
                profile=profile,
            ),
            attention_group_size=group_size,
            group_rank=group_rank,
        )
        return self.trajectory_restorer

    def build_kda_record_store(
        self,
        *,
        rank: int,
        group_geometry: tuple,
        prefill_group_geometry: tuple | None = None,
        parallel_manager=None,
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

        ``group_geometry`` sizes the persistent decode shard.  The prefill
        group owns the write window, which can span several decode shards.
        """
        if self.kda_record_store is not None:
            return self.kda_record_store

        def single_manager():
            owner = self._state_owner()
            if owner is None:
                return getattr(parallel_manager, "state_manager", None)
            return owner.state_manager

        decode_provider = getattr(
            parallel_manager, "get_decode_kda_state_manager", single_manager
        )
        prefill_provider = getattr(
            parallel_manager, "get_prefill_kda_state_manager", single_manager
        )
        decode_manager = decode_provider()
        if decode_manager is None:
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

        decode_size = int(group_geometry[0])
        group_size, group_rank, _is_leader = (
            group_geometry if prefill_group_geometry is None else prefill_group_geometry
        )
        decode_profile = profile_from_kda_state_config(decode_manager.config)
        rank_profile = decode_profile
        reader_provider = prefill_provider
        if group_size != decode_size:
            # Admission charges host pages while the ephemeral prefill pool
            # may not exist yet. Reconstruct the exact prefill shard from
            # the persistent pool's unit geometry, then check the live pool
            # when it is used. Never retain a GPU manager across waves.
            from dataclasses import replace

            from batchgen.prefix_reuse.trajectory_commit import (
                TrajectorySnapshotShapeMismatch,
                rank_unit_window,
            )
            from batchgen.prefix_reuse.trajectory_frontier import unit_profile

            unit = unit_profile(
                decode_profile, group_size=decode_size, unit_count=unit_count
            )
            width = len(
                rank_unit_window(
                    unit_count=unit_count, group_size=group_size, group_rank=group_rank
                )
            )
            rank_profile = replace(
                unit, num_heads=unit.num_heads * width, conv_dim=unit.conv_dim * width
            )

            def live_prefill_manager():
                manager = prefill_provider()
                if manager is None:
                    return None
                actual = profile_from_kda_state_config(manager.config)
                if actual != rank_profile:
                    raise TrajectorySnapshotShapeMismatch(
                        f"KDA prefill pool has profile {actual}, expected {rank_profile}"
                    )
                return manager

            reader_provider = live_prefill_manager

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
                state_manager_provider=reader_provider,
                profile=rank_profile,
            ),
            state_writer=KDAStateSnapshotWriter(
                state_manager_provider=decode_provider,
                profile=decode_profile,
            ),
            shared_map=shared_map,
        )
        if group_size != decode_size:
            self._prefill_kda_provider = reader_provider
            self._decode_kda_provider = decode_provider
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
        from batchgen.prefix_reuse.trajectory_commit import (
            trajectory_commit_enabled,
        )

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
        global_batch,
        rank_ctx=None,
        kv_state=None,
        prefix_reuse=None,
        core_engine=None,
        parallel_manager=None,
        group_geometry: Optional[tuple] = None,
        get_committer: Optional[Callable[[], Any]] = None,
        runtime=None,
        owns_host_kv: Optional[Callable[[Any], bool]] = None,
        trajectory_tokens: Optional[Callable[..., Any]] = None,
    ) -> dict:
        """Pre-allocate each committing sequence's U-unit snapshot arena."""
        if group_geometry is None:
            group_geometry = self.group_geometry(
                decode_attn_tp_size=rank_ctx.decode_group_size,
                rank=rank_ctx.rank,
            )
        group_size, _group_rank, is_leader = group_geometry
        if group_size <= 1 or not is_leader:
            return {}
        if runtime is None and prefix_reuse is not None:
            runtime = prefix_reuse.prefix_cache_runtime_config
        if owns_host_kv is None:
            owns_host_kv = rank_ctx.owns_host_kv
        if trajectory_tokens is None:
            trajectory_tokens = self.tokens
        if get_committer is None:
            committer = self.get_or_build_committer(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        else:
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
                namespace_digest=prefix_namespace(seq, runtime.namespace_digest),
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
        global_batch,
        rank_ctx=None,
        prefix_reuse=None,
        debug_values=None,
        runtime=None,
        commit_requested: Optional[Callable[[list], bool]] = None,
        trajectory_tokens: Optional[Callable[..., Any]] = None,
        rank: Optional[int] = None,
    ) -> dict:
        """Return ``{uuid: (owning_group, boundary_tokens)}`` for continuations."""
        index = self.trajectory_session_groups
        if not index or not enable_prefix_cache:
            return {}
        if runtime is None and prefix_reuse is not None:
            runtime = prefix_reuse.prefix_cache_runtime_config
        if runtime is None or self.trajectory_book is None:
            return {}
        resolved_rank = rank_ctx.rank if rank is None and rank_ctx is not None else int(rank or 0)
        if trajectory_tokens is None:
            trajectory_tokens = self.tokens
        sequences = [global_batch.get_sequence(uuid) for uuid in sorted(uuids)]
        if commit_requested is not None:
            requested = commit_requested([seq for seq in sequences if seq is not None])
        else:
            requested = self.commit_requested(debug_values)
        if not requested:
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
                namespace_digest=prefix_namespace(seq, namespace_digest),
                prompt_token_ids=trajectory_tokens(
                    seq, length=seq.prompt_length
                ).tolist(),
            )
            if entry is None:
                continue
            if not 0 <= int(entry.owning_group_id) < int(num_groups):
                raise RuntimeError(
                    f"Rank {resolved_rank}: session {entry.session_key} is owned "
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
        global_batch,
        seq_table=None,
        local_to_uuid=None,
        prefix_reuse=None,
        prefix_states=None,
        rank_ctx=None,
        rank: Optional[int] = None,
        kv_state=None,
        core_engine=None,
        parallel_manager=None,
        get_committer: Optional[Callable[[], Any]] = None,
        get_restorer: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Follower side of the restore: this rank's units, leader's decision."""
        mirrored = self.trajectory_mirrored_restores
        if not mirrored:
            return
        resolved_rank = rank_ctx.rank if rank is None and rank_ctx is not None else int(rank or 0)
        if local_to_uuid is None and seq_table is not None:
            local_to_uuid = seq_table.local_to_uuid
        if prefix_states is None and prefix_reuse is not None:
            prefix_states = prefix_reuse.prefix_sequence_states
        committer = (
            get_committer()
            if get_committer is not None
            else self.get_or_build_committer(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        )
        restorer = (
            get_restorer()
            if get_restorer is not None
            else self.get_or_build_restorer(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
            )
        )
        if restorer is None:
            raise RuntimeError(
                f"Rank {resolved_rank}: its serve-group leader mirrored "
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
        global_batch,
        seq_table=None,
        local_to_uuid=None,
        prefix_reuse=None,
        prefix_states=None,
        rank_ctx=None,
        rank: Optional[int] = None,
        kv_state=None,
        core_engine=None,
        parallel_manager=None,
        get_restorer: Optional[Callable[[], Any]] = None,
        get_committer: Optional[Callable[[], Any]] = None,
        restore_mirrored: Optional[Callable[[Any], None]] = None,
    ) -> None:
        """Restore every pinned snapshot into its KDA slot before prefill."""
        from batchgen.prefix_reuse.trajectory_restore import (
            DECLINE_NOT_PLANNED,
            FAIL_NO_RESTORE_SOURCE,
            TrajectoryPlannedRestoreFailed,
        )

        resolved_rank = rank_ctx.rank if rank is None and rank_ctx is not None else int(rank or 0)
        if local_to_uuid is None and seq_table is not None:
            local_to_uuid = seq_table.local_to_uuid
        if prefix_states is None and prefix_reuse is not None:
            prefix_states = prefix_reuse.prefix_sequence_states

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
                    rank=resolved_rank,
                    sequence_id=global_id,
                    session_key="unknown",
                    boundary_tokens=planned,
                )
        if self.trajectory_mirrored_restores:
            if restore_mirrored is not None:
                restore_mirrored(local_indices)
            else:
                if get_committer is None and rank_ctx is None:
                    raise ValueError(
                        "restore_frontiers requires get_committer or rank_ctx when "
                        "restore_mirrored is omitted"
                    )
                self.restore_mirrored_units(
                    local_indices,
                    global_batch=global_batch,
                    seq_table=seq_table,
                    local_to_uuid=local_to_uuid,
                    prefix_reuse=prefix_reuse,
                    prefix_states=prefix_states,
                    rank_ctx=rank_ctx,
                    rank=resolved_rank,
                    kv_state=kv_state,
                    core_engine=core_engine,
                    parallel_manager=parallel_manager,
                    get_committer=get_committer,
                    get_restorer=get_restorer,
                )
        if not self.trajectory_attachments:
            return
        restorer = (
            get_restorer()
            if get_restorer is not None
            else self.get_or_build_restorer(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
            )
        )
        if restorer is None:
            raise RuntimeError(
                f"Rank {resolved_rank}: {len(self.trajectory_attachments)} live "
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
                    f"Rank {resolved_rank}: sequence {int(seq.global_idx)} reached "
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
        global_batch,
        rank_ctx=None,
        seq_table=None,
        kv_state=None,
        prefix_reuse=None,
        core_engine=None,
        parallel_manager=None,
        group_geometry: Optional[tuple] = None,
        rank: Optional[int] = None,
        get_committer: Optional[Callable[[], Any]] = None,
        local_to_uuid=None,
        runtime=None,
        trajectory_tokens: Optional[Callable[..., Any]] = None,
        logger=logging,
    ) -> None:
        """Follower side of the commit boundary: write this rank's units."""
        resolved_rank = rank_ctx.rank if rank is None and rank_ctx is not None else int(rank or 0)
        if group_geometry is None:
            group_geometry = self.group_geometry(
                decode_attn_tp_size=rank_ctx.decode_group_size,
                rank=resolved_rank,
            )
        group_size, group_rank, is_leader = group_geometry
        if group_size <= 1 or is_leader or not self.trajectory_arena_payload:
            return
        if local_to_uuid is None and seq_table is not None:
            local_to_uuid = seq_table.local_to_uuid
        if runtime is None and prefix_reuse is not None:
            runtime = prefix_reuse.prefix_cache_runtime_config
        if trajectory_tokens is None:
            trajectory_tokens = self.tokens
        committer = (
            get_committer()
            if get_committer is not None
            else self.get_or_build_committer(
                rank_ctx=rank_ctx,
                kv_state=kv_state,
                prefix_reuse=prefix_reuse,
                core_engine=core_engine,
                parallel_manager=parallel_manager,
            )
        )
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
                    resolved_rank,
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
