"""Responsibility: Detect sequence completion and deliver results.
Owns: Stop conditions, finish reasons and result framing.
Depends on: Sequence state, lifecycle events and injected release callbacks.
Out of scope: Scheduling and KV allocation.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        'Detect sequence completion and release and report completed prefill and decode rows.'
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.sequence.lifespan",
        "batchgen.sequence",
        "batchgen.worker.admission.context",
        "batchgen.worker.bounded_collective",
        "batchgen.worker.state.trajectory_store",
        "batchgen.worker.admission.plan",
        "batchgen.worker.sync",
    ),
    "reads": (
        "ctx.eos_token_ids",
        "ctx.model_context_length",
        "ctx.rank",
        "pool.get_sequence",
        "pool.get_sequence().decoded_length",
        "pool.get_sequence().finish_and_release",
        "pool.get_sequence().max_decode_length",
        "pool.get_sequence().status",
        "pool.get_sequences_by_status",
        "seq._lifespan_log",
        "seq._rep_detected",
        "seq.admitted_at",
        "seq.completion_delivered",
        "seq.current_context_length",
        "seq.decode_dp_group",
        "seq.decoded_length",
        "seq.eos_reached",
        "seq.global_idx",
        "seq.ignore_eos",
        "seq.log_event",
        "seq.max_decode_length",
        "seq.original_prompt_length",
        "seq.prefix_cached_tokens",
        "seq.prompt_length",
        "seq.uuid",
        "tokenizer.decode",
        "tokens.dim",
        "tokens.squeeze",
        "tokens.tolist",
    ),
    "writes": ("seq.completion_delivered",),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "Synchronize owner lengths before testing budgets. Gather tokens before freeing slots and reporting completion.",
    ),
}

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, FrozenSet, List, Optional

from batchgen.sequence import lifespan
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker.bounded_collective import (
    BoundedCollectiveShutdown,
    bounded_all_gather_object,
    make_wait_probe,
)

if TYPE_CHECKING:
    from batchgen.sequence import SequenceEntry


@dataclass(frozen=True)
class CompletionContext:
    """Frozen snapshot passed to each ``CompletionHandler`` call.

    The worker constructs one from its canonical fields
    (``self.eos_token_ids``, ``self.model_context_length``, ``self.rank``)
    per call site. Handler methods MUST NOT mutate any contents.
    """

    eos_token_ids: FrozenSet[int]
    model_context_length: int
    rank: int


class CompletionHandler:
    """Namespace of stateless completion-detection predicates."""

    @staticmethod
    def clamp_accepted_tokens_for_sequence(
        ctx: CompletionContext, seq: "SequenceEntry", candidate_tokens, raw_count: int,
    ) -> tuple[int, bool, str | None]:
        """Clamp a retired chain before advancing state; include the first EOS.

        Repetition is checked as each clamped token is appended by the consumer,
        so the existing consecutive-token and n-gram rules retain their order.
        """
        if type(raw_count) is not int or not 0 <= raw_count <= len(candidate_tokens):
            raise ValueError("accepted count must fit the candidate token row")
        if CompletionHandler.is_sequence_completed(ctx, seq):
            reason = "repetition" if seq._rep_detected else (
                "length" if seq.decoded_length >= seq.max_decode_length
                or seq.current_context_length >= ctx.model_context_length else "stop"
            )
            return 0, False, reason
        budget = min(
            seq.max_decode_length - seq.decoded_length,
            ctx.model_context_length - seq.current_context_length,
        )
        count = min(raw_count, budget)
        hit_eos = False
        if not seq.ignore_eos:
            for i in range(count):
                if candidate_tokens[i] in ctx.eos_token_ids:
                    count, hit_eos = i + 1, True
                    break
        reason = "length" if count == budget else "stop" if hit_eos else None
        return count, hit_eos, reason

    @staticmethod
    def should_stop_at_eos(
        ctx: CompletionContext, token_id: int, seq_ignore_eos: bool = False
    ) -> bool:
        """Return ``True`` iff this token is an EOS id and the sequence's own
        ``ignore_eos`` is not set."""
        if seq_ignore_eos:
            return False
        return token_id in ctx.eos_token_ids

    @staticmethod
    def is_sequence_completed(ctx: CompletionContext, seq: "SequenceEntry") -> bool:
        """Unified completion check.

        A sequence is completed if:
        1. ``decoded_length >= max_decode_length`` (always checked), OR
        2. ``current_context_length >= model_context_length`` (context limit), OR
        3. ``eos_reached`` (real EOS; a per-request ``ignore_eos`` keeps this
           unset at the source), OR
        4. Repetition pattern was detected on this sequence.
        """
        if seq.decoded_length >= seq.max_decode_length:
            return True
        if seq.current_context_length >= ctx.model_context_length:
            return True
        if seq.eos_reached:
            return True
        if seq._rep_detected:
            return True
        return False

    @staticmethod
    def get_finish_reason(ctx: CompletionContext, seq: "SequenceEntry") -> str:
        """Return OpenAI-compatible ``finish_reason`` for a completed sequence.

        ``seq.eos_reached`` is overloaded elsewhere as a generic "sequence
        is done" flag (set on length limit, repetition detection, and
        cross-rank completion sync — not just real EOS), so this method
        looks at the true cause of completion rather than just that bit.

        Side effects: emits a ``SeqEvent.COMPLETED`` lifespan event with
        the chosen reason; dumps the lifespan log on any non-stop finish
        or any context-mismatch observation.
        """
        # Repetition detected — dump lifespan for root cause analysis
        if seq._rep_detected:
            seq.log_event(SeqEvent.COMPLETED, ctx.rank, "finish_reason=repetition")
            lifespan.dump_lifespan(
                seq.uuid, seq.global_idx, seq._lifespan_log, "REPETITION_COMPLETE"
            )
            return "repetition"
        # Length truncation — per-sequence decode budget or model context limit
        if seq.decoded_length >= seq.max_decode_length:
            finish = "length"
        elif seq.current_context_length >= ctx.model_context_length:
            finish = "length"
        # Real EOS only — the token at seq.decoded_length-1 matches an EOS id
        elif seq.eos_reached:
            finish = "stop"
        else:
            finish = "length"
        # Log completion event
        seq.log_event(SeqEvent.COMPLETED, ctx.rank, f"finish_reason={finish}")
        # Dump lifespan if non-stop or any ctx mismatch was recorded
        if finish != "stop" or lifespan.has_ctx_mismatch(seq._lifespan_log):
            lifespan.dump_lifespan(
                seq.uuid, seq.global_idx, seq._lifespan_log, f"COMPLETE_{finish.upper()}"
            )
        return finish


def decode_tokens_to_string(
    tokens,
    *,
    tokenizer: Any,
    eos_token_ids: FrozenSet[int],
    pad_token_id: int,
    detokenization_include_special_tokens: bool,
    min_tokens: int = 1,
) -> str:
    """Decode token IDs to string, ending at (and including) the first EOS token."""
    if tokens.dim() > 1:
        tokens = tokens.squeeze(0)

    tokens_list = tokens.tolist()
    eos_positions = [
        i for i, t in enumerate(tokens_list) if t in eos_token_ids and i >= min_tokens
    ]
    if eos_positions:
        end_pos = eos_positions[0] + 1
    else:
        early_eos = [
            i for i, t in enumerate(tokens_list[:min_tokens]) if t in eos_token_ids
        ]
        if early_eos and all(
            t == pad_token_id for t in tokens_list[early_eos[0] + 1:]
        ):
            end_pos = early_eos[0] + 1
        else:
            non_pad = [i for i, t in enumerate(tokens_list) if t != pad_token_id]
            end_pos = non_pad[-1] + 1 if non_pad else len(tokens_list)

    return tokenizer.decode(
        tokens_list[:end_pos],
        skip_special_tokens=(not detokenization_include_special_tokens),
    )


@dataclass(frozen=True)
class CompletionOutlet:
    """Worker-free completion outlet for gathering text and sending completions.

    Holds only the frozen decode context, completion config, tokenizer/book,
    response queue, and stateless engines — never ``BatchGenWorker``.
    """

    decode_ctx: Any
    completion_ctx: CompletionContext
    query_book: Any
    tokenizer: Any
    pad_token_id: int
    detokenization_include_special_tokens: bool
    response_queue: Any
    kv_capacity_engine: Any
    step_observability_engine: Any
    batch_logprobs: Optional[dict] = None
    tap_store: Any = None

    def _trajectory_decoded_tokens(self, seq: "SequenceEntry"):
        return self.decode_ctx.sched.trajectories.decoded_tokens_for_sequence(seq.uuid)

    def _decode_tokens(self, tokens, min_tokens: int = 1) -> str:
        return decode_tokens_to_string(
            tokens,
            tokenizer=self.tokenizer,
            eos_token_ids=self.completion_ctx.eos_token_ids,
            pad_token_id=self.pad_token_id,
            detokenization_include_special_tokens=self.detokenization_include_special_tokens,
            min_tokens=min_tokens,
        )

    def _slice_completion_token_ids(
        self, tokens, min_tokens: int = 1
    ) -> List[int]:
        if hasattr(tokens, "dim") and tokens.dim() > 1:
            tokens = tokens.squeeze(0)
        tokens_list = tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
        eos_ids = self.completion_ctx.eos_token_ids
        eos_positions = [i for i, t in enumerate(tokens_list) if t in eos_ids and i >= min_tokens]
        if eos_positions:
            end_pos = eos_positions[0] + 1
        else:
            early_eos = [i for i, t in enumerate(tokens_list[:min_tokens]) if t in eos_ids]
            if early_eos and all(t == self.pad_token_id for t in tokens_list[early_eos[0] + 1:]):
                end_pos = early_eos[0] + 1
            else:
                non_pad = [i for i, t in enumerate(tokens_list) if t != self.pad_token_id]
                end_pos = non_pad[-1] + 1 if non_pad else len(tokens_list)
        return tokens_list[:end_pos]

    def _detokenize_owned_completions(self, owned_entries: list) -> dict:
        result = {}
        batch_decode = getattr(self.tokenizer, "batch_decode", None)
        if len(owned_entries) > 1 and callable(batch_decode):
            try:
                sliced = [
                    self._slice_completion_token_ids(toks) for _, toks, _ in owned_entries
                ]
                texts = batch_decode(
                    sliced,
                    skip_special_tokens=(not self.detokenization_include_special_tokens),
                )
                if len(texts) != len(owned_entries):
                    raise ValueError("batch_decode length mismatch")
                for (uuid, _, cached), text in zip(owned_entries, texts):
                    result[uuid] = (text, cached)
                return result
            except Exception:
                pass
        for uuid, decoded_tokens, cached in owned_entries:
            try:
                text = self._decode_tokens(decoded_tokens)
            except Exception:
                text = ""
            result[uuid] = (text, cached)
        return result

    def gather_completed_tokens(
        self, completed_uuids: List[str], *, deadline_check=None, shutdown_probe=None,
    ) -> dict:
        """Gather decoded tokens from owning ranks for completed sequences."""
        if not completed_uuids:
            return {}
        import torch.distributed as dist

        sched = self.decode_ctx.sched
        facts = self.decode_ctx.facts
        uuid_to_local = sched.seq_table.uuid_to_local
        owned_entries = []
        for uuid in completed_uuids:
            if uuid in uuid_to_local:
                local_idx = uuid_to_local[uuid]
                seq = sched.pool.get_sequence(uuid)
                if (
                    seq is not None
                    and local_idx in self.query_book
                    and facts.rank_ctx.owns_host_kv(seq)
                ):
                    decoded_tokens = self._trajectory_decoded_tokens(seq)
                    state = sched.prefix.prefix_sequence_states.get(seq.global_idx)
                    cached = 0 if state is None else int(state.compute_cached_tokens)
                    owned_entries.append((uuid, decoded_tokens, cached))
        my_tokens = self._detokenize_owned_completions(owned_entries)

        if self.batch_logprobs:
            # Request IDs are strings. The optional None key carries sparse
            # histories even from former owners that no longer hold the row.
            parts = {
                uuid: self.batch_logprobs[uuid].records
                for uuid in completed_uuids
                if uuid in self.batch_logprobs and self.batch_logprobs[uuid].records
            }
            if parts:
                my_tokens[None] = parts

        probe = make_wait_probe(
            "gather_completed_tokens", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )
        if (
            probe is None
            and facts.world_size > 1
            and callable(getattr(dist, "is_initialized", None))
            and dist.is_initialized()
            and callable(getattr(dist, "gather_object", None))
            and callable(getattr(dist, "broadcast_object_list", None))
        ):
            from batchgen.worker.sync import get_cpu_control_group

            group = None
            if callable(getattr(dist, "is_initialized", None)) and dist.is_initialized():
                group = get_cpu_control_group(facts.world_size, dist_mod=dist)
            all_tokens = [None] * facts.world_size if facts.rank == 0 else None
            if group is not None:
                dist.gather_object(my_tokens, all_tokens, dst=0, group=group)
            else:
                dist.gather_object(my_tokens, all_tokens, dst=0)
            merged = {}
            sync_box = [None, None]
            if facts.rank == 0:
                owner_cached = {}
                err_msg = None
                for src_rank, rank_tokens in enumerate(all_tokens):
                    if rank_tokens:
                        parts = rank_tokens.pop(None, None)
                        if parts and self.batch_logprobs is not None:
                            for uuid, records in parts.items():
                                history = self.batch_logprobs.get(uuid)
                                if history is not None and records is not history.records:
                                    history.merge(records)
                        for uuid, (text, cached) in rank_tokens.items():
                            merged[uuid] = text
                            if cached is None:
                                continue
                            if uuid in owner_cached and owner_cached[uuid][1] != cached:
                                err_msg = (
                                    f"cached_tokens for {uuid} disagree between host-KV "
                                    f"owners: rank {owner_cached[uuid][0]} reports "
                                    f"{owner_cached[uuid][1]}, rank {src_rank} reports {cached}"
                                )
                                break
                            owner_cached[uuid] = (src_rank, cached)
                    if err_msg is not None:
                        break
                if err_msg is None:
                    missing = sorted(set(merged) - set(owner_cached))
                    if missing:
                        err_msg = (
                            f"no host-KV owner reported cached_tokens for completed "
                            f"sequence(s) {missing[:8]} ({len(missing)} total)"
                        )
                cached_map = (
                    {u: c for u, (_, c) in owner_cached.items() if c != 0}
                    if err_msg is None
                    else None
                )
                sync_box = [err_msg, cached_map]
            if group is not None:
                dist.broadcast_object_list(sync_box, src=0, group=group)
            else:
                dist.broadcast_object_list(sync_box, src=0)
            err_msg, cached_map = sync_box
            if err_msg is not None:
                raise RuntimeError(err_msg)
            for uuid in completed_uuids:
                seq = sched.pool.get_sequence(uuid)
                if seq is not None:
                    seq.prefix_cached_tokens = cached_map.get(uuid, 0)
            return merged

        if probe is None:
            all_tokens = [None] * facts.world_size
            dist.all_gather_object(all_tokens, my_tokens)
        else:
            from batchgen.worker.sync import get_cpu_control_group

            group = None
            if callable(getattr(dist, "is_initialized", None)) and dist.is_initialized():
                group = get_cpu_control_group(facts.world_size, dist_mod=dist)
            completed, all_tokens = bounded_all_gather_object(
                my_tokens,
                world_size=facts.world_size,
                device=facts.device,
                probe=probe,
                group=group,
            )
            if not completed:
                raise BoundedCollectiveShutdown("cohort shutdown during gather_completed_tokens")

        merged = {}
        owner_cached = {}
        for src_rank, rank_tokens in enumerate(all_tokens):
            if rank_tokens:
                parts = rank_tokens.pop(None, None)
                if parts and facts.rank == 0 and self.batch_logprobs is not None:
                    for uuid, records in parts.items():
                        history = self.batch_logprobs.get(uuid)
                        if history is not None and records is not history.records:
                            history.merge(records)
                for uuid, (text, cached) in rank_tokens.items():
                    merged[uuid] = text
                    if cached is None:
                        continue
                    if uuid in owner_cached and owner_cached[uuid][1] != cached:
                        raise RuntimeError(
                            f"cached_tokens for {uuid} disagree between host-KV "
                            f"owners: rank {owner_cached[uuid][0]} reports "
                            f"{owner_cached[uuid][1]}, rank {src_rank} reports {cached}"
                        )
                    owner_cached[uuid] = (src_rank, cached)
        missing = sorted(set(merged) - set(owner_cached))
        if missing:
            raise RuntimeError(
                f"no host-KV owner reported cached_tokens for completed "
                f"sequence(s) {missing[:8]} ({len(missing)} total)"
            )
        for uuid, (_, cached) in owner_cached.items():
            seq = sched.pool.get_sequence(uuid)
            if seq is not None:
                seq.prefix_cached_tokens = cached
        return merged

    def _owns_completion_delivery(self, seq: "SequenceEntry") -> bool:
        """True on the single rank that owns completion emission for ``seq``.

        Pure DP (G == 1): ``seq.assigned_rank == rank``.
        Resident TP-G (G > 1): the group leader ``decode_dp_group * G`` via
        ``rank_ctx.owns_host_kv(seq)``, failing fast if ``decode_dp_group``
        was never stamped so no group's completion can be silently dropped.
        """
        rank_ctx = self.decode_ctx.facts.rank_ctx
        if rank_ctx.decode_group_size > 1 and seq.decode_dp_group is None:
            raise ValueError(
                f"CompletionOutlet requires decode_dp_group for sequence {seq.uuid} "
                f"under decode_group_size={rank_ctx.decode_group_size}"
            )
        return rank_ctx.owns_host_kv(seq)

    def deliver_completion(self, seq: "SequenceEntry") -> None:
        """Point 2: snapshot and enqueue output without releasing any row state.

        Only the single completion owner (``assigned_rank`` when G == 1, or the
        ``decode_dp_group`` leader when G > 1) writes to the delivery channel.
        Replicas remember delivery together; the coordinated release propagates
        this marker to all ranks before the final completion outlet runs.
        """
        if seq.completion_delivered or self.response_queue is None:
            return
        if self._owns_completion_delivery(seq):
            text = self._decode_tokens(self._trajectory_decoded_tokens(seq))
            state = self.decode_ctx.sched.prefix.prefix_sequence_states.get(seq.global_idx)
            cached = int(seq.prefix_cached_tokens if state is None else state.compute_cached_tokens)
            fields = {}
            if self.batch_logprobs:
                history = self.batch_logprobs.get(seq.uuid)
                if history is not None:
                    fields["token_logprobs"] = [
                        history.records.get(i) for i in range(len(history.records))
                    ]
            self.response_queue.put({
                "type": "completion", "request_id": seq.uuid,
                "batch_id": getattr(seq, "batch_id", None),
                "global_idx": seq.global_idx, "text": text,
                "prompt_length": seq.original_prompt_length,
                "decoded_length": seq.decoded_length,
                "finish_reason": CompletionHandler.get_finish_reason(self.completion_ctx, seq),
                "cached_tokens": cached,
                "computed_tokens": max(int(seq.prompt_length) - cached, 0),
                "admitted_at": seq.admitted_at, "completed_at": time.time(),
                **fields,
            })
        seq.completion_delivered = True

    def report_completion(
        self, uuid: str, gathered_text: Optional[str] = None
    ) -> None:
        """Report a single sequence completion and release its trajectory/slot state."""
        sched = self.decode_ctx.sched
        rank = self.completion_ctx.rank
        seq = sched.pool.get_sequence(uuid)
        if seq is None:
            return
        if self.tap_store is not None:
            self.tap_store.on_sequences_finished((uuid,))
        fallback_text = ""
        trajectory_slot = None
        traj = sched.trajectories
        if traj.trajectory_book is not None and traj.trajectory_book.has_sequence(uuid):
            trajectory_slot = traj.trajectory_book.slot_for(uuid)
        if (
            rank == 0
            and gathered_text is None
            and seq.decoded_length > 0
            and trajectory_slot is not None
        ):
            try:
                fallback_text = self._decode_tokens(
                    self._trajectory_decoded_tokens(seq)
                )
            except Exception:
                fallback_text = ""

        self.kv_capacity_engine._release_completed_trajectory_slot(
            self.decode_ctx, trajectory_slot
        )
        traj.publish_pool_capacity(
            response_queue=self.response_queue,
            rank=rank,
            model_context_length=self.completion_ctx.model_context_length,
        )
        self.kv_capacity_engine._release_completed_slot_index(
            self.decode_ctx, seq, uuid, query_book=self.query_book
        )
        self.step_observability_engine._maybe_emit_prefix_drain_metric(self.decode_ctx)

        cached_tokens = int(seq.prefix_cached_tokens)
        computed_tokens = max(int(seq.prompt_length) - cached_tokens, 0)
        if seq.session_id is not None and self._owns_completion_delivery(seq):
            logging.info(
                "[SESSION] complete request=%s traj=%s session=%s parent=%s "
                "prompt_tokens=%d cached_tokens=%d computed_tokens=%d "
                "decoded_tokens=%d rank=%d",
                seq.uuid, seq.traj_id, seq.session_id, seq.parent_session_id,
                seq.original_prompt_length, cached_tokens, computed_tokens,
                seq.decoded_length, rank,
            )
        fields = {}
        if self.batch_logprobs:
            history = self.batch_logprobs.pop(uuid, None)
            if rank == 0 and history is not None:
                fields = {"token_logprobs": [
                    history.records.get(i) for i in range(len(history.records))
                ]}
        if rank != 0 or self.response_queue is None or seq.completion_delivered:
            return
        text = gathered_text if gathered_text is not None else fallback_text
        self.response_queue.put({
            "type": "completion",
            "request_id": uuid,
            "batch_id": getattr(seq, "batch_id", None),
            "global_idx": seq.global_idx,
            "text": text,
            "prompt_length": seq.original_prompt_length,
            "decoded_length": seq.decoded_length,
            "finish_reason": CompletionHandler.get_finish_reason(
                self.completion_ctx, seq
            ),
            "cached_tokens": cached_tokens,
            "computed_tokens": computed_tokens,
            "admitted_at": seq.admitted_at,
            "completed_at": time.time(),
            **fields,
        })


def finish_prefill_completed_sequences(
    prefill_uuids, pool, *, sync_metadata, completion_outlet, replica_installed,
):
    """Synchronize prefill lengths, release rows that exhausted their budget, then report them."""
    from batchgen.sequence import SequenceStatus
    from batchgen.worker.admission.plan import StatusEdge, update_batch_status

    if not prefill_uuids:
        return []

    # Replicate owner-side decoded_length / current_context_length to all
    # ranks. Also required by _report_completion, which reads those fields
    # on rank 0 for sequences owned elsewhere.
    sync_metadata(prefill_uuids)

    completed_uuids = []
    for uuid in prefill_uuids:
        seq = pool.get_sequence(uuid)
        if seq is None or seq.status != SequenceStatus.PREFILLED:
            continue
        if seq.decoded_length >= seq.max_decode_length:
            completed_uuids.append(uuid)

    if not completed_uuids:
        return []

    outlet = completion_outlet()
    ctx = outlet.decode_ctx
    rank = ctx.facts.rank
    uuid_to_local = ctx.sched.seq_table.uuid_to_local
    gpu_resident = ctx.gpu_resident
    kv = outlet.kv_capacity_engine
    if rank == 0:
        logging.info(
            f"[PREFILL] {len(completed_uuids)}/{len(prefill_uuids)} sequences "
            f"completed at prefill (decode budget satisfied by the first "
            f"sampled token); they skip the decode phase"
        )
        if replica_installed:
            # Cumulative over the phase; per-wave deltas come from
            # consecutive lines. The uninstall log never fires on
            # prefill-only workloads, so this is the only readout.
            status = ctx.core_engine.weight_stream_status()
            logging.info(
                "[REPLICA] wave status rank=%d producer_seconds=%s "
                "counters=%s",
                rank,
                status.get("producer_seconds"),
                {
                    module_type: {
                        "copied": entry.get("copied", 0),
                        "replica_pulled": entry.get("replica_pulled", 0),
                    }
                    for module_type, entry in status.get(
                        "by_type", {}
                    ).items()
                },
            )

    # Same order as the decode-phase completion handling in generate():
    # gather text -> release KV -> scalar cleanup -> status -> report.
    # _gather_completed_tokens is a collective; every rank calls it with
    # the identical uuid list.
    gathered_texts = outlet.gather_completed_tokens(completed_uuids)

    my_completed = [u for u in completed_uuids if u in uuid_to_local]
    if my_completed:
        # prefill_prepacked writes KV straight to host, so most of these
        # never registered with the GPU paged manager.
        gpu_allocated = [u for u in my_completed if u in gpu_resident]
        kda_only = [u for u in my_completed if u not in gpu_resident]
        if gpu_allocated:
            kv._release_gpu_kv_pages(ctx, [uuid_to_local[uuid] for uuid in gpu_allocated])
        if kda_only:
            kv._release_kda_state_slots(ctx, [
                pool.get_sequence(uuid).global_idx
                for uuid in kda_only
            ])
        # These rows complete out of PREFILLED, so this release removes
        # nothing from decode: the rows remaining in decode are exactly
        # the ones in decode right now.
        kv._release_host_kv_pages_for_batch(
            ctx, my_completed,
            remaining_decode_uuids=pool.get_sequences_by_status(
                SequenceStatus.IN_DECODE
            ),
        )
    for uuid in completed_uuids:
        seq = pool.get_sequence(uuid)
        if seq is not None:
            seq.finish_and_release()
            gpu_resident.drop(uuid)

    update_batch_status(
        pool, rank, completed_uuids, SequenceStatus.COMPLETED, StatusEdge.COMPLETION
    )

    # Runs LAST: _report_completion pops the local-index map and frees the
    # buffer-pool slot.
    for uuid in completed_uuids:
        outlet.report_completion(uuid, gathered_text=gathered_texts.get(uuid))

    return completed_uuids
