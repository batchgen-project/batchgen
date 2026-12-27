"""Responsibility: Admit queued prompts and place sequences across ranks.
Owns: Prompt validation, trajectory reservations and sharing decisions.
Depends on: Sequence storage, query bindings, prefix state and rank collectives.
Out of scope: Prefill wave selection and model execution.

- ``admit_sequences_from_message`` validates each entry's decode budget,
  creates ``SequenceEntry`` objects, binds their prompt tokens into the
  node-shared trajectory pool, updates ``max_input_length``, and builds local
  QueryBook bindings.
- ``plan_prompt_bindings`` / ``bind_admitted_prompts`` reject prompts that
  exceed ``model_context_length``, reserve full model-context chains in the
  trajectory book (rolling back all slots on failure), stamp prefix prefill
  order, and trigger rank and decode DP group assignment.
- ``pack_decode_dp_groups_for_sharing`` places ungrouped sequences onto serve
  groups by predicted prefill seconds while pinning evicted re-entries to their
  recorded serve group.
- ``assign_ranks_for_prefix_sharing`` + ``verify_rank_assignment_determinism``
  assign DP ranks for prefix-sharing waves and cross-check every rank's input
  and output digest through one collective determinism gate.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Admit new request messages into the worker global batch, assign "
        "decode DP groups / prefix rank packing, and manage intake query-book "
        "slots."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.prefix_reuse.rank_packing",
        "batchgen.prefix_reuse.wave_plan",
        "batchgen.worker.state.query_slots",
        "batchgen.sequence",
        "batchgen.sequence.multimodal",
        "batchgen.worker.token_logprobs",
    ),
    "reads": (
        "ctx.device",
        "ctx.model_context_length",
        "ctx.pool",
        "ctx.prefix",
        "ctx.rank",
        "ctx.seq_table",
        "ctx.traj",
        "ctx.world_size",
        "decode_state.add_group_uuids",
        "decode_state.register_logprob_history",
        "dist_module.all_gather",
        "entry.get",
        "msg.get",
        "pool.assign_rank",
        "pool.get_sequence",
        "pool.get_sequence().assigned_rank",
        "pool.get_sequence().status",
        "pool.get_sequence().uuid",
        "pool[].assigned_rank",
        "pool[].status",
        "pool[].uuid",
        "prefix_reuse.stamp_prefix_prefill_order",
        "prompt_ids[].numel",
        "rank_ctx.decode_group_size",
        "rank_ctx.owns_sequence",
        "rank_ctx.rank",
        "rank_ctx.world_size",
        "response_queue.put",
        "seq.prompt_length",
        "seq.uuid",
        "seqs[].decode_dp_group",
        "seqs[].evicted_from_dp_group",
        "seqs[].prompt_length",
        "seqs[].status",
        "seqs[].uuid",
    ),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "admit_sequences_from_message validates every entry's max_tokens before creating any SequenceEntry and binds prompts before updating max_input_length and local QueryBook bindings.",
        "bind_admitted_prompts runs deterministically on every rank with zero collectives, writes prompts to the trajectory book before stamping prefix prefill order or assigning ranks/DP groups, and releases all newly reserved slots if any write raises.",
        "assign_ranks_for_prefix_sharing runs verify_rank_assignment_determinism across all ranks before mutating local QueryBook bindings or calling pool.assign_rank.",
        "Rank placement accounts for existing assigned rows before placing admitted rows.",
    ),
}

import hashlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from batchgen.sequence import SequenceEntry, SequenceStatus
from batchgen.sequence.multimodal import digest_bytes, planning_tokens


def admitted_prompt_ids(entry: dict) -> torch.Tensor:
    """Return one admission entry's prompt token ids as a shared CPU tensor."""
    token_ids = entry.get("input_ids")
    allowed = (np.int32, np.int64) if entry.get("multimodal_inputs") is not None else (np.int32,)
    if not (
        isinstance(token_ids, np.ndarray)
        and token_ids.ndim == 1
        and token_ids.dtype in allowed
    ):
        raise TypeError(
            f"admission entry {entry.get('request_id')!r}: input_ids must be a "
            f"1-D {'/'.join(d.__name__ for d in allowed)} numpy array, got {type(token_ids).__name__}"
            + (
                f" of shape {token_ids.shape} and dtype {token_ids.dtype}"
                if isinstance(token_ids, np.ndarray) else ""
            )
        )
    return torch.from_numpy(token_ids)


@dataclass(frozen=True)
class IntakeContext:
    """Worker-free state view consumed by ``IntakePolicy`` operations."""

    rank: int
    world_size: int
    device: Any
    pool: Any
    seq_table: Any
    traj: Any
    prefix: Any
    model_context_length: Optional[int]


@dataclass(frozen=True)
class PromptBindPlan:
    """Pure split of incoming prompt indices into valid vs over-context."""

    valid_indices: Tuple[int, ...]
    rejected_indices: Tuple[int, ...]


@dataclass(frozen=True)
class AdmittedBatchOutcome:
    """Summary returned by ``IntakePolicy.admit_sequences_from_message``."""

    new_uuids: Tuple[str, ...]
    max_prompt_length: int
    start_idx: int


class IntakePolicy:
    """Stateless intake and prefix-sharing placement policy."""

    @staticmethod
    def bind_local_query_book_for_admitted(
        uuids: Sequence[str],
        *,
        pool: Any,
        rank_ctx: Any,
        query_book: Any,
        seq_table: Any,
    ) -> None:
        """Bind local QueryBook slots for every owned sequence in ``uuids``."""
        from batchgen.worker.state.query_slots import bind_query_book_slot

        for uuid in uuids:
            seq = pool.get_sequence(uuid)
            if seq is None or not rank_ctx.owns_sequence(seq):
                continue
            bind_query_book_slot(
                uuid,
                seq,
                query_book=query_book,
                table=seq_table,
            )

    @staticmethod
    def plan_prompt_bindings(
        lengths: Sequence[int], model_context_length: int
    ) -> PromptBindPlan:
        """Pure plan: separate prompts that fit the model context from over-context ones."""
        valid: List[int] = []
        rejected: List[int] = []
        for idx, length in enumerate(lengths):
            if int(length) < int(model_context_length):
                valid.append(idx)
            else:
                rejected.append(idx)
        return PromptBindPlan(
            valid_indices=tuple(valid),
            rejected_indices=tuple(rejected),
        )

    @staticmethod
    def admit_sequences_from_message(
        ctx: Optional[IntakeContext] = None,
        msg: Optional[dict] = None,
        *,
        rank_ctx: Optional[Any] = None,
        pool: Optional[Any] = None,
        seq_table: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        prefix_reuse: Optional[Any] = None,
        decode_state: Optional[Any] = None,
        query_book: Optional[Any] = None,
        response_queue: Any = None,
        model_context_length: Optional[int] = None,
        prefill_prefix_pool_enabled: Any = False,
        packing_mode_enabled: Optional[Callable[[List[Any]], bool]] = None,
        stamp_prefix_prefill_order: Optional[Callable[[List[str]], None]] = None,
        assign_ranks: Optional[Callable[[List[str]], None]] = None,
        assign_decode_dp_groups: Optional[Callable[[List[str]], None]] = None,
        on_max_input_length: Optional[Callable[[int], None]] = None,
        bind_prompts: Optional[Callable[[List[str], List[torch.Tensor]], None]] = None,
        update_group_uuids: Optional[Callable[[List[str]], None]] = None,
        update_max_input_length: Optional[Callable[[int], None]] = None,
        build_local_query_book: Optional[Callable[[List[str]], None]] = None,
    ) -> Optional[AdmittedBatchOutcome]:
        """Admit new sequences from an admission message into ``pool``."""
        if msg is None:
            return None
        entries = msg.get("entries", [])
        if not entries:
            return None
        missing_budget = [
            entry.get("request_id") for entry in entries
            if entry.get("max_tokens") is None
        ]
        if missing_budget:
            raise ValueError(
                f"admission entries {missing_budget!r} carry no max_tokens; every "
                "admitted sequence must carry its own decode budget"
            )

        resolved_prefix = prefix_reuse if prefix_reuse is not None else (
            ctx.prefix if ctx is not None else None
        )
        if resolved_prefix is not None:
            resolved_prefix.rearm_drain_metric()

        resolved_pool = pool if pool is not None else ctx.pool
        resolved_rank = rank_ctx.rank if rank_ctx is not None else ctx.rank
        resolved_table = seq_table if seq_table is not None else (
            ctx.seq_table if ctx is not None else None
        )
        resolved_traj = traj_store if traj_store is not None else (
            ctx.traj if ctx is not None else None
        )
        resolved_mctx = (
            model_context_length
            if model_context_length is not None
            else (ctx.model_context_length if ctx is not None else None)
        )

        existing_max_idx = max(
            (seq.global_idx for seq in resolved_pool), default=-1
        )
        start_idx = existing_max_idx + 1

        admitted_at = time.time()
        new_uuids: List[str] = []
        prompt_ids: List[torch.Tensor] = []
        for i, entry in enumerate(entries):
            global_idx = start_idx + i
            max_dec = int(entry["max_tokens"])
            prompt_ids.append(admitted_prompt_ids(entry))
            # The idle worker loop can retain its last admission message.
            # Transfer image ownership so terminal release also frees that batch.
            new_seq = SequenceEntry(
                uuid=entry["request_id"],
                global_idx=global_idx,
                prompt_length=0,
                max_decode_length=max_dec,
                multimodal_inputs=entry.pop("multimodal_inputs", None),
                token_types=entry.pop("token_types", None),
                media_namespace=entry.get("media_namespace"),
                media_digest=entry.get("media_digest"),
            )
            if prompt_ids[-1].dtype == torch.int64:
                new_seq.multimodal_input_ids = prompt_ids[-1]
                del entry["input_ids"]
            new_seq.batch_id = entry.get("batch_id")
            new_seq.priority = entry.get("priority", 0)
            new_seq.sampling_params = entry.get("sampling_params")
            new_seq.ignore_eos = bool(entry.get("ignore_eos", False))
            new_seq.traj_id = entry.get("traj_id")
            new_seq.session_id = entry.get("session_id")
            new_seq.parent_session_id = entry.get("parent_session_id")
            new_seq.admitted_at = admitted_at
            resolved_pool.add_sequence(new_seq)
            new_uuids.append(new_seq.uuid)

        if update_group_uuids is not None:
            update_group_uuids(new_uuids)
        elif decode_state is not None:
            decode_state.add_group_uuids(new_uuids)

        if bind_prompts is not None:
            bind_prompts(new_uuids, prompt_ids)
        else:
            IntakePolicy.bind_admitted_prompts(
                ctx,
                new_uuids,
                prompt_ids,
                rank_ctx=rank_ctx,
                pool=resolved_pool,
                seq_table=resolved_table,
                traj_store=resolved_traj,
                prefix_reuse=resolved_prefix,
                decode_state=decode_state,
                model_context_length=resolved_mctx,
                response_queue=response_queue,
                prefill_prefix_pool_enabled=prefill_prefix_pool_enabled,
                packing_mode_enabled=packing_mode_enabled,
                stamp_prefix_prefill_order=stamp_prefix_prefill_order,
                assign_ranks=assign_ranks,
                assign_decode_dp_groups=assign_decode_dp_groups,
            )

        max_prompt = 0
        for u in new_uuids:
            seq = resolved_pool.get_sequence(u)
            if seq is not None and seq.prompt_length > max_prompt:
                max_prompt = seq.prompt_length
        if update_max_input_length is not None:
            update_max_input_length(max_prompt)
        elif on_max_input_length is not None:
            on_max_input_length(max_prompt)

        if build_local_query_book is not None:
            build_local_query_book(new_uuids)
        elif query_book is not None and resolved_table is not None and rank_ctx is not None:
            IntakePolicy.bind_local_query_book_for_admitted(
                new_uuids,
                pool=resolved_pool,
                rank_ctx=rank_ctx,
                query_book=query_book,
                seq_table=resolved_table,
            )

        for uuid in new_uuids:
            seq = resolved_pool.get_sequence(uuid)
            if seq is not None and seq.session_id is not None and seq.assigned_rank == resolved_rank:
                logging.info(
                    "[SESSION] admit request=%s traj=%s session=%s parent=%s "
                    "prompt_tokens=%d rank=%d",
                    seq.uuid, seq.traj_id, seq.session_id, seq.parent_session_id,
                    seq.prompt_length, resolved_rank,
                )

        if resolved_rank == 0:
            logging.info(
                f"[ADMIT] Admitted {len(entries)} sequences "
                f"(global_idx {start_idx}-{start_idx + len(entries) - 1}), "
                f"global_batch now has {len(resolved_pool)} sequences"
            )
        return AdmittedBatchOutcome(
            new_uuids=tuple(new_uuids),
            max_prompt_length=max_prompt,
            start_idx=start_idx,
        )

    @staticmethod
    def bind_admitted_prompts(
        ctx: Optional[IntakeContext],
        uuids: List[str],
        prompt_ids: List[torch.Tensor],
        *,
        response_queue: Any = None,
        rank_ctx: Optional[Any] = None,
        pool: Optional[Any] = None,
        seq_table: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        prefix_reuse: Optional[Any] = None,
        decode_state: Optional[Any] = None,
        model_context_length: Optional[int] = None,
        publish_capacity: Optional[Callable[[], None]] = None,
        prefill_prefix_pool_enabled: Any = False,
        packing_mode_enabled: Optional[Callable[[List[Any]], bool]] = None,
        stamp_prefix_prefill_order: Optional[Callable[[List[str]], None]] = None,
        assign_ranks: Optional[Callable[[List[str]], None]] = None,
        assign_decode_dp_groups: Optional[Callable[[List[str]], None]] = None,
    ) -> List[str]:
        """Bind newly admitted prompts into trajectory reservations (rank-local)."""
        resolved_pool = pool if pool is not None else ctx.pool
        resolved_rank = rank_ctx.rank if rank_ctx is not None else ctx.rank
        resolved_mctx = (
            model_context_length
            if model_context_length is not None
            else ctx.model_context_length
        )
        resolved_traj = traj_store if traj_store is not None else ctx.traj

        sequences = [resolved_pool.get_sequence(u) for u in uuids]
        lengths = [int(token_ids.numel()) for token_ids in prompt_ids]
        plan = IntakePolicy.plan_prompt_bindings(lengths, resolved_mctx)

        for idx in plan.rejected_indices:
            seq = sequences[idx]
            length = lengths[idx]
            if resolved_rank == 0:
                logging.warning(
                    f"[ADMIT] Rejecting {seq.uuid}: prompt length {length} >= "
                    f"model context {resolved_mctx}"
                )
            if response_queue is not None and resolved_rank == 0:
                response_queue.put({
                    "type": "completion",
                    "request_id": seq.uuid,
                    "batch_id": getattr(seq, "batch_id", None),
                    "error": {
                        "code": "context_length_exceeded",
                        "message": (
                            f"Prompt length {length} exceeds "
                            f"model context {resolved_mctx}"
                        ),
                    },
                    "text": "",
                })
            resolved_pool.remove_sequence(seq.uuid)

        valid_uuids: List[str] = []
        valid_pairs: List[Tuple[Any, torch.Tensor]] = []
        for idx in plan.valid_indices:
            seq = sequences[idx]
            seq.bind_admission_prompt_length(lengths[idx])
            valid_uuids.append(seq.uuid)
            valid_pairs.append((seq, prompt_ids[idx]))

        book = resolved_traj.trajectory_book
        if book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        sequence_ids = [seq.uuid for seq, _ in valid_pairs]
        reserved_tokens = [resolved_mctx] * len(valid_pairs)
        reserved_slots = book.bind_batch(sequence_ids, reserved_tokens)
        try:
            for (seq, token_ids), slot in zip(valid_pairs, reserved_slots):
                actual_prompt_len = int(token_ids.numel())
                book.write_prompt(slot, token_ids)
                seq.assign_buffer_slot(slot)
                seq.bind_admitted_prompt(actual_prompt_len, clear_dense_views=True)
                seq.clamp_decode_to_context(actual_prompt_len, resolved_mctx)
        except Exception:
            for slot in reserved_slots:
                if slot in book._records:
                    book.release(slot)
            raise
        if publish_capacity is not None:
            publish_capacity()
        elif hasattr(resolved_traj, "publish_pool_capacity"):
            resolved_traj.publish_pool_capacity(
                response_queue=response_queue,
                rank=resolved_rank,
                model_context_length=resolved_mctx,
            )

        is_pool_enabled = (
            prefill_prefix_pool_enabled()
            if callable(prefill_prefix_pool_enabled)
            else bool(prefill_prefix_pool_enabled)
        )
        # Reuse the already-materialized prompt tensors across admission-time
        # prefix ordering and rank/group packing so we do not re-copy every
        # prompt out of QueryBook multiple times.
        prompt_cache = {seq.uuid: token_ids for seq, token_ids in valid_pairs}
        prev_cache = (
            None
            if resolved_traj is None
            else getattr(resolved_traj, "_admitted_prompt_tokens_cache", None)
        )
        if resolved_traj is not None:
            try:
                resolved_traj._admitted_prompt_tokens_cache = prompt_cache
            except AttributeError:
                pass
        try:
            if is_pool_enabled:
                if stamp_prefix_prefill_order is not None:
                    stamp_prefix_prefill_order(valid_uuids)
                elif packing_mode_enabled is not None:
                    prefix_reuse.stamp_prefix_prefill_order(
                        valid_uuids, global_batch=resolved_pool, traj_store=resolved_traj,
                        packing_mode_enabled=packing_mode_enabled,
                    )
            if assign_ranks is not None:
                assign_ranks(valid_uuids)
            if assign_decode_dp_groups is not None:
                assign_decode_dp_groups(valid_uuids)
        finally:
            if resolved_traj is not None:
                try:
                    resolved_traj._admitted_prompt_tokens_cache = prev_cache
                except AttributeError:
                    pass

        if decode_state is not None:
            from batchgen.worker.token_logprobs import TokenLogprobHistory

            for uuid in valid_uuids:
                seq = resolved_pool.get_sequence(uuid)
                params = getattr(seq, "sampling_params", None) if seq is not None else None
                if params and "logprobs_k" in params:
                    decode_state.register_logprob_history(
                        uuid, TokenLogprobHistory(params["logprobs_k"])
                    )
        return valid_uuids

    @staticmethod
    def pack_decode_dp_groups_for_sharing(
        ctx: Optional[IntakeContext],
        seqs: Sequence[Any],
        num_dp: int,
        residency: Optional[Dict[str, Tuple[int, float]]] = None,
        *,
        profile: Any,
        page_tokens: Optional[int] = None,
        chunk_tokens: int,
        pool: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        prefix_reuse: Optional[Any] = None,
        trajectory_tokens: Optional[Callable[..., torch.Tensor]] = None,
    ) -> List[int]:
        """Place ungrouped sequences on serve groups by predicted prefill seconds."""
        from batchgen.prefix_reuse.rank_packing import (
            pack_groups_for_sharing,
            prompt_score_from_length,
        )

        resolved_pool = pool if pool is not None else ctx.pool
        resolved_traj = traj_store if traj_store is not None else (
            ctx.traj if ctx is not None else None
        )
        resolved_prefix = prefix_reuse if prefix_reuse is not None else (
            ctx.prefix if ctx is not None else None
        )
        resolved_page_tokens = (
            int(page_tokens)
            if page_tokens is not None
            else int(resolved_prefix.prefix_cache_runtime_config.group_specs[0].raw_page_tokens)
        )
        resolved_tokens = (
            trajectory_tokens if trajectory_tokens is not None else resolved_traj.tokens
        )

        def pinned_load(seq) -> float:
            return prompt_score_from_length(
                int(seq.prompt_length),
                block_tokens=resolved_page_tokens,
                chunk_tokens=chunk_tokens,
                profile=profile,
            )

        groups: List[Optional[int]] = []
        queued: List[Any] = []
        fixed: List[Tuple[int, float]] = []
        for seq in seqs:
            group = seq.evicted_from_dp_group
            if group is None and (
                seq.status == SequenceStatus.EVICTED
                or getattr(seq, "evicted_token_ids", None) is not None
            ):
                raise RuntimeError(
                    f"re-entering sequence {seq.uuid} has no recorded serve group "
                    "to return to; its decoded tokens live only on the node it "
                    "decoded on, so it cannot be placed identically on every rank"
                )
            if group is not None:
                fixed.append((int(group), pinned_load(seq)))
            else:
                queued.append(seq)
            groups.append(group)

        owes_prefill = (
            SequenceStatus.QUEUEING,
            SequenceStatus.IN_PREFILL,
            SequenceStatus.EVICTED,
        )
        for seq in resolved_pool:
            if seq.decode_dp_group is None or seq.status not in owes_prefill:
                continue
            fixed.append((int(seq.decode_dp_group), pinned_load(seq)))

        cached_prompts = (
            None
            if resolved_traj is None
            else getattr(resolved_traj, "_admitted_prompt_tokens_cache", None)
        )
        prompts = []
        for seq in queued:
            tok = None if cached_prompts is None else cached_prompts.get(seq.uuid)
            if tok is None or int(tok.numel()) != int(seq.prompt_length):
                tok = resolved_tokens(seq, length=seq.prompt_length)
            prompts.append(planning_tokens(seq, tok))
        packed = iter(pack_groups_for_sharing(
            prompts,
            num_groups=num_dp,
            block_tokens=resolved_page_tokens,
            chunk_tokens=chunk_tokens,
            profile=profile,
            fixed=fixed,
            resident=[
                {residency[seq.uuid][0]: residency[seq.uuid][1]}
                if seq.uuid in residency else {}
                for seq in queued
            ] if residency else (),
        ))
        return [next(packed) if group is None else group for group in groups]

    @staticmethod
    def verify_rank_assignment_determinism(
        ctx: Optional[IntakeContext],
        seqs: Sequence[Any],
        ranks: Sequence[int],
        prompts: Sequence[Any],
        fixed: Sequence[Tuple[int, float]],
        *,
        rank_ctx: Optional[Any] = None,
        device: Any = None,
        traj_store: Optional[Any] = None,
        trajectory_tokens: Optional[Callable[..., torch.Tensor]] = None,
        dist_module: Any = None,
        max_items_per_rank: Any = None,
    ) -> None:
        """Single-point cross-rank determinism check for prefix rank packing."""
        if dist_module is None:
            import torch.distributed as dist_module
        dist = dist_module

        resolved_rank = rank_ctx.rank if rank_ctx is not None else ctx.rank
        resolved_world_size = rank_ctx.world_size if rank_ctx is not None else ctx.world_size
        resolved_device = device if device is not None else ctx.device
        resolved_traj = traj_store if traj_store is not None else (
            ctx.traj if ctx is not None else None
        )
        resolved_tokens = (
            trajectory_tokens if trajectory_tokens is not None else resolved_traj.tokens
        )

        mod = (1 << 61) - 1
        digest = 0
        for index, assigned in enumerate(ranks):
            digest = (digest * 1_000_003 + (index + 1) * 131 + assigned + 1) % mod
        hasher = hashlib.blake2b(digest_size=7)
        for seq, prompt in zip(seqs, prompts):
            tok = (
                prompt
                if isinstance(prompt, torch.Tensor)
                else resolved_tokens(seq, length=seq.prompt_length)
            )
            hasher.update(tok.numpy().tobytes())
            if identity := digest_bytes(seq):
                hasher.update(identity)
            hasher.update(int(seq.prompt_length).to_bytes(8, "little"))
        for fixed_rank, load in fixed:
            hasher.update(f"{fixed_rank}:{load:.9e};".encode())
        if max_items_per_rank is not None:
            hasher.update(f"caps:{list(max_items_per_rank)};".encode())
        inputs = int.from_bytes(hasher.digest(), "little")

        check = torch.tensor(
            [inputs, digest], dtype=torch.int64, device=resolved_device
        )
        gathered = [torch.zeros_like(check) for _ in range(resolved_world_size)]
        dist.all_gather(gathered, check)
        if len({int(item[1].item()) for item in gathered}) == 1:
            return

        same_inputs = len({int(item[0].item()) for item in gathered}) == 1
        if not same_inputs:
            per_prompt = torch.tensor(
                [
                    int.from_bytes(hashlib.blake2b(
                        (
                            prompt
                            if isinstance(prompt, torch.Tensor)
                            else resolved_tokens(seq, length=seq.prompt_length)
                        ).numpy().tobytes(),
                        digest_size=7,
                    ).digest(), "little")
                    for seq, prompt in zip(seqs, prompts)
                ] + [getattr(seq, "_buffer_slot", -1) for seq in seqs],
                dtype=torch.int64,
                device=resolved_device,
            )
            views = [torch.zeros_like(per_prompt) for _ in range(resolved_world_size)]
            dist.all_gather(views, per_prompt)
            n = len(seqs)
            for index in range(n):
                hashes = {int(view[index].item()) for view in views}
                if len(hashes) > 1:
                    logging.error(
                        "[PREFIX_POOL] rank %d: first diverging prompt #%d uuid=%s "
                        "prompt_length=%d slots_by_rank=%s differing_ranks_by_hash=%d",
                        resolved_rank, index, seqs[index].uuid, seqs[index].prompt_length,
                        [int(view[n + index].item()) for view in views], len(hashes),
                    )
                    break
        raise RuntimeError(
            "packing_v2 prefix rank assignment diverged across ranks "
            f"({'identical inputs: packer non-determinism' if same_inputs else 'inputs differ across ranks'}): "
            f"rank {resolved_rank} digest {digest} inputs {inputs} "
            f"prompts {len(prompts)} tokens {sum(map(len, prompts))} fixed {len(fixed)}"
        )

    @staticmethod
    def assign_ranks_for_prefix_sharing(
        ctx: Optional[IntakeContext],
        uuids: List[str],
        *,
        current_wave: bool,
        query_book: Any,
        packing_mode_enabled: Callable[[List[Any]], bool],
        get_cost_profile: Callable[[List[Any]], Any],
        page_tokens: Optional[int] = None,
        chunk_tokens: int,
        rank_ctx: Optional[Any] = None,
        device: Any = None,
        pool: Optional[Any] = None,
        seq_table: Optional[Any] = None,
        traj_store: Optional[Any] = None,
        prefix_reuse: Optional[Any] = None,
        trajectory_tokens: Optional[Callable[..., torch.Tensor]] = None,
        release_slot: Optional[Callable] = None,
        dist_module: Any = None,
        max_items_per_rank: Any = None,
    ) -> None:
        """Keep prompts sharing a prefix on one DP rank."""
        if (
            current_wave
            and rank_ctx is not None
            and rank_ctx.decode_group_size > 1
            and not getattr(rank_ctx, "cross_group_prefill", False)
        ):
            raise RuntimeError(
                "Pure-DP wave rank reassignment (current_wave=True) is invalid "
                "under replicated TP-G ownership (decode_group_size > 1)"
            )

        from batchgen.prefix_reuse.wave_plan import assign_ranks_for_sharing

        if release_slot is None:
            from batchgen.worker.state.query_slots import (
                release_query_book_slot as release_slot,
            )

        resolved_pool = pool if pool is not None else ctx.pool
        resolved_rank = rank_ctx.rank if rank_ctx is not None else ctx.rank
        resolved_world_size = rank_ctx.world_size if rank_ctx is not None else ctx.world_size
        resolved_device = device if device is not None else (
            ctx.device if ctx is not None else None
        )
        resolved_table = seq_table if seq_table is not None else ctx.seq_table
        resolved_traj = traj_store if traj_store is not None else (
            ctx.traj if ctx is not None else None
        )
        resolved_prefix = prefix_reuse if prefix_reuse is not None else (
            ctx.prefix if ctx is not None else None
        )
        resolved_page_tokens = (
            int(page_tokens)
            if page_tokens is not None
            else int(resolved_prefix.prefix_cache_runtime_config.group_specs[0].raw_page_tokens)
        )
        resolved_tokens = (
            trajectory_tokens if trajectory_tokens is not None else resolved_traj.tokens
        )
        cached_prompts = (
            None
            if resolved_traj is None
            else getattr(resolved_traj, "_admitted_prompt_tokens_cache", None)
        )

        def prompt_tokens(seq) -> torch.Tensor:
            if cached_prompts is not None:
                tok = cached_prompts.get(seq.uuid)
                if tok is not None and int(tok.numel()) == int(seq.prompt_length):
                    return tok
            return resolved_tokens(seq, length=seq.prompt_length)

        pending = set(uuids)
        seqs = [
            seq for seq in (resolved_pool.get_sequence(u) for u in uuids)
            if seq is not None
        ]

        packing = None
        if packing_mode_enabled(seqs):
            from batchgen.prefix_reuse.rank_packing import (
                pack_wave_ranks,
                prompt_score_from_length,
            )

            profile = get_cost_profile(seqs)

            def pinned_load(seq) -> float:
                return prompt_score_from_length(
                    int(seq.prompt_length),
                    block_tokens=resolved_page_tokens,
                    chunk_tokens=chunk_tokens,
                    profile=profile,
                )

            owes_prefill = (
                SequenceStatus.QUEUEING,
                SequenceStatus.IN_PREFILL,
                SequenceStatus.EVICTED,
            )
            fixed: List[Tuple[int, float]] = []
            if not current_wave:
                for seq in resolved_pool:
                    if (
                        seq.uuid in pending
                        or seq.assigned_rank is None
                        or seq.status not in owes_prefill
                    ):
                        continue
                    fixed.append((seq.assigned_rank, pinned_load(seq)))
            queued: List[Any] = []
            for seq in seqs:
                reentry = (
                    seq.status == SequenceStatus.EVICTED
                    or getattr(seq, "evicted_token_ids", None) is not None
                )
                if reentry:
                    if seq.assigned_rank is None:
                        raise RuntimeError(
                            f"re-entering sequence {seq.uuid} has no Host-KV owner rank"
                        )
                    fixed.append((seq.assigned_rank, pinned_load(seq)))
                else:
                    queued.append(seq)
            seqs = queued
            prompts = [planning_tokens(seq, prompt_tokens(seq)) for seq in seqs]
            packing = pack_wave_ranks(
                prompts,
                world_size=resolved_world_size,
                block_tokens=resolved_page_tokens,
                chunk_tokens=chunk_tokens,
                profile=profile,
                fixed=fixed,
                max_items_per_rank=max_items_per_rank,
            )
            ranks = packing.ranks
            IntakePolicy.verify_rank_assignment_determinism(
                ctx,
                seqs,
                ranks,
                prompts,
                fixed,
                rank_ctx=rank_ctx,
                device=resolved_device,
                traj_store=resolved_traj,
                trajectory_tokens=resolved_tokens,
                dist_module=dist_module,
                max_items_per_rank=max_items_per_rank,
            )
        else:
            if max_items_per_rank is not None:
                raise RuntimeError(
                    "per-rank item caps need --prefix-rank-assignment-mode packing_v2"
                )
            loads = [0] * resolved_world_size
            if not current_wave:
                owes_prefill = (
                    SequenceStatus.QUEUEING,
                    SequenceStatus.IN_PREFILL,
                    SequenceStatus.EVICTED,
                )
                for seq in resolved_pool:
                    if (
                        seq.uuid in pending
                        or seq.assigned_rank is None
                        or seq.status not in owes_prefill
                    ):
                        continue
                    loads[seq.assigned_rank] += int(getattr(seq, "prompt_length", 0) or 0)
            ranks = assign_ranks_for_sharing(
                [planning_tokens(seq, prompt_tokens(seq)) for seq in seqs],
                world_size=resolved_world_size,
                block_tokens=resolved_page_tokens,
                initial_loads=loads,
            )

        single_owner = int(getattr(rank_ctx, "decode_group_size", 1)) <= 1
        for seq, assigned in zip(seqs, ranks):
            if (
                current_wave
                and single_owner
                and seq.assigned_rank == resolved_rank
                and assigned != resolved_rank
            ):
                local_idx = release_slot(
                    seq.uuid,
                    query_book=query_book,
                    table=resolved_table,
                )
                if local_idx is None:
                    raise RuntimeError(
                        f"Rank {resolved_rank}: missing local slot for reassigned {seq.uuid}"
                    )
            resolved_pool.assign_rank(seq.uuid, assigned)

        if resolved_rank == 0:
            counts = [0] * resolved_world_size
            for assigned in ranks:
                counts[assigned] += 1
            if packing is not None:
                logging.info(
                    "[PREFIX_POOL] packing_v2 rank assignment: %d sequences, per-rank %s, "
                    "predicted seconds %s, round %d",
                    len(seqs), counts,
                    [round(value, 4) for value in packing.predicted],
                    packing.round_used,
                )
            else:
                logging.info(
                    "[PREFIX_POOL] %s rank assignment: %d sequences, per-rank %s",
                    "wave" if current_wave else "sharing-aware", len(seqs), counts,
                )


def assign_admitted_sequences_to_ranks(
    uuids,
    pool,
    rank=None,
    world_size=None,
    *,
    rank_ctx=None,
):
    """Balance pending sequences by squared prompt length or row count."""
    resolved_rank = rank if rank is not None else rank_ctx.rank
    resolved_world_size = world_size if world_size is not None else rank_ctx.world_size
    use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"

    if use_l2:
        # Per-rank load = sum of (prompt_length ** 2) over already-assigned seqs
        # that still owe prefill.
        owes_prefill = (
            SequenceStatus.QUEUEING,
            SequenceStatus.IN_PREFILL,
            SequenceStatus.EVICTED,
        )
        rank_load = [0.0] * resolved_world_size
        for seq in pool:
            if (
                seq.uuid in uuids
                or seq.assigned_rank is None
                or seq.status not in owes_prefill
            ):
                continue
            L = getattr(seq, "prompt_length", 0) or 0
            rank_load[seq.assigned_rank] += float(L) * float(L)

        # Resolve uuids -> seqs and sort by length DESC (FFD).
        pending = []
        for uuid in uuids:
            seq = pool.get_sequence(uuid)
            if seq is None:
                continue
            L = getattr(seq, "prompt_length", 0) or 0
            pending.append((L, uuid))
        pending.sort(key=lambda t: -t[0])

        for L, uuid in pending:
            min_rank = min(range(resolved_world_size), key=lambda r: rank_load[r])
            pool.assign_rank(uuid, min_rank)
            rank_load[min_rank] += float(L) * float(L)

        if resolved_rank == 0 and rank_load:
            lo, hi = min(rank_load), max(rank_load)
            ratio = (hi / lo) if lo > 0 else float("inf")
            logging.info(
                f"[L2_BALANCE] per-rank sum(L^2): min={lo:.3e} max={hi:.3e} "
                f"ratio={ratio:.2f} ranks={[f'{x:.2e}' for x in rank_load]}"
            )
        return

    # Legacy: round-robin / least-count
    rank_counts = [0] * resolved_world_size
    for seq in pool:
        if seq.uuid not in uuids and seq.assigned_rank is not None:
            rank_counts[seq.assigned_rank] += 1

    for uuid in uuids:
        seq = pool.get_sequence(uuid)
        if seq is None:
            continue
        min_rank = rank_counts.index(min(rank_counts))
        pool.assign_rank(uuid, min_rank)
        rank_counts[min_rank] += 1
