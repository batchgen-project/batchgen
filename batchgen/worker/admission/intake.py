"""Intake and prefix-sharing placement policy behind the admission seam.

This module owns the four worker intake and sharing-placement operations under
``IntakePolicy``:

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
        "batchgen.query_book",
        "batchgen.sequence",
    ),
    "reads": (
        "ctx.device",
        "ctx.model_context_length",
        "ctx.pool",
        "ctx.pool.add_sequence",
        "ctx.pool.assign_rank",
        "ctx.pool.get_sequence",
        "ctx.pool.get_sequence().assigned_rank",
        "ctx.pool.get_sequence().global_idx",
        "ctx.pool.get_sequence().parent_session_id",
        "ctx.pool.get_sequence().prompt_length",
        "ctx.pool.get_sequence().session_id",
        "ctx.pool.get_sequence().traj_id",
        "ctx.pool.get_sequence().uuid",
        "ctx.pool.remove_sequence",
        "ctx.pool[].assigned_rank",
        "ctx.pool[].decode_dp_group",
        "ctx.pool[].evicted_from_dp_group",
        "ctx.pool[].global_idx",
        "ctx.pool[].parent_session_id",
        "ctx.pool[].prompt_length",
        "ctx.pool[].session_id",
        "ctx.pool[].status",
        "ctx.pool[].traj_id",
        "ctx.pool[].uuid",
        "ctx.prefix",
        "ctx.rank",
        "ctx.seq_table",
        "ctx.traj",
        "ctx.traj.trajectory_book",
        "ctx.traj.trajectory_book._records",
        "ctx.traj.trajectory_book.bind_batch",
        "ctx.traj.trajectory_book.release",
        "ctx.traj.trajectory_book.write_prompt",
        "ctx.world_size",
        "dist_module.all_gather",
        "entry.get",
        "msg.get",
        "pool.assign_rank",
        "pool.get_sequence",
        "pool.get_sequence().assigned_rank",
        "pool.get_sequence().uuid",
        "pool[].assigned_rank",
        "pool[].uuid",
        "prompt_ids[].numel",
        "response_queue.put",
        "seq.prompt_length",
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

from dataclasses import dataclass
import hashlib
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from batchgen.sequence import SequenceEntry, SequenceStatus


def admitted_prompt_ids(entry: dict) -> torch.Tensor:
    """Return one admission entry's prompt token ids as a shared CPU int32 tensor."""
    token_ids = entry.get("input_ids")
    if not (
        isinstance(token_ids, np.ndarray)
        and token_ids.ndim == 1
        and token_ids.dtype == np.int32
    ):
        raise TypeError(
            f"admission entry {entry.get('request_id')!r}: input_ids must be a "
            f"1-D int32 numpy array, got {type(token_ids).__name__}"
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
        ctx: IntakeContext,
        msg: dict,
        *,
        bind_prompts: Callable[[List[str], List[torch.Tensor]], None],
        update_group_uuids: Callable[[List[str]], None],
        update_max_input_length: Callable[[int], None],
        build_local_query_book: Callable[[List[str]], None],
    ) -> Optional[AdmittedBatchOutcome]:
        """Admit new sequences from an admission message into ``ctx.pool``."""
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
        ctx.prefix.rearm_drain_metric()

        pool = ctx.pool
        rank = ctx.rank
        existing_max_idx = max(
            (seq.global_idx for seq in pool), default=-1
        )
        start_idx = existing_max_idx + 1

        admitted_at = time.time()
        new_uuids: List[str] = []
        prompt_ids: List[torch.Tensor] = []
        for i, entry in enumerate(entries):
            global_idx = start_idx + i
            max_dec = int(entry["max_tokens"])
            prompt_ids.append(admitted_prompt_ids(entry))
            new_seq = SequenceEntry(
                uuid=entry["request_id"],
                global_idx=global_idx,
                prompt_length=0,
                max_decode_length=max_dec,
            )
            new_seq.batch_id = entry.get("batch_id")
            new_seq.priority = entry.get("priority", 0)
            new_seq.sampling_params = entry.get("sampling_params")
            new_seq.ignore_eos = bool(entry.get("ignore_eos", False))
            new_seq.traj_id = entry.get("traj_id")
            new_seq.session_id = entry.get("session_id")
            new_seq.parent_session_id = entry.get("parent_session_id")
            new_seq.admitted_at = admitted_at
            pool.add_sequence(new_seq)
            new_uuids.append(new_seq.uuid)
        update_group_uuids(new_uuids)

        bind_prompts(new_uuids, prompt_ids)

        max_prompt = 0
        for u in new_uuids:
            seq = pool.get_sequence(u)
            if seq is not None and seq.prompt_length > max_prompt:
                max_prompt = seq.prompt_length
        update_max_input_length(max_prompt)
        build_local_query_book(new_uuids)

        for uuid in new_uuids:
            seq = pool.get_sequence(uuid)
            if seq is not None and seq.session_id is not None and seq.assigned_rank == rank:
                logging.info(
                    "[SESSION] admit request=%s traj=%s session=%s parent=%s "
                    "prompt_tokens=%d rank=%d",
                    seq.uuid, seq.traj_id, seq.session_id, seq.parent_session_id,
                    seq.prompt_length, rank,
                )

        if rank == 0:
            logging.info(
                f"[ADMIT] Admitted {len(entries)} sequences "
                f"(global_idx {start_idx}-{start_idx + len(entries) - 1}), "
                f"global_batch now has {len(pool)} sequences"
            )
        return AdmittedBatchOutcome(
            new_uuids=tuple(new_uuids),
            max_prompt_length=max_prompt,
            start_idx=start_idx,
        )

    @staticmethod
    def bind_admitted_prompts(
        ctx: IntakeContext,
        uuids: List[str],
        prompt_ids: List[torch.Tensor],
        *,
        response_queue: Any,
        publish_capacity: Callable[[], None],
        prefill_prefix_pool_enabled: Callable[[], bool],
        stamp_prefix_prefill_order: Callable[[List[str]], None],
        assign_ranks: Optional[Callable[[List[str]], None]],
        assign_decode_dp_groups: Optional[Callable[[List[str]], None]],
    ) -> List[str]:
        """Bind newly admitted prompts into trajectory reservations (rank-local)."""
        pool = ctx.pool
        rank = ctx.rank
        model_context_length = ctx.model_context_length
        traj = ctx.traj

        sequences = [pool.get_sequence(u) for u in uuids]
        lengths = [int(token_ids.numel()) for token_ids in prompt_ids]
        plan = IntakePolicy.plan_prompt_bindings(lengths, model_context_length)

        for idx in plan.rejected_indices:
            seq = sequences[idx]
            length = lengths[idx]
            if rank == 0:
                logging.warning(
                    f"[ADMIT] Rejecting {seq.uuid}: prompt length {length} >= "
                    f"model context {model_context_length}"
                )
            if response_queue is not None and rank == 0:
                response_queue.put({
                    "type": "completion",
                    "request_id": seq.uuid,
                    "batch_id": getattr(seq, "batch_id", None),
                    "error": {
                        "code": "context_length_exceeded",
                        "message": (
                            f"Prompt length {length} exceeds "
                            f"model context {model_context_length}"
                        ),
                    },
                    "text": "",
                })
            pool.remove_sequence(seq.uuid)

        valid_uuids: List[str] = []
        valid_pairs: List[Tuple[Any, torch.Tensor]] = []
        for idx in plan.valid_indices:
            seq = sequences[idx]
            seq.bind_admission_prompt_length(lengths[idx])
            valid_uuids.append(seq.uuid)
            valid_pairs.append((seq, prompt_ids[idx]))

        book = traj.trajectory_book
        if book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        sequence_ids = [seq.uuid for seq, _ in valid_pairs]
        reserved_tokens = [model_context_length] * len(valid_pairs)
        reserved_slots = book.bind_batch(sequence_ids, reserved_tokens)
        try:
            for (seq, token_ids), slot in zip(valid_pairs, reserved_slots):
                actual_prompt_len = int(token_ids.numel())
                book.write_prompt(slot, token_ids)
                seq.assign_buffer_slot(slot)
                seq.bind_admitted_prompt(actual_prompt_len, clear_dense_views=True)
                seq.clamp_decode_to_context(actual_prompt_len, model_context_length)
        except Exception:
            for slot in reserved_slots:
                if slot in book._records:
                    book.release(slot)
            raise
        publish_capacity()

        if prefill_prefix_pool_enabled():
            stamp_prefix_prefill_order(valid_uuids)
        if assign_ranks is not None:
            assign_ranks(valid_uuids)
        if assign_decode_dp_groups is not None:
            assign_decode_dp_groups(valid_uuids)
        return valid_uuids

    @staticmethod
    def pack_decode_dp_groups_for_sharing(
        ctx: IntakeContext,
        seqs: Sequence[Any],
        num_dp: int,
        residency: Optional[Dict[str, Tuple[int, float]]] = None,
        *,
        profile: Any,
        page_tokens: int,
        chunk_tokens: int,
        trajectory_tokens: Callable[..., torch.Tensor],
    ) -> List[int]:
        """Place ungrouped sequences on serve groups by predicted prefill seconds."""
        from batchgen.prefix_reuse.rank_packing import (
            pack_groups_for_sharing,
            prompt_score_from_length,
        )

        def pinned_load(seq) -> float:
            return prompt_score_from_length(
                int(seq.prompt_length),
                block_tokens=page_tokens,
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
        for seq in ctx.pool:
            if seq.decode_dp_group is None or seq.status not in owes_prefill:
                continue
            fixed.append((int(seq.decode_dp_group), pinned_load(seq)))

        prompts = [
            trajectory_tokens(seq, length=seq.prompt_length).tolist()
            for seq in queued
        ]
        packed = iter(pack_groups_for_sharing(
            prompts,
            num_groups=num_dp,
            block_tokens=page_tokens,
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
        ctx: IntakeContext,
        seqs: Sequence[Any],
        ranks: Sequence[int],
        prompts: Sequence[List[int]],
        fixed: Sequence[Tuple[int, float]],
        *,
        trajectory_tokens: Callable[..., torch.Tensor],
        dist_module: Any = None,
    ) -> None:
        """Single-point cross-rank determinism check for prefix rank packing."""
        if dist_module is None:
            import torch.distributed as dist_module
        dist = dist_module

        mod = (1 << 61) - 1
        digest = 0
        for index, assigned in enumerate(ranks):
            digest = (digest * 1_000_003 + (index + 1) * 131 + assigned + 1) % mod
        hasher = hashlib.blake2b(digest_size=7)
        for seq in seqs:
            hasher.update(
                trajectory_tokens(seq, length=seq.prompt_length).numpy().tobytes()
            )
            hasher.update(int(seq.prompt_length).to_bytes(8, "little"))
        for fixed_rank, load in fixed:
            hasher.update(f"{fixed_rank}:{load:.9e};".encode())
        inputs = int.from_bytes(hasher.digest(), "little")

        check = torch.tensor(
            [inputs, digest], dtype=torch.int64, device=ctx.device
        )
        gathered = [torch.zeros_like(check) for _ in range(ctx.world_size)]
        dist.all_gather(gathered, check)
        if len({int(item[1].item()) for item in gathered}) == 1:
            return

        same_inputs = len({int(item[0].item()) for item in gathered}) == 1
        if not same_inputs:
            per_prompt = torch.tensor(
                [
                    int.from_bytes(hashlib.blake2b(
                        trajectory_tokens(seq, length=seq.prompt_length).numpy().tobytes(),
                        digest_size=7,
                    ).digest(), "little")
                    for seq in seqs
                ] + [getattr(seq, "_buffer_slot", -1) for seq in seqs],
                dtype=torch.int64,
                device=ctx.device,
            )
            views = [torch.zeros_like(per_prompt) for _ in range(ctx.world_size)]
            dist.all_gather(views, per_prompt)
            n = len(seqs)
            for index in range(n):
                hashes = {int(view[index].item()) for view in views}
                if len(hashes) > 1:
                    logging.error(
                        "[PREFIX_POOL] rank %d: first diverging prompt #%d uuid=%s "
                        "prompt_length=%d slots_by_rank=%s differing_ranks_by_hash=%d",
                        ctx.rank, index, seqs[index].uuid, seqs[index].prompt_length,
                        [int(view[n + index].item()) for view in views], len(hashes),
                    )
                    break
        raise RuntimeError(
            "packing_v2 prefix rank assignment diverged across ranks "
            f"({'identical inputs: packer non-determinism' if same_inputs else 'inputs differ across ranks'}): "
            f"rank {ctx.rank} digest {digest} inputs {inputs} "
            f"prompts {len(prompts)} tokens {sum(map(len, prompts))} fixed {len(fixed)}"
        )

    @staticmethod
    def assign_ranks_for_prefix_sharing(
        ctx: IntakeContext,
        uuids: List[str],
        *,
        current_wave: bool,
        query_book: Any,
        packing_mode_enabled: Callable[[List[Any]], bool],
        get_cost_profile: Callable[[List[Any]], Any],
        page_tokens: int,
        chunk_tokens: int,
        trajectory_tokens: Callable[..., torch.Tensor],
        release_slot: Optional[Callable] = None,
        dist_module: Any = None,
    ) -> None:
        """Keep prompts sharing a prefix on one DP rank."""
        from batchgen.prefix_reuse.wave_plan import assign_ranks_for_sharing

        if release_slot is None:
            from batchgen.query_book import release_query_book_slot as release_slot

        pool = ctx.pool
        rank = ctx.rank
        world_size = ctx.world_size
        pending = set(uuids)
        seqs = [
            seq for seq in (pool.get_sequence(u) for u in uuids)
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
                    block_tokens=page_tokens,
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
                for seq in pool:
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
            prompts = [
                trajectory_tokens(seq, length=seq.prompt_length).tolist()
                for seq in seqs
            ]
            packing = pack_wave_ranks(
                prompts,
                world_size=world_size,
                block_tokens=page_tokens,
                chunk_tokens=chunk_tokens,
                profile=profile,
                fixed=fixed,
            )
            ranks = packing.ranks
            IntakePolicy.verify_rank_assignment_determinism(
                ctx,
                seqs,
                ranks,
                prompts,
                fixed,
                trajectory_tokens=trajectory_tokens,
                dist_module=dist_module,
            )
        else:
            loads = [0] * world_size
            if not current_wave:
                for seq in pool:
                    if seq.uuid in pending or seq.assigned_rank is None:
                        continue
                    loads[seq.assigned_rank] += int(getattr(seq, "prompt_length", 0) or 0)
            ranks = assign_ranks_for_sharing(
                [trajectory_tokens(seq, length=seq.prompt_length).tolist() for seq in seqs],
                world_size=world_size,
                block_tokens=page_tokens,
                initial_loads=loads,
            )

        for seq, assigned in zip(seqs, ranks):
            if current_wave and seq.assigned_rank == rank and assigned != rank:
                local_idx = release_slot(
                    seq.uuid,
                    query_book=query_book,
                    table=ctx.seq_table,
                )
                if local_idx is None:
                    raise RuntimeError(
                        f"Rank {rank}: missing local slot for reassigned {seq.uuid}"
                    )
            pool.assign_rank(seq.uuid, assigned)

        if rank == 0:
            counts = [0] * world_size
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


def assign_admitted_sequences_to_ranks(uuids, pool, rank, world_size, *, prefix_enabled, assign_for_sharing):
    """Assign pending sequences by prefix sharing, squared prompt length or row count."""
    if prefix_enabled():
        assign_for_sharing(uuids)
        return
    use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"

    if use_l2:
        # Per-rank load = sum of (prompt_length ** 2) over already-assigned seqs.
        rank_load = [0.0] * world_size
        for seq in pool:
            if seq.uuid in uuids or seq.assigned_rank is None:
                continue
            L = getattr(seq, "prompt_length", 0) or 0
            rank_load[seq.assigned_rank] += float(L) * float(L)

        # Resolve uuids → seqs and sort by length DESC (FFD).
        pending = []
        for uuid in uuids:
            seq = pool.get_sequence(uuid)
            if seq is None:
                continue
            L = getattr(seq, "prompt_length", 0) or 0
            pending.append((L, uuid))
        pending.sort(key=lambda t: -t[0])

        for L, uuid in pending:
            min_rank = min(range(world_size), key=lambda r: rank_load[r])
            pool.assign_rank(uuid, min_rank)
            rank_load[min_rank] += float(L) * float(L)

        if rank == 0 and rank_load:
            lo, hi = min(rank_load), max(rank_load)
            ratio = (hi / lo) if lo > 0 else float("inf")
            logging.info(
                f"[L2_BALANCE] per-rank sum(L^2): min={lo:.3e} max={hi:.3e} "
                f"ratio={ratio:.2f} ranks={[f'{x:.2e}' for x in rank_load]}"
            )
        return

    # Legacy: round-robin / least-count
    rank_counts = [0] * world_size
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
