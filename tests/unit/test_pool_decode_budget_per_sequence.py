"""A pool-mode sequence is bounded by its own decode budget, never the first batch's.

The server sends the pool ``init`` message once, carrying the first batch's
max output length, so that value describes only that batch. Host-KV sizing must
depend on the admitted sequence alone: a sequence admitted after a small first
batch reserves and grows exactly as it would on a worker whose pool had never
seen that batch, and a short sequence admitted after a large first batch
reserves no more than its own budget.

The sizing seam is now ``KVCapacityEngine`` (``_get_effective_chunk_size`` +
``_prefill_host_reservation_plan``) reading a frozen ``DecodePhaseContext``,
and admission is ``IntakePolicy.admit_sequences_from_message``; both are
exercised directly. The worker-wide first-batch budget cannot leak into sizing
structurally — the context carries no decode-budget field at all — and that
absence is pinned below alongside the behavioural schedule comparison.
"""

import math

import numpy as np
import pytest
import torch

import batchgen.sequence as _sequence_module
from batchgen.continuous_batching import AdaptiveChunkSizer
from batchgen.sequence import SequenceBatch, SequenceEntry
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    PrefillPhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.admission.intake import IntakePolicy
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from tests.worker.worker_fakes import make_rank_context

HOST_KV_CHUNK = 8192
PAGE = SequenceEntry.PAGE_SIZE
DECISION_INTERVAL = _sequence_module.DECISION_FREQUENCY_PAGES * PAGE


class _Sizing:
    """One rank's host-KV sizing seam: a real engine over a frozen context.

    A worker's first-batch ``Init`` budget is not an input here — the frozen
    context has no such field — so the only sizing inputs are the configured
    chunk (fixed or adaptive) and each sequence's own ``kv_token_budget``.
    """

    def __init__(self, adaptive: bool):
        self.rank_ctx = make_rank_context(rank=0, world_size=1, local_world_size=1)
        self.pool = SequenceBatch()
        self.engine = KVCapacityEngine()
        chunk_sizer = (
            AdaptiveChunkSizer(
                initial_chunk=HOST_KV_CHUNK,
                min_chunk=1024,
                max_chunk=65536,
                ema_alpha=1.0,
                multiplier=1.0,
            )
            if adaptive
            else None
        )
        self.ctx = DecodePhaseContext(
            facts=RankFacts(
                rank=0,
                world_size=1,
                local_rank=0,
                local_world_size=1,
                rank_ctx=self.rank_ctx,
                attn_tp_size=1,
                device=torch.device("cpu"),
                page_size=PAGE,
                decision_interval=DECISION_INTERVAL,
                enable_prefix_cache=False,
                enable_host_kv_eviction=False,
                host_kv_chunk_size=HOST_KV_CHUNK,
            ),
            sched=SchedulingState(pool=self.pool, seq_table=None, trajectories=None),
            gpu_kv=None,
            host_view=None,
            core_engine=None,
            gpu_resident=None,
            prefix_coordinator=None,
            prefix_runtime=None,
            chunk_sizer=chunk_sizer,
            parallel_manager=None,
        )
        if adaptive:
            # Completed long sequences drive the EMA chunk past any small
            # first-batch budget the deployment may have initialised with.
            for _ in range(10):
                chunk_sizer.report_completion(20000)


def _add_sequence(sizing: _Sizing, prompt: int, max_tokens: int) -> SequenceEntry:
    seq = SequenceEntry(
        uuid=f"r{len(sizing.pool)}",
        global_idx=len(sizing.pool),
        prompt_length=prompt,
        max_decode_length=max_tokens,
    )
    seq.kv_token_budget = prompt + max_tokens
    seq.assigned_rank = 0
    sizing.pool.add_sequence(seq)
    return seq


def _host_kv_schedule(sizing: _Sizing, prompt: int, max_tokens: int):
    """Initial Host-KV reservation, then every growth step to the budget."""
    seq = _add_sequence(sizing, prompt, max_tokens)
    reservations, owner_requests = sizing.engine._prefill_host_reservation_plan(
        sizing.ctx, [seq.uuid], _owns_host_kv=sizing.rank_ctx.owns_host_kv
    )
    pages, tokens = reservations[seq.uuid]
    assert owner_requests == [(seq.uuid, tokens)]
    seq.host_token_capacity = tokens
    chunk = sizing.engine._get_effective_chunk_size(sizing.ctx)
    growth = []
    while (step := seq.get_host_growth_pages(chunk)) > 0:
        growth.append(step)
        seq.host_token_capacity += step * PAGE
    return tokens, growth, seq.host_token_capacity, seq.kv_token_budget


def test_the_sizing_context_carries_no_batch_decode_budget():
    """The worker-wide first-batch budget cannot reach the sizing seam.

    Pre-engine, ``Init(max_decoding_length=...)`` sat on the worker and had to
    be audited out of every sizing read. The frozen contexts the engine reads
    have no such field, so the old per-method audit is now one structural pin.
    """
    import dataclasses

    for context_type in (RankFacts, SchedulingState, DecodePhaseContext,
                         PrefillPhaseContext):
        names = {field.name for field in dataclasses.fields(context_type)}
        assert not any("max_decod" in name or "decoding_length" in name
                       for name in names), (context_type, names)


@pytest.mark.parametrize("adaptive", [False, True])
def test_long_request_after_short_first_batch_reserves_like_its_own_budget(adaptive):
    prompt, long_budget = 1000, 32768
    # A completed small-budget first batch sits in the pool…
    seen_first_batch = _Sizing(adaptive)
    _host_kv_schedule(seen_first_batch, prompt, 128)
    after_short = _host_kv_schedule(seen_first_batch, prompt, long_budget)
    # …and must not change the later sequence's schedule at all.
    own_budget = _host_kv_schedule(_Sizing(adaptive), prompt, long_budget)
    assert after_short == own_budget
    initial, growth, final_capacity, budget = after_short
    chunk = 20032 if adaptive else HOST_KV_CHUNK
    # The configured chunk sizes the reservation, not the first batch's 128.
    assert initial == math.ceil((prompt + chunk) / PAGE) * PAGE
    assert growth[0] == math.ceil(min(chunk, budget - initial) / PAGE)
    assert final_capacity == math.ceil(budget / PAGE) * PAGE


@pytest.mark.parametrize("adaptive", [False, True])
def test_short_request_after_long_first_batch_reserves_only_its_budget(adaptive):
    prompt, short_budget = 1000, 16
    seen_first_batch = _Sizing(adaptive)
    _host_kv_schedule(seen_first_batch, prompt, 32768)
    after_long = _host_kv_schedule(seen_first_batch, prompt, short_budget)
    own_budget = _host_kv_schedule(_Sizing(adaptive), prompt, short_budget)
    assert after_long == own_budget
    initial, growth, _, budget = after_long
    assert initial == math.ceil(budget / PAGE) * PAGE
    assert growth == []


# --------------------------------------------------------------------------- #
#  Admission: each entry carries its own decode budget
# --------------------------------------------------------------------------- #


def _ids(length):
    return np.zeros(length, dtype=np.int32)


def _admit(pool, entries):
    """Admit through the real intake policy with the worker's binding hook."""

    def bind_prompts(uuids, prompt_ids):
        for uuid, ids in zip(uuids, prompt_ids):
            seq = pool.get_sequence(uuid)
            seq.prompt_length = len(ids)
            seq.original_prompt_length = seq.prompt_length
            seq.kv_token_budget = seq.prompt_length + seq.max_decode_length
            seq.assigned_rank = 0

    return IntakePolicy.admit_sequences_from_message(
        None,
        {"entries": entries},
        rank_ctx=make_rank_context(rank=0, world_size=1, local_world_size=1),
        pool=pool,
        decode_state=DecodeRuntimeState(),
        bind_prompts=bind_prompts,
        update_max_input_length=lambda _max_prompt: None,
        build_local_query_book=lambda _uuids: None,
    )


def test_admission_uses_each_entry_budget():
    pool = SequenceBatch()
    _admit(pool, [
        {"request_id": "long", "input_ids": _ids(40), "max_tokens": 32768, "batch_id": "b"},
        {"request_id": "short", "input_ids": _ids(40), "max_tokens": 16, "batch_id": "b"},
    ])
    long_seq = pool.get_sequence("long")
    short_seq = pool.get_sequence("short")
    assert (long_seq.max_decode_length, long_seq.kv_token_budget) == (32768, 40 + 32768)
    assert (short_seq.max_decode_length, short_seq.kv_token_budget) == (16, 40 + 16)


def test_admission_without_a_budget_fails_before_admitting_anything():
    pool = SequenceBatch()
    with pytest.raises(ValueError, match="no max_tokens"):
        _admit(pool, [
            {"request_id": "ok", "input_ids": _ids(1), "max_tokens": 8, "batch_id": "b"},
            {"request_id": "bare", "input_ids": _ids(1), "batch_id": "b"},
        ])
    assert len(pool) == 0
