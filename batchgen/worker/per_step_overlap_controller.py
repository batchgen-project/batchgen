"""CPU overlap planning and three-point row retirement for one decode round.

This module owns metadata, not tensors, page allocators or client IPC. The
caller consumes delivery records and executes a compaction plan on the device.
Membership actions run only after consensus and in STEP_CONTROL_ORDER; every
transition checks the ordered identities and epochs, including empty ranks.

Responsibility: Coordinate forward launches with asynchronous readback and offload.
Owns: Per-row progress and retirement decisions.
Depends on: Decode contracts, control transport and DMA channel.
Out of scope: Model forward and cache allocation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

from batchgen.contracts.decode_step import (
    STEP_CONTROL_ORDER,
    DecodeStepOutcome,
    DecodeStepPlan,
    StepActionFlags,
    StepControlCommit,
    StepControlVote,
    clamped_verify_write_width,
    required_new_logical_pages,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.step_control_transport import StepControlTransport

MODULE_CONTRACT = {
    "purpose": "Own CPU per-step bounds, epoch-safe readback, delivery and consensus-gated reclamation.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "PerStepOverlapController._rows",
        "PerStepOverlapController._retirements",
        "PerStepOverlapController._seen_epochs",
        "PerStepOverlapController._inflight",
        "PerStepOverlapController._offload_bindings",
        "PerStepOverlapController._last_launch",
        "PerStepOverlapController._last_harvest",
        "PerStepOverlapController._cycle",
        "PerStepOverlapController._finish_cycles",
        "PerStepOverlapController._pending",
        "PerStepOverlapController._resolution",
        "PerStepOverlapController._error_latched",
        "PerStepOverlapController._aborted",
        "PerStepOverlapController._last_submitted",
        "PerStepOverlapController._last_committed",
        "PerStepOverlapController._applying_stage",
        "PerStepOverlapController._batch_key",
        "PerStepOverlapController._row_epochs",
        "PerStepOverlapController._binding_checksum",
        "PerStepOverlapController._progress_checksum",
        "PerStepOverlapController._progress_weights",
        "PerStepOverlapController._active_count",
        "PerStepOverlapController._last_fwd_event",
        "PerStepOverlapController._last_offload_step",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.decode_step",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.step_control_transport",
    ),
}


def _integer(name: str, value: int, bits: int = 63) -> None:
    if type(value) is not int or not 0 <= value < 1 << bits:
        raise ValueError(f"{name} must fit a nonnegative signed int{bits + 1}")


@dataclass(frozen=True)
class RowTrackingState:
    seq_id: int
    row_epoch: int
    ctx_confirmed: int
    decoded_confirmed: int
    kv_token_budget: int
    host_token_capacity: int
    mapped_logical_pages_primary: int
    mapped_logical_pages_aux: int | None = None
    ctx_upper: int | None = None
    last_fwd_event: Any = None
    last_offload_step: int = -1

    def __post_init__(self):
        for name in (
            "seq_id",
            "ctx_confirmed",
            "decoded_confirmed",
            "kv_token_budget",
            "host_token_capacity",
        ):
            _integer(name, getattr(self, name))
        for name in ("row_epoch", "mapped_logical_pages_primary"):
            _integer(name, getattr(self, name), 31)
        if self.mapped_logical_pages_aux is not None:
            _integer(
                "mapped_logical_pages_aux", self.mapped_logical_pages_aux, 31
            )
        if self.ctx_upper is None:
            object.__setattr__(self, "ctx_upper", self.ctx_confirmed)
        _integer("ctx_upper", self.ctx_upper)
        if (
            self.ctx_confirmed > self.kv_token_budget
            or self.ctx_upper < self.ctx_confirmed
        ):
            raise ValueError("confirmed context must fit budget and ctx_upper")
        if (
            type(self.last_offload_step) is not int
            or self.last_offload_step < -1
        ):
            raise ValueError(
                "last_offload_step must be -1 or a nonnegative step"
            )


@dataclass(frozen=True)
class RowRetirementState:
    seq_id: int
    row_epoch: int
    finish_reason: str
    finished_step_id: int
    delivered: bool = False
    last_fwd_event: Any = None
    last_offload_step: int = -1
    reclaimed: bool = False


@dataclass(frozen=True)
class DeliveryReadyRecord:
    seq_id: int
    row_epoch: int
    finish_reason: str
    step_id: int


@dataclass(frozen=True)
class CompactionPlan:
    keep_indices: tuple[int, ...]
    new_batch_key: tuple[int, ...]
    new_row_epochs: tuple[int, ...]
    reclaimed_epochs: tuple[int, ...]


@dataclass(frozen=True)
class StepPlanOutput:
    plan: DecodeStepPlan
    active_mask: tuple[bool, ...]
    write_widths: tuple[int, ...]
    new_pages_primary: tuple[int, ...]
    new_pages_aux: tuple[int, ...] | None


@dataclass(frozen=True)
class CommitResolution:
    commit: StepControlCommit
    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    compaction: CompactionPlan | None


class StepControlAbortError(RuntimeError):
    """A consensus error forbids all membership actions and further launches."""


class PerStepOverlapController:
    def __init__(
        self,
        *,
        transport: StepControlTransport,
        rows: tuple[RowTrackingState, ...] = (),
        async_dma_channel: DecodeRoundAsyncChannel | None = None,
        page_size: int = 64,
    ):
        _integer("page_size", page_size, 31)
        if not page_size:
            raise ValueError(
                "page_size must be positive; supply the resolved model profile value"
            )
        self._validate_rows(rows)
        self.transport = transport
        self.async_dma_channel = (
            DecodeRoundAsyncChannel()
            if async_dma_channel is None
            else async_dma_channel
        )
        self.page_size = page_size
        self._rows = rows
        self._cache_binding()
        self._retirements = {}
        self._finish_cycles = {}
        self._seen_epochs = {r.row_epoch for r in rows}
        self._inflight = {}
        self._offload_bindings = {}
        self._last_launch = -1
        self._last_harvest = -1
        self._last_fwd_event = None
        self._last_offload_step = -1
        self._cycle = -1
        self._pending = None
        self._resolution = None
        self._last_submitted = -1
        self._last_committed = -1
        self._error_latched = False
        self._aborted = False
        self._applying_stage = None

    @staticmethod
    def _validate_rows(rows):
        if not isinstance(rows, tuple) or any(
            not isinstance(r, RowTrackingState) for r in rows
        ):
            raise ValueError(
                "rows must be an immutable tuple of RowTrackingState"
            )
        if len({r.seq_id for r in rows}) != len(rows) or len(
            {r.row_epoch for r in rows}
        ) != len(rows):
            raise ValueError(
                "sequence identities and row_epochs must each be unique"
            )
        if len({r.mapped_logical_pages_aux is None for r in rows}) > 1:
            raise ValueError("all rows must use the same pool configuration")

    @property
    def rows(self):
        return self._rows

    @property
    def batch_key(self):
        return self._batch_key

    @property
    def row_epochs(self):
        return self._row_epochs

    def _cache_binding(self):
        """Hash allocator/identity invariants only when binding changes.

        Confirmed progress is folded into the checksum incrementally at
        retirement. Launch/offload fences belong to the whole bound batch;
        they do not require replacing every immutable confirmed row.
        """
        keys = tuple(r.seq_id for r in self._rows)
        epochs = tuple(r.row_epoch for r in self._rows)
        if keys != getattr(self, "_batch_key", None):
            self._batch_key = keys
        if epochs != getattr(self, "_row_epochs", None):
            self._row_epochs = epochs
        retirements = getattr(self, "_retirements", {})
        self._active_count = sum((r.seq_id, r.row_epoch) not in retirements for r in self._rows)
        metadata = (self.page_size, tuple(
            (r.seq_id, r.row_epoch, r.ctx_confirmed, r.decoded_confirmed,
             r.ctx_upper, r.kv_token_budget, r.host_token_capacity,
             r.mapped_logical_pages_primary, r.mapped_logical_pages_aux,
             (r.seq_id, r.row_epoch) in retirements)
            for r in self._rows
        ))
        self._binding_checksum = int.from_bytes(
            hashlib.blake2b(repr(metadata).encode(), digest_size=8).digest(), "little"
        ) & ((1 << 63) - 1)
        self._progress_checksum = 0
        # Independent position-sensitive coefficients, computed only at bind.
        # Dynamic checksums then require integer additions/multiplications,
        # with no serialization, row scans or cryptographic work in a vote.
        self._progress_weights = tuple(
            int.from_bytes(hashlib.blake2b(
                str(i).encode(), digest_size=8
            ).digest(), "little") | 1
            for i in range(2 * len(self._rows))
        )

    @property
    def retirements(self):
        return tuple(self._retirements.values())

    @property
    def last_submitted_step_id(self):
        return self._last_submitted

    @property
    def last_committed_step_id(self):
        return self._last_committed

    @property
    def aborted(self):
        return self._aborted

    def _guard(self, batch_key, row_epochs):
        if self._aborted:
            raise StepControlAbortError(
                "controller aborted; round teardown required"
            )
        if (batch_key, row_epochs) != (self.batch_key, self.row_epochs):
            raise ValueError(
                "batch_key/row_epochs mismatch; explicit rebind required"
            )

    def rebind(self, rows, *, batch_key, row_epochs):
        """Explicit boundary or ordered membership-action rebind.

        No old readback/offload may survive a rebind. Retained identities preserve
        their metadata; new epochs must never have been seen in this round.
        Removal of live rows belongs to the caller's ordered eviction action.
        """
        self._guard(batch_key, row_epochs)
        self._validate_rows(rows)
        if (
            self._inflight
            or self._offload_bindings
            or self.async_dma_channel.has_pending_offload_slots()
        ):
            raise RuntimeError(
                "cannot rebind while readback/offload is in-flight"
            )
        if self._pending is not None and self._applying_stage not in (
            "host_growth_and_eviction",
            "gpu_eviction_and_extension",
            "load_integration",
        ):
            raise RuntimeError(
                "cannot rebind during an unresolved control vote"
            )
        old = {(r.seq_id, r.row_epoch): r for r in self._rows}
        for row in rows:
            key = (row.seq_id, row.row_epoch)
            if key not in old and row.row_epoch in self._seen_epochs:
                raise ValueError("row_epoch reuse is forbidden")
            if key in old and row is not old[key]:
                raise ValueError("rebind must preserve retained row metadata")
        retained = {(r.seq_id, r.row_epoch) for r in rows}
        for key, row in old.items():
            if key in retained:
                continue
            retirement = self._retirements.get(key)
            if retirement is not None and not retirement.reclaimed:
                raise RuntimeError(
                    "finished rows require committed compaction before rebind"
                )
            if not self.async_dma_channel.is_row_epoch_reclaimable(
                row.row_epoch, forward_event=self._last_fwd_event or row.last_fwd_event
            ):
                raise RuntimeError(
                    "cannot rebind a row with pending device work"
                )
        self._rows = rows
        self._cache_binding()
        self._seen_epochs.update(r.row_epoch for r in rows)

    def plan_step(
        self,
        *,
        step_id,
        draft_k,
        batch_key,
        row_epochs,
        lookahead_depth=0,
        previous_step_advance=0,
    ) -> StepPlanOutput:
        self._guard(batch_key, row_epochs)
        if self._error_latched:
            raise StepControlAbortError(
                "latched error requires consensus before further planning"
            )
        _integer("step_id", step_id)
        _integer("draft_k", draft_k)
        _integer("lookahead_depth", lookahead_depth)
        _integer("previous_step_advance", previous_step_advance)
        if step_id <= self._last_launch:
            raise ValueError("planned step_id must follow the last launch")
        if lookahead_depth and not previous_step_advance:
            raise ValueError(
                "lookahead depth requires the previous step advance cap"
            )
        active = tuple(
            (r.seq_id, r.row_epoch) not in self._retirements for r in self._rows
        )
        # Registered launches give exact per-row outstanding upper advances.
        # An explicit d * S_prev may reserve a still-unregistered lookahead.
        advances = tuple(
            max(
                sum(
                    p.plan.step_advance_cap
                    for p, _ in self._inflight.values()
                    if p.active_mask[i]
                ),
                lookahead_depth * previous_step_advance,
            )
            if active[i]
            else 0
            for i in range(len(self._rows))
        )
        upper = tuple(r.ctx_confirmed + a for r, a in zip(self._rows, advances))
        budgets = tuple(
            r.kv_token_budget if live else r.ctx_confirmed
            for r, live in zip(self._rows, active)
        )
        plan = DecodeStepPlan(
            step_id,
            draft_k,
            draft_k + 1,
            draft_k + 1,
            batch_key,
            row_epochs,
            upper,
            budgets,
            tuple(r.host_token_capacity for r in self._rows),
            lookahead_depth=lookahead_depth,
        )
        widths = tuple(
            clamped_verify_write_width(draft_k, ctx, budget)
            for ctx, budget in zip(upper, budgets)
        )
        primary = tuple(
            required_new_logical_pages(
                end, r.mapped_logical_pages_primary, self.page_size
            )
            if live
            else 0
            for end, r, live in zip(
                plan.write_right_endpoints, self._rows, active
            )
        )
        aux = None
        if self._rows and self._rows[0].mapped_logical_pages_aux is not None:
            aux = tuple(
                required_new_logical_pages(
                    end, r.mapped_logical_pages_aux, self.page_size
                )
                if live
                else 0
                for end, r, live in zip(
                    plan.write_right_endpoints, self._rows, active
                )
            )
        for pages in primary + (() if aux is None else aux):
            _integer("new page count", pages, 31)
        return StepPlanOutput(plan, active, widths, primary, aux)

    def record_launch(self, output: StepPlanOutput, *, forward_event: Any):
        plan = output.plan
        self._guard(plan.batch_key, plan.row_epochs)
        if self._error_latched:
            raise StepControlAbortError(
                "latched error forbids further launches"
            )
        if self._pending is not None:
            raise RuntimeError(
                "apply the pending control commit before launching"
            )
        active = tuple(
            (r.seq_id, r.row_epoch) not in self._retirements for r in self._rows
        )
        if output.active_mask != active:
            raise ValueError("launch plan predates logical completion")
        expected_budgets = tuple(
            r.kv_token_budget if live else r.ctx_confirmed
            for r, live in zip(self._rows, active)
        )
        minimum_upper = tuple(
            r.ctx_confirmed
            + sum(
                p.plan.step_advance_cap
                for p, _ in self._inflight.values()
                if p.active_mask[i]
            )
            if active[i]
            else r.ctx_confirmed
            for i, r in enumerate(self._rows)
        )
        if (
            plan.kv_token_budgets != expected_budgets
            or any(
                bound < required
                for bound, required in zip(plan.ctx_upper, minimum_upper)
            )
            or any(
                r.host_token_capacity < end
                for r, end in zip(self._rows, plan.write_right_endpoints)
            )
        ):
            raise ValueError(
                "launch plan has stale context, budget or host capacity"
            )
        if plan.step_id <= self._last_launch:
            raise ValueError("launch step_id must increase monotonically")
        if not callable(getattr(forward_event, "query", None)):
            raise ValueError("forward event must provide a non-blocking query")
        self._inflight[plan.step_id] = (output, forward_event)
        self._offload_bindings[plan.step_id] = (plan.batch_key, plan.row_epochs)
        self._last_launch = plan.step_id
        self._last_fwd_event = forward_event
        for key, state in tuple(self._retirements.items()):
            if not state.reclaimed:
                self._retirements[key] = replace(
                    state, last_fwd_event=forward_event
                )

    def record_offload(
        self,
        *,
        step_id,
        batch_key,
        row_epochs,
        primary_event,
        aux_event=None,
        tasks=(),
        keepalive_tensors=(),
    ):
        self._guard(batch_key, row_epochs)
        if self._offload_bindings.get(step_id) != (batch_key, row_epochs):
            raise ValueError(
                "offload step_id or row binding does not match a launch"
            )
        if (
            self._rows
            and self._rows[0].mapped_logical_pages_aux is not None
            and aux_event is None
        ):
            raise ValueError("dual-pool offload requires an aux event")
        self.async_dma_channel.record_offload_events(
            step_id=step_id,
            batch_key=batch_key,
            row_epochs=row_epochs,
            primary_event=primary_event,
            aux_event=aux_event,
            tasks=tasks,
            keepalive_tensors=keepalive_tensors,
        )
        del self._offload_bindings[step_id]
        self._last_offload_step = step_id
        for key, state in tuple(self._retirements.items()):
            if not state.reclaimed:
                self._retirements[key] = replace(
                    state, last_offload_step=step_id
                )

    def harvest(self, outcome: DecodeStepOutcome):
        """Consume an already-retired CPU readback atomically, in launch order."""
        self._guard(outcome.batch_key, outcome.row_epochs)
        if not self._inflight or outcome.step_id != next(iter(self._inflight)):
            raise ValueError(
                "readback step_id must match the oldest in-flight launch"
            )
        output, event = self._inflight[outcome.step_id]
        outcome.validate_for(output.plan)
        if outcome.retired_token_counts is None:
            raise ValueError("readback is not retired")
        rows, finished = [], []
        progress_delta = 0
        for index, (row, count, flag) in enumerate(zip(
            self._rows, outcome.retired_token_counts, outcome.completion_flags
        )):
            key = (row.seq_id, row.row_epoch)
            if key in self._retirements and count:
                raise ValueError(
                    "finished row must emit and bill zero further tokens"
                )
            ctx = row.ctx_confirmed + count
            if ctx > row.kv_token_budget:
                raise ValueError("retired tokens exceed the row token budget")
            rows.append(
                replace(
                    row,
                    ctx_confirmed=ctx,
                    ctx_upper=max(ctx, output.plan.ctx_upper[index]),
                    decoded_confirmed=row.decoded_confirmed + count,
                    last_fwd_event=self._last_fwd_event,
                    last_offload_step=self._last_offload_step,
                )
            )
            if key not in self._retirements and (
                flag or ctx == row.kv_token_budget
            ):
                finished.append(
                    RowRetirementState(
                        row.seq_id,
                        row.row_epoch,
                        "length" if ctx == row.kv_token_budget else "eos",
                        outcome.step_id,
                        last_fwd_event=self._last_fwd_event,
                        last_offload_step=max(
                            self._last_offload_step, outcome.step_id
                        ),
                    )
                )
            # Position-sensitive rolling integer checksum. Counts and stop
            # decisions must agree across replicas even with unchanged rows.
            progress_delta += count * self._progress_weights[2 * index]
            if key not in self._retirements and (flag or ctx == row.kv_token_budget):
                progress_delta += self._progress_weights[2 * index + 1]
        self._rows = tuple(rows)
        self._progress_checksum = (self._progress_checksum + progress_delta) & ((1 << 63) - 1)
        self._active_count -= len(finished)
        del self._inflight[outcome.step_id]
        self._last_harvest = outcome.step_id
        for state in finished:
            key = (state.seq_id, state.row_epoch)
            self._retirements[key] = state
            self._finish_cycles[key] = self._cycle

    def overlap_cycle(
        self, *, step_id, batch_key, row_epochs
    ) -> tuple[DeliveryReadyRecord, ...]:
        """Point 2: publish each finish on the next host overlap cycle once."""
        self._guard(batch_key, row_epochs)
        _integer("step_id", step_id)
        if step_id <= self._cycle:
            raise ValueError(
                "overlap cycle step_id must increase monotonically"
            )
        self._cycle = step_id
        self._poll_offloads()
        records = []
        for key, state in tuple(self._retirements.items()):
            if (
                not state.delivered
                and step_id > state.finished_step_id
                and step_id > self._finish_cycles[key]
            ):
                records.append(
                    DeliveryReadyRecord(
                        state.seq_id,
                        state.row_epoch,
                        state.finish_reason,
                        step_id,
                    )
                )
                self._retirements[key] = replace(state, delivered=True)
        return tuple(records)

    def _poll_offloads(self):
        for retired in self.async_dma_channel.poll_retired_offloads():
            if (retired.batch_key, retired.row_epochs) != (
                self.batch_key,
                self.row_epochs,
            ):
                self._error_latched = True
                raise ValueError(
                    "retired offload batch_key/row_epochs mismatch"
                )
        if (
            self.async_dma_channel.deferred_kv_append_wait_errors
            or self.async_dma_channel.failed_offload_epochs
        ):
            self._error_latched = True

    def latch_allocation_error(self):
        self._error_latched = True

    def update_capacity(
        self,
        *,
        batch_key,
        row_epochs,
        host_token_capacities,
        mapped_logical_pages_primary,
        mapped_logical_pages_aux=None,
    ):
        """Adopt CPU allocator totals after an ordered growth/extension action.

        Updating capacity cannot replace identities or confirmed token counts.
        Build every row before changing state so a bad pool total is atomic.
        """
        self._guard(batch_key, row_epochs)
        if self._pending is not None and self._applying_stage not in (
            "host_growth_and_eviction",
            "gpu_eviction_and_extension",
        ):
            raise RuntimeError(
                "capacity changes require an ordered control action"
            )
        columns = (host_token_capacities, mapped_logical_pages_primary)
        dual = (
            bool(self._rows)
            and self._rows[0].mapped_logical_pages_aux is not None
        )
        if dual != (mapped_logical_pages_aux is not None):
            raise ValueError(
                "capacity update must preserve the pool configuration"
            )
        if dual:
            columns += (mapped_logical_pages_aux,)
        if any(
            not isinstance(values, tuple) or len(values) != len(self._rows)
            for values in columns
        ):
            raise ValueError("capacity columns must match the bound rows")
        self._rows = tuple(
            replace(
                r,
                host_token_capacity=host_token_capacities[i],
                mapped_logical_pages_primary=mapped_logical_pages_primary[i],
                mapped_logical_pages_aux=mapped_logical_pages_aux[i]
                if dual
                else None,
            )
            for i, r in enumerate(self._rows)
        )
        self._cache_binding()

    def _compaction_candidate(self):
        # Rebinding must also retire CPU readbacks, not just device events.
        if self._error_latched or self._inflight or self._offload_bindings:
            return None
        durable = {
            epoch: step
            for step, epoch in self.async_dma_channel.retired_offload_watermarks
        }
        reclaimed = []
        for row in self._rows:
            state = self._retirements.get((row.seq_id, row.row_epoch))
            if (
                state is not None
                and state.delivered
                and not state.reclaimed
                and durable.get(row.row_epoch, -1) >= state.last_offload_step
                and self.async_dma_channel.is_row_epoch_reclaimable(
                    row.row_epoch, forward_event=state.last_fwd_event
                )
            ):
                reclaimed.append(row.row_epoch)
        if not reclaimed:
            return None
        keep = tuple(
            i for i, r in enumerate(self._rows) if r.row_epoch not in reclaimed
        )
        return CompactionPlan(
            keep,
            tuple(self._rows[i].seq_id for i in keep),
            tuple(self._rows[i].row_epoch for i in keep),
            tuple(reclaimed),
        )

    def submit_vote(
        self,
        *,
        step_id,
        batch_key,
        row_epochs,
        action_flags=StepActionFlags.NONE,
        load_ready_mask=0,
        tp_checksum=None,
        admit_count=0,
        evict_count=0,
        propose_compaction=True,
        proposed_draft_k=0,
    ) -> StepControlVote:
        self._guard(batch_key, row_epochs)
        if self._pending is not None:
            raise RuntimeError(
                "previous control step must be applied before another vote"
            )
        if step_id <= self._last_submitted or step_id <= self._last_launch:
            raise ValueError(
                "vote step_id must follow submitted and launched steps"
            )
        self._poll_offloads()
        compaction = self._compaction_candidate() if propose_compaction else None
        if compaction is not None or admit_count or load_ready_mask:
            action_flags |= StepActionFlags.ANY_COMPACT_OR_LOAD_READY
        if evict_count:
            action_flags |= StepActionFlags.ANY_GPU_SHORTFALL
        if self._error_latched:
            action_flags |= StepActionFlags.ANY_OFFLOAD_OR_ALLOC_ERROR
        if tp_checksum is None:
            tp_checksum = (self._binding_checksum + self._progress_checksum) & ((1 << 63) - 1)
        vote = StepControlVote(
            step_id,
            action_flags,
            self._active_count,
            load_ready_mask,
            tp_checksum,
            admit_count,
            evict_count,
            compaction is not None,
            proposed_draft_k=proposed_draft_k,
        )
        handle = self.transport.submit_vote(vote)
        self._pending = (handle, vote, batch_key, row_epochs, compaction)
        self._last_submitted = step_id
        return vote

    def poll_commit(self, *, batch_key, row_epochs) -> CommitResolution | None:
        self._guard(batch_key, row_epochs)
        if self._pending is None:
            raise RuntimeError("no submitted control vote")
        handle, vote, keys, epochs, compaction = self._pending
        commit = self.transport.poll_commit(
            handle, step_id=vote.step_id, previous_step_id=self._last_committed
        )
        if commit is None:
            return None
        if (
            commit.step_id != vote.step_id
            or commit.collective_order != STEP_CONTROL_ORDER
        ):
            raise ValueError(
                "transport returned mismatched step_id or control order"
            )
        if commit.must_abort:
            self._aborted = True
            raise StepControlAbortError(
                "all ranks abort: offload/allocation error; zero membership changes"
            )
        if compaction is not None and not commit.compact_flag:
            raise ValueError("commit lost the local compaction proposal")
        if self._resolution is None:
            self._resolution = CommitResolution(
                commit, keys, epochs, compaction
            )
        return self._resolution

    def apply_commit(
        self,
        resolution: CommitResolution,
        *,
        batch_key,
        row_epochs,
        actions: Mapping[str, Callable[[CommitResolution], None]] | None = None,
        poll_offloads: bool = True,
    ) -> CompactionPlan | None:
        """Run injected local actions in canonical order, including local no-ops.

        Admission/eviction counts describe the global decision; the injected
        action owns its rank's actual allocation/load changes and explicit
        rebind. The reclaim action receives the coalesced device permutation.
        Any action failure poisons this controller; publish its latched error
        at the next consensus boundary before launching further compute.
        """
        self._guard(batch_key, row_epochs)
        if resolution is not self._resolution or self._pending is None:
            raise ValueError("resolution is not the pending validated commit")
        actions = {} if actions is None else actions
        if set(actions) - set(STEP_CONTROL_ORDER[1:]):
            raise ValueError("unknown or reordered control action")
        if resolution.commit.admit_count and "load_integration" not in actions:
            raise ValueError(
                "admission requires a load_integration action on every rank"
            )
        if resolution.commit.evict_count and not (
            {"host_growth_and_eviction", "gpu_eviction_and_extension"}
            & set(actions)
        ):
            raise ValueError(
                "eviction requires an ordered eviction action on every rank"
            )
        if poll_offloads:
            self._poll_offloads()
        if self._error_latched:
            # Error discovered after vote: do not mutate. The next vote must
            # carry it to every rank before any new forward can be launched.
            self._pending = self._resolution = None
            raise StepControlAbortError(
                "offload/allocation error after vote; submit an error vote before launch"
            )
        if (
            resolution.compaction is not None
            and resolution.compaction != self._compaction_candidate()
        ):
            raise RuntimeError("compaction readiness changed since vote")
        try:
            for stage in STEP_CONTROL_ORDER[1:]:
                self._applying_stage = stage
                if (
                    stage == "reclaim_completed"
                    and resolution.compaction is not None
                ):
                    plan = resolution.compaction
                    for key, state in tuple(self._retirements.items()):
                        if state.row_epoch in plan.reclaimed_epochs:
                            self._retirements[key] = replace(
                                state, reclaimed=True
                            )
                    self._rows = tuple(self._rows[i] for i in plan.keep_indices)
                    self._cache_binding()
                if stage in actions:
                    actions[stage](resolution)
        except Exception:
            self._error_latched = True
            self._pending = self._resolution = None
            raise
        finally:
            self._applying_stage = None
        self._last_committed = resolution.commit.step_id
        self._pending = self._resolution = None
        return resolution.compaction
