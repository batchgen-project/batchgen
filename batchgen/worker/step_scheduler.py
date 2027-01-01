"""Round control for the shared per-step decode loop.

The caller owns forward execution, pinned readback and allocator actions. This
helper owns step-numbered consensus and the three independent completion points.
No model implementation or speculative package is imported here.

Responsibility: Drive one decode round through the shared executor interface.
Owns: Step ordering, boundary fences and completion delivery.
Depends on: Decode contracts, overlap controller and DMA channel.
Out of scope: Executor construction and model selection.
"""
from __future__ import annotations

from dataclasses import replace

from batchgen.contracts.decode_step import (
    DecodeAdmissionConfig,
    DecodeStepExecutor,
    DecodeStepOutcome,
    StepActionFlags,
    StepControlVote,
    StepSchedulingPolicy,
    load_admission_headroom_pages,
)
from batchgen.worker.async_dma_channel import (
    NativeTaskResult,
    TaskCompletionEvent,
)
from batchgen.worker.per_step_overlap_controller import (
    PerStepOverlapController,
    RowTrackingState,
    StepControlAbortError,
)

MODULE_CONTRACT = {
    "purpose": "Bind runtime rows to per-step consensus, reclaim-aware admission, readback retirement and offload fences.",
    "state_lifetime": "round",
    "owned_mutable_state": ("StepScheduler.controller", "StepScheduler._next_epoch",
        "StepScheduler._pending_readbacks", "StepScheduler._model_context_length",
        "StepScheduler._boundary_handle", "StepScheduler._last_boundary",
        "StepScheduler._launch_outcomes", "StepScheduler._admission_key",
        "StepScheduler._admission_min_pages", "StepScheduler._boundary_completions"),
    "allowed_collaborators": (
        "batchgen.contracts.decode_step", "batchgen.worker.async_dma_channel",
        "batchgen.worker.per_step_overlap_controller",
    ),
}


class StepScheduler:
    def __init__(self, *, transport, async_dma, page_size, max_step_tokens=1, boundary_transport=None, completions=None,
                 executor: DecodeStepExecutor | None = None,
                 policy: StepSchedulingPolicy | None = None, crossing_reserve_pages=0,
                 draft_kv_pages_per_seq=0):
        if type(max_step_tokens) is not int or max_step_tokens < 1:
            raise ValueError("max_step_tokens must be positive")
        self.admission = DecodeAdmissionConfig(
            page_size, max_step_tokens, crossing_reserve_pages, draft_kv_pages_per_seq,
        )
        self.executor = executor
        self.policy = policy
        self.boundary_transport = boundary_transport
        self.completions = completions
        self._boundary_handle = None
        self._last_boundary = -1
        self._boundary_completions = False
        self.transport = transport
        self.async_dma = async_dma
        self.page_size = page_size
        self.max_step_tokens = max_step_tokens
        self._pending_readbacks = set()
        self._launch_outcomes = {}
        self._model_context_length = 0
        self._next_epoch = 0
        self.controller = None
        self._admission_key = None
        self._admission_min_pages = None

    def bind(self, sequences, *, model_context_length, deadline_check=None, shutdown_probe=None):
        """A coordinated boundary has retired all old device and host readers."""
        if self._pending_readbacks or self._launch_outcomes:
            raise RuntimeError("cannot rebind with unretired decode readbacks")
        self.async_dma.require_retired_offloads()
        self._admission_key = None
        self._model_context_length = model_context_length
        rows = []
        for seq in sequences:
            rows.append(RowTrackingState(
                seq.global_idx, self._next_epoch, seq.current_context_length,
                seq.decoded_length,
                min(seq.original_prompt_length + seq.max_decode_length, model_context_length),
                seq.host_token_capacity, seq.gpu_pages_allocated,
            ))
            self._next_epoch += 1
        self.controller = PerStepOverlapController(
            transport=self.transport, rows=tuple(rows),
            async_dma_channel=self.async_dma, page_size=self.page_size,
        )

        binder = getattr(self.executor, "bind_rows", None)
        if binder is not None:
            binder(sequences, batch_key=self.controller.batch_key,
                   row_epochs=self.controller.row_epochs, model_context_length=model_context_length,
                   deadline_check=deadline_check, shutdown_probe=shutdown_probe)

    def flags(self, *, sequences, pending_load=False, admission=False, interrupt=False):
        flags = StepActionFlags.NONE
        width = self.max_step_tokens
        unretired_advance = len(self._pending_readbacks) * width
        for seq, row in zip(sequences, self.controller.rows, strict=True):
            if (seq.eos_reached or seq._rep_detected or seq.decoded_length >= seq.max_decode_length
                    or seq.current_context_length >= self._model_context_length):
                flags |= StepActionFlags.ANY_COMPACT_OR_LOAD_READY
                continue
            if seq.current_context_length < row.ctx_confirmed:
                raise RuntimeError("capacity vote sequence context lags confirmed readback")
            # Vanilla counters already include the one unretired write; overlapped
            # speculative steps defer counter retirement until readback completes.
            projected_ctx = max(seq.current_context_length, row.ctx_confirmed + unretired_advance)
            if seq.get_additional_gpu_pages_needed(
                max_step_tokens=width,
                crossing_reserve_pages=self.admission.crossing_reserve_pages,
                ctx_upper=projected_ctx,
            ):
                flags |= StepActionFlags.ANY_GPU_SHORTFALL
            if seq.needs_host_kv_growth(
                0,
                max_step_tokens=width,
                crossing_reserve_pages=self.admission.crossing_reserve_pages,
            ):
                flags |= StepActionFlags.ANY_HOST_GROWTH_DUE
        if pending_load:
            flags |= StepActionFlags.ANY_COMPACT_OR_LOAD_READY
        if admission:
            flags |= StepActionFlags.ANY_LOAD_LAUNCH_CANDIDATE
        if interrupt:
            flags |= StepActionFlags.PHASE_INTERRUPT_REQUESTED
        return flags

    def admission_ready(
        self,
        pool,
        local_uuids,
        free_pages,
        *,
        max_rank_bsz=None,
        pending_load_count=0,
        free_state_slots=None,
    ):
        """O(1) between queue mutations; candidate demand uses allocator units.

        Waiting rows do not advance. Status/membership mutations invalidate
        the pool epoch, and bind invalidates local ownership after a boundary.
        Capacity is compared on every call without rescanning or sorting.
        """
        if pending_load_count > 0:
            return False
        active_rows = len(self.controller.rows) if self.controller is not None else 0
        if max_rank_bsz is not None and max_rank_bsz > 0:
            if active_rows >= max_rank_bsz:
                return False
        if free_state_slots is not None and free_state_slots <= 0:
            return False
        headroom = load_admission_headroom_pages(
            active_rows, self.max_step_tokens, self.page_size
        )
        effective_free = max(0, free_pages - headroom)
        key = (pool, pool.scheduling_epoch)
        if key != self._admission_key:
            self._admission_min_pages = pool.minimum_resumable_pages(
                local_uuids,
                max_step_tokens=self.max_step_tokens,
                crossing_reserve_pages=self.admission.crossing_reserve_pages,
            )
            if self._admission_min_pages is not None:
                self._admission_min_pages += self.admission.draft_kv_pages_per_seq
                # A waiting row may take unused private lookahead, even if
                # physical free capacity alone would suppress the load vote.
                # Allocations change only at bind, and unused tails can only
                # shrink between binds. Recheck on the next queue change.
                if self.controller is not None and self._admission_min_pages > effective_free:
                    for row in self.controller.rows:
                        seq = pool.get_sequence_by_global_idx(row.seq_id)
                        self._admission_min_pages -= seq.get_reclaimable_gpu_pages(
                            max_step_tokens=self.max_step_tokens,
                            crossing_reserve_pages=self.admission.crossing_reserve_pages,
                        )
                        if self._admission_min_pages <= effective_free:
                            break
            self._admission_key = key
        return self._admission_min_pages is not None and self._admission_min_pages <= effective_free

    def vote(self, step_id, flags):
        # The runtime allocator owns compaction after the holder fence. Local
        # event timing must not produce different TP membership proposals.
        c = self.controller
        if self.completions is not None and self.completions.has_payload:
            flags |= StepActionFlags.ANY_COMPLETIONS
        propose = getattr(self.executor, "propose_next_draft_k", None)
        if propose is not None:
            flags |= StepActionFlags.SPECULATIVE_DECODE
        draft_k = 0 if propose is None else propose(step_id)
        return c.submit_vote(step_id=step_id, batch_key=c.batch_key,
                             row_epochs=c.row_epochs, action_flags=flags, propose_compaction=False,
                             proposed_draft_k=draft_k)

    def poll_commit(self):
        c = self.controller
        return c.poll_commit(batch_key=c.batch_key, row_epochs=c.row_epochs)

    def apply(self, resolution):
        c = self.controller
        speculative = getattr(self.executor, "propose_next_draft_k", None) is not None
        if speculative != bool(resolution.commit.action_flags & StepActionFlags.SPECULATIVE_DECODE):
            raise ValueError("speculative executor capability does not match committed step")
        # A vote is a snapshot. Later DMA errors enter the next vote; they
        # must never make one rank skip a collective accepted by its peers.
        c.apply_commit(resolution, batch_key=c.batch_key, row_epochs=c.row_epochs,
                       poll_offloads=False)
        apply_depth = getattr(self.executor, "apply_agreed_draft_k", None)
        if apply_depth is not None:
            apply_depth(resolution.commit.agreed_draft_k)

    def exchange_completions(self, resolution, *, deadline_check=None, shutdown_probe=None):
        if self.completions is not None:
            return self.completions.advance(has_completions=bool(
                resolution.commit.action_flags & StepActionFlags.ANY_COMPLETIONS
            ), deadline_check=deadline_check, shutdown_probe=shutdown_probe)

    def begin_boundary_fence(self, step_id, pending_load=None):
        """All ranks re-vote after DMA retirement, before allocator collectives."""
        self.async_dma.poll_retired_offloads()
        errors = bool(self.async_dma.deferred_kv_append_wait_errors
                      or self.async_dma.failed_offload_epochs)
        if pending_load is not None:
            if not pending_load.done():
                raise RuntimeError("load fence submitted before readiness")
            try:
                pending_load.result()
            except Exception as exc:
                self.async_dma.record_deferred_wait_errors((str(exc),))
                errors = True
        flags = StepActionFlags.ANY_OFFLOAD_OR_ALLOC_ERROR if errors else StepActionFlags.NONE
        if self.completions is not None and self.completions.has_payload:
            flags |= StepActionFlags.ANY_COMPLETIONS
        self._boundary_handle = self.boundary_transport.submit_vote(StepControlVote(step_id, flags))

    def poll_boundary_fence(self, step_id):
        commit = self.boundary_transport.poll_commit(
            self._boundary_handle, step_id=step_id, previous_step_id=self._last_boundary,
        )
        if commit is None:
            return False
        if commit.must_abort:
            raise StepControlAbortError("all ranks abort: late DMA error before membership changes")
        self._last_boundary = step_id
        self._boundary_completions = bool(commit.action_flags & StepActionFlags.ANY_COMPLETIONS)
        return True

    def flush_completions(self, *, deadline_check=None, shutdown_probe=None):
        """Flush the post-drain snapshot agreed by the boundary fence."""
        if self.completions is not None:
            if self.completions.advance(
                has_completions=self._boundary_completions,
                deadline_check=deadline_check, shutdown_probe=shutdown_probe,
            ) is False:
                return False
            return self.completions.drain(deadline_check=deadline_check, shutdown_probe=shutdown_probe)

    def plan(self, step_id):
        c = self.controller
        output = c.plan_step(step_id=step_id, draft_k=self.max_step_tokens - 1,
                             batch_key=c.batch_key, row_epochs=c.row_epochs)
        if self.policy is not None:
            selected = self.policy.decide_next_step(step_id, output.plan)
            if (selected.step_id, selected.batch_key, selected.row_epochs, selected.ctx_upper,
                    selected.kv_token_budgets, selected.host_token_capacities) != (
                    output.plan.step_id, output.plan.batch_key, output.plan.row_epochs, output.plan.ctx_upper,
                    output.plan.kv_token_budgets, output.plan.host_token_capacities):
                raise ValueError("policy cannot change scheduler row bounds")
            if selected.verify_write_width_cap > self.max_step_tokens:
                raise ValueError("policy exceeded the configured readback width")
            output = replace(output, plan=selected)
        return output

    def execute(self, output):
        prepared = self.executor.prepare_step(output.plan)
        outcome = self.executor.launch_step(output.plan, prepared)
        self._launch_outcomes[outcome.step_id] = outcome
        return outcome

    def launched(self, plan, event):
        self.controller.record_launch(plan, forward_event=event)
        self._pending_readbacks.add(plan.plan.step_id)

    def offload(self, step_id):
        c = self.controller
        launched = self._launch_outcomes.get(step_id)
        if launched is not None and launched.offload_on_retirement:
            if self.async_dma.pending_kv_append_tasks:
                raise RuntimeError("accepted-only KV append cannot run before count retirement")
            return
        tasks = tuple(NativeTaskResult(task) for task in self.async_dma.pending_kv_append_tasks)
        event = TaskCompletionEvent(tasks)
        c.record_offload(
            step_id=step_id, batch_key=c.batch_key, row_epochs=c.row_epochs,
            primary_event=event, tasks=tasks,
            keepalive_tensors=self.async_dma.pending_kv_append_tensors,
        )
        self.async_dma.clear_pending_kv_appends()

    def harvested(self, step_id, counts, completed):
        c = self.controller
        outcome = DecodeStepOutcome(
            step_id, c.batch_key, c.row_epochs,
            retired_token_counts=tuple(counts), completion_flags=tuple(completed),
        )
        if self.executor is not None:
            launched = self._launch_outcomes[step_id]
            # A backend with its own event/readback handles must retire the
            # exact launch. The installed vanilla backend receives the CPU
            # readback from its caller, while retaining its launch metadata.
            candidate = launched if launched.readback_handle is not None else replace(
                launched, retired_token_counts=outcome.retired_token_counts,
                completion_flags=outcome.completion_flags,
            )
            retired = self.executor.harvest_retired_step(candidate)
            if retired is not None and (
                retired.retired_token_counts != outcome.retired_token_counts
                or retired.completion_flags != outcome.completion_flags
            ):
                raise ValueError("CPU completion must match the executor's committed acceptance")
            outcome = retired
            if outcome is None:
                raise RuntimeError("executor rejected an already retired CPU readback")
            del self._launch_outcomes[step_id]
        c.harvest(outcome)
        if self.policy is not None:
            self.policy.on_step_retired(outcome)
        self._pending_readbacks.remove(step_id)

    def deliveries(self, step_id):
        c = self.controller
        return c.overlap_cycle(step_id=step_id, batch_key=c.batch_key, row_epochs=c.row_epochs)

    def deliver(self, step_id, sequences, outlet):
        if self.completions is not None:
            outlet = replace(outlet, response_queue=self.completions)
        by_id = {seq.global_idx: seq for seq in sequences}
        for record in self.deliveries(step_id):
            outlet.deliver_completion(by_id[record.seq_id])
        if self.completions is not None:
            self.completions.stage(outlet.batch_logprobs)
