"""Injected decode backend and query-only retirement, without worker imports."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

import torch

from batchgen.contracts.decode_step import DecodeStepOutcome, DecodeStepPlan
from batchgen.contracts.spec_algorithm import SpecAcceptResult
from batchgen.speculative.accept import clamp_chain, eos_matches

MODULE_CONTRACT = {
    "purpose": "Adapt injected single-token backends to the decode-step lifecycle and own tensor row state.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "VanillaDecodeStepExecutor.state",
        "VanillaDecodeStepExecutor._prepared",
        "VanillaDecodeStepExecutor._pending",
        "VanillaDecodeStepExecutor._last_step_id",
        "VanillaDecodeStepExecutor._failed",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.decode_step",
        "batchgen.contracts.spec_algorithm",
        "batchgen.speculative.accept",
    ),
}


@dataclass(frozen=True)
class DecodeTensorState:
    """Adapter-owned row state; plugins own only their private draft state.

    cache_seqlens and remaining_budget are int32; last_tokens is int64 and
    row_finished_mask is bool. Backend callbacks must not mutate these inputs.
    Replacement tensors preserve old in-flight views through compaction.
    """

    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    cache_seqlens: torch.Tensor
    remaining_budget: torch.Tensor
    row_finished_mask: torch.Tensor
    last_tokens: torch.Tensor
    hidden_taps: Mapping[int, Any] = field(default_factory=dict)
    eos_token_ids: tuple[int, ...] = ()
    eos_enabled: torch.Tensor | None = None

    def __post_init__(self):
        if (
            not isinstance(self.batch_key, tuple)
            or not isinstance(self.row_epochs, tuple)
            or len(self.batch_key) != len(self.row_epochs)
            or len(set(self.batch_key)) != len(self.batch_key)
            or any(
                type(v) is not int or v < 0
                for v in self.batch_key + self.row_epochs
            )
        ):
            raise ValueError("invalid tensor-state row identities")
        for name, dtype in (
            ("cache_seqlens", torch.int32),
            ("remaining_budget", torch.int32),
            ("row_finished_mask", torch.bool),
            ("last_tokens", torch.int64),
        ):
            tensor = getattr(self, name)
            if tensor.shape != (len(self.batch_key),) or tensor.dtype != dtype:
                raise ValueError(f"{name} has invalid shape or dtype")
            if tensor.device != self.cache_seqlens.device:
                raise ValueError("row state must share one device")
        if not isinstance(self.eos_token_ids, tuple) or any(
            type(t) is not int or t < 0 for t in self.eos_token_ids
        ):
            raise ValueError(
                "eos_token_ids must be a tuple of non-negative integers"
            )
        if self.eos_enabled is not None and (
            self.eos_enabled.shape != self.cache_seqlens.shape
            or self.eos_enabled.dtype != torch.bool
            or self.eos_enabled.device != self.cache_seqlens.device
        ):
            raise ValueError("eos_enabled must be bool [B] on the row-state device")
        # Row state owns an immutable prefix snapshot. Preserve a version
        # counter even when a producer runs in inference_mode, so layer-shared
        # KV write plans can detect any accidental in-place mutation.
        if self.cache_seqlens.is_inference():
            with torch.inference_mode(False):
                object.__setattr__(self, "cache_seqlens", self.cache_seqlens.clone())
        torch._assert_async(
            (self.cache_seqlens >= 0).all(), "negative cache length"
        )
        torch._assert_async(
            (self.remaining_budget >= 0).all(), "negative remaining budget"
        )


@dataclass(frozen=True)
class StepView:
    """One launch's immutable identity and tensor handles, including write masks."""

    state: DecodeTensorState
    plan: DecodeStepPlan
    write_widths: torch.Tensor
    write_mask: torch.Tensor

    @property
    def draft_k(self):
        return self.plan.draft_k


@dataclass(frozen=True)
class StepEvents:
    """Backend records events after commit and asynchronous CPU readback.

    readback_fn reads already-ready CPU memory and returns (counts, flags),
    both tuples. It must never copy device tensors or wait. The factory owns
    stream ordering and must retain its pinned buffers through this object.
    """

    forward_event: Any
    readback_event: Any
    readback_fn: Callable[[], tuple[tuple[int, ...], tuple[bool, ...]]]

    def __post_init__(self):
        for event in (self.forward_event, self.readback_event):
            if event is None or not callable(getattr(event, "query", None)):
                raise ValueError(
                    "forward and readback events must provide query()"
                )
        if not callable(self.readback_fn):
            raise TypeError("readback_fn must be callable")


@dataclass(frozen=True)
class PreparedStep:
    launch_plan: DecodeStepPlan
    view: StepView


class VanillaDecodeStepExecutor:
    """Single-token adapter with the shared launch/retirement/compaction path.

    forward_fn(view) -> SpecAcceptResult. compact_fn(state, permutation,
    batch_key=..., row_epochs=...) -> DecodeTensorState. event_factory(acc,
    completion_flags) -> StepEvents, called after every state update.
    """

    offload_on_retirement = False

    def __init__(
        self, *, state: DecodeTensorState, forward_fn, compact_fn, event_factory, external_readback=False
    ):
        if not isinstance(state, DecodeTensorState):
            raise TypeError("state must be DecodeTensorState")
        if not all(
            callable(fn) for fn in (forward_fn, compact_fn, event_factory)
        ):
            raise TypeError("all backend callbacks are required")
        self.state = state
        self.forward_fn = forward_fn
        self.compact_fn = compact_fn
        self.event_factory = event_factory
        self.external_readback = external_readback
        self._prepared = None
        self._pending = {}
        self._last_step_id = -1
        self._failed = False

    def _require_healthy(self):
        if self._failed:
            raise RuntimeError("decode executor failed; abandon the round")

    def _select_plan(self, plan):
        if (
            plan.draft_k != 0
            or plan.step_advance_cap != 1
            or plan.verify_write_width_cap != 1
        ):
            raise ValueError(
                "vanilla executor requires K=0 and unit advance/write caps"
            )
        return plan

    @torch.inference_mode(False)
    def prepare_step(self, plan: DecodeStepPlan) -> PreparedStep:
        self._require_healthy()
        if self._prepared is not None:
            raise RuntimeError("previous prepared step has not launched")
        if plan.step_id <= self._last_step_id:
            raise ValueError("launch step ids must increase")
        if (plan.batch_key, plan.row_epochs) != (
            self.state.batch_key,
            self.state.row_epochs,
        ):
            raise ValueError(
                "plan batch_key/row_epochs mismatch; compact/rebind first"
            )
        if not plan.clamp_verify_to_budget:
            raise ValueError("this backend requires clamped verify writes")
        device = self.state.cache_seqlens.device
        lengths = self.state.cache_seqlens.to(torch.int64)
        # Stage host-known bounds in pinned memory. One asynchronous H2D
        # copy on the issuing stream orders both batch assertions.
        bounds_host = torch.empty(
            (2, len(plan.batch_key)), dtype=torch.int64, device="cpu",
            pin_memory=device.type == "cuda",
        )
        bounds_host.copy_(torch.tensor(
            (plan.ctx_upper, plan.kv_token_budgets), dtype=torch.int64, device="cpu",
        ))
        bounds = bounds_host.to(device=device, non_blocking=True)
        context_ok = lengths <= bounds[0]
        budget_ok = lengths + self.state.remaining_budget <= bounds[1]
        invalid = (~(context_ok & budget_ok)).to(torch.int32)
        first_or_valid = invalid.cumsum(0) - invalid == 0
        # Preserve the old first-invalid-row error precedence, including a
        # budget error in an earlier row than a context error.
        torch._assert_async(
            ((~first_or_valid) | context_ok).all(),
            "device context exceeds reserved upper bound",
        )
        torch._assert_async(
            ((~first_or_valid) | budget_ok).all(),
            "device budget exceeds plan",
        )
        selected = self._select_plan(plan)
        widths = self.state.remaining_budget.clamp(
            max=selected.verify_write_width_cap
        )
        widths = torch.where(self.state.row_finished_mask, 0, widths)
        torch._assert_async(
            (lengths + widths <= torch.iinfo(torch.int32).max).all(),
            "verify endpoint exceeds int32 cache length",
        )
        mask = (
            torch.arange(selected.draft_k + 1, device=device)[None, :]
            < widths[:, None]
        )
        self._prepared = PreparedStep(
            plan, StepView(self.state, selected, widths, mask)
        )
        return self._prepared

    def _forward_accept(self, view):
        return self.forward_fn(view), None

    def _on_commit(self, view, acc, verify):
        pass

    def _on_retired(self, plan, outcome):
        pass

    def launch_step(
        self, plan: DecodeStepPlan, prepared: Any
    ) -> DecodeStepOutcome:
        self._require_healthy()
        if (
            prepared is not self._prepared
            or prepared is None
            or prepared.launch_plan != plan
        ):
            raise ValueError("prepared step does not match this launch")
        self._prepared = None
        try:
            view = prepared.view
            acc, verify = self._forward_accept(view)
            if not isinstance(acc, SpecAcceptResult):
                raise TypeError(
                    "backend acceptance must return SpecAcceptResult"
                )
            b, width = len(plan.batch_key), view.plan.draft_k + 1
            if (
                acc.tokens.shape != (b, width)
                or acc.tokens.dtype != torch.int64
                or acc.counts.shape != (b,)
                or acc.counts.dtype != torch.int64
                or acc.tokens.device != self.state.cache_seqlens.device
                or acc.counts.device != acc.tokens.device
            ):
                raise ValueError("invalid acceptance shape, dtype or device")
            torch._assert_async(
                ((acc.counts >= 0) & (acc.counts <= width)).all(),
                "invalid acceptance count",
            )
            torch._assert_async(
                (
                    (acc.counts > 0)
                    | self.state.row_finished_mask
                    | (self.state.remaining_budget == 0)
                ).all(),
                "active row must advance",
            )
            active_tokens = (
                torch.arange(width, device=acc.tokens.device)[None, :]
                < acc.counts[:, None]
            )
            torch._assert_async(
                ((acc.tokens >= 0) | ~active_tokens).all(),
                "invalid accepted token",
            )
            limit = view.write_widths.clamp(max=view.plan.step_advance_cap)
            acc = clamp_chain(
                acc.tokens,
                acc.counts,
                row_finished_mask=self.state.row_finished_mask,
                remaining_budget=limit,
                eos_token_ids=self.state.eos_token_ids,
                eos_enabled=self.state.eos_enabled,
            )
            counts32 = acc.counts.to(torch.int32)
            remaining = self.state.remaining_budget - counts32
            finished = (
                self.state.row_finished_mask
                | (remaining == 0)
                | eos_matches(acc.tokens, self.state.eos_token_ids, self.state.eos_enabled).any(dim=1)
            )
            # The controller closes a completed row's budget at its committed
            # context. Keep device bounds identical during delayed compaction.
            remaining = torch.where(finished, 0, remaining)
            last = acc.tokens.gather(
                1, (acc.counts - 1).clamp_min(0)[:, None]
            ).squeeze(1)
            self._on_commit(view, acc, verify)
            self.state = replace(
                self.state,
                cache_seqlens=self.state.cache_seqlens + counts32,
                remaining_budget=remaining,
                row_finished_mask=finished,
                last_tokens=torch.where(
                    acc.counts > 0, last, self.state.last_tokens
                ),
            )
            events = self.event_factory(acc, finished)
            if not self.external_readback and not isinstance(events, StepEvents):
                raise TypeError("event_factory must return StepEvents")
            outcome = DecodeStepOutcome(
                plan.step_id,
                plan.batch_key,
                plan.row_epochs,
                forward_handle=None if self.external_readback else events.forward_event,
                readback_handle=None if self.external_readback else events,
                device_tokens=acc.tokens,
                device_token_counts=acc.counts,
                device_completion_flags=finished,
                offload_on_retirement=self.offload_on_retirement,
            )
            self._pending[plan.step_id] = (prepared, outcome)
            self._last_step_id = plan.step_id
            return outcome
        except Exception:
            self._failed = True
            raise

    def harvest_retired_step(
        self, outcome: DecodeStepOutcome
    ) -> DecodeStepOutcome | None:
        self._require_healthy()
        pending = self._pending.get(outcome.step_id)
        if pending is None:
            raise ValueError("unknown or mismatched pending outcome")
        if pending[1] is not outcome and not (
            self.external_readback and outcome.device_tokens is pending[1].device_tokens
            and outcome.device_token_counts is pending[1].device_token_counts
        ):
            raise ValueError("unknown or mismatched pending outcome")
        prepared, _ = pending
        outcome.validate_for(prepared.launch_plan)
        events = outcome.readback_handle
        if outcome.step_id != next(iter(self._pending)):
            return None
        if self.external_readback:
            if outcome.retired_token_counts is None:
                return None
            outcome.validate_for(prepared.view.plan)
            self._on_retired(prepared.view.plan, outcome)
            del self._pending[outcome.step_id]
            return outcome
        try:
            if (
                not events.forward_event.query()
                or not events.readback_event.query()
            ):
                return None
            counts, flags = events.readback_fn()
            retired = replace(
                outcome, retired_token_counts=counts, completion_flags=flags
            )
            retired.validate_for(prepared.view.plan)
            self._on_retired(prepared.view.plan, retired)
        except Exception:
            self._failed = True
            raise
        del self._pending[outcome.step_id]
        return retired

    def gather_compact_state(
        self,
        permutation: Any,
        *,
        batch_key: tuple[int, ...],
        row_epochs: tuple[int, ...],
    ) -> Any:
        self._require_healthy()
        if self._prepared is not None:
            raise RuntimeError("cannot compact a prepared launch")
        if (
            not isinstance(batch_key, tuple)
            or not isinstance(row_epochs, tuple)
            or len(batch_key) != len(row_epochs)
            or len(set(batch_key)) != len(batch_key)
        ):
            raise ValueError("invalid compact row identities")
        source = dict(
            zip(
                zip(self.state.batch_key, self.state.row_epochs),
                range(len(self.state.batch_key)),
            )
        )
        if any(pair not in source for pair in zip(batch_key, row_epochs)):
            raise ValueError("compaction batch_key/row_epochs mismatch")
        if (
            not isinstance(permutation, torch.Tensor)
            or permutation.dtype != torch.int64
            or permutation.shape != (len(batch_key),)
            or permutation.device != self.state.cache_seqlens.device
        ):
            raise ValueError(
                "permutation must be int64 [new B] on the state device"
            )
        for row, pair in enumerate(zip(batch_key, row_epochs)):
            torch._assert_async(
                permutation[row] == source[pair],
                "permutation does not match row identities",
            )
        try:
            state = self.compact_fn(
                self.state,
                permutation,
                batch_key=batch_key,
                row_epochs=row_epochs,
            )
            if not isinstance(state, DecodeTensorState) or (
                state.batch_key,
                state.row_epochs,
            ) != (batch_key, row_epochs):
                raise ValueError("compact_fn returned mismatched row state")
        except Exception:
            self._failed = True
            raise
        self.state = state
        return state
