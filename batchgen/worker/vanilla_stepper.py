"""Protocol adapter for the installed single-token forward and sampler.

Responsibility: Adapt a single-token forward to the step executor contract.
Owns: Forward inputs and outcome conversion.
Depends on: Decode step contracts and an injected forward callable.
Out of scope: Sampling policy and scheduling decisions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from batchgen.contracts.decode_step import DecodeStepOutcome, DecodeStepPlan

MODULE_CONTRACT = {
    "purpose": "Adapt the installed vanilla forward to the shared prepare, launch, retire and compact protocol.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DecodeForwardInputs.arguments", "VanillaDecodeStepper._prepared",
        "VanillaDecodeStepper._pending", "VanillaDecodeStepper._last_step",
    ),
    "allowed_collaborators": ("batchgen.contracts.decode_step",),
}


@dataclass
class DecodeForwardInputs:
    """Explicit forward arguments published once before preparing a launch."""
    arguments: dict[str, Any] = field(default_factory=dict)


class VanillaDecodeStepper:
    def __init__(self, *, forward, inputs: DecodeForwardInputs):
        self.forward = forward
        self.inputs = inputs
        self._prepared = None
        self._pending = {}
        self._last_step = -1

    def prepare_step(self, plan: DecodeStepPlan):
        if self._prepared is not None or plan.step_id <= self._last_step:
            raise RuntimeError("decode step prepared twice or out of order")
        if plan.draft_k != 0 or plan.step_advance_cap != 1:
            raise ValueError("installed vanilla backend requires a unit step")
        self._prepared = (plan, dict(self.inputs.arguments))
        return self._prepared

    def launch_step(self, plan, prepared):
        if prepared is not self._prepared or prepared[0] != plan:
            raise ValueError("prepared forward does not match the launch")
        self._prepared = None
        result = self.forward(**prepared[1])
        outcome = DecodeStepOutcome(
            plan.step_id, plan.batch_key, plan.row_epochs,
            forward_handle=result, device_tokens=result.new_tokens,
        )
        self._pending[plan.step_id] = plan
        self._last_step = plan.step_id
        return outcome

    def harvest_retired_step(self, outcome):
        if not self._pending or outcome.step_id != next(iter(self._pending)):
            raise ValueError("retirement must follow launch order")
        outcome.validate_for(self._pending[outcome.step_id])
        if outcome.retired_token_counts is None:
            return None
        del self._pending[outcome.step_id]
        return outcome

    def gather_compact_state(self, permutation, *, batch_key, row_epochs):
        if self._prepared is not None or self._pending:
            raise RuntimeError("cannot compact an unretired vanilla launch")
        # The installed backend rebuilds its row metadata at the coordinated
        # allocator boundary. Vanilla owns no additional draft tensor state.
        return permutation
