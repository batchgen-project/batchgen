"""Bind worker operations to the shared model wrapper state."""

from typing import Any

from batchgen.contracts import phase_state
from batchgen.models.wrappers import (
    AttnWrapperBase,
    BaseModuleWrapper,
    ExpertWrapperBase,
)


class DefaultWrapperPhaseBridge:
    """Expose the attention state for step bindings and route phase changes."""

    def current_phase_state(self) -> phase_state.ModelPhaseState:
        return AttnWrapperBase.current_phase_state()

    def bind_phase(self, phase: str) -> None:
        phase_state.bind_phase(AttnWrapperBase, phase=phase)
        phase_state.bind_phase(ExpertWrapperBase, phase=phase)
        phase_state.bind_phase(BaseModuleWrapper, phase=phase)

    def retire_pending_prefill_offloads(self, *, device: Any, reason: str) -> int:
        return AttnWrapperBase.retire_pending_prefill_offloads(device=device, reason=reason)
