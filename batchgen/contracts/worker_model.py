"""Worker operations on the process-wide model wrappers."""

from __future__ import annotations

from typing import Any, Protocol

from batchgen.contracts.phase_state import PhaseStateView


class WrapperPhaseBridge(PhaseStateView, Protocol):
    """Target attention bindings and switch all wrappers together."""

    def bind_phase(self, phase: str) -> None: ...

    def retire_pending_prefill_offloads(self, *, device: Any, reason: str) -> int: ...
