"""Worker operations on the process-wide model wrappers.

Responsibility: Define the narrow protocol connecting the worker control plane to model-wrapper phase binding and offload retirement.
Owns: None (stateless)
Depends on: Standard library typing and batchgen.contracts.phase_state.
Out of scope: Concrete model wrappers, parallel strategies, or GPU execution logic.
"""

from __future__ import annotations

from typing import Any, Protocol

from batchgen.contracts.phase_state import PhaseStateView


class WrapperPhaseBridge(PhaseStateView, Protocol):
    """Target attention bindings and switch all wrappers together."""

    def bind_phase(self, phase: str) -> None: ...

    def retire_pending_prefill_offloads(self, *, device: Any, reason: str) -> int: ...
