"""Phase-scoped decode context lifecycle and invariants for one worker rank.

``PhaseRuntime`` is the single writer of ``held_decode_phase_context`` across
a decode wave:

* Entering a decode phase builds and pins ONE ``DecodePhaseContext``; nested
  entry fails loud rather than silently overwriting the active phase.
* Exiting a decode phase drops the held context unconditionally on every path
  out (completion, cohort shutdown, watermark, exception).
* Rebinding the GPU paged KV manager while a decode phase context is held
  fails loud so a decode wave can never split across two pools.
* Entering continuous decode with no held decode phase context fails loud.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own one worker rank's phase-scoped decode context lifecycle and "
        "enforce decode-phase entry, exit, active-phase, and GPU-KV rebind "
        "invariants."
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": ("PhaseRuntime._held_decode_phase_context",),
    "allowed_collaborators": (),
}

from typing import Any, Optional


def assert_gpu_kv_rebind_allowed(held_context: Any, *, rank: Any) -> None:
    """Refuse GPU KV manager rebind while a decode-phase context is held."""
    if held_context is not None:
        raise RuntimeError(
            f"Rank {rank}: GPU KV manager rebind while a decode-phase "
            "context is held; the pool is created before decode-phase "
            "entry, never inside a decode phase"
        )


def assert_decode_phase_active(held_context: Any, *, rank: Any) -> None:
    """Refuse continuous decode entry when no decode-phase context is held."""
    if held_context is None:
        raise RuntimeError(
            f"Rank {rank}: decoding_continuous entered with no held "
            "decode-phase context; a decode phase enters through "
            "_enter_decode_phase_context in generate()"
        )


class PhaseRuntime:
    """Single-writer owner of a worker rank's held decode-phase context."""

    __slots__ = ("_held_decode_phase_context",)

    def __init__(self) -> None:
        self._held_decode_phase_context: Optional[Any] = None

    @property
    def held_decode_phase_context(self) -> Optional[Any]:
        """Read-only view of the currently held decode-phase context."""
        return self._held_decode_phase_context

    def assert_can_enter_decode_phase(self, *, rank: Any) -> None:
        """Fail loud if a previous decode phase left a held context behind."""
        if self._held_decode_phase_context is not None:
            raise RuntimeError(
                f"Rank {rank}: decode-phase entry found a held decode "
                "context; the previous decode phase did not exit through "
                "_exit_decode_phase_context"
            )

    def enter_decode_phase(self, context: Any, *, rank: Any) -> Any:
        """Pin ``context`` as the running decode phase's single context."""
        if context is None:
            raise ValueError(
                f"Rank {rank}: enter_decode_phase requires a non-None context; "
                "use exit_decode_phase() to clear"
            )
        self.assert_can_enter_decode_phase(rank=rank)
        self._held_decode_phase_context = context
        return context

    def exit_decode_phase(self) -> None:
        """Drop the held decode-phase context unconditionally."""
        self._held_decode_phase_context = None

    def assert_gpu_kv_rebind_allowed(self, *, rank: Any) -> None:
        assert_gpu_kv_rebind_allowed(self._held_decode_phase_context, rank=rank)

    def assert_decode_phase_active(self, *, rank: Any) -> None:
        assert_decode_phase_active(self._held_decode_phase_context, rank=rank)


__all__ = [
    "MODULE_CONTRACT",
    "PhaseRuntime",
    "assert_decode_phase_active",
    "assert_gpu_kv_rebind_allowed",
]
