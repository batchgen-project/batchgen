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
    "owned_mutable_state": (
        "PhaseRuntime._held_decode_phase_context",
        "PhaseRuntime.phase",
        "PhaseRuntime.live_phase_key",
        "PhaseRuntime.kept_phase_keys",
        "PhaseRuntime.phase_prefill_profile",
        "PhaseRuntime.phase_mem_switch_index",
        "PhaseRuntime.phase_prefill_debug",
        "PhaseRuntime.phase_profile_overrides",
        "PhaseRuntime.server_layout",
        "PhaseRuntime.server_prefill_moe_mode_resolved",
        "PhaseRuntime.decode_padding_bsz",
    ),
    "allowed_collaborators": (),
}

from typing import Any, Callable, Optional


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

    __slots__ = (
        "_held_decode_phase_context",
        "phase",
        "live_phase_key",
        "kept_phase_keys",
        "phase_prefill_profile",
        "phase_mem_switch_index",
        "phase_prefill_debug",
        "phase_profile_overrides",
        "server_layout",
        "server_prefill_moe_mode_resolved",
        "decode_padding_bsz",
    )

    def __init__(self) -> None:
        self._held_decode_phase_context: Optional[Any] = None
        self.phase: Optional[str] = None
        self.live_phase_key: Optional[str] = None
        self.kept_phase_keys: list = []
        self.phase_prefill_profile: Optional[Any] = None
        self.phase_mem_switch_index: Optional[Any] = None
        self.phase_prefill_debug: dict = {}
        self.phase_profile_overrides: dict = {}
        self.server_layout: Optional[Any] = None
        self.server_prefill_moe_mode_resolved: Optional[Any] = None
        self.decode_padding_bsz: int = 0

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

    def decode_phase_context(self, build_fn: Callable[[], Any]) -> Any:
        """Return the held decode-phase context, or build one when out of phase."""
        if self._held_decode_phase_context is not None:
            return self._held_decode_phase_context
        return build_fn()

    def update_phase_state(
        self,
        *,
        phase: Optional[str] = None,
        live_phase_key: Optional[str] = None,
        kept_phase_keys: Optional[list] = None,
        phase_prefill_profile: Optional[Any] = None,
        phase_mem_switch_index: Optional[Any] = None,
        phase_prefill_debug: Optional[dict] = None,
        phase_profile_overrides: Optional[dict] = None,
        server_layout: Optional[Any] = None,
        server_prefill_moe_mode_resolved: Optional[Any] = None,
        decode_padding_bsz: Optional[int] = None,
    ) -> None:
        if phase is not None:
            self.phase = str(phase)
        if live_phase_key is not None:
            self.live_phase_key = str(live_phase_key)
        if kept_phase_keys is not None:
            self.kept_phase_keys = list(kept_phase_keys)
        if phase_prefill_profile is not None:
            self.phase_prefill_profile = phase_prefill_profile
        if phase_mem_switch_index is not None:
            self.phase_mem_switch_index = phase_mem_switch_index
        if phase_prefill_debug is not None:
            self.phase_prefill_debug = dict(phase_prefill_debug)
        if phase_profile_overrides is not None:
            self.phase_profile_overrides = dict(phase_profile_overrides)
        if server_layout is not None:
            self.server_layout = server_layout
        if server_prefill_moe_mode_resolved is not None:
            self.server_prefill_moe_mode_resolved = server_prefill_moe_mode_resolved
        if decode_padding_bsz is not None:
            self.decode_padding_bsz = int(decode_padding_bsz)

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
