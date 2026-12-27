"""Prefill admission and pool state for one worker rank.

Responsibility: Record prefill admissions, pool configuration and wave progress on one rank.
Owns: Selections, reservations, budgets, wave identifiers, counters and weight copy fingerprint.
Depends on: Prefill scheduling results and pool layout data.
Out of scope: Selecting candidates or streaming weights.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own the rank-local prefill wave, admission selection, pool configuration, "
        "and weight stream fingerprint state during prefill phases."
    ),
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "PrefillRuntimeState.admission_live",
        "PrefillRuntimeState.admission_selection",
        "PrefillRuntimeState.admission_state",
        "PrefillRuntimeState.admission_totals",
        "PrefillRuntimeState.progress_guard",
        "PrefillRuntimeState.reservation_outcome",
        "PrefillRuntimeState.pool_base",
        "PrefillRuntimeState.pool_group_waves",
        "PrefillRuntimeState.pool_layout_cache",
        "PrefillRuntimeState.pool_page_budget",
        "PrefillRuntimeState.pool_state_slots",
        "PrefillRuntimeState.pool_wave",
        "PrefillRuntimeState.prefix_kv_budget_bytes",
        "PrefillRuntimeState.wave_debug",
        "PrefillRuntimeState.wave_ordinal",
        "PrefillRuntimeState.wave_uuids",
        "PrefillRuntimeState.global_passes",
        "PrefillRuntimeState.binding_cap_counts",
        "PrefillRuntimeState.streamed_sp8_h2d_installed",
        "PrefillRuntimeState.streamed_sp8_weight_copy_fingerprint",
    ),
    "allowed_collaborators": (),
}

from typing import Any, Dict, List, Optional

_UNSET: Any = object()


class PrefillRuntimeState:
    """Single authority for rank-local prefill phase runtime state."""

    __slots__ = (
        "admission_live",
        "admission_selection",
        "admission_state",
        "admission_totals",
        "progress_guard",
        "reservation_outcome",
        "pool_base",
        "pool_group_waves",
        "pool_layout_cache",
        "pool_page_budget",
        "pool_state_slots",
        "pool_wave",
        "prefix_kv_budget_bytes",
        "wave_debug",
        "wave_ordinal",
        "wave_uuids",
        "global_passes",
        "binding_cap_counts",
        "streamed_sp8_h2d_installed",
        "streamed_sp8_weight_copy_fingerprint",
    )

    def __init__(self, *, progress_guard: Optional[Any] = None) -> None:
        self.admission_live: bool = False
        self.admission_selection: Optional[Any] = None
        self.admission_state: Optional[Any] = None
        self.admission_totals: Optional[Any] = None
        self.progress_guard: Optional[Any] = progress_guard
        self.reservation_outcome: Optional[Any] = None

        self.pool_base: tuple[int, int, int] = (0, 0, 0)
        self.pool_group_waves: Dict[int, Any] = {}
        self.pool_layout_cache: Optional[Any] = None
        self.pool_page_budget: Optional[int] = None
        self.pool_state_slots: Optional[int] = None
        self.pool_wave: Optional[Any] = None
        self.prefix_kv_budget_bytes: Optional[int] = None

        self.wave_debug: Dict[str, Any] = {}
        self.wave_ordinal: int = 0
        self.wave_uuids: List[str] = []
        self.global_passes: Optional[int] = None
        self.binding_cap_counts: Dict[str, int] = {}

        self.streamed_sp8_h2d_installed: bool = False
        self.streamed_sp8_weight_copy_fingerprint: Optional[str] = None

    def update_admission_state(
        self,
        *,
        live: Any = _UNSET,
        selection: Any = _UNSET,
        state: Any = _UNSET,
        totals: Any = _UNSET,
        progress_guard: Any = _UNSET,
        reservation_outcome: Any = _UNSET,
    ) -> None:
        if live is not _UNSET:
            self.admission_live = bool(live)
        if selection is not _UNSET:
            self.admission_selection = selection
        if state is not _UNSET:
            self.admission_state = state
        if totals is not _UNSET:
            self.admission_totals = totals
        if progress_guard is not _UNSET:
            self.progress_guard = progress_guard
        if reservation_outcome is not _UNSET:
            self.reservation_outcome = reservation_outcome

    def update_pool_state(
        self,
        *,
        pool_base: Any = _UNSET,
        pool_group_waves: Any = _UNSET,
        pool_layout_cache: Any = _UNSET,
        pool_page_budget: Any = _UNSET,
        pool_state_slots: Any = _UNSET,
        pool_wave: Any = _UNSET,
        prefix_kv_budget_bytes: Any = _UNSET,
    ) -> None:
        if pool_base is not _UNSET:
            self.pool_base = pool_base
        if pool_group_waves is not _UNSET:
            self.pool_group_waves = dict(pool_group_waves) if pool_group_waves else {}
        if pool_layout_cache is not _UNSET:
            self.pool_layout_cache = pool_layout_cache
        if pool_page_budget is not _UNSET:
            self.pool_page_budget = (
                None if pool_page_budget is None else int(pool_page_budget)
            )
        if pool_state_slots is not _UNSET:
            self.pool_state_slots = (
                None if pool_state_slots is None else int(pool_state_slots)
            )
        if pool_wave is not _UNSET:
            self.pool_wave = pool_wave
        if prefix_kv_budget_bytes is not _UNSET:
            self.prefix_kv_budget_bytes = (
                None
                if prefix_kv_budget_bytes is None
                else int(prefix_kv_budget_bytes)
            )

    def clear_pool_wave(self) -> None:
        self.pool_wave = None
        self.pool_group_waves = {}

    def record_wave(
        self,
        *,
        wave_ordinal: Optional[int] = None,
        wave_uuids: Optional[List[str]] = None,
        wave_debug: Optional[Dict[str, Any]] = None,
    ) -> None:
        if wave_ordinal is not None:
            self.wave_ordinal = int(wave_ordinal)
        if wave_uuids is not None:
            self.wave_uuids = list(wave_uuids)
        if wave_debug is not None:
            self.wave_debug = dict(wave_debug)

    def set_global_passes(self, passes: Optional[int]) -> None:
        self.global_passes = None if passes is None else int(passes)

    def increment_global_passes(self) -> int:
        self.global_passes = (0 if self.global_passes is None else self.global_passes) + 1
        return self.global_passes

    def update_binding_caps(self, caps: Dict[str, int]) -> None:
        self.binding_cap_counts = dict(caps)

    def set_streamed_sp8_fingerprint(self, installed: bool, fingerprint: Optional[str]) -> None:
        self.streamed_sp8_h2d_installed = bool(installed)
        self.streamed_sp8_weight_copy_fingerprint = fingerprint
