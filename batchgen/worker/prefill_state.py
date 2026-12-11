"""Owned prefill wave, admission selection, pool, and binding runtime state.

``PrefillRuntimeState`` exclusively owns the 18 prefill wave, admission, and pool
fields formerly scattered on ``BatchGenWorker``. It is a phase-lifetime state owner
collaborating with prefill engines and admission policies.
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
        "PrefillRuntimeState.pool_layout_cache",
        "PrefillRuntimeState.pool_page_budget",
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
        "pool_layout_cache",
        "pool_page_budget",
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

    def __init__(self) -> None:
        self.admission_live: Optional[Any] = None
        self.admission_selection: Optional[Any] = None
        self.admission_state: Optional[Any] = None
        self.admission_totals: Optional[Any] = None
        self.progress_guard: Optional[Any] = None
        self.reservation_outcome: Optional[Any] = None

        self.pool_base: Optional[Any] = None
        self.pool_layout_cache: Optional[Any] = None
        self.pool_page_budget: int = 0
        self.pool_wave: Optional[Any] = None
        self.prefix_kv_budget_bytes: int = 0

        self.wave_debug: Dict[str, Any] = {}
        self.wave_ordinal: int = 0
        self.wave_uuids: List[str] = []
        self.global_passes: int = 0
        self.binding_cap_counts: Dict[str, int] = {}

        self.streamed_sp8_h2d_installed: bool = False
        self.streamed_sp8_weight_copy_fingerprint: Optional[str] = None

    def update_admission_state(
        self,
        *,
        live: Optional[Any] = None,
        selection: Optional[Any] = None,
        state: Optional[Any] = None,
        totals: Optional[Any] = None,
        progress_guard: Optional[Any] = None,
        reservation_outcome: Optional[Any] = None,
    ) -> None:
        if live is not None:
            self.admission_live = live
        if selection is not None:
            self.admission_selection = selection
        if state is not None:
            self.admission_state = state
        if totals is not None:
            self.admission_totals = totals
        if progress_guard is not None:
            self.progress_guard = progress_guard
        if reservation_outcome is not None:
            self.reservation_outcome = reservation_outcome

    def update_pool_state(
        self,
        *,
        pool_base: Optional[Any] = None,
        pool_layout_cache: Optional[Any] = None,
        pool_page_budget: Optional[int] = None,
        pool_wave: Optional[Any] = None,
        prefix_kv_budget_bytes: Optional[int] = None,
    ) -> None:
        if pool_base is not None:
            self.pool_base = pool_base
        if pool_layout_cache is not None:
            self.pool_layout_cache = pool_layout_cache
        if pool_page_budget is not None:
            self.pool_page_budget = int(pool_page_budget)
        if pool_wave is not None:
            self.pool_wave = pool_wave
        if prefix_kv_budget_bytes is not None:
            self.prefix_kv_budget_bytes = int(prefix_kv_budget_bytes)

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

    def increment_global_passes(self) -> int:
        self.global_passes += 1
        return self.global_passes

    def update_binding_caps(self, caps: Dict[str, int]) -> None:
        self.binding_cap_counts = dict(caps)

    def set_streamed_sp8_fingerprint(self, installed: bool, fingerprint: Optional[str]) -> None:
        self.streamed_sp8_h2d_installed = bool(installed)
        self.streamed_sp8_weight_copy_fingerprint = fingerprint
