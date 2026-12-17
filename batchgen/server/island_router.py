"""Plan inter-island admission using receipt-time groups and server commitments."""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "Route priority-ordered prefix groups across fixed-capacity worker islands.",
    "state_lifetime": "process",
    "owned_mutable_state": ("IslandRouter._affinity",),
    "allowed_collaborators": ("batchgen.server.intake_pool",),
}

from collections import OrderedDict
from collections.abc import Sequence
from itertools import groupby
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from batchgen.server.intake_pool import IntakeEntry


class IslandRouter:
    """Level 1 only. Worker eviction is asynchronous, so affinity never proves a hit."""

    def __init__(
        self,
        *,
        imbalance_ratio: float = 1.25,
        min_wave_tokens: int = 4096,
        max_hints: int = 65536,
    ) -> None:
        if not isfinite(imbalance_ratio) or imbalance_ratio < 1:
            raise ValueError("imbalance_ratio must be finite and >= 1")
        if min_wave_tokens < 0 or max_hints < 1:
            raise ValueError(
                "expected non-negative min_wave_tokens and positive max_hints"
            )
        self.imbalance_ratio = imbalance_ratio
        self.min_wave_tokens = min_wave_tokens
        self.max_hints = max_hints
        self._affinity: OrderedDict[int, int] = OrderedDict()

    def record(self, entry: IntakeEntry, island_id: int) -> None:
        """Publish a hint only after the scheduler sends the admission."""
        key = entry.prefix_block_hash
        if key is not None:
            self._affinity[key] = island_id
            self._affinity.move_to_end(key)
            if len(self._affinity) > self.max_hints:
                self._affinity.popitem(last=False)

    def route(
        self,
        entries: Sequence[IntakeEntry],
        available_slots: Sequence[int],
        committed_prompt_tokens: Sequence[int],
    ) -> list[tuple[int, IntakeEntry]]:
        """Plan a drained batch without mutating the scheduler's accounting."""
        slots = list(available_slots)
        loads = list(committed_prompt_tokens)
        if (
            not slots
            or len(slots) != len(loads)
            or min(slots) < 0
            or min(loads) < 0
        ):
            raise ValueError(
                "expected non-negative slots and token counts for each island"
            )
        if len(entries) > sum(slots):
            raise ValueError(
                "drained more requests than available island slots"
            )

        # Intake already made each group contiguous. Use largest total prompt
        # cost first within a priority tier, retaining FIFO order on ties.
        groups = [
            list(group)
            for _, group in groupby(
                entries, key=lambda e: (e.priority, e.prefix_block_hash)
            )
        ]
        groups.sort(
            key=lambda g: (
                -g[0].priority,
                -sum(len(e.raw_request["input_ids"]) for e in g),
            )
        )
        plan = []
        for group in groups:
            key = group[0].prefix_block_hash
            if key is None:
                # Ungrouped entries carry no shared-prefix affinity: strictly
                # assign each entry to the least-loaded island without stickiness.
                for entry in group:
                    target = min(
                        (i for i, free in enumerate(slots) if free),
                        key=loads.__getitem__,
                    )
                    plan.append((target, entry))
                    slots[target] -= 1
                    loads[target] += len(entry.raw_request["input_ids"])
                continue
            preferred = self._affinity.get(key)
            for entry in group:
                cap = self.imbalance_ratio * min(loads) + self.min_wave_tokens
                if (
                    preferred is None
                    or preferred >= len(slots)
                    or not slots[preferred]
                    or loads[preferred] > cap
                ):
                    preferred = min(
                        (i for i, free in enumerate(slots) if free),
                        key=loads.__getitem__,
                    )
                plan.append((preferred, entry))
                slots[preferred] -= 1
                loads[preferred] += len(entry.raw_request["input_ids"])
        return plan


def startup_transient_contract(raw):
    """Extract structural startup-transient contract for cross-island equality.

    Live CUDA counters (allocator_gib, external_gib, retained_gib) vary by a
    few MiB across physical GPUs/islands. Islands must still agree on flavor,
    seam, padding_bsz, and availability, with finite non-negative measured
    counters when available.
    """
    if not isinstance(raw, (list, tuple)):
        return raw
    contract = []
    for entry in raw:
        if not isinstance(entry, dict):
            contract.append(entry)
            continue
        unavailable = entry.get("unavailable")
        if unavailable is None and ("allocator_gib" in entry or "external_gib" in entry):
            for key in ("allocator_gib", "external_gib", "retained_gib"):
                val = entry.get(key)
                if val is not None and (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or val < 0
                    or not isfinite(val)
                ):
                    raise ValueError(f"invalid startup_transient {key}={val!r}")
        contract.append((
            entry.get("flavor"),
            entry.get("seam"),
            entry.get("padding_bsz"),
            unavailable,
        ))
    return tuple(contract)
