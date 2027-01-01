"""CPU draft-depth decisions using retired acceptance and active concurrency."""

from __future__ import annotations

from batchgen.contracts.spec_algorithm import SpecCapability

MODULE_CONTRACT = {
    "purpose": "Choose draft depth from concurrency and an EMA of retired acceptance.",
    "state_lifetime": "phase",
    "owned_mutable_state": (
        "AdaptiveSpecSchedulingPolicy.acceptance_ema",
        "AdaptiveSpecSchedulingPolicy.active_count",
        "AdaptiveSpecSchedulingPolicy._last_decision_step",
        "AdaptiveSpecSchedulingPolicy._last_retired_step",
        "AdaptiveSpecSchedulingPolicy._last_probe_step",
    ),
    "allowed_collaborators": ("batchgen.contracts.spec_algorithm",),
}


class AdaptiveSpecSchedulingPolicy:
    """O(1) decision and EMA state; consume each supplied retired count once.

    Above the shoulder, divide K by the number of shoulder-sized groups.
    At disable_concurrency select K=0. Low acceptance disables speculation
    until a drain transition or periodic probe; K=0 observations never poison
    the EMA because they contain no draft trials. Counts include the bonus.
    """

    def __init__(
        self,
        *,
        concurrency_shoulder=32,
        disable_concurrency=128,
        acceptance_threshold=0.5,
        ema_alpha=0.25,
        probe_interval=8,
    ):
        if (
            type(concurrency_shoulder) is not int
            or concurrency_shoulder < 1
            or type(disable_concurrency) is not int
            or disable_concurrency <= concurrency_shoulder
            or type(probe_interval) is not int
            or probe_interval < 1
        ):
            raise ValueError("invalid concurrency limits or probe interval")
        if not 0 <= acceptance_threshold <= 1 or not 0 < ema_alpha <= 1:
            raise ValueError("invalid acceptance threshold or EMA alpha")
        self.concurrency_shoulder = concurrency_shoulder
        self.disable_concurrency = disable_concurrency
        self.acceptance_threshold = acceptance_threshold
        self.ema_alpha = ema_alpha
        self.probe_interval = probe_interval
        self.acceptance_ema = 1.0
        self.active_count = 0
        self._last_decision_step = -1
        self._last_retired_step = -1
        self._last_probe_step = -probe_interval

    def decide_draft_k(
        self, step_id: int, active_count: int, capability: SpecCapability
    ) -> int:
        if type(step_id) is not int or step_id <= self._last_decision_step:
            raise ValueError("policy step ids must increase")
        if type(active_count) is not int or active_count < 0:
            raise ValueError("active_count must be non-negative")
        if not isinstance(capability, SpecCapability):
            raise TypeError("policy requires SpecCapability")
        draining = (
            0 < active_count < self.active_count
            and active_count <= self.concurrency_shoulder
        )
        self.active_count = active_count
        self._last_decision_step = step_id
        if active_count == 0 or (
            not capability.fixed_verify_width
            and active_count >= self.disable_concurrency
        ):
            return 0
        if (
            self.acceptance_ema < self.acceptance_threshold
            and not draining
            and step_id - self._last_probe_step < self.probe_interval
        ):
            return 0
        if capability.fixed_verify_width:
            draft_k = capability.max_draft_k
        else:
            groups = (
                active_count + self.concurrency_shoulder - 1
            ) // self.concurrency_shoulder
            draft_k = capability.max_draft_k // groups
        if draft_k:
            self._last_probe_step = step_id
        return draft_k

    def on_step_retired(
        self, step_id: int, draft_k: int, accepted_counts: tuple[int, ...]
    ) -> None:
        if type(step_id) is not int or step_id <= self._last_retired_step:
            raise ValueError("retired policy step ids must increase")
        if type(draft_k) is not int or draft_k < 0:
            raise ValueError("draft_k must be non-negative")
        if not isinstance(accepted_counts, tuple) or any(
            type(c) is not int or not 0 <= c <= draft_k + 1
            for c in accepted_counts
        ):
            raise ValueError("invalid retired acceptance counts")
        self._last_retired_step = step_id
        active = sum(c > 0 for c in accepted_counts)
        if draft_k and active:
            acceptance = sum(max(0, c - 1) for c in accepted_counts) / (
                active * draft_k
            )
            self.acceptance_ema += self.ema_alpha * (
                acceptance - self.acceptance_ema
            )
