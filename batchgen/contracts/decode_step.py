"""Device-independent contracts for planning, launching and retiring decode steps.

All row metadata is keyed by both sequence identity and row epoch. Device handles
are opaque: constructing or validating a contract never reads a device value.

Responsibility: Define the exchange between a scheduler and a step executor.
Owns: Step plans, control flags and admission invariants.
Depends on: Python dataclasses, enums and typing.
Out of scope: Device allocation and model execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from typing import Any, Protocol, Sequence, runtime_checkable

MODULE_CONTRACT = {
    "purpose": "Define immutable per-step decode plans, outcomes, control consensus and exact page accounting.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}


LEGACY_DECODE_SCHEDULE_ERROR_CODE = "legacy_decode_schedule_deprecated"
LEGACY_DECODE_SCHEDULE_MESSAGE = (
    "The legacy page-buffer/interval decode schedule is removed. "
    "Remove this option; vanilla and speculative decoding both use the "
    "per-step overlapped scheduler with exact next-write page admission."
)
LEGACY_DECODE_OPTIONS = (
    "decode_schedule",
    "initial_gpu_page_buffer",
    "extension_gpu_page_buffer",
    "decision_frequency_pages",
)


class LegacyDecodeScheduleDeprecated(ValueError):
    """Raised before startup when a removed scheduler option is supplied."""

    def __init__(self, option: str) -> None:
        super().__init__(f"{option}: {LEGACY_DECODE_SCHEDULE_MESSAGE}")
        self.code = LEGACY_DECODE_SCHEDULE_ERROR_CODE


def reject_legacy_decode_options(options) -> None:
    """Refuse explicitly supplied legacy values, including zero and false."""
    for name in LEGACY_DECODE_OPTIONS:
        if getattr(options, name, None) is not None:
            raise LegacyDecodeScheduleDeprecated(f"--{name.replace('_', '-')}")


def _nonnegative(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def required_new_logical_pages(
    write_right_endpoint: int, mapped_logical_pages: int, page_size: int
) -> int:
    """Additional pages for an exclusive write endpoint, independently per pool.

    The caller includes in-flight advance in the endpoint and clamps it only
    when the backend guarantees that writes are bounded by the token budget.
    An aligned context still needs a new page for the next token.
    """
    _nonnegative("write_right_endpoint", write_right_endpoint)
    _nonnegative("mapped_logical_pages", mapped_logical_pages)
    _nonnegative("page_size", page_size)
    if page_size == 0:
        raise ValueError("page_size must be positive")
    return max(
        0, (write_right_endpoint + page_size - 1) // page_size - mapped_logical_pages
    )


def clamped_verify_write_width(
    draft_k: int, ctx_len: int, kv_token_budget: int
) -> int:
    """Maximum verify writes including the bonus token; zero for exhausted rows."""
    _nonnegative("draft_k", draft_k)
    _nonnegative("ctx_len", ctx_len)
    _nonnegative("kv_token_budget", kv_token_budget)
    return max(0, min(draft_k + 1, kv_token_budget - ctx_len))


def load_admission_headroom_pages(
    active_rows: int,
    max_step_tokens: int,
    page_size: int,
) -> int:
    """Exact spare GPU KV pages required so coalesced lookahead affords horizon >= 1.

    When expected per-step page crossings reach >= 1 page
    (active_rows * max_step_tokens >= page_size), ``_coalesced_pages`` allocates
    from ``ceil(spare / 2)``, so preserving ``2 * active_rows`` spare pages
    before loading candidates guarantees horizon >= 1 for every active row and
    prevents per-step ON_HOLD eviction/reload ping-pong.
    """
    if active_rows <= 0 or max_step_tokens <= 0 or page_size <= 0:
        return 0
    if active_rows * max_step_tokens < page_size:
        return 0
    return 2 * active_rows


@dataclass(frozen=True)
class DecodeAdmissionConfig:
    """Exact target-pool page units; draft charge is supplied by its provider.

    Initial loads reserve H extra pages. Extensions cover H additional steps;
    with step width <= page size this reserves at most one crossing page.
    Both reservations stop at the sequence's token budget.
    """

    page_size: int
    max_step_tokens: int = 1
    crossing_reserve_pages: int = 0
    draft_kv_pages_per_seq: int = 0

    def __post_init__(self) -> None:
        for name in ("page_size", "max_step_tokens", "crossing_reserve_pages", "draft_kv_pages_per_seq"):
            _nonnegative(name, getattr(self, name))
        if self.page_size == 0 or self.max_step_tokens == 0:
            raise ValueError("page_size and max_step_tokens must be positive")
        if self.crossing_reserve_pages not in (0, 1):
            raise ValueError("crossing_reserve_pages must be 0 or 1")

    def initial_pages(self, ctx: int, kv_token_budget: int) -> int:
        _nonnegative("ctx", ctx)
        _nonnegative("kv_token_budget", kv_token_budget)
        required = required_new_logical_pages(
            min(ctx + self.max_step_tokens, kv_token_budget), 0, self.page_size
        )
        return min(
            required + self.crossing_reserve_pages,
            required_new_logical_pages(kv_token_budget, 0, self.page_size),
        )

    def additional_pages(self, ctx_upper: int, mapped: int, kv_token_budget: int) -> int:
        _nonnegative("ctx_upper", ctx_upper)
        _nonnegative("kv_token_budget", kv_token_budget)
        endpoint = min(ctx_upper + self.max_step_tokens, kv_token_budget)
        required = required_new_logical_pages(endpoint, 0, self.page_size)
        # Only reserve a crossing reached by the next step, at most H pages.
        horizon = min(endpoint + self.max_step_tokens, kv_token_budget)
        crossing = min(
            self.crossing_reserve_pages,
            required_new_logical_pages(horizon, required, self.page_size),
        )
        return required_new_logical_pages(
            (required + crossing) * self.page_size, mapped, self.page_size
        )


class SequenceLifecycleObserver(Protocol):
    """Allocator lifecycle notifications, using stable global sequence ids.

    Resumed means host-to-device integration has committed, not copy launch.
    The composition root adapts these ids to any algorithm-specific views.
    """

    def on_sequences_finished(self, ids: Sequence[int]) -> None: ...
    def on_sequences_evicted(self, ids: Sequence[int]) -> None: ...
    def on_sequences_resumed(self, ids: Sequence[int]) -> None: ...


def _validate_rows(
    batch_key: tuple[int, ...], row_epochs: tuple[int, ...]
) -> None:
    if not isinstance(batch_key, tuple) or not isinstance(row_epochs, tuple):
        raise ValueError("batch_key and row_epochs must be immutable tuples")
    if len(batch_key) != len(row_epochs) or len(set(batch_key)) != len(
        batch_key
    ):
        raise ValueError("row epochs must match unique sequence identities")
    for value in batch_key + row_epochs:
        _nonnegative("row identity/epoch", value)


@dataclass(frozen=True)
class DecodeStepPlan:
    """Exact bounds for one launch, including empty-rank launches.

    ``batch_key`` is the ordered sequence-id tuple, not merely the row count.
    ``ctx_upper`` includes all unretired in-flight advances (d * S_prev).
    A backend that cannot clamp tail writes must set clamp_verify_to_budget
    false and reserve the full endpoint in both GPU and host pools. Host
    runway must be present before launch; rejected drafts never become durable.
    """

    step_id: int
    draft_k: int
    step_advance_cap: int
    verify_write_width_cap: int
    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    ctx_upper: tuple[int, ...]
    kv_token_budgets: tuple[int, ...]
    host_token_capacities: tuple[int, ...]
    lookahead_depth: int = 1
    clamp_verify_to_budget: bool = True

    def __post_init__(self) -> None:
        for name in (
            "step_id",
            "draft_k",
            "lookahead_depth",
            "step_advance_cap",
            "verify_write_width_cap",
        ):
            _nonnegative(name, getattr(self, name))
        if type(self.clamp_verify_to_budget) is not bool:
            raise ValueError("clamp_verify_to_budget must be a boolean")
        if (
            not 1
            <= self.step_advance_cap
            <= self.verify_write_width_cap
            <= self.draft_k + 1
        ):
            raise ValueError(
                "advance/write caps must satisfy 1 <= advance <= write <= K+1"
            )
        _validate_rows(self.batch_key, self.row_epochs)
        for name in ("ctx_upper", "kv_token_budgets", "host_token_capacities"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or len(values) != len(
                self.batch_key
            ):
                raise ValueError(
                    f"{name} must be a tuple with one entry per row"
                )
            for value in values:
                _nonnegative(name, value)
        if any(
            cap < end
            for cap, end in zip(
                self.host_token_capacities, self.write_right_endpoints
            )
        ):
            raise ValueError(
                "host token capacity must cover every write endpoint before launch"
            )

    @property
    def write_right_endpoints(self) -> tuple[int, ...]:
        return tuple(
            min(ctx + self.verify_write_width_cap, budget)
            if self.clamp_verify_to_budget
            else ctx + self.verify_write_width_cap
            for ctx, budget in zip(self.ctx_upper, self.kv_token_budgets)
        )


@dataclass(frozen=True)
class DecodeStepOutcome:
    """Opaque async launch state plus optional, already-retired CPU readback.

    Counts include the bonus token and exclude rejected or post-EOS tokens.
    None means readback has not retired; () is a retired empty rank. Logical
    completion alone never permits physical reclamation: the last forward and
    every primary/auxiliary offload event must retire first. Tags identify those
    events; their presence does not assert completion or trigger a host wait.
    """

    step_id: int
    batch_key: tuple[int, ...]
    row_epochs: tuple[int, ...]
    forward_handle: Any = None
    readback_handle: Any = None
    device_tokens: Any = None
    device_token_counts: Any = None
    device_completion_flags: Any = None
    retired_token_counts: tuple[int, ...] | None = None
    completion_flags: tuple[bool, ...] | None = None
    primary_offload_event_tags: tuple[str, ...] = ()
    auxiliary_offload_event_tags: tuple[str, ...] = ()
    # Accepted-only copies need retired CPU counts. Such executors register
    # their offload events during harvest, never an empty launch-time fence.
    offload_on_retirement: bool = False

    def __post_init__(self) -> None:
        _nonnegative("step_id", self.step_id)
        _validate_rows(self.batch_key, self.row_epochs)
        if type(self.offload_on_retirement) is not bool:
            raise ValueError("offload_on_retirement must be boolean")
        for tags in (
            self.primary_offload_event_tags,
            self.auxiliary_offload_event_tags,
        ):
            if not isinstance(tags, tuple) or any(
                not isinstance(tag, str) for tag in tags
            ):
                raise ValueError(
                    "offload event tags must be an immutable tuple of strings"
                )
        if (self.retired_token_counts is None) != (
            self.completion_flags is None
        ):
            raise ValueError(
                "retired counts and completion flags must arrive together"
            )
        if self.retired_token_counts is not None:
            for values in (self.retired_token_counts, self.completion_flags):
                if not isinstance(values, tuple) or len(values) != len(
                    self.batch_key
                ):
                    raise ValueError(
                        "retired readback must contain one entry per row"
                    )
            for count in self.retired_token_counts:
                _nonnegative("retired token count", count)
            if any(type(flag) is not bool for flag in self.completion_flags):
                raise ValueError("completion flags must be booleans")

    def validate_for(self, plan: DecodeStepPlan) -> None:
        if (self.step_id, self.batch_key, self.row_epochs) != (
            plan.step_id,
            plan.batch_key,
            plan.row_epochs,
        ):
            raise ValueError(
                "outcome does not match the launch step and row identities"
            )
        if self.retired_token_counts is not None and any(
            count > plan.step_advance_cap for count in self.retired_token_counts
        ):
            raise ValueError("retired advance exceeds the launch cap")


class StepActionFlags(IntFlag):
    NONE = 0
    ANY_COMPACT_OR_LOAD_READY = 1 << 0
    ANY_GPU_SHORTFALL = 1 << 1
    ANY_HOST_GROWTH_DUE = 1 << 2
    ANY_LOAD_LAUNCH_CANDIDATE = 1 << 3
    PHASE_INTERRUPT_REQUESTED = 1 << 4
    ANY_OFFLOAD_OR_ALLOC_ERROR = 1 << 5
    ANY_COMPLETIONS = 1 << 6
    SPECULATIVE_DECODE = 1 << 7


# Payload delivery and executor capability do not change membership.
STEP_BOUNDARY_ACTIONS = StepActionFlags(63)


# Every rank, including an empty rank, enters the vote once for every step.
# On the coordinated path these stages run in this exact order (local no-ops
# still participate in the same collectives). Membership changes synchronize
# MoE counts as B_r * verify width. Allocation preflight/commit and load-holder
# readiness must agree within each replicated group before another forward.
STEP_CONTROL_ORDER = (
    "vote",
    "reclaim_completed",
    "host_growth_and_eviction",
    "gpu_eviction_and_extension",
    "load_integration",
    "load_launch",
    "phase_exit",
)

STEP_CONTROL_VOTE_WORDS = 9


def _validate_control(
    step_id: int,
    action_flags: int,
    admit_count: int,
    evict_count: int,
    compact_flag: bool,
) -> None:
    for name, value in (
        ("step_id", step_id),
        ("action_flags", action_flags),
        ("admit_count", admit_count),
        ("evict_count", evict_count),
    ):
        _nonnegative(name, value)
        if value >= 1 << 63:
            raise ValueError(f"{name} must fit signed int64")
    if action_flags & ~255:
        raise ValueError("unknown step action flags")
    if type(compact_flag) is not bool:
        raise ValueError("compact_flag must be a boolean")
    if not action_flags & STEP_BOUNDARY_ACTIONS and (admit_count or evict_count or compact_flag):
        raise ValueError("membership changes require a coordinated step")


@dataclass(frozen=True)
class StepControlVote:
    """One rank's fixed 9-int64 (72-byte) vote; flags reduce by bitwise OR.

    Wire order: flags, step, active rows, ready-holder mask, TP checksum,
    proposed admissions, proposed evictions, compaction, proposed draft depth.
    Draft depths reduce by minimum; empty speculative ranks propose the
    configured maximum and vanilla ranks propose zero. Counts are proposals,
    never blindly summed over replicated ranks. A non-holder contributes zero
    to the ready-holder mask; all readiness requires the explicit expected
    holder mask, including both pools. An empty rank uses zero local counts
    and still reports errors/interrupts. Step ids and TP checksums are checked
    for agreement, not summed. The transport is intentionally unspecified.
    """

    step_id: int
    action_flags: StepActionFlags = StepActionFlags.NONE
    local_active_count: int = 0
    load_ready_mask: int = 0
    tp_checksum: int = 0
    admit_count: int = 0
    evict_count: int = 0
    compact_flag: bool = False
    proposed_draft_k: int = 0

    def __post_init__(self) -> None:
        _validate_control(
            self.step_id,
            self.action_flags,
            self.admit_count,
            self.evict_count,
            self.compact_flag,
        )
        for word in self.to_words():
            _nonnegative("vote word", word)
            if word >= 1 << 63:
                raise ValueError("vote words must fit signed int64")

    def to_words(self) -> tuple[int, ...]:
        return (
            int(self.action_flags),
            self.step_id,
            self.local_active_count,
            self.load_ready_mask,
            self.tp_checksum,
            self.admit_count,
            self.evict_count,
            int(self.compact_flag),
            self.proposed_draft_k,
        )

    @classmethod
    def from_words(cls, words: Sequence[int]) -> StepControlVote:
        if len(words) != STEP_CONTROL_VOTE_WORDS or words[7] not in (0, 1):
            raise ValueError(
                "a vote requires nine int64 words and a boolean compact word"
            )
        for word in words:
            _nonnegative("vote word", word)
        return cls(
            words[1],
            StepActionFlags(words[0]),
            words[2],
            words[3],
            words[4],
            words[5],
            words[6],
            bool(words[7]),
            words[8],
        )

    def validate_after(self, previous_step_id: int) -> None:
        if self.step_id <= previous_step_id:
            raise ValueError("step ids must increase monotonically")


@dataclass(frozen=True)
class StepControlCommit:
    """Agreed step decision, validated before entering control collectives.

    The caller supplies one vote per world rank, including empty ranks. The
    exact OR of their flags is preserved. An error dominates every other action:
    all ranks abort together before the next forward/collective; no admissions,
    evictions or compaction may be committed. Unexpected post-preflight allocator
    failures must latch the error bit at the commit boundary, never continue.
    """

    step_id: int
    action_flags: StepActionFlags = StepActionFlags.NONE
    admit_count: int = 0
    evict_count: int = 0
    compact_flag: bool = False
    collective_order: tuple[str, ...] = STEP_CONTROL_ORDER
    agreed_draft_k: int = 0

    def __post_init__(self) -> None:
        _validate_control(
            self.step_id,
            self.action_flags,
            self.admit_count,
            self.evict_count,
            self.compact_flag,
        )
        if self.collective_order != STEP_CONTROL_ORDER:
            raise ValueError(
                "step control must use the fixed collective ordering"
            )
        _nonnegative("agreed_draft_k", self.agreed_draft_k)
        if self.agreed_draft_k >= 1 << 63:
            raise ValueError("agreed_draft_k must fit signed int64")
        if self.must_abort and (
            self.admit_count or self.evict_count or self.compact_flag
        ):
            raise ValueError(
                "an error commit must abort without membership changes"
            )

    @property
    def must_abort(self) -> bool:
        return bool(
            self.action_flags & StepActionFlags.ANY_OFFLOAD_OR_ALLOC_ERROR
        )

    def validate_votes(
        self, votes: Sequence[StepControlVote], *, previous_step_id: int
    ) -> None:
        if not votes:
            raise ValueError(
                "a commit requires votes, including from empty ranks"
            )
        flags = StepActionFlags.NONE
        speculative = bool(votes[0].action_flags & StepActionFlags.SPECULATIVE_DECODE)
        for vote in votes:
            vote.validate_after(previous_step_id)
            if vote.step_id != self.step_id:
                raise ValueError("all ranks must vote for the committed step")
            if bool(vote.action_flags & StepActionFlags.SPECULATIVE_DECODE) != speculative:
                raise ValueError("heterogeneous speculative executor state across ranks")
            flags |= vote.action_flags
        if flags != self.action_flags:
            raise ValueError(
                "commit must preserve all vote flags, including errors"
            )
        if self.agreed_draft_k != min(vote.proposed_draft_k for vote in votes):
            raise ValueError("commit draft depth must be the minimum of all votes")


@runtime_checkable
class DecodeStepExecutor(Protocol):
    """Backend seam; launch/gather never wait for device values on the CPU."""

    def prepare_step(self, plan: DecodeStepPlan) -> Any: ...
    def launch_step(
        self, plan: DecodeStepPlan, prepared: Any
    ) -> DecodeStepOutcome: ...
    def harvest_retired_step(
        self, outcome: DecodeStepOutcome
    ) -> DecodeStepOutcome | None: ...
    def gather_compact_state(
        self,
        permutation: Any,
        *,
        batch_key: tuple[int, ...],
        row_epochs: tuple[int, ...],
    ) -> Any: ...


@runtime_checkable
class StepSchedulingPolicy(Protocol):
    """CPU policy runs while the previous device step is in progress."""

    def decide_next_step(self, step_id: int, state: Any) -> DecodeStepPlan: ...
    def on_step_retired(self, outcome: DecodeStepOutcome) -> None: ...
