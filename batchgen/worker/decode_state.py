"""Rank-local decode state for one round.

Responsibility: Track rank-local batch dimensions, replay metadata and progress for a decode round.
Owns: Counters, rank counts, staging buffers and event, logprob histories and profile state.
Depends on: Step counters, token histories and caller-provided staging data.
Out of scope: Executing model forwards or performing rank collectives.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own the rank-local round-scoped decode counters, active batch sizing, "
        "rank sync widths, replay metadata, and staging buffers."
    ),
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DecodeRuntimeState.boundary_count",
        "DecodeRuntimeState.boundary_transport",
        "DecodeRuntimeState.control_transport",
        "DecodeRuntimeState.completion_delivery",
        "DecodeRuntimeState.step_scheduler",
        "DecodeRuntimeState.cumulative_boundary_ms",
        "DecodeRuntimeState.cumulative_decode_boundaries",
        "DecodeRuntimeState.cumulative_decode_iterations",
        "DecodeRuntimeState.cumulative_forward_ms",
        "DecodeRuntimeState.step_counters",
        "DecodeRuntimeState.timing_logged",
        "DecodeRuntimeState.logged_sampling",
        "DecodeRuntimeState.batch_logprobs",
        "DecodeRuntimeState.current_decode_local_batch_size",
        "DecodeRuntimeState.current_decode_max_rank_batch_size",
        "DecodeRuntimeState.current_decode_rank_token_counts",
        "DecodeRuntimeState.decode_all_rank_counts",
        "DecodeRuntimeState.decode_local_count_tensor",
        "DecodeRuntimeState.decode_group_idx",
        "DecodeRuntimeState.group_uuids",
        "DecodeRuntimeState.decode_tokens_unread",
        "DecodeRuntimeState.decode_cache_seqlens_cpu_staging",
        "DecodeRuntimeState.decode_cache_seqlens_i32",
        "DecodeRuntimeState.decode_position_ids_i64",
        "DecodeRuntimeState.decode_metadata_batch_key",
        "DecodeRuntimeState.decode_metadata_cpu_seqlens",
        "DecodeRuntimeState.decode_metadata_staging_event",
        "DecodeRuntimeState.decode_profile_capture",
    ),
    "allowed_collaborators": (
        "batchgen.eventlog.counters",
        "batchgen.worker.token_logprobs",
    ),
}

from typing import TYPE_CHECKING, Any, Dict, Iterable, Optional

if TYPE_CHECKING:
    from torch import Tensor

    from batchgen.eventlog.counters import StepCounters
    from batchgen.worker.token_logprobs import TokenLogprobHistory

_UNSET: Any = object()


class DecodeRuntimeState:
    """Single authority for rank-local round-scoped decode loop state.

    Partial updates take keyword arguments defaulting to ``_UNSET`` so a caller
    can write any value, ``None`` included, and leaves the other fields as
    they were. Values are stored as given; the decode loop relies on their
    concrete types (a ``set`` of group UUIDs, a device count tensor).
    """

    __slots__ = (
        "boundary_transport",
        "control_transport",
        "completion_delivery",
        "step_scheduler",
        "boundary_count",
        "cumulative_boundary_ms",
        "cumulative_decode_boundaries",
        "cumulative_decode_iterations",
        "cumulative_forward_ms",
        "step_counters",
        "timing_logged",
        "logged_sampling",
        "batch_logprobs",
        "current_decode_local_batch_size",
        "current_decode_max_rank_batch_size",
        "current_decode_rank_token_counts",
        "decode_all_rank_counts",
        "decode_local_count_tensor",
        "decode_group_idx",
        "group_uuids",
        "decode_tokens_unread",
        "decode_cache_seqlens_cpu_staging",
        "decode_cache_seqlens_i32",
        "decode_position_ids_i64",
        "decode_metadata_batch_key",
        "decode_metadata_cpu_seqlens",
        "decode_metadata_staging_event",
        "decode_profile_capture",
    )

    def __init__(self) -> None:
        self.boundary_transport = None
        self.control_transport = None
        self.completion_delivery = None
        self.step_scheduler = None
        # Page-boundary count, for periodic diagnostic logging.
        self.boundary_count: int = 0
        # Cumulative decode counters persist across prefill/decode switches.
        self.cumulative_boundary_ms: float = 0.0
        self.cumulative_decode_boundaries: int = 0
        self.cumulative_decode_iterations: int = 0
        self.cumulative_forward_ms: float = 0.0
        # The last decode round's step counters (None before the first round).
        self.step_counters: Optional[StepCounters] = None
        self.timing_logged: bool = False
        # Whether the sampling mode was logged for this batch.
        self.logged_sampling: bool = False
        # Per-sequence logprob histories, allocated on the first opt-in.
        self.batch_logprobs: Optional[Dict[str, TokenLogprobHistory]] = None

        self.current_decode_local_batch_size: int = 0
        self.current_decode_max_rank_batch_size: int = 0
        self.current_decode_rank_token_counts: Optional[Any] = None
        self.decode_all_rank_counts: Optional[Any] = None
        self.decode_local_count_tensor: Optional[Any] = None
        self.decode_group_idx: int = 0
        self.group_uuids: Any = set()
        # True while a decode step's sampled tokens are launched but unread
        # (deferred readback); host-token consumers fail loud on it.
        self.decode_tokens_unread: bool = False

        self.decode_cache_seqlens_cpu_staging: Optional[Any] = None
        self.decode_cache_seqlens_i32: Optional[Any] = None
        self.decode_position_ids_i64: Optional[Any] = None
        self.decode_metadata_batch_key: Optional[Any] = None
        self.decode_metadata_cpu_seqlens: Optional[Any] = None
        # Completion event of the last H2D copy out of the pinned staging;
        # only recorded under deferred token readback.
        self.decode_metadata_staging_event: Optional[Any] = None
        self.decode_profile_capture: Optional[Any] = None

    def bind_step_channels(self, control, boundary, delivery) -> None:
        self.control_transport = control
        self.boundary_transport = boundary
        self.completion_delivery = delivery

    def bind_step_scheduler(self, scheduler) -> None:
        self.step_scheduler = scheduler

    def record_boundary(self, elapsed_ms: float) -> None:
        self.boundary_count += 1
        self.record_boundary_timing(elapsed_ms)

    def record_boundary_timing(self, elapsed_ms: float) -> None:
        """Accumulate timing after the dispatcher has advanced boundary_count."""
        self.cumulative_boundary_ms += float(elapsed_ms)
        self.cumulative_decode_boundaries += 1

    def record_forward(self, elapsed_ms: float) -> None:
        self.add_forward_time(elapsed_ms)
        self.cumulative_decode_iterations += 1

    def add_forward_time(self, elapsed_ms: float) -> None:
        """Apply a readback timing delta without counting another iteration."""
        self.cumulative_forward_ms += float(elapsed_ms)

    def set_cumulative_iterations(self, iterations: int) -> None:
        self.cumulative_decode_iterations = iterations

    def invalidate_metadata_cache(self) -> None:
        """Force CPU restaging on the next bind, keeping the copy event alive."""
        self.decode_metadata_batch_key = None
        self.decode_metadata_cpu_seqlens = None

    def publish_step_counters(self, counters: StepCounters) -> None:
        self.step_counters = counters

    def add_group_uuids(self, uuids: Iterable[str]) -> None:
        if isinstance(self.group_uuids, set):
            self.group_uuids.update(uuids)
        else:
            self.group_uuids = list(self.group_uuids) + list(uuids)

    def register_logprob_history(self, uuid: str, history: TokenLogprobHistory) -> None:
        if self.batch_logprobs is None:
            self.batch_logprobs = {}
        self.batch_logprobs[uuid] = history

    def discard_logprob_histories(self, uuids: Iterable[str]) -> None:
        if self.batch_logprobs:
            for uuid in uuids:
                self.batch_logprobs.pop(uuid, None)

    def record_rank_counts(
        self, *, local_count: int, max_batch_size: int, all_rank_counts: Tensor
    ) -> None:
        self.current_decode_local_batch_size = local_count
        self.current_decode_max_rank_batch_size = max_batch_size
        self.current_decode_rank_token_counts = all_rank_counts

    def advance_boundary_count(self) -> int:
        """Count one page boundary; returns the new count."""
        self.boundary_count += 1
        return self.boundary_count

    def update_counters(
        self,
        *,
        cumulative_decode_iterations: Any = _UNSET,
        cumulative_decode_boundaries: Any = _UNSET,
        cumulative_boundary_ms: Any = _UNSET,
        cumulative_forward_ms: Any = _UNSET,
        step_counters: Any = _UNSET,
        timing_logged: Any = _UNSET,
        logged_sampling: Any = _UNSET,
        batch_logprobs: Any = _UNSET,
    ) -> None:
        if cumulative_decode_iterations is not _UNSET:
            self.cumulative_decode_iterations = cumulative_decode_iterations
        if cumulative_decode_boundaries is not _UNSET:
            self.cumulative_decode_boundaries = cumulative_decode_boundaries
        if cumulative_boundary_ms is not _UNSET:
            self.cumulative_boundary_ms = cumulative_boundary_ms
        if cumulative_forward_ms is not _UNSET:
            self.cumulative_forward_ms = cumulative_forward_ms
        if step_counters is not _UNSET:
            self.step_counters = step_counters
        if timing_logged is not _UNSET:
            self.timing_logged = timing_logged
        if logged_sampling is not _UNSET:
            self.logged_sampling = logged_sampling
        if batch_logprobs is not _UNSET:
            self.batch_logprobs = batch_logprobs

    def update_batch_sizing(
        self,
        *,
        local_batch_size: Any = _UNSET,
        max_rank_batch_size: Any = _UNSET,
        rank_token_counts: Any = _UNSET,
        all_rank_counts: Any = _UNSET,
        local_count_tensor: Any = _UNSET,
        group_idx: Any = _UNSET,
        group_uuids: Any = _UNSET,
        tokens_unread: Any = _UNSET,
    ) -> None:
        if local_batch_size is not _UNSET:
            self.current_decode_local_batch_size = local_batch_size
        if max_rank_batch_size is not _UNSET:
            self.current_decode_max_rank_batch_size = max_rank_batch_size
        if rank_token_counts is not _UNSET:
            self.current_decode_rank_token_counts = rank_token_counts
        if all_rank_counts is not _UNSET:
            self.decode_all_rank_counts = all_rank_counts
        if local_count_tensor is not _UNSET:
            self.decode_local_count_tensor = local_count_tensor
        if group_idx is not _UNSET:
            self.decode_group_idx = group_idx
        if group_uuids is not _UNSET:
            self.group_uuids = group_uuids
        if tokens_unread is not _UNSET:
            self.decode_tokens_unread = tokens_unread

    def update_metadata_staging(
        self,
        *,
        seqlens_cpu_staging: Any = _UNSET,
        seqlens_i32: Any = _UNSET,
        position_ids_i64: Any = _UNSET,
        batch_key: Any = _UNSET,
        cpu_seqlens: Any = _UNSET,
        staging_event: Any = _UNSET,
        profile_capture: Any = _UNSET,
    ) -> None:
        if seqlens_cpu_staging is not _UNSET:
            self.decode_cache_seqlens_cpu_staging = seqlens_cpu_staging
        if seqlens_i32 is not _UNSET:
            self.decode_cache_seqlens_i32 = seqlens_i32
        if position_ids_i64 is not _UNSET:
            self.decode_position_ids_i64 = position_ids_i64
        if batch_key is not _UNSET:
            self.decode_metadata_batch_key = batch_key
        if cpu_seqlens is not _UNSET:
            self.decode_metadata_cpu_seqlens = cpu_seqlens
        if staging_event is not _UNSET:
            self.decode_metadata_staging_event = staging_event
        if profile_capture is not _UNSET:
            self.decode_profile_capture = profile_capture
