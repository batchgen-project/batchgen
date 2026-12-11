"""Owned decode round-scoped loop, metadata, counters, and staging state.

``DecodeRuntimeState`` exclusively owns the 24 round-scoped decode loop,
metadata, counter, and staging buffers formerly scattered on ``BatchGenWorker``.
It is a round-lifetime state owner collaborating with decode engines.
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
    "allowed_collaborators": (),
}

from typing import Any, Dict, List, Optional


class DecodeRuntimeState:
    """Single authority for rank-local round-scoped decode loop state."""

    __slots__ = (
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
        self.boundary_count: int = 0
        self.cumulative_boundary_ms: float = 0.0
        self.cumulative_decode_boundaries: int = 0
        self.cumulative_decode_iterations: int = 0
        self.cumulative_forward_ms: float = 0.0
        self.step_counters: Dict[str, int] = {}
        self.timing_logged: bool = False
        self.logged_sampling: bool = False
        self.batch_logprobs: Optional[Any] = None

        self.current_decode_local_batch_size: int = 0
        self.current_decode_max_rank_batch_size: int = 0
        self.current_decode_rank_token_counts: List[int] = []
        self.decode_all_rank_counts: List[int] = []
        self.decode_local_count_tensor: Optional[Any] = None
        self.decode_group_idx: int = 0
        self.group_uuids: List[str] = []
        self.decode_tokens_unread: int = 0

        self.decode_cache_seqlens_cpu_staging: Optional[Any] = None
        self.decode_cache_seqlens_i32: Optional[Any] = None
        self.decode_position_ids_i64: Optional[Any] = None
        self.decode_metadata_batch_key: Optional[Any] = None
        self.decode_metadata_cpu_seqlens: Optional[Any] = None
        self.decode_metadata_staging_event: Optional[Any] = None
        self.decode_profile_capture: Optional[Any] = None

    def record_boundary(self, elapsed_ms: float) -> None:
        self.boundary_count += 1
        self.cumulative_boundary_ms += float(elapsed_ms)
        self.cumulative_decode_boundaries += 1

    def record_forward(self, elapsed_ms: float) -> None:
        self.cumulative_forward_ms += float(elapsed_ms)
        self.cumulative_decode_iterations += 1

    def update_batch_sizing(
        self,
        *,
        local_batch_size: Optional[int] = None,
        max_rank_batch_size: Optional[int] = None,
        rank_token_counts: Optional[List[int]] = None,
        all_rank_counts: Optional[List[int]] = None,
        local_count_tensor: Optional[Any] = None,
        group_idx: Optional[int] = None,
        group_uuids: Optional[List[str]] = None,
        tokens_unread: Optional[int] = None,
    ) -> None:
        if local_batch_size is not None:
            self.current_decode_local_batch_size = int(local_batch_size)
        if max_rank_batch_size is not None:
            self.current_decode_max_rank_batch_size = int(max_rank_batch_size)
        if rank_token_counts is not None:
            self.current_decode_rank_token_counts = list(rank_token_counts)
        if all_rank_counts is not None:
            self.decode_all_rank_counts = list(all_rank_counts)
        if local_count_tensor is not None:
            self.decode_local_count_tensor = local_count_tensor
        if group_idx is not None:
            self.decode_group_idx = int(group_idx)
        if group_uuids is not None:
            self.group_uuids = list(group_uuids)
        if tokens_unread is not None:
            self.decode_tokens_unread = int(tokens_unread)

    def update_metadata_staging(
        self,
        *,
        seqlens_cpu_staging: Optional[Any] = None,
        seqlens_i32: Optional[Any] = None,
        position_ids_i64: Optional[Any] = None,
        batch_key: Optional[Any] = None,
        cpu_seqlens: Optional[Any] = None,
        staging_event: Optional[Any] = None,
        profile_capture: Optional[Any] = None,
    ) -> None:
        if seqlens_cpu_staging is not None:
            self.decode_cache_seqlens_cpu_staging = seqlens_cpu_staging
        if seqlens_i32 is not None:
            self.decode_cache_seqlens_i32 = seqlens_i32
        if position_ids_i64 is not None:
            self.decode_position_ids_i64 = position_ids_i64
        if batch_key is not None:
            self.decode_metadata_batch_key = batch_key
        if cpu_seqlens is not None:
            self.decode_metadata_cpu_seqlens = cpu_seqlens
        if staging_event is not None:
            self.decode_metadata_staging_event = staging_event
        if profile_capture is not None:
            self.decode_profile_capture = profile_capture
