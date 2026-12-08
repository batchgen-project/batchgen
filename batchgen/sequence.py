"""
    Data structure for storing and updating query information.

    Supports configurable page buffer design for efficient GPU KV cache management:
    - Initial reservation: When first loaded to GPU, reserve INITIAL_GPU_PAGE_BUFFER pages
      beyond current context to reduce load/on-hold churning.
    - Extension reservation: At page boundaries, extend by EXTENSION_GPU_PAGE_BUFFER pages.
    - New KV tokens are streamed to host after each attention layer.
    - Sequences can be put ON_HOLD when GPU memory is insufficient.

    Configuration:
    Call configure_page_buffers() at startup to set page buffer values.
    Server flags:
    - --initial-gpu-page-buffer: Pages to reserve on first GPU load (default: 32)
    - --extension-gpu-page-buffer: Pages to add at boundaries (default: 4)
    - --decision-frequency-pages: Deprecated no-op; scheduling runs every step.
"""
import itertools
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Dict, List, Optional, Set, Tuple
import torch
import math


# Default page buffer sizes (can be overridden via configure_page_buffers())
# Initial reservation when sequence is first loaded to GPU (e.g., after prefill or from ON_HOLD)
INITIAL_GPU_PAGE_BUFFER = 32  # Pages to reserve on first GPU load
# Extension buffer at page boundaries (for sequences already in decode)
EXTENSION_GPU_PAGE_BUFFER = 4  # Pages to add at boundaries
# Retained only for callers that still pass the deprecated CLI option.
DECISION_FREQUENCY_PAGES = 2  # Deprecated configuration compatibility; scheduler ignores it.


def configure_page_buffers(
    initial_gpu_page_buffer: int = 32,
    extension_gpu_page_buffer: int = 4,
    decision_frequency_pages: int = 2
) -> None:
    """Configure page buffer settings at runtime.

    This should be called during server/worker initialization with values
    from server args.

    Args:
        initial_gpu_page_buffer: Pages to reserve on first GPU load (default: 32)
        extension_gpu_page_buffer: Pages to add at page boundaries (default: 4)
        decision_frequency_pages: Deprecated no-op (default: 2)
    """
    global INITIAL_GPU_PAGE_BUFFER, EXTENSION_GPU_PAGE_BUFFER, DECISION_FREQUENCY_PAGES

    INITIAL_GPU_PAGE_BUFFER = initial_gpu_page_buffer
    EXTENSION_GPU_PAGE_BUFFER = extension_gpu_page_buffer
    DECISION_FREQUENCY_PAGES = decision_frequency_pages


class HostReservationCommitError(RuntimeError):
    """A host-KV reservation commit broke the page/token/ownership contract."""


class AdmittedPromptRebindError(RuntimeError):
    """An admitted-prompt bind reached a sequence that has already decoded."""


def host_owned_pages_after_sharing(
    *,
    chain_pages: int,
    shared_pages: int,
    sequence_id: int,
    where: str,
) -> int:
    """Return the pages left in a sequence's own Host chain after sharing.

    Invariant HOST_OWNED_PAGE: a sequence holding Host KV with decode budget
    left owns at least one page of its own chain. Admission reserves at least
    ``ceil((prompt + 1) / page)`` pages (``compute_prefill_host_reservation``
    with ``max_tokens >= 1``), while prefix attach and prefix commit share at
    most ``floor(prompt / page)`` full prompt pages, so the page holding the
    first decode position always stays owned. The host-KV growth planner
    relies on it: evicting every candidate then clears every grower's debt.
    ``chain_pages`` is the owned count before this move; ``shared_pages`` is
    what leaves the chain for shared prefix residency.
    """
    owned = int(chain_pages) - int(shared_pages)
    if owned < 1:
        raise RuntimeError(
            f"[SCHED_INVARIANT] HOST_OWNED_PAGE broken at {where}: sequence "
            f"{sequence_id} would own {owned} Host pages "
            f"(chain_pages={chain_pages}, shared_pages={shared_pages}); a "
            "decode-capable sequence must own >= 1 page of its Host chain"
        )
    return owned


class SequenceStatus(IntEnum):
    QUEUEING = 0      # Waiting to be prefilled
    IN_PREFILL = 1    # Currently being prefilled
    PREFILLED = 2     # Prefilled, KV in host, waiting for GPU
    IN_DECODE = 3     # Currently decoding with KV in GPU
    ON_HOLD = 4       # Was decoding, paused due to GPU memory pressure, KV in host
    COMPLETED = 5     # Finished generation
    EVICTED = 6       # Host KV fully released, only token IDs retained; awaits prefill recompute


class SequenceEntry:
    __slots__ = (
        'uuid', 'global_idx', 'prompt_length', 'max_decode_length',
        'status', 'decoded_length', 'current_context_length',
        'input_ids', 'decoded_tokens',
        'kv_token_budget', 'assigned_rank', 'eos_reached', 'completion_delivered',
        # Prefix-grouped admission order, the default assignment; a wave on
        # prefix_rank_assignment_mode 'global_idx' leaves this unset.
        'prefill_order',
        # Decode-side DP-group (M2b): 0..num_dp-1, the group of G ranks that
        # owns this sequence in DP-(world/G) x TP-G decode. None until the
        # prefill->decode transition assigns it; unused (stays None) for the
        # pure-DP G==1 path, which keeps keying decode on assigned_rank.
        'decode_dp_group',
        # The group an EVICTED sequence decoded on, kept until it is grouped
        # again: its decoded tokens live only in that group's node's
        # trajectory book, so the re-entry must regroup there. None otherwise.
        'evicted_from_dp_group',
        # Two-page buffer tracking
        'gpu_pages_allocated',
        # Track whether this sequence has had its initial GPU reservation
        'had_initial_gpu_reservation',
        # Dynamic host KV reservation tracking
        'host_token_capacity',   # Current host KV capacity in tokens (grows by chunk)
        'host_pages_allocated',  # Current host page count
        'host_owned_pages',      # Pages in this sequence's own Host chain (what release frees)
        # Host pages of this sequence's KDA state record (combined host
        # budget, 表 B): the record's FrontierCharge.arena_host_pages while a
        # per-sequence host record exists, else 0 (always 0 for a model
        # without recurrent state). Released together with the host chain —
        # eviction/completion must never leave a half-state (KV gone, record
        # kept).
        'kda_record_pages',
        # Eviction support
        'evicted_token_ids',     # Saved (prompt + decoded) tokens for recompute after eviction
        'original_prompt_length',  # Original prompt length before eviction (for tracking)
        'original_max_decode_length',  # Original max_decode_length before eviction
        'total_decoded_before_eviction',  # Tokens decoded before this eviction cycle
        # Baseline decoded_length at the most recent re-entry. Set at re-entry
        # prep to n_old (the count of previously-decoded tokens that were
        # restored into decoded_tokens buffer for output preservation). At the
        # NEXT eviction, only tokens decoded BEYOND this baseline are genuinely
        # new and should be appended to evicted_token_ids — the tokens at
        # positions [0:baseline] are already present in the reconstructed
        # prompt (input_ids) and appending them again would create a geometric
        # cascade of duplicated tokens across re-entry cycles.
        'reentry_decoded_baseline',
        '_buffer_slot',  # Index into QueryBookBufferPool buffers
        # Request pool fields
        'batch_id',              # Which batch this sequence belongs to (for result routing)
        'pool_slot_index',       # Index in SchedulingPool's pre-allocated QueryBook
        'priority',              # 0=NORMAL, 1=HIGH (inherited from batch)
        'sampling_params',       # Per-request sampling params for this sequence
        'ignore_eos',            # Per-request: EOS/stop tokens do not end the sequence
        # Agent-session identity of a /v1/turns request (None for batch work)
        'traj_id',
        'session_id',
        'parent_session_id',
        'admitted_at',           # Wall-clock time the worker admitted the request
        'prefix_cached_tokens',  # Prompt tokens the last prefill took from cache
        # Lifespan monitoring (BATCHGEN_SEQ_LIFESPAN=1)
        '_lifespan_log',   # List[SeqEventRecord], ring buffer
        '_lifespan_idx',   # int, next write position
        # Repetition detection
        '_rep_last_token',  # int, last token ID seen
        '_rep_count',       # int, consecutive same-token count
        '_rep_detected',    # bool, whether repetition was detected
    )

    VALID_TRANSITIONS = {
        SequenceStatus.QUEUEING: {SequenceStatus.IN_PREFILL},
        SequenceStatus.IN_PREFILL: {SequenceStatus.PREFILLED},
        SequenceStatus.PREFILLED: {SequenceStatus.IN_DECODE, SequenceStatus.COMPLETED},
        SequenceStatus.IN_DECODE: {SequenceStatus.ON_HOLD, SequenceStatus.COMPLETED, SequenceStatus.EVICTED},
        SequenceStatus.ON_HOLD: {SequenceStatus.IN_DECODE, SequenceStatus.COMPLETED, SequenceStatus.EVICTED},
        SequenceStatus.COMPLETED: set(),
        SequenceStatus.EVICTED: {SequenceStatus.IN_PREFILL},  # Re-enters via prefill recompute
    }

    # Page size for KV cache (tokens per page)
    PAGE_SIZE = 64

    def __init__(
        self,
        uuid: str,
        global_idx: int,
        prompt_length: int,
        max_decode_length: int,
    ):
        self.uuid = uuid
        self.global_idx = global_idx
        self.prompt_length = prompt_length
        self.max_decode_length = max_decode_length
        self.status = SequenceStatus.QUEUEING
        self.decoded_length = 0
        self.current_context_length = prompt_length
        self.input_ids: Optional[torch.Tensor] = None
        self.decoded_tokens: Optional[torch.Tensor] = None
        self.kv_token_budget: int = prompt_length + max_decode_length
        self.assigned_rank: Optional[int] = None
        self.decode_dp_group: Optional[int] = None
        self.evicted_from_dp_group: Optional[int] = None
        self.eos_reached: bool = False
        self.completion_delivered: bool = False
        
        # Two-page buffer: tracks current GPU page allocation
        # This is separate from host pages (which always hold full kv_token_budget)
        self.gpu_pages_allocated: int = 0

        # Track whether this sequence has had its initial large GPU reservation
        # Reset to False when sequence goes ON_HOLD (GPU pages released)
        self.had_initial_gpu_reservation: bool = False

        # Dynamic host KV reservation: starts at 0, set by worker at prefill time
        self.host_token_capacity: int = 0
        self.host_pages_allocated: int = 0
        self.host_owned_pages: int = 0
        # KDA state record pages in the combined host budget; 0 until a
        # per-sequence host record exists for this sequence.
        self.kda_record_pages: int = 0

        # Eviction support
        self.evicted_token_ids: Optional[torch.Tensor] = None
        self.original_prompt_length: int = prompt_length
        self.original_max_decode_length: int = max_decode_length
        self.total_decoded_before_eviction: int = 0
        # Baseline decoded_length at the most recent re-entry. Starts at 0 for
        # fresh sequences that have never been evicted. Incremented at each
        # re-entry prep so that subsequent evictions only append NEW decoded
        # tokens (not the ones already baked into the reconstructed prompt).
        self.reentry_decoded_baseline: int = 0
        self._buffer_slot: int = -1

        # Request pool fields (set externally when using pool-based scheduling)
        self.batch_id: Optional[str] = None
        self.pool_slot_index: int = -1
        self.priority: int = 0  # 0=NORMAL, 1=HIGH
        self.sampling_params: Optional[Dict] = None
        self.ignore_eos: bool = False
        self.traj_id: Optional[str] = None
        self.session_id: Optional[str] = None
        self.parent_session_id: Optional[str] = None
        self.admitted_at: Optional[float] = None
        self.prefix_cached_tokens: int = 0

        # Lifespan monitoring
        self._lifespan_log: list = []
        self._lifespan_idx: int = 0

        # Repetition detection
        self._rep_last_token: int = -1
        self._rep_count: int = 0
        self._rep_detected: bool = False

    def clamp_decode_to_context(self, prompt_len: int, context_len: int) -> int:
        """Fit the decode budget into the model context; return the KV token budget.

        A request whose prompt + max_tokens exceeds the context decodes until
        the context is full. Both decode-length fields shrink with the budget
        so ``kv_token_budget == original_prompt_length + original_max_decode_length``
        keeps holding on every rank.
        """
        max_decode = max(0, min(self.original_max_decode_length, context_len - prompt_len))
        self.max_decode_length = max_decode
        self.original_max_decode_length = max_decode
        self.kv_token_budget = prompt_len + max_decode
        return prompt_len + max_decode

    def log_event(self, event: int, rank: int, detail: str = "") -> None:
        """Log a lifespan event. No-op when BATCHGEN_SEQ_LIFESPAN is not set."""
        import logging
        from batchgen.lifespan import ENABLED, MAX_EVENTS, SeqEvent, SeqEventRecord
        if not ENABLED:
            return
        expected_ctx = self.original_prompt_length + self.decoded_length
        record = SeqEventRecord(
            event=event,
            rank=rank,
            decoded_length=self.decoded_length,
            current_ctx=self.current_context_length,
            expected_ctx=expected_ctx,
            gpu_pages=self.gpu_pages_allocated,
            host_pages=self.host_pages_allocated,
            detail=detail,
        )
        if len(self._lifespan_log) < MAX_EVENTS:
            self._lifespan_log.append(record)
        else:
            self._lifespan_log[self._lifespan_idx % MAX_EVENTS] = record
        self._lifespan_idx += 1
        # Write to server log for immediate visibility
        try:
            name = SeqEvent(event).name
        except ValueError:
            name = f"EVT{event}"
        mismatch = " ***MISMATCH***" if self.current_context_length != expected_ctx else ""
        logging.info(
            f"[LIFESPAN] {self.uuid[:8]} gid={self.global_idx} {name} "
            f"rank={rank} dec={self.decoded_length} ctx={self.current_context_length} "
            f"exp={expected_ctx} gpu_pg={self.gpu_pages_allocated} "
            f"host_pg={self.host_pages_allocated} {detail}{mismatch}"
        )

    def validate_metadata(
        self,
        context: str,
        require_owner_tensors: bool = True,
        allow_terminal_capacity_gap: bool = False,
    ) -> None:
        """Reject inconsistent per-sequence metadata at module boundaries.

        A sampled EOS/length-capped token can advance the logical context by
        one after the last KV row has been written.  Boundary code releases
        that sequence before another forward, so it may validate the scalar
        state while allowing only this terminal host/GPU capacity gap.  All
        structural invariants and positive allocation checks remain strict.
        """
        prefix = f"{context}: sequence {self.uuid} gid={self.global_idx}"

        def require(condition: bool, message: str) -> None:
            if not condition:
                raise RuntimeError(f"{prefix}: {message}")

        require(self.global_idx >= 0, f"global_idx must be non-negative, got {self.global_idx}")
        require(self.prompt_length >= 0, f"prompt_length must be non-negative, got {self.prompt_length}")
        require(
            self.original_prompt_length >= 0,
            f"original_prompt_length must be non-negative, got {self.original_prompt_length}",
        )
        require(self.max_decode_length >= 0, f"max_decode_length must be non-negative, got {self.max_decode_length}")
        require(
            self.original_max_decode_length >= 0,
            f"original_max_decode_length must be non-negative, got {self.original_max_decode_length}",
        )
        require(self.decoded_length >= 0, f"decoded_length must be non-negative, got {self.decoded_length}")
        require(
            self.total_decoded_before_eviction >= 0,
            f"total_decoded_before_eviction must be non-negative, got {self.total_decoded_before_eviction}",
        )
        require(
            self.reentry_decoded_baseline >= 0,
            f"reentry_decoded_baseline must be non-negative, got {self.reentry_decoded_baseline}",
        )
        require(
            self.reentry_decoded_baseline <= self.decoded_length,
            f"reentry_decoded_baseline={self.reentry_decoded_baseline} exceeds decoded_length={self.decoded_length}",
        )
        require(
            self.total_decoded_before_eviction <= self.decoded_length,
            f"total_decoded_before_eviction={self.total_decoded_before_eviction} exceeds decoded_length={self.decoded_length}",
        )

        expected_ctx = self.original_prompt_length + self.decoded_length
        require(
            self.current_context_length == expected_ctx,
            f"current_context_length={self.current_context_length} must equal "
            f"original_prompt_length + decoded_length = {expected_ctx}",
        )

        expected_budget = self.original_prompt_length + self.original_max_decode_length
        require(
            self.kv_token_budget == expected_budget,
            f"kv_token_budget={self.kv_token_budget} must equal "
            f"original_prompt_length + original_max_decode_length = {expected_budget}",
        )

        require(self.host_pages_allocated >= 0, f"host_pages_allocated must be non-negative, got {self.host_pages_allocated}")
        require(
            0 <= self.host_owned_pages <= self.host_pages_allocated,
            f"host_owned_pages={self.host_owned_pages} must be within [0, host_pages_allocated={self.host_pages_allocated}]",
        )
        require(self.host_token_capacity >= 0, f"host_token_capacity must be non-negative, got {self.host_token_capacity}")
        require(self.kda_record_pages >= 0, f"kda_record_pages must be non-negative, got {self.kda_record_pages}")
        require(self.gpu_pages_allocated >= 0, f"gpu_pages_allocated must be non-negative, got {self.gpu_pages_allocated}")
        if self.host_pages_allocated:
            expected_host_capacity = self.host_pages_allocated * self.PAGE_SIZE
            require(
                self.host_token_capacity == expected_host_capacity,
                f"host_token_capacity={self.host_token_capacity} must equal "
                f"host_pages_allocated * PAGE_SIZE = {expected_host_capacity}",
            )

        host_required_statuses = {
            SequenceStatus.PREFILLED,
            SequenceStatus.IN_DECODE,
            SequenceStatus.ON_HOLD,
        }
        terminal_capacity_gap = (
            allow_terminal_capacity_gap
            and self.status in {SequenceStatus.PREFILLED, SequenceStatus.IN_DECODE}
            and (
                self.eos_reached
                or self.decoded_length >= self.max_decode_length
                or getattr(self, "_rep_detected", False)
            )
        )
        if self.status in host_required_statuses:
            require(self.assigned_rank is not None, f"{self.status.name} requires assigned_rank")
            require(self.host_pages_allocated > 0, f"{self.status.name} requires host_pages_allocated > 0")
            # HOST_OWNED_PAGE: admission keeps the page holding the first
            # decode position in the sequence's own chain (shared prefix pages
            # cover only full prompt pages), and the host-KV growth planner
            # depends on it. Zero stays legal outside these statuses:
            # QUEUEING and IN_PREFILL carry no checked Host reservation yet,
            # COMPLETED and EVICTED have released theirs.
            require(
                self.host_owned_pages >= 1,
                f"{self.status.name} requires host_owned_pages >= 1 "
                f"(HOST_OWNED_PAGE invariant), got {self.host_owned_pages}",
            )
            if not terminal_capacity_gap:
                require(
                    self.host_token_capacity >= self.current_context_length,
                    f"host_token_capacity={self.host_token_capacity} is smaller than current_context_length={self.current_context_length}",
                )

        if self.status == SequenceStatus.IN_DECODE:
            require(self.gpu_pages_allocated > 0, "IN_DECODE requires gpu_pages_allocated > 0")
            if not terminal_capacity_gap:
                require(
                    self.gpu_pages_allocated * self.PAGE_SIZE >= self.current_context_length,
                    f"gpu allocation tokens={self.gpu_pages_allocated * self.PAGE_SIZE} "
                    f"is smaller than current_context_length={self.current_context_length}",
                )
        elif self.status == SequenceStatus.ON_HOLD:
            require(self.gpu_pages_allocated == 0, f"ON_HOLD requires gpu_pages_allocated=0, got {self.gpu_pages_allocated}")
        elif self.status == SequenceStatus.EVICTED:
            require(self.assigned_rank is not None, "EVICTED requires assigned_rank for deterministic re-entry")
            require(self.gpu_pages_allocated == 0, f"EVICTED requires gpu_pages_allocated=0, got {self.gpu_pages_allocated}")
            require(self.host_pages_allocated == 0, f"EVICTED requires host_pages_allocated=0, got {self.host_pages_allocated}")
            require(self.host_owned_pages == 0, f"EVICTED requires host_owned_pages=0, got {self.host_owned_pages}")
            if require_owner_tensors:
                # Unified QueryBook keeps the trajectory in its fixed token
                # pages and deliberately clears the legacy dense handoff tensor.
                # Retain the old requirement for callers that still use the
                # owner-local eviction tensor.
                if self.evicted_token_ids is None:
                    require(
                        self._buffer_slot >= 0 and self.input_ids is None,
                        "EVICTED owner requires evicted_token_ids or a unified trajectory slot",
                    )
            else:
                require(
                    self.evicted_token_ids is None,
                    "non-owner EVICTED replica must not retain owner-only evicted_token_ids",
                )
                require(
                    self.total_decoded_before_eviction > 0,
                    "non-owner EVICTED replica requires total_decoded_before_eviction > 0",
                )

        if self.input_ids is not None:
            if self.input_ids.dim() == 1:
                input_capacity = int(self.input_ids.numel())
            elif self.input_ids.dim() == 2 and int(self.input_ids.shape[0]) == 1:
                # QueryBookBufferPool exposes per-sequence storage as a
                # singleton-batch view; any batch dimension >1 is invalid.
                input_capacity = int(self.input_ids.shape[1])
            else:
                require(
                    False,
                    f"input_ids must be a per-sequence tensor or singleton view, got shape={tuple(self.input_ids.shape)}",
                )
            require(
                input_capacity >= self.prompt_length,
                f"input_ids capacity={input_capacity} is smaller than prompt_length={self.prompt_length}",
            )
            require(
                input_capacity <= self.kv_token_budget,
                f"input_ids capacity={input_capacity} exceeds kv_token_budget={self.kv_token_budget}",
            )
        if self.decoded_tokens is not None:
            require(
                self.decoded_tokens.dim() >= 1,
                f"decoded_tokens must have at least one dimension, got shape={tuple(self.decoded_tokens.shape)}",
            )
            require(
                int(self.decoded_tokens.shape[-1]) >= self.decoded_length,
                f"decoded_tokens last dimension={int(self.decoded_tokens.shape[-1])} "
                f"is smaller than decoded_length={self.decoded_length}",
            )

    def status_transition(self, new_status: SequenceStatus) -> None:
        if new_status in self.VALID_TRANSITIONS[self.status]:
            self.status = new_status
        else:
            raise ValueError(
                f"Invalid status transition from {self.status.name} to {new_status.name} "
                f"for sequence {self.uuid}"
            )

    # ============ Full KV Budget Methods (Host KV) ============

    def get_pages_required(self) -> int:
        """
        Return total pages required for this sequence's full KV cache.
        Used for HOST KV allocation (which holds complete KV history).
        """
        return math.ceil(self.kv_token_budget / self.PAGE_SIZE)

    def get_current_pages_used(self) -> int:
        """Return number of pages currently used by this sequence's context."""
        return math.ceil(self.current_context_length / self.PAGE_SIZE)

    # ============ Configurable Page Buffer Methods (GPU KV) ============

    def get_gpu_pages_for_initial_load(self) -> int:
        """
        Get GPU pages needed for INITIAL load (first time loading to GPU).
        
        Uses INITIAL_GPU_PAGE_BUFFER (default 32 pages = 2048 tokens) to give
        sequences a larger runway and reduce load/on-hold churning.
        
        This is used when:
        - Sequence transitions from PREFILLED to IN_DECODE
        - Sequence transitions from ON_HOLD back to IN_DECODE
        
        Returns:
            Number of pages to allocate on GPU for initial load
        """
        buffer_tokens = self.current_context_length + INITIAL_GPU_PAGE_BUFFER * self.PAGE_SIZE
        # Cap at full budget (don't over-allocate beyond what sequence needs)
        buffer_tokens = min(buffer_tokens, self.kv_token_budget)
        return math.ceil(buffer_tokens / self.PAGE_SIZE)

    def get_gpu_pages_for_two_page_buffer(self) -> int:
        """
        Get GPU pages needed for page buffer design.

        For INITIAL load (had_initial_gpu_reservation=False):
            Allocates enough pages for: current_context_length + INITIAL_GPU_PAGE_BUFFER*PAGE_SIZE tokens.
            This gives sequences a large runway to reduce load/on-hold traffic.

        For EXTENSION (had_initial_gpu_reservation=True):
            Allocates enough pages for: current_context_length + EXTENSION_GPU_PAGE_BUFFER*PAGE_SIZE tokens.
            This ensures we have a small buffer before needing extension.

        Returns:
            Number of pages to allocate on GPU (capped at host_pages_allocated)
        """
        if not self.had_initial_gpu_reservation:
            # Initial load - use larger buffer
            buffer_pages = INITIAL_GPU_PAGE_BUFFER
        else:
            # Extension - use smaller buffer
            buffer_pages = EXTENSION_GPU_PAGE_BUFFER

        buffer_tokens = self.current_context_length + buffer_pages * self.PAGE_SIZE
        # Cap at full budget (don't over-allocate)
        buffer_tokens = min(buffer_tokens, self.kv_token_budget)
        pages = math.ceil(buffer_tokens / self.PAGE_SIZE)
        # Cap at host pages: GPU can't load more pages than host has allocated
        if self.host_pages_allocated > 0:
            pages = min(pages, self.host_pages_allocated)
        return pages

    def get_additional_gpu_pages_needed(self) -> int:
        """
        Get additional GPU pages needed to maintain page buffer.
        
        Called at page boundaries to check if we need to extend GPU allocation.
        Uses EXTENSION_GPU_PAGE_BUFFER for extension decisions.
        
        Returns:
            Number of additional pages needed (0 if current allocation is sufficient)
        """
        # For extension, always use the extension buffer size
        buffer_tokens = self.current_context_length + EXTENSION_GPU_PAGE_BUFFER * self.PAGE_SIZE
        buffer_tokens = min(buffer_tokens, self.kv_token_budget)
        required = math.ceil(buffer_tokens / self.PAGE_SIZE)
        return max(0, required - self.gpu_pages_allocated)

    def mark_initial_gpu_reservation_done(self) -> None:
        """
        Mark that this sequence has received its initial GPU reservation.
        Call this after the first GPU page allocation for this sequence.
        """
        self.had_initial_gpu_reservation = True

    def get_gpu_page_headroom(self) -> int:
        """
        Get number of tokens we can decode before hitting GPU page limit.
        
        Returns:
            Number of tokens until we exhaust current GPU page allocation
        """
        allocated_tokens = self.gpu_pages_allocated * self.PAGE_SIZE
        return max(0, allocated_tokens - self.current_context_length)

    def tokens_until_next_page_boundary(self) -> int:
        """
        Get tokens until next page boundary in current context.
        
        Returns:
            Number of tokens until current_context_length crosses a page boundary
        """
        tokens_in_current_page = self.current_context_length % self.PAGE_SIZE
        if tokens_in_current_page == 0:
            return self.PAGE_SIZE
        return self.PAGE_SIZE - tokens_in_current_page

    def needs_gpu_page_extension(self) -> bool:
        """
        Check if sequence needs GPU page extension to maintain two-page buffer.
        
        Returns:
            True if additional GPU pages are needed
        """
        return self.get_additional_gpu_pages_needed() > 0

    def reset_gpu_allocation(self) -> None:
        """
        Reset GPU page allocation tracking.
        Called when sequence is put ON_HOLD (GPU pages released, host KV retained).
        Also resets had_initial_gpu_reservation so next load gets the large initial buffer.
        """
        self.gpu_pages_allocated = 0
        self.had_initial_gpu_reservation = False

    # ============ Resource-Scalar Lifecycle Methods ============
    # The per-sequence resource scalars are owned here: callers release,
    # grow, or re-stamp them through these methods instead of assigning the
    # fields directly.  Each method commits scalar state only; the owning
    # allocator/collective calls stay at the call site, and scalar commits
    # follow allocator success.

    def drop_decode_group(self) -> None:
        """Drop the serve group at eviction, remembering where it decoded.

        Only a held group is saved: a redundant eviction of a sequence that
        holds no group (already evicted, never re-grouped) must not erase the
        earlier record.  The next group assignment restamps the sequence and
        clears the record.
        """
        if self.decode_dp_group is not None:
            self.evicted_from_dp_group = self.decode_dp_group
        self.decode_dp_group = None

    def assign_decode_group(self, group: int) -> None:
        """Stamp the serve group the placement plan chose for this sequence.

        Symmetric to ``drop_decode_group``: grouped again, the eviction
        record has served its purpose (a re-entry returns to the group it
        decoded on through this same call), so it is cleared; a later
        eviction records the then-current group afresh.
        """
        self.decode_dp_group = group
        self.evicted_from_dp_group = None

    def grow_host_kv(self, growth_pages: int) -> None:
        """Commit a host-KV growth of ``growth_pages`` pages.

        Called only after the owning allocator call has succeeded, so a
        failed growth cannot leave the sequence claiming pages that were
        never appended to its host chain.
        """
        self.host_token_capacity += growth_pages * self.PAGE_SIZE
        self.host_pages_allocated += growth_pages
        self.host_owned_pages += growth_pages

    def grant_gpu_pages(self, total_pages: int, *, initial: bool) -> None:
        """Commit a GPU page grant after the owning allocator call succeeded.

        ``total_pages`` is the sequence's new TOTAL GPU page count, not a
        delta; the caller computes it (and any buffer sizing that reads
        ``had_initial_gpu_reservation``) BEFORE this call.  ``initial=True``
        additionally marks the initial GPU reservation done, after the scalar
        write, exactly as the first grant and the decode-entry re-stamp do;
        ``initial=False`` is a page-boundary extension, which never touches
        the reservation flag.
        """
        self.gpu_pages_allocated = total_pages
        if initial:
            self.mark_initial_gpu_reservation_done()

    def release_gpu_pages(self) -> None:
        """Zero the GPU page count after the pages were freed or put on hold.

        Unlike ``reset_gpu_allocation`` this keeps
        ``had_initial_gpu_reservation``: a resumed ON_HOLD sequence is
        continuing decode, so its next load takes the extension buffer, not
        the initial one.
        """
        self.gpu_pages_allocated = 0

    def release_all_kv(self) -> None:
        """Zero every KV page/capacity counter once GPU and host pages are freed.

        ``kda_record_pages`` is zeroed with the host chain: releasing a row's
        host KV while keeping its state record would be the forbidden
        half-state (KV gone, record kept).
        """
        self.gpu_pages_allocated = 0
        self.host_pages_allocated = 0
        self.host_owned_pages = 0
        self.host_token_capacity = 0
        self.kda_record_pages = 0

    def finish_and_release(self) -> None:
        """Zero a completed sequence's resource scalars on every rank.

        Downstream reads iterating all sequences (e.g. migration planning)
        must never see a stale non-zero page count or saved serve group for a
        completed sequence.
        """
        self.release_all_kv()
        self.evicted_from_dp_group = None

    def begin_eviction(self, reentry_length: int) -> None:
        """Re-stamp the length scalars when the sequence is evicted to recompute.

        ``reentry_length`` is the next prefill's effective prompt (the
        previous effective prompt plus the newly generated suffix of this KV
        residency cycle).  The caller computes it from ``prompt_length``
        BEFORE this call, which overwrites that field.
        ``total_decoded_before_eviction`` snapshots the cumulative output
        length, which at this point equals ``decoded_length`` (the full
        output buffer including historical tokens carried forward across
        re-entry cycles); it is used downstream for eviction priority sorting
        and for the remaining decode budget at the next re-entry.
        """
        self.total_decoded_before_eviction = self.decoded_length
        self.prompt_length = reentry_length
        self.current_context_length = reentry_length

    def commit_host_reservation(
        self,
        pages: int,
        tokens: int,
        owned: int,
        *,
        kda_record_pages: Optional[int] = None,
    ) -> None:
        """Commit a host-KV reservation after the owning allocator succeeded.

        ``pages`` becomes the host page count, ``tokens`` the host token
        capacity and ``owned`` the pages of the sequence's own Host chain.
        Prefill admission commits the fresh reservation with ``owned ==
        pages`` (sharing then deducts through ``share_owned_pages``); the
        migration rebase re-stamps all three from the pages the destination
        allocated into the sequence's own chain, ``(p, p * PAGE_SIZE, p)``.
        A commit that breaks the capacity identity or the ownership bound is
        refused here, where the wrong reservation was computed, instead of
        surfacing later as a ``validate_metadata`` failure far from the cause.
        """
        if tokens != pages * self.PAGE_SIZE:
            raise HostReservationCommitError(
                f"host reservation commit for sequence {self.global_idx}: "
                f"tokens={tokens} must equal pages * PAGE_SIZE = "
                f"{pages * self.PAGE_SIZE} (pages={pages})"
            )
        if owned > pages:
            raise HostReservationCommitError(
                f"host reservation commit for sequence {self.global_idx}: "
                f"owned={owned} exceeds pages={pages}"
            )
        if kda_record_pages is not None and int(kda_record_pages) < 0:
            raise HostReservationCommitError(
                f"host reservation commit for sequence {self.global_idx}: "
                f"kda_record_pages must be non-negative, got {kda_record_pages}"
            )
        self.host_pages_allocated = pages
        self.host_token_capacity = tokens
        self.host_owned_pages = owned
        if kda_record_pages is not None:
            self.kda_record_pages = int(kda_record_pages)

    def share_owned_pages(self, shared_pages: int, *, where: str) -> None:
        """Deduct pages that left the sequence's own Host chain for shared
        prefix residency (prefix attach at admission, page retention at
        prefix commit).  Enforces HOST_OWNED_PAGE through the shared helper;
        a rank that shares nothing (``shared_pages == 0``) still passes
        through it, so an empty chain is refused everywhere.
        """
        self.host_owned_pages = host_owned_pages_after_sharing(
            chain_pages=self.host_owned_pages,
            shared_pages=shared_pages,
            sequence_id=self.global_idx,
            where=where,
        )

    def assign_buffer_slot(self, slot: int) -> None:
        """Record the trajectory slot bound at admission or migration receive.

        The QueryBook owns the reservation; this entry records its node-local
        index immediately after the prompt or migrated trajectory is stored.
        """
        if not isinstance(slot, int) or slot < 0:
            raise ValueError(f"buffer slot must be a non-negative int, got {slot!r}")
        self._buffer_slot = slot

    def release_buffer_slot(self) -> None:
        """Clear the trajectory slot after rejection or completed-slot cleanup.

        Completion can reach cleanup without a trajectory reservation, so
        clearing an already-unbound entry is valid.
        """
        self._buffer_slot = -1

    def bind_admission_prompt_length(self, prompt_length: int) -> None:
        """Record a tokenized admission's effective length before reservation.

        The full length identity is bound by ``bind_admitted_prompt`` only
        after the token store is written. Keep this earlier stamp even when
        reservation or writing raises, without changing the other lengths.
        """
        self.prompt_length = prompt_length

    def bind_admitted_prompt(
        self, actual_prompt_len: int, *, clear_dense_views: bool = False
    ) -> None:
        """Bind the admitted prompt's tokenized length as the length identity.

        Admission stamps the effective prompt, the original prompt and the
        context length together, exactly once, before the first decode.  A
        sequence that has already decoded must never pass through this bind:
        an eviction re-entry rewrites ``prompt_length`` via
        ``begin_eviction`` and restores the counters via
        ``rebase_decoded_length`` instead, so a non-zero ``decoded_length``
        here is a lifecycle bug and is refused by name.
        """
        if self.decoded_length != 0:
            raise AdmittedPromptRebindError(
                f"admitted-prompt bind for sequence {self.global_idx}: "
                f"decoded_length={self.decoded_length} != 0; rebinding the "
                "prompt of a sequence that already decoded would erase its "
                "context identity"
            )
        if clear_dense_views:
            self.input_ids = None
            self.decoded_tokens = None
        self.prompt_length = actual_prompt_len
        self.original_prompt_length = actual_prompt_len
        self.current_context_length = actual_prompt_len

    def advance_one_token(self) -> None:
        """Advance one accepted token through the shared length invariant."""
        self.advance_tokens(1)

    def advance_tokens(self, count: int) -> None:
        """Advance only accepted tokens, preserving the original prompt identity."""
        if type(count) is not int or count < 0:
            raise ValueError("accepted token count must be a nonnegative integer")
        self.decoded_length += count
        self.current_context_length = (
            self.original_prompt_length + self.decoded_length
        )

    def repair_context_identity(self) -> int:
        """Re-derive ``current_context_length`` from the context identity.

        ``current_context_length == original_prompt_length +
        decoded_length`` is always the correct value; a repair site that
        found its mirror stale re-stamps it from the identity and gets the
        repaired value back.  No validation and no logging here by design:
        the call sites gate on the mismatch and keep their own
        observability (warnings, log_event, lifespan dumps, counters).
        """
        self.current_context_length = (
            self.original_prompt_length + self.decoded_length
        )
        return self.current_context_length

    def rebase_decoded_length(self, decoded_length: int) -> None:
        """Re-stamp the length pair from a restored decoded length.

        The migration receiver restores the trajectory it was sent and then
        re-establishes the context identity ``current_context_length ==
        original_prompt_length + decoded_length`` from the received value.
        The prefill re-entry path rebases the counter the same way from the
        reconstructed history length.
        """
        self.decoded_length = decoded_length
        self.current_context_length = self.original_prompt_length + decoded_length

    def restore_migrated_lengths(self, prompt_length: int,
                                 decoded_length: int) -> None:
        """Restore the migrated effective prompt, then rebase its decode pair.

        The original prompt identity stays unchanged; the effective prompt
        may include tokens carried forward by an eviction re-entry.
        """
        self.prompt_length = prompt_length
        self.rebase_decoded_length(decoded_length)

    def mirror_prompt_length(self, prompt_length: int) -> None:
        """Adopt the owning rank's effective prompt on a non-owning rank.

        Mirror this field at its place in the state sync, without rebasing
        decode lengths or validating a row whose other fields may be stale.
        The caller repairs and validates after the remaining fields arrive.
        """
        self.prompt_length = prompt_length

    def mirror_decode_state(self, decoded_length: int,
                            current_context_length: int,
                            gpu_pages_allocated: int) -> None:
        """Adopt the owning rank's decode-state triple on a non-owning rank.

        Plain assignments by design: at mirror time other local fields (e.g.
        ``prompt_length``) may still be stale, so nothing is validated or
        asserted here.  The call sites repair the context identity from
        ``original_prompt_length`` and run ``validate_metadata`` once the
        rest of the row is synced.
        """
        self.decoded_length = decoded_length
        self.current_context_length = current_context_length
        self.gpu_pages_allocated = gpu_pages_allocated

    def mirror_host_counters(self, host_pages_allocated: int,
                             host_owned_pages: int,
                             host_token_capacity: int) -> None:
        """Adopt the host-KV owner's counters on a rank that never writes them.

        Plain assignments by design, NOT ``commit_host_reservation``: that
        commit refuses a broken capacity identity, but a terminal row the
        planner admits via ``allow_terminal_capacity_gap`` mirrors exactly
        such a gap.  The mirror adopts what the owner reported; the call
        sites validate with the flags they know apply.
        """
        self.host_pages_allocated = host_pages_allocated
        self.host_owned_pages = host_owned_pages
        self.host_token_capacity = host_token_capacity

    # ============ Dynamic Host KV Reservation Methods ============

    def needs_host_kv_growth(
        self, chunk_size: int, *, max_step_tokens: int = 1,
        lookahead_depth: int = 1,
    ) -> bool:
        """Check if sequence needs more host KV pages to continue decoding.

        Returns True when the sequence is approaching its current host token
        capacity, leaving enough runway for one extension buffer.
        """
        if max_step_tokens < 1 or lookahead_depth < 0:
            raise ValueError("invalid decode step runway")
        if self.host_token_capacity <= 0 or self.host_token_capacity >= self.kv_token_budget:
            return False
        # Reserve the in-flight advance, the next write, and one growth cycle.
        runway = self.host_token_capacity - self.current_context_length
        threshold = (lookahead_depth + 2) * max_step_tokens
        return runway <= threshold

    def get_host_growth_pages(self, chunk_size: int) -> int:
        """Get number of pages to grow host KV by.

        Returns chunk_size / PAGE_SIZE pages, capped so that total host
        capacity does not exceed kv_token_budget.
        """
        remaining_budget = self.kv_token_budget - self.host_token_capacity
        if remaining_budget <= 0:
            return 0
        growth_tokens = min(chunk_size, remaining_budget)
        return math.ceil(growth_tokens / self.PAGE_SIZE)

    def get_host_pages_for_initial_chunk(self, chunk_size: int) -> int:
        """Get pages for initial host KV allocation.

        Must match the actual allocation in _config_prefill_host_kv():
        max(prompt + chunk_size, ceil((prompt+1)/PAGE_SIZE) + INITIAL_GPU_PAGE_BUFFER pages)
        The +1 accounts for the first decoded token produced during prefill
        (current_context_length = prompt_length + 1 after prefill).
        """
        chunk_tokens = self.prompt_length + chunk_size
        post_prefill_length = self.prompt_length + 1  # prefill produces 1 decode token
        gpu_initial_pages = math.ceil(post_prefill_length / self.PAGE_SIZE) + INITIAL_GPU_PAGE_BUFFER
        gpu_initial_tokens = gpu_initial_pages * self.PAGE_SIZE
        initial_tokens = max(chunk_tokens, gpu_initial_tokens)
        initial_tokens = min(initial_tokens, self.kv_token_budget)
        return math.ceil(initial_tokens / self.PAGE_SIZE)

    # ============ Completion and Status Methods ============

    def is_finished(self) -> bool:
        return self.status == SequenceStatus.COMPLETED

    def is_active_in_decode(self) -> bool:
        """Check if sequence is actively decoding (not on hold or completed)."""
        return self.status == SequenceStatus.IN_DECODE

    def is_resumable(self) -> bool:
        """Check if sequence can be resumed from ON_HOLD or loaded from PREFILLED."""
        return self.status in (SequenceStatus.PREFILLED, SequenceStatus.ON_HOLD)

    def remaining_decode_tokens(self) -> int:
        return self.max_decode_length - self.decoded_length

    def should_check_completion(self) -> bool:
        """Check if we're at a page boundary (every PAGE_SIZE tokens in decoding)."""
        return self.decoded_length > 0 and self.decoded_length % self.PAGE_SIZE == 0

    def check_completion(self, eos_token_id: int) -> bool:
        """
        Check if sequence should be marked as completed.
        
        Args:
            eos_token_id: The EOS token ID to check against
            
        Returns:
            True if sequence is complete (EOS reached or max length)
        """
        if self.decoded_length >= self.max_decode_length:
            return True
        
        if self.eos_reached:
            return True
            
        return False

    def __repr__(self) -> str:
        return (
            f"SequenceEntry(uuid={self.uuid}, global_idx={self.global_idx}, "
            f"status={self.status.name}, decoded={self.decoded_length}/{self.max_decode_length}, "
            f"ctx_len={self.current_context_length}, gpu_pages={self.gpu_pages_allocated}, "
            f"host_cap={self.host_token_capacity}, host_pages={self.host_pages_allocated})"
        )


# ============ Status transition plans ============
#
# A sequence's status changes only through ``SequenceBatch.apply``, which
# consumes one of these plans. They are defined here, next to the batch that
# applies them, so this module never imports upward; the admission package
# (``batchgen.worker.admission.plan``) re-exports them.


class StatusEdge(str, Enum):
    """Which decision produced a ``TransitionPlan``."""

    #: A request enters the batch.
    INTAKE = "intake"
    #: A prefill wave starts (IN_PREFILL) or finishes (PREFILLED).
    PREFILL = "prefill"
    #: Sequences are admitted into decode (IN_DECODE).
    DECODE_ENTRY = "decode_entry"
    #: A page-boundary decision evicts sequences or puts them on hold.
    BOUNDARY = "boundary"
    #: The capacity watermark puts decoding sequences on hold.
    CAPACITY_HOLD = "capacity_hold"
    #: Sequences finish (COMPLETED).
    COMPLETION = "completion"


@dataclass(frozen=True)
class Transition:
    """Move one sequence, by uuid, to status ``to``."""

    uuid: str
    to: SequenceStatus


@dataclass(frozen=True)
class TransitionPlan:
    """An ordered set of status transitions produced by one decision.

    ``transitions`` is applied in order and the order is part of the contract.
    ``payload`` is reserved for edge-specific data in later slices.
    """

    edge: StatusEdge
    transitions: Tuple[Transition, ...]
    payload: Optional[object] = None

    def __post_init__(self) -> None:
        if not isinstance(self.transitions, tuple):
            raise TypeError(
                f"TransitionPlan.transitions must be a tuple, got "
                f"{type(self.transitions).__name__}"
            )

    @property
    def advances(self) -> bool:
        return bool(self.transitions)


@dataclass(frozen=True)
class RejectedTransition:
    """A transition ``SequenceBatch.apply`` did not perform, and why."""

    transition: Transition
    reason: str


#: Process-wide monotone source for ``SequenceBatch.composition_epoch``. A
#: per-instance counter starting at 0 would let a freshly constructed batch
#: collide with a cached epoch taken from the batch it replaced, so the epoch is
#: unique across instances as well as across mutations.
_COMPOSITION_EPOCHS = itertools.count(1)


class SequenceBatch:
    __slots__ = (
        'sequences', '_status_index', '_rank_index', '_gid_index',
        '_composition_epoch',
    )

    def __init__(self):
        self.sequences: Dict[str, SequenceEntry] = {}
        self._status_index: Dict[SequenceStatus, Set[str]] = {
            status: set() for status in SequenceStatus
        }
        self._rank_index: Dict[int, Set[str]] = {}
        # Third maintained index: global_idx -> entry. ``global_idx`` is
        # assigned once in SequenceEntry.__init__ and never reassigned, so the
        # only events that can change this mapping are the membership changes
        # below. Decode resolves host-KV append metadata by global_idx every
        # step; without this index that call site rebuilt the whole mapping
        # per step.
        self._gid_index: Dict[int, SequenceEntry] = {}
        # Monotone membership stamp. Decode keeps per-request sampling-parameter
        # tensors resident on device and may only reuse them while the ordered
        # row set is unchanged; `sampling_params` is immutable per sequence, so
        # the values can change only when membership does. Bumped here and in
        # the only two methods that mutate `self.sequences`, so no caller can
        # forget it. Does NOT cover row order -- that is the decode-side row
        # epoch in `batchgen.worker.sampling_residency`.
        self._composition_epoch: int = next(_COMPOSITION_EPOCHS)

    @property
    def composition_epoch(self) -> int:
        """Stamp that changes whenever batch membership changes."""
        return self._composition_epoch

    def add_sequence(self, sequence: SequenceEntry) -> None:
        # Handle UUID collision: if a sequence with this uuid already exists,
        # clean it out of the status and rank indices first. Otherwise the old
        # status entry lingers (e.g., COMPLETED) even after the dict is
        # overwritten, corrupting all_completed() and status-based queries.
        # This matters for pool mode when multiple batches reuse request_ids
        # (e.g., mmlu-0..mmlu-31).
        existing = self.sequences.get(sequence.uuid)
        if existing is not None:
            self._status_index[existing.status].discard(sequence.uuid)
            if (existing.assigned_rank is not None
                    and existing.assigned_rank in self._rank_index):
                self._rank_index[existing.assigned_rank].discard(sequence.uuid)
            # The replaced entry may have carried a different global_idx; drop
            # its gid slot so no index entry outlives its sequence.
            if self._gid_index.get(existing.global_idx) is existing:
                del self._gid_index[existing.global_idx]
        self.sequences[sequence.uuid] = sequence
        self._status_index[sequence.status].add(sequence.uuid)
        if sequence.assigned_rank is not None:
            if sequence.assigned_rank not in self._rank_index:
                self._rank_index[sequence.assigned_rank] = set()
            self._rank_index[sequence.assigned_rank].add(sequence.uuid)
        # Admission reuses a gid only after its previous owner was removed, so
        # a live collision is not expected here. Overwriting keeps the same
        # resolution a dict comprehension over ``self.sequences`` would give
        # (last writer wins) instead of inventing a new failure mode.
        self._gid_index[sequence.global_idx] = sequence
        self._composition_epoch = next(_COMPOSITION_EPOCHS)

    def remove_sequence(self, uuid: str) -> Optional[SequenceEntry]:
        """Remove a sequence from the batch and all indices."""
        # Bumped unconditionally, before the lookup: a removal that found
        # nothing changed no membership, but making the stamp depend on the
        # outcome would turn "this path cannot change membership" into a thing
        # every future edit has to re-establish.
        self._composition_epoch = next(_COMPOSITION_EPOCHS)
        seq = self.sequences.pop(uuid, None)
        if seq:
            self._status_index[seq.status].discard(uuid)
            if seq.assigned_rank is not None and seq.assigned_rank in self._rank_index:
                self._rank_index[seq.assigned_rank].discard(uuid)
            # Delete only while the gid still resolves to this entry: a later
            # add_sequence may already have taken the slot.
            if self._gid_index.get(seq.global_idx) is seq:
                del self._gid_index[seq.global_idx]
        return seq

    def get_sequence(self, uuid: str) -> Optional[SequenceEntry]:
        return self.sequences.get(uuid, None)

    def get_sequence_by_global_idx(self, global_idx: int) -> Optional[SequenceEntry]:
        """Resolve a sequence by its immutable ``global_idx``."""
        return self._gid_index.get(global_idx, None)

    def plan_transitions(
        self, uuids, to: SequenceStatus
    ) -> Tuple[Tuple[Transition, ...], Tuple[str, ...]]:
        """Plan moving ``uuids`` to ``to``, skipping no-op transitions.

        Returns ``(transitions, missing)``. ``transitions`` keeps input order
        and holds one entry per uuid that is in the batch, is not already in
        ``to`` and is not ``COMPLETED``. A uuid repeated in ``uuids`` is
        planned once: after its first transition is applied it is already in
        ``to``. ``missing`` lists, in input order, the uuids not in the batch.
        """
        transitions: List[Transition] = []
        missing: List[str] = []
        planned: Set[str] = set()
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq is None:
                missing.append(uuid)
                continue
            if seq.status == to or uuid in planned:
                continue
            if seq.status == SequenceStatus.COMPLETED:
                continue
            planned.add(uuid)
            transitions.append(Transition(uuid, to))
        return tuple(transitions), tuple(missing)

    def apply(self, plan: TransitionPlan) -> Tuple[RejectedTransition, ...]:
        """Apply ``plan`` in order; the only place a sequence status changes.

        An unknown uuid raises ``KeyError``. A transition the sequence rejects
        (``ValueError`` from ``status_transition``) is recorded and the next
        transition is still applied; the caller decides whether a rejection is
        fatal.
        """
        rejected: List[RejectedTransition] = []
        for transition in plan.transitions:
            uuid = transition.uuid
            if uuid not in self.sequences:
                raise KeyError(f"Sequence with UUID {uuid} not found.")
            seq = self.sequences[uuid]
            old_status = seq.status
            try:
                seq.status_transition(transition.to)  # Validates transition
            except ValueError as exc:
                rejected.append(RejectedTransition(transition, str(exc)))
                continue
            self._status_index[old_status].discard(uuid)
            self._status_index[transition.to].add(uuid)
        return tuple(rejected)

    def assign_rank(self, uuid: str, rank: int) -> None:
        if uuid not in self.sequences:
            raise KeyError(f"Sequence with UUID {uuid} not found.")
        
        seq = self.sequences[uuid]
        old_rank = seq.assigned_rank
        
        if old_rank is not None and old_rank in self._rank_index:
            self._rank_index[old_rank].discard(uuid)
        
        if rank not in self._rank_index:
            self._rank_index[rank] = set()
        self._rank_index[rank].add(uuid)
        
        seq.assigned_rank = rank

    def get_sequences_by_status(self, status: SequenceStatus) -> List[str]:
        return sorted(self._status_index[status])

    def get_sequences_for_rank(self, rank: int) -> List[str]:
        rank_seqs = self._rank_index.get(rank, set())
        return sorted(rank_seqs, key=lambda uuid: self.sequences[uuid].global_idx)

    def get_sequences_for_rank_with_status(
        self, rank: int, status: SequenceStatus
    ) -> List[str]:
        rank_seqs = self._rank_index.get(rank, set())
        status_seqs = self._status_index[status]
        return sorted(
            rank_seqs & status_seqs,
            key=lambda uuid: self.sequences[uuid].global_idx,
        )

    def get_resumable_sequences(self) -> List[str]:
        """
        Get sequences that can be loaded/resumed into GPU decode.
        Includes both PREFILLED (never started decode) and ON_HOLD (paused).
        
        Returns:
            List of UUIDs for resumable sequences
        """
        prefilled = self._status_index[SequenceStatus.PREFILLED]
        on_hold = self._status_index[SequenceStatus.ON_HOLD]
        return list(prefilled | on_hold)

    def get_resumable_sequences_for_rank(self, rank: int) -> List[str]:
        """
        Get resumable sequences assigned to a specific rank.
        
        Args:
            rank: The rank to filter by
            
        Returns:
            List of UUIDs for resumable sequences on this rank
        """
        rank_seqs = self._rank_index.get(rank, set())
        prefilled = self._status_index[SequenceStatus.PREFILLED]
        on_hold = self._status_index[SequenceStatus.ON_HOLD]
        resumable = prefilled | on_hold
        return list(rank_seqs & resumable)

    def create_view(self, uuids: List[str]) -> 'SequenceBatch':
        view = SequenceBatch()
        for uuid in uuids:
            if uuid in self.sequences:
                seq = self.sequences[uuid]
                view.sequences[uuid] = seq
                view._status_index[seq.status].add(uuid)
                view._gid_index[seq.global_idx] = seq
                if seq.assigned_rank is not None:
                    if seq.assigned_rank not in view._rank_index:
                        view._rank_index[seq.assigned_rank] = set()
                    view._rank_index[seq.assigned_rank].add(uuid)
        # The view is populated by direct index writes rather than through
        # add_sequence, so stamp it once at the end. A view is never the
        # worker's `global_batch`, but an epoch that does not describe its own
        # contents would be a trap for whoever reuses this next.
        view._composition_epoch = next(_COMPOSITION_EPOCHS)
        return view

    # ============ Convenience Status Check Methods ============

    def has_queueing(self) -> bool:
        return len(self._status_index[SequenceStatus.QUEUEING]) > 0

    def has_prefilled(self) -> bool:
        return len(self._status_index[SequenceStatus.PREFILLED]) > 0

    def has_in_decode(self) -> bool:
        return len(self._status_index[SequenceStatus.IN_DECODE]) > 0

    def has_on_hold(self) -> bool:
        """Check if there are sequences paused due to GPU memory pressure."""
        return len(self._status_index[SequenceStatus.ON_HOLD]) > 0

    def has_resumable(self) -> bool:
        """Check if there are sequences that can be loaded/resumed into GPU."""
        return self.has_prefilled() or self.has_on_hold()

    def has_evicted(self) -> bool:
        """Check if there are sequences evicted from host KV awaiting recompute."""
        return len(self._status_index[SequenceStatus.EVICTED]) > 0

    def all_completed(self) -> bool:
        return len(self._status_index[SequenceStatus.COMPLETED]) == len(self.sequences)

    def count_by_status(self, status: SequenceStatus) -> int:
        return len(self._status_index[status])

    # ============ Page Calculation Methods ============

    def get_total_pages_for_sequences(self, uuids: List[str]) -> int:
        """Compute total pages required for given sequences (full KV budget)."""
        total = 0
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq:
                total += seq.get_pages_required()
        return total

    def get_current_pages_used_for_sequences(self, uuids: List[str]) -> int:
        """Compute total pages currently used by given sequences."""
        total = 0
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq:
                total += seq.get_current_pages_used()
        return total

    def get_two_page_buffer_pages_for_sequences(self, uuids: List[str]) -> int:
        """
        Compute total GPU pages needed for two-page buffer design.
        
        Args:
            uuids: List of sequence UUIDs
            
        Returns:
            Total pages needed for all sequences with two-page buffer
        """
        total = 0
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq:
                total += seq.get_gpu_pages_for_two_page_buffer()
        return total

    def get_total_gpu_pages_allocated(self, uuids: List[str]) -> int:
        """
        Get total GPU pages currently allocated for given sequences.
        
        Args:
            uuids: List of sequence UUIDs
            
        Returns:
            Total GPU pages allocated
        """
        total = 0
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq:
                total += seq.gpu_pages_allocated
        return total

    def get_sequences_needing_gpu_extension(self, uuids: List[str]) -> List[str]:
        """
        Get sequences that need GPU page extension to maintain two-page buffer.
        
        Args:
            uuids: List of sequence UUIDs to check
            
        Returns:
            List of UUIDs that need extension
        """
        need_extension = []
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq and seq.needs_gpu_page_extension():
                need_extension.append(uuid)
        return need_extension

    # ============ Batch Operations ============

    def reset_gpu_allocations_for_sequences(self, uuids: List[str]) -> None:
        """
        Reset GPU page allocation tracking for sequences being put ON_HOLD.
        
        Args:
            uuids: List of sequence UUIDs
        """
        for uuid in uuids:
            seq = self.sequences.get(uuid)
            if seq:
                seq.reset_gpu_allocation()

    def __len__(self) -> int:
        return len(self.sequences)

    def __iter__(self):
        return iter(self.sequences.values())

    def __repr__(self) -> str:
        status_counts = {s.name: self.count_by_status(s) for s in SequenceStatus}
        return f"SequenceBatch(total={len(self)}, {status_counts})"
