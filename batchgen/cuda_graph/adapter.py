"""Model-side CUDA-graph contract.

Each model that supports full-model / per-layer / segmented CUDA-graph decode
ships a `ModelCudaGraphAdapter` implementation. The worker holds at most one
adapter (returned by the model's `Initializer.get_cuda_graph_adapter`) and
routes every graph-related decision through it.

The contract is intentionally minimal: utilities under
`batchgen.cuda_graph.composition` provide reusable building blocks so
adapters compose existing `CapturableSegment` implementations instead of
reimplementing graph wiring.

CUDA-graph activation in production is gated solely by the server-side
`--enable-cuda-graph` flag. Mode selection within an enabled adapter is
automatic: the adapter advertises the modes it has completed integration for
(`advertised_modes`), and the worker selects the highest-preferred mode
whose buckets are captured and whose runtime preconditions are met for the
current batch. Eager is always the implicit fallback.

The compare/timing/probe facilities (`DebugOpts`, `compare_decode_outputs`,
`StepTimingRecorder`) are formal infrastructure for bringing up new models:
land eager first, then port modes one-by-one with eager-vs-graph parity
proven at each step.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, Hashable, Iterable, List, Literal, Optional, Sequence, Tuple

import torch

from batchgen.cuda_graph.graph_manager import (
    BatchSizeBucketing,
    CapturableSegment,
    CUDAGraphManager,
)


# ---------------------------------------------------------------------------
# Graph mode enum
# ---------------------------------------------------------------------------

class GraphMode(str, Enum):
    """Decode-time graph granularity for a single step.

    The order EAGER < SEGMENTED < LAYER < WHOLE_MODEL is the natural growth
    path described in the contract: a model may advertise any subset, and
    the worker prefers the highest mode whose preconditions hold.
    """
    EAGER = "eager"
    SEGMENTED = "segmented"
    LAYER = "layer"
    WHOLE_MODEL = "whole_model"


# ---------------------------------------------------------------------------
# Per-step state passed worker -> adapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BatchState:
    """Snapshot of the per-step decode state the adapter needs.

    Constructed once per decode step by the worker. Adapters MUST NOT reach
    into worker attributes outside what BatchState exposes: this is the only
    coupling point between the worker and the adapter for runtime decisions.
    """
    local_bsz: int
    max_rank_bsz: int
    rank_token_counts: Optional[torch.Tensor]
    cache_seqlens: Optional[torch.Tensor]
    position_ids: Optional[torch.Tensor]
    max_seqlen: int
    cur_batch_sequence_ids: Tuple[int, ...]
    gpu_kv_manager: Any
    decode_iter: int
    input_ids: Optional[torch.Tensor] = None
    device: Optional[torch.device] = None
    attention_mask: Optional[torch.Tensor] = None
    graph_required: bool = False
    debug_values: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# Mode-selection result
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GraphDecision:
    """Result of `adapter.eligibility(batch_state)`.

    `reason` is a debug breadcrumb, not a control-flow input — the worker
    branches on `mode` alone. `fail_on_eager` is set when a required graph
    is unexpectedly unavailable (fail-loud). `span_exceeded` carries
    ``(current_max_seqlen, captured_max_seqlen)`` when an eager fallback is
    an expected long-context span overrun that should trigger the rate-limited
    span warning instead of raising.
    """
    mode: GraphMode
    bucket: Optional[int]
    reason: str = ""
    fail_on_eager: bool = False
    span_exceeded: Optional[Tuple[int, int]] = None


# ---------------------------------------------------------------------------
# Developer/maintainer debug options
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DebugOpts:
    """Developer-facing observability switches.

    Parsed by `batchgen.cuda_graph.flags.DecodeGraphFlags`. MUST NOT influence
    mode selection or sampled tokens — these are observability-only by
    contract (see `cuda_graph_contract.md` §E).
    """
    compare_against_eager: bool = False
    fail_on_mismatch: bool = False
    log_path_breadcrumbs: bool = False
    timing: bool = False
    compare_atol: float = 1e-2
    compare_rtol: float = 1e-2
    probe_layers: Tuple[int, ...] = ()


# ---------------------------------------------------------------------------
# Segment bundle returned by build_segments
# ---------------------------------------------------------------------------

@dataclass
class SegmentBundle:
    """Named `CapturableSegment` instances an adapter has built.

    A model returns the subset of modes it supports. Names are namespaced by
    adapter (e.g. "glm5/whole_model", "glm5/layer_0", "glm5/attn_0"). The
    worker registers exactly these names with `CUDAGraphManager`.

    `shared_resources` holds objects that outlive a single segment (e.g.
    `Glm5MoEGraphBufferPool`) so `release_all` can drop them after teardown.
    """
    attn: Dict[str, CapturableSegment] = field(default_factory=dict)
    moe: Dict[str, CapturableSegment] = field(default_factory=dict)
    layer: Dict[str, CapturableSegment] = field(default_factory=dict)
    whole_model: Optional[CapturableSegment] = None
    shared_resources: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Capture-strategy contracts (GraphRuntime._setup_cuda_graphs -> adapter)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CaptureSetupContext:
    """Worker-free frozen snapshot passed to `ModelCudaGraphAdapter` during capture.

    Carries zero `BatchGenWorker` references: adapters receive only the model,
    config, KV manager, rank/geometry metadata, and narrow lifecycle callbacks
    owned by the graph setup orchestrator.
    """
    model: Any
    model_name: str
    model_config: Any
    engine_config: Any
    args: Any
    bucketing: BatchSizeBucketing
    gpu_kv_manager: Any
    core_engine: Any
    device: torch.device
    rank: int
    world_size: int
    local_bsz: int
    max_bsz: int
    rank_token_counts: Optional[torch.Tensor]
    disable_decode_host_kv_staging: bool
    deployment_context_tokens: int
    criticality_probe_request: Any
    criticality_probe_recapture: bool
    cur_batch: Tuple[int, ...] = ()
    current_max_seqlen: int = 0
    capture_attempted: bool = False
    failed_buckets: frozenset = field(default_factory=frozenset)
    existing_signature: Any = None
    debug_values: Optional[Dict[str, Any]] = None
    bind_capture_kv_manager: Optional[Callable[[Any], None]] = None
    bind_capture_kv_managers: Optional[Callable[[Any, Any], None]] = None
    warn_span_exceeded: Optional[Callable[[int, int], None]] = None
    required_tokens_fn: Optional[Callable[[Sequence[int], int], int]] = None
    deployment_context_tokens_fn: Optional[Callable[[], int]] = None
    release_stale_graph_state: Optional[Callable[..., None]] = None


@dataclass(frozen=True)
class CaptureReuseDecision:
    """Result of `adapter.check_capture_reuse(...)`.

    `action`:
      - ``"capture"``: proceed to capture ``capture_buckets``.
      - ``"reuse"``: existing graphs cover all requested buckets; skip capture.
      - ``"defer"``: wrapper/batch state not yet bound; skip capture without
        marking the attempt complete.
      - ``"skip_eager"``: fall back to eager for this batch without recapturing.
    """
    action: Literal["reuse", "capture", "defer", "skip_eager"]
    capture_buckets: Tuple[int, ...] = ()
    reason: str = ""
    mark_capture_attempted: bool = False
    runtime_flags: Tuple[Tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CapturePlan:
    """Model-owned capture plan executed by `GraphRuntime._setup_cuda_graphs`.

    `GraphRuntime` owns `CUDAGraphManager` creation, segment registration, K1
    capture-once gating, collective barriers, `warmup_and_capture_*`, and OOM
    handling; the adapter supplies the segments, bucket order, and pre/post
    model hooks.
    """
    segments: Tuple[Tuple[str, CapturableSegment], ...]
    whole_model_segment: Optional[CapturableSegment] = None
    whole_model_segment_name: Optional[str] = None
    whole_model_graph: bool = True
    capture_buckets: Tuple[int, ...] = ()
    per_bucket_capture: bool = False
    requires_collective_barrier: bool = True
    max_seqlen_cap: int = 0
    criticality_probe: Optional[Any] = None
    update_criticality_probe: bool = False
    release_stale_before_capture: bool = False
    runtime_flags: Tuple[Tuple[str, Any], ...] = ()
    oom_reset_flags: Tuple[Tuple[str, Any], ...] = ()
    oom_failed_bucket_attr: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Adapter ABC
# ---------------------------------------------------------------------------

class ModelCudaGraphAdapter(ABC):
    """Contract every model implements to plug into the worker's graph machinery.

    Implementations live in `batchgen/models/<family>/<model>/cuda_graph_adapter.py`.
    See `batchgen_design/cuda_graph/cuda_graph_contract.md` for the full design
    and `batchgen_design/cuda_graph/MODULE.md` for the new-model bring-up
    checklist.
    """

    # ---- Boot-time ------------------------------------------------------

    @abstractmethod
    def is_supported(self, engine_config: Any) -> bool:
        """Return True if this adapter can run any non-eager mode on `engine_config`.

        Must be cheap. Called once at worker boot to decide whether to
        construct segments at all.
        """

    @abstractmethod
    def select_buckets(self, engine_config: Any) -> List[int]:
        """Bucket sizes to capture for this adapter.

        Typically derived from `engine_config.max_batch_size` via
        `batchgen.cuda_graph.buckets.generate_bucket_sizes`.
        """

    @abstractmethod
    def advertised_modes(self) -> List[GraphMode]:
        """Modes this adapter has completed integration for.

        Ordered from highest preference (WHOLE_MODEL) to lowest fallback. The
        list MUST contain at least one non-EAGER mode for the adapter to be
        useful; an adapter under development MAY advertise only LAYER or
        SEGMENTED. EAGER is the implicit terminal fallback and is not
        included in this list.

        The worker walks this list in order; the first mode whose
        `eligibility` returns a non-EAGER decision wins. Fallbacks log a
        one-shot warning per `(preferred_mode, fallback_mode, reason)`.
        """

    @abstractmethod
    def build_segments(
        self,
        *,
        model: torch.nn.Module,
        bucketing: BatchSizeBucketing,
        gpu_kv_manager: Any,
        world_size: int,
        rank: int,
        device: torch.device,
        max_seqlen_cap: int,
    ) -> SegmentBundle:
        """Construct every `CapturableSegment` the adapter advertises.

        Called once per server lifetime (re-called on hot reload). The
        returned bundle's segments are registered with `CUDAGraphManager` by
        the worker.
        """

    # ---- Capture-time ---------------------------------------------------

    @abstractmethod
    def capture_signature(
        self,
        *,
        bucket: int,
        gpu_kv_manager: Any,
        max_seqlen: int,
    ) -> Hashable:
        """Hashable fingerprint of everything material to a captured graph.

        Must include at least: page-table storage IDs, page sizes, bucket
        size, dtype, max_seqlen, world_size, num_heads. A change in the
        signature invalidates the captured graph; the worker re-captures or
        falls back to eager.
        """

    @abstractmethod
    def capture_inputs_for(
        self,
        *,
        bucket: int,
        segment_name: str,
        batch_state: BatchState,
    ) -> Dict[str, torch.Tensor]:
        """Runtime inputs to bind into static buffers before warmup+capture.

        Returned dict keys MUST match the segment's
        `get_static_input_specs(bucket)` keys exactly. Tensors are copied
        into the segment's static buffers by the manager.
        """

    # ---- Capture lifecycle (GraphRuntime._setup_cuda_graphs seam) -------

    def check_capture_reuse(
        self,
        existing_manager: Optional[CUDAGraphManager],
        setup_ctx: CaptureSetupContext,
    ) -> CaptureReuseDecision:
        """Decide whether to capture, reuse, defer, or skip to eager.

        Default requests fresh capture for all buckets in ``setup_ctx.bucketing``.
        Models with batch-bound signatures or failed-bucket quarantine override
        this method.
        """
        return CaptureReuseDecision(
            action="capture",
            capture_buckets=tuple(int(b) for b in setup_ctx.bucketing.bucket_sizes),
            reason="default_capture",
        )

    def prepare_capture(
        self,
        setup_ctx: CaptureSetupContext,
        capture_buckets: Sequence[int],
    ) -> CapturePlan:
        """Run model-owned pre-warm, KV-manager binding, and segment construction.

        Called by `GraphRuntime._setup_cuda_graphs` AFTER the K1 capture-once
        gate and AFTER any stale graph release, and BEFORE `CUDAGraphManager`
        registration and warmup/capture.

        Adapters MUST NOT invoke `torch.cuda.CUDAGraph`, `capture_begin`, or
        `warmup_and_capture_*` here: graph capture remains owned exclusively by
        `GraphRuntime` and `CUDAGraphManager` (K1).
        """
        max_rope_len = int(
            getattr(setup_ctx.model_config, "max_position_embeddings", 131072)
        )
        if setup_ctx.bind_capture_kv_manager is not None:
            setup_ctx.bind_capture_kv_manager(setup_ctx.gpu_kv_manager)
        bundle = self.build_segments(
            model=setup_ctx.model,
            bucketing=setup_ctx.bucketing,
            gpu_kv_manager=setup_ctx.gpu_kv_manager,
            world_size=setup_ctx.world_size,
            rank=setup_ctx.rank,
            device=setup_ctx.device,
            max_seqlen_cap=max_rope_len,
        )
        segments: List[Tuple[str, CapturableSegment]] = []
        whole_name: Optional[str] = None
        if bundle.whole_model is not None:
            whole_name = "whole_model"
            segments.append((whole_name, bundle.whole_model))
        else:
            for mapping in (bundle.attn, bundle.moe, bundle.layer):
                for seg_name, seg in mapping.items():
                    segments.append((seg_name, seg))
        return CapturePlan(
            segments=tuple(segments),
            whole_model_segment=bundle.whole_model,
            whole_model_segment_name=whole_name,
            whole_model_graph=bundle.whole_model is not None,
            capture_buckets=tuple(int(b) for b in capture_buckets),
            per_bucket_capture=False,
            requires_collective_barrier=True,
            max_seqlen_cap=max_rope_len,
        )

    def bind_capture_inputs(
        self,
        segment: Optional[CapturableSegment],
        bucket: int,
        setup_ctx: CaptureSetupContext,
    ) -> None:
        """Bind per-bucket static inputs before `warmup_and_capture_buckets`.

        Called only when `CapturePlan.per_bucket_capture` is True. Default is a
        no-op.
        """
        return

    def on_capture_oom(
        self,
        bucket: Optional[int],
        manager: CUDAGraphManager,
        exc: BaseException,
        setup_ctx: CaptureSetupContext,
    ) -> bool:
        """Model-owned OOM cleanup hook after `manager.drop_bucket(bucket)`.

        Returns ``True`` to suppress the OOM and fall back to eager decode, or
        ``False`` to re-raise (fail-loud default).
        """
        return False

    def post_capture_finalize(
        self,
        manager: CUDAGraphManager,
        plan: CapturePlan,
        setup_ctx: CaptureSetupContext,
    ) -> Dict[str, Any]:
        """Post-capture bookkeeping after `warmup_and_capture_*` succeeds.

        Records capture signatures, applies any model-owned post-capture state
        transitions (e.g. clearing capture flags, releasing eager MoE buffers),
        and optionally returns a mapping of `GraphRuntime` compatibility fields
        to publish alongside the manager.
        """
        record_capture = getattr(self, "record_capture", None)
        if record_capture is not None and plan.whole_model_segment_name is not None:
            for bucket in plan.capture_buckets:
                sig = self.capture_signature(
                    bucket=int(bucket),
                    gpu_kv_manager=setup_ctx.gpu_kv_manager,
                    max_seqlen=int(plan.max_seqlen_cap),
                )
                record_capture(
                    segment_name=plan.whole_model_segment_name,
                    bucket=int(bucket),
                    signature=sig,
                )
        return {}

    # ---- Step-time ------------------------------------------------------

    def validate_decode_batch_admission(
        self,
        decode_batch: Sequence[int],
        global_batch: Any,
    ) -> None:
        """Validate that admitted decode sequences fit this graph lifetime.

        Default is a no-op. Models with span-restricted captures (e.g. an
        ``all_short`` DSA graph lifetime) override to fail loud before decode
        starts.
        """
        return

    def needs_capture_for_batch(
        self,
        existing_manager: Optional[CUDAGraphManager],
        *,
        max_rank_bsz: int,
        gpu_kv_manager: Any,
        log_state_change: bool = False,
        rank: int = 0,
    ) -> bool:
        """Return True if this decode batch requires a (re-)capture before decoding.

        Default returns False (the generic warmup trigger suffices). Models
        that check per-bucket capture coverage and page-table signatures
        override this method.
        """
        return False

    def on_decode_step_pre_forward(
        self,
        *,
        manager: Optional[CUDAGraphManager],
        local_bsz: int,
        max_rank_bsz: int,
        rank_counts: Any,
        gpu_kv_manager: Any,
        decode_iter: int,
        rank: int,
        graph_required: bool = False,
    ) -> None:
        """Optional model-specific pre-forward diagnostics before replay/eager.

        MUST be a cheap cached-flag check in steady decode with zero host sync.
        """
        return

    def decode_eager_forward(
        self,
        model: Any,
        new_tokens: torch.Tensor,
        *,
        attention_mask: Any,
        position_ids: Any,
    ) -> Any:
        """Run eager decode forward when no CUDA graph replays this step."""
        return model(
            new_tokens,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=False,
        )

    @abstractmethod
    def eligibility(self, batch_state: BatchState) -> GraphDecision:
        """Pick the best mode for this step.

        Walks `advertised_modes()` in order; returns the first whose bucket
        is captured AND whose runtime preconditions are met (page-table
        storage matches `capture_signature`, `max_rank_bsz` fits within the
        max bucket, etc.).

        Returns `GraphDecision(mode=EAGER, ...)` when no captured graph
        applies. The `reason` field MUST document the rejection cause when
        the decision is EAGER or when a fallback occurred.
        """

    @abstractmethod
    def prepare_replay_inputs(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        segment_name: str,
    ) -> Dict[str, torch.Tensor]:
        """Build the kwargs dict for `manager.replay(segment_name, ...)`.

        Returned dict keys MUST match the segment's
        `get_static_input_specs(decision.bucket)` keys exactly.
        """

    @abstractmethod
    def stage_post_graph_kv(
        self,
        *,
        decision: GraphDecision,
        batch_state: BatchState,
        graph_outputs: Dict[str, torch.Tensor],
    ) -> None:
        """Stage KV writes from the captured graph into the host KV cache.

        Implementations MUST use the segment's contiguous primary/aux KV
        staging tensors (one clone per kv stream, not one per layer — see
        `cuda_graph_contract.md` §A finding #6).

        Implementations MUST invoke `AttnWrapperBase.kv_append_callback` and
        `kv_append_callback_aux` with the cloned tensors so the existing
        async D2H offload path remains intact.

        A KV stream whose host region is page-split FP8 stages a SECOND
        tensor: the fp32 per-token scales. It is cloned per stream like the
        keys and passed as the aux callback's trailing `scale_tensor`, because
        that host region requires the keys and their scales together (and an
        AoS region rejects scales).
        """

    # ---- Compare / debug ------------------------------------------------

    @abstractmethod
    def run_eager_reference(
        self,
        *,
        segment_name: str,
        batch_state: BatchState,
        captured_inputs: Dict[str, torch.Tensor],
        probe_layers: Iterable[int] = (),
    ) -> Dict[str, torch.Tensor]:
        """Run the same computation as the captured graph on the eager path.

        Used by `batchgen.cuda_graph.compare.compare_decode_outputs` and by
        the bring-up workflow ("land eager first, then port modes with
        compare green at each step").

        Contract:

        * MUST consume the exact `captured_inputs` dict the graph replay
          used (no test-side rewrite of inputs).
        * MUST NOT mutate KV state: implementations run against cloned KV
          views and MUST NOT call `kv_append_callback`.
        * MUST emit the same output dict keys and dtypes as the graph
          segment's `forward`.
        * When `probe_layers` is non-empty, additionally returns
          `hidden_states_layer_<i>` for each probed layer index `i`.

        Every mode in `advertised_modes()` MUST have a working eager
        reference; this is the bring-up gate's load-bearing requirement.
        """

    def debug_options(self, batch_state: BatchState) -> DebugOpts:
        """Return developer/maintainer debug options for this step.

        Default returns `DebugOpts()` (all observability off — production
        path is unchanged). Adapters override to read
        `batchgen.cuda_graph.flags.DecodeGraphFlags` plus any per-batch
        overrides from `AttnWrapperBase.batchgen_debug` whose keys match
        the `decode_graph_*` namespace.

        Adapters MAY add adapter-specific knobs but MUST NOT influence mode
        selection or sampled tokens through this method (see contract §E
        guarantee #1).
        """
        return DebugOpts()

    # ---- Decode criticality probe (optional) ------------------------------
    #
    # A probe inserts spin nodes into the captured decode graph and sweeps
    # their duration across replays to measure how much of each op's time is
    # on the step's critical path. The request (its batchgen_debug flag, its
    # validation) and the probe itself are model-specific; the worker only
    # records the round's request, folds it into the capture decision, and
    # drives the probe it is handed at replay. Adapters without a probe keep
    # these defaults: every request is None and nothing is ever installed.

    def criticality_probe_request(
        self, batchgen_debug: Any, *, graph_enabled: bool
    ) -> Optional[Hashable]:
        """The probe a batch's merged ``batchgen_debug`` requests, or None.

        Returns a hashable request (equal requests capture identical graphs).
        An adapter with a probe raises ``ValueError`` for a malformed request
        and for one the configuration cannot serve (``graph_enabled`` False).
        Called once per decode configure and, while a round runs with debug
        flags, once per step, so it must be cheap for an unchanged request.
        """
        return None

    def set_criticality_probe_request(self, request: Optional[Hashable]) -> None:
        """Record the round's request; an adapter with a probe makes it part
        of ``capture_signature``. ``None`` is the only request the default
        accepts."""
        if request is not None:
            raise RuntimeError(
                f"{type(self).__name__} implements no criticality probe but was "
                "handed a request for one")

    def install_criticality_probe(
        self,
        request: Hashable,
        *,
        whole_model_segment: Any,
        device: torch.device,
    ) -> Any:
        """Build the probe for ``request`` and install it in the segment.

        Called before warmup and capture. The returned object exposes
        ``signature()`` (== ``request``), ``begin_round()``,
        ``before_replay(step) -> tag`` (enqueues no more than an async copy on
        the current stream), ``record(tag, elapsed_ms)`` and ``report()``.
        """
        raise RuntimeError(
            f"{type(self).__name__} implements no criticality probe")

    # ---- Release --------------------------------------------------------

    def release_all(self, *, manager: Optional[CUDAGraphManager]) -> None:
        """Drop every captured bucket and release adapter-owned buffers.

        Default implementation iterates `manager.bucketing.bucket_sizes` and
        calls `manager.drop_bucket(bucket)` — adapters override only to
        release shared resources outside any single segment's scope.
        """
        if manager is None:
            return
        bucketing = getattr(manager, "bucketing", None)
        if bucketing is None:
            return
        for bucket in list(bucketing.bucket_sizes):
            manager.drop_bucket(int(bucket))

    def release_context(self) -> None:
        """Drop per-batch Python references collected at `build_segments`.

        Worker calls this from `deep_free_model_memory()` on the decode→
        prefill edge, BEFORE `torch.cuda.empty_cache()`. The adapter MUST
        null out references to model / segments / KV manager / bucketing
        so the allocator can release their backing tensors; captured CUDA
        graphs are released via `release_all` on the boot path and are
        not in scope here.

        Default no-op for adapters that hold no per-batch state."""
        return


# ---------------------------------------------------------------------------
# Initializer protocol (duck-typed; no inheritance required)
# ---------------------------------------------------------------------------

from typing import Protocol, runtime_checkable


@runtime_checkable
class HasCudaGraphAdapter(Protocol):
    """Protocol every model `*Initializer` may implement to expose an adapter.

    Existing initializers (`GLM5Initializer`, `DeepseekV3Initializer`,
    `MiniMaxM25Initializer`, etc.) do not share a base class today. Rather
    than forcing inheritance, the worker uses duck-typing:

        adapter = getattr(initializer, "get_cuda_graph_adapter", lambda: None)()

    Initializers that don't implement the method return `None` by default;
    the worker takes the eager path.
    """

    def get_cuda_graph_adapter(self) -> Optional[ModelCudaGraphAdapter]:
        ...


__all__ = [
    "GraphMode",
    "BatchState",
    "GraphDecision",
    "DebugOpts",
    "SegmentBundle",
    "CaptureSetupContext",
    "CaptureReuseDecision",
    "CapturePlan",
    "ModelCudaGraphAdapter",
    "HasCudaGraphAdapter",
]
