"""Decode CUDA-graph state and single capture orchestrator of one worker rank.

``GraphRuntime`` exclusively owns the coupled decode-graph state that used to
be loose worker attributes: the manager/adapter handles, the whole-model
capture flags, the capture-once counter, and the span-warn rate limiter.

Capture orchestration (``_setup_cuda_graphs``) is model-agnostic: every
model-specific pre-warm, segment construction, signature check, per-bucket
input binding, OOM policy, and post-capture cleanup is owned by the model's
``ModelCudaGraphAdapter``. ``GraphRuntime`` owns only:

  1. Bucket-ladder width validation (``check_decode_width_within_buckets``).
  2. Fail-loud K5 rejection when CUDA graphs are requested without an adapter.
  3. Capture-once K1 gating (``_assert_decode_graph_capture_allowed`` and
     ``_record_decode_graph_capture``).
  4. ``CUDAGraphManager`` creation, segment registration, collective barriers,
     ``warmup_and_capture_*``, and OOM manager rollback.
  5. Frozen ``GraphSetupOutcome`` emission for worker-side attribute bindings.

Each ``batchgen.cuda_graph`` import below sits inside the method that needs
it so tests that monkeypatch ``batchgen.cuda_graph.CUDAGraphManager`` between
calls observe the patched symbol.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Own one worker rank's decode CUDA-graph state handles, capture-once "
        "counter, and model-agnostic graph capture orchestration."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "GraphRuntime.cuda_graph_adapter",
        "GraphRuntime.cuda_graph_manager",
        "GraphRuntime.whole_model_graph",
        "GraphRuntime.whole_model_segment",
        "GraphRuntime.whole_model_bucketing",
        "GraphRuntime.whole_model_segment_name",
        "GraphRuntime.decode_graph_captures",
        "GraphRuntime.decode_graph_span_warn_monotonic",
        "GraphRuntime.criticality_probe",
        "GraphRuntime.criticality_probe_recapture",
        "GraphRuntime.criticality_probe_request",
        "GraphRuntime.decode_graph_ladder_logged",
    ),
    "allowed_collaborators": (
        "batchgen.cuda_graph",
        "batchgen.cuda_graph.adapter",
        "batchgen.cuda_graph.buckets",
        "batchgen.cuda_graph.compare",
    ),
    "reads": (
        "ctx._criticality_probe_recapture",
        "ctx._criticality_probe_request",
        "ctx._current_decode_local_batch_size",
        "ctx._current_decode_max_rank_batch_size",
        "ctx._current_decode_rank_token_counts",
        "ctx._decode_graph_ladder_logged",
        "ctx._graph",
        "ctx._graph.cuda_graph_adapter.bind_capture_inputs",
        "ctx._graph.cuda_graph_adapter.check_capture_reuse",
        "ctx._graph.cuda_graph_adapter.on_capture_oom",
        "ctx._graph.cuda_graph_adapter.post_capture_finalize",
        "ctx._graph.cuda_graph_adapter.prepare_capture",
        "ctx.args",
        "ctx.core_engine",
        "ctx.cur_batch",
        "ctx.current_max_seqlen",
        "ctx.debug_values",
        "ctx.deployment_context_tokens",
        "ctx.disable_decode_host_kv_staging",
        "ctx.engine_config",
        "ctx.model",
        "ctx.model_config",
        "ctx.model_name",
        "ctx.rank",
        "ctx.torch_device",
        "ctx.world_size",
    ),
    "writes": (
        "ctx._graph.cuda_graph_manager",
        "ctx._graph.whole_model_bucketing",
        "ctx._graph.whole_model_graph",
        "ctx._graph.whole_model_segment",
        "ctx._graph.whole_model_segment_name",
    ),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "KV cache, page tables and capture inputs have fixed addresses before capture; ranks synchronize before collective graph warmup.",
        "successful capture precedes publication of the captured manager; model and KV mutations made by explicit helpers remain live on failure.",
    ),
}

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.cuda_graph.adapter import CaptureSetupContext
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets

# A missing outcome field means "do not bind", distinct from clearing a probe.
GRAPH_SETUP_UNCHANGED = object()


@dataclass(frozen=True)
class GraphSetupContext:
    """Setup inputs, without an owner or a bound owner method.

    Freezing prevents rebinding the caller's attributes through this context.
    The graph/model/KV objects keep their existing owners and in-place APIs.
    Live helpers are explicit function arguments, never context fields.
    """

    _graph: GraphRuntime
    model_name: str
    args: Any
    torch_device: Any
    model_config: Any
    model: Any
    core_engine: Any
    rank: int
    world_size: int
    disable_decode_host_kv_staging: bool
    _decode_graph_ladder_logged: bool
    _current_decode_local_batch_size: int
    _current_decode_max_rank_batch_size: int
    _current_decode_rank_token_counts: Any
    _criticality_probe_recapture: bool
    _criticality_probe_request: Any
    engine_config: Any = None
    cur_batch: Tuple[int, ...] = ()
    current_max_seqlen: int = 0
    deployment_context_tokens: int = 0
    debug_values: Optional[Dict[str, Any]] = None

    _REQUIRED_ATTRS = (
        ("_graph", "_graph"),
        ("model_name", "model_name"),
        ("args", "args"),
        ("torch_device", "torch_device"),
        ("model_config", "model_config"),
        ("model", "model"),
        ("core_engine", "core_engine"),
        ("rank", "rank"),
        ("world_size", "world_size"),
        ("disable_decode_host_kv_staging", "glm5_disable_decode_host_kv_staging"),
    )
    _OPTIONAL_ATTRS = (
        ("_decode_graph_ladder_logged", "_decode_graph_ladder_logged", False),
        ("_current_decode_local_batch_size", "_current_decode_local_batch_size", 0),
        ("_current_decode_max_rank_batch_size", "_current_decode_max_rank_batch_size", 0),
        ("_current_decode_rank_token_counts", "_current_decode_rank_token_counts", None),
        ("_criticality_probe_recapture", "_criticality_probe_recapture", False),
        ("_criticality_probe_request", "_criticality_probe_request", None),
        ("engine_config", "engine_config", None),
    )


@dataclass(frozen=True)
class GraphSetupOutcome:
    """Final attribute bindings, applied by the delegator on normal return.

    Repeated probe assignments collapse to the final value, including clearing
    both probe fields when capture OOM returns normally. On an exception that
    escapes setup, no outcome is returned and earlier local bindings are lost.
    Explicit helpers and graph/model/KV mutations stay live at their call sites.
    """

    _decode_graph_ladder_logged: Any = GRAPH_SETUP_UNCHANGED
    _criticality_probe: Any = GRAPH_SETUP_UNCHANGED
    _criticality_probe_recapture: Any = GRAPH_SETUP_UNCHANGED


class GraphRuntime:
    """The worker's decode-graph state machine, as owned state.

    ``decode_graph_captures`` is the capture-once guard of a reused decode
    instance. It is reset to 0, together with the captured-graph fields, by
    the worker's ``_release_decode_graph_state``, which the deep free calls
    only when the decode instance is NOT held; a held instance keeps all of
    its graph state, the counter included, across the deep free.
    """

    __slots__ = (
        "cuda_graph_manager",
        "cuda_graph_adapter",
        "whole_model_graph",
        "whole_model_bucketing",
        "whole_model_segment",
        "whole_model_segment_name",
        "decode_graph_captures",
        "decode_graph_span_warn_monotonic",
        "criticality_probe",
        "criticality_probe_recapture",
        "criticality_probe_request",
        "decode_graph_ladder_logged",
    )

    def __init__(self) -> None:
        # --- core manager / adapter state -------------------------------
        self.cuda_graph_manager = None
        self.cuda_graph_adapter = None

        # --- whole-model graph state (model-agnostic names) -------------
        self.whole_model_graph = False
        self.whole_model_bucketing = None
        self.whole_model_segment = None
        self.whole_model_segment_name = None
        self.decode_graph_captures = 0
        self.decode_graph_span_warn_monotonic = None
        self.criticality_probe = None
        self.criticality_probe_recapture = False
        self.criticality_probe_request = None
        self.decode_graph_ladder_logged = False

    # ------------------------------------------------------------------ #
    # cuda_graph-layer constructors
    # ------------------------------------------------------------------ #

    def new_bucketing(self, bucket_sizes):
        """``BatchSizeBucketing`` over ``bucket_sizes``."""
        from batchgen.cuda_graph import BatchSizeBucketing

        return BatchSizeBucketing(bucket_sizes)

    def new_manager(self, bucketing, *, device):
        """A fresh ``CUDAGraphManager`` for ``bucketing`` on ``device``."""
        from batchgen.cuda_graph import CUDAGraphManager

        return CUDAGraphManager(bucketing, device=device)

    def update_graph_state(
        self,
        *,
        criticality_probe: Optional[Any] = None,
        criticality_probe_recapture: Optional[bool] = None,
        criticality_probe_request: Optional[Any] = None,
        decode_graph_ladder_logged: Optional[bool] = None,
    ) -> None:
        if criticality_probe is not None:
            self.criticality_probe = criticality_probe
        if criticality_probe_recapture is not None:
            self.criticality_probe_recapture = bool(criticality_probe_recapture)
        if criticality_probe_request is not None:
            self.criticality_probe_request = criticality_probe_request
        if decode_graph_ladder_logged is not None:
            self.decode_graph_ladder_logged = bool(decode_graph_ladder_logged)

    # ------------------------------------------------------------------ #
    # adapter handle & compatibility state helpers
    # ------------------------------------------------------------------ #

    def adopt_adapter(self, initializer, *, model_name) -> None:
        """Fetch and type-check the model's cuda-graph adapter, once."""
        self.cuda_graph_adapter = getattr(
            initializer, "get_cuda_graph_adapter", lambda: None
        )()
        if self.cuda_graph_adapter is not None:
            from batchgen.cuda_graph.adapter import ModelCudaGraphAdapter

            if not isinstance(self.cuda_graph_adapter, ModelCudaGraphAdapter):
                adapter_type = type(self.cuda_graph_adapter)
                raise RuntimeError(
                    "get_cuda_graph_adapter() for model "
                    f"{model_name!r} returned "
                    f"{adapter_type.__module__}.{adapter_type.__qualname__}, "
                    "which is not a ModelCudaGraphAdapter. Every model's "
                    "graph behavior must come through this ABC: subclass "
                    "batchgen.cuda_graph.adapter.ModelCudaGraphAdapter "
                    "instead of duck-typing it."
                )
            logging.info(
                "Cuda-graph adapter discovered: %s (advertises %s)",
                type(self.cuda_graph_adapter).__name__,
                [m.value for m in self.cuda_graph_adapter.advertised_modes()],
            )

    def has_stale_whole_model_graph(self) -> bool:
        """Whether a previous whole-model graph or segment is resident."""
        return bool(
            self.whole_model_graph
            or self.whole_model_segment is not None
        )

    def apply_adapter_flags(self, flags: Iterable[Tuple[str, Any]]) -> None:
        """Publish adapter-declared attributes on this runtime."""
        for attr, value in flags:
            setattr(self, attr, value)

    def record_failed_bucket(self, attr_name: Optional[str], bucket: Optional[int]) -> None:
        """Record an OOM-failed bucket into an adapter-declared set attribute if present."""
        if attr_name and bucket is not None and hasattr(self, attr_name):
            getattr(self, attr_name).add(int(bucket))

    # ------------------------------------------------------------------ #
    # per-step seam objects
    # ------------------------------------------------------------------ #

    def make_batch_state(self, **fields):
        """The per-step ``BatchState`` snapshot the adapter seam consumes."""
        from batchgen.cuda_graph.adapter import BatchState

        return BatchState(**fields)

    def compare_decode_outputs(self, **kwargs):
        """Model-agnostic eager-vs-graph compare (observability only)."""
        from batchgen.cuda_graph.compare import compare_decode_outputs

        return compare_decode_outputs(**kwargs)

    # ------------------------------------------------------------------ #
    # teardown
    # ------------------------------------------------------------------ #

    def drop_refs_for_shutdown(self) -> None:
        """Drop the graph refs that retain model / segment / KV memory."""
        self.cuda_graph_adapter = None
        self.cuda_graph_manager = None
        self.whole_model_segment = None

    # ------------------------------------------------------------------ #
    # capture orchestration (single K1/K5 adapter-driven orchestrator)
    # ------------------------------------------------------------------ #

    _SETUP_HELPERS = (
        ("_decode_graph_bucket_sizes", "_decode_graph_bucket_sizes", True),
        ("_max_decode_rank_bsz", "_max_decode_rank_bsz", True),
        ("_assert_decode_graph_capture_allowed", "_assert_decode_graph_capture_allowed", True),
        ("_bind_graph_capture_kv_manager", "_bind_graph_capture_kv_manager", True),
        ("_bind_graph_capture_kv_managers", "_bind_graph_capture_kv_managers", True),
        ("_record_decode_graph_capture", "_record_decode_graph_capture", True),
        ("_warn_decode_graph_span_exceeded", "_warn_decode_graph_span_exceeded", False),
        ("_deployment_context_bound_tokens", "_deployment_context_bound_tokens", False),
        ("_release_stale_graph_state", "_release_stale_whole_model_graph_state", False),
    )

    @staticmethod
    def _setup_cuda_graphs(
        ctx: GraphSetupContext,
        gpu_manager: Any,
        *,
        _decode_graph_bucket_sizes: Callable,
        _max_decode_rank_bsz: Callable,
        _assert_decode_graph_capture_allowed: Callable,
        _bind_graph_capture_kv_manager: Callable,
        _bind_graph_capture_kv_managers: Callable,
        _record_decode_graph_capture: Callable,
        _warn_decode_graph_span_exceeded: Callable,
        _deployment_context_bound_tokens: Callable,
        _release_stale_graph_state: Callable,
    ) -> GraphSetupOutcome:
        """Capture decode CUDA graphs through the model's `ModelCudaGraphAdapter`.

        ``GraphRuntime`` owns bucket-ladder width checks, the K5 fail-loud
        adapter check, the K1 capture-once gate, ``CUDAGraphManager`` creation,
        collective barriers, ``warmup_and_capture_*``, and OOM rollback. All
        model-specific setup lives inside the adapter.
        """
        setup_decode_graph_ladder_logged = GRAPH_SETUP_UNCHANGED
        setup_criticality_probe = GRAPH_SETUP_UNCHANGED
        setup_criticality_probe_recapture = GRAPH_SETUP_UNCHANGED

        adapter = ctx._graph.cuda_graph_adapter
        if adapter is None:
            raise RuntimeError(
                f"Model {ctx.model_name!r} enabled CUDA graphs without a "
                "ModelCudaGraphAdapter; implement get_cuda_graph_adapter() on "
                "the model initializer or disable --enable-cuda-graph"
            )

        bucket_sizes = _decode_graph_bucket_sizes()
        decode_width = _max_decode_rank_bsz()
        check_decode_width_within_buckets(decode_width, bucket_sizes)
        if not ctx._decode_graph_ladder_logged:
            logging.info(
                "CUDA graph bucket sizes: %s (decode_width=%d, "
                "--cuda-graph-max-bucket-size=%d, --cuda-graph-num-buckets=%d)",
                bucket_sizes,
                decode_width,
                int(ctx.args.cuda_graph_max_bucket_size),
                int(ctx.args.cuda_graph_num_buckets),
            )
            setup_decode_graph_ladder_logged = True

        bucketing = ctx._graph.new_bucketing(bucket_sizes)

        def _release_if_stale(*, empty_cuda_cache: bool = True) -> None:
            if (
                _release_stale_graph_state is not None
                and ctx._graph.has_stale_whole_model_graph()
            ):
                logging.info(
                    "Rank %s: releasing stale CUDA graph before configure-time capture",
                    ctx.rank,
                )
                _release_stale_graph_state(empty_cuda_cache=empty_cuda_cache)

        setup_ctx = CaptureSetupContext(
            model=ctx.model,
            model_name=ctx.model_name,
            model_config=ctx.model_config,
            engine_config=ctx.engine_config,
            args=ctx.args,
            bucketing=bucketing,
            gpu_kv_manager=gpu_manager,
            core_engine=ctx.core_engine,
            device=ctx.torch_device,
            rank=ctx.rank,
            world_size=ctx.world_size,
            local_bsz=int(ctx._current_decode_local_batch_size or 0),
            max_bsz=int(ctx._current_decode_max_rank_batch_size or 0),
            rank_token_counts=ctx._current_decode_rank_token_counts,
            disable_decode_host_kv_staging=ctx.disable_decode_host_kv_staging,
            deployment_context_tokens=int(ctx.deployment_context_tokens or 0),
            criticality_probe_request=ctx._criticality_probe_request,
            criticality_probe_recapture=bool(ctx._criticality_probe_recapture),
            cur_batch=tuple(ctx.cur_batch or ()),
            current_max_seqlen=int(ctx.current_max_seqlen or 0),
            debug_values=ctx.debug_values,
            bind_capture_kv_manager=_bind_graph_capture_kv_manager,
            bind_capture_kv_managers=_bind_graph_capture_kv_managers,
            warn_span_exceeded=_warn_decode_graph_span_exceeded,
            deployment_context_tokens_fn=_deployment_context_bound_tokens,
            release_stale_graph_state=_release_if_stale,
        )

        decision = adapter.check_capture_reuse(ctx._graph.cuda_graph_manager, setup_ctx)
        if decision.runtime_flags:
            ctx._graph.apply_adapter_flags(decision.runtime_flags)
        if decision.action != "capture":
            return GraphSetupOutcome(
                _decode_graph_ladder_logged=setup_decode_graph_ladder_logged,
                _criticality_probe=setup_criticality_probe,
                _criticality_probe_recapture=setup_criticality_probe_recapture,
            )

        _assert_decode_graph_capture_allowed()

        plan = adapter.prepare_capture(setup_ctx, decision.capture_buckets)
        if plan.release_stale_before_capture:
            _release_if_stale(empty_cuda_cache=True)

        manager = ctx._graph.new_manager(bucketing, device=ctx.torch_device)
        for seg_name, segment in plan.segments:
            manager.register_segment(seg_name, segment)

        if plan.update_criticality_probe:
            setup_criticality_probe = plan.criticality_probe

        if plan.requires_collective_barrier:
            torch.cuda.synchronize(ctx.torch_device)
            dist.barrier()

        ctx._graph.cuda_graph_manager = manager
        ctx._graph.whole_model_graph = bool(plan.whole_model_graph)
        ctx._graph.whole_model_bucketing = bucketing if plan.whole_model_graph else None
        ctx._graph.whole_model_segment = plan.whole_model_segment
        ctx._graph.whole_model_segment_name = plan.whole_model_segment_name
        if plan.runtime_flags:
            ctx._graph.apply_adapter_flags(plan.runtime_flags)

        current_bucket: Optional[int] = None
        try:
            if plan.per_bucket_capture:
                for capture_bucket in plan.capture_buckets:
                    current_bucket = int(capture_bucket)
                    if plan.requires_collective_barrier:
                        torch.cuda.synchronize(ctx.torch_device)
                        dist.barrier()
                    adapter.bind_capture_inputs(
                        plan.whole_model_segment, current_bucket, setup_ctx
                    )
                    manager.warmup_and_capture_buckets([current_bucket])
                    if plan.requires_collective_barrier:
                        torch.cuda.synchronize(ctx.torch_device)
                        dist.barrier()
            else:
                manager.warmup_and_capture_all()
        except torch.OutOfMemoryError as exc:
            if current_bucket is not None:
                manager.drop_bucket(current_bucket)
            ctx._graph.record_failed_bucket(plan.oom_failed_bucket_attr, current_bucket)
            ctx._graph.cuda_graph_manager = None
            ctx._graph.whole_model_segment = None
            ctx._graph.whole_model_bucketing = None
            ctx._graph.whole_model_segment_name = None
            ctx._graph.whole_model_graph = False
            if plan.oom_reset_flags:
                ctx._graph.apply_adapter_flags(plan.oom_reset_flags)
            setup_criticality_probe = None
            setup_criticality_probe_recapture = False
            torch.cuda.empty_cache()
            suppress = adapter.on_capture_oom(current_bucket, manager, exc, setup_ctx)
            if not suppress:
                raise
            logging.error(
                "Rank %s: CUDA graph capture for bucket BS=%s ran out of memory; "
                "using eager decode: %s",
                ctx.rank,
                current_bucket,
                exc,
            )
            return GraphSetupOutcome(
                _decode_graph_ladder_logged=setup_decode_graph_ladder_logged,
                _criticality_probe=setup_criticality_probe,
                _criticality_probe_recapture=setup_criticality_probe_recapture,
            )

        _record_decode_graph_capture()
        if plan.update_criticality_probe:
            setup_criticality_probe_recapture = False

        post_flags = adapter.post_capture_finalize(manager, plan, setup_ctx)
        if post_flags:
            ctx._graph.apply_adapter_flags(post_flags.items())

        return GraphSetupOutcome(
            _decode_graph_ladder_logged=setup_decode_graph_ladder_logged,
            _criticality_probe=setup_criticality_probe,
            _criticality_probe_recapture=setup_criticality_probe_recapture,
        )
