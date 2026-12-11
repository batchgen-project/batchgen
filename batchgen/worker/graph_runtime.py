"""Decode CUDA-graph state and single capture orchestrator of one worker rank.

``GraphRuntime`` exclusively owns the coupled decode-graph state that used to
be loose worker attributes: the manager/adapter handles, the whole-model
capture flags, the capture-once counter, the criticality probe handles, the
ladder-logged latch, and the span-warn rate limiter.

Capture orchestration (``setup_cuda_graphs``) is model-agnostic: every
model-specific pre-warm, segment construction, signature check, per-bucket
input binding, OOM policy, and post-capture cleanup is owned by the model's
``ModelCudaGraphAdapter``. ``GraphRuntime`` owns only:

  1. Bucket-ladder width validation (``check_decode_width_within_buckets``).
  2. Fail-loud K5 rejection when CUDA graphs are requested without an adapter.
  3. Capture-once K1 gating (``assert_capture_allowed``, ``assert_state_kept``,
     ``state_present``, ``record_capture``).
  4. ``CUDAGraphManager`` creation, segment registration, collective barriers,
     ``warmup_and_capture_*``, and OOM manager rollback.
  5. Direct state updates on ``self`` without ferry contexts or outcomes.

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
        "batchgen.worker.decode_state",
        "batchgen_kernels.post_readiness",
    ),
    "reads": (
        "args.cuda_graph_max_bucket_size",
        "args.cuda_graph_num_buckets",
        "decode_state.current_decode_local_batch_size",
        "decode_state.current_decode_max_rank_batch_size",
        "decode_state.current_decode_rank_token_counts",
    ),
    "writes": (),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "KV cache, page tables and capture inputs have fixed addresses before capture; ranks synchronize before collective graph warmup.",
        "successful capture precedes publication of the captured manager; model and KV mutations made by explicit helpers remain live on failure.",
    ),
}

import logging
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.cuda_graph.adapter import CaptureSetupContext
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets
from batchgen.worker.decode_state import DecodeRuntimeState

_UNSET: Any = object()


class GraphRuntime:
    """The worker's decode-graph state machine, as owned state.

    ``decode_graph_captures`` is the capture-once guard of a reused decode
    instance. It is reset to 0, together with the captured-graph fields, by
    ``worker_lifecycle_engine.release_decode_graph_state``, which the deep
    free calls unconditionally; the deep free refuses to run while the decode
    instance is held, so a held instance keeps all of its graph state, the
    counter included.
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
        criticality_probe: Any = _UNSET,
        criticality_probe_recapture: Any = _UNSET,
        criticality_probe_request: Any = _UNSET,
        decode_graph_ladder_logged: Any = _UNSET,
    ) -> None:
        """Write any subset of the probe/ladder fields; ``None`` is a value."""
        if criticality_probe is not _UNSET:
            self.criticality_probe = criticality_probe
        if criticality_probe_recapture is not _UNSET:
            self.criticality_probe_recapture = bool(criticality_probe_recapture)
        if criticality_probe_request is not _UNSET:
            self.criticality_probe_request = criticality_probe_request
        if decode_graph_ladder_logged is not _UNSET:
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

    def state_present(self) -> bool:
        """Whether any captured decode graph state is currently held."""
        return (
            self.cuda_graph_manager is not None
            or self.whole_model_segment is not None
        )

    def assert_state_kept(self, context: str = "phase", *, rank: Any) -> None:
        """A reused instance's captured graphs outlive every phase switch."""
        if self.decode_graph_captures > 0 and not self.state_present():
            raise RuntimeError(
                f"Rank {rank}: {context} switch tore down the captured "
                "decode graph state of a reused instance; it is captured once "
                "per process and must survive every phase switch"
            )

    def assert_capture_allowed(self, *, rank: Any, persistent_phase: bool) -> None:
        """Capture-once on the reuse lifecycle, for every decode graph path."""
        if (
            self.decode_graph_captures > 0
            and persistent_phase
            and not self.criticality_probe_recapture
        ):
            raise RuntimeError(
                f"Rank {rank}: decode graph capture requested again for a "
                "reused decode instance; its graphs are captured once per "
                "process and their state must survive every phase switch"
            )

    def record_capture(self) -> int:
        """Count one completed decode graph capture for the live decode owner."""
        from batchgen_kernels import post_readiness

        self.decode_graph_captures = self.decode_graph_captures + 1
        post_readiness.record(
            post_readiness.GRAPH_CAPTURE,
            f"decode graph capture #{self.decode_graph_captures}",
        )
        return self.decode_graph_captures

    def whole_model_segment_name_or_default(self, default: str = "whole_model") -> str:
        """Return the captured whole-model segment name, or ``default`` when unset."""
        return self.whole_model_segment_name or default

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

    def setup_cuda_graphs(
        self,
        gpu_manager: Any,
        *,
        model_name: str,
        args: Any,
        torch_device: Any,
        model_config: Any,
        model: Any,
        core_engine: Any,
        rank: int,
        world_size: int,
        disable_decode_host_kv_staging: bool = False,
        decode_state: Optional[DecodeRuntimeState] = None,
        engine_config: Any = None,
        cur_batch: Tuple[int, ...] = (),
        current_max_seqlen: int = 0,
        deployment_context_tokens: int = 0,
        debug_values: Optional[Dict[str, Any]] = None,
        decode_graph_bucket_sizes: Callable[[], Any],
        max_decode_rank_bsz: Callable[[], int],
        bind_graph_capture_kv_manager: Callable[..., Any],
        bind_graph_capture_kv_managers: Callable[..., Any],
        assert_decode_graph_capture_allowed: Optional[Callable[[], None]] = None,
        record_decode_graph_capture: Optional[Callable[[], Any]] = None,
        warn_decode_graph_span_exceeded: Optional[Callable[..., Any]] = None,
        deployment_context_bound_tokens: Optional[Callable[[], int]] = None,
        release_stale_graph_state: Optional[Callable[..., Any]] = None,
        persistent_phase: bool = False,
    ) -> None:
        """Capture decode CUDA graphs through the model's `ModelCudaGraphAdapter`.

        ``GraphRuntime`` owns bucket-ladder width checks, the K5 fail-loud
        adapter check, the K1 capture-once gate, ``CUDAGraphManager`` creation,
        collective barriers, ``warmup_and_capture_*``, and OOM rollback. All
        model-specific setup lives inside the adapter.
        """
        adapter = self.cuda_graph_adapter
        if adapter is None:
            raise RuntimeError(
                f"Model {model_name!r} enabled CUDA graphs without a "
                "ModelCudaGraphAdapter; implement get_cuda_graph_adapter() on "
                "the model initializer or disable --enable-cuda-graph"
            )

        bucket_sizes = decode_graph_bucket_sizes()
        decode_width = max_decode_rank_bsz()
        check_decode_width_within_buckets(decode_width, bucket_sizes)
        if not self.decode_graph_ladder_logged:
            logging.info(
                "CUDA graph bucket sizes: %s (decode_width=%d, "
                "--cuda-graph-max-bucket-size=%d, --cuda-graph-num-buckets=%d)",
                bucket_sizes,
                decode_width,
                int(args.cuda_graph_max_bucket_size),
                int(args.cuda_graph_num_buckets),
            )
            self.decode_graph_ladder_logged = True

        bucketing = self.new_bucketing(bucket_sizes)

        def _release_if_stale(*, empty_cuda_cache: bool = True) -> None:
            if (
                release_stale_graph_state is not None
                and self.has_stale_whole_model_graph()
            ):
                logging.info(
                    "Rank %s: releasing stale CUDA graph before configure-time capture",
                    rank,
                )
                release_stale_graph_state(empty_cuda_cache=empty_cuda_cache)

        if decode_state is not None:
            local_bsz = int(decode_state.current_decode_local_batch_size or 0)
            max_bsz = int(decode_state.current_decode_max_rank_batch_size or 0)
            raw_counts = decode_state.current_decode_rank_token_counts
            rank_token_counts = (
                raw_counts
                if isinstance(raw_counts, torch.Tensor) or raw_counts
                else None
            )
        else:
            local_bsz = 0
            max_bsz = 0
            rank_token_counts = None

        setup_ctx = CaptureSetupContext(
            model=model,
            model_name=model_name,
            model_config=model_config,
            engine_config=engine_config,
            args=args,
            bucketing=bucketing,
            gpu_kv_manager=gpu_manager,
            core_engine=core_engine,
            device=torch_device,
            rank=rank,
            world_size=world_size,
            local_bsz=local_bsz,
            max_bsz=max_bsz,
            rank_token_counts=rank_token_counts,
            disable_decode_host_kv_staging=disable_decode_host_kv_staging,
            deployment_context_tokens=int(deployment_context_tokens or 0),
            criticality_probe_request=self.criticality_probe_request,
            criticality_probe_recapture=bool(self.criticality_probe_recapture),
            cur_batch=tuple(cur_batch or ()),
            current_max_seqlen=int(current_max_seqlen or 0),
            debug_values=debug_values,
            bind_capture_kv_manager=bind_graph_capture_kv_manager,
            bind_capture_kv_managers=bind_graph_capture_kv_managers,
            warn_span_exceeded=warn_decode_graph_span_exceeded,
            deployment_context_tokens_fn=deployment_context_bound_tokens,
            release_stale_graph_state=_release_if_stale,
        )

        decision = adapter.check_capture_reuse(self.cuda_graph_manager, setup_ctx)
        if decision.runtime_flags:
            self.apply_adapter_flags(decision.runtime_flags)
        if decision.action != "capture":
            return

        if assert_decode_graph_capture_allowed is not None:
            assert_decode_graph_capture_allowed()
        else:
            self.assert_capture_allowed(rank=rank, persistent_phase=persistent_phase)

        plan = adapter.prepare_capture(setup_ctx, decision.capture_buckets)
        if plan.release_stale_before_capture:
            _release_if_stale(empty_cuda_cache=True)

        manager = self.new_manager(bucketing, device=torch_device)
        for seg_name, segment in plan.segments:
            manager.register_segment(seg_name, segment)

        if plan.requires_collective_barrier:
            torch.cuda.synchronize(torch_device)
            dist.barrier()

        self.cuda_graph_manager = manager
        self.whole_model_graph = bool(plan.whole_model_graph)
        self.whole_model_bucketing = bucketing if plan.whole_model_graph else None
        self.whole_model_segment = plan.whole_model_segment
        self.whole_model_segment_name = plan.whole_model_segment_name
        if plan.runtime_flags:
            self.apply_adapter_flags(plan.runtime_flags)

        current_bucket: Optional[int] = None
        try:
            if plan.per_bucket_capture:
                for capture_bucket in plan.capture_buckets:
                    current_bucket = int(capture_bucket)
                    if plan.requires_collective_barrier:
                        torch.cuda.synchronize(torch_device)
                        dist.barrier()
                    adapter.bind_capture_inputs(
                        plan.whole_model_segment, current_bucket, setup_ctx
                    )
                    manager.warmup_and_capture_buckets([current_bucket])
                    if plan.requires_collective_barrier:
                        torch.cuda.synchronize(torch_device)
                        dist.barrier()
            else:
                manager.warmup_and_capture_all()
        except torch.OutOfMemoryError as exc:
            if current_bucket is not None:
                manager.drop_bucket(current_bucket)
            self.record_failed_bucket(plan.oom_failed_bucket_attr, current_bucket)
            self.cuda_graph_manager = None
            self.whole_model_segment = None
            self.whole_model_bucketing = None
            self.whole_model_segment_name = None
            self.whole_model_graph = False
            if plan.oom_reset_flags:
                self.apply_adapter_flags(plan.oom_reset_flags)
            torch.cuda.empty_cache()
            suppress = adapter.on_capture_oom(current_bucket, manager, exc, setup_ctx)
            if not suppress:
                raise
            self.criticality_probe = None
            self.criticality_probe_recapture = False
            logging.error(
                "Rank %s: CUDA graph capture for bucket BS=%s ran out of memory; "
                "using eager decode: %s",
                rank,
                current_bucket,
                exc,
            )
            return

        if record_decode_graph_capture is not None:
            record_decode_graph_capture()
        else:
            self.record_capture()

        if plan.update_criticality_probe:
            self.criticality_probe = plan.criticality_probe
            self.criticality_probe_recapture = False

        post_flags = adapter.post_capture_finalize(manager, plan, setup_ctx)
        if post_flags:
            self.apply_adapter_flags(post_flags.items())
