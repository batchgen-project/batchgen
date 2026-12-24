"""Responsibility: Coordinate decode graph warmup, capture, reuse and release.
Owns: Graph handles, capture counters, probe state and span warnings.
Depends on: Model graph adapters, graph managers and rank-local runtime state.
Out of scope: Model-specific capture plans and KV pool sizing.

Capture orchestration (``setup_cuda_graphs``) is model-agnostic: every
model-specific pre-warm, segment construction, signature check, per-bucket
input binding, OOM policy, and post-capture cleanup is owned by the model's
``ModelCudaGraphAdapter``. ``GraphRuntime`` owns only:

  1. Bucket-ladder width validation (``check_decode_width_within_buckets``).
  2. Rejection when CUDA graphs are requested without an adapter.
  3. Capture-once checks (``assert_capture_allowed``, ``assert_state_kept``,
     ``state_present``, ``record_capture``).
  4. ``CUDAGraphManager`` creation, segment registration, collective barriers,
     ``warmup_and_capture_*``, and OOM manager rollback.
  5. Startup JIT prewarm, configure-time capture decisions, probe
     recapture, and graph release across decode instance lifetimes.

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
        "GraphRuntime._captured_owners",
        "GraphRuntime._captured_fields",
        "GraphRuntime.decode_graph_span_warn_monotonic",
        "GraphRuntime.criticality_probe",
        "GraphRuntime.criticality_probe_recapture",
        "GraphRuntime.criticality_probe_request",
        "GraphRuntime.decode_graph_ladder_logged",
    ),
    "allowed_collaborators": (
        "batchgen.contracts.phase_lifecycle",
        "batchgen.cuda_graph",
        "batchgen.cuda_graph.adapter",
        "batchgen.cuda_graph.buckets",
        "batchgen.cuda_graph.compare",
        "batchgen.eventlog.process",
        "batchgen.worker.decode_state",
        "batchgen_kernels.post_readiness",
    ),
    "reads": (
        "adapter.release_all",
        "args.cuda_graph_max_bucket_size",
        "args.cuda_graph_num_buckets",
        "decode_state.current_decode_local_batch_size",
        "decode_state.current_decode_max_rank_batch_size",
        "decode_state.current_decode_rank_token_counts",
        "decode_state.update_batch_sizing",
        "engine_config.Basic_Config",
        "live.phase",
        "owner.is_alive",
        "owner.name",
        "provider.release_verify_graphs",
    ),
    "writes": ("engine_config.Basic_Config.enable_cuda_graphs",),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "KV cache, page tables and capture inputs have fixed addresses before capture; ranks synchronize before collective graph warmup.",
        "successful capture precedes publication of the captured manager; model and KV mutations made by explicit helpers remain live on failure.",
    ),
}

import gc
import logging
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Dict, Iterable, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.cuda_graph.adapter import CaptureSetupContext
from batchgen.cuda_graph.buckets import (
    check_decode_width_within_buckets,
    decode_graph_bucket_sizes,
)
from batchgen.eventlog import process as eventlog_process
from batchgen.contracts.phase_lifecycle import ExitMode, PhaseKey
from batchgen.worker.decode_state import DecodeRuntimeState

_UNSET: Any = object()


@dataclass(frozen=True)
class CapturedGraphOwner:
    """A live graph probe and teardown bound only to its provider."""

    name: str
    is_alive: Callable[[], bool]
    release: Callable[[], None]

    @classmethod
    def decode(cls, adapter, manager) -> CapturedGraphOwner:
        return cls(
            name="adapter.decode",
            is_alive=partial(getattr, manager, "is_captured"),
            release=partial(adapter.release_all, manager=manager),
        )

    @classmethod
    def verify(cls, name: str, provider: Any) -> CapturedGraphOwner:
        return cls(
            name=name,
            is_alive=partial(getattr, provider, "has_captured_verify_graphs"),
            release=provider.release_verify_graphs,
        )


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
        "_captured_owners",
        "_captured_fields",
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
        self._captured_owners: dict[str, CapturedGraphOwner] = {}
        self._captured_fields: set[str] = set()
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
            name = type(self.cuda_graph_adapter).__name__
            modes = str([m.value for m in self.cuda_graph_adapter.advertised_modes()])
            eventlog_process.emit_or_defer_startup_log(
                lambda name=name, modes=modes: logging.info(
                    "Cuda-graph adapter discovered: %s (advertises %s)", name, modes,
                )
            )

    def has_stale_whole_model_graph(self) -> bool:
        """Whether a previous whole-model graph or segment is resident."""
        return bool(
            self.whole_model_graph
            or self.whole_model_segment is not None
        )

    def _live_fields(self) -> tuple[str, ...]:
        return tuple(name for name in ("cuda_graph_manager", "whole_model_segment")
                     if getattr(self, name) is not None)

    def state_present(self) -> bool:
        """Every captured component must survive a suspend."""
        fields = self._live_fields()
        return (
            bool(fields or self._captured_owners)
            and self._captured_fields.issubset(fields)
            and all(owner.is_alive() for owner in self._captured_owners.values())
        )

    def live_graph_owners(self) -> tuple[str, ...]:
        return self._live_fields() + tuple(
            owner.name for owner in self._captured_owners.values() if owner.is_alive()
        )

    def assert_no_live_graphs(self, context: str, *, rank: Any) -> None:
        live = self.live_graph_owners()
        if live:
            raise RuntimeError(
                f"Rank {rank}: {context} switch left decode-only GPU state mapped: {', '.join(live)}"
            )

    def assert_state_kept(self, context: str = "phase", *, rank: Any) -> None:
        """A reused instance's captured graphs outlive every phase switch."""
        if self.decode_graph_captures > 0 and not self.state_present():
            missing = self._captured_fields.union(self._captured_owners).difference(self.live_graph_owners())
            raise RuntimeError(
                f"Rank {rank}: {context} switch tore down the captured "
                "decode graph state of a reused instance; it is captured once "
                "per process and must survive every phase switch"
                f" (missing: {', '.join(sorted(missing)) or 'worker graph'})"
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

    def record_capture(self, owner: CapturedGraphOwner | None = None) -> int:
        """Count one completed decode graph capture for the live decode owner."""
        from batchgen_kernels import post_readiness

        if owner is not None:
            if owner.name in self._captured_owners:
                raise RuntimeError(f"duplicate captured graph owner: {owner.name}")
            if not owner.is_alive():
                raise RuntimeError(f"{owner.name} reported capture without a live graph")
            self._captured_owners[owner.name] = owner
        self._captured_fields.update(self._live_fields())
        self.decode_graph_captures += 1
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

    def _release_owners(self) -> None:
        for owner in self._captured_owners.values():
            owner.release()
        # Check before discarding the only probes that can detect a leak.
        live = [owner.name for owner in self._captured_owners.values() if owner.is_alive()]
        if live:
            raise RuntimeError(f"graph owners still live after release: {', '.join(live)}")
        self._captured_owners.clear()
        self._captured_fields.clear()

    def drop_refs_for_shutdown(self) -> None:
        """Drop the graph refs that retain model / segment / KV memory."""
        self._release_owners()
        self.cuda_graph_adapter = None
        self.cuda_graph_manager = None
        self.whole_model_segment = None

    # ------------------------------------------------------------------ #
    # capture orchestration (adapter-driven)
    # ------------------------------------------------------------------ #

    def whole_model_decode_graphs_requested(
        self, args: Any, model_name: str, *, requested: Callable[..., bool],
    ) -> bool:
        if getattr(args, "disable_cuda_graphs", False):
            return False
        return requested(model_name, enable_cuda_graph=getattr(args, "enable_cuda_graph", False))

    def decode_graph_bucket_sizes(self, args: Any, max_rank_bsz: int) -> list[int]:
        return decode_graph_bucket_sizes(int(args.cuda_graph_max_bucket_size), int(args.cuda_graph_num_buckets), max_rank_bsz)

    def startup_decode_graph_capture(
        self, *, whole_model: bool, parallel_manager: Any, live: Optional[PhaseKey], next_key: PhaseKey,
        phase_exit_mode: Callable[[PhaseKey, PhaseKey], ExitMode], rank: int,
        capture: Callable[[], None], prewarm: Callable[[], None],
    ) -> Optional[Callable[[], None]]:
        graphs = whole_model or bool(getattr(parallel_manager, "decode_graphs_persist_across_suspend", False))
        compiles = bool(getattr(parallel_manager, "decode_prewarm_compiles_kernels", False))
        if not (graphs or compiles):
            return None
        if live is None or live.phase != "decode":
            raise RuntimeError(f"Rank {rank}: startup decode graph capture requires a live decode phase; live={live!r}")
        if graphs and phase_exit_mode(live, next_key) is ExitMode.SUSPEND:
            return capture
        return prewarm if compiles else None

    def bind_decode_graph_config_metadata(
        self, local_decode_indices: list[int], *, deps: Any, bind_metadata: Callable[..., None],
        bind_round: Callable[..., Any], global_seq_ids: Callable[..., Any], global_batch: Any,
        local_to_uuid_map: Any, torch_device: Any, parallel_manager: Any, model_config: Any,
        phase_state: Any, attn_wrapper: Any, attn_wrapper_base: Any, gpu_manager: Any,
    ) -> None:
        def bind_batch(sequences, lengths):
            return bind_round(deps, sequences, lengths)

        def resolve_ids(indices):
            return global_seq_ids(deps, indices)

        bind_metadata(
            local_decode_indices, global_batch=global_batch, local_to_uuid_map=local_to_uuid_map,
            torch_device=torch_device, parallel_manager=parallel_manager, model_config=model_config,
            phase_state=phase_state, attn_wrapper=attn_wrapper, attn_wrapper_base=attn_wrapper_base,
            bind_decode_attention_metadata_fn=bind_batch,
            local_indices_to_global_seq_ids=resolve_ids,
            get_cuda_graph_gpu_manager=lambda: gpu_manager,
        )

    def prewarm_startup_decode_jit(
        self, *, sync_counts: Callable[..., None], decode_ctx: Any, decode_state: DecodeRuntimeState,
        bind_metadata: Callable[[list[int]], None], prewarm: Callable[[], None],
    ) -> None:
        sync_counts(decode_ctx, [], reason="startup_graph_capture", decode_state=decode_state)
        decode_state.update_batch_sizing(max_rank_batch_size=1)
        bind_metadata([])
        prewarm()

    def capture_startup_decode_graphs(
        self, *, rank: int, prewarm: Callable[[], None], requested: Callable[[], bool], warmup: Callable[[], None],
    ) -> None:
        captures = self.decode_graph_captures
        prewarm()
        if not requested():
            return
        warmup()
        if self.decode_graph_captures != captures + 1 or not self.state_present():
            raise RuntimeError(
                f"Rank {rank}: startup decode graph capture produced no decode graphs "
                f"(captures {captures} -> {self.decode_graph_captures}, state_present={self.state_present()})"
            )

    def prewarm_decode_jit(
        self, *, prewarm: Callable[..., Optional[bool]], requested: Callable[[], bool],
        bucket_sizes: Callable[[], list[int]], gpu_manager: Any,
    ) -> Optional[bool]:
        buckets = bucket_sizes() if requested() else None
        return prewarm(gpu_manager, decode_buckets=buckets)

    def warmup_cuda_graphs(
        self, *, args: Any, engine_config: Any, rank: int, model_name: str, torch_device: Any,
        model_config: Any, model: Any, core_engine: Any, world_size: int, disable_decode_host_kv_staging: bool,
        decode_state: DecodeRuntimeState, current_phase_state: Callable[[], Any], debug_values: Any,
        decode_graph_bucket_sizes: Callable[[], list[int]], max_decode_rank_bsz: Callable[[], int],
        bind_graph_capture_kv_manager: Callable[..., None], bind_graph_capture_kv_managers: Callable[..., None],
        holds_instance: Callable[[str], bool], warn_span: Callable[..., None],
        deployment_context_bound_tokens: Callable[[], int], release_stale_graph_state: Callable[..., None],
        gpu_manager: Any, finalize_pool: Callable[..., None],
        local_rank: int, gpu_memory_frac: float, decode_ctx: Any,
    ) -> None:
        if getattr(args, "disable_cuda_graphs", False):
            return
        if not (getattr(engine_config.Basic_Config, "enable_cuda_graphs", False) or getattr(args, "enable_cuda_graph", False)):
            return
        engine_config.Basic_Config.enable_cuda_graphs = True
        adapter = self.cuda_graph_adapter
        if adapter is None or not adapter.is_supported(engine_config):
            logging.info("Rank %s: CUDA graphs not supported via adapter for '%s', skipping", rank, model_name or "")
            return
        if gpu_manager is None:
            logging.warning(f"Rank {rank}: No GPU KV manager, skipping CUDA graph warmup")
            return

        def warn_span_exceeded(step_max_seqlen: int, span: int) -> None:
            warn_span(decode_ctx, step_max_seqlen, span, graph_state=self)

        ps = current_phase_state()
        self.setup_cuda_graphs(
            gpu_manager, model_name=model_name, args=args, torch_device=torch_device,
            model_config=model_config, model=model, core_engine=core_engine, rank=rank, world_size=world_size,
            disable_decode_host_kv_staging=disable_decode_host_kv_staging,
            decode_state=decode_state, engine_config=engine_config,
            cur_batch=tuple(ps.cur_batch or ()), current_max_seqlen=int(ps.max_seqlen or 0),
            debug_values=debug_values if isinstance(debug_values, dict) else None,
            decode_graph_bucket_sizes=decode_graph_bucket_sizes, max_decode_rank_bsz=max_decode_rank_bsz,
            bind_graph_capture_kv_manager=bind_graph_capture_kv_manager,
            bind_graph_capture_kv_managers=bind_graph_capture_kv_managers,
            persistent_phase=holds_instance("decode"),
            warn_decode_graph_span_exceeded=warn_span_exceeded,
            deployment_context_bound_tokens=deployment_context_bound_tokens,
            release_stale_graph_state=release_stale_graph_state,
        )
        finalize_pool(
            gpu_manager, rank=rank, local_rank=local_rank, torch_device=torch_device,
            gpu_memory_frac=gpu_memory_frac, whole_model_bucketing=self.whole_model_bucketing,
        )

    def configure_criticality_probe(self, debug: Optional[dict], *, args: Any, rank: int) -> None:
        adapter, requested = self.cuda_graph_adapter, None
        if adapter is not None:
            graph_enabled = bool(getattr(args, "enable_cuda_graph", False)) and not bool(getattr(args, "disable_cuda_graphs", False))
            requested = adapter.criticality_probe_request(debug, graph_enabled=graph_enabled)
            adapter.set_criticality_probe_request(requested)
        installed_probe = self.criticality_probe
        installed = None if installed_probe is None else installed_probe.signature()
        self.update_graph_state(criticality_probe_request=requested)
        if installed == requested:
            return
        if rank == 0:
            logging.info(
                "[CRITICALITY_PROBE] decode configure: request changed (installed=%s, requested=%s); recapturing",
                "none" if installed is None else "probe", "none" if requested is None else "probe",
            )
        self.update_graph_state(criticality_probe_recapture=True)

    def decode_graph_capture_needed_at_configure(
        self, has_queueing: bool, *, whole_req: bool, args: Any, model_name: str, decode_state: DecodeRuntimeState,
        gpu_manager: Any, rank: int, should_warmup_decode_graphs_before_decode: Callable[..., bool],
    ) -> bool:
        generic_needed = should_warmup_decode_graphs_before_decode(
            graph_manager_is_initialized=self.cuda_graph_manager is not None,
            global_batch_has_queueing=has_queueing, model_name=model_name,
            enable_cuda_graph=getattr(args, "enable_cuda_graph", False),
        )
        adapter = self.cuda_graph_adapter
        adapter_needed = bool(
            whole_req and adapter is not None and adapter.needs_capture_for_batch(
                self.cuda_graph_manager,
                max_rank_bsz=int(decode_state.current_decode_max_rank_batch_size or 0),
                gpu_kv_manager=gpu_manager,
                log_state_change=True, rank=rank,
            )
        )
        return bool(generic_needed or (whole_req and self.cuda_graph_manager is None) or adapter_needed or self.criticality_probe_recapture)

    def record_span_warning(self, now: float) -> None:
        self.decode_graph_span_warn_monotonic = now

    def _clear_captured_graphs(self) -> None:
        """Drop the handles and their probe, preserving the instance capture count."""
        self._captured_fields.clear()
        self.cuda_graph_manager = None
        self.whole_model_segment = None
        self.whole_model_bucketing = None
        self.whole_model_graph = False
        self.whole_model_segment_name = None
        self.criticality_probe = None

    def release_decode_instance(self) -> None:
        self._release_owners()
        self._clear_captured_graphs()
        if self.cuda_graph_adapter is not None:
            # The adapter context retains the segment and static KV buffers.
            self.cuda_graph_adapter.release_context()
        self.decode_graph_captures = 0

    def release_stale_whole_model_graph_state(self, *, torch_device: Any, empty_cuda_cache: bool = False) -> None:
        manager, segment = self.cuda_graph_manager, self.whole_model_segment
        if torch.cuda.is_available() and getattr(torch_device, "type", None) == "cuda":
            torch.cuda.synchronize(torch_device)
        drop_bucket, bucketing = getattr(manager, "drop_bucket", None), getattr(manager, "bucketing", None)
        owner = self._captured_owners.get("adapter.decode")
        if owner is not None:
            owner.release()
            if owner.is_alive():
                raise RuntimeError("adapter.decode still live after release")
            del self._captured_owners[owner.name]
        elif drop_bucket is not None and bucketing is not None:
            for bucket in list(getattr(bucketing, "bucket_sizes", []) or []):
                drop_bucket(int(bucket))
        elif segment is not None:
            release = getattr(segment, "release_static_buffers", None)
            if release is not None:
                for bucket in list(getattr(self.whole_model_bucketing, "bucket_sizes", []) or []):
                    release(int(bucket))
        self._clear_captured_graphs()
        if owner is None and self.cuda_graph_adapter is not None:
            try:
                self.cuda_graph_adapter.release_all(manager=None)
            except Exception as exc:
                logging.warning("Failed to release cuda-graph adapter state: %s", exc)
        gc.collect()
        if empty_cuda_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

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

        ``GraphRuntime`` owns bucket-ladder width checks, the required
        adapter check, the capture-once gate, ``CUDAGraphManager`` creation,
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
            log_args = (
                str(bucket_sizes), decode_width,
                int(args.cuda_graph_max_bucket_size), int(args.cuda_graph_num_buckets),
            )
            eventlog_process.emit_or_defer_startup_log(
                lambda log_args=log_args: logging.info(
                    "CUDA graph bucket sizes: %s (decode_width=%d, "
                    "--cuda-graph-max-bucket-size=%d, --cuda-graph-num-buckets=%d)", *log_args,
                )
            )
            self.decode_graph_ladder_logged = True

        bucketing = self.new_bucketing(bucket_sizes)

        def _release_if_stale(*, empty_cuda_cache: bool = True) -> None:
            if (
                release_stale_graph_state is not None
                and self.has_stale_whole_model_graph()
            ):
                eventlog_process.emit_or_defer_startup_log(
                    lambda rank=rank: logging.info(
                        "Rank %s: releasing stale CUDA graph before configure-time capture", rank,
                    )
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
            eventlog_process.emit_or_defer_startup_log(
                lambda rank=rank, bucket=current_bucket, reason=str(exc): logging.error(
                    "Rank %s: CUDA graph capture for bucket BS=%s ran out of memory; "
                    "using eager decode: %s", rank, bucket, reason,
                )
            )
            return

        if record_decode_graph_capture is not None:
            record_decode_graph_capture()
        else:
            self.record_capture(CapturedGraphOwner.decode(adapter, manager))
            # The server declaration reports the full ladder. Never publish
            # readiness with a partially captured whole-model graph.
            if plan.whole_model_graph:
                missing = [b for b in bucket_sizes if not manager.has_bucket_for_all_segments(b)]
                if missing:
                    raise RuntimeError(f"Missing decode CUDA graph buckets: {missing}")

        if plan.update_criticality_probe:
            self.criticality_probe = plan.criticality_probe
            self.criticality_probe_recapture = False

        post_flags = adapter.post_capture_finalize(manager, plan, setup_ctx)
        if post_flags:
            self.apply_adapter_flags(post_flags.items())
