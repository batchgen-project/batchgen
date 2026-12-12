"""Worker lifecycle behind a worker seam (S9, WorkerLifecycle).

D5 ("engine builds, worker binds"): the engine owns the run and decode
watchdogs and the startup-phase reporter — the worker bridges the three
historical attribute spellings (``_watchdog``, ``_decode_watchdog``,
``_startup_phase_reporter``) through safe properties, the D4 rank-sync
pattern. Teardown steps that used to write worker attributes are plain
module functions over declared inputs: FP8 weight unregistration operates
on the model tree alone, and the decode-graph release operates on the
graph-state object and returns the one worker-bound value
(``criticality_probe``) in a frozen outcome the worker binds at its call
site. The composition-root orchestration — ``Init``, batch-config updates,
``prepare_deployment``, and the teardown composition root
``deep_free_model_memory`` (its ``del self.model`` must drop the worker's
reference between the CUDA synchronize and the ``empty_cache()`` calls, so
no engine function over declared inputs can run it) — lives back on the
worker, which is the composition root; only the separable pure build
(``build_rank_context``) and the read-only manager phase-contract check
stay here as plain functions. This file receives no worker and writes no
worker attribute.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": "Own worker watchdog handles, startup-phase reporting, manager lifecycle contract checks, and ordered runtime teardown.",
    "state_lifetime": "process",
    "owned_mutable_state": [
        "WorkerLifecycleEngine._watchdog",
        "WorkerLifecycleEngine._decode_watchdog",
        "WorkerLifecycleEngine._startup_phase_reporter",
        "WorkerLifecycleEngine._startup_probe",
        "WorkerLifecycleEngine._pre_readiness_startup_completed",
        "WorkerLifecycleEngine._core_initialized",
        "WorkerLifecycleEngine._shutdown_requested",
        "WorkerLifecycleEngine.server_config",
    ],
    "allowed_collaborators": [
        "batchgen/model_hooks.py",
        "batchgen/phase_lifecycle.py",
        "batchgen/worker/graph_runtime.py",
        "batchgen/worker/rank_context.py",
        "batchgen/worker/startup_phases.py",
    ],
    "reads": (
        "graph.cuda_graph_adapter",
        "loaded_model_config.first_k_dense_replace",
        "model.model",
        "model_config.num_local_experts",
        "targets.collect_garbage",
        "targets.core_engine",
        "targets.core_engine.terminate",
        "targets.drop_buffers_and_state",
        "targets.drop_engine_refs",
        "targets.drop_model_and_kv",
        "targets.drop_weights_storage",
        "targets.graph",
        "targets.graph.drop_refs_for_shutdown",
        "targets.rank",
        "watchdog.set_active",
    ),
    "writes": (
        "graph.criticality_probe",
        "graph.cuda_graph_manager",
        "graph.decode_graph_captures",
        "graph.whole_model_bucketing",
        "graph.whole_model_graph",
        "graph.whole_model_segment",
        "graph.whole_model_segment_name",
    ),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "the decode watchdog is installed disabled and is enabled only around decode iterations; enabling feeds it once so its timer starts fresh.",
        "the decode-graph release drops the captured graphs' bookkeeping before the adapter's release_context, and a later decode instance captures its own graphs (counter reset last).",
        "runtime teardown terminates core_engine first (propagating failure without unmapping weights), then drops model/KV refs, graph refs, buffer pools, initializer/engine refs + GC, and drops weights_storage last + GC.",
    ),
}

import gc
import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

from batchgen.model_hooks import verify_model_hooks
from batchgen.phase_lifecycle import verify_phase_contract
from batchgen.worker.rank_context import RankContext
from batchgen.worker.startup_phases import NULL_STARTUP_PHASE_REPORTER

if TYPE_CHECKING:
    from batchgen.worker.graph_runtime import GraphRuntime


# ---- Pure builds and read-only checks (the worker binds / orchestrates) ----


def build_rank_context(
    *,
    rank: int,
    world_size: int,
    local_rank: int,
    local_world_size: int,
    decode_group_size: int,
) -> RankContext:
    """Build the frozen rank identity; the worker binds it to ``rank_ctx``."""
    return RankContext(
        rank=rank,
        world_size=world_size,
        local_rank=local_rank,
        local_world_size=local_world_size,
        decode_group_size=decode_group_size,
    )


def verify_manager_phase_contract(*, parallel_manager) -> None:
    """Refuse service when the active manager misses a required hook."""
    errors = verify_phase_contract(parallel_manager)
    if errors:
        raise RuntimeError(
            f"phase lifecycle contract failed for "
            f"{type(parallel_manager).__name__}: "
            + "; ".join(errors)
        )


def verify_manager_model_hooks(*, parallel_manager) -> None:
    """Refuse service when the active manager misses a required model hook."""
    errors = verify_model_hooks(parallel_manager)
    if errors:
        raise RuntimeError(
            f"model hook contract failed for "
            f"{type(parallel_manager).__name__}: "
            + "; ".join(errors)
        )


# ---- Teardown over declared inputs -----------------------------------------


def unregister_fp8_weights(*, model, loaded_model_config, model_config) -> None:
    # Skip FP8 unregistration for models without dense-replace MoE layout
    if not hasattr(loaded_model_config, 'first_k_dense_replace'):
        return

    # A checkpoint that declares a non-FP8 serving precision has no FP8
    # weights to unregister; its MoE may keep fused expert tensors rather
    # than a per-expert `.mlp.experts` container, so probing one would raise.
    if getattr(loaded_model_config, 'quantization', None) in ('bf16', 'bfloat16'):
        return

    # Models whose MoE layers do not expose a `.mlp` container (for example,
    # architectures using `.block_sparse_moe` with BF16 experts) have no FP8
    # weights to unregister.
    _fkd = loaded_model_config.first_k_dense_replace
    if _fkd < len(model.model.layers) and not hasattr(
        model.model.layers[_fkd], 'mlp'
    ):
        return

    for layer_idx in range(len(model.model.layers)):
        attn_module = model.model.layers[layer_idx].self_attn
        if hasattr(attn_module, '_unregister_fp8_weights'):
            attn_module._unregister_fp8_weights()
        if layer_idx >= loaded_model_config.first_k_dense_replace:
            mlp = model.model.layers[layer_idx].mlp
            shared_experts = getattr(mlp, 'shared_experts', None)
            if shared_experts is not None and hasattr(shared_experts, '_unregister_fp8_weights'):
                shared_experts._unregister_fp8_weights()
            experts = getattr(mlp, 'experts', None)
            if experts is not None:
                if hasattr(experts, '_unregister_fp8_weights'):
                    experts._unregister_fp8_weights()
                elif callable(getattr(experts, 'values', None)):
                    for expert in experts.values():
                        if hasattr(expert, '_unregister_fp8_weights'):
                            expert._unregister_fp8_weights()
                elif hasattr(experts, '__getitem__'):
                    for routed_expert_idx in range(model_config.num_local_experts):
                        if hasattr(experts[routed_expert_idx], '_unregister_fp8_weights'):
                            experts[routed_expert_idx]._unregister_fp8_weights()
            if hasattr(mlp, "cleanup"):
                mlp.cleanup()


def clear_attributes(
    target: Any,
    attrs: tuple[str, ...],
    *,
    only_existing: bool = False,
) -> None:
    """Clear each named attribute on ``target`` to ``None``."""
    for attr in attrs:
        if not only_existing or hasattr(target, attr):
            setattr(target, attr, None)


@dataclass(frozen=True)
class RuntimeTeardownTargets:
    """Ordered callbacks/handles owned by a worker process during shutdown."""

    rank: Any
    core_engine: Any
    graph: Any
    drop_model_and_kv: Callable[[], None]
    drop_buffers_and_state: Callable[[], None]
    drop_engine_refs: Callable[[], None]
    drop_weights_storage: Callable[[], None]
    collect_garbage: Callable[[], Any] = gc.collect


def teardown_runtime_resources(targets: RuntimeTeardownTargets) -> float:
    """Release native engine, Python model/KV/graph refs, and weight mappings in order.

    ``BatchGen`` keeps a non-owning C++ reference to ``Weights_Storage`` and its
    H2D/D2H workers can still hold pointers into that mapping. If
    ``core_engine.terminate()`` raises, propagate immediately without releasing
    ``weights_storage`` so the supervisor's fail-closed ``os._exit`` path lets
    the kernel unmap the process safely.
    """
    start = time.monotonic()
    rank = targets.rank
    engine = targets.core_engine
    graph = targets.graph
    drop_model_and_kv = targets.drop_model_and_kv
    drop_buffers_and_state = targets.drop_buffers_and_state
    drop_engine_refs = targets.drop_engine_refs
    drop_weights_storage = targets.drop_weights_storage
    collect_garbage = targets.collect_garbage
    # Release the targets container immediately so its ``core_engine`` and
    # ``graph`` attributes cannot pin native objects across ``collect_garbage``
    # into ``drop_weights_storage()``.
    targets = None

    if engine is not None:
        try:
            engine.terminate()
        except Exception:
            logging.warning(
                "Rank %s: core engine termination failed during worker shutdown",
                rank,
                exc_info=True,
            )
            raise

    drop_model_and_kv()

    if graph is not None:
        graph.drop_refs_for_shutdown()
        graph = None

    drop_buffers_and_state()
    drop_engine_refs()
    engine = None
    collect_garbage()

    # Deliberately last: C++ engine held a non-owning reference and destructor
    # runs cudaHostUnregister/munmap/shm_unlink.
    drop_weights_storage()
    collect_garbage()

    elapsed = time.monotonic() - start
    logging.info(
        "Rank %s: ordered runtime shutdown completed in %.3fs",
        rank,
        elapsed,
    )
    return elapsed


def release_decode_graph_state(*, graph: GraphRuntime) -> None:
    """Drop the decode instance's captured graphs and their bookkeeping.

    ``graph`` is the worker's ``GraphRuntime`` state object. The probe's spin
    nodes live in the graphs dropped here, so ``graph.criticality_probe`` is
    cleared directly alongside the captured-graph handles.
    """
    graph.cuda_graph_manager = None
    graph.whole_model_segment = None
    graph.whole_model_bucketing = None
    graph.whole_model_graph = False
    graph.whole_model_segment_name = None
    graph.criticality_probe = None
    # Adapter holds Python refs to model/segment/KV manager via _ctx;
    # without release_context() the captured segment's static KV buffers
    # survive empty_cache() and prefill OOMs on the next batch.
    if graph.cuda_graph_adapter is not None:
        graph.cuda_graph_adapter.release_context()
    # A later decode instance is a new owner and captures its own graphs.
    graph.decode_graph_captures = 0


class WorkerLifecycleEngine:
    """Owns the watchdog handles and the startup-phase reporter.

    The worker bridges the three historical attribute spellings through
    properties, so a test fixture's direct ``worker._watchdog = x`` keeps
    its read-write semantics.
    """

    def __init__(self) -> None:
        self._watchdog = None
        self._decode_watchdog = None
        # The null default keeps every phase-reporting step working in a
        # worker no server is watching (tests, the legacy launcher) while
        # still rejecting an undeclared phase name.
        self._startup_phase_reporter = NULL_STARTUP_PHASE_REPORTER
        self._startup_probe: Optional[Any] = None
        self._pre_readiness_startup_completed: bool = False
        self._core_initialized: bool = False
        self._shutdown_requested: bool = False
        self.server_config: Optional[dict] = None

    # ---- Process lifecycle state -------------------------------------------

    @property
    def startup_probe(self) -> Optional[Any]:
        """Read-only view of the startup decode transient probe."""
        return self._startup_probe

    def set_startup_probe(self, probe: Any) -> None:
        """Install the startup decode transient probe."""
        self._startup_probe = probe

    @property
    def pre_readiness_startup_completed(self) -> bool:
        """Whether pre-readiness startup checks and warmup have completed."""
        return self._pre_readiness_startup_completed

    def mark_pre_readiness_startup_completed(self) -> None:
        """Record that pre-readiness startup has completed."""
        self._pre_readiness_startup_completed = True

    def reset_pre_readiness_startup_completed(self) -> None:
        """Clear the pre-readiness startup completion latch."""
        self._pre_readiness_startup_completed = False

    @property
    def core_initialized(self) -> bool:
        """Whether one-time core component initialization has completed."""
        return self._core_initialized

    def mark_core_initialized(self) -> None:
        """Record that one-time core component initialization has completed."""
        self._core_initialized = True

    def reset_core_initialized(self) -> None:
        """Clear the core-initialized latch."""
        self._core_initialized = False

    @property
    def shutdown_requested(self) -> bool:
        """Whether a graceful shutdown has been requested."""
        return self._shutdown_requested

    def set_shutdown_requested(self, requested: bool) -> None:
        """Set whether graceful shutdown has been requested."""
        self._shutdown_requested = bool(requested)

    def request_shutdown(self) -> None:
        """Mark graceful shutdown as requested."""
        self._shutdown_requested = True

    def set_server_config(self, config: Optional[dict]) -> None:
        """Store the published server configuration snapshot."""
        self.server_config = config

    # ---- Watchdogs ---------------------------------------------------------

    def set_watchdog(self, *, watchdog) -> None:
        """
        Set the watchdog for stuck detection during inference.

        The watchdog will be fed periodically during generation to prevent
        false timeout detection on long-running inference.

        Args:
            watchdog: Watchdog instance with a feed() method, or None to disable
        """
        self._watchdog = watchdog

    def set_decode_watchdog(self, *, watchdog) -> None:
        """Set a per-decode-step watchdog. Starts disabled; enabled only during decode."""
        self._decode_watchdog = watchdog
        # Start disabled — only enable around actual decode iterations
        if watchdog is not None:
            watchdog.set_active(False)

    def feed_watchdog(self) -> None:
        """Feed the watchdog to prevent timeout during long operations."""
        if self._watchdog is not None:
            self._watchdog.feed()

    def feed_decode_watchdog(self) -> None:
        """Feed the per-decode-step watchdog."""
        if self._decode_watchdog is not None:
            self._decode_watchdog.feed()

    def enable_decode_watchdog(self) -> None:
        """Enable the per-decode-step watchdog around active decode iterations."""
        if self._decode_watchdog is not None:
            self._decode_watchdog.set_active(True)

    def disable_decode_watchdog(self) -> None:
        """Disable the per-decode-step watchdog outside decode iterations."""
        if self._decode_watchdog is not None:
            self._decode_watchdog.set_active(False)

    @contextmanager
    def disable_watchdog(self):
        """Context manager to temporarily disable watchdog during non-critical phases."""
        if self._watchdog is not None:
            with self._watchdog.disable():
                yield
        else:
            yield

    # ---- Startup reporting ---------------------------------------------------

    def set_startup_phase_reporter(self, *, reporter) -> None:
        """Install the handle this worker reports its startup phases through.

        Like the cohort-shutdown probe on the rank-sync engine, the shape
        behind it -- a lock-free shared record the server polls -- stays in
        the supervisor; this class only ever says which phase it has entered.
        """
        self._startup_phase_reporter = reporter

    def _startup_phase(self, *, name: str):
        """Report one named startup phase for the duration of the body.

        ``name`` must be one of ``batchgen.worker.startup_phases.STARTUP_PHASES``;
        the reporter refuses anything else.
        """
        return self._startup_phase_reporter.phase(name)

