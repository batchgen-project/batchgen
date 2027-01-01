"""Responsibility: Coordinate rank-local initialization, prefill and decode.
Owns: Worker lifetime and the order of phase transitions.
Depends on: Runtime contracts, admission policies, state owners and worker engines.
Out of scope: Model kernels and server process supervision.
"""

MODULE_CONTRACT = {
    "purpose": "Wire rank-local state owners and orchestrate worker startup, prefill and decode.",
    "state_lifetime": "process",
    "owned_mutable_state": (
        "BatchGenWorker._spec_runtime",
        "BatchGenWorker._spec_settings",
        "BatchGenWorker._step_wait_timeout",
        "BatchGenWorker.crossing_reserve_pages",
        "BatchGenWorker.decode_lifecycle_observer",
        "BatchGenWorker.draft_allocation_bytes",
        "BatchGenWorker.draft_kv_pages_per_seq",
        "BatchGenWorker.max_step_tokens",
        "BatchGenWorker.page_size",
        "BatchGenWorker.resident_draft_allocation_bytes",
        "BatchGenWorker.spec_tap_store",
        "BatchGenWorker._admission_queue",
        "BatchGenWorker._async_dma",
        "BatchGenWorker._cross_transport",
        "BatchGenWorker._debug_state",
        "BatchGenWorker._debug_state_logged_generation",
        "BatchGenWorker._debug_state_values",
        "BatchGenWorker._decode_state",
        "BatchGenWorker._graph",
        "BatchGenWorker._kv_capacity_engine",
        "BatchGenWorker._kv_state",
        "BatchGenWorker._pending_debug_state",
        "BatchGenWorker._phase_runtime",
        "BatchGenWorker._prefill_engine",
        "BatchGenWorker._prefill_state",
        "BatchGenWorker._prefix",
        "BatchGenWorker._rank_sync_engine",
        "BatchGenWorker._response_queue",
        "BatchGenWorker._step_observability_engine",
        "BatchGenWorker._traj",
        "BatchGenWorker._weight_passes",
        "BatchGenWorker._worker_lifecycle_engine",
        "BatchGenWorker._kda_host_configs",
        "BatchGenWorker._kv_profile_source",
        "BatchGenWorker._p2d",
        "BatchGenWorker._streamed_prefill_sync",
        "BatchGenWorker.primary_kv_layout",
        "BatchGenWorker.core_engine",
        "BatchGenWorker.enable_prepack",
        "BatchGenWorker.engine_config",
        "BatchGenWorker.eos_token_id",
        "BatchGenWorker.eos_token_ids",
        "BatchGenWorker.global_batch",
        "BatchGenWorker.initializer",
        "BatchGenWorker.input_arguments",
        "BatchGenWorker.loaded_model_config",
        "BatchGenWorker.max_decoding_length",
        "BatchGenWorker.max_input_length",
        "BatchGenWorker.model",
        "BatchGenWorker.model_config",
        "BatchGenWorker.model_context_length",
        "BatchGenWorker.pad_token_id",
        "BatchGenWorker.parallel_manager",
        "BatchGenWorker.rank_ctx",
        "BatchGenWorker.seq_table",
        "BatchGenWorker.skeleton_state_dict",
        "BatchGenWorker.tokenizer",
        "QueryBookBufferPool.decoded_tokens_buffer",
        "QueryBookBufferPool.input_ids_buffer",
        "QueryBookBufferPool.input_ids_memfd",
    ),
    "allowed_collaborators": (
        "batchgen.worker.engine.composition_root",
        "batchgen.config.config",
        "batchgen.config.decode_strategy",
        "batchgen.config.layer_truncation",
        "batchgen.config.max_model_len",
        "batchgen.worker.engine.continuous_batching",
        "batchgen.contracts.phase_state",
        "batchgen.cuda_graph.buckets",
        "batchgen.distributed.decode_dp_group",
        "batchgen.contracts.deprecation",
        "batchgen.ops.gemm.deepgemm_pdl_policy",
        "batchgen.kv_cache.dual_host_kv_coordinator",
        "batchgen.kv_cache.gpu_paged_kv_manager",
        "batchgen.kv_cache.host_kv_mananger_config",
        "batchgen.sequence.lifespan",
        "batchgen.ops.moe.stream_transport",
        "batchgen.runtime.native_loader",
        "batchgen.contracts.parallel_declaration",
        "batchgen.contracts.phase_lifecycle",
        "batchgen.prefix_reuse.config",
        "batchgen.worker.state.query_book",
        "batchgen.worker.state.query_slots",
        "batchgen.sequence",
        "batchgen.contracts.server_debug_state",
        "batchgen.runtime.utils",
        "batchgen.worker.admission.boundary_executor",
        "batchgen.worker.admission.boundary_planner",
        "batchgen.worker.admission.context",
        "batchgen.worker.admission.decode_entry",
        "batchgen.worker.admission.intake",
        "batchgen.worker.admission.plan",
        "batchgen.worker.admission.prefill_selection",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.completion",
        "batchgen.worker.decode_engine",
        "batchgen.worker.decode_state",
        "batchgen.worker.gpu_residency",
        "batchgen.worker.graph_runtime",
        "batchgen.worker.indexing",
        "batchgen.worker.kda_lifecycle",
        "batchgen.worker.kv_capacity_engine",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.node_memory_allocator",
        "batchgen.worker.phase_runtime",
        "batchgen.worker.prefill",
        "batchgen.worker.prefill_engine",
        "batchgen.worker.prefill_state",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.rank_context",
        "batchgen.worker.rank_sync_engine",
        "batchgen.worker.replica_transport_engine",
        "batchgen.worker.state.sequence_table",
        "batchgen.worker.server_config",
        "batchgen.worker.startup_transient",
        "batchgen.worker.step_observability_engine",
        "batchgen.worker.sync",
        "batchgen.worker.state.trajectory_store",
        "batchgen.worker.weight_passes",
        "batchgen.worker.worker_lifecycle_engine",
        "batchgen_kernels.post_readiness",
        "batchgen.contracts.decode_step",
        "batchgen.kv_cache.dual_kv_cache_coordinator",
        "batchgen.worker.step_scheduler",
        "batchgen.worker.bounded_collective",
        "batchgen.worker.spec_serving_stepper",
        "batchgen.worker.spec_tap_store",
        "batchgen.worker.vanilla_stepper",
    ),
}

import functools
import gc
import json
import logging
import math
import os
import queue as queue_mod
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Tuple

import torch
import torch.distributed as dist

from batchgen.config.config import (
    HostPagedKVConfig,
    detect_gpu_arch,
    prefill_token_cap_for_mode,
)
from batchgen.config.decode_strategy import DecodeStrategy, strategy_for
from batchgen.config.layer_truncation import require_layer_truncation_applied
from batchgen.config.max_model_len import resolve_max_model_len
from batchgen.contracts import phase_state
from batchgen.contracts.deprecation import LegacyInferenceDeprecated
from batchgen.contracts.phase_lifecycle import (
    PHASES,
    ExitMode,
    PhaseEnterContext,
    PhaseKey,
)
from batchgen.contracts.phase_state import (
    claim_process_phase_state,
)
from batchgen.contracts.server_debug_state import DebugState
from batchgen.contracts.server_debug_state import (
    format_log_line as format_debug_state_log_line,
)
from batchgen.cuda_graph.buckets import check_decode_width_within_buckets
from batchgen.kv_cache.dual_host_kv_coordinator import DualHostKVCoordinator
from batchgen.kv_cache.dual_kv_cache_coordinator import DualKVCacheCoordinator
from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVCacheManager
from batchgen.kv_cache.host_kv_mananger_config import (
    KVProfileSource,
    build_host_kv_config,
    build_host_kv_worker_view,
)
from batchgen.ops.gemm.deepgemm_pdl_policy import apply_deepgemm_pdl
from batchgen.runtime.native_loader import core_engine
from batchgen.runtime.utils import (
    config_torch_module_initializer,
    create_position_ids_from_attention_mask,
)
from batchgen.sequence import (
    SequenceBatch,
    SequenceEntry,
    SequenceStatus,
)
from batchgen.sequence.lifespan import SeqEvent
from batchgen.worker import decode_engine as _decode_engine
from batchgen.worker import kda_lifecycle
from batchgen.worker import startup_transient as _startup_transient
from batchgen.worker.admission import (
    boundary_executor as _boundary_executor_mod,
)
from batchgen.worker.admission import (
    boundary_planner as _boundary_planner_mod,
)
from batchgen.worker.admission import (
    decode_entry as _decode_entry_mod,
)
from batchgen.worker.admission import (
    intake as _intake_mod,
)
from batchgen.worker.admission import (
    prefill_selection as _prefill_selection_mod,
)
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    PrefillPhaseContext,
    RankFacts,
    SchedulingState,
)
from batchgen.worker.admission.plan import StatusEdge, update_batch_status
from batchgen.worker.async_dma_channel import (
    DecodeRoundAsyncChannel,
    quiesce_decode_for_cohort_shutdown,
)
from batchgen.worker.completion import (
    CompletionContext,
    CompletionOutlet,
    finish_prefill_completed_sequences,
)
from batchgen.worker.decode_engine import (
    BATCHGEN_CB_DEBUG,
    BATCHGEN_DECODE_ASSERT,
    BATCHGEN_MULTI_BATCH_DIAG,
    DecodeRoundDeps,
    _check_repeating_pattern,  # noqa: F401
    _repetition_check_enabled,  # noqa: F401
    bind_decode_attention_metadata_for_graph_config,
    bind_decode_attention_metadata_for_round,
    configure_decode_wave_local_rows_and_graphs,
    finalize_decode_wave_interval,
    prepare_decode_wave_model_and_kv,
    rebuild_input_tokens,
    run_decoupled_gpu_decode,
    select_and_sync_decode_wave_batch,
    select_batch_tokens,
)
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.engine.composition_root import (
    any_cuda_graph_requested,
    get_debug_key_registry,
    get_model_initializer,
    get_model_parallel_strategy_manager,
    get_wrapper_phase_bridge,
    load_model_config,
    load_model_tokenizer,
    require_cuda_graph_flag_supported,
    should_warmup_decode_graphs_before_decode,
    whole_model_cuda_graph_requested,
)
from batchgen.worker.engine.continuous_batching import (
    AdaptiveChunkSizer,
    FastBoundaryTimingStats,
    host_kv_owner_reports,
)
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.worker.graph_runtime import CapturedGraphOwner, GraphRuntime
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.kv_capacity_engine import KVCapacityEngine
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.node_memory_allocator import (
    NodeSharedMemfd as NodeSharedMemfd,
)
from batchgen.worker.node_memory_allocator import (
    allocate_node_shared_int64 as allocate_node_shared_int64,
)
from batchgen.worker.node_memory_allocator import (
    allocate_node_shared_tensor as allocate_node_shared_tensor,
)
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill import (
    PrefillProgressGuard,
    host_kv_eviction_enabled,
)
from batchgen.worker.prefill_engine import (
    AttentionWrapperPrefillModelStateBinder,
    PrefillDeploymentConfig,
    PrefillEngine,
    _describe_prefill_admission_blockers,
    _prefill_sequence_limits,
    install_prefill_weight_copy_pipeline,
)
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.rank_context import RankContext, node_of_rank
from batchgen.worker.rank_sync_engine import (
    RankSyncEngine,
    StreamedPrefillSync,
    require_phase_group,
)
from batchgen.worker.rank_sync_engine import (
    sync_sequence_metadata as _sync_sequence_metadata_collective,
)
from batchgen.worker.replica_transport_engine import CrossNodeTransport
from batchgen.worker.state.query_book import (
    QueryBook,
    QueryBookPoolCapacityError,
)
from batchgen.worker.state.query_slots import (
    ensure_query_book,
    reset_query_book,
)
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore
from batchgen.worker.step_observability_engine import StepObservabilityEngine
from batchgen.worker.sync import SyncContext
from batchgen.worker.weight_passes import _WeightPasses
from batchgen.worker.worker_lifecycle_engine import (
    WorkerLifecycleEngine,
    build_rank_context,
    release_decode_graph_state,
    unregister_fp8_weights,
    verify_manager_model_hooks,
    verify_manager_phase_contract,
)
from batchgen_kernels import post_readiness

wrapper_phase = get_wrapper_phase_bridge()
_STARTUP_MAX_DECODING_LENGTH = 4096


# ============ Module-Level Pure Wiring Helpers (Zero Worker Reference) ============


def _debug_flag_enabled(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return False


def _weight_pass_end_delay(value, rank: int) -> float:
    if value is None:
        return 0.0
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("rank"), int)
        or not isinstance(value.get("seconds"), (int, float))
        or not 0 < value["seconds"] <= 60
    ):
        raise ValueError(
            'debug_state.weight_pass_end_delay must be {"rank": <int>, "seconds": <0 < s <= 60>}, '
            f"got {value!r}"
        )
    return float(value["seconds"]) if value["rank"] == rank else 0.0


def _weight_copy_task_fingerprint(weight_copy_task) -> tuple:
    return tuple(
        (str(module_type), tuple(str(name) for name in names))
        for module_type, names in sorted((weight_copy_task or {}).items())
    )


def _bind_graph_capture_kv_manager(gpu_manager) -> None:
    phase_state.bind_decode_entry(wrapper_phase, gpu_paged_kv_manager=gpu_manager)


def _bind_graph_capture_kv_managers(primary_manager, aux_manager) -> None:
    phase_state.bind_decode_entry(
        wrapper_phase, gpu_paged_kv_manager=primary_manager, gpu_paged_kv_manager_aux=aux_manager
    )


def _new_prefill_temp_gpu_kv_manager(local_rank: int, gpu_config) -> GPUPagedKVCacheManager:
    return GPUPagedKVCacheManager(config=gpu_config, device=local_rank)


def _close_prefix_materialization(
    materialization, *, empty_cuda_cache: bool, prefix_reuse: PrefixReuseState,
    obs: StepObservabilityEngine, decode_ctx: DecodePhaseContext,
) -> None:
    try:
        materialization.close(empty_cuda_cache=empty_cuda_cache)
    finally:
        if prefix_reuse.prefix_cache_debug_stats:
            fields = materialization.take_metrics_fields()
            if fields is not None:
                obs._emit_prefix_cache_metric(decode_ctx, "prefix_h2d", **fields)


def _close_active_prefix_materializations(
    *, prefix_reuse: PrefixReuseState, obs: StepObservabilityEngine,
    decode_ctx: DecodePhaseContext, torch_device, rank: int,
) -> None:
    phase_state.bind_prepack(wrapper_phase, prefill_prefix_materialization=None)
    if not prefix_reuse.active_prefix_materializations:
        return
    try:
        wrapper_phase.retire_pending_prefill_offloads(device=torch_device, reason="prefix materialization cleanup")
    except Exception:
        logging.exception("Rank %s failed to retire prefix prefill offloads", rank)
    for materialization in prefix_reuse.drain_materializations():
        try:
            _close_prefix_materialization(
                materialization, empty_cuda_cache=True, prefix_reuse=prefix_reuse, obs=obs, decode_ctx=decode_ctx
            )
        except Exception:
            logging.exception("Rank %s failed to close prefix materialization", rank)


def _group_token_totals(global_batch, group_uuids) -> Tuple[int, int, int]:
    group = [s for u in group_uuids if (s := global_batch.get_sequence(u)) is not None]
    return (len(group), sum(s.prompt_length for s in group), sum(s.decoded_length for s in group))


def _group_decode_rows_summary(global_batch, group_uuids, world_size: int, group_size: int) -> str:
    if group_size <= 1:
        return ""
    from batchgen.distributed.decode_dp_group import (
        count_rows_per_group,
        format_decode_group_summary,
        num_decode_dp_groups,
    )

    group = [global_batch.get_sequence(u) for u in group_uuids]
    rows = count_rows_per_group((s.decode_dp_group for s in group if s is not None), num_decode_dp_groups(world_size, group_size))
    return "\n" + format_decode_group_summary(rows, group_size)


def _assemble_decode_round_deps(**kwargs) -> DecodeRoundDeps:
    return DecodeRoundDeps(**kwargs)


class _PhaseSpans:
    """Rank-local wall times in seconds, with disjoint spans and residual time."""

    def __init__(self, *names):
        self.start = self.last = time.perf_counter()
        self.seconds = dict.fromkeys(names, 0.0)

    def mark(self, name):
        now = time.perf_counter()
        self.seconds[name] += now - self.last
        self.last = now

    def report(self, tag, rank, kda_bytes, kv_bytes, **extra):
        total = self.last - self.start
        fields = dict(
            self.seconds,
            other=total + extra.get("retain_after_end", 0.0) - sum(self.seconds.values()),
            total=total,
        )
        fields.update(extra)
        logging.info(
            "[%s] rank=%s %s kda_bytes=%d kv_bytes=%s total_known_bytes=%d",
            tag,
            rank,
            " ".join(f"{key}_s={value:.6f}" for key, value in fields.items()),
            kda_bytes,
            "unavailable" if kv_bytes is None else kv_bytes,
            kda_bytes + (kv_bytes or 0),
        )


# ============ Buffer Pool & Argument Dataclasses ============


class QueryBookBufferPool:
    """Pre-allocated contiguous buffers for query book tensors."""

    def __init__(
        self, num_sequences: int, input_ids_width: int, max_decoding_length: int,
        pad_token_id: int = 0, input_ids_buffer: Optional[torch.Tensor] = None,
        input_ids_memfd: Optional["NodeSharedMemfd"] = None,
    ):
        if input_ids_buffer is None and input_ids_width > 0:
            with torch.inference_mode(False):
                input_ids_buffer = torch.zeros((num_sequences, input_ids_width), dtype=torch.long)
        elif input_ids_buffer is not None and tuple(input_ids_buffer.shape) != (num_sequences, input_ids_width):
            raise QueryBookPoolCapacityError(
                f"shared input_ids buffer has shape {tuple(input_ids_buffer.shape)}, "
                f"pool needs ({num_sequences}, {input_ids_width})"
            )
        self.input_ids_buffer = input_ids_buffer
        self.input_ids_memfd = input_ids_memfd
        with torch.inference_mode(False):
            self.decoded_tokens_buffer = torch.full((num_sequences, max_decoding_length), pad_token_id, dtype=torch.int64)
        self.pad_token_id = pad_token_id
        self.num_sequences = num_sequences
        self.input_ids_width = input_ids_width
        self.max_decoding_length = max_decoding_length

    def adopt(self, old: "QueryBookBufferPool") -> None:
        rows, cols = min(self.num_sequences, old.num_sequences), min(self.input_ids_width, old.input_ids_width)
        if self.input_ids_buffer is not None and old.input_ids_buffer is not None:
            self.input_ids_buffer[:rows, :cols] = old.input_ids_buffer[:rows, :cols]
        dec = min(self.max_decoding_length, old.max_decoding_length)
        self.decoded_tokens_buffer[:rows, :dec] = old.decoded_tokens_buffer[:rows, :dec]

    def get_input_ids_view(self, slot: int, seq_extended_size: int) -> torch.Tensor:
        if self.input_ids_buffer is None:
            raise QueryBookPoolCapacityError("input_ids are stored in the trajectory book")
        if seq_extended_size > self.input_ids_width:
            raise QueryBookPoolCapacityError(
                f"input_ids view of {seq_extended_size} tokens requested from a pool "
                f"allocated {self.input_ids_width} tokens wide (slot={slot})"
            )
        return self.input_ids_buffer[slot : slot + 1, :seq_extended_size]

    def get_decoded_tokens_view(self, slot: int) -> torch.Tensor:
        return self.decoded_tokens_buffer[slot : slot + 1, :]


@dataclass
class InputArguments:
    """Input arguments as a dataclass with type hints."""

    huggingface_ckpt_name: str
    hf_cache_dir: Optional[str] = None
    cache_dir: Optional[str] = None
    converted_ckpt_dir: Optional[str] = None
    load_mtp_layer: bool = False
    load_dfly: bool = False
    max_draft_k: int = 0
    queries: Optional[List[str]] = None
    max_prompt_length: Optional[int] = None
    padding_length: Optional[int] = None
    max_decoding_length: int = 128
    device: int = 0
    num_queries: int = 0
    skeleton_state_dict: Optional[Dict] = None
    shm_name: Optional[str] = None
    tensor_meta_shm_name: Optional[str] = None
    engine_config_json_dir: Optional[str] = None
    host_kv_cache_size: Optional[int] = None
    global_host_kv_cache_size_gb: Optional[int] = None
    kv_dtype: str = "bfloat16"
    primary_kv_layout: Optional[HostPagedKVConfig] = None
    dist_init_addr: Optional[str] = None
    local_rank: int = 0
    rank: int = 0
    global_rank: int = 0
    world_size: int = 1
    gpu_arch: Optional[str] = None
    enable_ep_with_offloading: bool = False
    ep_offloading_ratio: float = 0.0
    pre_dequantize_weights: bool = False
    distributed_weight_config: Optional[str] = None
    enable_deepep: bool = False
    prefill_moe_mode: Optional[str] = None
    decode_eplb_mode: str = "off"
    decode_eplb_map: Optional[str] = None
    prefill_attention_tp: Optional[int] = None
    prefill_moe_ep: Optional[int] = None
    prefill_moe_tp: Optional[int] = None
    # Clause C7: micro-batches of the per-micro-batch token cap one prefill
    # attention group takes per wave (its compute-token budget is N x the cap).
    prefill_wave_micro_batches: int = 4
    decode_attention_tp: Optional[int] = None
    decode_moe_ep: Optional[int] = None
    decode_moe_tp: Optional[int] = None
    decode_attention_cp: bool = False
    decode_custom_allreduce: bool = False
    decode_comm_backend: Optional[str] = None
    enable_prefix_cache: bool = False
    prefix_rank_assignment_mode: str = "packing_v2"
    prefix_rank_cost_profile: str = "on"
    debug_num_layers: Optional[int] = None
    k3_moe_decode_impl: Optional[str] = None
    expert_weight_layout: str = "auto"
    gpu_memory_frac: float = 0.9
    num_kda_slots: Optional[int] = field(default=None, kw_only=True)
    planned_row_context: Optional[int] = field(default=None, kw_only=True)

    def __post_init__(self):
        if self.max_prompt_length is None and self.padding_length is not None:
            self.max_prompt_length = self.padding_length
        elif self.max_prompt_length is not None:
            self.padding_length = self.max_prompt_length
        if self.gpu_arch is None:
            self.gpu_arch = detect_gpu_arch()

    def get(self, key, default=None):
        return getattr(self, key, default)

    def to_dict(self) -> Dict:
        return self.__dict__.copy()

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"InputArguments has no attribute '{key}'")


@dataclass
class BatchGenWorkerArgs:
    local_rank: int
    global_rank: int
    world_size: int
    local_world_size: int
    nnode_rank: int
    nnodes: int
    dist_init_addr: str

    model_name: str
    hf_cache_dir: Optional[str]
    cache_dir: Optional[str]
    converted_ckpt_dir: Optional[str]
    host_kv_cache_size: int
    global_host_kv_cache_size_gb: int

    shm_name: str
    tensor_meta_shm_name: str
    enable_hugetlbfs: bool
    weight_byte_size: int
    skeleton_state_dict_file: Optional[str]

    device: int
    kv_dtype: str
    gpu_arch: str
    enable_prefix_cache: bool = False
    prefix_cache_debug_stats: bool = False
    shared_prefix_admission: bool = True

    watchdog_timeout: Optional[float] = 600.0
    watchdog_test_stuck_time: float = 0.0
    watchdog_heartbeat_interval: Optional[float] = None
    decode_step_timeout: Optional[float] = None

    enable_prepack: bool = True
    glm5_disable_decode_host_kv_staging: bool = False
    host_kv_watermark: int = 70
    enable_decode_preemption: bool = True
    gpu_memory_frac: float = 0.9
    max_model_len: Optional[int] = None
    speculative_algorithm: Optional[str] = None
    speculative_draft_model: Optional[str] = None
    speculative_num_tokens: Optional[int] = None
    speculative_kda_checkpoint_budget_bytes: int = 0
    decode_page_crossing_reserve: int = 0
    # Retained only to reject removed public options by name.
    decode_schedule: Optional[str] = None
    initial_gpu_page_buffer: Optional[int] = None
    extension_gpu_page_buffer: Optional[int] = None
    decision_frequency_pages: Optional[int] = None

    enable_ep_with_offloading: bool = False
    ep_offloading_ratio: float = 0.0
    pre_dequantize_weights: bool = False
    enable_deepep: bool = False
    prefill_moe_mode: Optional[str] = None
    decode_eplb_mode: str = "off"
    decode_eplb_map: Optional[str] = None
    prefill_attention_tp: Optional[int] = None
    prefill_moe_ep: Optional[int] = None
    prefill_moe_tp: Optional[int] = None
    prefill_wave_micro_batches: int = 4
    decode_attention_tp: Optional[int] = None
    decode_moe_ep: Optional[int] = None
    decode_moe_tp: Optional[int] = None
    decode_attention_cp: bool = False
    decode_custom_allreduce: bool = False
    decode_comm_backend: Optional[str] = None
    prefix_rank_assignment_mode: str = "packing_v2"
    prefix_rank_cost_profile: str = "on"
    debug_state: Optional[dict] = None
    debug_num_layers: Optional[int] = None
    k3_moe_decode_impl: Optional[str] = None
    expert_weight_layout: str = "auto"
    num_kda_slots: Optional[int] = field(default=None, kw_only=True)
    planned_row_context: Optional[int] = field(default=None, kw_only=True)

    enable_cuda_graph: bool = False
    disable_cuda_graphs: bool = False
    cuda_graph_max_bucket_size: int = 64
    cuda_graph_num_buckets: int = 12
    persistent_phase_instances: bool = False
    detokenization_include_special_tokens: bool = False

    host_kv_chunk_size: int = 4096
    enable_host_kv_eviction: bool = True
    adaptive_chunk: bool = False
    adaptive_chunk_min: int = 1024
    adaptive_chunk_max: int = 16384
    adaptive_chunk_ema_alpha: float = 0.3
    adaptive_chunk_multiplier: float = 1.5
    fast_init: bool = False

    prefix_memfd_pid: int = -1
    prefix_memfd_fd: int = -1
    kda_record_map_memfd_pid: int = -1
    kda_record_map_memfd_fd: int = -1
    kv_memfd_pid: int = -1
    kv_memfd_fd: int = -1
    kv_aux_memfd_fd: int = -1
    weights_memfd_pid: int = -1
    weights_memfd_fd: int = -1
    tensor_meta_memfd_fd: int = -1
    # hy_v4_flash FlashHostPages side-state arena: an anonymous memfd the
    # server owns, so the arena outlives a worker-pool restart exactly like
    # the host KV pages it is indexed by.
    flash_host_pages_memfd_pid: int = -1
    flash_host_pages_memfd_fd: int = -1

    # Worker island this cohort belongs to (0 = the single, whole-node
    # island every launch uses today) and the NUMA nodes its host
    # allocations may land on (empty = no restriction beyond the inherited
    # cpuset/mempolicy).
    island_id: int = 0
    allowed_numa_nodes: Tuple[int, ...] = ()

    distributed_weight_config: Optional[str] = None
    distributed_weight_cohort: Optional[str] = None

    max_pool_size: int = 10000
    input_ids_pool_size_gb: float = 1.0
    host_kv_shm_name: str = "/batchgen_host_kv_cache"
    host_kv_aux_shm_name: str = "/batchgen_host_kv_cache_aux"
    prefix_cache_shm_name: str = "/batchgen_prefix_cache"
    query_book_shm_prefix: str = "batchgen_qb_"
    runtime_dir: str = ""
    pynccl_port_base: int = 29500
    pynccl_port_span: int = 256

    log_dir: Optional[str] = None
    log_level: str = "INFO"
    run_id: str = ""
    run_started_at: str = ""
    log_cohort: str = "unknown"
    primary_kv_layout: Optional[HostPagedKVConfig] = None

    @staticmethod
    def resolve_primary_kv_layout(
        model_name: str, kv_dtype: Optional[str]
    ) -> Optional[HostPagedKVConfig]:
        """Plan the layout the server and its worker cohort will share."""
        initializer = get_model_initializer(model_name)
        resolver = getattr(initializer, "resolve_primary_kv_layout", None)
        if not callable(resolver):
            return None
        return resolver(model_name, kv_dtype)


# ============ Worker Composition Root & Orchestrator ============


    def __post_init__(self):
        from batchgen.contracts.decode_step import reject_legacy_decode_options
        reject_legacy_decode_options(self)


# Deprecated module export. Live workers use BatchGenWorkerArgs.enable_decode_preemption.
ENABLE_DECODE_PREEMPTION = os.environ.get("BATCHGEN_ENABLE_DECODE_PREEMPTION", "1") == "1"


class BatchGenWorker:
    """Inference Runtime with Host-KV-First scheduling and Continuous Batching."""

    REPETITION_NGRAM_CHECK_INTERVAL = 64
    max_step_tokens = 1
    crossing_reserve_pages = 0
    draft_kv_pages_per_seq = 0
    decode_lifecycle_observer = None
    _spec_settings = None
    _spec_runtime = None
    draft_allocation_bytes = 0
    resident_draft_allocation_bytes = 0
    primary_kv_layout: Optional[HostPagedKVConfig] = None


    _QUEUE_MESSAGE_TYPES = ("admit", "debug_state")

    def __init__(self, args: BatchGenWorkerArgs):
        from batchgen.contracts.decode_step import reject_legacy_decode_options
        reject_legacy_decode_options(args)
        if "BATCHGEN_SYNC_KV" in os.environ:
            from batchgen.contracts.decode_step import (
                LegacyDecodeScheduleDeprecated,
            )
            raise LegacyDecodeScheduleDeprecated("BATCHGEN_SYNC_KV")
        logging.info(f"Rank {args.global_rank}: Initializing BatchGenWorker.")
        claim_process_phase_state(self)
        from batchgen.worker.engine.composition_root import (
            ensure_kv_catalog_initialized,
        )

        kv_catalog = ensure_kv_catalog_initialized()
        self.page_size = kv_catalog.resolve_primary(
            args.model_name, kv_dtype=getattr(args, "kv_dtype", "bf16")
        ).page_size

        from batchgen.worker.engine.composition_root import (
            create_decode_admission_config,
            preload_spec_target,
            resolve_serving_spec_settings,
        )
        admission = create_decode_admission_config(
            page_size=self.page_size,
            speculative_algorithm=args.speculative_algorithm,
            speculative_draft_model=args.speculative_draft_model,
            speculative_num_tokens=args.speculative_num_tokens,
            decode_page_crossing_reserve=args.decode_page_crossing_reserve,
        )
        self._spec_settings = resolve_serving_spec_settings(
            model_name=args.model_name, algorithm=args.speculative_algorithm,
            draft_path=args.speculative_draft_model, num_tokens=args.speculative_num_tokens,
            kda_checkpoint_budget_bytes=args.speculative_kda_checkpoint_budget_bytes,
            kv_dtype=args.kv_dtype,
        )
        if self._spec_settings is not None:
            preload_spec_target(self._spec_settings.model_name)
        self.spec_tap_store = None
        if self._spec_settings is None or self._spec_settings.algorithm != "dfly":
            self._initialize_tap_store()
        self._spec_runtime = None
        self.draft_allocation_bytes = 0
        self.resident_draft_allocation_bytes = 0
        self.max_step_tokens = admission.max_step_tokens
        self.crossing_reserve_pages = admission.crossing_reserve_pages
        self.draft_kv_pages_per_seq = admission.draft_kv_pages_per_seq

        self._step_wait_timeout = args.decode_step_timeout
        # 1. Process-level arguments & immutable identity bindings
        self.args = args
        self.local_rank = args.local_rank
        self.global_rank = args.global_rank
        self.rank = args.global_rank
        self.world_size = args.world_size
        self.local_world_size = args.local_world_size
        self.gpu_arch = args.gpu_arch
        self.kv_dtype = args.kv_dtype
        self.primary_kv_layout = args.primary_kv_layout
        self.device = args.device
        self.torch_device = torch.device(f"cuda:{args.device}")
        self.host_kv_chunk_size = args.host_kv_chunk_size
        self.enable_host_kv_eviction = host_kv_eviction_enabled(self.host_kv_chunk_size)
        self.model_name = args.model_name
        self.huggingface_ckpt_name = args.model_name
        self._kv_profile_source = (
            self.huggingface_ckpt_name
            if self.primary_kv_layout is None
            else KVProfileSource(self.huggingface_ckpt_name, self.primary_kv_layout)
        )
        self._streamed_prefill_sync = None
        self._p2d = None
        self.hf_cache_dir = args.hf_cache_dir
        self.cache_dir = args.cache_dir
        self.converted_ckpt_dir = args.converted_ckpt_dir
        self.shm_name = args.shm_name
        self.tensor_meta_shm_name = args.tensor_meta_shm_name
        self.weight_byte_size = args.weight_byte_size
        self.enable_hugetlbfs = args.enable_hugetlbfs
        self.enable_prepack = args.enable_prepack
        disable_decode_host_kv_staging = args.glm5_disable_decode_host_kv_staging
        self.glm5_disable_decode_host_kv_staging = disable_decode_host_kv_staging
        if disable_decode_host_kv_staging:
            logging.warning("Decode host-KV staging DISABLED (diagnostic A/B): decode tokens will NOT be appended to host KV")
        self.host_kv_watermark = args.host_kv_watermark
        self.enable_decode_preemption = args.enable_decode_preemption
        self.detokenization_include_special_tokens = getattr(args, "detokenization_include_special_tokens", False)
        self.enable_prefix_cache = bool(args.enable_prefix_cache)
        self.gpu_memory_frac = args.gpu_memory_frac
        self.dist_init_addr = args.dist_init_addr
        os.environ["COMM_MASTER_ADDR"] = self.dist_init_addr.split(":")[0]

        # 2. Single-writer state owners & collaborating engines
        self._kv_state = KVCapacityState(gpu_residency_set=GpuResidencySet())
        self._kv_state.update_host_kv_views(
            host_kv_cache_size=args.host_kv_cache_size,
            global_host_kv_cache_size_gb=args.global_host_kv_cache_size_gb,
        )
        if args.adaptive_chunk:
            self._kv_state.update_host_kv_views(
                adaptive_chunk_sizer=AdaptiveChunkSizer(
                    initial_chunk=args.host_kv_chunk_size, min_chunk=args.adaptive_chunk_min,
                    max_chunk=args.adaptive_chunk_max, ema_alpha=args.adaptive_chunk_ema_alpha,
                    multiplier=args.adaptive_chunk_multiplier,
                )
            )
        self._decode_state = DecodeRuntimeState()
        self._prefill_state = PrefillRuntimeState()
        self._prefill_state.update_admission_state(progress_guard=PrefillProgressGuard())
        self._prefill_state.update_pool_state(pool_base=(0, 0, 0))
        self._phase_runtime = PhaseRuntime()
        self._graph = GraphRuntime()
        self._traj = TrajectoryStore()
        self._traj.update_trajectory_buffer_state(
            kda_record_map_memfd_identity=(
                int(getattr(args, "kda_record_map_memfd_pid", -1)),
                int(getattr(args, "kda_record_map_memfd_fd", -1)),
            ),
            query_book_shm_prefix=args.query_book_shm_prefix,
            max_pool_size=args.max_pool_size,
            input_ids_pool_size_gb=float(args.input_ids_pool_size_gb),
        )
        self._prefix = PrefixReuseState(
            rank=self.rank, world_size=self.world_size,
            tap_store=self.spec_tap_store if self._spec_settings is not None else None,
        )
        self._prefix.update_prefix_cache_state(
            debug_stats=bool(args.prefix_cache_debug_stats),
            shared_prefix_admission=bool(getattr(args, "shared_prefix_admission", True)),
        )
        self.seq_table = SequenceTable()
        self._async_dma = DecodeRoundAsyncChannel()
        self._cross_transport = CrossNodeTransport()
        self._worker_lifecycle_engine = WorkerLifecycleEngine()
        self._worker_lifecycle_engine.set_startup_probe(_startup_transient.StartupProbe())
        self._rank_sync_engine = RankSyncEngine(
            nccl_port=args.pynccl_port_base,
            pynccl_port_base=args.pynccl_port_base,
            pynccl_port_span=args.pynccl_port_span,
        )
        self._step_observability_engine = StepObservabilityEngine()
        self._kv_capacity_engine = KVCapacityEngine(
            self._kv_state, seq_table=self.seq_table, async_dma=self._async_dma
        )
        self._rank_sync_engine.bind_runtime(rank=self.rank, world_size=self.world_size)
        self._kv_capacity_engine.bind_runtime(
            rank=self.rank, world_size=self.world_size,
            local_world_size=self.local_world_size, torch_device=self.torch_device,
        )
        self._prefill_engine = PrefillEngine(
            config=self._prefill_deployment_config(), prefill_state=self._prefill_state,
            kv_state=self._kv_state, prefix_reuse=self._prefix, traj_store=self._traj,
            seq_table=self.seq_table, phase_runtime=self._phase_runtime,
            kv_engine=self._kv_capacity_engine, rank_sync=self._rank_sync_engine,
            obs=self._step_observability_engine, cross_transport=self._cross_transport,
        )

        if args.global_rank == 0:
            logging.info(
                f"Dynamic Host KV Config: chunk_size={args.host_kv_chunk_size}, "
                f"eviction_enabled={self.enable_host_kv_eviction}, adaptive_chunk={args.adaptive_chunk}"
            )
            logging.info(
                f"Decode KV admission: page_size={self.page_size} "
                f"max_step_tokens={self.max_step_tokens} "
                f"crossing_reserve_pages={self.crossing_reserve_pages}"
            )

        # 3. Device, DeepGEMM PDL, skeleton & shared-memory weight storage
        torch.cuda.set_device(self.local_rank)
        if apply_deepgemm_pdl() and self.rank == 0:
            logging.info("DeepGEMM PDL enabled for this worker process")

        if args.skeleton_state_dict_file:
            logging.info(f"Rank {args.global_rank}: Loading skeleton state dict from {args.skeleton_state_dict_file}")
            self.skeleton_state_dict = torch.load(args.skeleton_state_dict_file)
            logging.info(f"Rank {args.global_rank}: Loaded skeleton state dict with {len(self.skeleton_state_dict)} keys")
        else:
            self.skeleton_state_dict = None

        t0 = time.monotonic()
        self.weights_storage = core_engine.Weights_Storage(self.local_rank, args.log_level)
        if args.distributed_weight_config:
            self.weights_storage.InitDistributed(args.distributed_weight_config, args.distributed_weight_cohort)
            self.skeleton_state_dict = self.weights_storage.get_tensor("__skeleton__")
            logging.info(f"Rank {self.rank}: Loaded compact skeleton state dict with {len(self.skeleton_state_dict)} keys")
        else:
            self.weights_storage.Init(
                self.shm_name, self.weight_byte_size, self.tensor_meta_shm_name, self.enable_hugetlbfs,
                enable_thp=args.fast_init, memfd_creator_pid=args.weights_memfd_pid,
                memfd_fd=args.weights_memfd_fd, tensor_meta_memfd_fd=args.tensor_meta_memfd_fd,
            )
        logging.info(f"Rank {self.rank}: [startup] Weights storage init: {time.monotonic() - t0:.2f}s")

        # 4. Host KV cache worker view, restart orphan recovery & prefix cache
        if self.enable_prefix_cache:
            from batchgen.prefix_reuse.config import (
                require_prefix_cache_model_support,
            )

            require_prefix_cache_model_support(args.model_name)

        host_budget_bytes = int(args.global_host_kv_cache_size_gb * (1024**3))
        dual_host = DualHostKVCoordinator.from_budget(
            model_name=self._kv_profile_source, host_kv_cache_size=host_budget_bytes, core_engine_module=core_engine,
            enable_thp=args.fast_init, memfd_creator_pid=args.kv_memfd_pid, memfd_fd=args.kv_memfd_fd,
            aux_memfd_fd=args.kv_aux_memfd_fd, primary_shm_name=args.host_kv_shm_name, aux_shm_name=args.host_kv_aux_shm_name,
        )
        if dual_host is not None:
            self._kv_state.update_host_kv_views(worker_view=dual_host)
            dual_host.initialize(device_index=self.local_rank, create_region=False)
            prefix_host_config, prefix_aux_config = DualHostKVCoordinator.build_host_configs(
                self._kv_profile_source, host_budget_bytes, args.host_kv_shm_name, args.host_kv_aux_shm_name
            )
        else:
            worker_kv_config = build_host_kv_config(
                model_name=args.model_name, host_kv_cache_size=host_budget_bytes,
                shm_name=args.host_kv_shm_name, kv_dtype=args.kv_dtype,
                primary_kv_layout=self.primary_kv_layout,
            )
            worker_kv_config.enable_thp = args.fast_init
            worker_kv_config.memfd_creator_pid = args.kv_memfd_pid
            worker_kv_config.memfd_fd = args.kv_memfd_fd
            self._kv_state.update_host_kv_views(worker_view=build_host_kv_worker_view(core_engine, worker_kv_config))
            t0 = time.monotonic()
            self._kv_state.host_paged_kv_worker_view.initialize(device_index=self.local_rank, create_region=False)
            logging.info(f"Rank {self.rank}: [startup] Host KV init (cudaHostRegister): {time.monotonic() - t0:.2f}s")
            prefix_host_config, prefix_aux_config = worker_kv_config, None

        self._kda_host_configs = (prefix_host_config, prefix_aux_config)
        self._traj.kda_host_configs = self._kda_host_configs

        from batchgen.prefix_reuse.config import host_kv_page_bytes_all_layers

        self._kv_state.update_host_kv_views(
            page_bytes=host_kv_page_bytes_all_layers(prefix_host_config, prefix_aux_config),
            page_tokens=int(prefix_host_config.page_size_tokens),
        )
        kda_lifecycle.recover_restart_orphans(
            local_rank=self.local_rank, rank=self.rank, memfd_identity=self._traj.kda_record_map_memfd_identity,
            host_view=self._kv_state.host_paged_kv_worker_view, page_tokens=self._kv_state.host_kv_page_tokens,
            host_page_bytes_all_layers=self._kv_state.host_kv_page_bytes_all_layers,
            next_pseudo_sid=self._prefix.next_pool_segment_sid,
        )

        if self.enable_prefix_cache:
            from batchgen.prefix_reuse.config import (
                build_prefix_cache_runtime_config,
                create_host_prefix_cache_coordinator,
            )

            runtime_config = build_prefix_cache_runtime_config(
                model_name=args.model_name, kv_dtype=args.kv_dtype, host_kv_config=prefix_host_config,
                aux_host_kv_config=prefix_aux_config, shm_name=args.prefix_cache_shm_name,
                debug_stats=bool(self._prefix.prefix_cache_debug_stats),
                memfd_creator_pid=args.prefix_memfd_pid, memfd_fd=args.prefix_memfd_fd,
            )
            coordinator = create_host_prefix_cache_coordinator(
                core_engine_module=core_engine, runtime_config=runtime_config, create_region=False
            )
            self._prefix.update_prefix_cache_state(runtime_config=runtime_config, coordinator=coordinator)

        # 5. Composition-root runtime handles
        self.model = None
        self.model_config = None
        self.loaded_model_config = None
        self.engine_config = None
        self.core_engine = None
        self._weight_passes = None
        self.tokenizer = None
        self.initializer = None
        self.input_arguments: Optional[InputArguments] = None
        self.parallel_manager = None
        self.global_batch: Optional[SequenceBatch] = None
        self.query_book = None
        reset_query_book(self)
        self.rank_ctx: Optional[RankContext] = None
        self.eos_token_id: Optional[int] = None
        self.eos_token_ids: set = set()
        self.pad_token_id: int = 0
        self.max_input_length = 0
        self.max_decoding_length = 0
        self.model_context_length = None
        self._admission_queue = None
        self._response_queue = None
        self._debug_state: DebugState = get_debug_key_registry().from_wire(args.debug_state)
        self._pending_debug_state: Optional[DebugState] = None
        self._debug_state_values: Optional[dict] = self._debug_state.to_wire()["values"] or None
        self._debug_state_logged_generation: Optional[int] = None
        logging.info(f"Rank {self.rank}: BatchGenWorker __init__ completed.")

    # ============ Local Slot Views & Engine Runtime Sync ============

    @property
    def _local_to_uuid_map(self) -> Mapping[int, str]:
        return self.seq_table.local_to_uuid

    @property
    def _uuid_to_local_map(self) -> Mapping[str, int]:
        return self.seq_table.uuid_to_local

    def _prefill_deployment_config(self) -> PrefillDeploymentConfig:
        return PrefillDeploymentConfig(
            kv_dtype=self.kv_dtype,
            huggingface_ckpt_name=getattr(self, "_kv_profile_source", self.huggingface_ckpt_name),
            model_name=self.model_name,
            torch_device=self.torch_device, enable_prefix_cache=self.enable_prefix_cache,
            enable_prepack=self.enable_prepack, enable_host_kv_eviction=self.enable_host_kv_eviction,
            prefix_rank_assignment_mode=self.args.prefix_rank_assignment_mode,
            prefix_rank_cost_profile=self.args.prefix_rank_cost_profile,
        )

    def _sync_prefill_engine_runtime(self) -> None:
        binder = AttentionWrapperPrefillModelStateBinder(
            attn_wrapper_cls=wrapper_phase, attn_wrapper_base_cls=wrapper_phase, phase_state=phase_state,
            create_position_ids_fn=create_position_ids_from_attention_mask, kv_state=self._kv_state,
            core_engine=self.core_engine, model_provider=self._prefill_engine.current_model,
            seq_table=self.seq_table, global_batch=self.global_batch, prefill_state=self._prefill_state,
            rank_ctx=self.rank_ctx,
        )
        self._prefill_engine.bind_runtime(
            config=self._prefill_deployment_config(), rank_ctx=self.rank_ctx, model=self.model,
            parallel_manager=self.parallel_manager, core_engine=self.core_engine, engine_config=self.engine_config,
            global_batch=self.global_batch, query_book=self.query_book, weight_passes=self._weight_passes,
            model_binder=binder,
            decode_state=self._decode_state, async_dma=self._async_dma, response_queue=self._response_queue,
            model_context_length=self.model_context_length, publish_capacity=self._publish_trajectory_pool_capacity,
            select_tokens=select_batch_tokens, close_prefix_materialization=_close_prefix_materialization,
            new_prefill_temporary_gpu_kv_manager=_new_prefill_temp_gpu_kv_manager,
        )

    # ============ Pinned Public Lifecycle & Queue Surface ============

    def Init(self, max_input_length, max_decoding_length, num_queries):
        """Initialize or reconfigure before the persistent generate() loop starts."""
        if max_input_length is None or max_input_length <= 0:
            self.max_input_length = 8192 if not self._worker_lifecycle_engine.core_initialized else 0
        else:
            self.max_input_length = max_input_length
        self.max_decoding_length = max_decoding_length
        logging.info(
            f"Initializing batchgen with global rank {self.args.global_rank} "
            f"and world size {self.args.world_size} with PID: {os.getpid()}"
        )
        if not self._worker_lifecycle_engine.core_initialized:
            self._initialize_core_components(num_queries)
            self._worker_lifecycle_engine.mark_core_initialized()
        else:
            self._update_batch_config(num_queries)

        self.rank_ctx = build_rank_context(
            rank=self.rank, world_size=self.world_size, local_rank=self.local_rank,
            local_world_size=self.local_world_size,
            decode_group_size=self._phase_runtime.server_layout.decode.attention.group_size,
            prefill_group_size=self._phase_runtime.server_layout.prefill.attention.group_size,
        )
        self._sync_prefill_engine_runtime()
        logging.info(f"Engine on device {self.device} initialized/reconfigured.")

    def _debug_values(self) -> Optional[dict]:
        return self._debug_state_values

    def receive_debug_state(self, wire: Optional[dict], *, at_start: bool = False) -> None:
        state = get_debug_key_registry().from_wire(wire)
        if at_start:
            self._debug_state = state
            self._debug_state_values = state.to_wire()["values"] or None
            self._pending_debug_state = None
        else:
            self._pending_debug_state = state

    def _adopt_debug_state(self, phase: str) -> None:
        pending = self._pending_debug_state
        if pending is not None and pending.generation != self._debug_state.generation:
            baked = self._debug_state.rewarm_keys_changed(pending)
            if baked:
                raise RuntimeError(
                    f"Rank {self.rank}: debug state generation {pending.generation} changes "
                    f"{', '.join(baked)} on a running worker pool; these keys take effect "
                    "only through a re-warm of the pool"
                )
            self._debug_state = pending
            self._debug_state_values = pending.to_wire()["values"] or None
        self._pending_debug_state = None
        if self._debug_state_logged_generation != self._debug_state.generation or self._debug_state.values:
            self._debug_state_logged_generation = self._debug_state.generation
            if self.local_rank == 0:
                logging.info("%s phase=%s", format_debug_state_log_line(self._debug_state, node=self.args.nnode_rank), phase)

    def set_admission_queue(self, queue) -> None:
        self._admission_queue = queue

    def set_response_queue(self, queue) -> None:
        self._response_queue = queue
        self._prefill_engine.bind_runtime(response_queue=queue)

    def set_watchdog(self, watchdog) -> None:
        return self._worker_lifecycle_engine.set_watchdog(watchdog=watchdog)

    def set_decode_watchdog(self, watchdog) -> None:
        return self._worker_lifecycle_engine.set_decode_watchdog(watchdog=watchdog)

    def set_startup_phase_reporter(self, reporter) -> None:
        return self._worker_lifecycle_engine.set_startup_phase_reporter(reporter=reporter)

    def set_cohort_shutdown_probe(self, probe) -> None:
        self._rank_sync_engine.set_cohort_shutdown_probe(probe=probe)

    @property
    def cohort_shutdown_observed(self) -> bool:
        return self._rank_sync_engine.cohort_shutdown_observed

    def feed_watchdog(self) -> None:
        return self._worker_lifecycle_engine.feed_watchdog()

    def feed_decode_watchdog(self) -> None:
        return self._worker_lifecycle_engine.feed_decode_watchdog()

    def enable_decode_watchdog(self) -> None:
        return self._worker_lifecycle_engine.enable_decode_watchdog()

    def disable_decode_watchdog(self) -> None:
        return self._worker_lifecycle_engine.disable_decode_watchdog()

    def _ensure_async_dma(self) -> DecodeRoundAsyncChannel:
        return self._async_dma

    def _quiesce_decode_for_cohort_shutdown(self, pending_async_task=None) -> None:
        from batchgen.worker.decode_engine import (
            record_step_transport_probes,
            reset_quiesced_step_channels,
        )

        probes = record_step_transport_probes(
            self._decode_state, rank_sync=self._rank_sync_engine, rank=self.rank, self_exit=os._exit,
        )
        if probes is None:
            return
        async_dma = self._async_dma
        effective = pending_async_task if pending_async_task is not None else async_dma.pending_async_load_task
        outcome = quiesce_decode_for_cohort_shutdown(
            self._rank_sync_engine, rank=self.rank, torch_device=self.torch_device,
            pending_kv_append_tasks=async_dma.pending_kv_append_tasks + async_dma.pending_offload_tasks + probes,
            pending_async_task=effective,
            on_async_load_drained=async_dma.clear_async_load_tensors,
            kv_engine=self._kv_capacity_engine, decode_ctx=self._decode_phase_context(), async_dma=async_dma,
            disable_decode_watchdog=self.disable_decode_watchdog,
            take_deferred_wait_errors=async_dma.take_deferred_wait_errors,
            poll_retired_offloads=async_dma.poll_retired_offloads,
        )
        if outcome.self_exit_required:
            os._exit(self._rank_sync_engine.self_exit_on_quiesce_deadline(rank=self.rank, diagnostics=outcome.diagnostics))
            return
        reset_quiesced_step_channels(self._decode_state, self.torch_device)

    # ============ Admission Queue Polling & Intake ============

    def _poll_admissions(self, *, deadline_check=None, shutdown_probe=None) -> bool:
        from batchgen.worker.bounded_collective import (
            BoundedCollectiveShutdown,
            bounded_broadcast_object_list,
            make_wait_probe,
        )
        probe = make_wait_probe(
            "boundary admission", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
        )

        messages = []
        if self.rank == 0 and self._admission_queue is not None:
            while True:
                try:
                    msg = self._admission_queue.get_nowait()
                    if msg is None:
                        self._worker_lifecycle_engine.set_shutdown_requested(True)
                        break
                    elif isinstance(msg, dict) and msg.get("type") in self._QUEUE_MESSAGE_TYPES:
                        if (
                            msg.get("type") == "admit"
                            and isinstance(msg.get("entries"), list)
                            and messages
                            and messages[-1].get("type") == "admit"
                            and isinstance(messages[-1].get("entries"), list)
                        ):
                            prev = messages[-1]
                            new_msg = dict(prev)
                            new_msg["entries"] = list(prev["entries"]) + list(msg["entries"])
                            messages[-1] = new_msg
                        else:
                            messages.append(dict(msg))
                    elif isinstance(msg, dict) and "prompts" in msg:
                        raise LegacyInferenceDeprecated()
                    else:
                        raise RuntimeError(f"Rank {self.rank}: unexpected admission-queue message: {msg!r}")
                except queue_mod.Empty:
                    break

        has_new = len(messages) > 0

        # Broadcast status to all ranks
        if probe is None:
            status = torch.tensor(
                [1 if has_new else 0, 1 if self._worker_lifecycle_engine.shutdown_requested else 0],
                dtype=torch.int32, device=self.torch_device,
            )
            dist.broadcast(status, src=0)
            has_new = status[0].item() == 1
            self._worker_lifecycle_engine.set_shutdown_requested(status[1].item() == 1)
        else:
            status = [has_new, self._worker_lifecycle_engine.shutdown_requested]
            if not bounded_broadcast_object_list(
                status, src=0, rank=self.rank, device=self.torch_device, probe=probe,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary admission status")
            has_new, shutdown = status
            self._worker_lifecycle_engine.set_shutdown_requested(shutdown)

        if has_new:
            container = [messages]
            if probe is None:
                dist.broadcast_object_list(container, src=0)
            elif not bounded_broadcast_object_list(
                container, src=0, rank=self.rank, device=self.torch_device, probe=probe,
            ):
                raise BoundedCollectiveShutdown("cohort shutdown during boundary admission payload")
            messages = container[0]
            admitted = False
            for msg_data in messages:
                if self._take_queue_message(msg_data):
                    admitted = True
            return admitted

        return has_new

    def _update_max_input_length_after_admit(self, max_prompt: int) -> None:
        if max_prompt > self.max_input_length:
            self.max_input_length = max_prompt
            if self.rank == 0:
                logging.info(f"[ADMIT] Updated max_input_length to {self.max_input_length}")
            self._update_config_after_tokenization()

    def _assign_decode_dp_groups(self, uuids: List[str]) -> None:
        rt_cfg = self._prefix.prefix_cache_runtime_config
        _decode_entry_mod.assign_decode_dp_groups(
            uuids, self.global_batch, rank_ctx=self.rank_ctx, traj_store=self._traj,
            prefix_reuse=self._prefix, enable_prefix_cache=self.enable_prefix_cache,
            debug_values=self._debug_state_values,
            get_cost_profile=self._prefill_engine.prefix_rank_cost_profile_for_seqs,
            page_tokens=int(rt_cfg.group_specs[0].raw_page_tokens) if rt_cfg is not None else None,
            chunk_tokens=self._server_prefill_token_cap(),
            prefix_enabled=self._prefill_engine._prefill_prefix_pool_enabled,
            packing_mode=self._prefill_engine._prefix_rank_packing_mode,
        )

    def _assign_admitted_sequences_to_ranks(
        self, uuids: List[str], *, current_wave: bool = False, max_items_per_rank=None
    ) -> None:
        if current_wave or self._prefill_engine._prefill_prefix_pool_enabled():
            rt_cfg = self._prefix.prefix_cache_runtime_config
            _intake_mod.IntakePolicy.assign_ranks_for_prefix_sharing(
                None, uuids,
                current_wave=current_wave, query_book=self.query_book,
                packing_mode_enabled=self._prefill_engine._prefix_rank_packing_mode,
                get_cost_profile=self._prefill_engine.prefix_rank_cost_profile_for_seqs,
                page_tokens=int(rt_cfg.group_specs[0].raw_page_tokens) if rt_cfg is not None else None,
                chunk_tokens=self._server_prefill_token_cap(), rank_ctx=self.rank_ctx,
                device=self.torch_device, pool=self.global_batch, seq_table=self.seq_table,
                traj_store=self._traj, prefix_reuse=self._prefix, dist_module=dist,
                max_items_per_rank=max_items_per_rank,
            )
            return
        _intake_mod.assign_admitted_sequences_to_ranks(uuids, self.global_batch, rank_ctx=self.rank_ctx)

    def _free_queueing_rank_placement(self) -> bool:
        """Whether a wave's QUEUEING members may take any rank of the node."""
        ctx = getattr(self, "rank_ctx", None)
        if ctx is None or self.world_size <= 1:
            return False
        return (
            int(ctx.num_nodes) == 1
            and int(ctx.prefill_group_size) == 1
            and int(ctx.decode_group_size) == int(self.world_size)
            and self._prefill_engine._prefill_prefix_pool_enabled()
            and self._prefill_engine._prefix_rank_packing_mode(())
        )

    def _place_free_prefill_wave(self, prefill_uuids: List[str]) -> None:
        """Pack a free-placement wave's QUEUEING members onto ranks."""
        from batchgen.worker.prefill import free_placement_rank_caps

        seqs = [self.global_batch.get_sequence(uuid) for uuid in prefill_uuids]
        seqs = [seq for seq in seqs if seq is not None]
        pinned = [
            seq for seq in seqs
            if seq.status == SequenceStatus.EVICTED
            or getattr(seq, "evicted_token_ids", None) is not None
        ]
        if len(pinned) == len(seqs):
            return
        selection = self._prefill_state.admission_selection
        caps = free_placement_rank_caps(
            None if selection is None else selection.per_rank_sequence_free,
            [int(seq.assigned_rank) for seq in pinned],
        )
        self._assign_admitted_sequences_to_ranks(
            prefill_uuids, current_wave=True, max_items_per_rank=caps,
        )

    def _prefill_group_pool_budgets(self) -> dict:
        """The allocator plans each pool against its own participants' minima."""
        ctx = self.rank_ctx
        limits = [None] * ctx.decode_group_size
        dist.all_gather_object(
            limits,
            (self._prefill_state.pool_page_budget, self._prefill_state.pool_state_slots),
            group=self._decode_attention_group(),
        )
        if any(pages is None or slots is None for pages, slots in limits):
            raise RuntimeError("missing startup prefill pool capacity in decode group")
        base = self.rank - self.rank % ctx.decode_group_size
        width = ctx.prefill_group_size
        budgets = {}
        for offset in range(0, ctx.decode_group_size, width):
            pages, slots = zip(*limits[offset:offset + width])
            budgets[base + offset] = (min(pages), min(slots))
        return budgets

    def _take_queue_message(self, msg: dict) -> bool:
        if msg.get("type") == "debug_state":
            self.receive_debug_state(msg.get("state"))
            return False
        query_book = ensure_query_book(self)
        self._prefill_engine.bind_runtime(query_book=query_book)
        _intake_mod.IntakePolicy.admit_sequences_from_message(
            None, msg, rank_ctx=self.rank_ctx, pool=self.global_batch, seq_table=self.seq_table,
            traj_store=self._traj, prefix_reuse=self._prefix, decode_state=self._decode_state,
            query_book=query_book, response_queue=self._response_queue,
            model_context_length=self.model_context_length,
            prefill_prefix_pool_enabled=self._prefill_engine._prefill_prefix_pool_enabled,
            packing_mode_enabled=self._prefill_engine._prefix_rank_packing_mode,
            assign_ranks=self._assign_admitted_sequences_to_ranks,
            assign_decode_dp_groups=self._assign_decode_dp_groups,
            on_max_input_length=self._update_max_input_length_after_admit,
        )
        return True

    # ============ Core Initialization & Layout Validation ============

    def _check_planned_server_layout(self, manager_class) -> None:
        from batchgen.contracts.parallel_declaration import (
            check_planned_server_layout,
        )

        planned = getattr(self.engine_config.Basic_Config, "server_layout", None)
        check_planned_server_layout(manager_class, planned, int(self.world_size))
        self._check_requested_group_sizes(manager_class.__name__, planned)
        self._phase_runtime.update_phase_state(server_layout=planned)

    def _check_requested_group_sizes(self, model: str, layout) -> None:
        from batchgen.contracts import parallel_declaration as _pd

        check_kv_shard = getattr(_pd, "check_requested_kv_shard", None)
        if callable(check_kv_shard):
            check_kv_shard(
                model, layout, decode_attention_cp=self.args.decode_attention_cp
            )
        elif self.args.decode_attention_cp:
            raise _pd.UnsupportedLayoutError(
                f"--decode-attention-cp was requested, but {model} has no "
                "context-parallel KV shard declaration on this runtime"
            )
        flags = getattr(_pd, "REQUESTED_GROUP_FLAGS", {})
        uses_three_tuple = bool(flags) and len(next(iter(flags))) == 3
        if uses_three_tuple:
            requested = {
                ("prefill", "attention", "tp"): self.args.prefill_attention_tp,
                ("prefill", "moe", "ep"): self.args.prefill_moe_ep,
                ("prefill", "moe", "tp"): self.args.prefill_moe_tp,
                ("decode", "attention", "tp"): self.args.decode_attention_tp,
                ("decode", "moe", "ep"): self.args.decode_moe_ep,
                ("decode", "moe", "tp"): self.args.decode_moe_tp,
            }
        else:
            if self.args.prefill_moe_tp is not None:
                raise _pd.UnsupportedLayoutError(
                    f"--prefill-moe-tp {self.args.prefill_moe_tp} was requested, "
                    f"but {model} does not declare MoE tensor parallelism"
                )
            if self.args.decode_moe_tp is not None:
                raise _pd.UnsupportedLayoutError(
                    f"--decode-moe-tp {self.args.decode_moe_tp} was requested, "
                    f"but {model} does not declare MoE tensor parallelism"
                )
            requested = {
                ("prefill", "attention"): self.args.prefill_attention_tp,
                ("prefill", "moe"): self.args.prefill_moe_ep,
                ("decode", "attention"): self.args.decode_attention_tp,
                ("decode", "moe"): self.args.decode_moe_ep,
            }
        _pd.check_requested_group_sizes(model, layout, requested)

    def _resolve_server_layout(self) -> None:
        from batchgen.contracts.parallel_declaration import (
            check_built_layout_is_planned,
            resolve_server_layout,
        )

        layout, _ = resolve_server_layout(self.parallel_manager, int(self.world_size))
        check_built_layout_is_planned(type(self.parallel_manager).__name__, self._phase_runtime.server_layout, layout)

    def _rebind_resident_weights(self, bindings) -> None:
        skeleton, modules, rebound = self.skeleton_state_dict, {}, {}
        for key, (module_key, tensor_key) in bindings.items():
            if skeleton is None or key not in skeleton:
                raise KeyError(f"Resident weight {key!r} is missing from the skeleton")
            try:
                if module_key not in modules:
                    modules[module_key] = self.weights_storage.get_tensor(module_key)
                view = modules[module_key][tensor_key]
            except (KeyError, RuntimeError) as exc:
                raise RuntimeError(f"Cannot bind resident weight {key!r} to storage {module_key!r}[{tensor_key!r}]") from exc
            expected = skeleton[key]
            if view.shape != expected.shape or view.dtype != expected.dtype:
                raise ValueError(
                    f"Resident weight {key!r} requires shape {tuple(expected.shape)} "
                    f"and dtype {expected.dtype}, got shape {tuple(view.shape)} and dtype {view.dtype}"
                )
            rebound[key] = view
        skeleton.update(rebound)

    def _bind_dfly_target(self):
        self._spec_settings = self._spec_settings.bind_target(self.loaded_model_config)
        self._initialize_tap_store()
        self._prefix.bind_tap_store(self.spec_tap_store)

    def _initialize_tap_store(self):
        from batchgen.worker.spec_tap_store import SpecHiddenTapStore
        self.spec_tap_store = SpecHiddenTapStore(
            () if self._spec_settings is None else self._spec_settings.capture_layer_indices,
            capture_spec=None if self._spec_settings is None else self._spec_settings.capture_spec,
            **({} if self._spec_settings is None else self._spec_settings.tap_retention),
        )

    def _initialize_core_components(self, num_queries: int) -> None:
        logging.info(f"Rank {self.rank}: Performing one-time core initialization")
        config_torch_module_initializer()

        self.model_config = load_model_config(self.huggingface_ckpt_name)
        model_max = getattr(self.model_config, "max_position_embeddings", 131072)
        self.model_context_length = resolve_max_model_len(getattr(self.args, "max_model_len", None), model_max)
        if self.rank == 0:
            logging.info("Deployment max_model_len requested: %s", self.model_context_length)

        self.tokenizer = load_model_tokenizer(self.huggingface_ckpt_name)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.eos_token_ids = getattr(self.tokenizer, "eos_token_ids", {self.eos_token_id})
        self.pad_token_id = getattr(self.tokenizer, "pad_token_id", 0)
        logging.info(f"Rank {self.rank}: EOS token IDs set to {self.eos_token_ids}, pad_token_id={self.pad_token_id}")

        self._kv_state.update_host_kv_views(
            host_kv_cache_size=self.args.host_kv_cache_size,
            global_host_kv_cache_size_gb=self.args.global_host_kv_cache_size_gb,
            token_k_cache_byte_size=2048,
            num_k_storage_tokens=math.floor(50 * (1024**3) / 32 / 2048),
        )
        reset_query_book(self)

        from batchgen.worker.engine.composition_root import (
            native_spec_manager_options,
        )
        input_arguments = {
            "huggingface_ckpt_name": self.huggingface_ckpt_name, "hf_cache_dir": self.hf_cache_dir,
            "cache_dir": self.cache_dir, "converted_ckpt_dir": self.converted_ckpt_dir,
            "max_prompt_length": self.max_input_length, "max_decoding_length": self.max_decoding_length,
            "device": self.device, "skeleton_state_dict": self.skeleton_state_dict,
            "shm_name": self.shm_name, "tensor_meta_shm_name": self.tensor_meta_shm_name,
            "engine_config_json_dir": None, "host_kv_cache_size": self._kv_state.host_kv_cache_size,
            "global_host_kv_cache_size_gb": self._kv_state.global_host_kv_cache_size_gb,
            "kv_dtype": self.kv_dtype, "primary_kv_layout": self.primary_kv_layout,
            "dist_init_addr": self.dist_init_addr,
            "local_rank": self.local_rank, "rank": self.global_rank, "global_rank": self.global_rank,
            "world_size": self.world_size, "gpu_arch": self.gpu_arch,
            "gpu_memory_frac": self.gpu_memory_frac,
            "enable_ep_with_offloading": self.args.enable_ep_with_offloading,
            "ep_offloading_ratio": self.args.ep_offloading_ratio,
            "pre_dequantize_weights": self.args.pre_dequantize_weights,
            "distributed_weight_config": self.args.distributed_weight_config,
            "enable_deepep": getattr(self.args, "enable_deepep", False),
            "prefill_moe_mode": getattr(self.args, "prefill_moe_mode", None),
            **native_spec_manager_options(self._spec_settings),
            "decode_eplb_mode": self.args.decode_eplb_mode, "decode_eplb_map": self.args.decode_eplb_map,
            "prefill_attention_tp": self.args.prefill_attention_tp, "prefill_moe_ep": self.args.prefill_moe_ep,
            "prefill_moe_tp": self.args.prefill_moe_tp,
            "prefill_wave_micro_batches": self.args.prefill_wave_micro_batches,
            "decode_attention_tp": self.args.decode_attention_tp, "decode_moe_ep": self.args.decode_moe_ep,
            "decode_moe_tp": self.args.decode_moe_tp,
            "decode_attention_cp": self.args.decode_attention_cp,
            "decode_custom_allreduce": self.args.decode_custom_allreduce,
            "decode_comm_backend": self.args.decode_comm_backend,
            "enable_prefix_cache": bool(self.args.enable_prefix_cache),
            "debug_num_layers": getattr(self.args, "debug_num_layers", None),
            "expert_weight_layout": self.args.expert_weight_layout,
            "num_kda_slots": self.args.num_kda_slots,
            "planned_row_context": self.args.planned_row_context,
        }
        for _opt_field in ("k3_moe_decode_impl",):
            input_arguments[_opt_field] = getattr(self.args, _opt_field, None)
        logging.info(f"kv_dtype: {input_arguments['kv_dtype']}")

        self.initializer = get_model_initializer(self.huggingface_ckpt_name)
        declare_bindings = getattr(self.initializer, "resident_weight_bindings", None)
        if declare_bindings is not None:
            bindings = declare_bindings(self.skeleton_state_dict)
            if bindings:
                self._rebind_resident_weights(bindings)
        self.input_arguments = InputArguments(**input_arguments)
        self.initializer = self.initializer(self.input_arguments)
        self.core_engine, self.engine_config, self.model_config, self.loaded_model_config = (
            self.initializer.Init(self.weights_storage)
        )
        if self._spec_settings is not None and self._spec_settings.algorithm == "dfly":
            self._bind_dfly_target()
        require_layer_truncation_applied(
            self.huggingface_ckpt_name, self.loaded_model_config, getattr(self.args, "debug_num_layers", None)
        )
        self.engine_config.Basic_Config.max_model_len = self.model_context_length
        self.engine_config.Basic_Config.decode_eplb_mode = self.input_arguments.decode_eplb_mode
        self.engine_config.Basic_Config.decode_eplb_map = self.input_arguments.decode_eplb_map
        if self.enable_prepack and not getattr(self.engine_config.Module_Batching_Config, "prefill_prepack_supported", True):
            logging.warning("prefill prepack disabled: the model's planner declares the padded eager prefill layout only")
            self.enable_prepack = False
        self._weight_passes = _WeightPasses(self.core_engine, self.rank)
        self._graph.adopt_adapter(self.initializer, model_name=self.model_name)

        if isinstance(self._kv_state.host_paged_kv_worker_view, DualHostKVCoordinator):
            self.core_engine.host_paged_kv_worker_view = self._kv_state.host_paged_kv_worker_view.primary
            self._kv_state.update_host_kv_views(worker_view_aux=self._kv_state.host_paged_kv_worker_view.auxiliary)
        else:
            self.core_engine.host_paged_kv_worker_view = self._kv_state.host_paged_kv_worker_view
        # The native engine only accepts bound properties. Keep the arena
        # identity on the Python config shared with the model manager.
        self.engine_config.Basic_Config.flash_host_pages_memfd_identity = (
            int(getattr(self.args, "flash_host_pages_memfd_pid", -1)),
            int(getattr(self.args, "flash_host_pages_memfd_fd", -1)),
        )
        self.engine_config.Basic_Config.num_queries = num_queries

        require_cuda_graph_flag_supported(self.model_name, enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False))
        if self.args.disable_cuda_graphs:
            self.engine_config.Basic_Config.enable_cuda_graphs = False
        elif any_cuda_graph_requested(self.model_name, enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False)):
            self.engine_config.Basic_Config.enable_cuda_graphs = True

        self.engine_config.EP_Config.enable_offloading = self.args.enable_ep_with_offloading
        self.engine_config.EP_Config.offloading_ratio = self.args.ep_offloading_ratio
        if hasattr(self.model_config, "pre_dequantize_weights"):
            self.model_config.pre_dequantize_weights = self.args.pre_dequantize_weights

        manager_class = get_model_parallel_strategy_manager(self.huggingface_ckpt_name)
        self._check_planned_server_layout(manager_class)
        self.parallel_manager = manager_class(
            self.loaded_model_config, self.engine_config, self.model_config, self.core_engine,
            self.skeleton_state_dict, self.local_rank, self.global_rank, self.world_size,
            **native_spec_manager_options(self._spec_settings),
        )
        if self.args.decode_eplb_mode != "off" and not (
            hasattr(self.parallel_manager, "supports_decode_eplb") and self.parallel_manager.supports_decode_eplb()
        ):
            raise ValueError(
                f"--decode-eplb-mode {self.args.decode_eplb_mode} is set but "
                f"{type(self.parallel_manager).__name__} does not support decode EPLB"
            )
        self._traj.bind_parallel_manager(self.parallel_manager)
        self._resolve_server_layout()
        verify_manager_phase_contract(parallel_manager=self.parallel_manager)
        verify_manager_model_hooks(parallel_manager=self.parallel_manager)
        self._initialize_trajectory_book()
        logging.info(f"Rank {self.rank}: One-time core initialization completed")

    def _initialize_trajectory_book(self) -> None:
        if self._traj.trajectory_book is not None:
            return
        if self.model_context_length is None:
            raise RuntimeError("model context must be known before creating QueryBook")
        page_tokens = SequenceEntry.PAGE_SIZE
        capacity_bytes = int(self._traj.input_ids_pool_size_gb * (1024**3))
        page_bytes = page_tokens * QueryBook.TOKEN_BYTES
        page_count = capacity_bytes // page_bytes
        if page_count <= 0:
            raise ValueError(f"input_ids pool budget {capacity_bytes} bytes cannot hold one {page_tokens}-token page")
        storage, memfd = allocate_node_shared_tensor(
            label=f"{self._traj.query_book_shm_prefix}trajectory_n{node_of_rank(self.rank, self.local_world_size)}",
            rows=page_count, width=page_tokens, dtype=torch.int32, is_creator=self.local_rank == 0,
            exchange=self._kv_capacity_engine.exchange_node_memfd_identity,
            barrier=dist.barrier,
        )
        self._traj.install_book(
            memfd=memfd,
            book=QueryBook(capacity_bytes=page_count * page_bytes, page_tokens=page_tokens, storage=storage),
        )
        logging.info(
            "Rank %s: unified trajectory pool ready: budget=%.3f GiB pages=%s page_tokens=%s max_context=%s sequence_capacity=%s",
            self.rank, self._traj.trajectory_book.memory_bytes / (1024**3), self._traj.trajectory_book.page_count,
            page_tokens, self.model_context_length,
            self._traj.trajectory_book.reservation_total_capacity(self.model_context_length),
        )

    def _publish_trajectory_pool_capacity(self) -> None:
        self._traj.publish_pool_capacity(
            response_queue=self._response_queue, rank=self.rank, model_context_length=self.model_context_length
        )

    def _update_batch_config(self, num_queries: int) -> None:
        self.engine_config.Basic_Config.max_decoding_length = self.max_decoding_length
        self.engine_config.Basic_Config.set_max_prompt_length(self.max_input_length)
        self.engine_config.Basic_Config.num_queries = num_queries
        if self.input_arguments is not None:
            self.input_arguments.max_prompt_length = self.max_input_length
            self.input_arguments.padding_length = self.max_input_length
            self.input_arguments.max_decoding_length = self.max_decoding_length
            self.input_arguments.num_queries = num_queries
        reset_query_book(self)
        logging.info(
            f"Rank {self.rank}: Batch config updated (max_input={self.max_input_length}, "
            f"max_decode={self.max_decoding_length}, num_queries={num_queries})"
        )

    def _update_config_after_tokenization(self) -> None:
        if self.engine_config is None:
            return
        old_max = self.engine_config.Basic_Config.get_max_prompt_length()
        if old_max != self.max_input_length:
            logging.info(f"Rank {self.rank}: Updating max_prompt_length from {old_max} to {self.max_input_length}")
            self.engine_config.Basic_Config.set_max_prompt_length(self.max_input_length)
            if self.input_arguments is not None:
                self.input_arguments.max_prompt_length = self.max_input_length
                self.input_arguments.padding_length = self.max_input_length

    # ============ Phase Context, Completion & KV Capacity Wiring ============

    def _build_decode_phase_context(self) -> DecodePhaseContext:
        return DecodePhaseContext(
            facts=RankFacts(
                rank=self.rank, world_size=self.world_size, local_rank=self.local_rank,
                local_world_size=self.local_world_size, rank_ctx=self.rank_ctx,
                attn_tp_size=self._phase_runtime.server_layout.decode.attention.group_size,
                device=self.torch_device, page_size=self.page_size, max_step_tokens=self.max_step_tokens,
                crossing_reserve_pages=self.crossing_reserve_pages, draft_kv_pages_per_seq=self.draft_kv_pages_per_seq,
                enable_prefix_cache=self.enable_prefix_cache, enable_host_kv_eviction=self.enable_host_kv_eviction,
                host_kv_chunk_size=self.host_kv_chunk_size,
                prefix_cache_debug_stats=bool(self._prefix.prefix_cache_debug_stats),
                shared_prefix_admission=bool(self._prefix.shared_prefix_admission),
            ),
            sched=SchedulingState(pool=self.global_batch, seq_table=self.seq_table, trajectories=self._traj, prefix=self._prefix),
            gpu_kv=self._kv_state.gpu_paged_kv_cache_manager, host_view=self._kv_state.host_paged_kv_worker_view,
            host_view_aux=self._kv_state.host_paged_kv_worker_view_aux, core_engine=self.core_engine,
            gpu_resident=self._kv_state.sequences_with_gpu_kv,
            prefix_coordinator=self._prefix.prefix_cache_coordinator,
            prefix_runtime=self._prefix.prefix_cache_runtime_config,
            lifecycle_observer=self.decode_lifecycle_observer, chunk_sizer=self._kv_state.adaptive_chunk_sizer, parallel_manager=self.parallel_manager,
        )

    def _decode_phase_context(self) -> DecodePhaseContext:
        return self._phase_runtime.decode_phase_context(self._build_decode_phase_context)

    def _make_completion_context(self) -> CompletionContext:
        return CompletionContext(eos_token_ids=frozenset(self.eos_token_ids), model_context_length=self.model_context_length, rank=self.rank)

    def _completion_outlet(self, decode_ctx=None) -> CompletionOutlet:
        return CompletionOutlet(
            decode_ctx=decode_ctx if decode_ctx is not None else self._decode_phase_context(),
            completion_ctx=self._make_completion_context(), query_book=self.query_book, tokenizer=self.tokenizer,
            pad_token_id=self.pad_token_id,
            detokenization_include_special_tokens=self.detokenization_include_special_tokens,
            response_queue=self._response_queue, kv_capacity_engine=self._kv_capacity_engine,
            step_observability_engine=self._step_observability_engine, batch_logprobs=self._decode_state.batch_logprobs,
            tap_store=self.spec_tap_store if self._spec_settings is not None else None,
        )

    def _sync_sequence_metadata(self, decode_uuids: List[str], **wait_hooks) -> None:
        _sync_sequence_metadata_collective(
            decode_uuids, self.global_batch, self._uuid_to_local_map, self._traj, self.rank, self.world_size,
            decode_group_size=self._phase_runtime.server_layout.decode.attention.group_size,
            collective=dist, owner_reports=host_kv_owner_reports, device=self.torch_device, **wait_hooks,
            sync_trajectory_metadata=self._traj.sync_seq_metadata, owns_host_kv=self.rank_ctx.owns_host_kv,
        )

    def _deployment_context_bound_tokens(self) -> int:
        return self._kv_capacity_engine._deployment_context_bound_tokens(model_context_length=self.model_context_length)

    def _bind_gpu_paged_kv_manager(self, manager) -> None:
        self._phase_runtime.assert_gpu_kv_rebind_allowed(rank=self.rank)
        self._kv_capacity_engine._bind_gpu_paged_kv_manager(manager, core_engine=self.core_engine)

    def _destroy_gpu_paged_kv_cache(self, *, empty_cuda_cache: bool = False, keep_buffers: bool = False) -> None:
        self._kv_capacity_engine._destroy_gpu_paged_kv_cache(
            rank=self.rank, pool=self.global_batch, empty_cuda_cache=empty_cuda_cache, keep_buffers=keep_buffers
        )

    def _with_cuda_graph_page_table_capacity(self, config):
        engine = self._kv_capacity_engine
        top_bucket = max(self._decode_graph_bucket_sizes()) if self._whole_model_decode_graphs_requested() else None
        return engine._with_cuda_graph_page_table_capacity(
            engine._make_page_table_capacity_request(
                engine_config=self.engine_config, model_config=self.model_config, args=self.args,
                _deployment_context_bound_tokens=self._deployment_context_bound_tokens,
                decode_graph_top_bucket=top_bucket,
            ),
            config,
        )

    def _verify_deployment_max_model_len(self, pool_gb: float) -> None:
        decode_ctx = self._decode_phase_context()
        layout = self._phase_runtime.server_layout
        decode_attention = getattr(getattr(layout, "decode", None), "attention", None)
        decode_kv_shard = getattr(decode_attention, "kv_shard", "replicated")
        length = self._kv_capacity_engine._verify_deployment_max_model_len(
            pool_gb, rank=self.rank, local_rank=self.local_rank, world_size=self.world_size,
            local_world_size=self.local_world_size,
            huggingface_ckpt_name=getattr(self, "_kv_profile_source", self.huggingface_ckpt_name),
            kv_dtype=self.kv_dtype,
            model_context_length=self.model_context_length, args=self.args, traj=self._traj,
            decode_attn_tp_size=self._phase_runtime.server_layout.decode.attention.group_size,
            decode_kv_shard=decode_kv_shard,
            ctx=decode_ctx,
        )
        self.model_context_length = length
        self._prefill_engine.bind_runtime(model_context_length=length)
        self.engine_config.Basic_Config.max_model_len = length

    def _init_gpu_kv_with_actual_size(self) -> None:
        engine = self._kv_capacity_engine
        self._ensure_spec_runtime()
        layout = self._phase_runtime.server_layout
        decode_attention = getattr(getattr(layout, "decode", None), "attention", None)
        decode_kv_shard = getattr(decode_attention, "kv_shard", "replicated")
        decode_attn_tp_size = int(getattr(decode_attention, "group_size", 1))
        engine._init_gpu_kv_with_actual_size(
            draft_allocation_bytes=self.draft_allocation_bytes, resident_draft_allocation_bytes=self.resident_draft_allocation_bytes,
            rank=self.rank, local_rank=self.local_rank, torch_device=self.torch_device,
            gpu_memory_frac=self.gpu_memory_frac, phase=self._phase_runtime.phase,
            draft_bytes_per_token=0 if self._spec_runtime is None else self._spec_runtime.draft_pool_bytes_per_token,
            huggingface_ckpt_name=getattr(self, "_kv_profile_source", self.huggingface_ckpt_name),
            kv_dtype=self.kv_dtype,
            decode_kv_shard=decode_kv_shard,
            decode_attn_tp_size=decode_attn_tp_size,
            _with_cuda_graph_page_table_capacity=self._with_cuda_graph_page_table_capacity,
            _bind_gpu_paged_kv_manager=self._bind_gpu_paged_kv_manager,
            _verify_deployment_max_model_len=self._verify_deployment_max_model_len,
        )

    def _check_host_kv_watermark_trigger(self, **wait_hooks) -> bool:
        engine, ctx = self._kv_capacity_engine, self._decode_phase_context()
        return engine._check_host_kv_watermark_trigger(
            rank=self.rank, local_rank=self.local_rank, world_size=self.world_size,
            enable_decode_preemption=self.enable_decode_preemption, enable_host_kv_eviction=self.enable_host_kv_eviction,
            host_kv_watermark=self.host_kv_watermark, pool=self.global_batch,
            ctx=ctx, device=self.torch_device, **wait_hooks,
        )

    def _rebalance_host_kv(self) -> None:
        engine, ctx = self._kv_capacity_engine, self._decode_phase_context()
        return engine._rebalance_host_kv(
            ctx, self.enable_decode_preemption, self.query_book,
            _get_or_create_gloo_group=self._rank_sync_engine.get_or_create_gloo_group,
            _sync_sequence_metadata=self._sync_sequence_metadata,
            _bump_decode_row_epoch=self.seq_table.bump_row_epoch,
        )

    # ============ Startup Preparation & Server Config Snapshot ============

    def _snapshot_server_config(self) -> None:
        from batchgen.contracts.parallel_declaration import (
            resolve_server_layout,
        )
        from batchgen.worker.server_config import ServerConfig

        layout = self._phase_runtime.server_layout
        built, declaration = resolve_server_layout(self.parallel_manager, int(self.world_size), self._graph)
        if built != layout:
            raise RuntimeError(f"the layout the built model declares differs from the layout resolved at construction: built={built} resolved={layout}")
        slots = layout.declaration(declaration.decode_graph).rendered_slots()
        graph = declaration.decode_graph
        gpu_manager = self._kv_state.gpu_paged_kv_cache_manager
        if gpu_manager is None:
            raise RuntimeError("server config snapshot needs the sized device-KV pool; it must run before the startup switch to prefill retires it")
        if self._kv_state.gpu_kv_cache_size_gb is None:
            raise RuntimeError("server config snapshot needs the measured device-KV size")
        book = self._traj.trajectory_book
        if book is None:
            raise RuntimeError("server config snapshot needs the trajectory pool")
        self._worker_lifecycle_engine.set_server_config(
            ServerConfig(
                prefill_attn=slots["prefill_attention"], prefill_moe=slots["prefill_moe"],
                decode_attn=slots["decode_attention"], decode_moe=slots["decode_moe"],
                cuda_graphs=graph.mode != "off", graph_buckets=graph.buckets,
                host_kv_gib=float(self._kv_state.global_host_kv_cache_size_gb),
                host_kv_pages=self._kv_capacity_engine._get_host_kv_total_pages(),
                device_kv_gib=float(self._kv_state.gpu_kv_cache_size_gb),
                device_kv_pages=int(gpu_manager.get_stats().num_total_pages),
                gpu_memory_frac=float(self.gpu_memory_frac),
                max_pool=int(book.reservation_total_capacity(self.model_context_length)),
                prefill_wave_tokens=self._prefill_wave_compute_tokens(),
                num_layers=int(self.model_config.num_hidden_layers),
                num_layers_full=int(getattr(self.loaded_model_config, "num_hidden_layers_full", self.model_config.num_hidden_layers)),
            ).as_dict()
        )

    @property
    def startup_transient(self):
        return self._worker_lifecycle_engine.startup_probe.deployment

    def _probe_startup_transient(self, *, seam: str, capture: Optional[Callable[[], None]]) -> None:
        self._worker_lifecycle_engine.startup_probe.measure(
            self._phase_runtime.phase, self._phase_runtime.decode_padding_bsz, self.parallel_manager,
            self.rank, self.local_rank, self.world_size, seam=seam, capture=capture,
            snapshot_server_config=self._snapshot_server_config, torch=torch, dist=dist,
        )

    def prepare_deployment(self) -> None:
        """Resolve and verify max_model_len against decode residency before readiness."""
        self._adopt_debug_state("prefill")
        wave_debug = self._debug_state_values or {}
        self._prefill_state.record_wave(wave_uuids=[], wave_debug=wave_debug)
        self._phase_runtime.update_phase_state(phase_prefill_debug=wave_debug)
        with self._worker_lifecycle_engine._startup_phase(name="model-build"):
            if not self._worker_lifecycle_engine.core_initialized:
                self.Init(None, 1, 0)
        with self._worker_lifecycle_engine._startup_phase(name="communicator-init"):
            self._rank_sync_engine.ensure_pynccl_communicator(
                rank=self.rank, world_size=self.world_size, local_rank=self.local_rank, torch_device=self.torch_device
            )
        with self._worker_lifecycle_engine._startup_phase(name="decode-shard-build"):
            if self._persistent_phase_enabled():
                self._build_persistent_phase_instances()
            else:
                prefill_key = self._desired_phase_key("prefill", wave_uuids=())
                self._load_decode_model(comm=self._rank_sync_engine.comm)
                self._init_gpu_kv_with_actual_size()
                self._probe_startup_transient(
                    seam=_startup_transient.SEAM_DEPLOYMENT_PREPARE,
                    capture=self._startup_decode_graph_capture(prefill_key),
                )
                self._transition_phase(prefill_key)
                self.set_phase("prefill")
                self._install_prefill_weight_copy_pipeline(False)
                if self.enable_prefix_cache:
                    self._prefill_engine._measure_prefill_prefix_kv_budget(
                        attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size
                    )
        logging.info("Deployment max_model_len verified: %s", self.model_context_length)

    def prepare_pre_readiness_startup(self) -> None:
        """Run workload-independent one-time startup work before readiness."""
        if self._worker_lifecycle_engine.pre_readiness_startup_completed:
            return
        logging.info(f"Rank {self.rank}: [STARTUP] Building model and weight pipeline before readiness")
        with self._worker_lifecycle_engine._startup_phase(name="model-build"):
            self.Init(None, _STARTUP_MAX_DECODING_LENGTH, 0)
        preload = getattr(self.parallel_manager, "preload_runtime_extensions", None)
        if preload is not None:
            with self._worker_lifecycle_engine._startup_phase(name="extension-preload"):
                preload()
        with self._worker_lifecycle_engine._startup_phase(name="communicator-init"):
            self._rank_sync_engine.ensure_pynccl_communicator(
                rank=self.rank, world_size=self.world_size, local_rank=self.local_rank, torch_device=self.torch_device
            )
            self.parallel_manager.set_comm(self._rank_sync_engine.comm)

        shuffle = getattr(self.parallel_manager, "shuffle_expert_store_if_needed", None)
        if callable(shuffle):
            with self._worker_lifecycle_engine._startup_phase(name="expert-store-shuffle"):
                shuffle(self.shm_name)

        startup_prefill_mode = self._server_prefill_moe_mode()
        with self._worker_lifecycle_engine._startup_phase(name="decode-shard-build"):
            self._load_decode_model(comm=self._rank_sync_engine.comm)
        with self._worker_lifecycle_engine._startup_phase(name="prefill-configure"):
            self.parallel_manager.set_prefill_moe_mode(startup_prefill_mode)
            prefill_key = PhaseKey("prefill", startup_prefill_mode, ())
            self._phase_runtime.update_phase_state(phase_profile_overrides=())
            self._transition_phase(prefill_key)
            self.set_phase("prefill")
            self._install_prefill_weight_copy_pipeline(False)

        prewarm_exchange = getattr(self.parallel_manager, "prewarm_deepep_exchange", None)
        if prewarm_exchange is not None:
            with self._worker_lifecycle_engine._startup_phase(name="prewarm"):
                prewarm_exchange()
        if self.enable_prefix_cache:
            self._prefill_engine._measure_prefill_prefix_kv_budget(
                attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size
            )
        self._worker_lifecycle_engine.mark_pre_readiness_startup_completed()
        logging.info(f"Rank {self.rank}: [STARTUP] Prefill phase ready")

    def arm_late_compile_guard_at_readiness(self) -> None:
        arm = getattr(self.parallel_manager, "arm_late_compile_guard", None)
        if arm is not None:
            arm()
        post_readiness.arm(self.rank)

    # ============ Phase Transition & CUDA Graph Lifecycle ============

    def _install_prefill_weight_copy_pipeline(self, prefill_profile_enabled: bool) -> None:
        transport = self._cross_transport
        installed, fingerprint = install_prefill_weight_copy_pipeline(
            prefill_profile_enabled, rank=self.rank, world_size=self.world_size,
            local_rank=self.local_rank, local_world_size=self.local_world_size,
            core_engine=self.core_engine, parallel_manager=self.parallel_manager,
            weight_passes=self._weight_passes, cross_transport=transport,
            weight_copy_task=transport.weight_copy_task,
            streamed_sp8_h2d_installed=self._prefill_state.streamed_sp8_h2d_installed,
            streamed_sp8_weight_copy_fingerprint=self._prefill_state.streamed_sp8_weight_copy_fingerprint,
            weight_copy_task_fingerprint=_weight_copy_task_fingerprint,
            daemon_weight_source=bool(getattr(self.args, "distributed_weight_config", None)),
            num_prefill_module_buffer=self.engine_config.GPU_Buffer_Config.num_prefill_module_buffer,
            shm_prefix=self._traj.query_book_shm_prefix,
            exchange=self._kv_capacity_engine.exchange_node_memfd_identity,
        )
        self._prefill_state.set_streamed_sp8_fingerprint(installed, fingerprint)

    def _assert_phase_switch_clean(self, direction: str, *, reused: bool) -> None:
        if direction == "prefill_to_decode":
            if reused:
                if not getattr(self.parallel_manager, "decode_experts_resident", False):
                    raise RuntimeError(f"Rank {self.rank}: prefill->decode switch activated a reused decode instance whose routed experts are not mapped")
                self._kv_capacity_engine._assert_kv_region_mapped("prefill->decode", rank=self.rank)
                self._graph.assert_state_kept("prefill->decode", rank=self.rank)
                self._assert_decode_attention_weights_registered()
            return
        if direction == "decode_to_prefill":
            if reused:
                self._graph.assert_state_kept("decode->prefill", rank=self.rank)
                if self._persistent_phase_enabled():
                    self._kv_capacity_engine._assert_kv_region_mapped("decode->prefill", rank=self.rank)
                else:
                    self._kv_capacity_engine._assert_kv_region_released("decode->prefill", rank=self.rank)
                if getattr(self.parallel_manager, "decode_experts_resident", False):
                    raise RuntimeError(f"Rank {self.rank}: decode->prefill switch left the decode routed experts mapped; prefill needs that memory back")
                return
            self._graph.assert_no_live_graphs("decode->prefill", rank=self.rank)
            return
        raise ValueError(f"unknown phase-switch direction {direction!r}")

    def _desired_phase_key(self, phase: str, *, wave_uuids: Tuple[str, ...] = ()) -> PhaseKey:
        if phase == "decode":
            return PhaseKey("decode", self._server_prefill_moe_mode(), self._phase_runtime.phase_profile_overrides)
        if phase != "prefill":
            raise ValueError(f"unsupported phase {phase!r}")
        wave_uuids = tuple(wave_uuids)
        if wave_uuids != tuple(self._prefill_state.wave_uuids):
            raise RuntimeError(f"Rank {self.rank}: prefill phase key requested for {len(wave_uuids)} sequences that wave setup did not resolve")
        prefill_debug = self._prefill_state.wave_debug
        self._weight_passes.set_end_delay(_weight_pass_end_delay(prefill_debug.get("weight_pass_end_delay"), self.rank))
        phase_state.bind_debug(wrapper_phase, batchgen_debug=prefill_debug or None)
        from batchgen.ops.moe.stream_transport import StreamTransport

        StreamTransport.verify_bytes_enabled = _debug_flag_enabled(prefill_debug.get("k3_seam_verify_bytes"))
        _profile_key = "k3_prefill_profile"
        profile_flag = _debug_flag_enabled(prefill_debug.get(_profile_key))
        self._phase_runtime.update_phase_state(
            phase_prefill_debug=prefill_debug,
            phase_prefill_profile=profile_flag,
            phase_profile_overrides=((_profile_key, profile_flag),) if _profile_key in prefill_debug else (),
        )
        return PhaseKey("prefill", self._server_prefill_moe_mode(), self._phase_runtime.phase_profile_overrides)

    def _server_prefill_moe_mode(self) -> Optional[str]:
        resolved = self._phase_runtime.server_prefill_moe_mode_resolved
        if resolved is None:
            manager = self.parallel_manager
            declares = (hasattr(manager, "default_prefill_moe_mode"), hasattr(manager, "set_prefill_moe_mode"))
            if declares[0] != declares[1]:
                raise RuntimeError(f"{type(manager).__name__} declares only one of default_prefill_moe_mode / set_prefill_moe_mode")
            requested = getattr(self.args, "prefill_moe_mode", None)
            if requested is not None and not declares[0]:
                raise ValueError(f"--prefill-moe-mode {requested} is set but {type(manager).__name__} has no prefill MoE modes")
            mode = manager.default_prefill_moe_mode() if declares[0] else None
            if requested is not None and mode != requested:
                raise RuntimeError(f"{type(manager).__name__} resolved prefill MoE mode {mode!r}, but the server was started with --prefill-moe-mode {requested}")
            resolved = (mode,)
            self._phase_runtime.update_phase_state(server_prefill_moe_mode_resolved=resolved)
            logging.info("Rank %s: server prefill MoE mode is %s for every wave", self.rank, mode)
        return resolved[0]

    def _server_prefill_token_cap(self) -> int:
        return prefill_token_cap_for_mode(self.engine_config.Module_Batching_Config, self._server_prefill_moe_mode())

    def _require_server_prefill_moe_mode(self, desired: PhaseKey) -> None:
        server_mode = self._server_prefill_moe_mode()
        if desired.prefill_moe_mode != server_mode:
            raise RuntimeError(
                f"Rank {self.rank}: phase_enter({desired!r}) carries prefill MoE mode {desired.prefill_moe_mode!r}, "
                f"but this server runs {server_mode!r} for its lifetime"
            )

    def _phase_exit_mode(self, live: PhaseKey, desired: PhaseKey) -> ExitMode:
        unchanged = live.prefill_moe_mode == desired.prefill_moe_mode and live.profile_overrides == desired.profile_overrides
        return ExitMode.SUSPEND if unchanged and self.parallel_manager.holds_instance(live.phase) else ExitMode.RETIRE

    def _retire_kept_phase_instances(self, live: PhaseKey) -> None:
        manager = self.parallel_manager
        self._phase_runtime.drop_kept_phase_key(live.phase)
        if manager.holds_instance(live.phase):
            raise RuntimeError(f"Rank {self.rank}: {type(manager).__name__}.phase_exit({live!r}, RETIRE) still holds a {live.phase} instance")
        for phase in PHASES:
            kept = self._phase_runtime.kept_phase_keys.get(phase)
            if not manager.holds_instance(phase):
                self._phase_runtime.drop_kept_phase_key(phase)
                continue
            if kept is None:
                raise RuntimeError(f"Rank {self.rank}: {type(manager).__name__} holds a {phase} instance the worker never entered")
            manager.phase_exit(kept, ExitMode.RETIRE)
            if manager.holds_instance(phase):
                raise RuntimeError(f"Rank {self.rank}: {type(manager).__name__}.phase_exit({kept!r}, RETIRE) still holds a {phase} instance")
            self._phase_runtime.drop_kept_phase_key(phase)

    def _require_resumable_instance(self, desired: PhaseKey) -> None:
        if not self.parallel_manager.holds_instance(desired.phase):
            return
        kept = self._phase_runtime.kept_phase_keys.get(desired.phase)
        if kept != desired:
            raise RuntimeError(f"Rank {self.rank}: entering {desired!r} would resume the {desired.phase} instance kept under {kept!r}")

    def _prepare_phase_exit(self, live: PhaseKey, desired: PhaseKey) -> None:
        self._weight_passes.close()
        self.core_engine.stop_h2d_worker()
        self.core_engine.clear_kv_copy_queue()
        self._cross_transport.uninstall_replica_transport(
            engine=self.core_engine,
            rank=self.rank,
            streamed_sp8_h2d_installed=self._prefill_state.streamed_sp8_h2d_installed,
        )
        if live.phase == "prefill" and desired.phase == "decode":
            if self._prefill_state.streamed_sp8_h2d_installed:
                self.core_engine.suspend_prefill_buffer()
            else:
                self.core_engine.reset_decoding_buffer()

    def _transition_phase(self, desired: PhaseKey, *, comm=None, max_num_seq: int | None = None) -> tuple[bool, bool]:
        live = self._phase_runtime.live_phase_key
        if live == desired:
            return False, False
        self._require_server_prefill_moe_mode(desired)
        manager = self.parallel_manager
        if live is not None:
            exit_mode = self._phase_exit_mode(live, desired)
            self._prepare_phase_exit(live, desired)
            if live.phase == "decode" and exit_mode is ExitMode.SUSPEND:
                if self._persistent_phase_enabled():
                    self._destroy_gpu_paged_kv_cache(keep_buffers=True)
                else:
                    self._kv_capacity_engine._release_suspended_decode_kv_pool(
                        rank=self.rank,
                        _destroy_gpu_paged_kv_cache=self._destroy_gpu_paged_kv_cache,
                    )
            manager.phase_exit(live, exit_mode)
            if exit_mode is ExitMode.RETIRE:
                self._retire_kept_phase_instances(live)
                self.deep_free_model_memory()
                self._destroy_gpu_paged_kv_cache()
            if live.phase == "decode":
                self._assert_phase_switch_clean("decode_to_prefill", reused=exit_mode is ExitMode.SUSPEND)
            self._phase_runtime.update_phase_state(live_phase_key=None)
        self._require_resumable_instance(desired)
        resumed = desired.phase == "decode" and manager.holds_instance("decode")
        if desired.phase == "decode":
            self.init_nvshmem()
        elif hasattr(manager, "set_comm"):
            manager.set_comm(self._rank_sync_engine.comm)
        timing = getattr(self, "_p2d", None)
        if timing is not None and resumed:
            timing.last = time.perf_counter()
        self.model, weight_copy_task = manager.phase_enter(desired, PhaseEnterContext(comm=comm, max_num_seq=max_num_seq))
        if timing is not None and resumed:
            timing.mark("activate_decoding")
        self._prefill_engine.bind_runtime(model=self.model)
        self._cross_transport.set_weight_copy_task(weight_copy_task)
        self._phase_runtime.update_phase_state(live_phase_key=desired)
        if manager.holds_instance(desired.phase):
            self._phase_runtime.record_kept_phase_key(desired.phase, desired)
        else:
            self._phase_runtime.drop_kept_phase_key(desired.phase)
        return True, resumed

    def _request_phase_instance_reuse(self) -> bool:
        pm = self.parallel_manager
        if not hasattr(pm, "reuse_phase_instances") or not hasattr(pm, "activate_decoding"):
            return False
        pm.reuse_phase_instances = True
        return True

    def _persistent_phase_enabled(self) -> bool:
        if not getattr(self.args, "persistent_phase_instances", False):
            return False
        if self._traj.trajectory_book is None:
            raise RuntimeError("--persistent-phase-instances requires the unified trajectory pool")
        pm = self.parallel_manager
        if not hasattr(pm, "activate_decoding"):
            raise RuntimeError(f"--persistent-phase-instances is not supported by {type(pm).__name__}")
        pm.persistent_phase_instances = True
        return True

    def _load_decode_model(self, comm=None) -> None:
        desired_key = self._desired_phase_key("decode")
        self._request_phase_instance_reuse()
        padding_bsz = self._max_decode_rank_bsz()
        if self._whole_model_decode_graphs_requested():
            check_decode_width_within_buckets(padding_bsz, self._decode_graph_bucket_sizes())
        phase_changed, resumed = self._transition_phase(desired_key, comm=comm, max_num_seq=padding_bsz)
        if not phase_changed:
            return
        if resumed:
            timing = getattr(self, "_p2d", None)
            if timing is not None:
                timing.last = time.perf_counter()
            self._kv_capacity_engine._remap_reused_kv_pool(rank=self.rank)
            if timing is not None:
                timing.mark("kv_remap")
        else:
            self._step_observability_engine._log_phase_memory_ledger(
                self._decode_phase_context(), "after_configure_decoding",
                decode_model=self.model, phase_mem_switch_index=self._phase_runtime.phase_mem_switch_index,
            )
            self._phase_runtime.update_phase_state(decode_padding_bsz=padding_bsz)
        self._assert_phase_switch_clean("prefill_to_decode", reused=resumed)
        self.set_phase("decode")
        self._install_decode_weight_copy_queue()
        if self.rank == 0:
            logging.info("[DECODE] %s", "Reused decode instance activated" if resumed else "Model loaded for decoding phase")
            if not resumed:
                self._step_observability_engine._log_decode_parameter_residency(
                    self._decode_phase_context(), decode_model=self.model
                )

    def _install_decode_weight_copy_queue(self) -> None:
        task = {}
        if self._cross_transport.weight_copy_task.get("routed_expert"):
            if self._prefill_state.streamed_sp8_h2d_installed:
                raise RuntimeError(
                    f"Rank {self.rank}: streamed decode cannot replace an installed streamed-SP8 prefill pipeline"
                )
            task = self._cross_transport.weight_copy_task
        self.core_engine.set_weight_copy_queue(task)
        if any(task.values()):
            self.core_engine.start_h2d_worker()

    def _max_decode_rank_bsz(self) -> int:
        return self._kv_capacity_engine._max_decode_rank_bsz(
            engine_config=self.engine_config, args=self.args,
            decode_attn_tp_size=self._phase_runtime.server_layout.decode.attention.group_size,
            _whole_model_decode_graphs_requested=self._whole_model_decode_graphs_requested,
        )

    def _whole_model_decode_graphs_requested(self) -> bool:
        if self._spec_settings is not None:
            return False
        return self._graph.whole_model_decode_graphs_requested(
            self.args, self.model_name, requested=whole_model_cuda_graph_requested,
        )

    def _decode_graph_bucket_sizes(self) -> list:
        return self._graph.decode_graph_bucket_sizes(self.args, self._max_decode_rank_bsz())

    def _assert_decode_attention_weights_registered(self) -> None:
        missing = [
            layer_idx
            for layer_idx, layer in enumerate(self.model.model.layers)
            if getattr(layer.self_attn, "persistent", False)
            and hasattr(layer.self_attn, "_fp8_qkv_a_proj")
            and (layer.self_attn._fp8_qkv_a_proj is None or getattr(layer.self_attn, "_fp8_qkv_a_scale", None) is None)
        ]
        if missing:
            raise RuntimeError(
                f"Rank {self.rank}: prefill->decode switch activated a reused decode instance whose fused "
                f"Q-A/KV-A attention weights are unregistered on {len(missing)} layer(s) (first {missing[:5]})"
            )

    def _build_persistent_phase_instances(self) -> None:
        pm = self.parallel_manager
        if pm.decode_instance is not None:
            return
        start = time.perf_counter()
        if hasattr(pm, "set_comm"):
            pm.set_comm(self._rank_sync_engine.comm)
        if hasattr(pm, "share_skeleton_on_device"):
            pm.share_skeleton_on_device()
        prefill_mode = self._server_prefill_moe_mode()
        prefill_key = PhaseKey("prefill", prefill_mode, ())
        self._phase_runtime.update_phase_state(phase_profile_overrides=())
        if hasattr(pm, "set_prefill_moe_mode"):
            pm.set_prefill_moe_mode(prefill_mode)
        self._transition_phase(prefill_key)
        self.set_phase("prefill")
        self._install_prefill_weight_copy_pipeline(False)
        if self.enable_prefix_cache:
            self._prefill_engine._measure_prefill_prefix_kv_budget(
                attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size
            )

        decode_key = self._desired_phase_key("decode")
        decode_width = self._max_decode_rank_bsz()
        if self._whole_model_decode_graphs_requested():
            check_decode_width_within_buckets(decode_width, self._decode_graph_bucket_sizes())
        _, resumed = self._transition_phase(decode_key, comm=self._rank_sync_engine.comm, max_num_seq=decode_width)
        if resumed:
            timing = getattr(self, "_p2d", None)
            if timing is not None:
                timing.last = time.perf_counter()
            self._kv_capacity_engine._remap_reused_kv_pool(rank=self.rank)
            if timing is not None:
                timing.mark("kv_remap")
        self._assert_phase_switch_clean("prefill_to_decode", reused=resumed)
        self.set_phase("decode")
        self._install_decode_weight_copy_queue()
        self._phase_runtime.update_phase_state(decode_padding_bsz=decode_width)
        self._init_gpu_kv_with_actual_size()
        capture = self._spec_settings is None and self._whole_model_decode_graphs_requested()
        compiles = bool(getattr(self.parallel_manager, "decode_prewarm_compiles_kernels", False))
        startup_work = self._capture_startup_decode_graphs if capture else (self._prewarm_startup_decode_jit if compiles else None)
        if self._spec_settings is not None:
            startup_work = self._startup_decode_graph_capture(prefill_key)
        self._probe_startup_transient(seam=_startup_transient.SEAM_PERSISTENT_BUILD, capture=startup_work)
        self._transition_phase(prefill_key)
        self.set_phase("prefill")
        self._install_prefill_weight_copy_pipeline(False)
        if self.enable_prefix_cache:
            self._prefill_engine._measure_prefill_prefix_kv_budget(
                attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size
            )
        logging.info("[PERSISTENT_PHASE] rank=%d instances built at startup in %.1fs graphs_captured=%s", self.rank, time.perf_counter() - start, capture)

    def _startup_decode_graph_capture(self, next_key: PhaseKey) -> Optional[Callable[[], None]]:
        if self._spec_settings is not None:
            live = self._phase_runtime.live_phase_key
            can_suspend = (
                live is not None and live.phase == "decode"
                and self._phase_exit_mode(live, next_key) is ExitMode.SUSPEND
            )
            return functools.partial(self._prewarm_startup_spec_graphs, can_suspend=can_suspend)
        return self._graph.startup_decode_graph_capture(
            whole_model=self._whole_model_decode_graphs_requested(), parallel_manager=self.parallel_manager,
            live=self._phase_runtime.live_phase_key, next_key=next_key, phase_exit_mode=self._phase_exit_mode,
            rank=self.rank, capture=self._capture_startup_decode_graphs, prewarm=self._prewarm_startup_decode_jit,
        )

    def _bind_decode_graph_config_metadata(self, local_decode_indices: List[int]) -> None:
        self._graph.bind_decode_graph_config_metadata(
            local_decode_indices, deps=self._decode_round_deps(), bind_metadata=bind_decode_attention_metadata_for_graph_config,
            bind_round=bind_decode_attention_metadata_for_round, global_seq_ids=_decode_engine.local_indices_to_global_seq_ids_for_round,
            global_batch=self.global_batch, local_to_uuid_map=self._local_to_uuid_map, torch_device=self.torch_device,
            parallel_manager=self.parallel_manager, model_config=self.model_config, phase_state=phase_state,
            attn_wrapper=wrapper_phase, attn_wrapper_base=wrapper_phase,
            gpu_manager=self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine),
        )

    def _prewarm_startup_decode_jit(self) -> None:
        self._graph.prewarm_startup_decode_jit(
            sync_counts=self._rank_sync_engine.sync_decode_moe_rank_counts, decode_ctx=self._decode_phase_context(),
            decode_state=self._decode_state, bind_metadata=self._bind_decode_graph_config_metadata, prewarm=self._prewarm_decode_jit,
        )

    def _capture_startup_decode_graphs(self) -> None:
        self._graph.capture_startup_decode_graphs(
            rank=self.rank, prewarm=self._prewarm_startup_decode_jit,
            requested=self._whole_model_decode_graphs_requested, warmup=self._warmup_cuda_graphs,
        )

    def _prewarm_decode_jit(self) -> None:
        prewarm = getattr(self.parallel_manager, "prewarm_decode_graphs", None)
        if prewarm is None:
            return
        result = self._graph.prewarm_decode_jit(
            prewarm=prewarm, requested=self._whole_model_decode_graphs_requested,
            bucket_sizes=self._decode_graph_bucket_sizes,
            gpu_manager=self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine),
        )

        if result is False and getattr(self.parallel_manager, "decode_prewarm_compiles_kernels", False):
            raise RuntimeError(f"Rank {self.rank}: startup decode JIT prewarm reported incomplete/failure")

    def _prewarm_decode_wave_jit(self) -> None:
        if self._spec_settings is not None and not getattr(self.parallel_manager, "verify_graphs_requested", False):
            return
        self._prewarm_decode_jit()

    def _warmup_cuda_graphs(self) -> None:
        self._graph.warmup_cuda_graphs(
            model_name=self.model_name, args=self.args, torch_device=self.torch_device,
            model_config=self.model_config, model=self.model, core_engine=self.core_engine,
            rank=self.rank, world_size=self.world_size, engine_config=self.engine_config,
            disable_decode_host_kv_staging=self.glm5_disable_decode_host_kv_staging, decode_state=self._decode_state,
            current_phase_state=wrapper_phase.current_phase_state, debug_values=self._debug_state_values,
            decode_graph_bucket_sizes=self._decode_graph_bucket_sizes, max_decode_rank_bsz=self._max_decode_rank_bsz,
            bind_graph_capture_kv_manager=_bind_graph_capture_kv_manager,
            bind_graph_capture_kv_managers=_bind_graph_capture_kv_managers,
            holds_instance=self.parallel_manager.holds_instance,
            warn_span=self._step_observability_engine._warn_decode_graph_span_exceeded,
            decode_ctx=self._decode_phase_context(),
            deployment_context_bound_tokens=self._deployment_context_bound_tokens,
            release_stale_graph_state=self._release_stale_whole_model_graph_state,
            gpu_manager=self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine),
            finalize_pool=self._kv_capacity_engine._finalize_gpu_kv_pool_after_capture,
            local_rank=self.local_rank, gpu_memory_frac=self.gpu_memory_frac,
        )

    def _decode_graph_capture_needed_at_configure(self, has_queueing: bool) -> bool:
        if self._spec_settings is not None:
            return False
        return self._graph.decode_graph_capture_needed_at_configure(
            has_queueing, should_warmup_decode_graphs_before_decode=should_warmup_decode_graphs_before_decode,
            whole_req=self._whole_model_decode_graphs_requested(), args=self.args, model_name=self.model_name,
            decode_state=self._decode_state, rank=self.rank,
            gpu_manager=self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine),
        )

    def _release_stale_whole_model_graph_state(self, *, empty_cuda_cache: bool = False) -> None:
        self._graph.release_stale_whole_model_graph_state(torch_device=self.torch_device, empty_cuda_cache=empty_cuda_cache)

    # ============ Main Persistent Loop & Prefill/Decode Orchestration ============

    def generate_persistent(self):
        """Pool mode entry point: init core, empty batch, persistent generate()."""
        logging.info(f"Rank {self.rank}: Entering persistent generate() mode")
        if not self._worker_lifecycle_engine.core_initialized:
            self.Init(None, self.max_decoding_length, 0)
        self.global_batch = SequenceBatch()
        self._sync_prefill_engine_runtime()
        logging.info(
            f"Rank {self.rank}: unified trajectory pool active "
            f"(capacity={self._traj.trajectory_book.reservation_total_capacity(self.model_context_length)})"
        )
        self.seq_table.reset()
        self.seq_table.bump_row_epoch()
        self.max_input_length = 0
        self.generate()

    def _prefill_wave_compute_tokens(self) -> int:
        """Clause C7: one prefill attention group's compute-token budget per wave."""
        return int(self.args.prefill_wave_micro_batches) * int(
            self._server_prefill_token_cap()
        )

    def _prefill_attention_group(self):
        """A sampled prefill token is shared only within its producing group."""
        size = self.rank_ctx.prefill_group_size
        if size == 1:
            return None
        group = getattr(self.parallel_manager, "prefill_attn_tp_group", None)
        if group is None:
            group = getattr(self.parallel_manager, "attn_tp_group", None)
        return require_phase_group(
            group, size=size, world_size=self.world_size, name="prefill attention",
        )

    def _decode_attention_group(self):
        """Use the decode communicator even when prefill has private attention."""
        size = self.rank_ctx.decode_group_size
        group = getattr(self.parallel_manager, "decode_attn_tp_group", None)
        if group is None and size != self.world_size:
            group = getattr(self.parallel_manager, "attn_tp_group", None)
        return require_phase_group(
            group, size=size, world_size=self.world_size, name="decode attention",
        )

    def _enqueue_kda_prefill_offload(self, sequences) -> Tuple[int, ...]:
        """Enqueue async KDA D2H offload for a finished prefill micro-batch."""
        store = self._traj.kda_record_store
        if store is None or not sequences:
            return ()
        items = [
            (int(seq.global_idx), int(seq.prompt_length))
            for seq in sequences
            if seq is not None
        ]
        return kda_lifecycle.enqueue_prefill_offload_states(store, items)

    def _drain_kda_prefill_offloads(self) -> None:
        """Wait on any in-flight async KDA offloads during error unwind."""
        kda_lifecycle.drain_prefill_offload_states(self._traj.kda_record_store)

    def _sync_prefill_handoff(self, decode_indices, written_kda_records, write_error=None) -> None:
        """Join disjoint prefill writes before any replica publishes or decodes."""
        ctx = self.rank_ctx
        store = self._traj.kda_record_store
        if not ctx.cross_group_prefill and (
            not decode_indices or store is None or ctx.decode_group_size == 1
        ):
            if write_error is not None:
                raise write_error
            return
        sequences = {
            seq.global_idx: seq
            for index in decode_indices
            for seq in (self.global_batch.get_sequence(self._local_to_uuid_map[index]),)
        }
        status = None if write_error is None else (self.rank, repr(write_error))

        def check_writers(statuses):
            failures = [failure for failure in statuses if failure is not None]
            if failures:
                if store is not None:
                    store.abort_prefill_wave(tuple(sequences))
                raise RuntimeError(f"KDA prefill writes failed: {failures}") from write_error

        if not ctx.cross_group_prefill:
            statuses = [None] * ctx.decode_group_size
            dist.all_gather_object(statuses, status, group=self._decode_attention_group())
            check_writers(statuses)
            return
        leaders = {sid: ctx.prefill_leader(seq) for sid, seq in sequences.items()}
        book = self._traj.trajectory_book
        outputs = {}
        for sid, seq in sequences.items():
            if leaders[sid] != self.rank:
                continue
            slot = self._traj.slot_for(seq.uuid)
            meta = book.metadata(slot)
            outputs[sid] = (
                int(book.last_generated_token(slot).item()),
                seq.prompt_length, seq.decoded_length, seq.current_context_length,
                seq.eos_reached, seq._rep_detected, seq._rep_last_token, seq._rep_count,
                meta.token_length, meta.decoded_length,
            )
        written = {
            sid: store.record_for(sid).token_count for sid in written_kda_records
        }
        size = ctx.decode_group_size
        base = self.rank - self.rank % size
        gathered = [None] * size
        dist.all_gather_object(
            gathered, (outputs, written, status), group=self._decode_attention_group()
        )
        check_writers(item[2] for item in gathered)
        for rank, (tokens, records, _) in enumerate(gathered, start=base):
            expected = {sid for sid, leader in leaders.items() if leader == rank}
            if tokens.keys() != expected:
                raise RuntimeError(f"rank {rank} reported unexpected prefill outputs")
            if store is not None:
                writer = rank - rank % ctx.prefill_group_size
                expected = {sid for sid, leader in leaders.items() if leader == writer}
                if records.keys() != expected or any(
                    count != sequences[sid].prompt_length for sid, count in records.items()
                ):
                    raise RuntimeError(f"rank {rank} reported inconsistent KDA writes")
            elif records:
                raise RuntimeError("KDA writes reported without a KDA record store")

        for sid, seq in sequences.items():
            tokens, records, _ = gathered[leaders[sid] - base]
            (token, prompt, decoded, length, eos, repeated, last, count,
             tail, generated) = tokens[sid]
            if prompt != seq.prompt_length or length != seq.original_prompt_length + decoded:
                raise RuntimeError(f"sequence {sid} has inconsistent prefill lengths")
            seq.mirror_decode_state(decoded, length, seq.gpu_pages_allocated)
            seq.eos_reached = eos
            seq._rep_detected = repeated
            seq._rep_last_token = last
            seq._rep_count = count
            slot = self._traj.slot_for(seq.uuid)
            self._traj.synchronize_metadata(
                slot, prompt_length=prompt, token_length=tail, decoded_length=generated,
            )
            if int(book.last_generated_token(slot).item()) != token:
                raise RuntimeError(f"sequence {sid} has a divergent shared first token")
            if store is not None:
                store.mark_external_written(sid, records[sid])

    def _run_prefill_padding_passes(self, padding_passes: int, streamed) -> None:
        """Join remaining EP forwards or weight-transport passes with no local rows."""
        resident_padding = (
            hasattr(self.parallel_manager, "prefill_uses_resident_ep")
            and self.parallel_manager.prefill_uses_resident_ep()
        )
        replica_padding = (
            streamed is None and not resident_padding
            and self._cross_transport.replica_plan_installed
        )
        logging.info(
            f"Rank {self.rank}: joining {padding_passes} "
            + ("streamed EP prefill passes with no local rows"
               if streamed is not None else
               "resident-EP prefill passes with no local rows"
               if resident_padding else
               "replica produce-only prefill passes with no local rows"
               if replica_padding else
               "streamed-SP8 prefill weight schedules with no local rows")
        )
        prefill_group = self._phase_runtime.server_layout.prefill.attention.group_size
        with self._weight_passes.scope("prefill"):
            for transport_pass in range(padding_passes):
                self.feed_watchdog()
                self._weight_passes.begin(
                    carry=transport_pass + 1 < padding_passes,
                    produce_only=replica_padding,
                )
                if not replica_padding:
                    with torch.inference_mode():
                        if streamed is not None:
                            streamed.forward(0)
                        elif resident_padding:
                            self._rank_sync_engine.sync_prefill_moe_rank_counts(
                                rank=self.rank, world_size=self.world_size, torch_device=self.torch_device,
                                parallel_manager=self.parallel_manager, local_token_count=0,
                                reason="resident_padding_pass",
                                decode_attn_tp_size=prefill_group,
                            )
                            self.parallel_manager.run_resident_ep_collective_only_prefill()
                        else:
                            self.parallel_manager.run_streamed_sp8_transport_only_prefill(1)
                self._weight_passes.end()

    def _run_prefill_wave_prepare(self) -> List[str]:
        decode_ctx = self._decode_phase_context()
        prefill_group = self._phase_runtime.server_layout.prefill.attention.group_size
        prefill_ctx = PrefillPhaseContext(
            facts=decode_ctx.facts,
            sched=decode_ctx.sched,
            prefix=self._prefix,
            wave_compute_tokens=self._prefill_wave_compute_tokens(),
            prefill_attn_group_size=prefill_group,
        )
        return self._prefill_engine._prepare_prefill_batch(
            assign_decode_dp_groups=self._assign_decode_dp_groups,
            decode_ctx=decode_ctx, prefill_ctx=prefill_ctx,
            attn_group_size=prefill_group,
            free_rank_placement=self._free_queueing_rank_placement(),
        )

    def _run_prefill_wave_reserve(self, prefill_uuids: List[str]) -> bool:
        decode_ctx = self._decode_phase_context()
        prefill_group = self._phase_runtime.server_layout.prefill.attention.group_size
        prefill_ctx = PrefillPhaseContext(
            facts=decode_ctx.facts,
            sched=decode_ctx.sched,
            prefix=self._prefix,
            wave_compute_tokens=self._prefill_wave_compute_tokens(),
            prefill_attn_group_size=prefill_group,
        )
        self._prefill_state.clear_pool_wave()
        try:
            outcome = _prefill_selection_mod.PrefillPolicy.reserve_host_kv(
                prefill_ctx, prefill_uuids, prefill_state=self._prefill_state, kv_state=self._kv_state,
                prefix_reuse=self._prefix, traj_store=self._traj, kv_engine=self._kv_capacity_engine,
                decode_ctx=decode_ctx, rank_ctx=self.rank_ctx, core_engine=self.core_engine,
                parallel_manager=self.parallel_manager, model_context_length=self.model_context_length,
                debug_values=self._debug_state_values,
                huggingface_ckpt_name=self.huggingface_ckpt_name,
                pool_enabled=self._prefill_engine._prefill_prefix_pool_enabled,
                plan_prefill_pool_wave=self._prefill_engine._plan_prefill_pool_wave,
                token_cap=self._server_prefill_token_cap(), attn_group_size=prefill_group,
                replace_prefix_lookup_hits=self._prefill_engine._replace_prefix_lookup_hits,
                settle_trajectory_restore_plan=self._prefill_engine._settle_trajectory_restore_plan,
                pool_segment_pages_provider=self._prefill_engine._prefill_pool_segment_host_pages,
                allocate_pool_host_pages=self._prefill_engine._allocate_prefill_pool_host_pages,
                prefill_group_pool_budgets=self._prefill_group_pool_budgets,
            )
        except Exception:
            self._prefill_state.clear_pool_wave()
            raise
        if outcome.clear_pool_wave:
            self._prefill_state.clear_pool_wave()
        self._prefill_state.update_admission_state(reservation_outcome=outcome.reservation_outcome)
        return outcome.committed

    def _run_prefill_wave_config(self, prefill_uuids: List[str]) -> None:
        decode_ctx = self._decode_phase_context()
        prefill_group = self._phase_runtime.server_layout.prefill.attention.group_size
        query_book = ensure_query_book(self)
        self._prefill_engine.bind_runtime(query_book=query_book)
        self._prefill_engine._config_prefill_for_batch(
            prefill_uuids, token_cap=self._server_prefill_token_cap(),
            assign_decode_dp_groups=self._assign_decode_dp_groups,
            decode_ctx=decode_ctx,
            desired_phase_key=self._desired_phase_key,
            install_prefill_weight_copy_pipeline=self._install_prefill_weight_copy_pipeline,
            persistent_phase_enabled=self._persistent_phase_enabled,
            request_phase_instance_reuse=self._request_phase_instance_reuse,
            transition_phase=self._transition_phase,
            set_phase=self.set_phase, attn_group_size=prefill_group,
            owns_prefill_sequence=self.rank_ctx.owns_prefill_sequence,
        )

    def _prefill_pass_alignment(self, local_prefill_indices: List[int]) -> Tuple[int, int]:
        streamed = getattr(self, "_streamed_prefill_sync", None)
        if streamed is not None:
            local_passes = self._prefill_engine._prefill_model_pass_count(
                local_prefill_indices, token_cap=self._server_prefill_token_cap(),
                attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size,
            )
            return local_passes, streamed.maximum(local_passes)
        method = getattr(self.parallel_manager, "streamed_sp8_requires_global_pass_alignment", None)
        resident = hasattr(self.parallel_manager, "prefill_uses_resident_ep") and self.parallel_manager.prefill_uses_resident_ep()
        if not resident and not self._cross_transport.replica_plan_installed and (method is None or not method()):
            return 0, 0
        local_passes = self._prefill_engine._prefill_model_pass_count(
            local_prefill_indices, token_cap=self._server_prefill_token_cap(),
            attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size,
        )
        global_passes = torch.tensor([local_passes], dtype=torch.int64, device=self.torch_device)
        dist.all_reduce(global_passes, op=dist.ReduceOp.MAX)
        global_passes_int = int(global_passes.item())
        if global_passes_int < local_passes:
            raise RuntimeError(f"Rank {self.rank}: global streamed-SP8 prefill pass count {global_passes_int} < local {local_passes}")
        return local_passes, global_passes_int

    def _select_decode_wave_entry_batch(self) -> List[str]:
        decode_batch = _decode_entry_mod.DecodeEntry().select(
            self._decode_phase_context(), self._phase_runtime.decode_padding_bsz or 0, kv_engine=self._kv_capacity_engine
        )
        adapter = self._graph.cuda_graph_adapter
        if decode_batch and adapter is not None:
            adapter.validate_decode_batch_admission(decode_batch, self.global_batch)
        if self.rank == 0:
            logging.info(f"[DECODE] Prepared batch: {len(decode_batch)} sequences")
        return decode_batch

    def _exit_decode_phase_context(self) -> None:
        """Keep the watchdog armed through shutdown quiescence."""
        try:
            self.disable_decode_watchdog()
        finally:
            self._phase_runtime.exit_decode_phase()

    def _finish_decode_wave_model_interval(self, **wait_hooks) -> None:
        if self._persistent_phase_enabled() or self.parallel_manager.holds_instance("decode"):
            return
        from batchgen.worker.bounded_collective import (
            BoundedCollectiveShutdown,
            make_wait_probe,
        )
        probe = make_wait_probe("decode interval cleanup", **wait_hooks)
        if probe is not None and probe():
            raise BoundedCollectiveShutdown("cohort shutdown before decode interval cleanup")
        unregister_fp8_weights(model=self.model, loaded_model_config=self.loaded_model_config, model_config=self.model_config)
        self.deep_free_model_memory(**wait_hooks)

    def generate(self):
        """Main Loop: Config Prefill -> Prefill -> Config Decode -> Decode."""
        generation_start_time = time.perf_counter()
        prefill_time = decoding_time = config_prefill_time = config_decode_time = 0.0

        self._decode_state.update_counters(
            timing_logged=False, cumulative_decode_iterations=0, cumulative_decode_boundaries=0,
            cumulative_boundary_ms=0.0, cumulative_forward_ms=0.0,
        )
        self._decode_state.update_batch_sizing(group_uuids={seq.uuid for seq in self.global_batch}, group_idx=0)

        if not dist.is_initialized():
            raise RuntimeError(f"Rank {self.rank}: torch.distributed not initialized")
        if not self._rank_sync_engine.check_and_reinit_pynccl(
            rank=self.rank, world_size=self.world_size, local_rank=self.local_rank, torch_device=self.torch_device
        ):
            raise RuntimeError(f"Rank {self.rank}: Failed to ensure healthy PyNccl communicator")
        self._rank_sync_engine.ensure_pynccl_communicator(
            rank=self.rank, world_size=self.world_size, local_rank=self.local_rank, torch_device=self.torch_device
        )

        iteration = 0
        if self._persistent_phase_enabled():
            self._build_persistent_phase_instances()

        while True:
            if self._rank_sync_engine.cohort_shutdown_observed:
                break

            if self._admission_queue is not None and self._poll_admissions() and self.rank == 0:
                logging.info(f"[POOL] Admitted new sequences, total in batch: {len(self.global_batch)}")
                self._decode_state.update_counters(timing_logged=False)

            if self.global_batch.all_completed():
                self._step_observability_engine._pause_phase_switch_clock()
                if not self._decode_state.timing_logged and self.rank == 0:
                    gen_time = time.perf_counter() - generation_start_time
                    num_seq, total_prompt, total_decoded = _group_token_totals(self.global_batch, self._decode_state.group_uuids)
                    pf_tp = total_prompt / prefill_time if prefill_time > 0 else 0
                    dc_tp = total_decoded / decoding_time if decoding_time > 0 else 0
                    ov_tp = (total_prompt + total_decoded) / gen_time if gen_time > 0 else 0
                    capture = self._decode_state.decode_profile_capture
                    profiled_line = (
                        "\n  Profiled: yes (decode timings of this worker generation are not admissible)"
                        if capture is not None and capture.profiled else ""
                    )
                    rows_summary = _group_decode_rows_summary(
                        self.global_batch, self._decode_state.group_uuids, self.world_size,
                        self._phase_runtime.server_layout.decode.attention.group_size,
                    )
                    logging.info(
                        f"Pool batch group completed:\n  Sequences: {num_seq}\n"
                        f"  Prefill: {prefill_time:.1f}s ({pf_tp:,.0f} tok/s)\n"
                        f"  Decode: {decoding_time:.1f}s ({dc_tp:,.0f} tok/s)\n"
                        f"  Total: {gen_time:.1f}s ({ov_tp:,.0f} tok/s)\n"
                        f"  Prompt tokens: {total_prompt:,}, Decoded tokens: {total_decoded:,}"
                        f"{profiled_line}{rows_summary}"
                    )
                    self._decode_state.update_counters(timing_logged=True)
                if self._worker_lifecycle_engine.shutdown_requested:
                    break
                msg_to_take = None
                if self.rank == 0:
                    try:
                        msg = self._admission_queue.get(timeout=1.0)
                        if msg is None:
                            self._worker_lifecycle_engine.set_shutdown_requested(True)
                            dist.broadcast(torch.tensor([0, 1], dtype=torch.int32, device=self.torch_device), src=0)
                        elif isinstance(msg, dict) and msg.get("type") in self._QUEUE_MESSAGE_TYPES:
                            dist.broadcast(torch.tensor([1, 0], dtype=torch.int32, device=self.torch_device), src=0)
                            dist.broadcast_object_list([msg], src=0)
                            msg_to_take = msg
                        elif isinstance(msg, dict) and "prompts" in msg:
                            raise LegacyInferenceDeprecated()
                        else:
                            raise RuntimeError(f"Rank {self.rank}: unexpected admission-queue message: {msg!r}")
                    except queue_mod.Empty:
                        dist.broadcast(torch.tensor([0, 0], dtype=torch.int32, device=self.torch_device), src=0)
                        continue
                else:
                    status = torch.tensor([0, 0], dtype=torch.int32, device=self.torch_device)
                    dist.broadcast(status, src=0)
                    if status[0].item() == 1:
                        container = [None]
                        dist.broadcast_object_list(container, src=0)
                        msg_to_take = container[0]
                    elif status[1].item() == 1:
                        self._worker_lifecycle_engine.set_shutdown_requested(True)
                if msg_to_take is not None:
                    if msg_to_take.get("type") == "admit":
                        self._decode_state.update_batch_sizing(group_uuids=set())
                    if self._take_queue_message(msg_to_take):
                        prefill_time = decoding_time = 0.0
                        generation_start_time = time.perf_counter()
                        self._decode_state.update_counters(timing_logged=False)
                        if not self._worker_lifecycle_engine.shutdown_requested:
                            self._poll_admissions()
                    # Drop the idle-loop broadcast references before decode.
                    msg_to_take = msg = container = None
                if self.global_batch.all_completed() and self._worker_lifecycle_engine.shutdown_requested:
                    break
                if self.global_batch.all_completed():
                    continue

            iteration += 1
            self._step_observability_engine._resume_phase_switch_clock()
            if self.rank == 0:
                logging.info(f"--- Iteration {iteration} ---")
            if torch.cuda.is_available():
                free_mem, _ = torch.cuda.mem_get_info(self.local_rank)
                logging.info(
                    f"[HBM] Rank {self.rank} iter {iteration} START: free={free_mem / 1e9:.2f}GB "
                    f"alloc={torch.cuda.memory_allocated(self.local_rank) / 1e9:.2f}GB "
                    f"rsv={torch.cuda.memory_reserved(self.local_rank) / 1e9:.2f}GB"
                )

            # 1. PREFILL PHASE
            if self.global_batch.has_queueing() or (self.enable_host_kv_eviction and self.global_batch.has_evicted()):
                dist.barrier()
                active_statuses = (SequenceStatus.PREFILLED, SequenceStatus.ON_HOLD, SequenceStatus.IN_DECODE)
                all_active_uuids = [
                    seq.uuid for seq in self.global_batch
                    if seq.status in active_statuses or (self.enable_host_kv_eviction and seq.status == SequenceStatus.EVICTED)
                ]
                if all_active_uuids:
                    self._sync_sequence_metadata(all_active_uuids)
                if self.enable_decode_preemption:
                    rebalance_start = time.perf_counter()
                    self._rebalance_host_kv()
                    if self.rank == 0:
                        logging.info(f"[PREFILL] Host KV rebalancing: {(time.perf_counter() - rebalance_start) * 1000:.1f}ms")

                prefill_uuids = self._run_prefill_wave_prepare()
                self._adopt_debug_state("prefill")
                wave_debug = self._debug_state_values or {}
                self._prefill_state.record_wave(wave_uuids=list(prefill_uuids), wave_debug=wave_debug)
                self._phase_runtime.update_phase_state(phase_prefill_debug=wave_debug)

                pool_wave_start = time.perf_counter() if prefill_uuids and self._prefill_engine._prefill_prefix_pool_enabled() else None
                reassigned_wave = False
                if prefill_uuids and self._free_queueing_rank_placement():
                    self._place_free_prefill_wave(prefill_uuids)
                    reassigned_wave = True
                elif (
                    pool_wave_start is not None
                    and self.rank_ctx.num_nodes == 1
                    and not _prefill_sequence_limits(self.parallel_manager)
                    and self.rank_ctx.decode_group_size == 1
                ):
                    wave_seqs = [self.global_batch.get_sequence(u) for u in prefill_uuids]
                    queueing = [seq.status == SequenceStatus.QUEUEING for seq in wave_seqs]
                    if any(queueing) if self._prefill_engine._prefix_rank_packing_mode(wave_seqs) else all(queueing):
                        self._assign_admitted_sequences_to_ranks(prefill_uuids, current_wave=True)
                        reassigned_wave = True

                if prefill_uuids and not self._run_prefill_wave_reserve(prefill_uuids):
                    if reassigned_wave:
                        unbound = [u for u in prefill_uuids if u not in self._uuid_to_local_map]
                        if unbound:
                            _intake_mod.IntakePolicy.bind_local_query_book_for_admitted(
                                unbound,
                                pool=self.global_batch,
                                rank_ctx=self.rank_ctx,
                                query_book=self.query_book,
                                seq_table=self.seq_table,
                            )
                    prefill_uuids = []

                self._prefill_state.progress_guard.observe(
                    admitted=len(prefill_uuids), live=self._prefill_state.admission_live,
                    state=_prefill_selection_mod.PrefillPolicy.guard_state(
                        self._prefill_state.admission_state, self._prefill_state.reservation_outcome
                    ),
                    describe=_describe_prefill_admission_blockers,
                    describe_args=(
                        self._prefill_state.admission_selection, self._prefill_state.admission_totals,
                    ),
                )

                if prefill_uuids:
                    if self.rank == 0:
                        logging.info(f"[PREFILL] Starting for {len(prefill_uuids)} sequences")
                    for uuid in prefill_uuids:
                        seq = self.global_batch.get_sequence(uuid)
                        seq.log_event(SeqEvent.PREFILL_START, self.rank, f"evicted_reentry={seq.evicted_token_ids is not None}")
                    update_batch_status(self.global_batch, self.rank, prefill_uuids, SequenceStatus.IN_PREFILL, StatusEdge.PREFILL)

                    config_start = time.perf_counter()
                    self._run_prefill_wave_config(prefill_uuids)
                    self._streamed_prefill_sync = StreamedPrefillSync.from_layout(
                        self._phase_runtime.server_layout,
                        self.parallel_manager,
                        device=self.torch_device,
                        world_size=self.world_size,
                        replica=self._cross_transport.replica_plan_installed,
                    )
                    config_prefill_time += time.perf_counter() - config_start

                    index_req = IndexLookupRequest(
                        rank=self.rank, local_to_uuid=self._local_to_uuid_map,
                        uuid_to_local=self._uuid_to_local_map, global_batch=self.global_batch,
                    )
                    decode_group_indices = IndexManager.get_local_indices_for_uuids(index_req, prefill_uuids)
                    local_prefill_indices = decode_group_indices
                    if self.rank_ctx.cross_group_prefill:
                        local_prefill_indices = [
                            index for index in decode_group_indices
                            if self.rank_ctx.owns_prefill_sequence(
                                self.global_batch.get_sequence(self._local_to_uuid_map[index])
                            )
                        ]
                    local_passes, global_passes = self._prefill_pass_alignment(local_prefill_indices)
                    self._prefill_state.set_global_passes(global_passes)
                    streamed = self._streamed_prefill_sync
                    extra_transport_passes = 0
                    if streamed is not None and streamed.world_transport:
                        extra_transport_passes = (
                            streamed.maximum(global_passes, world=True) - global_passes
                        )

                    self._step_observability_engine._log_phase_switch(
                        "prefill", rank=self.rank, persistent_phase=self._persistent_phase_enabled()
                    )
                    decode_ctx = self._decode_phase_context()
                    prefill_profile_active = self._step_observability_engine._nsys_prefill_profile_begin(
                        decode_ctx, local_bsz=len(local_prefill_indices), global_bsz=len(prefill_uuids),
                        profile_enabled=_debug_flag_enabled((self._debug_state_values or {}).get("glm5_prefill_nsys_profile")),
                    )

                    written_kda_records: Tuple[int, ...] = ()
                    write_error = None
                    post = _PhaseSpans(
                        "kv_offload_wait", "verify", "prefix_commit",
                        "kda_offload", "padding", "handoff_sync", "kda_retain", "profile_end",
                    )
                    if local_prefill_indices:
                        memprof = os.environ.get("BATCHGEN_MEM_PROFILE", "0") == "1"
                        memprof_base = 0
                        if memprof:
                            memprof_base = torch.cuda.memory_allocated()
                            torch.cuda.memory._record_memory_history(
                                context="alloc", stacks=os.environ.get("BATCHGEN_MEM_PROFILE_STACKS", "python"),
                                max_entries=int(os.environ.get("BATCHGEN_MEM_PROFILE_ENTRIES", "3000000")),
                            )
                            torch.cuda.reset_peak_memory_stats()
                        prefill_start = time.perf_counter()
                        _prefill_failed = False
                        try:
                            with torch.inference_mode():
                                self._traj.restore_frontiers(
                                    local_prefill_indices, global_batch=self.global_batch, seq_table=self.seq_table,
                                    prefix_reuse=self._prefix, rank_ctx=self.rank_ctx, kv_state=self._kv_state,
                                    core_engine=self.core_engine, parallel_manager=self.parallel_manager,
                                )
                                if self.enable_prepack:
                                    self.prefill_prepacked(local_prefill_indices)
                                else:
                                    self.prefill(local_prefill_indices)
                        except BaseException:
                            _prefill_failed = True
                            raise
                        finally:
                            if _prefill_failed:
                                self._drain_kda_prefill_offloads()
                            _close_active_prefix_materializations(
                                prefix_reuse=self._prefix, obs=self._step_observability_engine,
                                decode_ctx=decode_ctx, torch_device=self.torch_device, rank=self.rank,
                            )
                            if memprof:
                                memprof_path = os.path.join(
                                    os.environ.get("BATCHGEN_MEM_PROFILE_DIR", "/tmp"),
                                    f"memprof_rank{self.rank}_{int(time.time())}.pickle",
                                )
                                logging.info(
                                    f"[MEMPROF] Rank {self.rank}: peak_alloc={torch.cuda.max_memory_allocated() / 2**30:.3f}GiB "
                                    f"baseline_alloc={memprof_base / 2**30:.3f}GiB"
                                )
                                try:
                                    torch.cuda.memory._dump_snapshot(memprof_path)
                                except Exception as exc:
                                    logging.error(f"[MEMPROF] Rank {self.rank}: dump failed: {exc}")
                                torch.cuda.memory._record_memory_history(enabled=None)
                        post.start = post.last = time.perf_counter()
                        prefill_time += post.start - prefill_start
                    else:
                        post.start = post.last = time.perf_counter()

                    padding_passes = global_passes - local_passes
                    if padding_passes or extra_transport_passes:
                        transport_start = time.perf_counter()
                        if padding_passes:
                            self._run_prefill_padding_passes(padding_passes, streamed)
                        if extra_transport_passes:
                            self._run_prefill_padding_passes(extra_transport_passes, None)
                        prefill_time += time.perf_counter() - transport_start
                    post.mark("padding")

                    if local_prefill_indices:
                        num_retired = wrapper_phase.retire_pending_prefill_offloads(device=self.torch_device, reason="end of prefill")
                        post.mark("kv_offload_wait")
                        self._prefill_engine._require_model_binder()._verify_prefill_pool_offload_bytes()
                        post.mark("verify")
                        if not self.rank_ctx.cross_group_prefill:
                            self._prefill_engine._finish_prefill_pool_wave()
                            self._prefix.commit_for_prefill(
                                local_prefill_indices, enable_prefix_cache=self.enable_prefix_cache,
                                global_batch=self.global_batch, traj_store=self._traj, rank_ctx=self.rank_ctx,
                                seq_table=self.seq_table, kv_state=self._kv_state, core_engine=self.core_engine,
                                parallel_manager=self.parallel_manager, debug_values=self._debug_state_values,
                                obs=self._step_observability_engine, decode_ctx=decode_ctx,
                            )
                            post.mark("prefix_commit")
                        try:
                            written_kda_records = kda_lifecycle.offload_wave_prefill_states(
                                self._traj, self.seq_table, self.global_batch, local_prefill_indices,
                                rank_ctx=self.rank_ctx, kv_state=self._kv_state, prefix_reuse=self._prefix,
                                core_engine=self.core_engine, model_context_length=self.model_context_length,
                                parallel_manager=self.parallel_manager,
                            )
                        except Exception as exc:
                            write_error = exc
                        post.mark("kda_offload")
                        if num_retired:
                            logging.info(
                                f"[PREFILL_SYNC] Rank {self.rank}: waited on {num_retired} "
                                f"async KV offload tasks in {post.seconds['kv_offload_wait']:.2f}s"
                            )

                    self._sync_prefill_handoff(decode_group_indices, written_kda_records, write_error)
                    post.mark("handoff_sync")
                    if self.rank_ctx.cross_group_prefill:
                        self._traj.retain_written_kda_records()
                        post.mark("kda_retain")
                        if self.enable_prefix_cache:
                            if self._traj.commit_requested(self._debug_state_values):
                                dist.barrier(group=self._decode_attention_group())
                                self._traj.release_attachments(
                                    [self.global_batch.get_sequence(uuid).global_idx for uuid in prefill_uuids],
                                    rank=self.rank,
                                )
                            self._prefill_engine._finish_prefill_pool_wave()
                            self._prefix.commit_for_prefill(
                                decode_group_indices, enable_prefix_cache=self.enable_prefix_cache,
                                global_batch=self.global_batch, traj_store=self._traj, rank_ctx=self.rank_ctx,
                                seq_table=self.seq_table, kv_state=self._kv_state, core_engine=self.core_engine,
                                parallel_manager=self.parallel_manager, debug_values=self._debug_state_values,
                                obs=self._step_observability_engine, decode_ctx=decode_ctx,
                            )
                            post.mark("prefix_commit")

                    self._step_observability_engine._nsys_prefill_profile_end(decode_ctx, prefill_profile_active)
                    post.mark("profile_end")
                    self._step_observability_engine._mark_phase_end("prefill")
                    unregister_fp8_weights(model=self.model, loaded_model_config=self.loaded_model_config, model_config=self.model_config)
                    for uuid in prefill_uuids:
                        seq = self.global_batch.get_sequence(uuid)
                        seq.log_event(SeqEvent.PREFILL_DONE, self.rank, f"decoded_len={seq.decoded_length}")
                    update_batch_status(self.global_batch, self.rank, prefill_uuids, SequenceStatus.PREFILLED, StatusEdge.PREFILL)
                    pool_rank_ready_s = time.perf_counter() - pool_wave_start if pool_wave_start is not None else None
                    dist.barrier()
                    if written_kda_records:
                        kda_lifecycle.free_prefill_states(
                            self._traj.kda_record_store,
                            self._traj.free_prefill_kda_sequences,
                            written_kda_records,
                            rank=self.rank,
                        )
                    self._traj.finalize_frontiers(rank_ctx=self.rank_ctx)
                    if not self.rank_ctx.cross_group_prefill:
                        retain_start = time.perf_counter()
                        self._traj.retain_written_kda_records()
                        post.seconds["kda_retain"] = time.perf_counter() - retain_start
                    kda_store = self._traj.kda_record_store
                    post.report(
                        "PREFILL_POST",
                        self.rank,
                        sum(
                            kda_store.record_for(sid).written_bytes
                            for sid in written_kda_records
                        ) if kda_store is not None else 0,
                        None,
                        retain_after_end=0.0 if self.rank_ctx.cross_group_prefill else post.seconds["kda_retain"],
                    )
                    if pool_wave_start is not None:
                        logging.info(
                            "[METRICS] %s",
                            json.dumps(
                                {
                                    "component": "prefix_pool", "phase": "wave", "rank": self.rank,
                                    "sequences": len(prefill_uuids), "rank_ready_s": pool_rank_ready_s,
                                    "wave_s": time.perf_counter() - pool_wave_start,
                                },
                                separators=(",", ":"),
                            ),
                        )
                    finish_prefill_completed_sequences(
                        prefill_uuids, self.global_batch, sync_metadata=self._sync_sequence_metadata,
                        completion_outlet=self._completion_outlet,
                        replica_installed=self._cross_transport.replica_plan_installed,
                    )

                if self._admission_queue is not None:
                    self._poll_admissions()
                if prefill_uuids and self.global_batch.has_queueing():
                    if self.rank == 0:
                        logging.info(
                            f"[PREFILL] Back-to-back prefill: "
                            f"{self.global_batch.count_by_status(SequenceStatus.QUEUEING)} sequences queueing"
                        )
                    continue

            # 2. DECODE PHASE
            while self.global_batch.has_prefilled() or self.global_batch.has_in_decode() or self.global_batch.has_on_hold():
                p2d = _PhaseSpans(
                    "activate_decoding", "kv_remap", "kda_restore",
                    "host_kv_load", "config_decode",
                )
                self._p2d = p2d
                try:
                    prepare_decode_wave_model_and_kv(
                        rank=self.rank, local_rank=self.local_rank, comm=self._rank_sync_engine.comm,
                        max_decode_rank_bsz=self._max_decode_rank_bsz, load_decode_model=self._load_decode_model,
                        init_gpu_kv_with_actual_size=self._init_gpu_kv_with_actual_size,
                    )
                finally:
                    self._p2d = None
                self._phase_runtime.enter_decode_phase(self._build_decode_phase_context(), rank=self.rank)
                try:
                    decode_ctx = self._decode_phase_context()
                    outlet = self._completion_outlet(decode_ctx)
                    index_req = IndexLookupRequest(
                        rank=self.rank, local_to_uuid=self._local_to_uuid_map,
                        uuid_to_local=self._uuid_to_local_map, global_batch=self.global_batch,
                    )
                    sync_ctx = SyncContext(
                        rank=self.rank, uuid_to_local=self._uuid_to_local_map,
                        global_batch=self.global_batch, torch_device=self.torch_device,
                    )
                    decode_uuids = select_and_sync_decode_wave_batch(
                        sequences_with_gpu_kv=self._kv_state.sequences_with_gpu_kv,
                        prepare_decode_batch=self._select_decode_wave_entry_batch,
                        sync_ctx=sync_ctx, rank_sync=self._rank_sync_engine, index_req=index_req,
                        kv_engine=self._kv_capacity_engine, decode_ctx=decode_ctx,
                        sync_sequence_metadata=self._sync_sequence_metadata,
                        gather_completed_tokens=outlet.gather_completed_tokens,
                        report_completion=outlet.report_completion,
                    )
                    if not decode_uuids:
                        break

                    deps = self._decode_round_deps()
                    wave_cfg = configure_decode_wave_local_rows_and_graphs(
                        deps=deps, decode_uuids=decode_uuids, index_req=index_req,
                        args=self.args, model_context_length=self.model_context_length,
                        sync_sequence_metadata=self._sync_sequence_metadata,
                        assign_decode_dp_groups=self._assign_decode_dp_groups,
                        adopt_debug_state=self._adopt_debug_state, debug_values=self._debug_values,
                        bind_decode_attention_metadata_for_graph_config=self._bind_decode_graph_config_metadata,
                        prewarm_decode_jit=self._prewarm_decode_wave_jit,
                        decode_graph_capture_needed_at_configure=self._decode_graph_capture_needed_at_configure,
                        warmup_cuda_graphs=self._warmup_cuda_graphs,
                    )
                    local_decode_indices = wave_cfg.local_decode_indices
                    config_decode_time += wave_cfg.config_elapsed_s
                    p2d.seconds["kda_restore"] = wave_cfg.kda_restore_s
                    p2d.seconds["host_kv_load"] = wave_cfg.host_kv_load_s
                    p2d.seconds["config_decode"] = max(
                        0.0, wave_cfg.config_elapsed_s - wave_cfg.host_kv_load_s
                    )
                    kda_bytes = wave_cfg.kda_bytes
                    host_kv_bytes = wave_cfg.host_kv_bytes
                    del wave_cfg

                    decode_start = time.perf_counter()
                    with torch.inference_mode(), self._weight_passes.scope("decode"):
                        new_tokens = (
                            rebuild_input_tokens(self._decode_round_deps(), local_decode_indices)
                            if local_decode_indices
                            else torch.empty((0, 1), dtype=torch.int64, device=self.torch_device)
                        )
                        self._step_observability_engine._log_phase_switch(
                            "decode", rank=self.rank, persistent_phase=self._persistent_phase_enabled()
                        )
                        p2d.last = time.perf_counter()
                        p2d.report("P2D_DETAIL", self.rank, kda_bytes, host_kv_bytes)
                        self.decoding_continuous(new_tokens, decode_uuids, local_decode_indices)
                    self._step_observability_engine._mark_phase_end("decode")
                    decoding_time += time.perf_counter() - decode_start

                    if self._rank_sync_engine.cohort_shutdown_observed:
                        break

                    from batchgen.worker.bounded_collective import (
                        BoundedCollectiveShutdown,
                    )
                    self.enable_decode_watchdog()
                    self.feed_decode_watchdog()
                    try:
                        wave_exit = finalize_decode_wave_interval(
                            torch_device=self.torch_device,
                            deadline_check=_decode_engine.make_step_wait_deadline(deps, self._decode_state.cumulative_decode_iterations),
                            shutdown_probe=self._rank_sync_engine._cohort_shutdown_requested,
                            rank=self.rank, decode_uuids=decode_uuids, decode_group_idx=self._decode_state.decode_group_idx,
                            global_batch=self.global_batch, admission_queue=self._admission_queue,
                            enable_host_kv_eviction=self.enable_host_kv_eviction, multi_batch_diag=BATCHGEN_MULTI_BATCH_DIAG,
                            finish_decode_interval=self._finish_decode_wave_model_interval,
                            poll_admissions=self._poll_admissions,
                            check_host_kv_watermark_trigger=self._check_host_kv_watermark_trigger,
                            kv_engine=self._kv_capacity_engine, decode_ctx=decode_ctx,
                            sync_sequence_metadata=self._sync_sequence_metadata,
                        )
                    except BoundedCollectiveShutdown:
                        self._rank_sync_engine.mark_cohort_shutdown_observed()
                        self._quiesce_decode_for_cohort_shutdown()
                        break
                    if wave_exit.break_for_prefill:
                        self._decode_state.update_batch_sizing(group_idx=self._decode_state.decode_group_idx + 1)
                        break
                finally:
                    self._exit_decode_phase_context()

        generation_time = time.perf_counter() - generation_start_time
        num_sequences, total_prompt_tokens, total_decoded_tokens = _group_token_totals(self.global_batch, self._decode_state.group_uuids)
        if self.rank == 0:
            prefill_tp = total_prompt_tokens / prefill_time if prefill_time > 0 else 0
            decode_tp = total_decoded_tokens / decoding_time if decoding_time > 0 else 0
            overall_tp = (total_prompt_tokens + total_decoded_tokens) / generation_time if generation_time > 0 else 0
            logging.info(
                f"Generation completed:\n  Prefill total time: {prefill_time:.1f}s\n"
                f"  Decoding total time: {decoding_time:.1f}s\n  Generation total time: {generation_time:.1f}s\n"
                f"  Phase switching time: {config_prefill_time + config_decode_time:.1f}s\n"
                f"  Config prefill time: {config_prefill_time:.1f}s\n  Config decoding time: {config_decode_time:.1f}s\n  ---\n"
                f"  Total sequences: {num_sequences}\n  Total prompt tokens: {total_prompt_tokens:,}\n"
                f"  Total decoded tokens: {total_decoded_tokens:,}\n  Prefill throughput: {prefill_tp:,.1f} tokens/s\n"
                f"  Decode throughput: {decode_tp:,.1f} tokens/s\n  Overall throughput: {overall_tp:,.1f} tokens/s"
            )
            self._step_observability_engine._log_batch_statistics(self._decode_phase_context())
            self.parallel_manager.log_decode_timing()

    # ============ Pinned Prefill & Decode Entrypoints ============

    def prefill(self, batch: list[int]):
        """Run padded prefill through ``PrefillEngine``."""
        completion_ctx = self._make_completion_context()
        streamed = getattr(self, "_streamed_prefill_sync", None)
        result = self._prefill_engine.prefill(
            batch, feed_watchdog=self.feed_watchdog, completion_ctx=completion_ctx,
            attn_group_size=self._phase_runtime.server_layout.prefill.attention.group_size,
            capture_spec_prefill=self._capture_spec_prefill if self._spec_settings is not None else None,
            **({"streamed_prefill": streamed} if streamed is not None else {}),
        )
        self._commit_spec_prefill_tokens(batch)
        return result

    def prefill_prepacked(self, batch: list[int]):
        """Run prepacked (or pooled-prefix) prefill through ``PrefillEngine``."""
        completion_ctx, decode_ctx = self._make_completion_context(), self._decode_phase_context()
        prefill_group = self._phase_runtime.server_layout.prefill.attention.group_size
        streamed = getattr(self, "_streamed_prefill_sync", None)
        result = self._prefill_engine.prefill_prepacked(
            batch, token_cap=self._server_prefill_token_cap(),
            feed_watchdog=self.feed_watchdog, completion_ctx=completion_ctx, decode_ctx=decode_ctx,
            capture_spec_prefill=self._capture_spec_prefill if self._spec_settings is not None else None,
            attn_group_size=prefill_group,
            enqueue_kda_prefill_offload=self._enqueue_kda_prefill_offload,
            **({"streamed_prefill": streamed} if streamed is not None else {}),
        )
        self._commit_spec_prefill_tokens(batch)
        return result

    def _prewarm_startup_spec_graphs(self, *, can_suspend: bool = True) -> None:
        """Prewarm decode geometry and verification after pool binding, before readiness."""
        self._ensure_spec_runtime()
        prewarmed = getattr(self.parallel_manager, "decode_prewarm_compiles_kernels", False)
        manager_verify_requested = bool(getattr(self.parallel_manager, "verify_graphs_requested", False))
        requirement = (
            "speculative verify graphs require a resumable decode instance "
            "to preserve graphs across decode->prefill before readiness"
        )
        if manager_verify_requested and not can_suspend:
            raise RuntimeError(f"Rank {self.rank}: {requirement}")
        if prewarmed:
            if self._kv_capacity_engine._get_cuda_graph_gpu_manager(core_engine=self.core_engine) is None:
                raise RuntimeError(
                    f"Rank {self.rank}: startup decode JIT prewarm requires a bound GPU KV manager"
                )
            self._prewarm_startup_decode_jit()
        manager = self._kv_state.gpu_paged_kv_cache_manager
        if isinstance(manager, DualKVCacheCoordinator):
            primary, auxiliary = manager.primary, manager.auxiliary
        else:
            primary, auxiliary = manager, None
        if not prewarmed:
            self._bind_decode_graph_config_metadata([])
        spec_captured = self._spec_runtime.prewarm_verify_graphs(
            primary=primary, auxiliary=auxiliary, max_seqlen=self.model_context_length,
        )
        if spec_captured:
            if not can_suspend:
                self._spec_runtime.release_verify_graphs()
                raise RuntimeError(f"Rank {self.rank}: {requirement}")
            self._graph.record_capture(CapturedGraphOwner.verify("spec_runtime.verify", self._spec_runtime))
        if manager_verify_requested:
            if not prewarmed:
                self._prewarm_startup_decode_jit()
            self._graph.record_capture(CapturedGraphOwner.verify("parallel_manager.verify", self.parallel_manager))

    def _lookup_owned_logprob_history(self, seq_uuid):
        histories = self._decode_state.batch_logprobs
        if histories:
            history = histories.get(seq_uuid)
            if history is not None and self.rank_ctx.owns_host_kv(self.global_batch.get_sequence(seq_uuid)):
                return history
        return None

    def _create_serving_decode_stepper(self, *, forward_inputs, gpu_manager, async_dma, boundary_transport):
        from batchgen.worker.engine.composition_root import (
            bind_serving_spec_counts,
            create_runtime_decode_step_executor,
        )
        from batchgen.worker.vanilla_stepper import VanillaDecodeStepper
        if self._spec_settings is None:
            return create_runtime_decode_step_executor(
                backend_factory=VanillaDecodeStepper, forward=_decode_engine.execute_decode_step_forward_and_sample,
                inputs=forward_inputs)
        from batchgen.worker.spec_serving_stepper import (
            AcceptedHostKVAppend,
            SpecServingControl,
            SpecServingStepper,
        )
        self._ensure_spec_runtime()
        self._spec_runtime.logprobs_lookup = self._lookup_owned_logprob_history
        self._spec_runtime.control = SpecServingControl(
            world_size=self.world_size, device=self.torch_device,
            rank=self.rank, tp_group=getattr(self.parallel_manager, "attn_tp_group", None),
            process_group=getattr(boundary_transport, "process_group", None),
            stream=boundary_transport.stream, require_wait_hooks=True,
            tp_size=self._phase_runtime.server_layout.decode.attention.group_size, max_draft_k=self.max_step_tokens - 1,
            bind_counts=functools.partial(
                bind_serving_spec_counts, manager=self.parallel_manager, device=self.torch_device,
            ),
            begin_forward=self._weight_passes.begin, end_forward=self._weight_passes.end,
        )
        if isinstance(gpu_manager, DualKVCacheCoordinator):
            primary, auxiliary = gpu_manager.primary, gpu_manager.auxiliary
        else:
            primary, auxiliary = gpu_manager, None
        host = self._kv_state.host_paged_kv_worker_view
        if isinstance(host, DualHostKVCoordinator):
            append = AcceptedHostKVAppend(host, dual=True)
        else:
            append = AcceptedHostKVAppend(host)
        self._spec_runtime.bind_pools(
            primary=primary, auxiliary=auxiliary, append=append,
            record_events=async_dma.record_offload_events, max_seqlen=self.model_context_length,
        )
        return SpecServingStepper(runtime=self._spec_runtime, inputs=forward_inputs,
                                  max_step_tokens=self.max_step_tokens)

    def _ensure_spec_runtime(self):
        if self._spec_settings is None or self._spec_runtime is not None:
            return
        from batchgen.worker.engine.composition_root import (
            create_serving_spec_runtime,
        )
        self._spec_runtime = create_serving_spec_runtime(
            settings=self._spec_settings, model=self.model, store=self.spec_tap_store,
            device=self.torch_device, max_cache_tokens=self.model_context_length,
            max_rows=self._max_decode_rank_bsz(), eos_token_ids=self.eos_token_ids,
        )
        self.draft_allocation_bytes = self._spec_runtime.draft_allocation_bytes
        self.resident_draft_allocation_bytes = self._spec_runtime.resident_draft_allocation_bytes
        self.decode_lifecycle_observer = self._spec_runtime

    def _capture_spec_prefill(self, rows, input_ids):
        from batchgen.worker.engine.composition_root import (
            capture_prefill_hidden,
        )

        capture = functools.partial(
            capture_prefill_hidden,
            gather_hidden=getattr(self.parallel_manager, "gather_prefill_hidden_rows", None),
            streamed_sp8=(hasattr(self.parallel_manager, "prefill_uses_streamed_sp8")
                and self.parallel_manager.prefill_uses_streamed_sp8()),
            collapse_ihc=not (self._spec_settings.algorithm == "dfly"
                and self.model.config.dfly_config.get("dfly_enable_ihc", False)),
            num_input_rows=input_ids.numel(),
        )
        return self.spec_tap_store.prefill_capture(
            self.model, capture, rows, input_ids, sequence_for=self.global_batch.get_sequence,
        )

    def _commit_spec_prefill_tokens(self, batch):
        if self._spec_settings is None:
            return
        for index in batch:
            uuid = self._local_to_uuid_map[index]
            seq = self.global_batch.get_sequence(uuid)
            self.spec_tap_store.set_last_token(uuid, self._traj.tokens(seq)[-1])
            self.spec_tap_store.remember_prefix(uuid)

    def _decode_round_deps(self) -> DecodeRoundDeps:
        """Build the frozen per-round dependency bundle for ``decode_engine``."""
        from batchgen.worker.step_scheduler import StepScheduler

        phase_ctx = self._decode_phase_context()
        outlet = self._completion_outlet(phase_ctx)
        whole_graphs = self._whole_model_decode_graphs_requested()
        bucket_sizes = tuple(self._decode_graph_bucket_sizes()) if whole_graphs else ()
        return _assemble_decode_round_deps(
            rank_ctx=self.rank_ctx, torch_device=self.torch_device,
            repetition_ngram_check_interval=self.REPETITION_NGRAM_CHECK_INTERVAL,
            spec_settings=self._spec_settings, step_timeout=self._step_wait_timeout,
            scheduler_factory=StepScheduler,
            response_queue=self._response_queue, create_stepper=self._create_serving_decode_stepper,
            model=self.model, model_config=self.model_config, engine_config=self.engine_config,
            parallel_manager=self.parallel_manager, core_engine=self.core_engine, global_batch=self.global_batch,
            query_book=self.query_book, admission_queue=self._admission_queue, phase_ctx=phase_ctx,
            decode_state=self._decode_state, kv_state=self._kv_state, graph_runtime=self._graph,
            phase_runtime=self._phase_runtime, seq_table=self.seq_table, traj_store=self._traj,
            prefix_reuse=self._prefix, async_dma=self._async_dma, kv_engine=self._kv_capacity_engine,
            rank_sync=self._rank_sync_engine, obs=self._step_observability_engine,
            lifecycle=self._worker_lifecycle_engine, weight_passes=self._weight_passes,
            boundary_planner=_boundary_planner_mod, boundary_executor=_boundary_executor_mod,
            quiesce_decode=quiesce_decode_for_cohort_shutdown,
            sync_seq_metadata_collective=_sync_sequence_metadata_collective,
            host_kv_owner_reports=host_kv_owner_reports, boundary_timing_factory=FastBoundaryTimingStats,
            completion_ctx=outlet.completion_ctx, completion_outlet=outlet,
            phase_state_mod=phase_state, attn_wrapper=wrapper_phase, attn_wrapper_base=wrapper_phase,
            poll_admissions=self._poll_admissions,
            debug_values=self._debug_state_values,
            enable_decode_preemption=self.enable_decode_preemption, host_kv_watermark=self.host_kv_watermark,
            whole_model_graphs_requested=whole_graphs, decode_graph_bucket_sizes=bucket_sizes,
            decode_assert_enabled=BATCHGEN_DECODE_ASSERT, multi_batch_diag=BATCHGEN_MULTI_BATCH_DIAG, cb_debug=BATCHGEN_CB_DEBUG,
        )

    def decoding_continuous(
        self,
        new_tokens: torch.Tensor,
        decode_uuids: List[str],
        batch: List[int],
        past_key_states: Optional[torch.Tensor] = None,
        past_value_states: Optional[torch.Tensor] = None,
        scale_dict: Optional[dict] = None,
    ) -> Tuple[List[str], List[int]]:
        """Run one continuous decode round via ``decode_engine.run_decoupled_gpu_decode``."""
        self._phase_runtime.assert_decode_phase_active(rank=self.rank)
        self.parallel_manager.prepare_model_attention_for_phase(self.model, "decode")
        strategy = strategy_for(self.engine_config.Basic_Config.attn_mode)
        if strategy is not DecodeStrategy.DECOUPLED_GPU:
            raise NotImplementedError(
                f"Legacy decode mode {strategy.name} (attn_mode={int(strategy)}) has been retired; "
                "only DecodeStrategy.DECOUPLED_GPU (attn_mode=3) is supported."
            )
        return run_decoupled_gpu_decode(
            self._decode_round_deps(), decode_uuids, batch, new_tokens,
            past_key_states=past_key_states, past_value_states=past_value_states, scale_dict=scale_dict,
        )

    # ============ Utility & Memory Teardown ============

    def set_phase(self, phase: str):
        self._phase_runtime.update_phase_state(phase=phase)
        torch.cuda.empty_cache()
        self.core_engine.set_phase(phase)
        wrapper_phase.bind_phase(phase)

    def init_nvshmem(self):
        return self._rank_sync_engine.init_nvshmem(rank=self.rank)

    def deep_free_model_memory(self, *, deadline_check=None, shutdown_probe=None):
        """Release model memory without CPU transfer overhead."""
        if self.model is None:
            return
        for held_phase in PHASES:
            if self.parallel_manager.holds_instance(held_phase):
                raise RuntimeError(
                    f"Rank {self.rank}: deep_free_model_memory with a held {held_phase} instance; "
                    "retire it before the deep free"
                )
        self._phase_runtime.update_phase_state(phase_mem_switch_index=self._phase_runtime.phase_mem_switch_index + 1)
        self._step_observability_engine._log_phase_memory_ledger(
            self._decode_phase_context(), "deep_free_enter",
            decode_model=self.model, phase_mem_switch_index=self._phase_runtime.phase_mem_switch_index,
        )
        t0 = time.perf_counter()
        from batchgen.worker.bounded_collective import (
            BoundedCollectiveShutdown,
            drain_cuda_stream_bounded,
            make_wait_probe,
        )
        probe = None
        if deadline_check is not None or shutdown_probe is not None:
            probe = make_wait_probe(
                "deep_free_model_memory", deadline_check=deadline_check, shutdown_probe=shutdown_probe,
            )
            if probe():
                raise BoundedCollectiveShutdown("cohort shutdown before deep_free_model_memory")

        # Deferred failures survive an earlier drain, including an empty queue.
        # Enforce them on retirement paths even when no wait hooks were supplied.
        async_dma = getattr(self, "_async_dma", None)
        if async_dma is not None:
            pending = getattr(async_dma, "pending_kv_append_tasks", ())
            drain_errors = None
            if isinstance(pending, (list, tuple)) and pending:
                outcome = self._kv_capacity_engine._wait_pending_kv_append_tasks(
                    self._decode_phase_context(), async_dma=self._async_dma,
                    sync_distributed_errors=False, defer_errors=True, device_sync=False,
                    deadline_check=deadline_check, cohort_shutdown_probe=shutdown_probe,
                )
                if getattr(outcome, "aborted_for_shutdown", False):
                    raise BoundedCollectiveShutdown("cohort shutdown during deep_free_model_memory KV append drain")
                # The native KV wait returns WaitOutcome.new_deferred_errors.
                drain_errors = getattr(outcome, "errors", None) or getattr(outcome, "new_deferred_errors", None)
            channel_errors = getattr(async_dma, "deferred_kv_append_wait_errors", ())
            failed_epochs = getattr(async_dma, "failed_offload_epochs", ())
            err_list = (
                list(drain_errors) if isinstance(drain_errors, (list, tuple)) and drain_errors
                else list(channel_errors) if isinstance(channel_errors, (list, tuple)) and channel_errors
                else []
            )
            if err_list:
                raise RuntimeError(
                    f"Rank {self.rank}: KV append/offload failed before "
                    f"deep_free_model_memory: {err_list[:4]}"
                )
            if isinstance(failed_epochs, (set, frozenset, list, tuple)) and failed_epochs:
                raise RuntimeError(
                    f"Rank {self.rank}: offload failed before deep_free_model_memory "
                    f"(failed_epochs={sorted(failed_epochs)[:4]})"
                )

        if probe is not None:
            if torch.cuda.is_available():
                streams = [
                    torch.cuda.current_stream(self.torch_device),
                    torch.cuda.default_stream(self.torch_device) if hasattr(torch.cuda, "default_stream") else None,
                    getattr(self, "_decode_readback_stream", None),
                    getattr(self._decode_state.control_transport, "stream", None),
                    getattr(self._decode_state.boundary_transport, "stream", None),
                    getattr(getattr(self, "_step_control", None), "stream", None),
                ]
                seen = set()
                for stream in streams:
                    if stream is None:
                        continue
                    stream_id = getattr(stream, "cuda_stream", id(stream))
                    if stream_id in seen:
                        continue
                    seen.add(stream_id)
                    if not drain_cuda_stream_bounded(self.torch_device, probe=probe, stream=stream):
                        raise BoundedCollectiveShutdown("cohort shutdown during deep_free_model_memory stream drain")
        elif torch.cuda.is_available():
            torch.cuda.synchronize(self.torch_device)
        t1 = time.perf_counter()
        release_decode_graph_state(graph=self._graph)
        if self.parallel_manager is not None:
            self.parallel_manager.release_class_level_buffers()
        if self._spec_runtime is not None:
            self._spec_runtime.on_sequences_evicted(tuple(self._spec_runtime.sequences))
            self._spec_runtime = None
            self.decode_lifecycle_observer = None
            self.draft_allocation_bytes = 0
            self.resident_draft_allocation_bytes = 0

        # Delete model directly without CPU transfer
        del self.model
        self.model = None
        self._prefill_engine.bind_runtime(model=None)
        t2 = time.perf_counter()
        if self.parallel_manager is not None:
            pm = self.parallel_manager
            if hasattr(pm, "_release_streamed_sp8_prefill"):
                pm._release_streamed_sp8_prefill()
            if not getattr(pm, "persistent_phase_instances", False) and getattr(pm, "model", None) is not None:
                pm.model = None
            for attr in ("_int4_packed_gpu_buf", "_int4_scale_gpu_buf"):
                if hasattr(pm, attr):
                    delattr(pm, attr)
        t3 = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t4 = time.perf_counter()
        gc.collect()
        logging.info(
            f"[DECODE] Rank {self.rank}: deep_free_model_memory sync={t1 - t0:.1f}s del={t2 - t1:.1f}s "
            f"release_streamed={t3 - t2:.1f}s empty_cache={t4 - t3:.1f}s gc={time.perf_counter() - t4:.1f}s"
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._step_observability_engine._log_phase_memory_ledger(
            self._decode_phase_context(), "deep_free_done",
            decode_model=self.model, phase_mem_switch_index=self._phase_runtime.phase_mem_switch_index,
        )
