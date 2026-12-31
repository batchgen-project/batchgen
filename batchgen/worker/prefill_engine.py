"""Responsibility: Plan prefill waves and execute admitted sequences.
Owns: Pool construction, budget measurement and prefill execution order.
Depends on: Admission and completion policies, state owners, model hooks and injected engine interfaces.
Out of scope: Decode execution and model-specific implementations.

All ordering, collective, and synchronization invariants are preserved:
- Pool construction (``dist.all_reduce`` in ``_construct_prefill_pool``) and
  wave planning (``dist.all_reduce`` in ``_plan_prefill_pool_wave``, followed
  by ``dist.all_gather`` in ``_check_pool_plan_identical``) keep their exact
  group-gated positions and ordering.
- Budget measurement (``_measure_prefill_prefix_kv_budget``) keeps its device
  synchronize before cache release and free-memory sampling.
- Materialized segment slab generators are created in KV-group order and
  consumed in lockstep to drive H2D waits.
- Token write-back (``prefill`` and ``_write_prefill_tokens``) keeps a single
  ``new_tokens.cpu()`` outside the per-sequence loop before per-row ``.item()``
  reads, and ``prefill_prepacked`` keeps its unconditional stream synchronize
  between the host-forward and GPU-complete timing samples.
- Re-entry preparation in ``_config_prefill_for_batch`` runs all-ranks scalar
  metadata updates before trajectory validation, serve-group assignment, local
  QueryBook binding, and serve-group host-KV mirroring.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Process-lifetime worker prefill wave planning, prefix-pool "
        "construction, prefill admission, execution, and re-entry preparation "
        "engine bound directly to PrefillRuntimeState and single-writer state "
        "owners."
    ),
    "state_lifetime": "process",
    "owned_mutable_state": (
        "PrefillEngine._prefill_state",
    ),
    "allowed_collaborators": (
        "batchgen.kv_cache.host_kv_mananger_config",
        "batchgen.sequence.lifespan",
        "batchgen.runtime.native_loader",
        "batchgen.contracts.phase_lifecycle",
        "batchgen.prefill.batch_order",
        "batchgen.prefill.prepack",
        "batchgen.prefix_reuse.config",
        "batchgen.prefix_reuse.epilogue_trace",
        "batchgen.prefix_reuse.eviction",
        "batchgen.prefix_reuse.executor",
        "batchgen.prefix_reuse.executor_cost",
        "batchgen.prefix_reuse.kernel_dump",
        "batchgen.prefix_reuse.levels",
        "batchgen.prefix_reuse.materialization",
        "batchgen.prefix_reuse.offload_check",
        "batchgen.prefix_reuse.pool",
        "batchgen.prefix_reuse.pool_materialize",
        "batchgen.prefix_reuse.prefill",
        "batchgen.prefix_reuse.probe_guard",
        "batchgen.prefix_reuse.trajectory_restore",
        "batchgen.prefix_reuse.wave_plan",
        "batchgen.prefix_reuse.wave_runtime",
        "batchgen.worker.state.query_book",
        "batchgen.worker.state.query_slots",
        "batchgen.sequence",
        "batchgen.sequence.multimodal",
        "batchgen.worker.admission.context",
        "batchgen.worker.admission.decode_entry",
        "batchgen.worker.admission.prefill_selection",
        "batchgen.worker.async_dma_channel",
        "batchgen.worker.completion",
        "batchgen.worker.decode_state",
        "batchgen.worker.protocols",
        "batchgen.worker.server_config",
        "batchgen.worker.kv_capacity_state",
        "batchgen.worker.phase_runtime",
        "batchgen.worker.prefill",
        "batchgen.worker.prefill_mirror",
        "batchgen.worker.prefill_state",
        "batchgen.worker.prefix_reuse_state",
        "batchgen.worker.state.sequence_table",
        "batchgen.worker.state.trajectory_store",
    ),
    "reads": (
        "attn_wrapper_base_cls.current_phase_state",
        "aux_geometry.k_head_dim",
        "aux_geometry.kv_dtype",
        "block_residual.shape",
        "candidate.node_id",
        "candidate.uuid",
        "core_engine.replica_cross_enable",
        "core_engine.reset_prefill_buffer",
        "core_engine.reset_weight_stream_profile",
        "core_engine.resume_prefill_buffer",
        "core_engine.set_weight_copy_queue",
        "core_engine.start_h2d_worker",
        "core_engine.stop_h2d_worker",
        "cross_transport.install_plan",
        "cross_transport.install_replica_transport",
        "cross_transport.plan",
        "cross_transport.start",
        "cross_transport.stop",
        "cross_transport.uninstall_replica_transport",
        "drops.get",
        "geometry.k_head_dim",
        "geometry.num_k_heads",
        "geometry.num_layers",
        "input_ids.numel",
        "input_ids.shape",
        "new_tokens.cpu",
        "new_tokens.shape",
        "parallel_manager.cross_seam_enabled",
        "parallel_manager.prefill_uses_streamed_sp8",
        "parallel_manager.reset_prefill_profile",
        "phase_state.bind_prepack",
        "phase_state.bind_step",
        "plan.chunks",
        "plan.chunks[].items",
        "plan.chunks[].items[].item",
        "plan.chunks[].items[].kind",
        "plan.chunks[].items[].prefix_segments",
        "plan.chunks[].items[].ref",
        "plan.chunks[].items[].token_end",
        "plan.chunks[].items[].token_start",
        "plan.chunks[].release_after",
        "plan.segments",
        "token_types.shape",
        "prefix_reuse.prefix_cache_coordinator",
        "prefix_reuse.prefix_cache_coordinator.get_stats",
        "prefix_states.get",
        "rows.cu_seqlens_q",
        "rows.items",
        "rows.items[].tokens",
        "rows.materialized",
        "rows.materialized[].pages",
        "rows.materialized[].segment_id",
        "rows.materialized[].slots",
        "rows.materialized[].tokens",
        "rows.max_seqlen_q",
        "rows.position_ids",
        "selection.num_nodes",
        "seq.decode_dp_group",
        "seq.prompt_length",
        "seq.uuid",
        "seqs[].global_idx",
        "seqs[].prompt_length",
        "sequences[].token_types",
        "streamed_prefill.forward",
        "value.strip",
        "wave.global_ids",
        "wave.materialized",
        "wave.page_tokens",
        "wave.plan",
        "wave.pool",
        "wave.probe_debug",
        "wave.probe_debug_read",
        "wave.prompts",
        "wave.scratch_pages",
        "wave.segment_host_pages",
        "wave.segment_sids",
        "wave.total_pages",
        "wave.uuids",
        "weight_copy_task.items",
        "weight_copy_task.values",
        "weight_passes.close",
    ),
    "writes": (
        "prefix_states[]",
        "wave.executor",
        "wave.pool",
        "wave.probe_debug",
        "wave.probe_debug_read",
    ),
    "writes_via_local": (),
    "mutates": (),
    "orderings": (
        "pool construction and wave planning keep their group-gated dist.all_reduce budget reductions before any rank reads the reduced budgets or runs the dist.all_gather plan-digest comparison.",
        "the device synchronize for free-memory measurement precedes budget reduction, and materialized segment slab generators are constructed in group order and consumed in lockstep to drive H2D waits.",
        "token write-back copies new_tokens to CPU once outside the sequence loop before per-row .item() reads, and prepacked prefill keeps its explicit stream wait between the host-forward and GPU-complete samples.",
        "re-entry preparation runs all-ranks scalar metadata updates (rebase_decoded_length, reentry_decoded_baseline, max_decode_length, eos_reached/_rep_detected resets) before trajectory validation, decode DP group reassignment, local QueryBook binding, and the all-ranks mirror_group_host_kv gather.",
    ),
}

import hashlib
import json
import logging
import math
import os
import time
from contextlib import nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import torch
import torch.distributed as dist
from tqdm import tqdm

from batchgen.contracts.phase_lifecycle import AdmitContext
from batchgen.prefill.batch_order import (
    build_prefill_sequence_spans,
    prefill_sequence_spans_to_cu_seqlens,
    prefill_sequence_spans_to_global_seq_ids,
)
from batchgen.prefill.prepack import (
    build_prefill_micro_batches,
    get_prepack_stats,
    prepack_sequences,
)
from batchgen.sequence import SequenceStatus
from batchgen.sequence.lifespan import SeqEvent
from batchgen.sequence.multimodal import (
    digest_bytes,
    is_image_payload,
    planning_tokens,
    prefix_namespace,
)
from batchgen.worker.admission.context import (
    DecodePhaseContext,
    PrefillPhaseContext,
)
from batchgen.worker.admission.decode_entry import (
    check_decode_dp_group_plan_identical,
)
from batchgen.worker.admission.prefill_selection import (
    PrefillPolicy,
    _make_prefill_selection_request,
    _prefill_candidate_digest,
)
from batchgen.worker.async_dma_channel import DecodeRoundAsyncChannel
from batchgen.worker.completion import CompletionContext, CompletionHandler
from batchgen.worker.decode_state import DecodeRuntimeState
from batchgen.worker.kv_capacity_state import KVCapacityState
from batchgen.worker.phase_runtime import PhaseRuntime
from batchgen.worker.prefill import (
    PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
    PREFILL_CAP_SCHEDULING_POOL_EMPTY,
    PrefillAdmissionStalled,
    PrefillAdmissionStateDivergence,
    PrefillScheduler,
    PrefillSelectionRequest,
    PrefillWaveCapRecord,
    describe_prefill_blockers,
    prefill_reclaim_target_pages,
    record_prefill_binding_cap,
)
from batchgen.worker.prefill_state import PrefillRuntimeState
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker.protocols import (
    PrefillKVProtocol,
    PrefillObservabilityProtocol,
    PrefillRankSyncProtocol,
    PrefillTransportProtocol,
)
from batchgen.worker.server_config import BATCHGEN_CB_DEBUG
from batchgen.worker.state.query_book import (
    QueryBookPoolCapacityError,
)
from batchgen.worker.state.query_slots import (
    bind_query_book_slot,
    refresh_query_book_entry,
)
from batchgen.worker.state.sequence_table import SequenceTable
from batchgen.worker.state.trajectory_store import TrajectoryStore

native_core_engine = None
_RUNTIME_UNSET: Any = object()


def _multimodal_kwargs(sequences, starts, lengths, device, *, padded_width=None):
    """Align host image payloads and token types with the actual forward rows.

    A packed row may start inside an image. Keep its full host payload and
    identify the computed span in original prompt coordinates. Text rows,
    padding and generated history on re-entry all have token type -1.
    """
    if not any(is_image_payload(getattr(seq, "multimodal_inputs", None)) for seq in sequences):
        return _prefill_media(sequences, lengths, padded_width=padded_width)
    payloads = []
    types = []
    for seq, start, length in zip(sequences, starts, lengths):
        payload = getattr(seq, "multimodal_inputs", None)
        row = torch.full((padded_width or length,), -1, dtype=torch.int64)
        if payload is not None:
            source = seq.token_types.reshape(-1)[start:start + length]
            row[:source.numel()] = source
            if start or length != seq.token_types.numel():
                payload = dict(payload, token_start=start, token_end=start + length)
        payloads.append(payload)
        types.append(row)
    token_types = torch.cat(types) if padded_width is None else torch.stack(types)
    return {"multimodal_inputs": payloads, "token_types": token_types.to(device)}


def _describe_prefill_admission_blockers(
    selection: Optional[PrefillSelectionRequest], totals: Optional[Tuple[int, ...]]
) -> str:
    if selection is None:
        return "no admission snapshot"
    if totals is None or len(totals) != selection.num_nodes or any(int(v) < 0 for v in totals):
        totals = None
    return describe_prefill_blockers(selection, total_pages_by_node=totals)


def _prefill_prefix_pressure(enable_prefix_cache: bool, prefix_reuse: PrefixReuseState) -> Tuple[int, int, int]:
    coordinator = prefix_reuse.prefix_cache_coordinator
    if not enable_prefix_cache or coordinator is None:
        return (-1, -1, -1)
    try:
        stats = coordinator.get_stats()
        return (int(stats.resident_nodes), int(stats.active_attachments), int(stats.pending_load_entries) + int(stats.pending_load_refs))
    except Exception:
        logging.exception("[PREFILL] prefix cache pressure unavailable for the admission state")
        return (-1, -1, -1)


def _prefill_sequence_limits(parallel_manager) -> dict:
    method = getattr(parallel_manager, "prefill_sequence_limits", None)
    if method is None:
        return {}
    limits = method()
    if limits is None:
        return {}
    if not isinstance(limits, dict):
        raise TypeError("parallel_manager.prefill_sequence_limits() must return a dict")
    return limits


_POOL_KDA_PREFILL_OFFLOAD: ContextVar[
    Optional[tuple[int, Optional[Callable[[list], object]]]]
] = ContextVar("_POOL_KDA_PREFILL_OFFLOAD", default=None)


def _set_pool_kda_prefill_offload(
    wave: object,
    callback: Optional[Callable[[list], object]],
) -> None:
    """Bind the wave's async KDA prefill offload callback across the pool hand-off."""
    _POOL_KDA_PREFILL_OFFLOAD.set((id(wave), callback))


def _pop_pool_kda_prefill_offload(
    wave: object,
) -> Optional[Callable[[list], object]]:
    """Consume the wave's bound async KDA prefill offload callback, if matching."""
    bound = _POOL_KDA_PREFILL_OFFLOAD.get()
    if bound is None:
        return None
    _POOL_KDA_PREFILL_OFFLOAD.set(None)
    bound_wave_id, callback = bound
    return callback if bound_wave_id == id(wave) else None


def _reentry_history_length(
    prompt_length: int,
    original_prompt_length: int,
    original_max_decode_length: int,
) -> int:
    """Tokens a re-entering sequence already decoded, capped by its own budget.

    The reconstructed prompt carries the whole history, so the history length is
    prompt_length - original_prompt_length. Cap it by the request's absolute
    decode budget, which also bounds its decoded_tokens row (admission grows the
    pool to every request's max_decode_length). The worker-wide
    max_decoding_length must not be used: in pool mode it is the budget of the
    first batch the server saw and can be smaller than a later request's history.
    """
    return max(0, min(prompt_length - original_prompt_length, original_max_decode_length))


# Server debug-state keys of the pooled-prefill DIAGNOSTIC probes.
# Spelled out here, instead of imported from the four probe modules, so that
# deciding "is any probe armed on this prefill" is a membership test on a dict
# the engine already holds: a production prefill must not import a probe module
# or build a merged debug dict to be told that nothing is armed.
# ``tests/unit/test_pool_probe_debug_seam.py`` pins these against the modules'
# own constants, so the duplication cannot drift.
_EPILOGUE_TRACE_DEBUG_FLAG = "prefix_pool_epilogue_trace"
_EPILOGUE_TRACE_PROBE_TOKEN_FLAG = "prefix_pool_epilogue_probe_token"
_POOL_OFFLOAD_CHECK_DEBUG_FLAG = "prefix_pool_offload_check"
_POOL_KERNEL_DUMP_DEBUG_FLAG = "prefix_pool_dump_kernel_args"
_POOL_KERNEL_DUMP_DIR_FLAG = "prefix_pool_dump_dir"
_POOL_PAD_POISON_DEBUG_FLAG = "prefix_pool_pad_poison"
_POOL_PROBE_DEBUG_KEYS = (
    _EPILOGUE_TRACE_DEBUG_FLAG,
    _EPILOGUE_TRACE_PROBE_TOKEN_FLAG,
    _POOL_OFFLOAD_CHECK_DEBUG_FLAG,
    _POOL_KERNEL_DUMP_DEBUG_FLAG,
    _POOL_KERNEL_DUMP_DIR_FLAG,
    _POOL_PAD_POISON_DEBUG_FLAG,
)


@dataclass(frozen=True)
class PrefillDeploymentConfig:
    """Immutable deployment-level prefill configuration for one worker process."""

    huggingface_ckpt_name: str = ""
    model_name: Optional[str] = None
    torch_device: Any = None
    enable_prefix_cache: bool = False
    enable_prepack: bool = True
    enable_host_kv_eviction: bool = False
    prefix_integrity: bool = False
    prefix_rank_assignment_mode: str = "packing_v2"
    prefix_rank_cost_profile: str = "on"
    kv_dtype: str = "bfloat16"


class PrefillModelStateBinder(Protocol):
    """Model-state seam driven by ``PrefillEngine`` without L4 wrapper imports."""

    def _bind_prefill_host_views(self) -> None: ...
    def _bind_prefill_pool_segments(self, wave) -> None: ...
    def _bind_prefill_pool_layer_state(
        self, wave, pool_layout, *, offload_recorder=None
    ) -> None: ...
    def _install_prefill_pool_rows(self, rows, host_ids, host_starts) -> None: ...
    def _drop_prefill_pool_offload_recorder(self) -> None: ...
    def _unbind_prefill_pool_segments(self) -> None: ...
    def _bind_prefill_step_metadata(self, attention_mask) -> None: ...
    def _bind_prefill_step_batch(self, cur_batch_local) -> None: ...

    def _install_prefill_prepack_metadata(
        self,
        batch_cu_seqlens,
        batch_max_seqlen,
        batch_num_seqs,
        batch_seq_lengths,
        batch_position_ids_flat,
        batch_spans,
        prefix_materialization,
        batch_full_seq_lengths,
        batch_compute_cached,
        batch_attached_tokens,
    ) -> None: ...

    def _retire_prefill_pending_offloads(self, device, reason): ...
    def _clear_prefill_prefix_materialization(self) -> None: ...
    def _reset_prefill_prepack_metadata(self) -> None: ...
    def _verify_prefill_pool_offload_bytes(self) -> None: ...
    def _materialized_pool_layers(self): ...


class AttentionWrapperPrefillModelStateBinder:
    """Concrete ``PrefillModelStateBinder`` over injected attention wrapper classes.

    All attention-wrapper classes and ``phase_state`` helpers are injected at
    construction time so this L3 module never imports L4 model wrappers.
    """

    def __init__(
        self,
        *,
        attn_wrapper_cls: Any,
        attn_wrapper_base_cls: Any,
        phase_state: Any,
        create_position_ids_fn: Callable[[Any], Any],
        kv_state: Optional[KVCapacityState] = None,
        core_engine: Optional[Any] = None,
        model_provider: Optional[Callable[[], Any]] = None,
        seq_table: Optional[SequenceTable] = None,
        global_batch: Optional[Any] = None,
        prefill_state: Optional[PrefillRuntimeState] = None,
        rank_ctx: Optional[Any] = None,
    ) -> None:
        self._attn_wrapper_cls = attn_wrapper_cls
        self._attn_wrapper_base_cls = attn_wrapper_base_cls
        self._phase_state = phase_state
        self._create_position_ids_fn = create_position_ids_fn
        self._kv_state = kv_state
        self._core_engine = core_engine
        self._model_provider = model_provider
        self._seq_table = seq_table
        self._global_batch = global_batch
        self._prefill_state = prefill_state
        self._rank_ctx = rank_ctx

    def _bind_prefill_host_views(self) -> None:
        """Bind the host KV worker views the prefill forward offloads through."""
        core_view = getattr(self._core_engine, "host_paged_kv_worker_view", None)
        if core_view is not None:
            primary_view = core_view
        elif self._kv_state is not None:
            view = self._kv_state.host_paged_kv_worker_view
            primary_view = getattr(view, "primary", view)
        else:
            primary_view = None
        aux_view = (
            self._kv_state.host_paged_kv_worker_view_aux
            if self._kv_state is not None
            else None
        )
        self._phase_state.bind_decode_entry(
            self._attn_wrapper_base_cls,
            host_paged_kv_worker_view=primary_view,
            host_paged_kv_worker_view_aux=aux_view,
        )

    def _bind_prefill_pool_segments(self, wave) -> None:
        """Bind one pool wave's views, pool, segment sids and loaded segments."""
        self._bind_prefill_host_views()
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls,
            prefill_pool=wave.pool,
            prefill_pool_segment_sids=wave.segment_sids,
            prefill_pool_materialized_segments=tuple(sorted(wave.materialized)),
        )

    def _bind_prefill_pool_layer_state(
        self, wave, pool_layout, *, offload_recorder=None
    ) -> None:
        """Bind the wave's pool layer map and its fresh offload recorder."""
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls,
            prefill_pool_layer_map=(
                tuple(pool_layout()["layer_map"])
                if pool_layout is not None
                else None
            ),
            prefill_pool_offload_recorder=offload_recorder,
        )

    def _install_prefill_pool_rows(self, rows, host_ids, host_starts) -> None:
        """Install one pool chunk's packed-row metadata on the attention wrappers."""
        self._phase_state.bind_prepack(
            self._attn_wrapper_base_cls,
            prepack_mode=True,
            prepack_cu_seqlens=rows.cu_seqlens_q,
            prepack_max_seqlen=rows.max_seqlen_q,
            prepack_num_sequences=len(rows.items),
            prepack_seq_lengths=[item.tokens for item in rows.items],
        )
        self._phase_state.bind_step(
            self._attn_wrapper_base_cls,
            position_ids=rows.position_ids,
            cur_batch=host_ids,
        )
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls,
            prefill_pool_batch=rows,
            prefill_pool_row_starts=host_starts,
        )

    def _drop_prefill_pool_offload_recorder(self) -> None:
        """Drop the wave's offload recorder (not handed to verification)."""
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls, prefill_pool_offload_recorder=None
        )

    def _unbind_prefill_pool_segments(self) -> None:
        """Clear every pool-wave binding the wrappers carried for the wave."""
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls,
            prefill_pool=None,
            prefill_pool_batch=None,
            prefill_pool_row_starts=None,
            prefill_pool_segment_sids=None,
            prefill_pool_materialized_segments=(),
            prefill_pool_layer_map=None,
        )
        self._phase_state.bind_prepack(
            self._attn_wrapper_base_cls,
            prepack_mode=False,
            prepack_cu_seqlens=None,
            prepack_max_seqlen=None,
            prepack_num_sequences=None,
            prepack_seq_lengths=None,
        )

    def _bind_prefill_step_metadata(self, attention_mask) -> None:
        """Bind one padded prefill micro-batch's mask and derived positions."""
        self._phase_state.bind_step(
            self._attn_wrapper_cls,
            attention_mask=attention_mask,
            position_ids=self._create_position_ids_fn(attention_mask),
        )

    def _bind_prefill_step_batch(self, cur_batch_local) -> None:
        """Bind the global sequence ids of one padded prefill micro-batch."""
        local_to_uuid = self._seq_table.local_to_uuid
        global_ids = [
            int(self._global_batch.get_sequence(local_to_uuid[local_idx]).global_idx)
            for local_idx in cur_batch_local
        ]
        self._phase_state.bind_step(
            self._attn_wrapper_cls,
            cur_batch=global_ids,
        )

    def _install_prefill_prepack_metadata(
        self,
        batch_cu_seqlens,
        batch_max_seqlen,
        batch_num_seqs,
        batch_seq_lengths,
        batch_position_ids_flat,
        batch_spans,
        prefix_materialization,
        batch_full_seq_lengths,
        batch_compute_cached,
        batch_attached_tokens,
    ) -> None:
        install_prefill_prepack_metadata(
            self._attn_wrapper_cls,
            self._attn_wrapper_base_cls,
            self._phase_state,
            batch_cu_seqlens,
            batch_max_seqlen,
            batch_num_seqs,
            batch_seq_lengths,
            batch_position_ids_flat,
            batch_spans,
            prefix_materialization,
            batch_full_seq_lengths,
            batch_compute_cached,
            batch_attached_tokens,
        )

    def _retire_prefill_pending_offloads(self, device, reason):
        """Retire pending prefill KV offloads; returns the retired task count."""
        return self._attn_wrapper_base_cls.retire_pending_prefill_offloads(
            device=device,
            reason=reason,
        )

    def _clear_prefill_prefix_materialization(self) -> None:
        """Detach the released prefix materialization from the wrappers."""
        self._phase_state.bind_prepack(
            self._attn_wrapper_base_cls, prefill_prefix_materialization=None
        )

    def _reset_prefill_prepack_metadata(self) -> None:
        """Reset the prepack metadata after the prepacked forward loop."""
        self._phase_state.bind_prepack(
            self._attn_wrapper_cls,
            prepack_mode=False,
            prepack_cu_seqlens=None,
            prepack_max_seqlen=None,
            prepack_num_sequences=None,
            prepack_seq_lengths=None,
        )
        self._phase_state.bind_prepack(
            self._attn_wrapper_base_cls,
            prepack_mode=False,
            prepack_cu_seqlens=None,
            prepack_max_seqlen=None,
            prepack_num_sequences=None,
            prepack_seq_lengths=None,
            prepack_full_seq_lengths=None,
            prepack_compute_cached_tokens=None,
            prepack_attached_tokens=None,
            prefill_prefix_materialization=None,
        )

    def _verify_prefill_pool_offload_bytes(self) -> None:
        """Compare every pooled row's Host destination bytes to its source."""
        from batchgen.prefix_reuse.offload_check import verify_pool_offload_rows
        from batchgen.prefix_reuse.probe_guard import run_probe

        recorder = (
            self._attn_wrapper_base_cls.current_phase_state()
            .prefill_pool_offload_recorder
        )
        if recorder is None:
            return
        self._phase_state.bind_prefill_pool(
            self._attn_wrapper_base_cls, prefill_pool_offload_recorder=None
        )
        wave = None if self._prefill_state is None else self._prefill_state.pool_wave
        wave_tag = (
            f"m{len(wave.uuids)}s{len(wave.plan.segments)}"
            if wave is not None
            else "-"
        )
        rank = 0 if self._rank_ctx is None else self._rank_ctx.rank
        run_probe(
            "offload_check.verify",
            lambda: verify_pool_offload_rows(
                recorder.rows, logger=logging, wave_tag=wave_tag
            ),
            rank=rank,
        )

    def _materialized_pool_layers(self):
        """The attention layers that materialize, in Host physical order."""
        layer_map = (
            self._attn_wrapper_base_cls.current_phase_state().prefill_pool_layer_map
        )
        if not layer_map:
            raise RuntimeError(
                "a materialized segment needs the pool's engine-layer map"
            )
        model = self._model_provider() if self._model_provider is not None else None
        if model is None:
            raise RuntimeError("materialized pool layers require a bound model")
        layers = []
        for engine_layer, decoder_layer in enumerate(model.model.layers):
            attn = decoder_layer.self_attn
            if not hasattr(attn, "materialize_pool_segment"):
                continue
            row = int(layer_map[engine_layer])
            if row < 0:
                continue
            if row != len(layers):
                raise RuntimeError(
                    f"engine layer {engine_layer} is pool row {row} but the "
                    f"{len(layers)}th materializing layer; the pool and Host "
                    "orders must agree for a prefix load"
                )
            layers.append(attn)
        return layers


def _has_prompt_media(seq):
    return (
        getattr(seq, "multimodal_inputs", None) is not None
        or getattr(seq, "token_types", None) is not None
    )


def _prefill_media(sequences, lengths, *, starts=None, padded_width=None):
    """Pack prompt-relative media spans in the same order as input_ids."""
    if not any(map(_has_prompt_media, sequences)):
        return {}
    samples = []
    shape = (sum(lengths),) if padded_width is None else (len(lengths), padded_width)
    types = torch.full(shape, -1, dtype=torch.long, device="cpu")
    offset = 0
    for i, (seq, length) in enumerate(zip(sequences, lengths, strict=True)):
        sample = getattr(seq, "multimodal_inputs", None)
        if _has_prompt_media(seq):
            start = 0 if starts is None else starts[i]
            if starts is None and length != seq.prompt_length:
                raise ValueError("Multimodal prefill requires complete prompt rows")
            if start < 0 or start + length > seq.prompt_length:
                raise ValueError("Multimodal span exceeds prompt bounds")
            if isinstance(sample, dict) and (start or length != seq.prompt_length):
                sample = dict(sample, token_start=start)
            source = seq.token_types
            if source is not None:
                # Eviction appends generated text to the original media prompt.
                original = getattr(seq, "original_prompt_length", None) or seq.prompt_length
                if source.shape != (original,) or source.device.type != "cpu":
                    raise ValueError("Expected one CPU token type per prompt token")
                row = types[offset:offset + length] if padded_width is None else types[i, :length]
                span = source[start:start + length]
                row[:len(span)].copy_(span)
        samples.append(sample)
        offset += length
    return {"multimodal_inputs": samples, "token_types": types}


class PrefillEngine:
    """Process-lifetime prefill engine bound directly to single-writer state owners."""

    def __init__(
        self,
        *,
        config: Optional[PrefillDeploymentConfig] = None,
        prefill_state: Optional[PrefillRuntimeState] = None,
        kv_state: Optional[KVCapacityState] = None,
        prefix_reuse: Optional[PrefixReuseState] = None,
        traj_store: Optional[TrajectoryStore] = None,
        seq_table: Optional[SequenceTable] = None,
        phase_runtime: Optional[PhaseRuntime] = None,
        rank_ctx: Optional[Any] = None,
        model: Optional[Any] = None,
        parallel_manager: Optional[Any] = None,
        core_engine: Optional[Any] = None,
        engine_config: Optional[Any] = None,
        global_batch: Optional[Any] = None,
        query_book: Optional[Any] = None,
        kv_engine: Optional[PrefillKVProtocol] = None,
        rank_sync: Optional[PrefillRankSyncProtocol] = None,
        obs: Optional[PrefillObservabilityProtocol] = None,
        weight_passes: Optional[Any] = None,
        cross_transport: Optional[PrefillTransportProtocol] = None,
        model_binder: Optional[PrefillModelStateBinder] = None,
    ) -> None:
        self._config = config if config is not None else PrefillDeploymentConfig()
        self._prefill_state = prefill_state
        self._kv_state = kv_state
        self._prefix_reuse = prefix_reuse
        self._traj_store = traj_store
        self._seq_table = seq_table
        self._phase_runtime = phase_runtime
        self._rank_ctx = rank_ctx
        self._model = model
        self._parallel_manager = parallel_manager
        self._core_engine = core_engine
        self._engine_config = engine_config
        self._global_batch = global_batch
        self._query_book = query_book
        self._kv_engine = kv_engine
        self._rank_sync = rank_sync
        self._obs = obs
        self._weight_passes = weight_passes
        self._cross_transport = cross_transport
        self._model_binder = model_binder

        self._decode_state: Optional[DecodeRuntimeState] = None
        self._async_dma: Optional[DecodeRoundAsyncChannel] = None
        self._response_queue: Optional[Any] = None
        self._model_context_length: Optional[int] = None
        self._publish_capacity: Optional[Callable[[], None]] = None
        self._select_tokens: Optional[Callable[..., torch.Tensor]] = None
        self._close_prefix_materialization: Optional[Callable[..., None]] = None
        self._new_prefill_temporary_gpu_kv_manager: Optional[Callable[[int, object], object]] = None

    def current_model(self):
        """Return the model active at the time the attention binder runs."""
        return self._model

    def bind_runtime(
        self,
        *,
        config: Any = _RUNTIME_UNSET,
        rank_ctx: Any = _RUNTIME_UNSET,
        model: Any = _RUNTIME_UNSET,
        parallel_manager: Any = _RUNTIME_UNSET,
        core_engine: Any = _RUNTIME_UNSET,
        engine_config: Any = _RUNTIME_UNSET,
        global_batch: Any = _RUNTIME_UNSET,
        query_book: Any = _RUNTIME_UNSET,
        kv_engine: Optional[PrefillKVProtocol] = _RUNTIME_UNSET,
        rank_sync: Optional[PrefillRankSyncProtocol] = _RUNTIME_UNSET,
        obs: Optional[PrefillObservabilityProtocol] = _RUNTIME_UNSET,
        weight_passes: Any = _RUNTIME_UNSET,
        cross_transport: Optional[PrefillTransportProtocol] = _RUNTIME_UNSET,
        model_binder: Any = _RUNTIME_UNSET,
        decode_state: DecodeRuntimeState = _RUNTIME_UNSET,
        async_dma: DecodeRoundAsyncChannel = _RUNTIME_UNSET,
        response_queue: Any = _RUNTIME_UNSET,
        model_context_length: int = _RUNTIME_UNSET,
        publish_capacity: Callable[[], None] = _RUNTIME_UNSET,
        select_tokens: Callable[..., torch.Tensor] = _RUNTIME_UNSET,
        close_prefix_materialization: Callable[..., None] = _RUNTIME_UNSET,
        new_prefill_temporary_gpu_kv_manager: Callable[[int, object], object] = _RUNTIME_UNSET,
    ) -> "PrefillEngine":
        """Bind or refresh runtime collaborators after startup construction."""
        if config is not _RUNTIME_UNSET:
            self._config = (
                config if config is not None else PrefillDeploymentConfig()
            )
        if rank_ctx is not _RUNTIME_UNSET:
            self._rank_ctx = rank_ctx
        if model is not _RUNTIME_UNSET:
            self._model = model
        if parallel_manager is not _RUNTIME_UNSET:
            self._parallel_manager = parallel_manager
        if core_engine is not _RUNTIME_UNSET:
            self._core_engine = core_engine
        if engine_config is not _RUNTIME_UNSET:
            self._engine_config = engine_config
        if global_batch is not _RUNTIME_UNSET:
            self._global_batch = global_batch
        if query_book is not _RUNTIME_UNSET:
            self._query_book = query_book
        if kv_engine is not _RUNTIME_UNSET:
            self._kv_engine = kv_engine
        if rank_sync is not _RUNTIME_UNSET:
            self._rank_sync = rank_sync
        if obs is not _RUNTIME_UNSET:
            self._obs = obs
        if weight_passes is not _RUNTIME_UNSET:
            self._weight_passes = weight_passes
        if cross_transport is not _RUNTIME_UNSET:
            self._cross_transport = cross_transport
        if model_binder is not _RUNTIME_UNSET:
            self._model_binder = model_binder
        if decode_state is not _RUNTIME_UNSET:
            self._decode_state = decode_state
        if async_dma is not _RUNTIME_UNSET:
            self._async_dma = async_dma
        if response_queue is not _RUNTIME_UNSET:
            self._response_queue = response_queue
        if model_context_length is not _RUNTIME_UNSET:
            self._model_context_length = model_context_length
        if publish_capacity is not _RUNTIME_UNSET:
            self._publish_capacity = publish_capacity
        if select_tokens is not _RUNTIME_UNSET:
            self._select_tokens = select_tokens
        if close_prefix_materialization is not _RUNTIME_UNSET:
            self._close_prefix_materialization = close_prefix_materialization
        if new_prefill_temporary_gpu_kv_manager is not _RUNTIME_UNSET:
            self._new_prefill_temporary_gpu_kv_manager = new_prefill_temporary_gpu_kv_manager
        return self

    # ---- Bound owner accessors and require guards --------------------------

    @property
    def config(self) -> PrefillDeploymentConfig:
        return self._config

    @property
    def prefill_state(self) -> Optional[PrefillRuntimeState]:
        return self._prefill_state

    @property
    def kv_state(self) -> Optional[KVCapacityState]:
        return self._kv_state

    @property
    def prefix_reuse(self) -> Optional[PrefixReuseState]:
        return self._prefix_reuse

    @property
    def traj_store(self) -> Optional[TrajectoryStore]:
        return self._traj_store

    @property
    def seq_table(self) -> Optional[SequenceTable]:
        return self._seq_table

    @property
    def phase_runtime(self) -> Optional[PhaseRuntime]:
        return self._phase_runtime

    def _require_prefill_state(self) -> PrefillRuntimeState:
        if self._prefill_state is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound PrefillRuntimeState "
                "(pass prefill_state=... to PrefillEngine(...))"
            )
        return self._prefill_state

    def _require_prefix_reuse(self) -> PrefixReuseState:
        if self._prefix_reuse is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound PrefixReuseState "
                "(pass prefix_reuse=... to PrefillEngine(...))"
            )
        return self._prefix_reuse

    def _require_traj_store(self) -> TrajectoryStore:
        if self._traj_store is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound TrajectoryStore "
                "(pass traj_store=... to PrefillEngine(...))"
            )
        return self._traj_store

    def _require_seq_table(self) -> SequenceTable:
        if self._seq_table is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound SequenceTable "
                "(pass seq_table=... to PrefillEngine(...))"
            )
        return self._seq_table

    def _require_phase_runtime(self) -> PhaseRuntime:
        if self._phase_runtime is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound PhaseRuntime "
                "(pass phase_runtime=... to PrefillEngine(...))"
            )
        return self._phase_runtime

    def _require_rank_ctx(self) -> Any:
        if self._rank_ctx is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound RankContext "
                "(pass rank_ctx=... to PrefillEngine(...) or bind_runtime(...))"
            )
        return self._rank_ctx

    def _require_model_binder(self) -> PrefillModelStateBinder:
        if self._model_binder is None:
            raise RuntimeError(
                "PrefillEngine operation requires a bound PrefillModelStateBinder "
                "(pass model_binder=... to PrefillEngine(...) or bind_runtime(...))"
            )
        return self._model_binder

    # ---- Engine-local helpers ----------------------------------------------

    def _rank(self) -> int:
        return int(self._require_rank_ctx().rank)

    def _local_rank(self) -> int:
        return int(self._require_rank_ctx().local_rank)

    def _world_size(self) -> int:
        return int(self._require_rank_ctx().world_size)

    def _attn_group_size(self, attn_group_size: Optional[int] = None) -> int:
        if attn_group_size is not None:
            return int(attn_group_size)
        if self._rank_ctx is not None:
            return int(
                getattr(
                    self._rank_ctx,
                    "prefill_group_size",
                    self._rank_ctx.decode_group_size,
                )
            )
        return 1

    @staticmethod
    def _debug_flag_enabled(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return False

    def _phase_prefill_debug(self) -> dict:
        if self._phase_runtime is None:
            return {}
        return self._phase_runtime.phase_prefill_debug or {}

    def _prefill_profile_debug_key(self) -> Optional[str]:
        fn = getattr(self._parallel_manager, "prefill_profile_debug_key", None)
        return None if fn is None else fn()

    def _prefill_lmhead_fp32_debug_key(self) -> Optional[str]:
        fn = getattr(self._parallel_manager, "prefill_lmhead_fp32_debug_key", None)
        return None if fn is None else fn()

    def _prefix_materialization_kv_config(self, full_seq_lengths: List[int]):
        """The temporary GPU KV config of one prefix-hit micro-batch."""
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
        )
        from batchgen.prefix_reuse.materialization import (
            temporary_gpu_kv_config,
        )

        return temporary_gpu_kv_config(
            build_gpu_kv_config(
                self._config.huggingface_ckpt_name, full_seq_lengths, kv_dtype=self._config.kv_dtype,
            ),
            full_seq_lengths,
        )

    def _host_view_is_dual(
        self, host_view_is_dual: Optional[Callable[[], bool]] = None
    ) -> bool:
        if host_view_is_dual is not None:
            return bool(host_view_is_dual())
        view = (
            self._kv_state.host_paged_kv_worker_view
            if self._kv_state is not None
            and self._kv_state.host_paged_kv_worker_view is not None
            else getattr(self._core_engine, "host_paged_kv_worker_view", None)
        )
        return callable(getattr(view, "views_by_group", None))

    def _resolve_host_views_by_group(
        self, host_views_by_group: Optional[Callable[[], dict]] = None
    ) -> dict:
        if host_views_by_group is not None:
            return host_views_by_group()
        view = (
            self._kv_state.host_paged_kv_worker_view
            if self._kv_state is not None
            and self._kv_state.host_paged_kv_worker_view is not None
            else getattr(self._core_engine, "host_paged_kv_worker_view", None)
        )
        views = view.views_by_group() if callable(getattr(view, "views_by_group", None)) else {0: view}
        prefix_runtime = (
            None
            if self._prefix_reuse is None
            else self._prefix_reuse.prefix_cache_runtime_config
        )
        if prefix_runtime is not None and len(prefix_runtime.group_specs) != len(views):
            raise RuntimeError(
                "prefix cache groups do not match the Host KV regions: "
                f"groups={len(prefix_runtime.group_specs)}, views={len(views)}"
            )
        return views

    def _trajectory_tokens(
        self,
        seq,
        *,
        start: int = 0,
        length: Optional[int] = None,
        dtype: torch.dtype = torch.int32,
    ) -> torch.Tensor:
        """Materialize a trajectory span; no persistent storage view escapes."""
        traj = self._require_traj_store()
        if traj.trajectory_book is None:
            raise RuntimeError("unified trajectory pool is not initialized")
        if dtype not in (torch.int32, torch.int64):
            raise ValueError(f"unsupported trajectory dtype: {dtype}")
        slot = traj.slot_for(seq.uuid)
        valid = traj.metadata(slot).token_length
        if length is None:
            length = valid - start
        # QueryBook holds the shared compact trajectory. Preserve the native
        # processor prompt and append only generated history on re-entry.
        prompt = getattr(seq, "multimodal_input_ids", None)
        if prompt is not None and dtype == torch.int64 and start < prompt.numel():
            prefix = prompt[start:start + length]
            if prefix.numel() == length:
                return prefix.clone()
            history = torch.empty(length - prefix.numel(), dtype=torch.int32)
            traj.copy_span_to(slot, history, start=prompt.numel(), length=history.numel())
            return torch.cat((prefix, history.long()))
        out = torch.empty(int(length), dtype=torch.int32)
        traj.copy_span_to(slot, out, start=int(start), length=int(length))
        if dtype == torch.int32:
            return out
        return out.long()

    def _trajectory_commit_requested(self, seqs) -> bool:
        return bool(
            self._require_traj_store().commit_requested(self._phase_prefill_debug())
        )

    # ---- Micro-batch planning & pure readers -------------------------------

    def _plan_prefill_micro_batches(
        self,
        seq_lengths: List[int],
        full_seq_lengths: List[int],
        compute_cached_tokens: List[int],
        *,
        token_cap: int,
        attn_group_size: Optional[int] = None,
        prefix_materialization_kv_config: Optional[Callable] = None,
    ) -> Tuple[List[Tuple[int, int]], int, bool]:
        """Build the one authoritative prepacked-forward plan for local rows.

        ``seq_lengths`` are the computed (suffix) lengths the forward packs;
        ``full_seq_lengths`` the prompt lengths. A micro-batch holding a
        prefix hit materializes temporary GPU KV for every member's full
        length, so its pages are capped by the prefill-phase prefix KV budget
        (``_measure_prefill_prefix_kv_budget``) and the micro-batch splits
        until the transient fits.
        """
        use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"
        # build_prefill_micro_batches already isolates every sequence with
        # seq_len > token_cap in its own 1-sequence micro-batch while still
        # packing shorter prompts (<= token_cap) together, avoiding asymmetric
        # pass inflation on ranks that carry one long prompt alongside short ones.
        single_sequence_only = False and (self._parallel_manager is not None)
        prefix_hits = [int(tokens) > 0 for tokens in compute_cached_tokens]
        kv_pages = [0] * len(prefix_hits)
        kv_page_cap = 0
        if any(prefix_hits):
            from batchgen.prefix_reuse.materialization import (
                gpu_kv_page_bytes,
                temporary_kv_pages,
            )

            budget = self._require_prefill_state().prefix_kv_budget_bytes
            if budget is None:
                raise RuntimeError(
                    "prefix-hit prefill has no prefill-phase prefix KV budget: "
                    "the model planner sets no prefill_prefix_pool_workspace_bytes"
                    ", so the temporary full-length KV cannot be bounded"
                )
            if self._attn_group_size(attn_group_size) != 1:
                raise RuntimeError(
                    "prefix-hit prefill splits micro-batches by a rank-local "
                    "budget, which a serve group of attn_tp_size>1 cannot share"
                )
            kv_config_fn = (
                self._prefix_materialization_kv_config
                if prefix_materialization_kv_config is None
                else prefix_materialization_kv_config
            )
            page_config = kv_config_fn([1])
            kv_pages = [
                temporary_kv_pages(length, page_config.page_size_tokens)
                for length in full_seq_lengths
            ]
            kv_page_cap = budget // gpu_kv_page_bytes(page_config)
        micro_batches, l2_cap = build_prefill_micro_batches(
            seq_lengths,
            token_cap,
            l2_balance=use_l2,
            single_sequence_only=single_sequence_only,
            prefix_hits=prefix_hits,
            kv_pages=kv_pages,
            kv_page_cap=kv_page_cap,
        )
        return micro_batches, l2_cap, single_sequence_only

    def _prefill_model_pass_count(
        self,
        batch: List[int],
        *,
        token_cap: int = 0,
        attn_group_size: Optional[int] = None,
        prefix_materialization_kv_config: Optional[Callable] = None,
    ) -> int:
        """Return the number of complete model forwards local prefill will run."""
        if not batch:
            return 0
        pool_wave = self._require_prefill_state().pool_wave
        if pool_wave is not None:
            # A pool wave runs one forward per planned chunk, not one per
            # micro-batch of whole prompts: a chunk packs pooled segments and
            # tails. The plan is identical on every rank of the serve group, so
            # the pass counts the transport padding aligns against agree.
            return len(pool_wave.plan.chunks)
        if not self._config.enable_prepack:
            micro_batch_size = (
                self._engine_config.Module_Batching_Config
                .MoE_prefill_micro_batch_size
            )
            return math.ceil(len(batch) / micro_batch_size)

        # The same inputs prefill_prepacked plans with: computed (suffix)
        # lengths, prompt lengths and the attached prefix of each row.
        local_to_uuid = self._require_seq_table().local_to_uuid
        prefix_states = self._require_prefix_reuse().prefix_sequence_states
        full_seq_lengths = []
        compute_cached_tokens = []
        for local_idx in batch:
            seq = self._global_batch.get_sequence(local_to_uuid[local_idx])
            prefix_state = prefix_states.get(seq.global_idx)
            full_seq_lengths.append(seq.prompt_length)
            compute_cached_tokens.append(
                prefix_state.compute_cached_tokens
                if prefix_state is not None
                else 0
            )
        micro_batches, _, _ = self._plan_prefill_micro_batches(
            [
                full - cached
                for full, cached in zip(full_seq_lengths, compute_cached_tokens)
            ],
            full_seq_lengths,
            compute_cached_tokens,
            token_cap=token_cap,
            attn_group_size=attn_group_size,
            prefix_materialization_kv_config=prefix_materialization_kv_config,
        )
        return len(micro_batches)

    def _prefill_prefix_pool_enabled(
        self, *, attn_group_size: Optional[int] = None
    ) -> bool:
        """In-wave prefix pool: prefix caching on, planner workspace set, pure DP prefill."""
        workspace = (
            self._engine_config.Module_Batching_Config
            .prefill_prefix_pool_workspace_bytes
        )
        if not self._config.enable_prefix_cache:
            return False
        from batchgen.prefix_reuse.config import PrefixKVGroupSemantic

        prefix_runtime = self._require_prefix_reuse().prefix_cache_runtime_config
        if any(
            spec.semantic is not PrefixKVGroupSemantic.FULL_KV
            for spec in prefix_runtime.group_specs
        ) and (workspace <= 0 or self._config.prefix_integrity):
            # Only the pool path serves MLA-latent prefix reuse;
            # the cross-wave materialization path handles one full-K/V group.
            raise RuntimeError(
                "MLA-latent prefix reuse needs the prefill prefix pool, but this "
                "model's planner sets no pool workspace or the integrity check is on"
            )
        if workspace <= 0 or self._config.prefix_integrity:
            return False
        resident_ep_safe_fn = getattr(
            self._parallel_manager, "supports_resident_ep_pool_prefill", None
        )
        resident_ep_safe = (
            resident_ep_safe_fn is not None and bool(resident_ep_safe_fn())
        )
        group_size = self._attn_group_size(attn_group_size)
        if (
            hasattr(self._parallel_manager, "prefill_uses_resident_ep")
            and self._parallel_manager.prefill_uses_resident_ep()
            and not (resident_ep_safe and self._pool_prefill_group_safe())
        ) or (
            group_size != 1
            and not self._pool_prefill_group_safe()
        ):
            raise RuntimeError(
                "the prefill prefix pool runs per DP rank; this model's prefill "
                "joins cross-rank collectives without declaring group-safe pool prefill"
            )
        return True

    def _pool_prefill_group_safe(self) -> bool:
        """Whether the PSM plans ONE identical pool wave per serve group (G>1).

        At G>1 a sequence is replicated onto all G ranks of its serve group and
        every one of them prefills it, so the pool is safe only when the whole
        group runs the same chunks in the same order — the per-layer collectives
        then still pair up. The PSM declares that; the resident-EP refusal above
        stands either way, since those passes join EP-world collectives.
        """
        declares = getattr(
            self._parallel_manager, "supports_group_pool_prefill", None
        )
        return declares is not None and bool(declares())

    def _prefill_pool_group(self, *, attn_group_size: Optional[int] = None):
        """The process group a pool wave must be identical over; None at G==1."""
        rank_ctx = getattr(self, "_rank_ctx", None)
        if rank_ctx is not None and getattr(rank_ctx, "cross_group_prefill", False):
            if int(rank_ctx.prefill_group_size) <= 1:
                return None
            group = getattr(self._parallel_manager, "prefill_attn_tp_group", None)
            if group is None:
                group = getattr(self._parallel_manager, "attn_tp_group", None)
            if group is None:
                raise RuntimeError(
                    "the prefill prefix pool at prefill_group_size>1 needs the prefill "
                    "attention TP process group"
                )
            return group
        if self._attn_group_size(attn_group_size) <= 1:
            return None
        group = getattr(self._parallel_manager, "attn_tp_group", None)
        if group is None:
            raise RuntimeError(
                "the prefill prefix pool at attn_tp_size>1 needs the attention "
                "TP process group to plan one wave per serve group"
            )
        return group

    def _prefill_pool_free_state_slots(self) -> int:
        """Free recurrent-state slots, or -1 when the model keeps no such state.

        A pooled segment runs as a row of its own under a pseudo sequence id, so
        it holds one slot for the whole wave on top of the wave's sequences.
        """
        traj = self._require_traj_store()
        provider = getattr(traj, "prefill_kda_state_manager", None)
        manager = provider() if provider is not None else traj.kda_state_manager()
        if manager is None:
            return -1
        return int(manager.get_stats().num_free_state_items)

    def _next_pool_segment_sid(self) -> int:
        """Negative Host sequence ids, rank-strided so no two ranks collide."""
        return self._require_prefix_reuse().next_pool_segment_sid()

    def _prefix_rank_packing_mode(
        self, seqs=None, *, mode: Optional[str] = None
    ) -> bool:
        """True when this batch runs the predicted-time wave packer.

        The packer is the default assignment for a pool-served wave: it is the
        arm that gives a prefix family one group's pool and balances the groups
        by predicted prefill seconds, so leaving it off by default would make
        every ordinary wave pay for a straggler the scheduler can see coming.
        A server asks for the arrival-order assignment back with the launch
        parameter ``--prefix-rank-assignment-mode global_idx``, which is what
        the A/B arms use; it holds for every wave of the server.
        """
        resolved = self._config.prefix_rank_assignment_mode if mode is None else mode
        if resolved not in ("packing_v2", "global_idx"):
            raise ValueError(
                "--prefix-rank-assignment-mode must be "
                f"'packing_v2' or 'global_idx', got {resolved!r}"
            )
        return resolved == "packing_v2"

    def _prefix_rank_cost_profile_disabled(
        self, seqs=None, *, value: Optional[str] = None
    ) -> bool:
        """The launch parameter ``--prefix-rank-cost-profile off``.

        Scoring the packer's targets by predicted seconds and balancing their
        computed tokens are the two arms of the packing comparison. The arm is
        a property of the server: every rank of every group reads the same
        launch value, so the packing stays replicated.
        """
        resolved = self._config.prefix_rank_cost_profile if value is None else value
        if resolved not in ("on", "off"):
            raise ValueError(
                f"--prefix-rank-cost-profile must be 'on' or 'off', got {resolved!r}"
            )
        return resolved == "off"

    def _cached_prefix_rank_cost_profile(
        self, disabled: bool = False, *, attn_group_size: Optional[int] = None
    ) -> object:
        """This deployment's prefill executor cost profile, looked up once.

        Model, device properties and parallel layout are deployment constants,
        so every packer call site shares one lookup. ``None`` is a valid result:
        no profile matches, and the packer then balances computed tokens. A
        profile scores one serve group, so it is keyed by the group size too.

        Every rank must resolve the same profile, or ranks pack differently.
        Device 0 stands for the node, not this rank's own device, and
        cross-node GPU homogeneity is a deployment precondition that the launch
        identity gate verifies; no collective is run here. Each rank logs what
        it resolved, so a divergence is visible in the logs.

        The cache lives on ``PrefixReuseState.prefix_rank_cost_profiles`` and is
        keyed by ``bool(disabled)`` so one process can serve both A/B arms.
        """
        prefix_reuse = self._require_prefix_reuse()
        cache = prefix_reuse.prefix_rank_cost_profiles
        key = bool(disabled)
        if key not in cache:
            from batchgen.prefix_reuse.executor_cost import (
                find_executor_cost_profile,
            )

            G = self._attn_group_size(attn_group_size)
            group_size = G if G > 1 else 1
            if key:
                profile = None
            else:
                props = torch.cuda.get_device_properties(0)
                profile = find_executor_cost_profile(
                    self._config.model_name or "",
                    (props.major, props.minor),
                    props.total_memory,
                    self._world_size(),
                    group_size,
                )
            cache[key] = profile
            logging.info(
                "[PREFIX_PACK] rank %d executor cost profile: model=%s "
                "group_size=%d disabled=%d -> %s",
                self._rank(),
                (self._config.model_name or "").lower().rsplit("/", 1)[-1],
                group_size,
                int(key),
                "none"
                if profile is None
                else f"{profile.model}/{profile.machine}/g{profile.group_size}",
            )
        return cache[key]

    def prefix_rank_cost_profile_for_seqs(
        self, seqs=None, *, attn_group_size: Optional[int] = None
    ) -> object:
        """Resolve the cached prefix rank cost profile for ``seqs``."""
        return self._cached_prefix_rank_cost_profile(
            self._prefix_rank_cost_profile_disabled(seqs),
            attn_group_size=attn_group_size,
        )

    def _materialized_prefix_hits(
        self,
        seqs,
        *,
        page_tokens: int,
        group,
        trajectory_commit_requested: Optional[Callable] = None,
        trajectory_tokens: Optional[Callable] = None,
        owns_host_kv: Optional[Callable] = None,
    ):
        """``(hits, confirmed, pages, drops)`` for this wave's trajectory re-entries.

        M3 Slice 3, the plan input. EVERY rank of a serve group must derive
        the SAME hit set BEFORE planning, or two ranks pack different chunks
        of the per-layer collectives that pair them up. So the set is read
        from the MIRRORED session index -- replicated read-only data every
        rank folded from the same gather -- and never from the frontier
        registry, which only the group's host-KV leader holds. At G==1 a rank
        is its own group, and its own live attachments are that same data.

        ``confirmed`` is this rank's vote on whether the mirrored set is still
        true. The index distributes on the prefill-config mirror, so it lags a
        commit by one flag-on pass: a session that has advanced or been evicted
        since would otherwise be materialized from pages nobody holds any more.
        The leader compares the mirrored boundary against the record it is
        holding a reference on; a rank with no opinion votes yes and the group
        reduces with MIN, so one leader's "no" takes the whole group back to
        recomputing.

        ``pages`` maps a hit's wave index to the frontier's resident Host
        pages per KV group -- known only to the leader, which mirrors them to
        the group inside this same pass.

        ``drops`` maps the wave index of every row this pass found a reason
        NOT to plan to that reason, so the plan can decline the row's restore
        by name. Only a rank holding the row's live attachment acts on it.

        The ``attached_tokens < boundary`` veto stays: the frontier record's
        reference pins only its snapshot and registry entry, while the MLA
        pages ``[0, boundary)`` the load reads are kept resident by the row's
        own prefix-cache attachment alone (an eviction under a referenced
        record releases the pages first and only then refuses the record).
        """
        from batchgen.prefix_reuse.wave_plan import MaterializedPrefix

        commit_req_fn = (
            self._trajectory_commit_requested
            if trajectory_commit_requested is None
            else trajectory_commit_requested
        )
        if not commit_req_fn(seqs):
            return [], True, {}, {}
        tokens_fn = (
            self._trajectory_tokens
            if trajectory_tokens is None
            else trajectory_tokens
        )
        owns_host_fn = (
            self._require_rank_ctx().owns_host_kv
            if owns_host_kv is None
            else owns_host_kv
        )
        rank = self._rank()
        prefix_reuse = self._require_prefix_reuse()
        traj = self._require_traj_store()
        digest = prefix_reuse.prefix_cache_runtime_config.namespace_digest
        index = traj.trajectory_session_groups
        hits: List[MaterializedPrefix] = []
        pages: Dict[int, Dict[int, List[int]]] = {}
        drops: Dict[int, str] = {}
        confirmed = True
        unknown = 0
        for position, seq in enumerate(seqs):
            if seq is None:
                continue
            attachment = traj.trajectory_attachments.get(int(seq.global_idx))
            if group is None:
                # Own group: no peer to agree with, so the live record is the
                # only truth there is.
                if attachment is None:
                    unknown += 1
                    continue
                boundary = int(attachment.boundary_tokens)
                entry_group = int(attachment.owning_group_id)
            else:
                entry = (
                    None
                    if index is None
                    else index.resolve(
                        namespace_digest=prefix_namespace(seq, digest),
                        prompt_token_ids=tokens_fn(
                            seq, length=seq.prompt_length
                        ).tolist(),
                    )
                )
                if entry is None:
                    unknown += 1
                    drops[position] = (
                        "the mirrored session index does not place this session"
                    )
                    continue
                boundary = int(entry.boundary_tokens)
                entry_group = int(entry.owning_group_id)
            reason = self._unmaterializable_frontier(
                seq,
                boundary=boundary,
                owning_group_id=entry_group,
                page_tokens=page_tokens,
            )
            if reason is not None:
                logging.info(
                    "[PREFIX_POOL] Rank %s sequence %s continues a frontier at "
                    "%s token(s) the pool cannot materialize (%s); it is "
                    "prefilled in full",
                    rank,
                    int(seq.global_idx),
                    boundary,
                    reason,
                )
                drops[position] = f"the pool cannot materialize it ({reason})"
                continue
            hits.append(MaterializedPrefix(index=position, tokens=boundary))
            if attachment is None:
                if owns_host_fn(seq):
                    # This rank holds the registry the index came from and has
                    # no live record for it: the mirror is stale.
                    logging.warning(
                        "[PREFIX_POOL] Rank %s holds no live frontier for "
                        "sequence %s, which the mirrored session index places "
                        "at boundary %s; the group recomputes this wave",
                        rank,
                        int(seq.global_idx),
                        boundary,
                    )
                    confirmed = False
                continue
            if int(attachment.boundary_tokens) != boundary:
                logging.warning(
                    "[PREFIX_POOL] Rank %s holds sequence %s's frontier at "
                    "boundary %s but the mirrored index says %s; the group "
                    "recomputes this wave",
                    rank,
                    int(seq.global_idx),
                    int(attachment.boundary_tokens),
                    boundary,
                )
                drops[position] = (
                    f"the live frontier is at boundary "
                    f"{int(attachment.boundary_tokens)} but the mirrored index "
                    f"says {boundary}"
                )
                confirmed = False
                continue
            state = prefix_reuse.prefix_sequence_states.get(int(seq.global_idx))
            attached = 0 if state is None else int(state.attached_tokens)
            if attached < boundary:
                logging.warning(
                    "[PREFIX_POOL] Rank %s: sequence %s holds %s attached "
                    "prefix token(s), fewer than the %s-token frontier the "
                    "index advertised; the group recomputes",
                    rank,
                    int(seq.global_idx),
                    attached,
                    boundary,
                )
                drops[position] = (
                    f"its prefix-cache attachment covers {attached} token(s), "
                    f"short of the {boundary}-token frontier it must keep "
                    "resident"
                )
                confirmed = False
                continue
            record_pages = {
                int(group_id): [int(page) for page in page_ids]
                for group_id, page_ids in attachment.record.page_ids_by_group.items()
            }
            if not record_pages:
                logging.warning(
                    "[PREFIX_POOL] Rank %s: sequence %s's frontier record "
                    "names no resident Host page; the group recomputes",
                    rank,
                    int(seq.global_idx),
                )
                drops[position] = "its frontier record names no resident Host page"
                confirmed = False
                continue
            pages[position] = record_pages
        if unknown:
            logging.info(
                "[PREFIX_POOL] Rank %s: %s of %s flag-on sequence(s) continue "
                "no session known to %s; they are prefilled in full",
                rank,
                unknown,
                len(seqs),
                "this rank's live attachments"
                if group is None
                else "the mirrored session index",
            )
        return hits, confirmed, pages, drops

    def _unmaterializable_frontier(
        self, seq, *, boundary: int, owning_group_id: int, page_tokens: int
    ) -> Optional[str]:
        """Why this frontier cannot become a pool segment, or None.

        Each reason is a property of the wave, identical on every rank that
        derived the same hit, so skipping on it keeps the plans identical.
        """
        if boundary <= 0 or boundary % int(page_tokens):
            return "boundary_off_the_page_grid"
        if boundary > int(seq.prompt_length) - 1:
            # The last prompt token must stay private: it produces the logit.
            return "no_private_token_left"
        if int(seq.decode_dp_group or 0) != int(owning_group_id):
            # The snapshot is head-sharded for the owning group, so a
            # sequence serving elsewhere could not restore its state.
            return "serving_group_is_not_the_owning_group"
        return None

    def _plan_prefill_pool_wave(
        self,
        uuids,
        prefix_states,
        *,
        token_cap: int,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
        trajectory_commit_requested: Optional[Callable] = None,
        trajectory_tokens: Optional[Callable] = None,
        owns_host_kv: Optional[Callable] = None,
        budget: Optional[Tuple[int, int]] = None,
    ):
        """Plan this rank's in-wave sharing. CPU-side: the GPU pool is built in
        the prefill phase (``_construct_prefill_pool``), after configure_prefill
        settles the device layout.

        A prompt re-entering after eviction is planned like any other: its
        reconstructed tokens are its prompt. A pooled member's cross-wave
        lookup hit is released and its chain recomputed in-wave; when this
        returns None the wave keeps its lookup hits (the caller releases them
        for a model whose reuse only the pool can serve).

        At G>1 every rank of the serve group runs this over the same sequences
        and must come out with the same plan: the page and state-slot budgets
        are reduced to the group MIN (``dist.all_reduce`` under ``group is not
        None``) and the plan digest is compared inside the group
        (``dist.all_gather`` in ``_check_pool_plan_identical``), so every early
        return and every chunk is group-identical.

        The budget arithmetic implements design clause C7: the pool chunk cap is
        ``max(0, (total_pages - len(prompts)) // 2) * page_tokens``, the planner
        receives ``pool_pages=total_pages - scratch``, and the segment allowance
        is ``max(0, state_slots - len(prompts))``.
        """
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
        )
        from batchgen.prefix_reuse.levels import order_chunk_items_by_level
        from batchgen.prefix_reuse.pool import scratch_pages_bound
        from batchgen.prefix_reuse.wave_plan import (
            plan_wave_prefix_sharing,
            validate_wave_prefix_plan,
        )
        from batchgen.prefix_reuse.wave_runtime import PoolWave

        rank = self._rank()
        prefill_state = self._require_prefill_state()
        prefix_reuse = self._require_prefix_reuse()
        total_pages = prefill_state.pool_page_budget if budget is None else int(budget[0])
        if total_pages is None:
            raise RuntimeError(
                f"Rank {rank}: prefill-phase pool budget must be measured "
                "during startup prefill configuration before wave planning"
            )
        seqs = [self._global_batch.get_sequence(uuid) for uuid in uuids]
        group_size = self._attn_group_size(attn_group_size)
        group = None if budget is not None else self._prefill_pool_group(attn_group_size=group_size)
        tokens_fn = (
            self._trajectory_tokens
            if trajectory_tokens is None
            else trajectory_tokens
        )
        prompts = [
            tokens_fn(seq, length=seq.prompt_length).tolist()
            for seq in seqs
        ]
        page_tokens = int(
            prefix_reuse.prefix_cache_runtime_config.group_specs[0].raw_page_tokens
        )
        geometry = build_gpu_kv_config(
            self._config.huggingface_ckpt_name, [page_tokens], kv_dtype=self._config.kv_dtype,
        )
        with_v, indexer_layers, indexer_dim = self._prefill_pool_layout(
            geometry, host_view_is_dual=host_view_is_dual
        )
        chunk_tokens = token_cap
        state_slots = (
            self._prefill_pool_free_state_slots() if budget is None else int(budget[1])
        )
        hits, hits_confirmed, hit_pages, drops = self._materialized_prefix_hits(
            seqs,
            page_tokens=page_tokens,
            group=group,
            trajectory_commit_requested=trajectory_commit_requested,
            trajectory_tokens=tokens_fn,
            owns_host_kv=owns_host_kv,
        )
        if group is not None:
            budget = torch.tensor(
                [total_pages, state_slots, 1 if hits_confirmed else 0],
                dtype=torch.int64,
                device=self._config.torch_device,
            )
            dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=group)
            total_pages = int(budget[0].item())
            state_slots = int(budget[1].item())
            hits_confirmed = bool(int(budget[2].item()))
        if hits and not hits_confirmed:
            logging.warning(
                "[PREFIX_POOL] Rank %s drops %d materialized prefix(es): the "
                "serve group could not confirm the mirrored frontier set; the "
                "wave recomputes them",
                rank,
                len(hits),
            )
            for hit in hits:
                drops.setdefault(
                    int(hit.index),
                    "the serve group could not confirm the mirrored frontier set",
                )
            hits = []
        pool_chunk_tokens = (
            max(0, (total_pages - len(prompts)) // 2) * page_tokens
        )
        if pool_chunk_tokens < chunk_tokens:
            logging.info(
                "[PREFIX_POOL] Rank %s caps the pool chunk at %d tokens "
                "(cap %d): %d pool pages hold every chunk token",
                rank,
                pool_chunk_tokens,
                chunk_tokens,
                total_pages,
            )
            chunk_tokens = pool_chunk_tokens
        scratch = scratch_pages_bound(
            chunk_tokens,
            max(len(prompt) for prompt in prompts),
            len(prompts),
            page_tokens,
        )
        if total_pages <= scratch:
            logging.info(
                "[PREFIX_POOL] Rank %s wave keeps the existing path: pool %d pages <= scratch %d",
                rank,
                total_pages,
                scratch,
            )
            self._settle_trajectory_restore_plan(
                seqs,
                drops,
                f"the wave is not pooled: pool {total_pages} pages <= scratch "
                f"{scratch}",
            )
            return None
        # A model that declares group-safe pool prefill writes a chunk's KV
        # before attending over it AND runs its recurrent layers level by level,
        # so a whole prefix tree finishes in one forward.
        declares = getattr(
            self._parallel_manager, "supports_group_pool_prefill", None
        )
        level_wise = declares is not None and bool(declares())
        plan_kwargs = dict(
            block_tokens=page_tokens,
            pool_pages=total_pages - scratch,
            chunk_tokens=chunk_tokens,
            # Streamed-expert prefill forwards amortize expert loading across
            # chunks; attention writes the chunk's KV before reading it.
            same_chunk_ancestors=level_wise or not with_v,
            # DSA pool attention gathers every row's prefix indexer keys (bf16
            # plus an FP8 copy, ~384 B each); keep that inside the workspace.
            chunk_keys=None if with_v else 8 * 1024 * 1024,
        )
        if hits and not plan_kwargs["same_chunk_ancestors"]:
            logging.info(
                "[PREFIX_POOL] Rank %s drops %d materialized prefix(es): this "
                "model's pool does not read a segment resident in its own "
                "chunk",
                rank,
                len(hits),
            )
            for hit in hits:
                drops.setdefault(
                    int(hit.index),
                    "this model's pool does not read a segment resident in its "
                    "own chunk",
                )
            hits = []
        if state_slots >= 0:
            plan_kwargs["max_computed_segments"] = max(0, state_slots - len(prompts))
        keys = prompts
        namespaces = []
        if any(digest_bytes(seq) is not None for seq in seqs):
            keys = [planning_tokens(seq, prompt) for seq, prompt in zip(seqs, prompts)]
            base = prefix_reuse.prefix_cache_runtime_config.namespace_digest
            namespaces = [prefix_namespace(seq, base) for seq in seqs]
        plan = plan_wave_prefix_sharing(keys, materialized=hits, **plan_kwargs)
        if plan.declined_materialized:
            logging.warning(
                "[PREFIX_POOL] Rank %s plans %d of %d materialized prefix(es); "
                "declined by the planner: %s",
                rank,
                len(hits) - len(plan.declined_materialized),
                len(hits),
                ", ".join(
                    f"sequence {int(seqs[index].global_idx)} ({reason})"
                    for index, reason in plan.declined_materialized
                ),
            )
            for index, reason in plan.declined_materialized:
                drops.setdefault(int(index), f"the wave planner declined it ({reason})")
        if level_wise:
            plan = order_chunk_items_by_level(plan)
        validate_wave_prefix_plan(plan, keys)
        self._check_pool_plan_identical(plan, group, attn_group_size=group_size)
        state_slots_needed = (
            len(plan.segments) - len(plan.materialized_segments) + len(prompts)
        )
        if not plan.segments or 0 <= state_slots < state_slots_needed:
            logging.info(
                "[PREFIX_POOL] Rank %s wave keeps the existing path: %d segments "
                "shared, %d state slots needed, %d free",
                rank,
                len(plan.segments),
                state_slots_needed,
                state_slots,
            )
            self._settle_trajectory_restore_plan(
                seqs,
                drops,
                f"the wave is not pooled: {len(plan.segments)} segment(s), "
                f"{state_slots_needed} state slot(s) needed, {state_slots} free",
            )
            return None
        MIN_IN_WAVE_SAVINGS_RATIO = Fraction(1, 5)
        saved_tokens = plan.prompt_tokens - plan.computed_tokens
        if (
            not plan.materialized_segments
            and saved_tokens < plan.prompt_tokens * MIN_IN_WAVE_SAVINGS_RATIO
        ):
            reason = (
                "the wave is not pooled: in-wave sharing saves "
                f"{saved_tokens}/{plan.prompt_tokens} prompt tokens, below "
                f"the {float(MIN_IN_WAVE_SAVINGS_RATIO):.0%} minimum"
            )
            logging.info("[PREFIX_POOL] Rank %s %s", rank, reason)
            self._settle_trajectory_restore_plan(seqs, drops, reason)
            return None
        wave = PoolWave(
            plan=plan,
            prompts=prompts,
            namespaces=namespaces,
            uuids=list(uuids),
            global_ids=[seq.global_idx for seq in seqs],
            page_tokens=page_tokens,
            total_pages=total_pages,
            scratch_pages=scratch,
        )
        for segment_id in sorted(wave.materialized):
            members = plan.segments[segment_id].members
            source = next(
                (hit_pages[index] for index in members if index in hit_pages),
                None,
            )
            if source is None:
                # A follower holds no record: the leader mirrors these pages
                # inside this same pass, before the forward reads them.
                continue
            wave.bind_materialized_host_pages(segment_id, source)
        restore_boundaries = {
            index: wave.chain_tokens(index)
            for segment_id in wave.materialized
            for index in plan.segments[segment_id].members
        }
        self._replace_prefix_lookup_hits(
            seqs,
            prefix_states,
            [wave.chain_tokens(index) for index in range(len(seqs))],
            retain=frozenset(restore_boundaries),
            restore_boundaries=restore_boundaries,
        )
        self._settle_trajectory_restore_plan(
            seqs, drops, "the wave plan does not materialize its frontier"
        )
        logging.info(
            "[PREFIX_POOL] Rank %s planned wave: %d prompts (%d -> %d tokens, "
            "%d segments, %d materialized, %d chunks, peak %d/%d pages, "
            "threshold %d, chunk_tokens %d, layout with_v=%s idx_layers=%d "
            "idx_dim=%d, psm_layout=%s)",
            rank,
            len(prompts),
            plan.prompt_tokens,
            plan.computed_tokens,
            len(plan.segments),
            len(wave.materialized),
            len(plan.chunks),
            plan.peak_pool_pages,
            total_pages,
            plan.threshold,
            chunk_tokens,
            with_v,
            len(indexer_layers),
            indexer_dim,
            bool(self._prefill_pool_psm_layout()),
        )
        return wave

    # ---- Pool layout, budget, construction, and materialization ------------

    def _prefill_pool_psm_layout(self):
        """The PSM's pool-geometry override, or None to use the Host geometry.

        A model whose pool holds expanded per-head K and V tensors rather than
        compressed latents takes its pool geometry from the PSM; the Host
        geometry is the pool's only while prefill attention reads exactly what
        the Host stores.
        """
        layout = getattr(self._parallel_manager, "prefill_pool_layout", None)
        return layout() if layout is not None else None

    def _prefill_pool_page_dims(self, geometry) -> tuple:
        """(layers, heads, k_head_dim, v_head_dim) of one pool page row."""
        layout = self._prefill_pool_psm_layout()
        if layout:
            return (
                int(layout["num_layers"]),
                int(layout["num_kv_heads"]),
                int(layout["k_head_dim"]),
                int(layout["v_head_dim"]),
            )
        return (
            geometry.num_layers,
            geometry.num_k_heads,
            geometry.k_head_dim,
            geometry.k_head_dim,
        )

    def _prefill_pool_page_bytes(
        self, *, host_view_is_dual: Optional[Callable[[], bool]] = None
    ) -> int:
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
        )

        prefix_runtime = self._require_prefix_reuse().prefix_cache_runtime_config
        page_tokens = int(prefix_runtime.group_specs[0].raw_page_tokens)
        geometry = build_gpu_kv_config(
            self._config.huggingface_ckpt_name, [page_tokens], kv_dtype=self._config.kv_dtype,
        )
        dtype = getattr(geometry, "prefill_pool_dtype", None) or geometry.kv_dtype
        element = torch.empty((), dtype=dtype).element_size()
        with_v, indexer_layers, indexer_dim = self._prefill_pool_layout(
            geometry, host_view_is_dual=host_view_is_dual
        )
        layers, heads, k_head_dim, v_head_dim = self._prefill_pool_page_dims(
            geometry
        )
        return (
            layers
            * page_tokens
            * heads
            * (k_head_dim + (v_head_dim if with_v else 0))
            + len(indexer_layers) * page_tokens * indexer_dim
        ) * element

    def _measure_prefill_prefix_kv_budget(
        self,
        *,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Measure the prefill-phase prefix KV budget in place on ``PrefillRuntimeState``.

        Runs after every configure_prefill while prefix caching is on; the
        device layout at that point is a deployment constant, so the
        measurement is stable.

        The device synchronize sits between the pool predicate and the cache
        release so the free-memory read reflects retired GPU work.
        """
        from batchgen.prefix_reuse.pool import pool_pages_from_budget

        prefill_state = self._require_prefill_state()
        rank = self._rank()
        local_rank = self._local_rank()
        pool_enabled = self._prefill_prefix_pool_enabled(
            attn_group_size=attn_group_size
        )
        torch.cuda.synchronize(self._config.torch_device)
        torch.cuda.empty_cache()
        free_bytes, _ = torch.cuda.mem_get_info(local_rank)
        batching = self._engine_config.Module_Batching_Config
        workspace = int(batching.prefill_prefix_pool_workspace_bytes)
        kv_budget = max(0, free_bytes - workspace) if workspace > 0 else None
        if kv_budget != prefill_state.prefix_kv_budget_bytes:
            logging.info(
                "[PREFIX_KV] Rank %s prefill-phase prefix KV budget: %s B "
                "(%d B free, %d B workspace, was %s)",
                rank,
                kv_budget,
                free_bytes,
                workspace,
                prefill_state.prefix_kv_budget_bytes,
            )
        prefill_state.update_pool_state(prefix_kv_budget_bytes=kv_budget)
        if not pool_enabled:
            return
        budget = pool_pages_from_budget(
            free_bytes,
            workspace,
            self._prefill_pool_page_bytes(host_view_is_dual=host_view_is_dual),
        )
        previous = prefill_state.pool_page_budget
        pool_state_slots = None
        rank_ctx = getattr(self, "_rank_ctx", None)
        if rank_ctx is not None and getattr(rank_ctx, "cross_group_prefill", False):
            traj = self._require_traj_store()
            provider = getattr(
                self._parallel_manager,
                "get_prefill_kda_state_manager",
                traj.prefill_kda_state_manager,
            )
            manager = provider()
            if manager is None and traj.kda_record_store is not None:
                raise RuntimeError("no live prefill KDA pool at prefill phase entry")
            pool_state_slots = (
                -1 if manager is None else int(manager.get_stats().num_free_state_items)
            )
        prefill_state.update_pool_state(
            pool_page_budget=budget,
            **(
                {"pool_state_slots": pool_state_slots}
                if pool_state_slots is not None
                else {}
            ),
        )
        if previous is None or previous != budget:
            logging.info(
                "[PREFIX_POOL] Rank %s prefill-phase pool budget: %d pages "
                "(%d B free, %d B workspace, was %s)",
                rank,
                budget,
                free_bytes,
                int(batching.prefill_prefix_pool_workspace_bytes),
                previous,
            )

    def _construct_prefill_pool(
        self,
        wave,
        *,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
        debug_flag_enabled: Optional[Callable[[object], bool]] = None,
    ) -> tuple:
        """Build the planned wave's GPU pool and executor in the prefill phase.

        The budget reduction is a group collective under ``group is not None``
        (G>1), between the tensor that carries this rank's budget and the first
        read of the reduced value.  Records ``pool_base`` directly on
        ``PrefillRuntimeState`` and returns it.
        """
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
        )
        from batchgen.prefix_reuse.executor import PoolChunkExecutor
        from batchgen.prefix_reuse.pool import PrefillPrefixPool

        prefill_state = self._require_prefill_state()
        rank = self._rank()
        local_rank = self._local_rank()
        budget = prefill_state.pool_page_budget
        group = self._prefill_pool_group(attn_group_size=attn_group_size)
        if group is not None:
            reduced = torch.tensor(
                [-1 if budget is None else int(budget)],
                dtype=torch.int64,
                device=self._config.torch_device,
            )
            dist.all_reduce(reduced, op=dist.ReduceOp.MIN, group=group)
            budget = None if int(reduced.item()) < 0 else int(reduced.item())
        required = wave.plan.peak_pool_pages + wave.scratch_pages
        if budget is not None and budget < required:
            raise RuntimeError(
                f"Rank {rank}: prefill pool budget shrank to {budget} "
                f"pages below the required {required} (peak "
                f"{wave.plan.peak_pool_pages} + scratch {wave.scratch_pages})"
            )
        if wave.total_pages < required:
            raise RuntimeError(
                f"Rank {rank}: planned prefill pool budget is "
                f"{wave.total_pages} pages below the required {required} "
                f"(peak {wave.plan.peak_pool_pages} + scratch {wave.scratch_pages})"
            )

        geometry_page_bytes = self._prefill_pool_page_bytes(
            host_view_is_dual=host_view_is_dual
        )
        geometry = build_gpu_kv_config(
            self._config.huggingface_ckpt_name, [wave.page_tokens], kv_dtype=self._config.kv_dtype,
        )
        with_v, indexer_layers, indexer_dim = self._prefill_pool_layout(
            geometry, host_view_is_dual=host_view_is_dual
        )
        pool_layers, pool_heads, k_head_dim, v_head_dim = (
            self._prefill_pool_page_dims(geometry)
        )
        pool = PrefillPrefixPool(
            num_layers=pool_layers,
            num_pages=required,
            page_tokens=wave.page_tokens,
            num_kv_heads=pool_heads,
            head_dim=k_head_dim,
            dtype=getattr(geometry, "prefill_pool_dtype", None) or geometry.kv_dtype,
            device=self._config.torch_device,
            with_v=with_v,
            v_head_dim=v_head_dim,
            indexer_layers=indexer_layers,
            indexer_dim=indexer_dim,
        )
        if pool.page_bytes != geometry_page_bytes:
            raise RuntimeError(
                f"prefix pool page is {pool.page_bytes} B, budget assumed "
                f"{geometry_page_bytes} B"
            )
        wave.pool = pool
        pool.kernel_dump = self._new_pool_kernel_dump_recorder(wave)
        wave.executor = PoolChunkExecutor(
            wave.plan,
            wave.prompts,
            pool,
            pad_poison=self._pool_pad_poison_enabled(
                wave, debug_flag_enabled=debug_flag_enabled
            ),
        )
        free_after, device_total = torch.cuda.mem_get_info(local_rank)
        reserved = torch.cuda.memory_reserved(local_rank)
        pool_base = (
            torch.cuda.memory_allocated(local_rank),
            reserved,
            device_total - free_after - reserved,
        )
        prefill_state.update_pool_state(pool_base=pool_base)
        torch.cuda.reset_peak_memory_stats(local_rank)
        logging.info(
            "[PREFIX_POOL] Rank %s pool up: %d pages (%d B each, %d segments)",
            rank,
            pool.num_pages,
            pool.page_bytes,
            len(wave.plan.segments),
        )
        return pool_base

    def _check_pool_plan_identical(
        self, plan, group, *, attn_group_size: Optional[int] = None
    ) -> None:
        """Raise unless every rank of the serve group planned the same wave.

        Deterministic planning over replicated prompts and a group-MIN budget
        gives one plan per group. A divergence would send two ranks through
        different chunks of the per-layer collectives that pair them up, so it
        is named here instead of deadlocking or corrupting a row later. No-op at
        G==1, where the rank's plan is its own.
        """
        if group is None:
            return
        hasher = hashlib.blake2b(digest_size=7)
        for chunk in plan.chunks:
            for item in chunk.items:
                hasher.update(
                    f"{item.kind}:{item.ref}:{item.token_start}:"
                    f"{item.token_end}:{item.prefix_segments};".encode()
                )
            hasher.update(f"|{chunk.release_after}|".encode())
        digest = torch.tensor(
            [int.from_bytes(hasher.digest(), "little")],
            dtype=torch.int64,
            device=self._config.torch_device,
        )
        group_size = self._attn_group_size(attn_group_size)
        gathered = [torch.zeros_like(digest) for _ in range(group_size)]
        dist.all_gather(gathered, digest, group=group)
        if len({int(item.item()) for item in gathered}) != 1:
            raise RuntimeError(
                f"Rank {self._rank()}: the prefill prefix pool plan diverged inside "
                f"the serve group ({len(plan.chunks)} chunks, "
                f"{len(plan.segments)} segments, digest {int(digest.item())})"
            )

    def _prefill_pool_layout(
        self,
        geometry,
        *,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
    ) -> tuple:
        """(with_v, indexer_layers, indexer_dim) of this model's prefill pool.

        A DSA model (dual Host KV) pools the indexer keys of its full (top-k
        computing) layers next to its attention rows; a non-DSA model pools
        K/V and no index keys. Caches the resolved DSA layout directly on
        ``PrefillRuntimeState.pool_layout_cache``.
        """
        if not self._host_view_is_dual(host_view_is_dual):
            return (True, (), 0)
        prefill_state = self._require_prefill_state()
        psm_layout = self._prefill_pool_psm_layout()
        with_v = bool(psm_layout and int(psm_layout["v_head_dim"]) > 0)
        if self._model is None:
            cached = prefill_state.pool_layout_cache
            if cached is None:
                raise RuntimeError(
                    "DSA prefill pool: layout requested before the first "
                    "prefill measured it"
                )
            return cached
        indexers = {}
        for layer_idx, layer in enumerate(self._model.model.layers):
            attn = getattr(layer.self_attn, "module", layer.self_attn)
            if getattr(attn, "indexer", None) is not None:
                indexers[layer_idx] = attn.indexer
        # Compare against the primary cache's LOGICAL depth, not its physical
        # row count, when a profile maps dense attention rows via
        # logical_to_physical_layer.
        logical_map = getattr(geometry, "logical_to_physical_layer", None)
        kv_depth = len(logical_map) if logical_map else geometry.num_layers
        if not indexers or len(self._model.model.layers) != kv_depth:
            raise RuntimeError(
                "DSA prefill pool: indexer layers do not match the KV geometry "
                f"({len(indexers)} indexer layers, {len(self._model.model.layers)} "
                f"engine layers, KV logical depth {kv_depth})"
            )
        dims = {int(indexer.index_head_dim) for indexer in indexers.values()}
        if len(dims) != 1:
            raise RuntimeError(f"DSA prefill pool: mixed indexer head dims {sorted(dims)}")
        layout = (with_v, tuple(indexers), dims.pop())
        prefill_state.update_pool_state(pool_layout_cache=layout)
        return layout

    def _replace_prefix_lookup_hits(
        self,
        seqs,
        prefix_states,
        chain_tokens,
        retain=frozenset(),
        restore_boundaries=None,
    ) -> None:
        """Release each cross-wave lookup hit; a prompt starts at its chain end.

        A serve-group follower plans the same wave as its leader but holds no
        lookup of its own — the leader owns every coordinator attachment and
        mirrors the state afterwards — so a missing entry is its normal case and
        leaves nothing to release.
        """
        from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

        rank = self._rank()
        prefix_reuse = self._require_prefix_reuse()
        coordinator = prefix_reuse.prefix_cache_coordinator
        restores = restore_boundaries or {}
        for index, (seq, end) in enumerate(zip(seqs, chain_tokens)):
            old = prefix_states.get(seq.global_idx)
            handle = 0 if old is None else int(old.attachment_handle)
            if handle and index not in retain:
                coordinator.release_attachment(handle)
                handle = 0
            restore = int(restores.get(index, 0))
            if restore and restore != int(end):
                raise RuntimeError(
                    f"Rank {rank}: sequence {int(seq.global_idx)} is "
                    f"planned to restore at token {restore} but its compute "
                    f"starts at {int(end)}"
                )
            state = PrefixCacheSequenceState(
                lookup_result=None,
                attached_tokens=end,
                compute_cached_tokens=end,
                commit_attachment_handles=(handle,) if handle else (),
                trajectory_restore_boundary=restore,
            )
            prefix_states[seq.global_idx] = state
            prefix_reuse.install_state(seq.global_idx, state)

    def _settle_trajectory_restore_plan(
        self, seqs, drops, default_reason
    ) -> None:
        """Decline, at plan time, every live attachment the plan does not restore."""
        traj = self._require_traj_store()
        if not traj.trajectory_attachments:
            return
        from batchgen.prefix_reuse.trajectory_restore import DECLINE_NOT_PLANNED

        rank = self._rank()
        prefix_states = self._require_prefix_reuse().prefix_sequence_states
        restorer = traj.trajectory_restorer
        for index, seq in enumerate(seqs):
            if seq is None:
                continue
            global_id = int(seq.global_idx)
            attachment = traj.trajectory_attachments.get(global_id)
            if attachment is None:
                continue
            state = prefix_states.get(global_id)
            planned = 0 if state is None else int(state.trajectory_restore_boundary)
            if planned:
                if planned != int(attachment.boundary_tokens):
                    raise RuntimeError(
                        f"Rank {rank}: sequence {global_id} is planned to "
                        f"restore at token {planned} but its live frontier is "
                        f"at {int(attachment.boundary_tokens)}"
                    )
                continue
            if restorer is None:
                raise RuntimeError(
                    f"Rank {rank}: sequence {global_id} holds a live "
                    "trajectory attachment but this rank has no restorer"
                )
            traj.pop_attachment(global_id)
            restorer.decline(
                attachment,
                reason=DECLINE_NOT_PLANNED,
                detail=f"at plan time: {drops.get(index, default_reason)}",
            )

    def _prefill_pool_segment_host_pages(self) -> int:
        """Host pages this wave allocates for its segments.

        A materialized segment is excluded: its pages are the frontier's,
        already allocated and retained by the wave that computed it.
        """
        prefill_state = self._require_prefill_state()
        group_waves = getattr(prefill_state, "pool_group_waves", None)
        if group_waves:
            return sum(
                sum(seg.tokens for seg in wave.computed_segments()) // wave.page_tokens
                for wave in group_waves.values()
            )
        wave = prefill_state.pool_wave
        if wave is None:
            return 0
        return sum(seg.tokens for seg in wave.computed_segments()) // wave.page_tokens

    def _allocate_prefill_pool_host_pages(self, host_views, prefix_states) -> None:
        """One Host copy per pooled segment; members attach their chain of them."""
        from batchgen.prefix_reuse.wave_runtime import (
            allocate_segment_host_pages,
        )

        prefill_state = self._require_prefill_state()
        group_waves = getattr(prefill_state, "pool_group_waves", None)
        waves = tuple(group_waves.values()) if group_waves else (prefill_state.pool_wave,)
        prefix_reuse = self._require_prefix_reuse()
        for wave in waves:
            if wave is None:
                continue
            allocated = allocate_segment_host_pages(
                wave, host_views, self._next_pool_segment_sid
            )
            expected = sum(seg.tokens for seg in wave.computed_segments()) // wave.page_tokens
            if allocated != expected:
                raise RuntimeError(
                    f"pool segments got {allocated} Host pages, planned {expected}"
                )
            for index, global_id in enumerate(wave.global_ids):
                if not wave.chains[index]:
                    continue
                state = replace(
                    prefix_states[global_id],
                    planned_shared_page_ids={
                        group_id: tuple(pages)
                        for group_id, pages in wave.chain_host_pages(index).items()
                    },
                )
                prefix_states[global_id] = state
                prefix_reuse.install_state(global_id, state)
                sids = tuple(
                    wave.segment_sids[seg]
                    for seg in wave.chains[index]
                    if seg not in wave.materialized
                )
                prefix_reuse.add_pool_member_refs(global_id, sids)

    def _materialized_segment_loader(
        self,
        wave,
        *,
        host_views_by_group: Optional[Callable[[], dict]] = None,
    ):
        """Staging for this wave's loads, or None when it materializes none."""
        if not wave.materialized:
            return None
        from batchgen.kv_cache.host_kv_mananger_config import (
            build_gpu_kv_config,
            build_gpu_kv_config_aux,
        )
        from batchgen.prefix_reuse.pool_materialize import (
            DEFAULT_SLAB_BYTES,
            MaterializedSegmentLoader,
            PageSplitIndexKeyLoader,
        )
        views = self._resolve_host_views_by_group(host_views_by_group)
        if sorted(views) not in ([0], [0, 1]):
            raise RuntimeError(
                "materializing a prefix needs the primary Host KV region "
                "(group 0) alone or beside the DSA indexer region (group 1), "
                f"this model has groups {sorted(views)}"
            )
        geometry = build_gpu_kv_config(
            self._config.huggingface_ckpt_name, [int(wave.page_tokens)], kv_dtype=self._config.kv_dtype,
        )
        primary = MaterializedSegmentLoader(
            worker_view=views[0],
            num_layers=int(geometry.num_layers),
            page_tokens=int(wave.page_tokens),
            latent_dim=int(geometry.num_k_heads) * int(geometry.k_head_dim),
            dtype=geometry.kv_dtype,
            device=self._config.torch_device,
            max_slab_bytes=DEFAULT_SLAB_BYTES,
        )
        loaders = {0: primary}
        if 1 in views:
            aux_geometry = build_gpu_kv_config_aux(
                self._config.huggingface_ckpt_name, [int(wave.page_tokens)]
            )
            if aux_geometry is None:
                raise RuntimeError(
                    "this model has a second Host KV region but no DSA "
                    "indexer profile, so the auxiliary pages cannot be read "
                    "back as index keys"
                )
            expected_aux_layers = (
                len(wave.pool.indexer_row)
                if getattr(wave, "pool", None) is not None
                and getattr(wave.pool, "indexer_row", None)
                else int(geometry.num_layers)
            )
            if int(aux_geometry.num_layers) != expected_aux_layers:
                raise RuntimeError(
                    "the DSA indexer region keeps "
                    f"{int(aux_geometry.num_layers)} row(s) against the "
                    f"expected {expected_aux_layers} pool indexer row(s); a prefix "
                    "load addresses the auxiliary region in pool-row order"
                )
            loaders[1] = PageSplitIndexKeyLoader(
                worker_view=views[1],
                num_layers=int(aux_geometry.num_layers),
                page_tokens=int(wave.page_tokens),
                carrier_bytes=self._prefix_pool_index_key_carrier(aux_geometry),
                slab_pages=primary.slab_pages,
                dtype=getattr(geometry, "prefill_pool_dtype", None) or geometry.kv_dtype,
                device=self._config.torch_device,
            )
        logging.info(
            "[PREFIX_POOL] Rank %s stages %d materialized segment(s) through "
            "%d B of device staging (%d Host page(s) per slab, groups %s)",
            self._rank(),
            len(wave.materialized),
            sum(loader.staging_bytes for loader in loaders.values()),
            primary.slab_pages,
            sorted(loaders),
        )
        return loaders

    def _prefix_pool_index_key_carrier(self, aux_geometry) -> int:
        """Bytes per token in the auxiliary region, scale bytes included."""
        if aux_geometry.kv_dtype is not torch.float8_e4m3fn:
            raise RuntimeError(
                "loading a cached prefix's index keys needs the page-split "
                f"FP8 indexer region, got {aux_geometry.kv_dtype}"
            )
        return int(aux_geometry.k_head_dim)

    def _materialized_pool_index_key_layers(self, pool):
        """The attention layers that materialize INDEX KEYS, in pool-row order."""
        rows = getattr(pool, "indexer_row", None) if pool is not None else None
        if not rows:
            raise RuntimeError(
                "a materialized DSA prefix needs the pool's indexer rows"
            )
        layers = []
        for engine_layer, decoder_layer in enumerate(self._model.model.layers):
            attn = decoder_layer.self_attn
            if not hasattr(attn, "materialize_pool_segment_index_keys"):
                continue
            row = rows.get(engine_layer)
            if row is None:
                raise RuntimeError(
                    f"engine layer {engine_layer} materializes index keys but "
                    "has no prefix-pool indexer row"
                )
            if row != len(layers):
                raise RuntimeError(
                    f"engine layer {engine_layer} is pool indexer row {row} "
                    f"but the {len(layers)}th index-key materializing layer; "
                    "the pool and Host orders must agree for a prefix load"
                )
            layers.append(attn)
        if len(layers) != len(rows):
            raise RuntimeError(
                f"{len(layers)} layer(s) materialize index keys against "
                f"{len(rows)} pool indexer row(s)"
            )
        return layers

    def _load_materialized_segments(
        self,
        wave,
        rows,
        loaders,
        *,
        materialized_pool_layers: Optional[Callable] = None,
    ) -> int:
        """Fill this chunk's loaded segments BEFORE its forward reads them."""
        if not rows.materialized:
            return 0
        rank = self._rank()
        if not loaders:
            raise RuntimeError(
                f"Rank {rank}: this chunk loads "
                f"{len(rows.materialized)} materialized segment(s) with no "
                "staging; the wave was built without a loader"
            )
        layers = (
            self._require_model_binder()._materialized_pool_layers()
            if materialized_pool_layers is None
            else materialized_pool_layers()
        )
        key_layers = (
            self._materialized_pool_index_key_layers(wave.pool)
            if 1 in loaders
            else ()
        )
        loaded = 0
        for stage in rows.materialized:
            pages_by_group = wave.segment_host_pages.get(stage.segment_id)
            if not pages_by_group:
                raise RuntimeError(
                    f"Rank {rank}: materialized segment "
                    f"{stage.segment_id} names no Host page to load from"
                )
            if sorted(pages_by_group) != sorted(loaders):
                raise RuntimeError(
                    f"Rank {rank}: materialized segment "
                    f"{stage.segment_id} names Host pages in groups "
                    f"{sorted(pages_by_group)}, this model loads groups "
                    f"{sorted(loaders)}"
                )
            pages = pages_by_group[0]
            streams = [
                loaders[group].slabs(
                    host_page_ids=pages_by_group[group],
                    tokens=int(stage.tokens),
                )
                for group in sorted(loaders)
            ]
            for slabs in zip(*streams):
                latent_slab = slabs[0]
                window = stage.slots[
                    latent_slab.token_start : latent_slab.token_start
                    + latent_slab.tokens
                ]
                for physical, attn in enumerate(layers):
                    attn.materialize_pool_segment(
                        latent=latent_slab.latent[physical], slots=window
                    )
                for key_slab in slabs[1:]:
                    if (
                        key_slab.token_start != latent_slab.token_start
                        or key_slab.tokens != latent_slab.tokens
                    ):
                        raise RuntimeError(
                            f"Rank {rank}: materialized segment "
                            f"{stage.segment_id} loaded index keys for "
                            f"[{key_slab.token_start}, {key_slab.tokens}) "
                            f"against a latent slab of "
                            f"[{latent_slab.token_start}, "
                            f"{latent_slab.tokens})"
                        )
                    for physical, attn in enumerate(key_layers):
                        attn.materialize_pool_segment_index_keys(
                            index_keys=key_slab.keys[physical], slots=window
                        )
                loaded += int(latent_slab.tokens)
            logging.info(
                "[PREFIX_POOL] Rank %s loaded materialized segment %s: %d "
                "token(s) over %d Host page(s) per region into %d pool "
                "page(s), groups %s",
                rank,
                stage.segment_id,
                int(stage.tokens),
                len(pages),
                len(stage.pages),
                sorted(loaders),
            )
        return loaded

    # ---- Pooled-prefill probes & epilogue ----------------------------------

    def _pool_probe_debug(self, wave):
        """The probe keys this wave armed, or None. Read ONCE per wave."""
        if wave.probe_debug_read:
            return wave.probe_debug
        armed = None
        server_debug = self._phase_prefill_debug()
        if server_debug:
            for key in _POOL_PROBE_DEBUG_KEYS:
                value = server_debug.get(key)
                if value is not None:
                    if armed is None:
                        armed = {}
                    armed[key] = value
        wave.probe_debug = armed
        wave.probe_debug_read = True
        return armed

    def _new_pool_epilogue_tracer(self, wave):
        """Server-level ``debug_state.prefix_pool_epilogue_trace``."""
        debug = self._pool_probe_debug(wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.epilogue_trace import tracer_from_debug
        from batchgen.prefix_reuse.probe_guard import run_probe

        rank = self._rank()
        tracer = run_probe(
            "epilogue_trace.setup",
            lambda: tracer_from_debug(debug, rank=rank, path="pool"),
            rank=rank,
        )
        if tracer is None:
            return None
        logging.info(
            "[EPILOGUE_TRACE] rank=%s armed path=pool: members=%s segments=%s "
            "chunks=%s probe_token=%s",
            rank,
            len(wave.uuids),
            len(wave.plan.segments),
            len(wave.plan.chunks),
            tracer.probe_token,
        )
        return tracer

    def _record_unsharded_epilogue_gather(
        self, tracer, selected, *, num_global_rows
    ) -> None:
        """Hand-write the gather record for a path with NO sharded gather."""
        from batchgen.prefix_reuse.epilogue_trace import record_unsharded_gather
        from batchgen.prefix_reuse.probe_guard import run_probe

        rank = self._rank()
        parallel_manager = self._parallel_manager
        run_probe(
            "epilogue_trace.gather_unsharded",
            lambda: record_unsharded_gather(
                tracer,
                selected,
                num_global_rows=num_global_rows,
                manager=parallel_manager,
            ),
            rank=rank,
        )

    def _new_pool_kernel_dump_recorder(self, wave):
        """Server-level ``debug_state.prefix_pool_dump_kernel_args``."""
        debug = self._pool_probe_debug(wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.kernel_dump import (
            DEBUG_FLAG as _POOL_DUMP_FLAG,
        )
        from batchgen.prefix_reuse.kernel_dump import (
            DUMP_DIR_FLAG as _POOL_DUMP_DIR_FLAG,
        )
        from batchgen.prefix_reuse.kernel_dump import (
            PoolKernelDumpRecorder,
            dump_directory,
            parse_dump_mode,
        )
        from batchgen.prefix_reuse.probe_guard import run_probe

        rank = self._rank()
        mode = run_probe(
            "kernel_dump.setup",
            lambda: parse_dump_mode(debug.get(_POOL_DUMP_FLAG)),
            rank=rank,
        )
        if mode is None:
            return None
        directory = run_probe(
            "kernel_dump.setup",
            lambda: dump_directory(debug.get(_POOL_DUMP_DIR_FLAG), rank),
            rank=rank,
        )
        if directory is None:
            return None
        logging.info(
            "[PREFIX_POOL_KERNEL_DUMP] rank=%s mode=%s dir=%s members=%s "
            "segments=%s page_tokens=%s",
            rank,
            mode,
            directory,
            len(wave.uuids),
            len(wave.plan.segments),
            wave.page_tokens,
        )
        return run_probe(
            "kernel_dump.setup",
            lambda: PoolKernelDumpRecorder(
                rank=rank,
                mode=mode,
                directory=directory,
                page_tokens=wave.page_tokens,
                global_ids=list(wave.global_ids),
            ),
            rank=rank,
        )

    def _pool_pad_poison_enabled(
        self,
        wave,
        *,
        debug_flag_enabled: Optional[Callable[[object], bool]] = None,
    ) -> bool:
        """Server-level ``debug_state.prefix_pool_pad_poison``."""
        debug = self._pool_probe_debug(wave)
        if debug is None:
            return False
        from batchgen.prefix_reuse.executor import PAD_POISON_DEBUG_FLAG

        flag_fn = (
            self._debug_flag_enabled
            if debug_flag_enabled is None
            else debug_flag_enabled
        )
        if not flag_fn(debug.get(PAD_POISON_DEBUG_FLAG)):
            return False
        logging.info(
            "[PREFIX_POOL_PAD_POISON] rank=%s padding each page-table row "
            "with its own last page: members=%s segments=%s",
            self._rank(),
            len(wave.uuids),
            len(wave.plan.segments),
        )
        return True

    def _new_pool_offload_check_recorder(
        self,
        wave,
        *,
        debug_flag_enabled: Optional[Callable[[object], bool]] = None,
    ):
        """Server-level ``debug_state.prefix_pool_offload_check``."""
        debug = self._pool_probe_debug(wave)
        if debug is None:
            return None
        from batchgen.prefix_reuse.offload_check import (
            DEBUG_FLAG as _POOL_OFFLOAD_CHECK_FLAG,
        )
        from batchgen.prefix_reuse.offload_check import (
            PoolOffloadCheckRecorder,
        )

        flag_fn = (
            self._debug_flag_enabled
            if debug_flag_enabled is None
            else debug_flag_enabled
        )
        if not flag_fn(debug.get(_POOL_OFFLOAD_CHECK_FLAG)):
            return None
        rank = self._rank()
        logging.info(
            "[PREFIX_POOL_OFFLOAD_CHECK] rank=%s arming byte-equality check: "
            "members=%s segments=%s page_tokens=%s",
            rank,
            len(wave.uuids),
            len(wave.plan.segments),
            wave.page_tokens,
        )
        from batchgen.prefix_reuse.probe_guard import run_probe

        return run_probe(
            "offload_check.setup",
            lambda: PoolOffloadCheckRecorder(
                rank=rank, page_tokens=wave.page_tokens
            ),
            rank=rank,
        )

    def _finish_prefill_pool_wave(
        self,
        *,
        owns_host_kv: Optional[Callable[[object], bool]] = None,
        host_views_by_group: Optional[Callable[[], dict]] = None,
    ) -> None:
        """After every D2H retired: publish the segments, pin members to them.

        Clears ``PrefillRuntimeState.pool_wave`` directly before publication and
        again in the ``finally`` block.
        """
        prefill_state = self._require_prefill_state()
        group_waves = getattr(prefill_state, "pool_group_waves", None)
        waves = (
            tuple(group_waves.values())
            if group_waves
            else (() if prefill_state.pool_wave is None else (prefill_state.pool_wave,))
        )
        if not waves:
            return
        owns_host_fn = (
            self._require_rank_ctx().owns_host_kv
            if owns_host_kv is None
            else owns_host_kv
        )
        prefill_state.clear_pool_wave()
        from batchgen.prefix_reuse.wave_runtime import (
            attach_pool_members,
            commit_pool_segments,
        )

        prefix_reuse = self._require_prefix_reuse()
        coordinator = prefix_reuse.prefix_cache_coordinator
        runtime = prefix_reuse.prefix_cache_runtime_config
        try:
            for wave in waves:
                if not all(
                    owns_host_fn(self._global_batch.get_sequence(uuid))
                    for uuid in wave.uuids
                ):
                    for view in self._resolve_host_views_by_group(
                        host_views_by_group
                    ).values():
                        view.unregister_sequences(list(wave.segment_sids.values()))
                    continue
                segment_handles = commit_pool_segments(
                    wave,
                    coordinator=coordinator,
                    worker_views_by_group=self._resolve_host_views_by_group(
                        host_views_by_group
                    ),
                    namespace_digest=runtime.namespace_digest,
                    publish_boundary_tokens=runtime.publish_boundary_tokens,
                    max_scan_nodes=runtime.max_nodes,
                )
                computed_fn = getattr(wave, "computed_segments", None)
                attach_kwargs = {}
                if callable(computed_fn):
                    attach_kwargs["segment_handles"] = {
                        seg.segment_id: handle
                        for seg, handle in zip(computed_fn(), segment_handles)
                    }
                try:
                    member_handles = attach_pool_members(
                        wave,
                        coordinator=coordinator,
                        namespace_digest=runtime.namespace_digest,
                        **attach_kwargs,
                    )
                finally:
                    for handle in segment_handles:
                        coordinator.release_attachment(handle)
                for index, handle in member_handles.items():
                    global_id = wave.global_ids[index]
                    prefix_reuse.append_commit_handle(global_id, handle)
        finally:
            prefill_state.clear_pool_wave()

    # ---- Execution paths ---------------------------------------------------

    def _sync_prefill_moe_rank_counts(self, local_token_count: int, *, reason: str) -> int:
        rank_ctx = self._require_rank_ctx()
        return self._rank_sync.sync_prefill_moe_rank_counts(
            rank=rank_ctx.rank,
            world_size=rank_ctx.world_size,
            torch_device=self._config.torch_device,
            parallel_manager=self._parallel_manager,
            local_token_count=local_token_count,
            reason=reason,
            decode_attn_tp_size=rank_ctx.prefill_group_size,
        )

    def _select_prefill_tokens(self, logits, sequences, completion_ctx, attn_group_size):
        return self._select_tokens(
            logits, sequences,
            attn_tp_size=self._attn_group_size(attn_group_size),
            model=self._model,
            rank_ctx=self._rank_ctx,
            phase_runtime=self._phase_runtime,
            parallel_manager=self._parallel_manager,
            decode_state=self._decode_state,
            global_batch=self._global_batch,
            seq_table=self._seq_table,
            completion_ctx=completion_ctx,
        )

    def prefill(
        self,
        batch: list[int],
        *,
        capture_spec_prefill: Optional[Callable] = None,
        feed_watchdog: Callable[[], None],
        completion_ctx: CompletionContext,
        attn_group_size: int,
        trajectory_tokens: Optional[Callable[..., torch.Tensor]] = None,
        streamed_prefill=None,
    ):
        """Handle the padded (non-prepacked) prefill forward for a batch.

        ``batch`` is a list of local sequence indices. Keeps a single
        ``new_tokens.cpu()`` transfer outside the write-back loop before the
        per-row ``.item()`` reads.
        """
        binder = self._require_model_binder()
        binder._bind_prefill_host_views()

        self._parallel_manager.prepare_model_attention_for_phase(self._model, "prefill")

        local_to_uuid = self._require_seq_table().local_to_uuid
        tokens_fn = (
            self._trajectory_tokens
            if trajectory_tokens is None
            else trajectory_tokens
        )
        rank = self._rank()

        batch_seq_lengths = []
        for query_idx in batch:
            uuid = local_to_uuid[query_idx]
            seq = self._global_batch.get_sequence(uuid)
            batch_seq_lengths.append(int(seq.prompt_length))
        batch_max_len = max(batch_seq_lengths)

        padded_input_ids = []
        padded_attention_masks = []
        for query_idx in batch:
            uuid = local_to_uuid[query_idx]
            seq = self._global_batch.get_sequence(uuid)
            prompt_len = seq.prompt_length
            seq_input_ids = tokens_fn(
                seq, length=prompt_len, dtype=torch.int64
            ).view(1, -1)
            seq_len = seq_input_ids.shape[1]

            seq_attention_mask = torch.zeros((1, seq_len), dtype=torch.int64)
            seq_attention_mask[0, :prompt_len] = 1

            if seq_len < batch_max_len:
                pad_len = batch_max_len - seq_len
                seq_input_ids = torch.cat(
                    [
                        seq_input_ids,
                        torch.zeros((1, pad_len), dtype=seq_input_ids.dtype),
                    ],
                    dim=1,
                )
                seq_attention_mask = torch.cat(
                    [
                        seq_attention_mask,
                        torch.zeros((1, pad_len), dtype=seq_attention_mask.dtype),
                    ],
                    dim=1,
                )

            padded_input_ids.append(seq_input_ids)
            padded_attention_masks.append(seq_attention_mask)

        input_ids = torch.cat(padded_input_ids, dim=0)
        attention_masks = torch.cat(padded_attention_masks, dim=0)

        micro_batch_size = (
            self._engine_config.Module_Batching_Config.MoE_prefill_micro_batch_size
        )
        num_prefill_micro_batches = math.ceil(len(batch) / micro_batch_size)
        prefill_micro_batch_input_ids = torch.split(input_ids, micro_batch_size)
        prefill_micro_batch_attention_masks = torch.split(
            attention_masks, micro_batch_size
        )
        if rank == 0:
            logging.info(
                f"Number of prefill micro batches: {num_prefill_micro_batches}"
            )

        cur_batch_start = 0
        output_tokens = []

        with self._weight_passes.scope("prefill"):
            for micro_batch_idx in tqdm(
                range(num_prefill_micro_batches), desc="Prefill Micro Batch"
            ):
                feed_watchdog()
                self._weight_passes.begin(
                    carry=micro_batch_idx + 1 < num_prefill_micro_batches
                )

                with torch.inference_mode():
                    binder._bind_prefill_step_metadata(
                        prefill_micro_batch_attention_masks[micro_batch_idx]
                    )

                    cur_batch_size = prefill_micro_batch_input_ids[
                        micro_batch_idx
                    ].shape[0]
                    cur_batch_local = batch[
                        cur_batch_start : cur_batch_start + cur_batch_size
                    ]

                    binder._bind_prefill_step_batch(cur_batch_local)

                    cur_batch_start += cur_batch_size
                    assert len(cur_batch_local) == cur_batch_size

                    cur_batch_sequences = [
                        self._global_batch.get_sequence(local_to_uuid[local_idx])
                        for local_idx in cur_batch_local
                    ]
                    ids = prefill_micro_batch_input_ids[micro_batch_idx]
                    row_width = ids.shape[1]
                    capture_scope = nullcontext()
                    if capture_spec_prefill is not None:
                        capture_rows = [(local_to_uuid[index], row * row_width,
                                         row * row_width + cur_batch_sequences[row].prompt_length, 0)
                                        for row, index in enumerate(cur_batch_local)]
                        capture_scope = capture_spec_prefill(capture_rows, ids)
                    with capture_scope:
                        forward = self._model
                        if streamed_prefill is not None:
                            from functools import partial
                            forward = partial(
                                streamed_prefill.forward,
                                ids.numel(),
                                forward,
                            )
                        outputs = forward(
                            ids.to(self._config.torch_device, dtype=torch.int64),
                            attention_mask=prefill_micro_batch_attention_masks[micro_batch_idx].to(self._config.torch_device),
                            use_cache=False,
                            **_multimodal_kwargs(
                                cur_batch_sequences, [0] * cur_batch_size,
                                [seq.prompt_length for seq in cur_batch_sequences],
                                self._config.torch_device, padded_width=row_width,
                            ),
                        )
                    new_tokens = self._select_prefill_tokens(
                        outputs.logits[:, -1, :], cur_batch_sequences, completion_ctx, attn_group_size
                    )
                    self._weight_passes.end()
                    output_tokens.append(new_tokens)

        new_tokens = torch.cat(output_tokens, dim=0)

        new_tokens_cpu = new_tokens.cpu()
        self._require_traj_store().append_tokens_for_batch(
            batch, new_tokens_cpu,
            seq_table=self._seq_table, global_batch=self._global_batch,
            rank_ctx=self._rank_ctx, batch_logprobs=self._decode_state.batch_logprobs,
        )
        for i, local_idx in enumerate(batch):
            uuid = local_to_uuid[local_idx]
            seq = self._global_batch.get_sequence(uuid)
            seq.advance_one_token()

            if CompletionHandler.should_stop_at_eos(
                completion_ctx, new_tokens_cpu[i].item(), getattr(seq, "ignore_eos", False)
            ):
                seq.eos_reached = True

        return new_tokens

    def _prefill_model_pass(
        self,
        input_ids: torch.Tensor,
        tail_rows,
        *,
        capture_spec_prefill: Optional[Callable] = None,
        lmhead_fp32: bool,
        trace=None,
        layer_probe=None,
        capture_rows=None,
        streamed_prefill=None,
        **media,
    ):
        scope = capture_spec_prefill(capture_rows, input_ids) if capture_rows is not None else nullcontext()
        forward = self._run_prefill_model_pass
        if streamed_prefill is not None:
            from functools import partial
            forward = partial(streamed_prefill.forward, input_ids.numel(), forward)
        with scope:
            return forward(input_ids, tail_rows, lmhead_fp32=lmhead_fp32,
                           trace=trace, layer_probe=layer_probe, **media)

    def _run_prefill_model_pass(
        self, input_ids, tail_rows, *, lmhead_fp32, trace, layer_probe,
        multimodal_inputs=None, token_types=None,
    ):
        """One prefill model pass: embed -> layers -> depth-mix -> norm ->
        tail gather -> lm_head.

        Shared by ``prefill_prepacked`` (once per micro-batch) and
        ``_prefill_prepacked_pool`` (once per pooled chunk).  Makes no
        host-synchronizing calls.
        """
        model_pass = getattr(self._model, "run_prefill_model_pass", None)
        if multimodal_inputs is not None or token_types is not None:
            if token_types is not None and token_types.shape != input_ids.shape:
                raise ValueError("Packed token types disagree with input_ids")
            if model_pass is None:
                forward = getattr(self._model, "forward_packed", None)
                if forward is None:
                    raise ValueError("Model does not implement multimodal prefill")
                return forward(input_ids, tail_rows, multimodal_inputs=multimodal_inputs, token_types=token_types)
            return model_pass(
                input_ids, tail_rows, layer_probe=layer_probe,
                multimodal_inputs=multimodal_inputs, token_types=token_types,
            )
        if model_pass is not None:
            return model_pass(input_ids, tail_rows, layer_probe=layer_probe)

        prepare_attention = getattr(self._model, "prepare_attention", None)
        if prepare_attention is not None:
            prepare_attention(input_ids)

        # The unsqueeze is a view, so binding only ``hidden_states`` lets the
        # embedding storage free as soon as layer 0 finishes.
        hidden_states = self._model.model.embed_tokens(input_ids).unsqueeze(0)

        # Block Attention Residuals: carry the preallocated per-layer depth-mix
        # residual carrier across the decoder stack when declared by the model.
        use_attn_res = getattr(self._model.model, "use_attn_residuals", False)
        block_residual = None
        if use_attn_res:
            block_residual = self._model.model._new_block_residual(hidden_states)

        for layer_idx, decoder_layer in enumerate(self._model.model.layers):
            if use_attn_res:
                hidden_states, block_residual = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                    block_residual=block_residual,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states,
                    attention_mask=None,
                    position_ids=None,
                    past_key_value=None,
                    output_attentions=False,
                    use_cache=False,
                )
                hidden_states = layer_outputs[0]
            if layer_probe is not None:
                layer_probe(layer_idx, decoder_layer, block_residual)

        # Output depth-mix must run before final RMSNorm.
        if use_attn_res and tail_rows is not None:
            hidden_dim = hidden_states.shape[2]
            batch_sz, seq_sz = hidden_states.shape[:2]
            hidden_states = self._model.model._apply_output_attn_res(
                hidden_states.view(-1, hidden_dim), block_residual
            ).view(batch_sz, seq_sz, hidden_dim)
        if use_attn_res:
            block_residual = None
            self._model.model._release_block_residual()

        if tail_rows is None:
            return None

        gather_last_token_hidden = getattr(
            self._parallel_manager,
            "gather_prefill_last_token_hidden",
            None,
        )
        if gather_last_token_hidden is None:
            last_token_hidden = self._model.model.norm(
                hidden_states[:, tail_rows, :]
            )[0]
            if trace is not None:
                self._record_unsharded_epilogue_gather(
                    trace,
                    last_token_hidden,
                    num_global_rows=int(input_ids.numel()),
                )
        else:
            last_token_hidden = gather_last_token_hidden(
                self._model.model.norm(hidden_states),
                tail_rows,
                int(input_ids.numel()),
                **({"trace": trace} if trace is not None else {}),
            )

        if getattr(self._model.lm_head, "tp_size", 1) > 1:
            logits = self._model.lm_head.forward(last_token_hidden).float()
        elif lmhead_fp32:
            logits = torch.nn.functional.linear(
                last_token_hidden.float(),
                self._model.lm_head.weight.float(),
                self._model.lm_head.bias.float()
                if hasattr(self._model.lm_head, "bias")
                and self._model.lm_head.bias is not None
                else None,
            )
        else:
            logits = torch.nn.functional.linear(
                last_token_hidden,
                self._model.lm_head.weight,
                self._model.lm_head.bias
                if hasattr(self._model.lm_head, "bias")
                and self._model.lm_head.bias is not None
                else None,
            ).float()
        return logits

    def prefill_prepacked(
        self,
        batch: list[int],
        *,
        capture_spec_prefill: Optional[Callable] = None,
        token_cap: int,
        feed_watchdog: Callable[[], None],
        completion_ctx: CompletionContext,
        decode_ctx: DecodePhaseContext,
        prefix_materialization_kv_config: Optional[Callable[[list], object]] = None,
        release_recurrent_state_slots: Optional[Callable[[list], None]] = None,
        trajectory_tokens: Optional[Callable[..., torch.Tensor]] = None,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
        host_views_by_group: Optional[Callable[[], dict]] = None,
        enqueue_kda_prefill_offload: Optional[Callable[[list], object]] = None,
        streamed_prefill=None,
    ):
        """Handle prefill for a batch using prepack optimization.

        Dispatches to ``_prefill_prepacked_pool`` when a pooled wave is planned
        on ``PrefillRuntimeState.pool_wave``.  Keeps the unconditional stream
        synchronize between ``_prefill_forward_host_s`` and
        ``_prefill_forward_gpu_complete_s``.
        """
        binder = self._require_model_binder()
        binder._bind_prefill_host_views()

        prefill_state = self._require_prefill_state()
        if prefill_state.pool_wave is not None:
            _set_pool_kda_prefill_offload(
                prefill_state.pool_wave, enqueue_kda_prefill_offload
            )
            with self._weight_passes.scope("prefill"):
                return self._prefill_prepacked_pool(
                    batch,
                    capture_spec_prefill=capture_spec_prefill,
                    feed_watchdog=feed_watchdog,
                    completion_ctx=completion_ctx,
                    release_recurrent_state_slots=release_recurrent_state_slots,
                    attn_group_size=attn_group_size,
                    host_view_is_dual=host_view_is_dual,
                    host_views_by_group=host_views_by_group,
                    enqueue_kda_prefill_offload=enqueue_kda_prefill_offload,
                    streamed_prefill=streamed_prefill,
                )

        self._parallel_manager.prepare_model_attention_for_phase(self._model, "prefill")

        rank = self._rank()
        world_size = self._world_size()
        device = self._config.torch_device
        local_to_uuid = self._require_seq_table().local_to_uuid
        prefix_reuse = self._require_prefix_reuse()
        prefix_states = prefix_reuse.prefix_sequence_states
        tokens_fn = (
            self._trajectory_tokens
            if trajectory_tokens is None
            else trajectory_tokens
        )
        kv_config_fn = (
            self._prefix_materialization_kv_config
            if prefix_materialization_kv_config is None
            else prefix_materialization_kv_config
        )

        input_ids_list = []
        attention_mask_list = []
        seq_lengths = []
        full_seq_lengths = []
        compute_cached_tokens = []
        attached_tokens = []
        prefix_lookup_results = []

        for query_idx in batch:
            uuid = local_to_uuid[query_idx]
            seq = self._global_batch.get_sequence(uuid)
            L = seq.prompt_length
            prefix_state = prefix_states.get(seq.global_idx)
            compute_cached = (
                prefix_state.compute_cached_tokens
                if prefix_state is not None
                else 0
            )
            attached = (
                prefix_state.attached_tokens
                if prefix_state is not None
                else 0
            )
            query_len = L - compute_cached
            if query_len <= 0:
                raise RuntimeError(
                    "prefix prefill must compute at least one prompt token"
                )
            input_ids = tokens_fn(
                seq, start=compute_cached, length=query_len, dtype=torch.int64
            ).view(1, -1)
            seq_lengths.append(query_len)
            full_seq_lengths.append(L)
            compute_cached_tokens.append(compute_cached)
            attached_tokens.append(attached)
            prefix_lookup_results.append(
                prefix_state.lookup_result if prefix_state is not None else None
            )

            attention_mask = torch.zeros_like(input_ids, dtype=torch.int64)
            attention_mask[0, :query_len] = 1

            input_ids_list.append(input_ids)
            attention_mask_list.append(attention_mask)

        row_capacity = (
            self._engine_config.Module_Batching_Config.prepack_row_capacity
        )
        prepack_meta = prepack_sequences(
            input_ids_list,
            attention_mask_list,
            row_capacity=row_capacity,
            device=device,
        )

        if rank == 0:
            stats = get_prepack_stats(prepack_meta)
            logging.info(
                f"Prepack stats: {stats['num_sequences']} seqs -> {stats['num_packed_rows']} rows, "
                f"padding saved: {stats['padding_saved']} tokens, "
                f"efficiency: {stats['packing_efficiency']:.2%}"
            )

        packed_input_ids_flat = []
        packed_position_ids_flat = []

        for seq_idx in range(prepack_meta.num_original_sequences):
            row_idx, start_pos = prepack_meta.pack_assignment[seq_idx]
            seq_len = prepack_meta.original_seq_lengths[seq_idx]

            seq_input_ids = prepack_meta.packed_input_ids[
                row_idx, start_pos : start_pos + seq_len
            ]
            packed_input_ids_flat.append(seq_input_ids)

            position_start = compute_cached_tokens[seq_idx]
            packed_position_ids_flat.append(
                torch.arange(
                    position_start,
                    position_start + seq_len,
                    device=device,
                )
            )

        packed_input_ids_flat = torch.cat(packed_input_ids_flat, dim=0)
        packed_position_ids_flat = torch.cat(packed_position_ids_flat, dim=0)

        MAX_TOKENS_PER_MICRO_BATCH = token_cap
        num_sequences = prepack_meta.num_original_sequences
        seq_lengths_list = prepack_meta.original_seq_lengths

        # Split into micro-batches bounded by token count and optional L^2 cap;
        # under streamed-SP8 a prompt wider than token_cap stays in its own pass
        # so residual scratch does not co-reside across two ultra-long rows.
        micro_batches, l2_cap, _use_single_sequence_mb = (
            self._plan_prefill_micro_batches(
                seq_lengths_list,
                full_seq_lengths,
                compute_cached_tokens,
                token_cap=token_cap,
                attn_group_size=attn_group_size,
                prefix_materialization_kv_config=kv_config_fn,
            )
        )
        total_tokens_all = sum(seq_lengths_list)
        if (
            hasattr(self._parallel_manager, "prefill_uses_resident_ep")
            and self._parallel_manager.prefill_uses_resident_ep()
        ):
            global_passes = prefill_state.global_passes
            if global_passes is not None and len(micro_batches) > global_passes:
                raise RuntimeError(
                    "resident-EP prefill planned more micro-batches than the "
                    f"aligned global count: {len(micro_batches)} > {global_passes}"
                )

        if rank == 0:
            logging.info(
                f"Prepacked prefill: {len(micro_batches)} micro batches, "
                f"{total_tokens_all:,} total tokens, max {MAX_TOKENS_PER_MICRO_BATCH:,} tokens/batch"
                + (
                    ", single-sequence long-prompt guard"
                    if _use_single_sequence_mb
                    else ""
                )
                + (f", l2_cap={l2_cap:,}" if l2_cap > 0 else "")
            )

        output_tokens = []
        prefill_sequences = [
            self._global_batch.get_sequence(local_to_uuid[local_idx])
            for local_idx in batch
        ]
        prefill_debug = self._phase_prefill_debug()
        _profile_debug_key = self._prefill_profile_debug_key()
        _prefill_profile_enabled = (
            self._debug_flag_enabled(prefill_debug.get(_profile_debug_key))
            if _profile_debug_key
            else False
        )
        _prefill_profile_logits = []
        _lmhead_fp32_key = self._prefill_lmhead_fp32_debug_key()
        _lmhead_fp32 = (
            self._debug_flag_enabled(prefill_debug.get(_lmhead_fp32_key))
            if _lmhead_fp32_key
            else False
        )
        unpooled_trace = None
        if _EPILOGUE_TRACE_DEBUG_FLAG in prefill_debug:
            from batchgen.prefix_reuse.epilogue_trace import tracer_from_debug
            from batchgen.prefix_reuse.probe_guard import run_probe

            unpooled_trace = run_probe(
                "epilogue_trace.setup",
                lambda: tracer_from_debug(
                    prefill_debug, rank=rank, path="unpooled"
                ),
                rank=rank,
            )
        if unpooled_trace is not None:
            logging.info(
                "[EPILOGUE_TRACE] rank=%s armed path=unpooled: sequences=%s "
                "micro_batches=%s probe_token=%s",
                rank,
                len(prefill_sequences),
                len(micro_batches),
                unpooled_trace.probe_token,
            )

        _prefill_forward_t0 = time.perf_counter()
        with torch.inference_mode(), self._weight_passes.scope("prefill"):
            for batch_idx, (seq_start, seq_end) in tqdm(
                enumerate(micro_batches),
                total=len(micro_batches),
                desc="Prepacked Prefill",
                disable=(rank != 0),
            ):
                feed_watchdog()
                self._weight_passes.begin(carry=batch_idx + 1 < len(micro_batches))

                batch_seq_lengths = seq_lengths_list[seq_start:seq_end]
                batch_full_seq_lengths = full_seq_lengths[seq_start:seq_end]
                batch_compute_cached = compute_cached_tokens[seq_start:seq_end]
                batch_attached_tokens = attached_tokens[seq_start:seq_end]
                batch_lookup_results = prefix_lookup_results[seq_start:seq_end]
                batch_num_seqs = seq_end - seq_start

                batch_input_ids = []
                batch_position_ids = []

                for seq_idx in range(seq_start, seq_end):
                    seq_len = seq_lengths_list[seq_idx]
                    seq_token_start = sum(seq_lengths_list[:seq_idx])
                    seq_token_end = seq_token_start + seq_len

                    batch_input_ids.append(
                        packed_input_ids_flat[seq_token_start:seq_token_end]
                    )
                    batch_position_ids.append(
                        packed_position_ids_flat[seq_token_start:seq_token_end]
                    )

                batch_input_ids_flat = torch.cat(batch_input_ids, dim=0)
                batch_position_ids_flat = torch.cat(batch_position_ids, dim=0)
                if (
                    hasattr(self._parallel_manager, "prefill_uses_resident_ep")
                    and self._parallel_manager.prefill_uses_resident_ep()
                ):
                    self._sync_prefill_moe_rank_counts(
                        int(batch_input_ids_flat.numel()),
                        reason=f"prefill_microbatch_{batch_idx}",
                    )

                batch_local_indices = batch[seq_start:seq_end]
                local_to_global_seq_id_map = {}
                batch_sequences = []
                for local_idx in batch_local_indices:
                    uuid = local_to_uuid.get(local_idx)
                    if uuid is None:
                        raise RuntimeError(
                            f"Rank {rank}: missing UUID for prefill local_idx={local_idx}"
                        )
                    seq = self._global_batch.get_sequence(uuid)
                    if seq is None:
                        raise RuntimeError(
                            f"Rank {rank}: missing SequenceEntry for prefill uuid={uuid[:8]}"
                        )
                    local_to_global_seq_id_map[local_idx] = seq.global_idx
                    batch_sequences.append(seq)

                batch_spans = build_prefill_sequence_spans(
                    batch_local_indices,
                    batch_seq_lengths,
                    local_to_uuid,
                    local_to_global_seq_id_map,
                )
                batch_cu_seqlens = (
                    torch.tensor(
                        prefill_sequence_spans_to_cu_seqlens(batch_spans),
                        dtype=torch.int32,
                    )
                    .pin_memory()
                    .to(device, non_blocking=True)
                )
                batch_max_seqlen = max(batch_seq_lengths)
                prefix_materialization = None
                if any(tokens > 0 for tokens in batch_compute_cached):
                    # A mirrored cache miss has no local attachment and needs no H2D.
                    if any(
                        cached and result is None
                        for cached, result in zip(batch_compute_cached, batch_lookup_results)
                    ):
                        raise RuntimeError(
                            "prefix-hit microbatch is missing lookup results"
                        )
                    from batchgen.prefix_reuse.materialization import (
                        materialize_gpt_oss_prefixes as _materialize_prefixes,
                    )

                    prefix_runtime = prefix_reuse.prefix_cache_runtime_config
                    host_page_tokens = int(
                        prefix_runtime.group_specs[0].raw_page_tokens
                    )
                    gpu_config = kv_config_fn(batch_full_seq_lengths)
                    temporary_manager = self._new_prefill_temporary_gpu_kv_manager(
                        self._local_rank(), gpu_config
                    )
                    temporary_manager.initialize()
                    prefix_materialization = _materialize_prefixes(
                        gpu_manager=temporary_manager,
                        host_worker_view=(
                            self._core_engine.host_paged_kv_worker_view
                        ),
                        coordinator=prefix_reuse.prefix_cache_coordinator,
                        lookup_results=batch_lookup_results,
                        sequence_ids=(
                            prefill_sequence_spans_to_global_seq_ids(batch_spans)
                        ),
                        prompt_lengths=batch_full_seq_lengths,
                        compute_cached_tokens=batch_compute_cached,
                        raw_page_tokens=host_page_tokens,
                        collect_metrics=bool(
                            prefix_reuse.prefix_cache_debug_stats
                        ),
                        host_page_bytes_all_layers=(
                            prefix_runtime.host_page_bytes_all_layers
                        ),
                    )
                    prefix_reuse.begin_materialization(prefix_materialization)

                binder._install_prefill_prepack_metadata(
                    batch_cu_seqlens,
                    batch_max_seqlen,
                    batch_num_seqs,
                    batch_seq_lengths,
                    batch_position_ids_flat,
                    batch_spans,
                    prefix_materialization,
                    batch_full_seq_lengths,
                    batch_compute_cached,
                    batch_attached_tokens,
                )

                _memprof_layers = os.environ.get("BATCHGEN_MEM_PROFILE", "0") == "1"
                _memprof_stop_layer = int(
                    os.environ.get("BATCHGEN_MEM_PROFILE_STOP_LAYER", "-1")
                )
                _memprof_probe = None
                if _memprof_layers:

                    def _memprof_probe(
                        layer_idx,
                        decoder_layer,
                        block_residual,
                        _stop_layer=_memprof_stop_layer,
                    ):
                        logging.info(
                            f"[MEMPROF-L] rank={rank} layer={layer_idx} "
                            f"attn={type(getattr(decoder_layer, 'self_attn', decoder_layer)).__name__} "
                            f"alloc={torch.cuda.memory_allocated()/2**30:.3f}GiB "
                            f"cum_peak={torch.cuda.max_memory_allocated()/2**30:.3f}GiB "
                            f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GiB "
                            f"bres={tuple(block_residual.shape) if block_residual is not None else None}"
                        )
                        if layer_idx == _stop_layer:
                            _p = os.path.join(
                                os.environ.get("BATCHGEN_MEM_PROFILE_DIR", "/tmp"),
                                f"memprof_rank{rank}_thru_layer{layer_idx}_{int(time.time())}.pickle",
                            )
                            torch.cuda.memory._dump_snapshot(_p)
                            torch.cuda.memory._record_memory_history(enabled=None)
                            logging.info(
                                f"[MEMPROF] Rank {rank}: stop-layer snapshot -> {_p} "
                                f"(peak_alloc so far={torch.cuda.max_memory_allocated()/2**30:.3f}GiB)"
                            )

                last_token_indices = batch_cu_seqlens[1:] - 1
                if unpooled_trace is not None:
                    unpooled_trace.begin_chunk(batch_idx)
                capture_kwargs = {}
                if capture_spec_prefill is not None:
                    offset = 0
                    capture_rows = []
                    for index, length, start in zip(batch_local_indices, batch_seq_lengths, batch_compute_cached):
                        capture_rows.append((local_to_uuid[index], offset, offset + length, start))
                        offset += length
                    capture_kwargs.update(capture_rows=capture_rows, capture_spec_prefill=capture_spec_prefill)
                logits = self._prefill_model_pass(
                    batch_input_ids_flat.to(device, dtype=torch.int64),
                    last_token_indices,
                    lmhead_fp32=_lmhead_fp32,
                    trace=unpooled_trace,
                    layer_probe=_memprof_probe,
                    streamed_prefill=streamed_prefill,
                    **_multimodal_kwargs(batch_sequences, batch_compute_cached, batch_seq_lengths, device),
                    **capture_kwargs,
                )
                if _prefill_profile_enabled:
                    _prefill_profile_logits.append(logits.detach())

                batch_new_tokens = self._select_prefill_tokens(
                    logits, batch_sequences, completion_ctx, attn_group_size
                )
                if batch_new_tokens.shape[0] != batch_num_seqs:
                    raise RuntimeError(
                        f"Rank {rank}: prefill token selection shape mismatch, "
                        f"got {batch_new_tokens.shape[0]} rows for {batch_num_seqs} sequences"
                    )
                if unpooled_trace is not None:
                    unpooled_trace.emit(
                        table_rows=list(range(batch_num_seqs)),
                        tail_rows=last_token_indices.tolist(),
                        wave_indices=list(range(batch_num_seqs)),
                        global_ids=[int(seq.global_idx) for seq in batch_sequences],
                        uuids=[str(seq.uuid) for seq in batch_sequences],
                        tokens=[int(token) for token in batch_new_tokens],
                        logits=logits,
                    )
                output_tokens.append(batch_new_tokens)
                self._weight_passes.end()
                if enqueue_kda_prefill_offload is not None:
                    enqueue_kda_prefill_offload(batch_sequences)

                if prefix_materialization is not None:
                    binder._retire_prefill_pending_offloads(
                        device=device,
                        reason="before releasing prefix materialization",
                    )
                    self._close_prefix_materialization(
                        prefix_materialization,
                        prefix_reuse=prefix_reuse, obs=self._obs, decode_ctx=decode_ctx,
                        empty_cuda_cache=True,
                    )
                    prefix_reuse.end_materialization(prefix_materialization)
                    binder._clear_prefill_prefix_materialization()

        _prefill_forward_host_s = time.perf_counter() - _prefill_forward_t0
        torch.cuda.current_stream(device).synchronize()
        _prefill_forward_gpu_complete_s = time.perf_counter() - _prefill_forward_t0
        if rank == 0 and output_tokens:
            _ids = torch.cat([t.reshape(-1) for t in output_tokens]).tolist()
            logging.info(
                "[PREFILL] first sampled token ids: %s ... last: %s (n=%d)",
                _ids[:16],
                _ids[-8:],
                len(_ids),
            )
        _num_final_kv_tasks = (
            0
            if (
                prefill_state.global_passes is not None
                and int(prefill_state.global_passes) > len(micro_batches)
            )
            else binder._retire_prefill_pending_offloads(
                device=device,
                reason="prefill metrics KV-ready boundary",
            )
        )
        _prefill_kv_ready_s = time.perf_counter() - _prefill_forward_t0
        if _prefill_profile_enabled:
            _prefill_profile_topk = []
            for profile_logits in _prefill_profile_logits:
                top_values, top_indices = torch.topk(
                    profile_logits,
                    k=min(8, profile_logits.shape[-1]),
                    dim=-1,
                )
                _prefill_profile_topk.append(
                    {
                        "ids": top_indices.cpu().tolist(),
                        "values": top_values.cpu().tolist(),
                    }
                )
            self._parallel_manager.emit_prefill_profile_log(
                _prefill_profile_topk, rank=rank, local_rank=self._local_rank(),
                core_engine=self._core_engine, weight_passes=self._weight_passes,
            )

        legacy_full_attention_pairs = sum(
            (int(seq_len) * (int(seq_len) + 1)) // 2
            for seq_len in seq_lengths_list
        )
        logging.info(
            "[METRICS] %s",
            json.dumps(
                {
                    "component": "prefill_full_attention",
                    "phase": "prefill",
                    "prefill_metrics_contract": "forward-host+gpu-complete+kv-ready-v1",
                    "prefill_s": _prefill_forward_host_s,
                    "prefill_forward_host_s": _prefill_forward_host_s,
                    "prefill_forward_gpu_complete_s": _prefill_forward_gpu_complete_s,
                    "prefill_kv_ready_s": _prefill_kv_ready_s,
                    "final_kv_offload_tasks_retired": _num_final_kv_tasks,
                    "sequences": num_sequences,
                    "prompt_tokens": total_tokens_all,
                    "computed_tokens": total_tokens_all,
                    "full_attention_pairs": legacy_full_attention_pairs,
                    "item_rows": num_sequences,
                    "chunks": len(micro_batches),
                    "saved_tokens": 0,
                    "recomputed_tokens": total_tokens_all,
                    "tokens_total": total_tokens_all,
                    "seq_len_min": min(seq_lengths_list) if seq_lengths_list else 0,
                    "seq_len_max": max(seq_lengths_list) if seq_lengths_list else 0,
                    "micro_batches": len(micro_batches),
                    "max_tokens_per_micro_batch": MAX_TOKENS_PER_MICRO_BATCH,
                    "world_size": world_size,
                    "rank": rank,
                    "first_sampled_token_ids": (
                        output_tokens[0].reshape(-1).tolist()[:16]
                        if output_tokens
                        else []
                    ),
                },
                separators=(",", ":"),
            ),
        )

        binder._reset_prefill_prepack_metadata()
        self._parallel_manager.log_prefill_timing()

        new_tokens = torch.cat(output_tokens, dim=0)
        return self._write_prefill_tokens(
            batch,
            new_tokens,
            completion_ctx=completion_ctx,
        )

    def _prefill_prepacked_pool(
        self,
        batch: list[int],
        *,
        capture_spec_prefill: Optional[Callable] = None,
        feed_watchdog: Callable[[], None],
        completion_ctx: CompletionContext,
        release_recurrent_state_slots: Optional[Callable[[list], None]] = None,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
        host_views_by_group: Optional[Callable[[], dict]] = None,
        enqueue_kda_prefill_offload: Optional[Callable[[list], object]] = None,
        streamed_prefill=None,
    ) -> torch.Tensor:
        """Prefill a planned wave: each pooled segment once, then every tail."""
        from batchgen.prefix_reuse.wave_plan import prefill_plan_work

        prefill_state = self._require_prefill_state()
        binder = self._require_model_binder()
        local_to_uuid = self._require_seq_table().local_to_uuid
        rank = self._rank()
        local_rank = self._local_rank()
        world_size = self._world_size()

        wave = prefill_state.pool_wave
        inherited_kda_offload = _pop_pool_kda_prefill_offload(wave)
        kda_offload = (
            enqueue_kda_prefill_offload
            if enqueue_kda_prefill_offload is not None
            else inherited_kda_offload
        )
        pool_base = prefill_state.pool_base
        if wave.pool is None:
            constructed_base = self._construct_prefill_pool(
                wave,
                attn_group_size=attn_group_size,
                host_view_is_dual=host_view_is_dual,
            )
            if constructed_base is not None:
                pool_base = constructed_base
        index_of = {uuid: index for index, uuid in enumerate(wave.uuids)}
        # Shared segments are identified by token IDs alone. Image placeholders
        # cannot establish that two prompts have identical image embeddings.
        media_rows = {
            index: seq for uuid, index in index_of.items()
            if _has_prompt_media(seq := self._global_batch.get_sequence(uuid))
        }
        if media_rows and any(
            index in media_rows and not is_image_payload(media_rows[index].multimodal_inputs)
            for segment in wave.plan.segments for index in segment.members
        ):
            raise ValueError("Multimodal prefill cannot share token-only prefix segments")
        order = [index_of[local_to_uuid[local_idx]] for local_idx in batch]
        if sorted(order) != list(range(len(wave.uuids))):
            raise RuntimeError(
                f"Rank {rank}: prefill batch does not match the planned wave"
            )
        workspace = int(
            self._engine_config.Module_Batching_Config.prefill_prefix_pool_workspace_bytes
        )
        epilogue_trace = self._new_pool_epilogue_tracer(wave)
        if epilogue_trace is not None:
            epilogue_trace.phase(
                "wave_begin",
                rows=len(wave.computed_segments()) + len(wave.global_ids),
                tokens=wave.plan.computed_tokens,
                chunks=len(wave.plan.chunks),
            )
        tokens_by_index = {}
        executed = 0
        workspace_peak = 0
        reserved_peak = 0
        base_alloc, base_reserved, base_other = pool_base or (0, 0, 0)
        binder._bind_prefill_pool_segments(wave)
        pool_layout = getattr(self._parallel_manager, "prefill_pool_layout", None)
        offload_recorder = self._new_pool_offload_check_recorder(wave)
        binder._bind_prefill_pool_layer_state(
            wave, pool_layout, offload_recorder=offload_recorder
        )
        materialized_loader = self._materialized_segment_loader(
            wave, host_views_by_group=host_views_by_group
        )
        materialized_tokens = 0
        offload_recorder_handed_off = False
        rank_ctx = getattr(self, "_rank_ctx", None)
        traj_store = self._require_traj_store()
        default_release_slots = (
            traj_store.free_prefill_kda_sequences
            if rank_ctx is not None and getattr(rank_ctx, "cross_group_prefill", False)
            else traj_store.free_kda_sequences
        )
        release_slots_fn = (
            default_release_slots
            if release_recurrent_state_slots is None
            else release_recurrent_state_slots
        )
        try:
            start = time.perf_counter()
            for chunk_index, chunk in enumerate(
                tqdm(wave.plan.chunks, desc="Pool Prefill", disable=(rank != 0))
            ):
                feed_watchdog()
                self._weight_passes.begin(
                    carry=chunk_index + 1 < len(wave.plan.chunks)
                )
                rows = wave.executor.build(chunk)
                if epilogue_trace is not None:
                    epilogue_trace.chunk_begin(
                        epilogue_trace.chunk + 1,
                        rows=len(rows.items),
                        tokens=int(rows.input_ids.numel()),
                    )
                host_ids, host_starts = wave.row_host_targets(rows)
                binder._install_prefill_pool_rows(rows, host_ids, host_starts)
                materialized_tokens += self._load_materialized_segments(
                    wave, rows, materialized_loader
                )
                if (
                    hasattr(self._parallel_manager, "prefill_uses_resident_ep")
                    and self._parallel_manager.prefill_uses_resident_ep()
                ):
                    self._sync_prefill_moe_rank_counts(
                        int(rows.input_ids.numel()),
                        reason=f"prefill_pool_chunk_{chunk_index}",
                    )
                capture_kwargs = {}
                if capture_spec_prefill is not None:
                    segments = {segment.segment_id: segment for segment in wave.plan.segments}
                    capture_rows = []
                    for row, item in enumerate(rows.items):
                        members = (item.ref,) if item.kind == "tail" else segments[item.ref].members
                        for index in members:
                            capture_rows.append((wave.uuids[index], rows.row_bounds[row],
                                                 rows.row_bounds[row + 1], item.token_start))
                    capture_kwargs.update(capture_rows=capture_rows, capture_spec_prefill=capture_spec_prefill)
                if media_rows:
                    # A segment is executed once, using the same representative
                    # as the executor that built its input_ids.
                    indices = [
                        item.ref if item.kind == "tail" else wave.plan.segments[item.ref].members[0]
                        for item in rows.items
                    ]
                    capture_kwargs.update(_multimodal_kwargs(
                        [self._global_batch.get_sequence(wave.uuids[i]) for i in indices],
                        [item.token_start for item in rows.items],
                        [item.tokens for item in rows.items],
                        rows.input_ids.device,
                    ))
                logits = self._prefill_model_pass(
                    rows.input_ids,
                    rows.tail_rows if rows.tail_wave_indices else None,
                    lmhead_fp32=False,
                    trace=epilogue_trace,
                    streamed_prefill=streamed_prefill,
                    **capture_kwargs,
                )
                tail_sequences = None
                if rows.tail_wave_indices:
                    tail_sequences = [
                        self._global_batch.get_sequence(wave.uuids[i])
                        for i in rows.tail_wave_indices
                    ]
                    selected = self._select_prefill_tokens(
                        logits,
                        tail_sequences,
                        completion_ctx, attn_group_size,
                    )
                    for row, index in enumerate(rows.tail_wave_indices):
                        tokens_by_index[index] = selected[row]
                    if epilogue_trace is not None:
                        epilogue_trace.emit(
                            table_rows=[
                                row
                                for row, item in enumerate(rows.items)
                                if item.kind == "tail"
                            ],
                            tail_rows=rows.tail_rows.tolist(),
                            wave_indices=list(rows.tail_wave_indices),
                            global_ids=list(wave.global_ids),
                            uuids=list(wave.uuids),
                            tokens=[int(token) for token in selected],
                            logits=logits,
                        )
                self._weight_passes.end()
                if tail_sequences and kda_offload is not None:
                    kda_offload(tail_sequences)
                executed += int(rows.input_ids.numel())
                wave.executor.finish(chunk)
                if epilogue_trace is not None:
                    epilogue_trace.chunk_end(
                        rows=len(rows.items),
                        tokens=int(rows.input_ids.numel()),
                    )
                free_now, device_total = torch.cuda.mem_get_info(local_rank)
                reserved_now = torch.cuda.memory_reserved(local_rank)
                reserved_peak = max(
                    reserved_peak,
                    torch.cuda.max_memory_reserved(local_rank)
                    - base_reserved
                    + (device_total - free_now - reserved_now)
                    - base_other,
                )
                peak = torch.cuda.max_memory_allocated(local_rank) - base_alloc
                workspace_peak = max(workspace_peak, peak)
                if peak > workspace:
                    raise RuntimeError(
                        f"Rank {rank}: prefill workspace peaked at {peak} B, above the "
                        f"{workspace} B kept beside the prefix pool"
                    )
            prefill_s = time.perf_counter() - start
            if epilogue_trace is not None:
                epilogue_trace.phase(
                    "wave_end",
                    elapsed_ms=prefill_s * 1e3,
                    tokens=executed,
                    chunks=len(wave.plan.chunks),
                )
            if executed != wave.plan.computed_tokens:
                raise RuntimeError(
                    f"Rank {rank}: pool prefill ran {executed} tokens, planned "
                    f"{wave.plan.computed_tokens}"
                )
            wave.executor.close()
            offload_recorder_handed_off = True
        finally:
            if wave.pool.free_pages != wave.pool.num_pages:
                logging.error(
                    "[PREFIX_POOL] Rank %s: pool released with pages still held",
                    rank,
                )
            release_slots_fn(list(wave.segment_sids.values()))
            if materialized_loader is not None:
                for group_loader in materialized_loader.values():
                    group_loader.release()
            wave.pool.kernel_dump = None
            if not offload_recorder_handed_off:
                binder._drop_prefill_pool_offload_recorder()
            wave.pool.k = wave.pool.v = wave.pool.indexer = None
            binder._unbind_prefill_pool_segments()
            torch.cuda.empty_cache()
        work = prefill_plan_work(wave.plan)
        new_tokens = torch.stack([tokens_by_index[index] for index in order])
        wave_seq_lens = [
            int(self._global_batch.get_sequence(uuid).prompt_length)
            for uuid in wave.uuids
        ]
        logging.info(
            "[METRICS] "
            + json.dumps(
                {
                    "component": "prefix_pool",
                    "phase": "prefill",
                    "rank": rank,
                    "sequences": len(order),
                    "prompt_tokens": wave.plan.prompt_tokens,
                    "computed_tokens": executed,
                    "full_attention_pairs": work.full_attention_pairs,
                    "item_rows": work.item_rows,
                    "saved_tokens": wave.plan.prompt_tokens - executed,
                    "materialized_tokens": materialized_tokens,
                    "materialized_segments": len(wave.materialized),
                    "segments": len(wave.plan.segments),
                    "chunks": len(wave.plan.chunks),
                    "threshold": wave.plan.threshold,
                    "pool_pages": wave.pool.num_pages,
                    "peak_pool_pages": wave.plan.peak_pool_pages,
                    "workspace_peak_bytes": workspace_peak,
                    "reserved_peak_bytes": reserved_peak,
                    "prefill_s": prefill_s,
                    "seq_len_min": min(wave_seq_lens) if wave_seq_lens else 0,
                    "seq_len_max": max(wave_seq_lens) if wave_seq_lens else 0,
                    "world_size": world_size,
                    "first_sampled_token_ids": (
                        new_tokens.reshape(-1).tolist()[:16]
                    ),
                },
                separators=(",", ":"),
            )
        )
        return self._write_prefill_tokens(
            batch,
            new_tokens,
            completion_ctx=completion_ctx,
        )

    def _write_prefill_tokens(
        self,
        batch: list[int],
        new_tokens: torch.Tensor,
        *,
        completion_ctx: CompletionContext,
    ) -> torch.Tensor:
        """Store each sequence's first generated token (batch order).

        Keeps ONE ``new_tokens.cpu()`` outside the loop before per-row
        ``.item()`` reads on the host copy.
        """
        rank = self._rank()
        if new_tokens.shape[0] != len(batch):
            raise RuntimeError(
                f"Rank {rank}: prefill writeback shape mismatch, "
                f"got {new_tokens.shape[0]} rows for {len(batch)} local sequences"
            )

        local_to_uuid = self._require_seq_table().local_to_uuid
        new_tokens_cpu = new_tokens.cpu()
        for i, local_idx in enumerate(batch):
            uuid = local_to_uuid[local_idx]
            seq = self._global_batch.get_sequence(uuid)
            self._require_traj_store().append_token_for_seq(
                seq, int(new_tokens_cpu[i].item()),
                rank_ctx=self._rank_ctx, batch_logprobs=self._decode_state.batch_logprobs,
            )
            seq.advance_one_token()

            if CompletionHandler.should_stop_at_eos(
                completion_ctx, new_tokens_cpu[i].item(), getattr(seq, "ignore_eos", False)
            ):
                seq.eos_reached = True

        return new_tokens

    # ---- Admission & prefill configuration ---------------------------------

    def _prepare_prefill_batch(
        self,
        *,
        assign_decode_dp_groups: Callable,
        decode_ctx: DecodePhaseContext,
        prefill_ctx: PrefillPhaseContext,
        trajectory_tokens: Optional[Callable] = None,
        attn_group_size: Optional[int] = None,
        free_rank_placement: bool = False,
    ) -> List[str]:
        """Select sequences for prefill based on per-node HOST KV cache capacity.

        Commits admission selection, totals, liveness, reservation outcome, and
        wave ordinal to ``PrefillRuntimeState`` ONLY on normal return; raises
        (e.g. ``PrefillAdmissionStalled`` / ``PrefillAdmissionStateDivergence``)
        leave ``PrefillRuntimeState`` untouched.
        """
        prefill_state = self._require_prefill_state()
        rank_ctx = self._require_rank_ctx()
        rank = int(rank_ctx.rank)
        local_rank = int(rank_ctx.local_rank)
        world_size = int(rank_ctx.world_size)
        num_nodes = int(rank_ctx.num_nodes)
        global_batch = self._global_batch
        device = self._config.torch_device
        enable_host_kv_eviction = bool(self._config.enable_host_kv_eviction)
        enable_prefix_cache = bool(self._config.enable_prefix_cache)
        prefix_reuse = self._prefix_reuse
        prefix_cache_coordinator = (
            None if prefix_reuse is None else prefix_reuse.prefix_cache_coordinator
        )
        prefix_cache_debug_stats = (
            False
            if prefix_reuse is None
            else bool(prefix_reuse.prefix_cache_debug_stats)
        )
        prefix_cache_runtime_config = (
            None
            if prefix_reuse is None
            else prefix_reuse.prefix_cache_runtime_config
        )

        wave_ordinal = prefill_state.wave_ordinal
        evicted_uuids = []
        if enable_host_kv_eviction:
            evicted_uuids = global_batch.get_sequences_by_status(
                SequenceStatus.EVICTED
            )
            evicted_uuids.sort(
                key=lambda u: (
                    -global_batch.get_sequence(u).total_decoded_before_eviction,
                    global_batch.get_sequence(u).global_idx,
                )
            )

        queueing_uuids = global_batch.get_sequences_by_status(
            SequenceStatus.QUEUEING
        )
        queueing_uuids.sort(
            key=lambda uuid: global_batch.get_sequence(uuid).global_idx
        )

        all_candidates = evicted_uuids + queueing_uuids
        admission_state = None
        admission_selection = None
        prepared_admission_totals = None
        admission_live = False
        reservation_outcome = None
        if not all_candidates:
            wave_ordinal = record_prefill_binding_cap(
                wave_ordinal=wave_ordinal,
                binding_cap_counts=prefill_state.binding_cap_counts,
                rank=rank,
                record=PrefillWaveCapRecord(
                    cap=PREFILL_CAP_SCHEDULING_POOL_EMPTY,
                    candidates_offered=0,
                    candidates_admitted=0,
                    admitted_prompt_tokens=0,
                ),
            )
            prefill_state.update_admission_state(
                state=admission_state,
                selection=admission_selection,
                totals=prepared_admission_totals,
                live=admission_live,
                reservation_outcome=reservation_outcome,
            )
            prefill_state.record_wave(wave_ordinal=wave_ordinal)
            if self._kv_state is not None:
                self._kv_state.set_watermark_deferral_free_pages(None)
            return []

        chunk_size = self._kv_engine._get_effective_chunk_size(decode_ctx)
        sequence_limits = _prefill_sequence_limits(self._parallel_manager)
        node_sequence_free = sequence_limits.get("max_sequences_per_node")
        rank_sequence_free = sequence_limits.get("max_sequences_per_rank")
        if node_sequence_free is not None and rank_sequence_free is not None:
            raise ValueError(
                "prefill sequence capacity must be scoped to rank or node, not both"
            )
        if node_sequence_free is not None:
            limit_scope = 2
            local_sequence_free = int(node_sequence_free)
        elif rank_sequence_free is not None:
            limit_scope = 1
            local_sequence_free = int(rank_sequence_free)
        else:
            limit_scope = 0
            local_sequence_free = -1

        local_host_free = self._kv_engine._get_host_kv_free_pages(decode_ctx)
        local_live = (
            global_batch.has_prefilled()
            or global_batch.has_in_decode()
            or global_batch.has_on_hold()
        )
        candidate_digest = _prefill_candidate_digest(prefill_ctx, all_candidates, pool=global_batch)
        prefix_pressure = (
            _prefill_prefix_pressure(enable_prefix_cache, prefix_reuse)
            if local_rank == 0 and not local_live
            else (-1, -1, -1)
        )
        report_releasable = (
            prefix_cache_coordinator.count_releasable_pages(0)
            if (
                local_rank == 0
                and enable_prefix_cache
                and prefix_cache_coordinator is not None
            )
            else -1
        )

        report_node = rank_ctx.node_of(rank)
        report_host_free = local_host_free if local_rank == 0 else -1
        report_host_total = (
            self._kv_engine._get_host_kv_total_pages() if local_rank == 0 else -1
        )
        free_tensor = torch.tensor(
            [
                report_node,
                report_host_free,
                limit_scope,
                local_sequence_free,
                report_host_total,
                int(local_live),
                candidate_digest,
                prefix_pressure[0],
                prefix_pressure[1],
                prefix_pressure[2],
                report_releasable,
            ],
            dtype=torch.int64,
            device=device,
        )
        gathered = [torch.zeros_like(free_tensor) for _ in range(world_size)]
        dist.all_gather(gathered, free_tensor)

        gathered_digests = {int(item[6].item()) for item in gathered}
        if len(gathered_digests) != 1:
            raise PrefillAdmissionStateDivergence(
                f"prefill admission candidates diverged across ranks: rank "
                f"{rank} digest {candidate_digest} over "
                f"{len(all_candidates)} candidates; gathered "
                f"{sorted(gathered_digests)}"
            )
        admission_live = any(int(item[5].item()) != 0 for item in gathered)

        reports_by_node = {}
        totals_by_node = {}
        pressure_by_node = {}
        reclaimable_by_node = {}
        for item in gathered:
            node_id = int(item[0].item())
            host_free = int(item[1].item())
            if node_id >= 0 and host_free >= 0:
                reports_by_node[node_id] = host_free
                totals_by_node[node_id] = int(item[4].item())
                pressure_by_node[node_id] = (
                    int(item[7].item()),
                    int(item[8].item()),
                    int(item[9].item()),
                )
                reclaimable_by_node[node_id] = max(0, int(item[10].item()))
        per_node_host_free = []
        per_node_host_total = []
        per_node_prefix_pressure = []
        per_node_host_reclaimable = []
        for node in range(num_nodes):
            per_node_host_free.append(reports_by_node.get(node, 0))
            per_node_host_reclaimable.append(reclaimable_by_node.get(node, 0))
            per_node_host_total.append(totals_by_node.get(node, -1))
            per_node_prefix_pressure.append(
                pressure_by_node.get(node, (-1, -1, -1))
            )
        admission_totals = tuple(per_node_host_total)
        prepared_admission_totals = admission_totals

        gathered_scopes = {int(item[2].item()) for item in gathered}
        if len(gathered_scopes) != 1:
            raise RuntimeError(
                f"prefill sequence-capacity scope diverged across ranks: "
                f"{sorted(gathered_scopes)}"
            )
        per_rank_sequence_free = None
        per_node_sequence_free = None
        gathered_scope = next(iter(gathered_scopes))
        if gathered_scope == 1:
            per_rank_sequence_free = [int(item[3].item()) for item in gathered]
        elif gathered_scope == 2:
            per_node_sequence_free = []
            for node in range(num_nodes):
                values = [
                    int(item[3].item())
                    for item in gathered
                    if int(item[0].item()) == node
                ]
                if not values:
                    raise RuntimeError(
                        f"missing persistent sequence-capacity report for node {node}"
                    )
                per_node_sequence_free.append(min(values))
        elif gathered_scope != 0:
            raise RuntimeError(
                f"unknown prefill sequence-capacity scope {gathered_scope}"
            )

        if rank == 0:
            logging.info(
                f"Per-node host KV free pages: {per_node_host_free} (chunk_size={chunk_size})"
            )
            if per_node_sequence_free is not None:
                logging.info(
                    f"[PREFILL] Persistent sequence slots free by node: "
                    f"{per_node_sequence_free}"
                )

        assign_decode_dp_groups(all_candidates)
        check_decode_dp_group_plan_identical(
            all_candidates, pool=global_batch, device=device, collective=dist, rank_ctx=rank_ctx,
        )

        selection = _make_prefill_selection_request(
            prefill_ctx, all_candidates, None,
            per_node_host_free,
            num_nodes,
            chunk_size,
            per_rank_sequence_free=per_rank_sequence_free,
            per_node_sequence_free=per_node_sequence_free,
            per_node_host_reclaimable=per_node_host_reclaimable,
            per_node_host_total=per_node_host_total,
            rank_ctx=rank_ctx, pool=global_batch, prefix_reuse=prefix_reuse,
            traj_store=self._traj_store, kv_state=self._kv_state, prefill_state=prefill_state,
            enable_prefix_cache=enable_prefix_cache, pool_enabled=self._prefill_prefix_pool_enabled,
            model_context_length=self._model_context_length, core_engine=self._core_engine,
            parallel_manager=self._parallel_manager,
            free_rank_placement=free_rank_placement,
        )
        required_pages = {
            candidate.uuid: PrefillScheduler.required_host_pages(
                candidate, selection
            )
            for candidate in selection.candidates
        }
        rejected_uuids = PrefillPolicy.reject_unsatisfiable_requests(
            prefill_ctx, selection, per_node_host_total, required_pages,
            query_book=self._query_book, response_queue=self._response_queue,
            rank_ctx=rank_ctx, pool=global_batch, seq_table=self._seq_table,
            traj_store=self._traj_store, decode_state=self._decode_state,
            model_context_length=self._model_context_length, publish_capacity=self._publish_capacity,
        )
        if rejected_uuids:
            admission_state = None
            admission_selection = None
            first_rejected = next(
                candidate
                for candidate in selection.candidates
                if candidate.uuid == rejected_uuids[0]
            )
            wave_ordinal = record_prefill_binding_cap(
                wave_ordinal=wave_ordinal,
                binding_cap_counts=prefill_state.binding_cap_counts,
                rank=rank,
                record=PrefillWaveCapRecord(
                    cap=PREFILL_CAP_OVERSIZED_REQUESTS_REJECTED,
                    candidates_offered=len(selection.candidates),
                    candidates_admitted=0,
                    admitted_prompt_tokens=0,
                    first_blocked_uuid=first_rejected.uuid,
                    first_blocked_node=first_rejected.node_id,
                    first_blocked_needed=required_pages[first_rejected.uuid],
                    first_blocked_available=int(
                        per_node_host_total[first_rejected.node_id]
                    ),
                ),
            )
            prefill_state.update_admission_state(
                state=admission_state,
                selection=admission_selection,
                totals=prepared_admission_totals,
                live=admission_live,
                reservation_outcome=reservation_outcome,
            )
            prefill_state.record_wave(wave_ordinal=wave_ordinal)
            if self._kv_state is not None:
                self._kv_state.set_watermark_deferral_free_pages(None)
            return []
        wave_selection = PrefillScheduler.select_prefill_wave(selection)
        prefill_batch = list(wave_selection.admitted_uuids)
        pool_mode = self._prefill_prefix_pool_enabled(
            attn_group_size=attn_group_size
        )
        tokens_fn = (
            self._trajectory_tokens
            if trajectory_tokens is None
            else trajectory_tokens
        )
        if (
            enable_prefix_cache
            and selection.candidates
            and not pool_mode
            and per_rank_sequence_free is None
            and per_node_sequence_free is None
        ):
            from batchgen.prefix_reuse.prefill import (
                estimate_prefix_cached_pages_for_prefill,
            )

            estimated_values = [0] * (len(selection.candidates) + 1)
            if local_rank == 0:
                try:
                    for index, candidate in enumerate(selection.candidates):
                        if candidate.node_id != report_node or candidate.is_evicted:
                            continue
                        seq = global_batch.get_sequence(candidate.uuid)
                        estimated_values[index] = (
                            estimate_prefix_cached_pages_for_prefill(
                                coordinator=prefix_cache_coordinator,
                                namespace_digest=prefix_namespace(
                                    seq, prefix_cache_runtime_config.namespace_digest
                                ),
                                prompt_token_ids=tokens_fn(
                                    seq, length=seq.prompt_length
                                ).tolist(),
                                page_size_tokens=(
                                    prefix_cache_runtime_config.group_specs[
                                        0
                                    ].raw_page_tokens
                                ),
                            )
                        )
                except Exception:
                    logging.exception("[PREFIX_CACHE] admission estimate failed")
                    estimated_values[-1] = 1
            estimated = torch.tensor(
                estimated_values,
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(estimated, op=dist.ReduceOp.MAX)
            if int(estimated[-1].item()):
                raise RuntimeError(
                    "prefix cache admission estimate failed on a worker"
                )
            cached_pages = estimated[:-1].tolist()
            if any(cached_pages):
                estimated_selection = replace(
                    selection,
                    candidates=tuple(
                        replace(
                            candidate,
                            cached_prefix_pages=int(cached_pages[index]),
                        )
                        for index, candidate in enumerate(selection.candidates)
                    ),
                )
                wave_selection = PrefillScheduler.select_prefill_wave(
                    estimated_selection
                )
                prefill_batch = list(wave_selection.admitted_uuids)
        # Admission reclaim targets what persistent sequence-slot limits would
        # admit with a fully reclaimed Host pool.
        slot_admissible = PrefillScheduler.slot_admissible_candidates(selection)

        def _fits(candidate) -> bool:
            total = per_node_host_total[candidate.node_id]
            return total < 0 or required_pages[candidate.uuid] <= total

        admitted_uuids = set(prefill_batch)
        fitting_requirements = [
            required_pages[candidate.uuid]
            for candidate in slot_admissible
            if candidate.node_id == report_node
            and candidate.uuid not in admitted_uuids
            and _fits(candidate)
        ]
        any_node_can_fit = any(_fits(c) for c in slot_admissible)
        reclaim_outcome = (0, 0)
        if (
            enable_prefix_cache
            and slot_admissible
            and (
                len(prefill_batch) < len(slot_admissible)
                if pool_mode
                else not prefill_batch
            )
        ):
            if not any_node_can_fit:
                raise PrefillAdmissionStalled(
                    "no prefix-cache request fits the total Host KV pool: "
                    + _describe_prefill_admission_blockers(
                        selection, admission_totals
                    )
                )
            from batchgen.prefix_reuse.eviction import (
                EvictedPageRecorder,
                reclaim_prefix_pages_for_host_admission,
                retire_node_frontiers,
            )

            failure = 0
            updated_local_free = -1
            updated_local_releasable = -1
            local_frontier_hook = self._require_traj_store().trajectory_frontier_eviction_hook()
            reclaimed_pages = EvictedPageRecorder(local_frontier_hook)
            if local_rank == 0:
                try:
                    worker_view = self._core_engine.host_paged_kv_worker_view
                    stats = worker_view.get_stats()
                    updated_local_free = int(stats.num_free_pages)
                    required, page_target = prefill_reclaim_target_pages(
                        fitting_requirements=fitting_requirements,
                        free_pages=updated_local_free,
                    )
                    if required:
                        _core_mod = native_core_engine
                        if _core_mod is None:
                            from batchgen.runtime.native_loader import (
                                core_engine as _core_mod,
                            )
                        released = reclaim_prefix_pages_for_host_admission(
                            core_engine_module=_core_mod,
                            coordinator=prefix_cache_coordinator,
                            worker_views_by_group=self._kv_engine._host_views_by_group(decode_ctx),
                            group_id=0,
                            page_target=page_target,
                            max_scan_nodes=prefix_cache_runtime_config.max_nodes,
                            frontier_hook=reclaimed_pages,
                        )
                        updated_local_free = self._kv_engine._get_host_kv_free_pages(decode_ctx)
                        updated_local_releasable = (
                            prefix_cache_coordinator.count_releasable_pages(0)
                        )
                        logging.info(
                            "[PREFIX_CACHE] admission reclaimed %s Host pages on node %s "
                            "(free=%s, target=%s)",
                            released,
                            report_node,
                            updated_local_free,
                            required,
                        )
                        if prefix_cache_debug_stats:
                            resource_fields = self._obs._prefix_host_resource_fields(decode_ctx)
                            self._obs._emit_prefix_cache_metric(
                                decode_ctx,
                                "prefix_reclaim",
                                reason="host_admission",
                                node=int(report_node),
                                page_target=int(page_target),
                                released_pages=int(released),
                                **resource_fields,
                            )
                except Exception:
                    logging.exception("[PREFIX_CACHE] admission eviction failed")
                    failure = 1
            failed = torch.tensor(
                [failure, reclaimed_pages.page_count],
                dtype=torch.int64,
                device=device,
            )
            dist.all_reduce(failed, op=dist.ReduceOp.MAX)
            if int(failed[0].item()) != 0:
                raise RuntimeError(
                    "prefix cache admission eviction failed on a worker"
                )
            reclaimed_page_count = int(failed[1].item())
            reclaim_outcome = (1, reclaimed_page_count)
            frontier_failure = 0
            if reclaimed_page_count != 0:
                gathered_reclaims = [None] * world_size
                dist.all_gather_object(
                    gathered_reclaims,
                    (
                        report_node,
                        reclaimed_pages.pages_by_group
                        if local_rank == 0
                        else None,
                    ),
                )
                if local_rank != 0:
                    try:
                        retire_node_frontiers(
                            gathered=gathered_reclaims,
                            node_id=report_node,
                            frontier_hook=local_frontier_hook,
                        )
                    except Exception:
                        logging.exception(
                            "[PREFIX_CACHE] frontier retirement after admission "
                            "reclaim failed"
                        )
                        frontier_failure = 1
            updated = torch.tensor(
                [
                    report_node,
                    updated_local_free,
                    frontier_failure,
                    updated_local_releasable,
                ],
                dtype=torch.int64,
                device=device,
            )
            gathered = [torch.zeros_like(updated) for _ in range(world_size)]
            dist.all_gather(gathered, updated)
            if any(int(item[2].item()) != 0 for item in gathered):
                raise RuntimeError(
                    "trajectory frontier retirement after admission reclaim "
                    "failed on a worker"
                )
            for item in gathered:
                node, free = int(item[0].item()), int(item[1].item())
                if free >= 0:
                    per_node_host_free[node] = free
                releasable = int(item[3].item())
                if releasable >= 0:
                    per_node_host_reclaimable[node] = releasable
            selection = replace(
                selection,
                per_node_host_free=tuple(per_node_host_free),
                per_node_host_reclaimable=tuple(per_node_host_reclaimable),
            )
            wave_selection = PrefillScheduler.select_prefill_wave(selection)
            prefill_batch = list(wave_selection.admitted_uuids)
            if not prefill_batch and not admission_live:
                raise PrefillAdmissionStalled(
                    "prefix cache prefill admission made no progress after "
                    "eviction with no live sequence: "
                    + _describe_prefill_admission_blockers(
                        selection, admission_totals
                    )
                )

        selection = replace(
            selection,
            has_buffered_decode_work=admission_live,
        )
        wave_selection = PrefillScheduler.defer_undersized_host_kv_wave(
            wave_selection, selection
        )
        if wave_selection.deferred_undersized_host_kv_wave:
            prefill_batch = list(wave_selection.admitted_uuids)
            deferred_free_pages = sum(
                int(free) + int(reclaimable)
                for free, reclaimable in zip(
                    selection.per_node_host_free,
                    selection.per_node_host_reclaimable
                    or (0,) * selection.num_nodes,
                )
            )
            if self._kv_state is not None:
                self._kv_state.set_watermark_deferral_free_pages(
                    deferred_free_pages
                )
            if rank == 0:
                defer_threshold = (
                    wave_selection.deferred_threshold
                    if wave_selection.deferred_threshold is not None
                    else PrefillScheduler.host_kv_tail_deferral_token_threshold(
                        selection.group_compute_token_budget
                    )
                )
                logging.info(
                    "[PREFILL] Deferring undersized host_kv_pages tail wave "
                    "(admitted=%d/%d, admitted_prompt_tokens=%d, threshold=%s, "
                    "deferred_free_pages=%d; buffered decode work exists, "
                    "exiting prefill to decode)",
                    wave_selection.deferred_admitted_count,
                    wave_selection.cap_record.candidates_offered,
                    wave_selection.deferred_admitted_prompt_tokens,
                    defer_threshold,
                    deferred_free_pages,
                )
        elif self._kv_state is not None:
            self._kv_state.set_watermark_deferral_free_pages(None)

        admission_state = (
            tuple(per_node_host_free),
            tuple(per_node_host_total),
            None
            if per_rank_sequence_free is None
            else tuple(per_rank_sequence_free),
            None
            if per_node_sequence_free is None
            else tuple(per_node_sequence_free),
            tuple(
                (
                    candidate.uuid,
                    candidate.node_id,
                    candidate.is_evicted,
                    required_pages[candidate.uuid],
                )
                for candidate in selection.candidates
            ),
            tuple(per_node_prefix_pressure),
            reclaim_outcome,
            admission_live,
        )
        admission_selection = selection

        if rank == 0:
            n_evicted = sum(
                1
                for u in prefill_batch
                if global_batch.get_sequence(u).status == SequenceStatus.EVICTED
            )
            logging.info(
                f"[PREFILL] Selected {len(prefill_batch)} sequences "
                f"({n_evicted} recompute from eviction)"
            )

        wave_ordinal = record_prefill_binding_cap(
            wave_ordinal=wave_ordinal,
            binding_cap_counts=prefill_state.binding_cap_counts,
            rank=rank,
            record=wave_selection.cap_record,
        )

        prefill_state.update_admission_state(
            state=admission_state,
            selection=admission_selection,
            totals=prepared_admission_totals,
            live=admission_live,
            reservation_outcome=reservation_outcome,
        )
        prefill_state.record_wave(wave_ordinal=wave_ordinal)
        return prefill_batch

    def _adopt_mirrored_trajectory_arenas(self, arenas: dict) -> None:
        traj = self._require_traj_store()
        committer = traj.get_or_build_committer(
            rank_ctx=self._rank_ctx, kv_state=self._kv_state,
            prefix_reuse=self._prefix_reuse, core_engine=self._core_engine,
            parallel_manager=self._parallel_manager,
        )
        traj.adopt_mirrored_arenas(arenas, committer=committer)

    def _config_prefill_for_batch(
        self,
        prefill_uuids: List[str],
        *,
        token_cap: int,
        assign_decode_dp_groups: Callable,
        decode_ctx: DecodePhaseContext,
        desired_phase_key: Callable,
        install_prefill_weight_copy_pipeline: Callable,
        persistent_phase_enabled: Callable,
        request_phase_instance_reuse: Callable,
        transition_phase: Callable,
        phase_prefill_profile: Optional[Callable] = None,
        phase_prefill_debug: Optional[Callable] = None,
        trajectory_commit_requested: Optional[Callable] = None,
        trajectory_slot: Optional[Callable] = None,
        check_local_binding_matches_group: Optional[Callable] = None,
        owns_local_sequence: Optional[Callable] = None,
        owns_prefill_sequence: Optional[Callable] = None,
        set_phase: Optional[Callable] = None,
        attn_group_size: Optional[int] = None,
        host_view_is_dual: Optional[Callable[[], bool]] = None,
    ) -> None:
        """Configure prefill phase for a batch of sequences."""
        start_time = time.perf_counter()
        rank_ctx = self._require_rank_ctx()
        rank = int(rank_ctx.rank)
        local_rank = int(rank_ctx.local_rank)
        world_size = int(rank_ctx.world_size)
        group_size = self._attn_group_size(attn_group_size)
        global_batch = self._global_batch
        device = self._config.torch_device
        enable_prefix_cache = bool(self._config.enable_prefix_cache)
        phase_rt = self._require_phase_runtime()
        prefix_reuse = self._require_prefix_reuse()
        traj = self._require_traj_store()
        seq_table = self._require_seq_table()
        uuid_to_local_map = seq_table.uuid_to_local
        parallel_manager = self._parallel_manager

        desired_key = desired_phase_key(
            "prefill", wave_uuids=tuple(prefill_uuids)
        )
        prefill_sequences = [
            global_batch.get_sequence(uuid)
            for uuid in prefill_uuids
            if global_batch.get_sequence(uuid) is not None
        ]
        # Read the wave-published phase debug and profile state after
        # desired_phase_key resolves it.
        _prefill_debug = (
            self._phase_prefill_debug()
            if phase_prefill_debug is None
            else phase_prefill_debug()
        )
        prefill_profile_enabled = (
            bool(phase_rt.phase_prefill_profile)
            if phase_prefill_profile is None
            else phase_prefill_profile()
        )
        persistent = persistent_phase_enabled()
        if not persistent:
            request_phase_instance_reuse()
        if rank == 0:
            logging.info(
                f"[PREFILL] Configuring prefill phase for {len(prefill_uuids)} sequences"
            )

        in_decode = global_batch.get_sequences_by_status(SequenceStatus.IN_DECODE)
        on_hold = global_batch.get_sequences_by_status(SequenceStatus.ON_HOLD)
        prefilling = global_batch.get_sequences_by_status(SequenceStatus.PREFILLED)
        if (in_decode or on_hold) and BATCHGEN_CB_DEBUG:
            logging.debug(
                f"Rank {rank}: _config_prefill_for_batch called while "
                f"{len(in_decode)} IN_DECODE, {len(on_hold)} ON_HOLD, {len(prefilling)} PREFILLED sequences exist. "
                "This is a decode-to-prefill transition."
            )
            for uuid in (in_decode + on_hold)[:5]:
                seq = global_batch.get_sequence(uuid)
                logging.debug(
                    f"Rank {rank}: Affected seq {seq.uuid[:8]}: "
                    f"status={seq.status.name}, decoded_len={seq.decoded_length}, "
                    f"ctx_len={seq.current_context_length}, gpu_pages={seq.gpu_pages_allocated}, "
                    f"had_initial={seq.had_initial_gpu_reservation}"
                )

        pending_kv_append_tasks = self._async_dma.pending_kv_append_tasks
        if pending_kv_append_tasks:
            logging.info(
                f"Rank {rank}: Flushing {len(pending_kv_append_tasks)} pending KV append tasks before prefill config"
            )
            self._kv_engine._wait_pending_kv_append_tasks(decode_ctx, async_dma=self._async_dma)
            torch.cuda.synchronize(device)

        switch_index = phase_rt.phase_mem_switch_index
        assign_decode_dp_groups(prefill_uuids)
        if phase_rt.live_phase_key != desired_key:
            self._obs._log_prefill_entry_hbm(decode_ctx, "BEFORE")
        phase_changed, resumed = transition_phase(desired_key)
        if phase_changed:
            self._obs._log_prefill_entry_hbm(decode_ctx, "AFTER")
        if phase_changed and not resumed:
            self._obs._log_phase_memory_ledger(
                decode_ctx, "after_configure_prefill",
                decode_model=self._model, phase_mem_switch_index=switch_index,
            )
        if phase_changed:
            if set_phase is None:
                phase_rt.update_phase_state(phase="prefill")
            else:
                set_phase("prefill")
            # The pipeline allocates the weight ring outside the torch allocator.
            install_prefill_weight_copy_pipeline(prefill_profile_enabled)
            if enable_prefix_cache:
                self._measure_prefill_prefix_kv_budget(
                    attn_group_size=group_size,
                    host_view_is_dual=host_view_is_dual,
                )
        else:
            parallel_manager.admit(
                desired_key, AdmitContext(uuids=list(prefill_uuids))
            )

        if (
            phase_changed
            and not persistent
            and prefill_profile_enabled
            and torch.cuda.is_available()
        ):
            torch.cuda.reset_peak_memory_stats(local_rank)

        owns_seq_fn = (
            rank_ctx.owns_sequence
            if owns_local_sequence is None
            else owns_local_sequence
        )
        owns_prefill_fn = (
            owns_prefill_sequence
            if owns_prefill_sequence is not None
            else owns_seq_fn
        )
        if (
            not persistent
            and hasattr(parallel_manager, "prefill_uses_resident_ep")
            and parallel_manager.prefill_uses_resident_ep()
        ):
            local_lengths = [
                int(seq.prompt_length)
                for seq in prefill_sequences
                if owns_prefill_fn(seq)
            ]
            use_l2 = os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"
            predicted_batches, _ = build_prefill_micro_batches(
                local_lengths,
                token_cap,
                l2_balance=use_l2,
            )
            local_max_tokens = max(
                (
                    sum(local_lengths[start:end])
                    for start, end in predicted_batches
                ),
                default=0,
            )
            moe_ntp = self._sync_prefill_moe_rank_counts(
                local_max_tokens,
                reason="prefill_output_preallocate",
            )
            parallel_manager.prepare_resident_ep_prefill_output(
                world_size * moe_ntp
            )

        # (a) All-ranks scalar metadata update for re-entering sequences.
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            if seq.total_decoded_before_eviction == 0:
                continue

            n_old = _reentry_history_length(
                seq.prompt_length,
                seq.original_prompt_length,
                seq.original_max_decode_length,
            )
            if n_old != seq.prompt_length - seq.original_prompt_length:
                raise ValueError(
                    f"[REENTRY_HISTORY] sequence {uuid}: reconstructed "
                    f"history length {n_old} != prompt_length "
                    f"({seq.prompt_length}) - original_prompt_length "
                    f"({seq.original_prompt_length}) = "
                    f"{seq.prompt_length - seq.original_prompt_length}"
                )
            seq.rebase_decoded_length(n_old)
            seq.reentry_decoded_baseline = n_old
            seq.max_decode_length = seq.original_max_decode_length
            seq.eos_reached = False
            if hasattr(seq, "_rep_detected"):
                seq._rep_detected = False

        # (b) Validate retained trajectory and clear legacy marker.
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            if seq.total_decoded_before_eviction == 0:
                continue
            prev_decoded = seq.total_decoded_before_eviction
            seq.log_event(
                SeqEvent.REENTRY_START,
                rank,
                f"new_prompt_len={seq.prompt_length}, prev_decoded={prev_decoded}",
            )
            if traj.trajectory_book is None or not traj.trajectory_book.has_sequence(uuid):
                raise QueryBookPoolCapacityError(
                    f"Rank {rank}: re-entry of {uuid[:8]} has no trajectory slot"
                )
            seq_trajectory_slot = (
                traj.slot_for(seq.uuid)
                if trajectory_slot is None
                else trajectory_slot(seq)
            )
            trajectory_length = traj.trajectory_book.metadata(
                seq_trajectory_slot
            ).token_length
            if trajectory_length < seq.prompt_length:
                raise RuntimeError(
                    f"Rank {rank}: trajectory for {uuid[:8]} is shorter than "
                    f"re-entry prompt ({trajectory_length} < {seq.prompt_length})"
                )
            traj.trajectory_book.begin_reentry_turn(
                seq_trajectory_slot, prompt_length=seq.prompt_length
            )
            seq.evicted_token_ids = None

            if owns_seq_fn(seq) and uuid in uuid_to_local_map:
                refresh_query_book_entry(
                    uuid,
                    seq,
                    query_book=self._query_book,
                    local_of=uuid_to_local_map.get,
                )

            logging.info(
                f"Rank {rank}: Prepared EVICTED seq {uuid[:8]} for re-entry: "
                f"new_prompt={seq.prompt_length}, prev_decoded={prev_decoded}, "
                f"remaining_decode={seq.max_decode_length}, kv_budget={seq.kv_token_budget}"
            )

        assign_decode_dp_groups(prefill_uuids)

        my_prefill_uuids = []
        for uuid in prefill_uuids:
            seq = global_batch.get_sequence(uuid)
            if owns_seq_fn(seq):
                my_prefill_uuids.append(uuid)
                if uuid not in uuid_to_local_map:
                    new_local_idx = bind_query_book_slot(
                        uuid, seq, query_book=self._query_book, table=seq_table,
                    )
                    logging.debug(
                        f"Rank {rank}: Added new sequence {uuid[:8]}... to local maps "
                        f"(local_idx={new_local_idx})"
                    )
        if rank == 0:
            logging.debug(
                "[PREFILL] Host KV reservation already committed before phase config"
            )
        if check_local_binding_matches_group is None:
            seq_table.check_binding_matches_group(
                prefill_uuids,
                "prefill config",
                rank_ctx=rank_ctx,
                get_sequence=global_batch.get_sequence,
            )
        else:
            check_local_binding_matches_group(prefill_uuids, "prefill config")

        decode_group_size = int(rank_ctx.decode_group_size)
        traj.reset_pass_mirror()
        commit_req_fn = (
            self._trajectory_commit_requested
            if trajectory_commit_requested is None
            else trajectory_commit_requested
        )
        mirror_trajectory = (
            decode_group_size > 1
            and enable_prefix_cache
            and commit_req_fn(
                [global_batch.get_sequence(uuid) for uuid in prefill_uuids]
            )
        )
        if decode_group_size > 1:
            from batchgen.worker.prefill_mirror import (
                mirror_group_host_kv as _mirror_group_host_kv,
            )

            _mirror_group_host_kv(
                uuids=my_prefill_uuids,
                trajectory=mirror_trajectory,
                rank_ctx=rank_ctx,
                global_batch=global_batch,
                host_views=traj.host_views_by_group(
                    kv_state=self._kv_state, prefix_reuse=prefix_reuse, core_engine=self._core_engine,
                ),
                adopt_mirrored_trajectory_arenas=(
                    self._adopt_mirrored_trajectory_arenas if mirror_trajectory else None
                ),
                prefill_state=self._prefill_state,
                prefix_reuse=prefix_reuse,
                traj_store=traj,
                group_size=decode_group_size,
                kv_state=self._kv_state,
                core_engine=self._core_engine,
                parallel_manager=self._parallel_manager,
                model_context_length=self._model_context_length,
                prefix_states=prefix_reuse.prefix_sequence_states,
                tap_store=prefix_reuse.tap_store,
                dist_module=dist,
                trajectory_tokens=self._trajectory_tokens,
            )

        if rank == 0:
            logging.info(
                f"[PREFILL] Config completed: {(time.perf_counter() - start_time)*1000:.1f}ms"
            )


def install_prefill_weight_copy_pipeline(
    prefill_profile_enabled: bool,
    *,
    rank: int,
    world_size: int,
    local_rank: int,
    local_world_size: int,
    core_engine,
    parallel_manager,
    weight_passes,
    cross_transport: PrefillTransportProtocol,
    weight_copy_task,
    streamed_sp8_h2d_installed: bool,
    streamed_sp8_weight_copy_fingerprint,
    weight_copy_task_fingerprint: Callable[[object], object],
    daemon_weight_source: bool,
    num_prefill_module_buffer: int,
    shm_prefix: str,
    exchange: Callable[[int, int], Tuple[int, int]],
) -> Tuple[bool, Optional[object]]:
    """Point the H2D copy engine at the prefill weight-copy schedule.

    Returns ``(streamed_sp8_h2d_installed, streamed_sp8_weight_copy_fingerprint)``
    for the caller to bind after the pipeline install completes.
    """
    streamed_sp8 = (
        hasattr(parallel_manager, "prefill_uses_streamed_sp8")
        and parallel_manager.prefill_uses_streamed_sp8()
    )
    sp8_reentry = streamed_sp8 and streamed_sp8_h2d_installed
    weight_passes.close()
    core_engine.stop_h2d_worker()
    cross_transport.stop()
    cross_transport.uninstall_replica_transport(engine=core_engine, rank=rank)
    fingerprint = weight_copy_task_fingerprint(weight_copy_task)
    if sp8_reentry:
        if fingerprint != streamed_sp8_weight_copy_fingerprint:
            raise RuntimeError(
                f"Rank {rank}: streamed-SP8 weight-copy schedule "
                "changed after the H2D pipeline was installed; the "
                "distributed weight schedule no longer matches the rebuilt task"
            )
        core_engine.resume_prefill_buffer()
    else:
        core_engine.reset_prefill_buffer()
    core_engine.reset_weight_stream_profile(prefill_profile_enabled)
    parallel_manager.reset_prefill_profile(prefill_profile_enabled)
    core_engine.set_weight_copy_queue(weight_copy_task)

    def install_replica_transport() -> bool:
        sorted_task = {key: sorted(names) for key, names in weight_copy_task.items()}
        return cross_transport.install_replica_transport(
            rank=rank, world_size=world_size,
            local_rank=local_rank, local_world_size=local_world_size,
            parallel_manager=parallel_manager, daemon_weight_source=daemon_weight_source,
            weight_copy_fingerprint=str(weight_copy_task_fingerprint(sorted_task)),
            engine=core_engine, num_prefill_module_buffer=num_prefill_module_buffer,
            shm_prefix=shm_prefix, exchange=exchange,
        )

    if not streamed_sp8 and any(weight_copy_task.values()):
        install_replica_transport()
    if streamed_sp8 and any(weight_copy_task.values()):
        cross_transport.install_plan(
            parallel_manager,
            weight_copy_task,
            rank,
            world_size,
            local_rank,
            local_world_size,
        )
        if (
            cross_transport.plan is not None
            and getattr(parallel_manager, "cross_seam_enabled", None) is not None
            and parallel_manager.cross_seam_enabled()
        ):
            if install_replica_transport():
                core_engine.replica_cross_enable()
                cross_transport.start(
                    parallel_manager,
                    weight_copy_task,
                    core_engine,
                    rank,
                    local_rank,
                )
    if any(weight_copy_task.values()):
        core_engine.start_h2d_worker()
    return streamed_sp8, (fingerprint if streamed_sp8 else None)


def install_prefill_prepack_metadata(
    attn_wrapper_cls,
    attn_wrapper_base_cls,
    phase_state,
    batch_cu_seqlens,
    batch_max_seqlen,
    batch_num_seqs,
    batch_seq_lengths,
    batch_position_ids_flat,
    batch_spans,
    prefix_materialization,
    batch_full_seq_lengths,
    batch_compute_cached,
    batch_attached_tokens,
) -> None:
    """Install one prepacked micro-batch's metadata on the attention wrappers."""
    phase_state.bind_prepack(
        attn_wrapper_cls,
        prepack_mode=True,
        prepack_cu_seqlens=batch_cu_seqlens,
        prepack_max_seqlen=batch_max_seqlen,
        prepack_num_sequences=batch_num_seqs,
        prepack_seq_lengths=batch_seq_lengths,
    )
    phase_state.bind_step(
        attn_wrapper_cls,
        position_ids=batch_position_ids_flat,
        cur_batch=prefill_sequence_spans_to_global_seq_ids(batch_spans),
    )
    phase_state.bind_prepack(
        attn_wrapper_base_cls,
        prepack_mode=True,
        prepack_cu_seqlens=batch_cu_seqlens,
        prepack_max_seqlen=batch_max_seqlen,
        prepack_num_sequences=batch_num_seqs,
        prepack_seq_lengths=batch_seq_lengths,
        prepack_full_seq_lengths=(
            batch_full_seq_lengths
            if prefix_materialization is not None
            else None
        ),
        prepack_compute_cached_tokens=(
            batch_compute_cached
            if prefix_materialization is not None
            else None
        ),
        prepack_attached_tokens=(
            batch_attached_tokens
            if prefix_materialization is not None
            else None
        ),
        prefill_prefix_materialization=prefix_materialization,
    )
    phase_state.bind_step(
        attn_wrapper_base_cls,
        position_ids=batch_position_ids_flat,
        cur_batch=attn_wrapper_base_cls.current_phase_state().cur_batch,
    )
