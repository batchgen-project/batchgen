import concurrent.futures
import copy
import functools
import hashlib
import json
import psutil
import logging
import math
import os
import socket
import threading
import sys
import time
from typing import (
	AbstractSet,
	Callable,
	Dict,
	List,
	Mapping,
	Optional,
	Sequence,
	Set,
	Tuple,
)

import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from tqdm import tqdm
from batchgen.config.layer_truncation import require_layer_truncation_applied
from batchgen.config.model_registry import DEBUG_KEY_REGISTRY, load_config
from batchgen.config.tokenizer_registry import load_tokenizer
from batchgen.deprecation import LegacyInferenceDeprecated
from batchgen.config.config import detect_gpu_arch
from batchgen.gemm.deepgemm_pdl_policy import apply_deepgemm_pdl

# Use new wrapper system - Attn_Wrapper/Expert_Wrapper are aliases for backward compatibility
from batchgen.models.wrappers import BaseModuleWrapper, AttnWrapperBase, ExpertWrapperBase
# The one module that assigns the wrappers' per-phase class attributes.
from batchgen.models.wrappers import phase_state
# Phase C: GLM-5-specific ClassVars (dispatch_trace_*, _dsa_short_count,
# glm5_decode_*_slot_indices, glm5_dsa_*) live on GLM5AttnWrapper, not
# AttnWrapperBase, per audit §A finding #8.
from batchgen.models.glm.glm5.wrappers import GLM5AttnWrapper
# Captured-span policy, shared with the Triton prewarm so the kernels warmed
# before capture are the ones the capture compiles.
from batchgen.config.graph_span_policy import (
	GRAPH_CONTEXT_STATICS_BUDGET_BYTES,
)
# Aliases for backward compatibility with existing code
Attn_Wrapper = AttnWrapperBase
Expert_Wrapper = ExpertWrapperBase

from .config.config import EngineConfig

from batchgen.parameter_server_client import ParameterServerClient
from batchgen import lifespan


from batchgen.lifespan import SeqEvent

REP_DETECTION = os.environ.get("BATCHGEN_REP_DETECTION", "1") == "1"

# --- Bounded decode-step token wait (see _wait_decode_tokens) --------------
# A rank whose peer died mid-decode blocks in the per-step token-event sync far
# below Python, where no flag check can retire it, and aborting the dead
# communicator does not reliably release it: the survivors then burn the
# supervisor's whole grace window.  The wait is therefore a poll.  It costs
# the same class of CPU as the blocking call it replaces: torch creates its CUDA
# events with ``blocking=False`` by default (torch/cuda/streams.py Event.__new__)
# and only a blocking event carries ``cudaEventBlockingSync``
# (torch/csrc/jit/cuda/cuda.h), so cudaEventSynchronize already busy-spins in
# the driver rather than parking the thread.
#
# The spin budget keeps the healthy fast path flat -- a decode step's readback
# lands well inside it, so the common case is a handful of cudaEventQuery calls
# and no sleep, no probe read at all.
_DECODE_EVENT_SPIN_BUDGET_S = 0.002
_DECODE_EVENT_POLL_INTERVAL_S = 1e-4
# ``_wait_decode_tokens``' two outcomes (_DECODE_WAIT_COMPLETED /
# _DECODE_WAIT_ABANDONED) have one owner, decode_engine, imported below.
# Returned by _finish_deferred_decode_step when the cohort teardown flag was
# seen after the step's host-KV drain (the deferred twin of the post-drain
# flag check in the undeferred step).
_DECODE_STEP_SHUTDOWN = "shutdown"

# --- Deferred sampled-token readback (depth-1 decode pipeline) -------------
# True: the decode loop enqueues step N+1 before it waits on step N's sampled
# tokens, then does step N's token-consuming host work (trajectory append,
# stop decisions) while step N+1 runs on the GPU. The next step's input ids
# are already a device tensor and its per-row metadata advances by one per
# live row regardless of the token value, so only the host bookkeeping is
# deferred, and every consumer of host tokens (page boundary, input-id
# rebuild, loop exit) drains the pending step first. Stop decisions lag by at
# most the one step that is already computed for every finished row anyway
# (finished rows stay in the batch until the next boundary and are skipped by
# the completed-row mask), so emitted tokens are unchanged.
# False: the undeferred step exactly as before (byte-identical behavior).
# Read at call time, so it can be flipped on the module.

def _check_repeating_pattern(token_ids: torch.Tensor, decoded_length: int,
                              min_pattern: int = 2, max_pattern: int = 100,
                              min_count: int = 32) -> bool:
	"""Check if the tail of token_ids has a repeating N-gram pattern.

	Scans pattern lengths from min_pattern to max_pattern. Returns True if
	the last (pattern_len * min_count) tokens consist of the same pattern
	repeated min_count times.
	"""
	if decoded_length < min_pattern * min_count:
		return False
	max_check = min(max_pattern + 1, decoded_length // min_count + 1)
	for pattern_len in range(min_pattern, max_check):
		is_repeat = True
		for offset in range(pattern_len):
			target = token_ids[decoded_length - 1 - offset].item()
			for rep in range(1, min_count):
				if token_ids[decoded_length - 1 - offset - pattern_len * rep].item() != target:
					is_repeat = False
					break
			if not is_repeat:
				break
		if is_repeat:
			return True
	return False

def _repetition_check_enabled(seq) -> bool:
	"""Per-request gate for the repetition breaker.

	ignore_eos declares the content irrelevant and the length contract binding
	(fixed-shape benchmark semantics): the breaker's premise — reclaiming
	capacity from degenerate tokens the caller did not want — is void, so the
	check is disabled for that sequence. Requests without ignore_eos keep the
	breaker unchanged.
	"""
	return not seq.ignore_eos


def _admitted_prompt_ids(entry: dict) -> torch.Tensor:
	"""The prompt token ids one admission entry carries, as a CPU int32 tensor.

	The server builds every prompt's ids (``batch_scheduler.prompt_ids_array``)
	and sends them as a 1-D int32 numpy array; the returned tensor shares its
	memory. Anything else is a producer defect and raises.
	"""
	token_ids = entry.get("input_ids")
	if not (
		isinstance(token_ids, np.ndarray)
		and token_ids.ndim == 1
		and token_ids.dtype == np.int32
	):
		raise TypeError(
			f"admission entry {entry.get('request_id')!r}: input_ids must be a "
			f"1-D int32 numpy array, got {type(token_ids).__name__}"
			+ (
				f" of shape {token_ids.shape} and dtype {token_ids.dtype}"
				if isinstance(token_ids, np.ndarray) else ""
			)
		)
	return torch.from_numpy(token_ids)

from tqdm import trange
import gc
import numpy as np
from datetime import timedelta
from contextlib import contextmanager
from dataclasses import dataclass
import torch.distributed._symmetric_memory as symm_mem
from batchgen.distributed.utils import StatelessProcessGroup
from batchgen.distributed.device_communicators.pynccl import PyNcclCommunicator


from .utils import torch_gpu_mem_usage, create_position_ids_from_attention_mask
from .get_initializer import get_initializer
from .get_parallel_strategy_manager import get_parallel_strategy_manager
from batchgen.prefill.batch_order import (
	batch_matches_expected_uuid_order,
	build_prefill_sequence_spans,
	local_indices_to_uuid_order,
	prefill_sequence_spans_to_cu_seqlens,
	prefill_sequence_spans_to_global_seq_ids,
)
from batchgen.memfd import create_memfd
from batchgen.query_book import (
	QueryBook,
	QueryBookPoolCapacityError,
	bind_query_book_slot,
	ensure_query_book,
	release_query_book_slot,
	reset_query_book,
)
from batchgen.config.decode_strategy import DecodeStrategy, strategy_for
from batchgen.config.legacy_kv_accounting import legacy_past_kv_byte_size
from batchgen.worker.graph_runtime import GraphRuntime
from batchgen.worker.trajectory_store import TrajectoryStore
from batchgen.worker.prefix_reuse_state import PrefixReuseState
from batchgen.worker import decode_engine as _decode_engine
from batchgen.worker.decode_engine import (
	BATCHGEN_CB_DEBUG,
	BATCHGEN_DECODE_ASSERT,
	BATCHGEN_MULTI_BATCH_DIAG,
	_DECODE_WAIT_ABANDONED,
	_DECODE_WAIT_COMPLETED,
	DecoupledGpuDecode,
)
from batchgen.worker.prefill_engine import PrefillEngine, _UNSET
from batchgen.worker.worker_lifecycle_engine import (
	WorkerLifecycleEngine,
	build_rank_context,
	release_decode_graph_state,
	unregister_fp8_weights,
	verify_manager_phase_contract,
)
from batchgen.worker.step_observability_engine import StepObservabilityEngine
from batchgen.worker.rank_sync_engine import (
    CommunicatorContext,
    PortRangeContext,
    PrefillMoeContext,
    QuiesceContext,
    RankSyncEngine,
)


from batchgen.worker.rank_context import RankContext, node_of_rank
from batchgen.worker.sequence_table import SequenceTable
from batchgen.worker.gpu_residency import GpuResidencySet
from batchgen.utils import config_torch_module_initializer
from batchgen.config.model_name_utils import (
	is_kimi_k25_backend_model,
	# Re-exported for the worker main loop: which served ids take the
	# pre-readiness startup is a model-name fact (exact ids, not a family).
	runs_startup_before_readiness,
)
from batchgen.config.cuda_graph_flag_policy import (
	cli_enables_whole_model_graph,
	glm5_any_cuda_graph_requested,
	glm5_whole_model_cuda_graph_requested,
	require_cuda_graph_flag_supported,
)
from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVCacheManager
from batchgen.native_loader import core_engine
from batchgen.worker.indexing import IndexLookupRequest, IndexManager
from batchgen.worker.completion import CompletionContext, CompletionHandler
from batchgen.worker.sync import (
	SyncContext,
	SyncCoordinator,
	TorchDistCollectiveBackend,
)
from batchgen.worker.prefill import (
	PrefillProgressGuard,
	PrefillSelectionRequest,
	describe_prefill_blockers,
	host_kv_eviction_enabled,
)
from batchgen.worker.host_rebalancer import HostKVRebalancer
from batchgen.worker.startup_phases import NULL_STARTUP_PHASE_REPORTER
from batchgen.worker import startup_transient as _startup_transient
from batchgen.worker.boundary import (
	BoundaryDecisionRequest,
	BoundaryHandler,
	BoundarySeqMeta,
)
from batchgen.worker.decode import (
	DecodeBatchRequest,
	DecodeCapacitySnapshot,
)
from batchgen.cuda_graph.buckets import (
	DecodeWidthExceedsGraphBucketError,
	check_decode_width_within_buckets,
	decode_graph_bucket_sizes,
)
from batchgen.worker.shared_prefix_charge import (
	SharedPrefixLedger,
)
from batchgen.config.max_model_len import (
	SequenceLengthCapacity, resolve_max_model_len, verify_max_model_len,
)
from batchgen.worker.kv_manager import (
	GPU_KV_POOL_HEADROOM_GB,
	KVCacheManager,
	KVStats,
	KVUtilizationRequest,
	MigrationCandidate,
	MigrationPlanRequest,
	PageTableCapacityRequest,
	WatermarkTriggerRequest,
)
from batchgen.worker.kv_plan import (
	NodeCapacityReport,
	credit_reclaimable_pages,
	effective_chunk_size,
	host_capacity_due,
	prefill_owner_demand_pages,
	provisional_pool_gb,
	verdict_node_capacity,
)
from batchgen.worker.sampling_residency import DecodeSamplingResidency
from batchgen.eventlog.counters import STEP_COUNTERS_INTERVAL_S, StepCounters
from batchgen.worker.decode_profile import (
	DecodeProfileCapture,
	open_torch_decode_profiler,
)
from batchgen.worker.step_timing import (
	FORWARD_EVENT_RING_SLOTS,
	ForwardEventRing,
	accumulate_decode_step_split,
	format_decode_step_split,
	new_decode_step_split,
)
from batchgen.phase_lifecycle import (
	PHASES,
	AdmitContext,
	ExitMode,
	PhaseEnterContext,
	PhaseKey,
	verify_phase_contract,
)
from batchgen.worker.deferred_readback import (
	DeferredTokenReadbackError,
	PendingDecodeStep,
	TokenReadbackRing,
	deferred_decode_step_marks,
)
import dataclasses as _dataclasses

from batchgen.kv_cache.host_kv_mananger_config import (
	build_host_kv_config,
	build_host_kv_worker_view,
	is_dsa_model,
)
from batchgen.kv_cache.dual_kv_cache_coordinator import (
	DualKVCacheCoordinator,
	DualPoolPageKeys,
)
from batchgen.kv_cache.dual_host_kv_coordinator import DualAsyncKVTask, DualHostKVCoordinator
from batchgen.server_debug_state import DebugState, format_log_line as format_debug_state_log_line
from batchgen.sequence import SequenceBatch, SequenceEntry, SequenceStatus, configure_page_buffers
from batchgen_kernels import post_readiness
from batchgen.worker.admission.plan import (
	StatusEdge,
	update_batch_status,
)
from batchgen.worker.admission.context import (
	DecodePhaseContext,
	PrefillPhaseContext,
	RankFacts,
	SchedulingState,
)
from batchgen.models.wrappers.phase_state import (
	claim_process_phase_state,
	release_process_phase_state,
)
# The page-buffer sizes are module globals that configure_page_buffers()
# rebinds at worker init; read them through the module at use time, never
# import them by value (that binds the import-time defaults).
import batchgen.sequence as _sequence_module
from batchgen.kv_cache.host_kv_health import format_host_kv_health
from batchgen.worker.kv_capacity_engine import KVCapacityEngine, _DualKVLoadPointers
from batchgen.prefill.prepack import (
	prepack_sequences,
	unpack_last_token_logits,
	get_prepack_stats,
	PrepackMetadata,
	build_prefill_micro_batches,
)

# Import modularized components
# FastBoundaryTimingStats: Timing dataclass for page boundary operations
from batchgen.continuous_batching import (
	AdaptiveChunkSizer,
	BoundaryDecisions,
	FastBoundaryTimingStats,
	host_kv_owner_reports,
)
# sample_tokens: Token sampling with temperature/top_p support
from batchgen.sampling import sample_tokens
# Migration data structures for KV cache migration between nodes
from batchgen.worker.kv_migration_types import MigrationOp

# BATCHGEN_CB_DEBUG / BATCHGEN_DECODE_ASSERT / BATCHGEN_MULTI_BATCH_DIAG are
# evaluated once, by their single owner decode_engine (imported above).

# Force synchronous KV offload (disable deferred flush) for debugging
BATCHGEN_SYNC_KV = os.environ.get("BATCHGEN_SYNC_KV", "0") == "1"


# Decode budget the startup pass uses. max_decoding_length only sizes scheduler
# hints at this point; the real per-batch value arrives with the pool "init"
# message, which re-enters Init() before any sequence is admitted.
_K3_STARTUP_MAX_DECODING_LENGTH = 4096

# Decode preemption configuration (DEPRECATED: use CLI args instead)
# --host-kv-watermark: Default 70% (when free slots exceed this threshold, prefill is prioritized)
# --enable-decode-preemption / --no-decode-preemption: Default enabled
ENABLE_DECODE_PREEMPTION = os.environ.get('BATCHGEN_ENABLE_DECODE_PREEMPTION', '1') == '1'  # Default ON

# Note: Generic Scheduler removed - config is now created by model-specific Planner in initializer


class _DualAsyncLoadTask:
	"""Forwards .wait() to both primary and aux async KV load tasks.

	Either side may be None (non-DSA model or aux-disabled diagnostic mode);
	.wait() skips None. Used by mid-decode paths where we must ensure
	both caches are on-GPU before the next decode step reads them.
	"""
	__slots__ = ("_primary", "_aux")

	def __init__(self, primary_task, aux_task):
		self._primary = primary_task
		self._aux = aux_task

	def wait(self):
		if self._primary is not None:
			self._primary.wait()
		if self._aux is not None:
			self._aux.wait()


class _WeightPasses:
	"""Runs every model forward that can consume streamed weights inside one
	weight pass of the core engine.

	A weight pass is one traversal of every installed weight-copy list, i.e.
	one forward; ``get_weights`` fails outside one. Inside ``scope()``,
	``begin()`` arms the pass of the forward about to run and ``end()`` closes
	it once that forward has consumed its modules. ``begin(carry=True)`` also
	arms the pass of the forward that follows, so the producer can continue
	into its first layers while this one finishes; the next ``begin()`` takes
	that pass instead of arming one. Leaving the scope normally cancels and
	ends a carried pass whose forward will not run. Leaving it by an
	exception aborts every open pass instead: ending one waits for the
	producer to drain it, which a sibling rank stuck in a collective can
	stall until the engine's stall timeout. Either way no pass crosses a phase
	boundary. Pass 0 means nothing is installed and costs no engine call.
	"""

	_COUNTED = ("copied", "skipped", "released_on_landing")

	def __init__(self, core_engine, rank):
		self._core_engine = core_engine
		self._rank = rank
		self._phase = None
		self._current = None
		self._carried = None
		self._carried_produce_only = False
		# Debug skew (debug_state.weight_pass_end_delay): this
		# rank sleeps before closing each prefill pass, so its siblings run
		# ahead exactly where a per-rank stop used to strand the node daemon.
		self.end_delay_s = 0.0
		# Summed end_weight_pass reports of the current (or last) scope.
		self.totals = self._empty_totals()

	@classmethod
	def _empty_totals(cls):
		totals = {name: {} for name in cls._COUNTED}
		totals["passes"] = 0
		totals["carried"] = 0
		return totals

	@classmethod
	def _describe(cls, record):
		def per_type(counts):
			return ",".join(
				f"{name}:{int(counts[name])}" for name in sorted(counts)
			) or "-"

		return " ".join(
			[f"{name}={per_type(record[name])}" for name in cls._COUNTED]
			+ [f"carried={int(record['carried'])}"]
		)

	@contextmanager
	def scope(self, phase):
		"""One forward loop; every pass it armed is closed on the way out."""
		if self._phase is not None:
			raise RuntimeError(
				f"Rank {self._rank}: a {phase} weight-pass scope was opened "
				f"inside the {self._phase} one"
			)
		self._phase = phase
		self.totals = self._empty_totals()
		try:
			yield self
		except BaseException as error:
			try:
				self._abort()
			except BaseException:
				# The forward's failure stays the error raised; the cleanup
				# failure becomes its context.
				raise error
			raise
		else:
			self.close()
		finally:
			self._phase = None

	def begin(self, carry=False, produce_only=False):
		"""Open the pass of the forward about to run.

		produce_only: a group-alignment padding pass -- this rank runs no
		forward; the producer publishes its owned records and declines its
		pulls. The mark happens inside begin_weight_pass (same lock the
		producer reads), so no record is pulled before the pass is marked.
		A pass carried from a real forward must not become produce-only.
		"""
		if self._phase is None:
			raise RuntimeError(
				f"Rank {self._rank}: a weight pass was begun outside a scope"
			)
		if self._current is not None:
			raise RuntimeError(
				f"Rank {self._rank}: weight pass {self._current} was not ended "
				"before the next forward began"
			)
		if self._carried is not None:
			if produce_only != self._carried_produce_only:
				raise RuntimeError(
					f"Rank {self._rank}: pass {self._carried} was carried as "
					f"produce_only={self._carried_produce_only} and cannot "
					f"begin as produce_only={produce_only}"
				)
			self._current, self._carried = self._carried, None
		else:
			self._current = self._core_engine.begin_weight_pass(
				produce_only=produce_only
			)
		if carry and self._current != 0:
			self._carried = self._core_engine.begin_weight_pass(
				produce_only=produce_only
			)
			self._carried_produce_only = produce_only

	def end(self):
		"""Close the pass of the forward that just ran."""
		if self._current is None:
			raise RuntimeError(f"Rank {self._rank}: no weight pass to end")
		if self._current != 0:
			if self._phase == "prefill" and self.end_delay_s > 0:
				time.sleep(self.end_delay_s)
			self._record(self._core_engine.end_weight_pass(self._current))
		self._current = None

	def close(self):
		"""Cancel and end every pass still open: a carried pass whose forward
		will not run."""
		if self._current is not None:
			self._abandon(self._current)
			self._current = None
		if self._carried is not None:
			self._abandon(self._carried)
			self._carried = None
		if self._phase == "decode" and self.totals["passes"]:
			logging.info(
				"[WEIGHT_PASS] rank %d decode passes=%d %s",
				self._rank,
				self.totals["passes"],
				self._describe(self.totals),
			)

	def _abandon(self, pass_id):
		if pass_id != 0:
			self._core_engine.cancel_weight_pass(pass_id)
			self._record(self._core_engine.end_weight_pass(pass_id))

	def _abort(self):
		"""Drop the passes of a forward that raised without draining them.

		Draining would make the producer retire every remaining module, and a
		node-daemon module retires only once the daemon hands it over, which
		needs the sibling ranks this one has stopped matching. The producer is
		stopped instead (a stop is bounded), and the engine frees every slot
		and drops every open pass. A producer failure raised by the stop is
		chained, never lost. The producer restarts with the next phase
		install; a distributed schedule cannot be resumed and refuses it.
		"""
		open_passes = [p for p in (self._current, self._carried) if p]
		self._current = None
		self._carried = None
		if not open_passes:
			return
		try:
			self._core_engine.stop_h2d_worker()
		finally:
			report = self._core_engine.abort_weight_passes()
			logging.warning(
				"[WEIGHT_PASS] rank %d %s passes %s aborted: %s",
				self._rank,
				self._phase,
				open_passes,
				report,
			)

	def _record(self, report):
		self.totals["passes"] += 1
		for name in self._COUNTED:
			counts = self.totals[name]
			for module_type, count in report[name].items():
				counts[module_type] = counts.get(module_type, 0) + int(count)
		self.totals["carried"] += int(report["carried"])
		# Every rank logs its own passes: node validation compares ranks.
		if self._phase == "prefill":
			logging.info(
				"[WEIGHT_PASS] rank %d pass %d %s",
				self._rank,
				int(report["pass"]),
				self._describe(report),
			)



class NodeSharedMemfd:
	"""One node's anonymous memfd for the QueryBook ``input_ids`` table.

	``fd`` is this rank's own descriptor onto the region: the creator's memfd
	itself, or the handle an attacher got from ``/proc/<creator>/fd/<N>``. The
	region carries no name anywhere in the filesystem, so the kernel reclaims
	it with the last mapping however the processes died.

	``release_fd`` drops only the descriptor. ``mapping`` deliberately stays
	open: views handed out before a pool grow may still be live, and unmapping
	under them would segfault. The mapping itself keeps the memfd alive, so a
	released fd never shortens the region's life.
	"""

	def __init__(self, fd: int, mapping):
		self.fd = fd
		self.mapping = mapping

	def release_fd(self) -> None:
		if self.fd < 0:
			return
		try:
			os.close(self.fd)
		except OSError:
			pass
		self.fd = -1


def allocate_node_shared_int64(
	label: str,
	rows: int,
	width: int,
	is_creator: bool,
	exchange,
	barrier,
) -> Tuple[torch.Tensor, NodeSharedMemfd]:
	"""Map ONE int64 ``[rows, width]`` CPU tensor per node into every worker.

	The prompt ids are identical on every rank (every rank receives them in the
	admission message, ``_bind_admitted_prompts``), so each worker used to hold its own
	private copy of the same input-ids table — ``world_size`` duplicates of the
	same bytes, which is what OOM-killed the node.

	``is_creator`` must be true on exactly one rank per node. The creator makes
	an UNNAMED memfd (``ftruncate`` guarantees it is zero-filled, matching the
	``torch.zeros`` it replaces) and the rest open it through
	``/proc/<creator_pid>/fd/<N>``. ``label`` never names an object: it is only
	the ``memfd:`` tag that shows up in ``/proc/<pid>/fd`` and ``/proc/<pid>/maps``.

	``exchange(pid, fd) -> (creator_pid, creator_fd)`` publishes this rank's
	identity and returns the node creator's. It must synchronize — the creator's
	memfd only exists once it has entered — which is why it REPLACES the barrier
	that used to sit here rather than adding to it. ``barrier`` still guards the
	other end: no fd may be released until every rank has mapped the region.

	Returns ``(tensor, memfd)``. The caller MUST keep ``memfd`` alive for as long
	as the tensor is reachable: the tensor points straight into the mapping.
	"""
	import mmap

	nbytes = rows * width * 8
	fd = -1
	if is_creator:
		fd = create_memfd(label)
		os.ftruncate(fd, nbytes)
	creator_pid, creator_fd = exchange(os.getpid(), fd)
	if not is_creator:
		if creator_pid < 0 or creator_fd < 0:
			raise RuntimeError(
				f"no rank published a memfd for the '{label}' input_ids region "
				f"(got pid={creator_pid}, fd={creator_fd})"
			)
		fd = os.open(
			f"/proc/{creator_pid}/fd/{creator_fd}", os.O_RDWR | os.O_CLOEXEC
		)
	try:
		size = os.fstat(fd).st_size
		if size < nbytes:
			raise QueryBookPoolCapacityError(
				f"shared input_ids memfd '{label}' is {size} bytes, "
				f"need {nbytes} ({rows} rows x {width} tokens x 8B)"
			)
		mapping = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
	except BaseException:
		os.close(fd)
		raise
	# Admissions can later mutate this persistent mapping outside InferenceMode.
	with torch.inference_mode(False):
		buf = torch.frombuffer(mapping, dtype=torch.int64, count=rows * width).view(rows, width)
	# Nobody may release an fd until every rank has mapped it.
	barrier()
	return buf, NodeSharedMemfd(fd, mapping)


def allocate_node_shared_tensor(
	label: str,
	rows: int,
	width: int,
	dtype: torch.dtype,
	is_creator: bool,
	exchange,
	barrier,
) -> Tuple[torch.Tensor, NodeSharedMemfd]:
	"""Map one anonymous node-shared CPU tensor into every local worker.

	The creator publishes its memfd identity through ``exchange``. All ranks
	then map the same fixed-size region and wait at ``barrier`` before any
	caller can release its descriptor. This is the int32 counterpart of the
	legacy int64 input table helper and is used by the unified trajectory book.
	"""
	import mmap
	if dtype not in (torch.uint8, torch.int32, torch.int64):
		raise ValueError(f"unsupported shared tensor dtype: {dtype}")
	if rows <= 0 or width <= 0:
		raise ValueError(f"shared tensor shape must be positive, got ({rows}, {width})")
	element_bytes = torch.empty((), dtype=dtype).element_size()
	nbytes = rows * width * element_bytes
	fd = -1
	if is_creator:
		fd = create_memfd(label)
		os.ftruncate(fd, nbytes)
	creator_pid, creator_fd = exchange(os.getpid(), fd)
	if not is_creator:
		if creator_pid < 0 or creator_fd < 0:
			raise RuntimeError(
				f"no rank published a memfd for '{label}' "
				f"(got pid={creator_pid}, fd={creator_fd})"
			)
		fd = os.open(f"/proc/{creator_pid}/fd/{creator_fd}", os.O_RDWR | os.O_CLOEXEC)
	try:
		size = os.fstat(fd).st_size
		if size < nbytes:
			raise QueryBookPoolCapacityError(
				f"shared memfd '{label}' is {size} bytes, need {nbytes}"
			)
		mapping = mmap.mmap(fd, nbytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
		with torch.inference_mode(False):
			buf = torch.frombuffer(mapping, dtype=dtype, count=rows * width).view(rows, width)
	except BaseException:
		os.close(fd)
		raise
	barrier()
	return buf, NodeSharedMemfd(fd, mapping)


class QueryBookBufferPool:
	"""Pre-allocated contiguous buffers for query book tensors.

	Eliminates per-sequence tensor allocation in _bind_admitted_prompts().
	With 16 ranks each creating 12K tensors, allocator contention causes ~19 min init.
	This replaces 24K allocations per rank with 2 large allocations + views.

	``input_ids_buffer`` may be passed in as a node-shared tensor (see
	``allocate_node_shared_int64``) — its contents are identical on every rank,
	so one copy per node is enough. ``decoded_tokens_buffer`` stays PRIVATE: only
	the owning rank writes a sequence's decoded tokens, so the ranks' copies
	legitimately differ.

	``input_ids_width`` is the widest ``seq_extended_size`` the pool can serve.
	It is sized from the batch that is actually being admitted, NOT from the
	model context length: at K3's 1,048,576-token context a 10240-slot pool
	would be 80 GiB of zeros per worker.
	"""

	def __init__(
		self,
		num_sequences: int,
		input_ids_width: int,
		max_decoding_length: int,
		pad_token_id: int = 0,
		input_ids_buffer: Optional[torch.Tensor] = None,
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
		"""Carry contents over from a superseded pool."""
		rows = min(self.num_sequences, old.num_sequences)
		cols = min(self.input_ids_width, old.input_ids_width)
		if self.input_ids_buffer is not None and old.input_ids_buffer is not None:
			self.input_ids_buffer[:rows, :cols] = old.input_ids_buffer[:rows, :cols]
		dec = min(self.max_decoding_length, old.max_decoding_length)
		self.decoded_tokens_buffer[:rows, :dec] = old.decoded_tokens_buffer[:rows, :dec]

	def get_input_ids_view(self, slot: int, seq_extended_size: int) -> torch.Tensor:
		if self.input_ids_buffer is None:
			raise QueryBookPoolCapacityError("input_ids are stored in the trajectory book")
		if seq_extended_size > self.input_ids_width:
			# Slicing would silently hand back a SHORT view and truncate the
			# prompt. The pool must be grown instead (_ensure_buffer_pool).
			raise QueryBookPoolCapacityError(
				f"input_ids view of {seq_extended_size} tokens requested from a pool "
				f"allocated {self.input_ids_width} tokens wide (slot={slot})"
			)
		return self.input_ids_buffer[slot:slot+1, :seq_extended_size]

	def get_decoded_tokens_view(self, slot: int) -> torch.Tensor:
		return self.decoded_tokens_buffer[slot:slot+1, :]


@dataclass
class InputArguments:
	"""Input arguments as a dataclass with type hints"""
	huggingface_ckpt_name: str
	hf_cache_dir: Optional[str] = None
	cache_dir: Optional[str] = None
	converted_ckpt_dir: Optional[str] = None
	queries: Optional[List[str]] = None
	max_prompt_length: Optional[int] = None
	padding_length: Optional[int] = None  # Deprecated alias for older initializers.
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
	dist_init_addr: Optional[str] = None
	local_rank: int = 0
	rank: int = 0
	global_rank: int = 0
	world_size: int = 1
	gpu_arch: Optional[str] = None
	# EP with offloading settings
	enable_ep_with_offloading: bool = False
	ep_offloading_ratio: float = 0.0
	pre_dequantize_weights: bool = False
	distributed_weight_config: Optional[str] = None
	enable_deepep: bool = False  # Enable DeepEP low-latency EP exchange for decode (default: NCCL)
	prefill_moe_mode: Optional[str] = None  # Server prefill MoE mode (None = model default, streaming)
	# Requested layout group sizes (None = the model's default); see server_args.
	prefill_attention_tp: Optional[int] = None
	prefill_moe_ep: Optional[int] = None
	decode_attention_tp: Optional[int] = None
	decode_moe_ep: Optional[int] = None
	prefix_rank_assignment_mode: str = "packing_v2"  # --prefix-rank-assignment-mode
	prefix_rank_cost_profile: str = "on"  # --prefix-rank-cost-profile
	# INTERNAL (--debug-num-layers): serve only the first N layers; None = all.
	debug_num_layers: Optional[int] = None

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
	# Charge a prefix several sequences read from one physical copy once per
	# resource instead of once per row. Default on; the opt-out restores the
	# per-row logical charge for comparison runs.
	shared_prefix_admission: bool = True

	# Watchdog configuration
	watchdog_timeout: Optional[float] = 600.0  # Seconds before declaring process stuck (10 min for long inference)
	watchdog_test_stuck_time: float = 0.0  # Deliberate delay for testing
	watchdog_heartbeat_interval: Optional[float] = None  # Heartbeat interval
	decode_step_timeout: Optional[float] = None  # Max seconds per decode step

	# Prepack optimization (default: enabled, recommended always on)
	enable_prepack: bool = True
	# DIAGNOSTIC (glm52 memcpy32_post A/B): capture the GLM-5 whole-model
	# decode graph without the per-layer host-KV staging copies. Decode tokens
	# are then never appended to host KV, so this must stay off in production.
	glm5_disable_decode_host_kv_staging: bool = False
	# Host KV watermark percentage (default: 70% free = underutilized threshold)
	host_kv_watermark: int = 70
	# Decode preemption: interrupt decode for prefill when host KV is underutilized (default: enabled)
	enable_decode_preemption: bool = True
	# GPU memory fraction for KV cache calculation (default: 0.9)
	gpu_memory_frac: float = 0.9
	max_model_len: Optional[int] = None
	# GPU page buffer settings for decode scheduling
	initial_gpu_page_buffer: int = 32  # Pages to reserve on first GPU load
	extension_gpu_page_buffer: int = 4  # Pages to add at boundaries
	decision_frequency_pages: int = 2  # How often to make scheduling decisions (in pages)

	# EP with offloading settings
	enable_ep_with_offloading: bool = False  # Enable Expert Parallelism with offloading
	ep_offloading_ratio: float = 0.0  # Ratio of experts per layer to offload (0.0-1.0)
	pre_dequantize_weights: bool = False  # Pre-dequantize MoE routed expert MXFP4 weights to BF16
	enable_deepep: bool = False  # Enable DeepEP low-latency EP exchange for decode (default: NCCL)
	prefill_moe_mode: Optional[str] = None  # Server prefill MoE mode (None = model default, streaming)
	# Requested layout group sizes (None = the model's default); see server_args.
	prefill_attention_tp: Optional[int] = None
	prefill_moe_ep: Optional[int] = None
	decode_attention_tp: Optional[int] = None
	decode_moe_ep: Optional[int] = None
	prefix_rank_assignment_mode: str = "packing_v2"  # --prefix-rank-assignment-mode
	prefix_rank_cost_profile: str = "on"  # --prefix-rank-cost-profile
	# The server's debug state this worker pool starts under (wire form; None
	# = empty). Rank 0 carries it from the server; every other rank takes rank
	# 0's value before it builds its worker.
	debug_state: Optional[dict] = None
	# INTERNAL (--debug-num-layers): serve only the first N layers; None = all.
	debug_num_layers: Optional[int] = None
	enable_cuda_graph: bool = False  # Explicitly enable CUDA graph capture for supported models
	disable_cuda_graphs: bool = True  # Disable CUDA graph capture for decode attention (default: off due to 128K+ crash)
	cuda_graph_max_bucket_size: int = 128  # Max batch size per rank for CUDA graph capture
	cuda_graph_num_buckets: int = 16  # Number of CUDA graph bucket sizes
	persistent_phase_instances: bool = False  # Keep prefill/decode instances across phase switches
	detokenization_include_special_tokens: bool = False  # When True, include special tokens in detokenized output
	# Dynamic host KV reservation
	host_kv_chunk_size: int = 8192  # Initial host KV chunk size in tokens
	enable_host_kv_eviction: bool = False  # Enable host KV eviction + recompute
	adaptive_chunk: bool = True  # EMA-based adaptive chunk sizing
	adaptive_chunk_min: int = 1024
	adaptive_chunk_max: int = 65536
	adaptive_chunk_ema_alpha: float = 0.1
	adaptive_chunk_multiplier: float = 1.5
	# --fast-init (THP + prefault). Host KV, model weights and tensor metadata
	# always use memfd_create, so the creator pids and fds below are populated
	# in every mode. weights_memfd_pid owns both weights and tensor metadata;
	# --enable-hugetlbfs only changes the weights memfd's page size.
	fast_init: bool = False
	# Prefix-cache coordinator region (anonymous memfd owned by the server).
	prefix_memfd_pid: int = -1
	prefix_memfd_fd: int = -1
	# Durable KDA record map region (anonymous memfd owned by the server):
	# the per-sequence record store's sequence-id -> pages map lives there so
	# a worker-pool restart cannot orphan record pages. Created empty; the
	# first cohort that builds the record store sizes it, so a model without
	# recurrent state leaves it at size zero.
	kda_record_map_memfd_pid: int = -1
	kda_record_map_memfd_fd: int = -1
	kv_memfd_pid: int = -1
	kv_memfd_fd: int = -1
	kv_aux_memfd_fd: int = -1  # Separate memfd fd for auxiliary (indexer) KV cache
	weights_memfd_pid: int = -1
	weights_memfd_fd: int = -1
	tensor_meta_memfd_fd: int = -1
	distributed_weight_config: Optional[str] = None
	# Worker cohort epoch the distributed-weight daemon admits for this spawn.
	distributed_weight_cohort: int = 0
	# Request pool: max QueryBook capacity (pre-allocated, metadata only)
	max_pool_size: int = 10240  # Deprecated compatibility field.
	input_ids_pool_size_gb: float = 50.0  # Fixed node-shared int32 token budget.
	host_kv_shm_name: str = "batchgen_host_kv_cache"
	host_kv_aux_shm_name: str = "batchgen_host_kv_cache_aux"
	prefix_cache_shm_name: str = "batchgen_prefix_cache"
	query_book_shm_prefix: str = "batchgen_input_ids"
	runtime_dir: str = "/tmp"
	pynccl_port_base: int = 20003
	pynccl_port_span: int = 100
	# Structured event log of this rank: the server's log root and level, and
	# the run directory every process of the run writes under (see
	# batchgen.eventlog.process). None log_dir means the eventlog default.
	log_dir: Optional[str] = None
	log_level: str = "INFO"
	run_id: Optional[str] = None
	run_started_at: Optional[float] = None
	# Restart generation of this worker cohort (0 at the first launch), stamped
	# as ``cohort`` on every record so successive cohorts stay distinguishable
	# in the appended per-rank files.
	log_cohort: int = 0


def _reset_glm5_dsa_step_state(wrapper_cls, cache_seqlens, index_topk) -> None:
	"""Per-decode-step DSA state reset for the eager (second) decode path.

	Computes the dense short-circuit hint once per step (77 of 78 D2H syncs
	saved on DSA models), and ALWAYS clears the previous step's reused top-k
	indices before layer 0 runs. The clear must be unconditional: when the
	model config carries ``index_topk`` (GLM-5.2 does), a clear nested under
	the hint's else-branch never executes and shared reuse-topk layers can
	consume a stale top-k from the previous step. The graph-config path
	resets it separately.
	"""
	# NOTE: for GLM-5.2 this branch is currently unreachable, and that is a
	# defect being tracked elsewhere, not a property to rely on: the engine
	# ModelConfig projection drops ``index_topk``, so the caller's
	# ``getattr(self.model_config, "index_topk", None)`` is always None and
	# ``_dsa_short_count`` stays None. See sub-project
	# ``batchgen-glm52-index-topk-config-projection-loss``, which owns the
	# fix (project the field / fail loud instead of defaulting to None). Once
	# that lands, this ``.sum().item()`` becomes a live per-step device sync
	# on the eager selector path and has to be gated on the non-graph path —
	# so the line stays here rather than being deleted as dead code.
	if index_topk is not None:
		wrapper_cls._dsa_short_count = int(
			(cache_seqlens <= int(index_topk)).sum().item()
		)
	else:
		wrapper_cls._dsa_short_count = None
	wrapper_cls._dsa_prev_topk_indices = None


class BatchGenWorker:
	"""
	Inference Runtime with Host-KV-First scheduling and Continuous Batching.
	"""
	PAGE_SIZE = 64  # Tokens per page (fixed)
	# Decision frequency: check boundaries every N pages. Import-time default
	# only; __init__ rebinds it after configure_page_buffers().
	DECISION_INTERVAL = _sequence_module.DECISION_FREQUENCY_PAGES * 64  # Tokens between boundary checks


	def __init__(self, args: BatchGenWorkerArgs):
		logging.info(f"Rank {args.global_rank}: Initializing BatchGenWorker.")
		# One worker per process: the model wrappers' phase state is process
		# wide. Claimed before any configuration, GPU or shared-memory work so
		# a second worker fails here without side effects.
		claim_process_phase_state(self)

		# Configure page buffer settings from args (must be done before using the globals)
		configure_page_buffers(
			initial_gpu_page_buffer=args.initial_gpu_page_buffer,
			extension_gpu_page_buffer=args.extension_gpu_page_buffer,
			decision_frequency_pages=args.decision_frequency_pages,
		)
		# Update class attribute after configuration
		BatchGenWorker.DECISION_INTERVAL = args.decision_frequency_pages * 64

		# Dynamic host KV reservation
		self.host_kv_chunk_size = args.host_kv_chunk_size
		# The deprecated CLI switch cannot disable re-entry. Any positive chunk
		# creates bounded host-KV reservations, so eviction is part of that mode's
		# correctness contract.
		self.enable_host_kv_eviction = host_kv_eviction_enabled(self.host_kv_chunk_size)
		if args.adaptive_chunk:
			self.adaptive_chunk_sizer = AdaptiveChunkSizer(
				initial_chunk=args.host_kv_chunk_size,
				min_chunk=args.adaptive_chunk_min,
				max_chunk=args.adaptive_chunk_max,
				ema_alpha=args.adaptive_chunk_ema_alpha,
				multiplier=args.adaptive_chunk_multiplier,
			)
		else:
			self.adaptive_chunk_sizer = None

		if args.global_rank == 0:
			logging.info(
				f"Dynamic Host KV Config: chunk_size={args.host_kv_chunk_size}, "
				f"eviction_enabled={self.enable_host_kv_eviction}, "
				f"adaptive_chunk={args.adaptive_chunk}"
			)

		# Page boundary counter for periodic diagnostic logging
		self._boundary_count = 0

		# The lifecycle engine owns the watchdog handles and the startup-phase
		# reporter (D5); created before the first bridged write below so the
		# two property setters land on this one instance.
		self._worker_lifecycle_engine = WorkerLifecycleEngine()
		# Watchdog for stuck detection (can be set via set_watchdog())
		self._watchdog = None
		# Decode watchdog: per-decode-step timeout (separate from general watchdog)
		self._decode_watchdog = None

		# Cohort teardown probe, set by the worker supervisor before the main
		# loop (see set_cohort_shutdown_probe).  None until then, and on every
		# path that never serves a pool, so every call site must tolerate it.
		# Latched by the decode-step boundary check so the supervisor can name
		# the exit path this rank actually took.  Never cleared: a cohort
		# teardown is terminal for this process.
		self._cohort_shutdown_observed = False

		# Log page buffer configuration (only on rank 0 to avoid spam)
		if args.global_rank == 0:
			logging.info(
				f"GPU Page Buffer Configuration: "
				f"initial_gpu_page_buffer={args.initial_gpu_page_buffer} pages ({args.initial_gpu_page_buffer * 64} tokens), "
				f"extension_gpu_page_buffer={args.extension_gpu_page_buffer} pages ({args.extension_gpu_page_buffer * 64} tokens), "
				f"decision_frequency_pages={args.decision_frequency_pages} pages ({args.decision_frequency_pages * 64} tokens)"
			)
		
		# 1. Store Arguments & Rank Information
		self.args = args
		self.local_rank = args.local_rank
		self.global_rank = args.global_rank
		self.rank = args.global_rank # Alias for compatibility
		self.world_size = args.world_size
		# The server's two phase layouts, resolved at the config snapshot.
		self._server_layout = None
		self.local_world_size = args.local_world_size
		# S3.5 state owners.  They are created eagerly so flag-off paths are
		# plain field reads and the pool pseudo-sid seed is unconditional.
		self._traj = TrajectoryStore(recurrent_state_owner=self._recurrent_state_owner)
		self._prefix = PrefixReuseState(rank=self.rank, world_size=self.world_size)
		self.pynccl_port_base = args.pynccl_port_base
		self.pynccl_port_span = args.pynccl_port_span
		self.gpu_arch = args.gpu_arch
		self.kv_dtype = args.kv_dtype
		self.device = args.device
		self.torch_device = torch.device(f"cuda:{args.device}")

		# Monotone stamp for the ORDERED decode row set: the local-index list
		# `batch` and the `_local_to_uuid_map` it is resolved through. Decode
		# keeps per-request sampling-parameter tensors resident on device and
		# may only reuse them while row set AND row order are unchanged.
		# `SequenceBatch.composition_epoch` covers the parameter source
		# (membership); this covers the rows. Keying on membership alone would
		# silently mis-order the temperature vector after a page boundary.
		self._decode_row_epoch = 0

		# CUDA graph state: every field of the decode-graph state machine is
		# owned by `batchgen.worker.graph_runtime.GraphRuntime`, which also
		# owns the cuda-graph-layer imports this module used to make.
		self._graph = GraphRuntime()
		self._prefill_engine = PrefillEngine()
		self._kv_capacity_engine = KVCapacityEngine()
		self._step_observability_engine = StepObservabilityEngine()
		self._rank_sync_engine = RankSyncEngine(nccl_port=self.pynccl_port_base)
		# Phase 5.1b of worker decouple (issue #175): dual-path gate for the
		# KVCacheManager stats tier. NATIVE=1 routes the 3 read-only stat
		# helpers through `batchgen.worker.kv_manager.KVCacheManager`.
		# COMPARE=1 runs both paths and asserts equal results.
		self._kv_stats_native = os.environ.get("BATCHGEN_WORKER_KV_STATS_NATIVE", "0") == "1"
		self._kv_stats_compare = os.environ.get("BATCHGEN_WORKER_KV_STATS_COMPARE", "0") == "1"
		# Decode criticality probe. The model's graph adapter parses the request
		# from batchgen_debug and builds the probe; the worker only holds the
		# round's request (set at decode configure), the probe installed in the
		# resident decode graph, and the one-shot recapture a changed request
		# arms. All None/False without a request.
		self._criticality_probe = None
		self._criticality_probe_request = None
		self._criticality_probe_recapture = False
		self._decode_local_count_tensor = None
		self._decode_all_rank_counts = None
		self._decode_cache_seqlens_i32 = None
		self._decode_position_ids_i64 = None
		self._decode_cache_seqlens_cpu_staging = None
		# Completion event of the last H2D copy out of the pinned staging
		# above; only recorded under DECODE_DEFERRED_TOKEN_READBACK.
		self._decode_metadata_staging_event = None
		# True while a decode step's sampled tokens are launched but unread
		# (deferred readback); host-token consumers fail loud on it.
		self._decode_tokens_unread = False
		self._decode_metadata_batch_key = None
		self._decode_metadata_cpu_seqlens = None
		# Kimi-K3 streamed-SP8 prefill ring. Resident decode keeps its prefill
		# layout, so only the first install allocates it; the fingerprint pins
		# the schedule that install handed the distributed weight transport.
		self._streamed_sp8_h2d_installed = False
		self._streamed_sp8_weight_copy_fingerprint = None
		# Kimi-K3 pre-readiness startup (prepare_kimi_k3_startup). The first
		# flag makes that pass idempotent; the second hands the prepared prefill
		# phase to the first real admission so it is not torn down and rebuilt.
		self._k3_startup_completed = False
		# The prefill MoE mode of every wave of this server, as a resolved
		# 1-tuple (None = unresolved; see _server_prefill_moe_mode). Nothing
		# changes it for the server's lifetime.
		self._server_prefill_moe_mode_resolved = None
		# The wave _begin_prefill_wave resolved last: its sequences and
		# merged batch debug flags.
		self._prefill_wave_uuids = None
		self._prefill_wave_debug = {}
		# Clause C7 observability: per-wave binding-cap record. The ordinal
		# numbers every wave formation of this worker process; the dict
		# accumulates waves per binding-cap name (the PREFILL_CAP_* constants
		# in worker/prefill.py). Written only by
		# worker/prefill.py record_prefill_binding_cap; admission never reads
		# either.
		self._prefill_wave_ordinal = 0
		self.prefill_binding_cap_counts: Dict[str, int] = {}

		# 2. Set Device immediately
		torch.cuda.set_device(self.local_rank)

		# Process-global DeepGEMM PDL toggle; must precede every deep_gemm
		# call (CUDA graph capture records the launch attribute).
		if apply_deepgemm_pdl() and self.rank == 0:
			logging.info("DeepGEMM PDL enabled for this worker process")

		# 3. Path & Model Configurations
		self.model_name = args.model_name
		self.huggingface_ckpt_name = args.model_name
		self.hf_cache_dir = args.hf_cache_dir
		self.cache_dir = args.cache_dir
		self.converted_ckpt_dir = args.converted_ckpt_dir

		# Load skeleton_state_dict (avoids passing tensors through mp.spawn). The
		# server holds it in an anonymous memfd, so this path is its
		# /proc/<server pid>/fd/<N> — nothing named to leave behind on a crash.
		if args.skeleton_state_dict_file:
			logging.info(f"Rank {args.global_rank}: Loading skeleton state dict from {args.skeleton_state_dict_file}")
			self.skeleton_state_dict = torch.load(args.skeleton_state_dict_file)
			logging.info(f"Rank {args.global_rank}: Loaded skeleton state dict with {len(self.skeleton_state_dict)} keys")
		else:
			self.skeleton_state_dict = None

		# 4. Initialize Shared Memory for Weights (Crucial for multiprocess)
		self.shm_name = args.shm_name
		self.tensor_meta_shm_name = args.tensor_meta_shm_name
		self.weight_byte_size = args.weight_byte_size
		self.enable_hugetlbfs = args.enable_hugetlbfs

		# Prepack and decode preemption configuration from args
		self.enable_prepack = args.enable_prepack
		self.glm5_disable_decode_host_kv_staging = args.glm5_disable_decode_host_kv_staging
		if self.glm5_disable_decode_host_kv_staging:
			logging.warning(
				"GLM-5 decode host-KV staging DISABLED (diagnostic A/B): "
				"decode tokens will NOT be appended to host KV"
			)
		self.host_kv_watermark = args.host_kv_watermark
		self.enable_decode_preemption = args.enable_decode_preemption
		self.detokenization_include_special_tokens = getattr(args, 'detokenization_include_special_tokens', False)

		# 4. Initialize Weights Storage (cudaHostRegister for weights)
		logging.info(f"Rank {self.rank}: Initializing shared memory segments (local_rank={self.local_rank}).")
		logging.info(
			f"Rank {self.rank}: shm_name: {self.shm_name}, "
			f"tensor_meta_shm_name: {self.tensor_meta_shm_name}, "
			f"weight_byte_size: {self.weight_byte_size}, "
			f"enable_hugetlbfs: {self.enable_hugetlbfs}, "
			f"fast_init: {args.fast_init}"
		)
		import time as _time
		_t0 = _time.monotonic()
		self.weights_storage = core_engine.Weights_Storage(
			self.local_rank, args.log_level
		)
		if args.distributed_weight_config:
			self.weights_storage.InitDistributed(
				args.distributed_weight_config,
				args.distributed_weight_cohort,
			)
			self.skeleton_state_dict = self.weights_storage.get_tensor(
				"__skeleton__"
			)
			logging.info(
				f"Rank {self.rank}: Loaded compact skeleton state dict "
				f"with {len(self.skeleton_state_dict)} keys"
			)
		else:
			# The server's weights and tensor metadata are anonymous memfds in
			# every mode, so this attach always goes through
			# /proc/<creator>/fd/<N>; --fast-init only adds THP.
			self.weights_storage.Init(
				self.shm_name,
				self.weight_byte_size,
				self.tensor_meta_shm_name,
				self.enable_hugetlbfs,
				enable_thp=args.fast_init,
				memfd_creator_pid=args.weights_memfd_pid,
				memfd_fd=args.weights_memfd_fd,
				tensor_meta_memfd_fd=args.tensor_meta_memfd_fd,
			)
		logging.info(f"Rank {self.rank}: [startup] Weights storage init: {_time.monotonic() - _t0:.2f}s")

		# 5. Initialize Host KV Cache Manager View (cudaHostRegister for Host KV)
		self.host_kv_cache_size = args.host_kv_cache_size
		self.global_host_kv_cache_size_gb = args.global_host_kv_cache_size_gb
		self.enable_prefix_cache = bool(args.enable_prefix_cache)
		self.prefix_cache_debug_stats = bool(args.prefix_cache_debug_stats)
		self.shared_prefix_admission = bool(
			getattr(args, "shared_prefix_admission", True)
		)
		self.prefix_cache_runtime_config = None
		self.prefix_cache_coordinator = None
		self._prefill_pool_wave = None
		# Prefill-phase pool page budget: measured after configure_prefill,
		# None until the first prefill of this deployment.
		self._prefill_pool_page_budget = None
		# Device bytes a prefill forward may hold as prefix KV beside the
		# planner's forward workspace, measured at the same point.
		self._prefill_prefix_kv_budget_bytes = None
		# (allocated, reserved, device use outside the allocator) once the pool is up
		self._prefill_pool_base = (0, 0, 0)
		# Scheduler-loop hard guard against identical empty prefill waves with
		# nothing live; _prepare_prefill_batch publishes the rank-identical
		# admission state (and its selection snapshot) the guard compares.
		self._prefill_progress_guard = PrefillProgressGuard()
		self._prefill_admission_state = None
		self._prefill_admission_selection = None
		self._prefill_admission_totals = None
		# Reduced across ranks by the admission gather, so the guard's verdict
		# cannot differ by rank.
		self._prefill_admission_live = False
		# None / "committed" / "rejected_by_capacity_snapshot" /
		# "rolled_back_after_allocator_failure": the wave's Host reservation
		# outcome, folded into the guard state so a rejected transaction is
		# not mistaken for a wave that selected nothing.
		self._prefill_reservation_outcome = None
		# M3 trajectory frontier: built on first flag-on commit, None otherwise.
		self._traj.trajectory_frontier_committer = None
		# M3 Slice 2: built on the first flag-on lookup that finds a committer,
		# None otherwise. global_idx -> the live TrajectoryAttachment a hit
		# took; empty whenever the flag is off, so the restore seam is free.
		self._traj.trajectory_restorer = None
		self._traj.trajectory_attachments = {}
		# M3 Slice 1c, G>1 only. Both are per-PASS and both are published by
		# the serve-group leader on the host-KV mirror that already runs in
		# prefill config, so no new collective exists:
		#   _trajectory_arena_payload: global_id -> the leader's G-wide arena,
		#     so every rank can address its own shard window at the commit
		#     boundary;
		#   _trajectory_mirrored_restores: global_id -> the leader's frontier
		#     HIT for this pass, so the group restores on one decision instead
		#     of G independent ones.
		self._traj.trajectory_arena_payload = {}
		self._traj.trajectory_mirrored_restores = {}
		# M3 Slice 3a: the WORLD's session -> owning-group map, folded from
		# every leader's summary on that same mirror. Built on the first fold,
		# None whenever the trajectory flag never turned on, so the group
		# assignment of a flag-off run reads one attribute and moves on.
		self._traj.trajectory_session_groups = None
		if self.enable_prefix_cache:
			from batchgen.prefix_reuse.config import (
				require_prefix_cache_model_support,
			)

			require_prefix_cache_model_support(args.model_name)

		# DSA models: create DualHostKVCoordinator with proportional budget split.
		# Non-DSA models get a single-view worker below.
		host_budget_bytes = int(args.global_host_kv_cache_size_gb * (1024**3))
		dual_host = DualHostKVCoordinator.from_budget(
			model_name=args.model_name,
			host_kv_cache_size=host_budget_bytes,
			core_engine_module=core_engine,
			enable_thp=args.fast_init,
			memfd_creator_pid=args.kv_memfd_pid,
			memfd_fd=args.kv_memfd_fd,
			aux_memfd_fd=args.kv_aux_memfd_fd,
			primary_shm_name=args.host_kv_shm_name,
			aux_shm_name=args.host_kv_aux_shm_name,
		)
		if dual_host is not None:
			self.host_paged_kv_worker_view = dual_host
			logging.info(f"Rank {self.rank}: Initializing DualHostKVCoordinator with parallel cudaHostRegister (local_rank={self.local_rank})")
			dual_host.initialize(device_index=self.local_rank, create_region=False)
			logging.info(f"Rank {self.rank}: DualHostKVCoordinator cudaHostRegister completed (local_rank={self.local_rank})")
			# The same split the views were built from (MLA latent + indexer keys).
			prefix_host_config, prefix_aux_config = DualHostKVCoordinator.build_host_configs(
				args.model_name, host_budget_bytes,
				args.host_kv_shm_name, args.host_kv_aux_shm_name,
			)
		else:
			worker_kv_config = build_host_kv_config(
				model_name=args.model_name,
				host_kv_cache_size=host_budget_bytes,
				shm_name=args.host_kv_shm_name,
			)
			# The server's host KV region is an anonymous memfd in every mode;
			# this view always attaches through /proc/<creator>/fd/<N>.
			worker_kv_config.enable_thp = args.fast_init
			worker_kv_config.memfd_creator_pid = args.kv_memfd_pid
			worker_kv_config.memfd_fd = args.kv_memfd_fd

			# K3 keeps 93 logical engine-layer ids over 24 dense physical MLA
			# rows, so the worker view must honor the profile's layer map.
			self.host_paged_kv_worker_view = build_host_kv_worker_view(
				core_engine, worker_kv_config
			)

			# Initialize Host KV view (parallel cudaHostRegister for all local ranks)
			_t0 = _time.monotonic()
			logging.info(f"Rank {self.rank}: Initializing Host KV view with cudaHostRegister (local_rank={self.local_rank}, fast_init={args.fast_init})")
			self.host_paged_kv_worker_view.initialize(device_index=self.local_rank, create_region=False)
			logging.info(f"Rank {self.rank}: [startup] Host KV init (cudaHostRegister): {_time.monotonic() - _t0:.2f}s")
			prefix_host_config, prefix_aux_config = worker_kv_config, None

		# Host-page geometry for the per-sequence KDA record store (方案甲).
		# The store charges and sizes its arenas in the SAME page unit as KV
		# on EVERY deployment -- prefix cache on or off -- so the figures are
		# captured here from the exact configs the host regions were built
		# from, not from the optional prefix-cache runtime config.
		from batchgen.prefix_reuse.config import host_kv_page_bytes_all_layers
		self._host_kv_page_bytes_all_layers = host_kv_page_bytes_all_layers(
			prefix_host_config, prefix_aux_config
		)
		self._host_kv_page_tokens = int(prefix_host_config.page_size_tokens)

		# The durable KDA record map region (server-owned memfd, like the
		# host KV regions above). Attached lazily: the recovery sweep below
		# reads it back, the record store's build sizes and writes it.
		self._kda_record_map_memfd_identity = (
			int(getattr(args, "kda_record_map_memfd_pid", -1)),
			int(getattr(args, "kda_record_map_memfd_fd", -1)),
		)
		# 方案甲 restart recovery: a respawned pool reads the persisted
		# sequence-id -> pages map back and releases the records of
		# sequences that no longer exist server-side, which would otherwise
		# orphan their prefix-resident Host pages until a cold restart.
		# Right here because the host KV views above are the first thing
		# the release needs and every capacity read must come after it.
		self._recover_kda_record_orphans()

		if self.enable_prefix_cache:
			from batchgen.prefix_reuse.config import (
				build_prefix_cache_runtime_config,
				create_host_prefix_cache_coordinator,
			)

			self.prefix_cache_runtime_config = (
				build_prefix_cache_runtime_config(
					model_name=args.model_name,
					kv_dtype=args.kv_dtype,
					host_kv_config=prefix_host_config,
					aux_host_kv_config=prefix_aux_config,
					shm_name=args.prefix_cache_shm_name,
					debug_stats=self.prefix_cache_debug_stats,
					memfd_creator_pid=args.prefix_memfd_pid,
					memfd_fd=args.prefix_memfd_fd,
				)
			)
			self.prefix_cache_coordinator = (
				create_host_prefix_cache_coordinator(
					core_engine_module=core_engine,
					runtime_config=self.prefix_cache_runtime_config,
					create_region=False,
				)
			)

		# 6. Initialize Placeholders for Core Components
		# These are populated later in Init() / _initialize_core_components
		self.gpu_paged_kv_cache_manager = None
		# THE decode-phase admission context. Built exactly once per decode
		# phase by _enter_decode_phase_context (in generate(), after the
		# wave's GPU KV pool init) and dropped by _exit_decode_phase_context
		# on every path out of the phase; None outside a decode phase.
		self._held_decode_phase_context: Optional[DecodePhaseContext] = None
		# Set once by _bind_gpu_paged_kv_manager and never cleared: whether
		# this process has ever created a GPU KV pool.
		self._gpu_kv_pool_created = False
		# Compatibility key for the currently entered manager phase.
		self._phase = None
		self._live_phase_key = None
		# PhaseKey each instance the manager keeps was entered with, by phase;
		# the live phase's entry included. See _transition_phase.
		self._kept_phase_keys: dict[str, PhaseKey] = {}
		# Node replica weight transport (spec v4 slice 2): True while a plan
		# is installed in the core engine for the live prefill phase.
		self._replica_plan_installed = False
		self._replica_block_cache = {}
		self.model = None
		self.model_config = None
		self.loaded_model_config = None
		self.engine_config = None
		self.core_engine = None
		# Weight passes of core_engine's model forwards, bound with it in
		# _initialize_core_components().
		self._weight_passes = None
		self.tokenizer = None
		self.initializer = None
		self.parallel_manager = None
		
		# 7. Batch State Placeholders
		self.global_batch: Optional[SequenceBatch] = None
		# Optional[Dict[int, QueryBookEntry]]; the attribute's None <-> dict
		# lifecycle is owned by batchgen.query_book (reset_query_book builds
		# the unbuilt state, ensure_query_book the dict).
		reset_query_book(self)
		self.model_batch_book: Dict = {}
		# Local slot binding (both maps) and its free-slot allocator live in
		# ONE owner; `_local_to_uuid_map` / `_uuid_to_local_map` below are
		# read-only views of it. Every write goes through `self.seq_table`.
		self.seq_table = SequenceTable()
		# Frozen rank identity. Built in `Init` once the parallel strategy
		# manager exists, because the decode attention TP size G comes from it.
		self.rank_ctx: Optional[RankContext] = None
		
		# 8. Runtime State
		self.eos_token_id: Optional[int] = None
		self._stop_token_ids: set = set()
		self.max_input_length = 0
		self.max_decoding_length = 0
		self.model_context_length = None  # Updated from model config during init
		self.num_global_queries = 0
		self.num_local_queries = 0
		self._logged_sampling: bool = False  # Track if we've logged sampling mode this batch
		# The server's debug state. ``_debug_state`` is the generation this
		# worker runs under; a newer one received from the server waits in
		# ``_pending_debug_state`` until the next phase entry adopts it.
		self._debug_state: DebugState = DEBUG_KEY_REGISTRY.from_wire(args.debug_state)
		self._pending_debug_state: Optional[DebugState] = None
		self._debug_state_values: Optional[dict] = (
			self._debug_state.to_wire()["values"] or None
		)
		self._debug_state_logged_generation: Optional[int] = None

		# 9. Initialization Flags
		self._core_initialized = False
		
		# 10. Distributed Communication Info
		self.dist_init_addr = args.dist_init_addr
		self.comm = None  # Initialized lazily or in Init()

		COMM_MASTER_ADDR = self.dist_init_addr.split(':')[0]
		os.environ['COMM_MASTER_ADDR'] = COMM_MASTER_ADDR

		# GPU KV cache configuration
		# Store gpu_memory_frac, actual size calculated later right before GPU KV manager init
		self.gpu_memory_frac = args.gpu_memory_frac
		self.gpu_kv_cache_size_gb: Optional[float] = None  # Calculated in _calculate_gpu_kv_cache_size()
		# Measure-once-cache sizing (semantic contract, POIS 2026-10-05): the
		# pool size is measured once after the full graph warmup/capture and
		# cached; every later pool (re)creation reuses the cached value.
		self._gpu_kv_cached_pool_gb: Optional[float] = None
		self._gpu_kv_sizing_provisional: bool = False
		# Deployment-wide startup decode transient, one dict per flavor, set
		# by _probe_startup_transient before readiness and published with the
		# deployment capacity. Report-only: nothing sizes from it.
		self.startup_transient: Optional[List[dict]] = None
		# The [SERVER_CONFIG] snapshot (batchgen.worker.server_config), taken
		# by _snapshot_server_config while the decode pool and captured graphs
		# are live, published with the deployment capacity. Report-only.
		self.server_config: Optional[dict] = None
		
		# Track sequences currently with GPU KV allocated. The owner component
		# (batchgen.worker.gpu_residency) is created exactly here, once; every
		# mutation anywhere goes through its named methods.
		self._sequences_with_gpu_kv: GpuResidencySet = GpuResidencySet()

		# Request pool: admission queue and response queue for persistent loop
		self._admission_queue = None  # mp.Queue, set via set_admission_queue()
		self._response_queue = None   # mp.Queue, set via set_response_queue()
		self._shutdown_requested = False
		self._max_pool_size = args.max_pool_size  # Deprecated; no capacity semantics.
		self._input_ids_pool_size_gb = float(args.input_ids_pool_size_gb)

		# Legacy pool fields remain only for checkpoint/object compatibility; the
		# production path uses the fixed trajectory book initialized with the model.
		self._buffer_pool: Optional[QueryBookBufferPool] = None
		self._traj.trajectory_book = None
		self._traj.trajectory_memfd: Optional[NodeSharedMemfd] = None
		self._prompt_tensors: Dict[str, torch.Tensor] = {}
		self._buffer_pool_generation = 0
		self._query_book_shm_prefix = args.query_book_shm_prefix
		# Superseded pools stay mapped for the process lifetime (see
		# _retire_buffer_pool).
		self._retired_buffer_pools: List[QueryBookBufferPool] = []

		logging.info(f"Rank {self.rank}: BatchGenWorker __init__ completed.")

	# ============ Local slot binding (owned by SequenceTable) ============
	#
	# Read-only views. `SequenceTable` is the single writer: bind / unbind /
	# reset. Mutating one of these raises, which is the point — a stray
	# `pop`/`[...]=` here used to be how the two maps drifted apart.

	@property
	def _local_to_uuid_map(self) -> Mapping[int, str]:
		return self.seq_table.local_to_uuid

	@property
	def _uuid_to_local_map(self) -> Mapping[str, int]:
		return self.seq_table.uuid_to_local

	@property
	def _free_local_indices(self) -> AbstractSet[int]:
		return self.seq_table.free_local_indices

	@property
	def _next_local_idx(self) -> int:
		return self.seq_table.next_local_idx

	def Init(self, max_input_length, max_decoding_length, num_queries):
		"""
		Initialize/reconfigure before the persistent generate() loop starts.
		- First call: performs full initialization of core_engine, parallel_manager, etc.
		- Subsequent calls: only updates batch parameters.

		Every caller runs before generate_persistent(), i.e. while global_batch
		is still None; the per-batch state reset the legacy path needed between
		two global batches went away with that path.

		Args:
			max_input_length: Maximum input length hint. If None, will be determined dynamically
							  during tokenization as the longest prompt in the batch.
							  For first initialization, a default of 8192 is used if None.
			max_decoding_length: Decode-budget hint for init-time sizing. In
								 pool mode it is the budget of the first batch the
								 server saw, so nothing may cap a sequence with it:
								 each admission entry carries that sequence's own
								 budget (``kv_token_budget``).
			num_queries: Number of queries in the global batch.
		"""
		# D5: the composition root stays on the worker; the engine keeps only
		# the separable pure build (build_rank_context).
		# Update batch-specific parameters
		# max_input_length can be None - will be set during tokenization
		# For first initialization, use a reasonable default if None (needed for scheduler)
		if max_input_length is None or max_input_length <= 0:
			# Default hint for scheduler; actual value determined during tokenization
			self.max_input_length = 8192 if not self._core_initialized else 0
		else:
			self.max_input_length = max_input_length
		self.max_decoding_length = max_decoding_length

		logging.info(f"Initializing batchgen with global rank {self.args.global_rank} and world size {self.args.world_size} with PID: {os.getpid()}")

		# One-time initialization (only on first call)
		if not self._core_initialized:
			self._initialize_core_components(num_queries)
			self._core_initialized = True
		else:
			# Just update the num_queries and batch-related config
			self._update_batch_config(num_queries)

		# Freeze this rank's identity. G (`_decode_attn_tp_size`) reads the
		# parallel strategy manager, which `_initialize_core_components`
		# constructs, so this is the earliest point it is knowable. Every
		# field is stable for the process lifetime, so a re-Init rebuilds an
		# equal object.
		self.rank_ctx = build_rank_context(
			rank=self.rank,
			world_size=self.world_size,
			local_rank=self.local_rank,
			local_world_size=self.local_world_size,
			decode_group_size=self._decode_attn_tp_size(),
		)

		logging.info(f"Engine on device {self.device} initialized/reconfigured.")

	def _calculate_gpu_kv_cache_size(self) -> float:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVMemoryContext
		ctx = GPUKVMemoryContext(self.rank, self.local_rank, self.torch_device, self.gpu_memory_frac)
		return engine._calculate_gpu_kv_cache_size(
			ctx,
		)

	def _kv_fixed_address_pool_available(self) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVDeviceContext
		ctx = GPUKVDeviceContext(self.local_rank)
		return engine._kv_fixed_address_pool_available(
			ctx,
		)

	def _initialize_gpu_kv_manager_fixed_size(self, *, gpu_kv_cache_size_gb=None) -> GPUPagedKVCacheManager:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVFixedSizeContext, GPU_KV_UNCHANGED
		ctx = GPUKVFixedSizeContext(
			rank=self.rank, local_rank=self.local_rank,
			huggingface_ckpt_name=self.huggingface_ckpt_name,
			gpu_kv_cache_size_gb=(
				self.gpu_kv_cache_size_gb
				if gpu_kv_cache_size_gb is None else gpu_kv_cache_size_gb
			),
		)
		manager, outcome = engine._initialize_gpu_kv_manager_fixed_size(
			ctx,
			_calculate_gpu_kv_cache_size=self._calculate_gpu_kv_cache_size,
			_with_cuda_graph_page_table_capacity=self._with_cuda_graph_page_table_capacity,
			_kv_fixed_address_pool_available=self._kv_fixed_address_pool_available,
			_bind_gpu_paged_kv_manager=self._bind_gpu_paged_kv_manager,
		)
		if outcome.gpu_kv_cache_size_gb is not GPU_KV_UNCHANGED:
			self.gpu_kv_cache_size_gb = outcome.gpu_kv_cache_size_gb
		return manager
		
	def _debug_values(self) -> Optional[dict]:
		"""The adopted server debug state as a dict (None when it is empty).

		The same object for every sequence, wave and step until the next phase
		entry adopts a newer generation; readers must not modify it.
		"""
		return self._debug_state_values

	def receive_debug_state(self, wire: Optional[dict], *, at_start: bool = False) -> None:
		"""Take a debug state published by the server.

		``at_start``: a state published before the pool was initialised (no
		phase has run yet), taken at once. Otherwise it waits for the next
		phase entry. The state a pool STARTS under comes with its launch
		arguments, so that it is in force before the start-up warm-up.
		"""
		state = DEBUG_KEY_REGISTRY.from_wire(wire)
		if at_start:
			self._debug_state = state
			self._debug_state_values = state.to_wire()["values"] or None
			self._pending_debug_state = None
		else:
			self._pending_debug_state = state

	def _adopt_debug_state(self, phase: str) -> None:
		"""Phase entry: make the newest received debug state the running one.

		Called at the start of a prefill wave and at decode entry, on every
		rank, never inside a wave or a decode step. A change of a re-warm key
		cannot arrive here: its value is baked into captured graphs or into a
		phase instance, so the server applies it by re-warming the worker
		pool, and the new pool starts with it.
		"""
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
		# One line per new generation, and one per phase entry for as long as
		# the state is non-empty: any slice of the log that contains a phase
		# served under debug switches then says so by itself.
		if (
			self._debug_state_logged_generation != self._debug_state.generation
			or self._debug_state.values
		):
			self._debug_state_logged_generation = self._debug_state.generation
			if self.local_rank == 0:
				logging.info(
					"%s phase=%s",
					format_debug_state_log_line(self._debug_state, node=self.args.nnode_rank),
					phase,
				)

	def _glm5_dispatch_trace_enabled(self, debug: Optional[dict]) -> bool:
		return isinstance(debug, dict) and self._debug_flag_enabled(debug.get("glm5_dispatch_trace"))

	def _flush_glm5_dispatch_trace_summary(self, reason: str) -> None:
		if not getattr(GLM5AttnWrapper, "glm5_dispatch_trace_enabled", False):
			return
		counts = dict(getattr(GLM5AttnWrapper, "glm5_dispatch_counts", {}) or {})
		if not counts:
			return
		context = getattr(GLM5AttnWrapper, "glm5_dispatch_trace_context", None) or {}
		counts_text = ",".join(f"{key}={counts[key]}" for key in sorted(counts))
		logging.warning(
			"[GLM5_DISPATCH_TRACE] rank=%s summary reason=%s trace=%s "
			"batch_ids=%s global_ids=%s bsz=%s counts=%s",
			context.get("rank", self.rank),
			reason,
			getattr(GLM5AttnWrapper, "glm5_dispatch_trace_id", None) or "unknown",
			context.get("batch_ids", "-"),
			context.get("global_ids", "-"),
			context.get("bsz", "-"),
			counts_text,
		)

	def _configure_glm5_dispatch_trace(self, batch_sequences) -> None:
		debug = getattr(AttnWrapperBase, "batchgen_debug", None) or {}
		if not isinstance(debug, dict):
			debug = {}
		enabled = self._glm5_dispatch_trace_enabled(debug)
		if not enabled:
			if getattr(GLM5AttnWrapper, "glm5_dispatch_trace_enabled", False):
				self._flush_glm5_dispatch_trace_summary("disabled")
			GLM5AttnWrapper.glm5_dispatch_trace_enabled = False
			GLM5AttnWrapper.glm5_dispatch_trace_id = None
			GLM5AttnWrapper.glm5_dispatch_trace_context = None
			GLM5AttnWrapper.glm5_dispatch_counts = {}
			GLM5AttnWrapper.glm5_dispatch_seen = set()
			return

		seqs = list(batch_sequences or [])
		batch_ids = sorted({
			str(getattr(seq, "batch_id", None) or "-") for seq in seqs
		})
		global_ids = [str(getattr(seq, "global_idx", "-")) for seq in sorted(
			seqs,
			key=lambda seq: getattr(seq, "global_idx", -1),
		)]
		context = {
			"rank": self.rank,
			"batch_ids": ",".join(batch_ids) if batch_ids else "-",
			"global_ids": ",".join(global_ids) if global_ids else "-",
			"bsz": len(seqs),
			"glm5_moe_router_mode": debug.get("glm5_moe_router_mode", "-"),
		}
		trace_id = (
			f"batches={context['batch_ids']}|global_ids={context['global_ids']}|"
			f"router={context['glm5_moe_router_mode']}"
		)
		if (
			not getattr(GLM5AttnWrapper, "glm5_dispatch_trace_enabled", False)
			or getattr(GLM5AttnWrapper, "glm5_dispatch_trace_id", None) != trace_id
		):
			self._flush_glm5_dispatch_trace_summary("switch")
			GLM5AttnWrapper.glm5_dispatch_trace_enabled = True
			GLM5AttnWrapper.glm5_dispatch_trace_id = trace_id
			GLM5AttnWrapper.glm5_dispatch_trace_context = context
			GLM5AttnWrapper.glm5_dispatch_counts = {}
			GLM5AttnWrapper.glm5_dispatch_seen = set()
			logging.warning(
				"[GLM5_DISPATCH_TRACE] rank=%s begin trace=%s batch_ids=%s "
				"global_ids=%s bsz=%s debug_moe_router=%s",
				self.rank,
				trace_id,
				context["batch_ids"],
				context["global_ids"],
				context["bsz"],
				context["glm5_moe_router_mode"],
			)
		else:
			GLM5AttnWrapper.glm5_dispatch_trace_context = context

	def _debug_sequences_for_decode_uuids(self, decode_uuids) -> list:
		if self.global_batch is None:
			return []
		sequences = []
		for uuid in decode_uuids or []:
			seq = self.global_batch.get_sequence(uuid)
			if seq is not None:
				sequences.append(seq)
		return sequences

	# ============ Request Pool: Admission Queue ============

	def set_admission_queue(self, queue) -> None:
		"""Set the mp.Queue used to receive new admission messages during generate()."""
		self._admission_queue = queue

	def set_response_queue(self, queue) -> None:
		"""Set the mp.Queue used to send per-request completion results."""
		self._response_queue = queue

	def _poll_admissions(self) -> bool:
		"""Poll for new admission messages. Called at top of generate() outer loop.

		Only rank 0 polls the queue; result is broadcast to all ranks.
		New sequences are tokenized, assigned ranks, and added to global_batch as QUEUEING.

		Returns:
			True if new sequences were admitted.
		"""
		import queue as queue_mod

		has_new = False
		msg_data = None

		if self.rank == 0 and self._admission_queue is not None:
			try:
				msg = self._admission_queue.get_nowait()
				if msg is None:
					self._shutdown_requested = True
				elif isinstance(msg, dict) and msg.get("type") in self._QUEUE_MESSAGE_TYPES:
					msg_data = msg
					has_new = True
				elif isinstance(msg, dict) and "prompts" in msg:
					# A legacy /v1/inference payload. It matches no branch above,
					# so it used to be dropped right here while the caller sat on
					# response_queue.get() and took the next batch's completion.
					# Nothing in the tree still builds one (the HTTP route returns
					# 410 and WorkerManager.infer is gone), so reaching this line
					# means some other producer is putting legacy payloads on the
					# queue: fail loudly rather than park. Deliberately NOT a
					# Unknown messages must fail loudly rather than being swallowed.
					raise LegacyInferenceDeprecated()
				else:
					raise RuntimeError(
						f"Rank {self.rank}: unexpected admission-queue message: {msg!r}"
					)
			except queue_mod.Empty:
				pass

		# Broadcast status to all ranks
		status = torch.tensor(
			[1 if has_new else 0, 1 if self._shutdown_requested else 0],
			dtype=torch.int32, device=self.torch_device,
		)
		dist.broadcast(status, src=0)
		has_new = status[0].item() == 1
		self._shutdown_requested = status[1].item() == 1

		if has_new:
			container = [msg_data]
			dist.broadcast_object_list(container, src=0)
			msg_data = container[0]
			return self._take_queue_message(msg_data)

		return has_new

	# What rank 0 may take off the admission queue and broadcast.
	_QUEUE_MESSAGE_TYPES = ("admit", "debug_state")

	def _take_queue_message(self, msg: dict) -> bool:
		"""Act on a broadcast admission-queue message; True if it admitted sequences.

		The one place a message from the server is interpreted, on every rank
		and for both readers of the queue (the poll and the idle wait).
		"""
		if msg.get("type") == "debug_state":
			# Not an admission: every rank keeps the new state until its next
			# phase entry adopts it.
			self.receive_debug_state(msg.get("state"))
			return False
		self._admit_sequences_from_message(msg)
		return True

	def _admit_sequences_from_message(self, msg: dict) -> None:
		"""Admit new sequences from an admission message into the live global_batch.

		Adds sequences to an already-running generate() loop without resetting
		state: create entries, bind their prompt ids, assign ranks, build the
		query book.

		Args:
			msg: Dict with keys:
				- "entries": List of dicts, each with "request_id", "input_ids"
				  (the prompt token ids, a 1-D int32 numpy array), "max_tokens",
				  "batch_id", "priority", and optionally "sampling_params"
		"""
		entries = msg.get("entries", [])
		if not entries:
			return
		# Each entry's own budget is the only decode cap. The worker-wide
		# max_decoding_length is the first pool batch's budget, so defaulting
		# to it would silently truncate a later request. Checked before any
		# entry is created so a malformed message admits nothing.
		missing_budget = [
			entry.get("request_id") for entry in entries
			if entry.get("max_tokens") is None
		]
		if missing_budget:
			raise ValueError(
				f"admission entries {missing_budget!r} carry no max_tokens; every "
				"admitted sequence must carry its own decode budget"
			)
		# New live work: the next drain is a new edge for the prefix_drain row.
		self._prefix.rearm_drain_metric()

		# Determine starting global_idx (continue from existing batch)
		existing_max_idx = max(
			(seq.global_idx for seq in self.global_batch), default=-1
		)
		start_idx = existing_max_idx + 1

		# Step 1: Create SequenceEntry objects
		admitted_at = time.time()
		new_uuids = []
		prompt_ids = []
		for i, entry in enumerate(entries):
			global_idx = start_idx + i
			max_dec = int(entry["max_tokens"])
			prompt_ids.append(_admitted_prompt_ids(entry))
			seq = SequenceEntry(
				uuid=entry["request_id"],
				global_idx=global_idx,
				prompt_length=0,  # Set when the prompt is bound
				max_decode_length=max_dec,
			)
			seq.batch_id = entry.get("batch_id")
			seq.priority = entry.get("priority", 0)
			seq.sampling_params = entry.get("sampling_params")
			# Per-request ignore_eos: _should_stop_at_eos(token, seq) never marks
			# this sequence done on an EOS or stop token.
			seq.ignore_eos = bool(entry.get("ignore_eos", False))
			seq.traj_id = entry.get("traj_id")
			seq.session_id = entry.get("session_id")
			seq.parent_session_id = entry.get("parent_session_id")
			seq.admitted_at = admitted_at
			self.global_batch.add_sequence(seq)
			new_uuids.append(seq.uuid)
		self._group_uuids.update(new_uuids)

		# Step 2: Bind the prompt ids (identical on every rank) into the book
		self._bind_admitted_prompts(new_uuids, prompt_ids)

		# Step 2.5: Update max_input_length from admitted sequences
		# This is critical — engine config uses max_input_length for attention mask shape
		max_prompt = max(
			(self.global_batch.get_sequence(u).prompt_length
			 for u in new_uuids if self.global_batch.get_sequence(u) is not None),
			default=0,
		)
		if max_prompt > self.max_input_length:
			self.max_input_length = max_prompt
			if self.rank == 0:
				logging.info(f"[ADMIT] Updated max_input_length to {self.max_input_length}")
			self._update_config_after_tokenization()

		# Step 3: Build local query book entries for new sequences. Ownership and
		# decode groups were assigned during tokenization, before arena views were
		# materialized.
		self._build_local_query_book_for_admitted(new_uuids)

		for uuid in new_uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is not None and seq.session_id is not None and seq.assigned_rank == self.rank:
				logging.info(
					"[SESSION] admit request=%s traj=%s session=%s parent=%s "
					"prompt_tokens=%d rank=%d",
					seq.uuid, seq.traj_id, seq.session_id, seq.parent_session_id,
					seq.prompt_length, self.rank,
				)

		if self.rank == 0:
			logging.info(
				f"[ADMIT] Admitted {len(entries)} sequences "
				f"(global_idx {start_idx}-{start_idx + len(entries) - 1}), "
				f"global_batch now has {len(self.global_batch)} sequences"
			)

	def _bind_admitted_prompts(
		self, uuids: List[str], prompt_ids: List[torch.Tensor]
	) -> None:
		"""Bind newly admitted prompts into trajectory reservations.

		``prompt_ids[i]`` is the prompt of ``uuids[i]`` exactly as the server
		built it: every rank receives the same ids in the admission message, so
		every rank runs this deterministically without a collective. Prompts
		that do not fit the model context are rejected; the rest are written
		into the fixed unified token pool. Only the new sequences are
		processed; the pool reservation is never resized or copied during a
		later admission.
		"""
		sequences = [self.global_batch.get_sequence(u) for u in uuids]
		lengths = [int(token_ids.numel()) for token_ids in prompt_ids]

		# Reject sequences exceeding context length
		rejected_uuids = []
		for seq, length in zip(sequences, lengths):
			if length < self.model_context_length:
				continue
			rejected_uuids.append(seq.uuid)
			if self.rank == 0:
				logging.warning(
					f"[ADMIT] Rejecting {seq.uuid}: prompt length {length} >= "
					f"model context {self.model_context_length}"
				)
			if self._response_queue is not None and self.rank == 0:
				self._response_queue.put({
					"type": "completion",
					"request_id": seq.uuid,
					"batch_id": getattr(seq, 'batch_id', None),
					"error": {
						"code": "context_length_exceeded",
						"message": (
							f"Prompt length {length} exceeds "
							f"model context {self.model_context_length}"
						),
					},
					"text": "",
				})
			self.global_batch.remove_sequence(seq.uuid)

		# Token lengths are now known. Ownership is assigned AFTER the
		# trajectory-book write below: sharing-aware assignment reads prompts
		# through the book, which is the only token store after admission.
		valid_uuids = []
		for i, seq in enumerate(sequences):
			if seq.uuid in rejected_uuids:
				continue
			seq.bind_admission_prompt_length(lengths[i])
			valid_uuids.append(seq.uuid)

		# Reserve the complete fixed model-context page chain and
		# copy the prompt into the same store that will receive decode tokens.
		# Every rank executes this deterministically so local metadata and the
		# node-shared storage have identical slot assignments.
		if self._traj.trajectory_book is None:
			raise RuntimeError("unified trajectory pool is not initialized")
		valid = [
			(seq, prompt_ids[i])
			for i, seq in enumerate(sequences)
			if seq.uuid not in rejected_uuids
		]
		sequence_ids = [seq.uuid for seq, _ in valid]
		reserved_tokens = [self.model_context_length] * len(valid)
		reserved_slots = self._traj.trajectory_book.bind_batch(sequence_ids, reserved_tokens)
		try:
			for (seq, token_ids), slot in zip(valid, reserved_slots):
				actual_prompt_len = int(token_ids.numel())
				self._traj.trajectory_book.write_prompt(slot, token_ids)
				seq.assign_buffer_slot(slot)
				# Token storage is now accessed through QueryBook; these fields are
				# intentionally empty so no stale dense view can escape the book.
				seq.input_ids = None
				seq.decoded_tokens = None
				seq.bind_admitted_prompt(actual_prompt_len)
				# Keep the API generation limit and all SequenceEntry invariants in
				# sync when prompt + requested completion exceeds model context. The
				# physical QueryBook reservation remains a full model-context chain.
				seq.clamp_decode_to_context(actual_prompt_len, self.model_context_length)
		except Exception:
			for slot in reserved_slots:
				if slot in self._traj.trajectory_book._records:
					self._traj.trajectory_book.release(slot)
			raise
		self._publish_trajectory_pool_capacity()

		# Order the admission by prompt prefix before ownership, so a prefix
		# family is not split across two prefill waves. Skipped on a wave
		# that opted out with prefix_rank_assignment_mode 'global_idx'.
		if self._prefill_prefix_pool_enabled():
			self._stamp_prefix_prefill_order(valid_uuids)

		# Ownership assignment runs identically on every rank; the book write
		# above already materialized each prompt node-shared, so the
		# sharing-aware assignment can read tokens through the book.
		if hasattr(self, "_assign_admitted_sequences_to_ranks"):
			self._assign_admitted_sequences_to_ranks(valid_uuids)
		if hasattr(self, "_assign_decode_dp_groups"):
			self._assign_decode_dp_groups(valid_uuids)

	def _assign_admitted_sequences_to_ranks(self, uuids: List[str]) -> None:
		"""Assign newly admitted sequences to ranks.

		Default (BATCHGEN_L2_BALANCE=1, default): least-sum(L²) argmin with
		FFD ordering (longest first). Attention is O(L²) so balancing on L²
		minimizes the wall-clock spread between fastest and slowest rank
		during prefill — without this, all LongBench long-context seqs land
		on rank 14-15 under round-robin and stall the per-iteration barrier.

		Fallback (BATCHGEN_L2_BALANCE=0): least-count argmin (legacy).
		"""
		if self._prefill_prefix_pool_enabled():
			self._assign_ranks_for_prefix_sharing(uuids)
			return
		import os as _os
		use_l2 = _os.environ.get("BATCHGEN_L2_BALANCE", "1") == "1"

		if use_l2:
			# Per-rank load = sum of (prompt_length ** 2) over already-assigned seqs.
			rank_load = [0.0] * self.world_size
			for seq in self.global_batch:
				if seq.uuid in uuids or seq.assigned_rank is None:
					continue
				L = getattr(seq, "prompt_length", 0) or 0
				rank_load[seq.assigned_rank] += float(L) * float(L)

			# Resolve uuids → seqs and sort by length DESC (FFD).
			pending = []
			for uuid in uuids:
				seq = self.global_batch.get_sequence(uuid)
				if seq is None:
					continue
				L = getattr(seq, "prompt_length", 0) or 0
				pending.append((L, uuid))
			pending.sort(key=lambda t: -t[0])

			for L, uuid in pending:
				min_rank = min(range(self.world_size), key=lambda r: rank_load[r])
				self.global_batch.assign_rank(uuid, min_rank)
				rank_load[min_rank] += float(L) * float(L)

			if self.rank == 0 and rank_load:
				lo = min(rank_load); hi = max(rank_load)
				ratio = (hi / lo) if lo > 0 else float("inf")
				logging.info(
					f"[L2_BALANCE] per-rank sum(L^2): min={lo:.3e} max={hi:.3e} "
					f"ratio={ratio:.2f} ranks={[f'{x:.2e}' for x in rank_load]}"
				)
			return

		# Legacy: round-robin / least-count
		rank_counts = [0] * self.world_size
		for seq in self.global_batch:
			if seq.uuid not in uuids and seq.assigned_rank is not None:
				rank_counts[seq.assigned_rank] += 1

		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				continue
			min_rank = rank_counts.index(min(rank_counts))
			self.global_batch.assign_rank(uuid, min_rank)
			rank_counts[min_rank] += 1

	def _check_planned_server_layout(self, manager_class) -> None:
		"""Take the layout the family's planner resolved and check it before
		the manager is built.

		The layout comes with the planned config (``Basic_Config.server_layout``)
		and is required: a model that plans none is refused by name. One
		outside the family's implemented table is refused here too, with no
		model object created yet, and every later reader of a group width
		takes it from this object.
		"""
		from batchgen.parallel_declaration import check_planned_server_layout

		planned = getattr(self.engine_config.Basic_Config, "server_layout", None)
		check_planned_server_layout(manager_class, planned, int(self.world_size))
		self._check_requested_group_sizes(manager_class.__name__, planned)
		self._server_layout = planned

	def _check_requested_group_sizes(self, model: str, layout) -> None:
		"""A launch flag that asks for a group size is honoured or refused,
		never ignored: the resolved layout must have that size."""
		from batchgen.parallel_declaration import check_requested_group_sizes

		check_requested_group_sizes(
			model,
			layout,
			{
				("prefill", "attention"): self.args.prefill_attention_tp,
				("prefill", "moe"): self.args.prefill_moe_ep,
				("decode", "attention"): self.args.decode_attention_tp,
				("decode", "moe"): self.args.decode_moe_ep,
			},
		)

	def _resolve_server_layout(self) -> None:
		"""Check the manager just built against the planned layout.

		Runs right after the manager is constructed, before any weight is
		loaded: the manager must declare exactly the layout its planner
		resolved.
		"""
		from batchgen.parallel_declaration import (
			check_built_layout_is_planned,
			resolve_server_layout,
		)

		layout, _ = resolve_server_layout(self.parallel_manager, int(self.world_size))
		check_built_layout_is_planned(
			type(self.parallel_manager).__name__, self._server_layout, layout
		)

	def _decode_attn_tp_size(self) -> int:
		"""The decode attention group size, read from the server layout."""
		return self._server_layout.decode.attention.group_size

	def _prefill_attn_tp_size(self) -> int:
		"""The prefill attention group size, read from the prefill phase's own
		layout (C1: each phase owns its layout)."""
		return self._server_layout.prefill.attention.group_size

	def _build_decode_phase_context(self) -> DecodePhaseContext:
		"""Collect the frozen decode admission context from the worker state.

		Direct callers are the decode-phase entry bracket and
		``_decode_phase_context`` outside a decode phase; a call site inside
		a decode phase reads the phase's held context instead, so a mid-phase
		rebuild cannot fork two views of the phase.
		"""
		return DecodePhaseContext(
			facts=RankFacts(
				rank=self.rank,
				world_size=self.world_size,
				local_rank=self.local_rank,
				local_world_size=self.local_world_size,
				rank_ctx=self.rank_ctx,
				attn_tp_size=self._decode_attn_tp_size(),
				device=self.torch_device,
				page_size=self.PAGE_SIZE,
				decision_interval=self.DECISION_INTERVAL,
				enable_prefix_cache=self.enable_prefix_cache,
				enable_host_kv_eviction=self.enable_host_kv_eviction,
				host_kv_chunk_size=self.host_kv_chunk_size,
				prefix_cache_debug_stats=self.prefix_cache_debug_stats,
				kv_stats_native=self._kv_stats_native,
				kv_stats_compare=self._kv_stats_compare,
				shared_prefix_admission=self.shared_prefix_admission,
			),
			sched=SchedulingState(
				pool=self.global_batch,
				seq_table=self.seq_table,
				trajectories=self._traj,
				prefix=self._prefix,
			),
			gpu_kv=self.gpu_paged_kv_cache_manager,
			host_view=getattr(self, "host_paged_kv_worker_view", None),
			host_view_aux=getattr(self, "host_paged_kv_worker_view_aux", None),
			core_engine=getattr(self, "core_engine", None),
			gpu_resident=getattr(self, "_sequences_with_gpu_kv", None),
			prefix_coordinator=getattr(self, "prefix_cache_coordinator", None),
			prefix_runtime=getattr(self, "prefix_cache_runtime_config", None),
			chunk_sizer=getattr(self, "adaptive_chunk_sizer", None),
			parallel_manager=getattr(self, "parallel_manager", None),
		)

	def _enter_decode_phase_context(self) -> None:
		"""Decode-phase entry: build the phase's ONE admission context.

		Runs once per decode wave in ``generate``, after the wave's decode
		model load and GPU KV pool init — the pool bind
		(``_bind_gpu_paged_kv_manager``) is the only post-setup reassignment
		of a context field, so building after it lets the held context carry
		the live pool for the whole phase. Entering with a context still
		held is a lifecycle bug, never a refresh point.
		"""
		if self._held_decode_phase_context is not None:
			raise RuntimeError(
				f"Rank {self.rank}: decode-phase entry found a held decode "
				"context; the previous decode phase did not exit through "
				"_exit_decode_phase_context"
			)
		self._held_decode_phase_context = self._build_decode_phase_context()

	def _exit_decode_phase_context(self) -> None:
		"""Decode-phase exit: drop the held context, on every path out."""
		self._held_decode_phase_context = None

	def _decode_phase_context(self) -> DecodePhaseContext:
		"""The running decode phase's held context; a fresh build outside one.

		Inside a decode phase (between the enter/exit brackets in
		``generate``) every call returns THE context built at decode-phase
		entry — never a rebuild, so a reassigned worker field cannot
		silently hand two halves of one phase different state. Outside a
		decode phase (prefill admission and prefill-wave bookkeeping,
		startup instance build, completion of prefill-only sequences) each
		caller builds its own frozen snapshot, which is correct there
		because every context field is stable once setup assigned it.
		"""
		held = self._held_decode_phase_context
		if held is not None:
			return held
		return self._build_decode_phase_context()

	def _prefill_phase_context(self) -> PrefillPhaseContext:
		decode_ctx = self._decode_phase_context()
		return PrefillPhaseContext(
			facts=decode_ctx.facts,
			sched=decode_ctx.sched,
			prefix=self._prefix,
		)

	def _owns_local_sequence(self, seq) -> bool:
		"""Delegate: which ranks bind a sequence into the LOCAL table.

		Rule and rationale live on `RankContext.owns_sequence`.
		"""
		return self.rank_ctx.owns_sequence(seq)

	def _owns_host_kv(self, seq) -> bool:
		"""Delegate: which SINGLE rank drives the shared host-KV region.

		Rule and rationale live on `RankContext.owns_host_kv`.
		"""
		return self.rank_ctx.owns_host_kv(seq)

	def _mirror_group_host_kv(
		self,
		uuids: List[str],
		prefix_states: dict,
		*,
		trajectory: bool = False,
	) -> None:
		"""Copy the serve-group leader's host-KV bookkeeping onto its followers.

		G>1 replicates a sequence onto all G ranks of its group, but only the
		leader (``_owns_host_kv``) registers / allocates it in the per-node
		SHARED host region, so the other G-1 ranks come out of prefill config
		with an empty worker-view page table and no prefix state entry
		entry for sequences they must still read. Both are rank-local views of
		page ids the leader has already committed, so one object all-gather
		reproduces them exactly: every follower installs ITS OWN leader's entry.

		The payload is plain tuples and dicts — the coordinator attachment and
		its lookup result belong to the leader alone — so a mirrored state
		carries ``lookup_result=None`` plus the leader's page ids per KV group,
		which is how ``shared_page_ids_for_group`` resolves a planned chain. A
		prefill prefix-pool wave adds its segments' pseudo sequence ids and Host
		pages, so every rank's segment row offloads land on the leader's pages.

		No-op for G==1, where the host-KV owner is the only rank holding the
		sequence. For G>1 every rank reaches the collective: the admission is
		identical on all ranks while ``uuids`` is not, and the gather sits
		outside the leader branch.
		"""
		G = self._decode_attn_tp_size()
		if G <= 1:
			return
		from batchgen.decode_dp_group import (
			host_kv_owner_rank,
			host_page_table_payload,
			install_host_page_tables,
			require_serve_group_within_node,
		)
		from batchgen.prefix_reuse.prefill import PrefixCacheSequenceState

		require_serve_group_within_node(G, self.local_world_size)

		host_views = self._host_views_by_group()
		wave = getattr(self, "_prefill_pool_wave", None)
		if trajectory:
			# Pendings created during a pass's DECODE phase (a commit whose
			# D2H retired after the post-prefill finalize, e.g. the last
			# overflow wave's sequence) would otherwise install only at the
			# NEXT pass's post-prefill finalize -- one publish window too
			# late for this gather. Ordering is the pass boundary itself: a
			# rank reaches this config only after returning from the previous
			# pass, so every rank's shard writes for those pendings are done,
			# and no pending from THIS pass can exist yet (its prefill has
			# not run).
			self._finalize_trajectory_frontiers()
		payload = None
		if uuids and all(
			self._owns_host_kv(self.global_batch.get_sequence(uuid))
			for uuid in uuids
		):
			segments = None
			if wave is not None:
				from batchgen.prefix_reuse.wave_runtime import segment_mirror_payload

				segments = segment_mirror_payload(wave)
			page_tables = host_page_table_payload(
				self.global_batch, host_views, uuids
			)
			global_ids = page_tables["global_ids"]
			prefix = {}
			for global_id in global_ids:
				state = prefix_states.get(global_id)
				if state is None:
					continue
				prefix[global_id] = (
					int(state.attached_tokens),
					int(state.compute_cached_tokens),
					{
						group_id: tuple(
							int(page)
							for page in state.shared_page_ids_for_group(group_id)
						)
						for group_id in host_views
					},
					# The plan's restore decision travels with the start it
					# set, so a follower's state carries the leader's.
					int(state.trajectory_restore_boundary),
				)
			payload = {
				**page_tables,
				"prefix": prefix,
				# A pooled segment's Host pages are the leader's too, but every
				# rank of the group offloads the segment rows it computed, so the
				# followers need the pages those rows must land on.
				"segments": segments,
				# 方案甲, UNGATED: every admitted sequence's per-sequence KDA
				# record arena (reserved by the leader at admission) rides
				# this same gather, so each follower can address its own unit
				# windows at the wave's prefill end. Empty for a model
				# without recurrent state.
				"kda_records": self._kda_record_mirror_payload(uuids),
				# M3 Slice 1c rides THIS gather rather than adding one: the
				# G-wide snapshot arena's page ids (so every rank can address
				# its own shard window at the commit boundary) and the leader's
				# frontier hits (so the group restores on one decision).
				"frontier_arenas": (
					self._reserve_trajectory_arenas(uuids)
					if trajectory
					else {}
				),
				"frontier_restores": (
					self._trajectory_restore_payload() if trajectory else {}
				),
				# M3 Slice 3a: this group's committed sessions. The gather
				# below is over the DEFAULT process group -- the whole world,
				# not the serve group -- so one leader's summary reaches every
				# rank of every group, which is what makes the admission pin
				# world-consistent.
				"frontier_sessions": (
					self._trajectory_session_summary() if trajectory else {}
				),
			}
		if payload is None and trajectory:
			# A leader with no prefill sequence this pass still speaks for its
			# group's committed sessions: the summary is registry state, not
			# pass state, and every rank's admission pin folds it from this
			# same gather. Gating it on having host KV to mirror starves the
			# world map whenever a flag-on pass lands entirely on the other
			# group(s) -- the other groups' sessions then surface only one
			# pass later, after that pass's pins and pool plan already ran.
			summary = self._trajectory_session_summary()
			if summary:
				payload = {"frontier_sessions": summary}

		gathered = [None] * self.world_size
		dist.all_gather_object(gathered, payload)

		if trajectory:
			# EVERY rank folds EVERY leader's summary -- leaders included, so
			# this runs before the leader's early return below. Group
			# assignment is replicated across ranks and must agree, so its
			# input may not be a rank-local subset.
			self._fold_trajectory_session_groups(gathered)

		leader = host_kv_owner_rank(self.rank // G, G)
		if leader == self.rank:
			return
		entry = gathered[leader]
		if entry is None or "global_ids" not in entry:
			# None, or a summary-only payload from a leader that served no
			# prefill this pass: either way the leader mirrored no host KV
			# (the fold above already consumed its session summary).
			if uuids:
				raise RuntimeError(
					f"Rank {self.rank}: serve-group leader {leader} mirrored no "
					f"host KV for the {len(uuids)} sequences this rank serves"
				)
			return
		install_host_page_tables(host_views, entry)
		segments = entry.get("segments")
		if (segments is None) != (wave is None):
			raise RuntimeError(
				f"Rank {self.rank}: serve-group leader {leader} planned "
				f"{'a' if segments is not None else 'no'} prefix pool wave while "
				f"this rank planned {'one' if wave is not None else 'none'}"
			)
		if segments is not None:
			from batchgen.prefix_reuse.wave_runtime import install_mirrored_segments

			install_mirrored_segments(wave, segments, host_views)
		for global_id, (attached, cached, shared, restore) in entry["prefix"].items():
			state = PrefixCacheSequenceState(
				lookup_result=None,
				attached_tokens=attached,
				compute_cached_tokens=cached,
				planned_shared_page_ids={
					int(group_id): tuple(pages)
					for group_id, pages in shared.items()
				},
				trajectory_restore_boundary=int(restore),
			)
			prefix_states[global_id] = state
			self._prefix.install_state(global_id, state)
		# 方案甲 follower side, ungated: adopt the leader's per-sequence
		# record arenas so this rank's unit writes at the prefill end land
		# in the right windows.
		self._adopt_kda_record_mirror(entry.get("kda_records") or {})
		if trajectory:
			# M3 Slice 1c, follower side. Both halves come from the leader: the
			# arena this rank writes its own units into, and the hit it must
			# restore. Taking the leader's decision is what keeps the group's
			# prefill in lockstep -- G independent lookups could disagree, and
			# a rank that declined while its peers restored would run the same
			# suffix against a zeroed head shard.
			self._traj.trajectory_arena_payload = dict(
				entry.get("frontier_arenas") or {}
			)
			self._traj.trajectory_mirrored_restores = dict(
				entry.get("frontier_restores") or {}
			)
			self._adopt_mirrored_trajectory_arenas(
				self._traj.trajectory_arena_payload
			)
			if self._traj.trajectory_arena_payload or self._traj.trajectory_mirrored_restores:
				logging.info(
					"[TRAJECTORY_FRONTIER] Rank %s group_rank=%s adopted %s arena(s) "
					"and %s mirrored restore(s) from serve-group leader %s",
					self.rank,
					self._trajectory_group_geometry()[1],
					len(self._traj.trajectory_arena_payload),
					len(self._traj.trajectory_mirrored_restores),
					leader,
				)

	def _mirror_group_host_page_tables(self, uuids: List[str]) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._mirror_group_host_page_tables(
			self._decode_phase_context(), uuids,
		)

	def _assign_decode_dp_groups(self, uuids: List[str]) -> None:
		"""Stamp ``seq.decode_dp_group`` (Option 1: at admission / prefill config,
		BEFORE the group-predicate binding — not at the decode transition).

		ADDITIVE — ``assigned_rank`` is untouched. For G==1 the group equals the
		rank and nothing keys on this field, so we skip entirely: the validated
		pure-DP path never carries a group id. For G>1 the G ranks of a group own
		the SAME sequences from prefill onward, so the assignment is over
		``num_dp = world_size // G`` groups, L^2-balanced against the sequences
		already grouped (mirrors ``_assign_admitted_sequences_to_ranks``).
		Idempotent (skips already-grouped seqs) and deterministic across ranks:
		identical inputs -> identical map.

		A wave served through the in-wave prefix pool with more than one group
		instead packs by predicted prefill seconds, so a prefix family shares
		one group's pool (``_pack_decode_dp_groups_for_sharing``). That is the
		default; ``prefix_rank_assignment_mode: "global_idx"`` takes the
		L^2 assignment above instead.

		A committed trajectory contributes resident leading tokens on its owning
		group to that same objective, even without ``packing_v2``. The packer
		may place a continuation elsewhere when recomputing the prefix lowers
		the busiest group's cost. Evicted re-entries remain hard-pinned.
		"""
		G = self._decode_attn_tp_size()
		if G <= 1 or not uuids:
			return
		from batchgen.decode_dp_group import (
			assign_decode_dp_groups,
			count_rows_per_group,
			format_decode_group_plan_line,
			num_decode_dp_groups,
		)
		num_dp = num_decode_dp_groups(self.world_size, G)
		# Free and byte-identical whenever no session map exists, which is
		# every run that never turned the trajectory flag on.
		residency = self._trajectory_session_residency(uuids, num_groups=num_dp)
		prior = [0.0] * num_dp
		to_assign = set(uuids)
		for seq in self.global_batch:
			if seq.uuid in to_assign or seq.decode_dp_group is None:
				continue
			L = getattr(seq, "prompt_length", 0) or 0
			prior[seq.decode_dp_group] += float(L) * float(L)
		lengths, seqs = [], []
		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			# Idempotent: only FIRST entry (PREFILLED->IN_DECODE). A re-entry
			# (ON_HOLD->IN_DECODE) keeps its group — its head-sharded KDA state
			# already lives on that group's ranks, so re-grouping would strand it.
			if seq is None or seq.decode_dp_group is not None:
				continue
			lengths.append(getattr(seq, "prompt_length", 0) or 0)
			seqs.append(seq)
		if not seqs:
			return
		if (
			num_dp > 1
			and (
				residency
				or (self._prefill_prefix_pool_enabled() and self._prefix_rank_packing_mode(seqs))
			)
		):
			if residency:
				seqs.sort(key=lambda seq: seq.uuid)
			placement = "packer"
			groups = self._pack_decode_dp_groups_for_sharing(seqs, num_dp, residency)
		else:
			placement = "l2"
			# An evicted re-entry returns to the group it decoded on: its
			# decoded suffix lives only in that group's node's trajectory book.
			# It loads that group like any grouped sequence; the rest balance.
			groups = [seq.evicted_from_dp_group for seq in seqs]
			fresh = [i for i, g in enumerate(groups) if g is None]
			for i, g in enumerate(groups):
				if g is not None:
					prior[g] += float(lengths[i]) * float(lengths[i])
			placed = assign_decode_dp_groups(
				[lengths[i] for i in fresh], num_dp, prior_load=prior
			)
			for i, g in zip(fresh, placed):
				groups[i] = g
		for seq, g in zip(seqs, groups):
			# Grouped again: the eviction record has served its purpose, and
			# a later eviction records the then-current group afresh.
			seq.assign_decode_group(g)
		if self.rank == 0:
			# Rows per group after this stamp: the rows just placed and every
			# grouped row still to decode. The fullest group sets the decode
			# graph bucket, so equal totals can decode on different buckets.
			logging.info(format_decode_group_plan_line(
				placement,
				count_rows_per_group(groups, num_dp),
				count_rows_per_group(
					(other.decode_dp_group for other in self.global_batch
					 if other.status != SequenceStatus.COMPLETED),
					num_dp,
				),
			))
		for uuid in sorted(residency):
			owner, boundary = residency[uuid]
			seq = self.global_batch.get_sequence(uuid)
			honored = seq.decode_dp_group == owner
			self._traj.trajectory_session_groups.record_pin(placed_on_owner=honored)
			logging.info(
				"[TRAJECTORY_FRONTIER] Rank %s sequence %s owner_group=%s "
				"placed_group=%s boundary=%s honored_on_owner=%s placed_offgroup=%s",
				self.rank, seq.uuid, owner, seq.decode_dp_group, boundary,
				honored, not honored,
			)

	def _pack_decode_dp_groups_for_sharing(self, seqs, num_dp: int, residency=None) -> List[int]:
		"""Place ungrouped sequences on serve groups by predicted prefill seconds.

		A group prefills its members through its own in-wave prefix pool, so a
		prefix family split across groups recomputes the shared prefix once per
		group. ``pack_groups_for_sharing`` keeps a family on one group unless
		splitting it lowers the busiest group's predicted seconds.

		Load already committed to a group is pinned there: every grouped
		sequence that still owes a prefill, scored by its length alone (see
		``prompt_score_from_length``). Sequences already decoding owe no prefill
		seconds and are not counted, unlike the L^2 prior, which charges a group
		for its whole standing decode batch.

		Prompts are read from the node-shared trajectory book, which admission
		writes on every rank before grouping, and every input here is replicated,
		so every rank computes the same map. A re-entry is not packed and its
		prompt is never read: its decoded suffix lives only in the trajectory
		book of the node it decoded on, so it returns to the group recorded at
		eviction (``evicted_from_dp_group``) and pins its length-only score
		there. A re-entry without that record cannot be placed and is refused.
		"""
		from batchgen.prefix_reuse.rank_packing import (
			pack_groups_for_sharing,
			prompt_score_from_length,
		)

		profile = self._cached_prefix_rank_cost_profile(
			self._prefix_rank_cost_profile_disabled(seqs)
		)
		page_tokens = int(self.prefix_cache_runtime_config.group_specs[0].raw_page_tokens)
		chunk_tokens = self._server_prefill_token_cap()

		def pinned_load(seq):
			# Length-only: a re-entry's tokens are readable on one node only.
			return prompt_score_from_length(
				int(seq.prompt_length),
				block_tokens=page_tokens,
				chunk_tokens=chunk_tokens,
				profile=profile,
			)

		groups = []
		queued = []
		fixed = []
		for seq in seqs:
			group = seq.evicted_from_dp_group
			if group is None and (
				seq.status == SequenceStatus.EVICTED
				or getattr(seq, "evicted_token_ids", None) is not None
			):
				raise RuntimeError(
					f"re-entering sequence {seq.uuid} has no recorded serve group "
					"to return to; its decoded tokens live only on the node it "
					"decoded on, so it cannot be placed identically on every rank"
				)
			if group is not None:
				fixed.append((int(group), pinned_load(seq)))
			else:
				queued.append(seq)
			groups.append(group)
		owes_prefill = (
			SequenceStatus.QUEUEING, SequenceStatus.IN_PREFILL, SequenceStatus.EVICTED
		)
		for seq in self.global_batch:
			if seq.decode_dp_group is None or seq.status not in owes_prefill:
				continue
			fixed.append((int(seq.decode_dp_group), pinned_load(seq)))
		prompts = [
			self._trajectory_tokens(seq, length=seq.prompt_length).tolist()
			for seq in queued
		]
		packed = iter(pack_groups_for_sharing(
			prompts,
			num_groups=num_dp,
			block_tokens=page_tokens,
			chunk_tokens=chunk_tokens,
			profile=profile,
			fixed=fixed,
			resident=[
				{residency[seq.uuid][0]: residency[seq.uuid][1]}
				if seq.uuid in residency else {}
				for seq in queued
			] if residency else (),
		))
		return [next(packed) if group is None else group for group in groups]

	def _check_decode_dp_group_plan_identical(self, uuids: List[str]) -> None:
		"""All ranks must have stamped the SAME serve-group map. Collective.

		``rank_in_decode_group`` resolves ownership from each rank's own copy of
		the map, so the map is not a hint: it decides which ranks bind a
		sequence, run its prefill and allocate its head-sharded KDA state. A
		rank that derived a different group for one sequence binds a row whose
		state another group created, and the mismatch first appears far away —
		``KeyError: Sequence <global_idx> has no KDA state item`` at the decode
		entry, on a rank that never prefilled it.

		Both stampers are deterministic functions of replicated inputs: the
		admission list (broadcast from rank 0), prompt lengths, and the prompts
		themselves read through the node-shared trajectory book, which every
		rank wrote before grouping. So agreement is derivable, not hoped for,
		and a divergence means one of those inputs was not in fact replicated —
		which is a bug to name here, at the stamp, rather than to debug three
		phases later. The rank packer already carries this check
		(``_assign_ranks_for_prefix_sharing``); the group packer did not.

		Cheap: one int64 all_gather of two values per wave, plus a second one
		only on the failing path to name the first diverging sequence.
		"""
		if self._decode_attn_tp_size() <= 1 or self.world_size <= 1:
			return
		from batchgen.decode_dp_group import (
			decode_group_plan_digest,
			first_group_disagreement,
		)

		pairs = []
		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				continue
			pairs.append((int(seq.global_idx), seq.decode_dp_group))
		pairs.sort(key=lambda item: item[0])
		check = torch.tensor(
			[decode_group_plan_digest(pairs), len(pairs)],
			dtype=torch.int64, device=self.torch_device,
		)
		gathered = [torch.zeros_like(check) for _ in range(self.world_size)]
		dist.all_gather(gathered, check)
		# This rank's own digest joins the comparison explicitly rather than
		# through ``gathered[self.rank]``: the check must hold on what this
		# rank actually stamped, not on the slot the collective happened to
		# fill for it.
		digests = {int(item[0].item()) for item in gathered}
		digests.add(int(check[0].item()))
		if len(digests) == 1:
			return
		counts = {int(item[1].item()) for item in gathered}
		counts.add(len(pairs))
		named = None
		if len(counts) == 1:
			# Same sequences everywhere, so the group vectors are comparable
			# column by column. Every rank reaches this second collective: they
			# all saw the same differing digests.
			groups = torch.tensor(
				[-1 if group is None else int(group) for _, group in pairs],
				dtype=torch.int64, device=self.torch_device,
			)
			views = [torch.zeros_like(groups) for _ in range(self.world_size)]
			dist.all_gather(views, groups)
			named = first_group_disagreement(
				[global_idx for global_idx, _ in pairs],
				# This rank's own vector is compared explicitly, for the same
				# reason its digest is.
				[groups.tolist()] + [view.tolist() for view in views],
			)
		raise RuntimeError(
			"decode serve-group map diverged across ranks: rank "
			f"{self.rank} digest {int(check[0].item())} over {len(pairs)} "
			f"sequences; per-rank sequence counts {sorted(counts)}"
			+ (
				f"; first disagreement global_idx={named[0]} "
				f"groups_by_rank={named[1]}" if named is not None else ""
			)
		)

	def _check_local_binding_matches_group(
		self, uuids: List[str], where: str
	) -> None:
		"""Delegate: a local row exists iff this rank's group owns the sequence.

		Rule and rationale live on `SequenceTable.check_binding_matches_group`.
		"""
		self.seq_table.check_binding_matches_group(
			uuids,
			where,
			rank_ctx=self.rank_ctx,
			get_sequence=self.global_batch.get_sequence,
		)

	def _bind_local_sequence_to_query_book(
		self,
		uuid: str,
		local_idx: Optional[int] = None,
	) -> int:
		"""Bind a sequence UUID to a local slot and refresh its query_book entry."""
		seq = self.global_batch.get_sequence(uuid)
		return bind_query_book_slot(
			uuid,
			seq,
			query_book=ensure_query_book(self),
			table=self.seq_table,
			local_idx=local_idx,
		)

	def _build_local_query_book_for_admitted(self, uuids: List[str]) -> None:
		"""Build local query book entries for newly admitted sequences on this rank.

		Option 1: under G>1 every rank of a sequence's serve-group binds it (see
		``_owns_local_sequence``), so the group holds the sequence replicated from
		admission. G==1 keeps the single-owner (assigned_rank) binding unchanged.
		"""
		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None or not self._owns_local_sequence(seq):
				continue
			self._bind_local_sequence_to_query_book(uuid)

	def _trajectory_slot(self, seq: SequenceEntry) -> int:
		if self._traj.trajectory_book is None:
			raise RuntimeError(f"sequence {seq.uuid} has no active trajectory slot")
		try:
			# Slot numbers are local to a node's allocator, so the same UUID holds
			# different slots on different nodes; never trust the process-global
			# ``_buffer_slot`` field (last set on another node) as the lookup key.
			return self._traj.slot_for(seq.uuid)
		except KeyError as exc:
			raise RuntimeError(
				f"sequence {seq.uuid} has no active trajectory reservation"
			) from exc

	def _trajectory_tokens(
		self,
		seq: SequenceEntry,
		*,
		start: int = 0,
		length: Optional[int] = None,
		dtype: torch.dtype = torch.int32,
	) -> torch.Tensor:
		"""Materialize a trajectory span; no persistent storage view escapes."""
		if self._traj.trajectory_book is None:
			raise RuntimeError("unified trajectory pool is not initialized")
		if dtype not in (torch.int32, torch.int64):
			raise ValueError(f"unsupported trajectory dtype: {dtype}")
		valid = self._traj.metadata(self._trajectory_slot(seq)).token_length
		if length is None:
			length = valid - start
		out = torch.empty(int(length), dtype=torch.int32)
		self._traj.copy_span_to(
			self._trajectory_slot(seq), out, start=int(start), length=int(length)
		)
		return out if dtype == torch.int32 else out.to(dtype=torch.int64)

	def _trajectory_decoded_tokens(self, seq: SequenceEntry) -> torch.Tensor:
		"""Materialize generated tokens for output and repetition checks."""
		return self._traj.generated_tokens(self._trajectory_slot(seq))

	def _append_trajectory_token(self, seq: SequenceEntry, token_id: int) -> int:
		if self._traj.trajectory_book is None:
			raise RuntimeError("unified trajectory pool is not initialized")
		return self._traj.append_token(self._trajectory_slot(seq), int(token_id))

	def _append_trajectory_tokens(
		self, sequences: Sequence[SequenceEntry], token_ids: Sequence[int]
	) -> None:
		"""Append one host-side token per sequence through a single call.

		The caller passes exactly the rows that must receive a token: the
		decode loop drops retired rows first (see [COMPLETED_ROW_SKIP]), so
		this helper never decides which rows are live.
		"""
		if self._traj.trajectory_book is None:
			raise RuntimeError("unified trajectory pool is not initialized")
		if len(sequences) != len(token_ids):
			raise ValueError(
				f"trajectory append batch mismatch: {len(sequences)} != {len(token_ids)}"
			)
		if not sequences:
			return
		slots = [self._trajectory_slot(seq) for seq in sequences]
		self._traj.append_tokens(slots, token_ids)

	def _append_trajectory_batch(
		self, batch: Sequence[int], token_ids: torch.Tensor
	) -> None:
		if self._traj.trajectory_book is None:
			raise RuntimeError("unified trajectory pool is not initialized")
		if token_ids.numel() != len(batch):
			raise ValueError(
				f"trajectory append batch mismatch: {len(batch)} != {token_ids.numel()}"
			)
		sequences = []
		for local_idx in batch:
			uuid = self._local_to_uuid_map[local_idx]
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				raise KeyError(f"missing sequence for local_idx={local_idx}")
			sequences.append(seq)
		self._append_trajectory_tokens(
			sequences, token_ids.reshape(-1).to(device="cpu").tolist()
		)

	def _sync_trajectory_metadata(
		self, seq: SequenceEntry, state: Dict[str, object]
	) -> None:
		"""Refresh a local QueryBook mirror from the owning rank's lengths."""
		if not self._traj.has_sequence(seq.uuid):
			return
		token_length = state.get("trajectory_token_length")
		if token_length is None:
			return
		self._traj.synchronize_metadata(
			self._trajectory_slot(seq),
			prompt_length=int(state["prompt_length"]),
			token_length=int(token_length),
			decoded_length=int(
				state.get("trajectory_decoded_length", state["decoded_length"])
			),
		)

	def _report_completion(self, uuid: str, gathered_text: str = None) -> None:
		"""Report a single sequence completion to the response queue.

		Also frees the QueryBook buffer slot so it can be reused by new admissions.

		Split by duty, keeping the original statement order: the output
		path is the `_completion_outlet_read` / `_completion_outlet_send` pair
		on the worker, the pure resource releases run in the KV capacity
		engine, and the worker-side capacity publish and drain metric stay at
		their original positions between them.

		Args:
			uuid: Sequence UUID.
			gathered_text: Pre-gathered decoded text from _gather_completed_tokens.
				If provided, uses this instead of reading from local decoded_tokens
				(which may be empty on rank 0 for sequences owned by other ranks).
		"""
		outlet = self._completion_outlet_read(uuid, gathered_text)
		if outlet is None:
			return
		seq, fallback_text, trajectory_slot = outlet
		self._release_completed_trajectory_slot(trajectory_slot)
		self._publish_trajectory_pool_capacity()
		self._release_completed_slot_index(seq, uuid)
		self._maybe_emit_prefix_drain_metric()
		self._completion_outlet_send(uuid, seq, gathered_text, fallback_text)

	def _completion_outlet_read(self, uuid: str, gathered_text: str = None):
		"""Read side of the completion outlet: the row and its fallback text.

		Returns ``None`` for an unknown uuid (the completion was already
		reported), else ``(seq, fallback_text, trajectory_slot)``. The
		fallback text is decoded on rank 0 only, and only when the caller did
		not pre-gather the text.
		"""
		seq = self.global_batch.get_sequence(uuid)
		if seq is None:
			return
		fallback_text = ""
		trajectory_slot = None
		if self._traj.trajectory_book is not None and self._traj.trajectory_book.has_sequence(uuid):
			trajectory_slot = self._traj.trajectory_book.slot_for(uuid)
		if (
			self.rank == 0
			and gathered_text is None
			and seq.decoded_length > 0
			and trajectory_slot is not None
		):
			try:
				fallback_text = self._decode_tokens_to_string(
					self._trajectory_decoded_tokens(seq)
				)
			except Exception:
				fallback_text = ""
		return seq, fallback_text, trajectory_slot

	def _release_completed_trajectory_slot(self, trajectory_slot) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_completed_trajectory_slot(
			self._decode_phase_context(),
			trajectory_slot,
		)

	def _release_completed_slot_index(self, seq, uuid: str) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_completed_slot_index(
			self._decode_phase_context(),
			seq,
			uuid,
			query_book=self.query_book,
		)

	def _completion_outlet_send(
		self, uuid: str, seq, gathered_text: str, fallback_text: str
	) -> None:
		"""Send side of the completion outlet: session log and result put."""
		# Cached/computed refer to the sequence's last prefill: computed is the
		# prompt tokens that prefill ran, cached the ones it took from cache.
		cached_tokens = int(seq.prefix_cached_tokens)
		computed_tokens = max(int(seq.prompt_length) - cached_tokens, 0)
		if seq.session_id is not None and seq.assigned_rank == self.rank:
			logging.info(
				"[SESSION] complete request=%s traj=%s session=%s parent=%s "
				"prompt_tokens=%d cached_tokens=%d computed_tokens=%d "
				"decoded_tokens=%d rank=%d",
				seq.uuid, seq.traj_id, seq.session_id, seq.parent_session_id,
				seq.original_prompt_length, cached_tokens, computed_tokens,
				seq.decoded_length, self.rank,
			)

		# Only rank 0 sends to response queue
		if self.rank != 0 or self._response_queue is None:
			return

		# Use gathered text if provided, otherwise read from local buffer
		text = gathered_text if gathered_text is not None else fallback_text
		self._response_queue.put({
			"type": "completion",
			"request_id": uuid,
			"batch_id": getattr(seq, "batch_id", None),
			"global_idx": seq.global_idx,
			"text": text,
			# Re-entry turns prior completion tokens into the internal prompt so
			# the KV state can be recomputed.  OpenAI usage must still report the
			# caller's original prompt, not that internal reconstructed length.
			"prompt_length": seq.original_prompt_length,
			"decoded_length": seq.decoded_length,
			"finish_reason": self._get_finish_reason(seq),
			"cached_tokens": cached_tokens,
			"computed_tokens": computed_tokens,
			"admitted_at": seq.admitted_at,
			"completed_at": time.time(),
		})

	def _gather_completed_tokens(self, completed_uuids: List[str]) -> dict:
		"""Gather decoded tokens from owning ranks for completed sequences.

		Each rank writes decoded tokens only for sequences it owns. This method
		uses all_gather_object to collect tokens from all ranks so rank 0 can
		report them correctly.

		Returns:
			Dict mapping uuid -> decoded text string.
		"""
		if not completed_uuids:
			return {}

		# Each rank provides tokens for its locally-owned completed sequences.
		# The prompt tokens their last prefill took from the prefix cache come
		# only from the rank that owns the sequence's host KV
		# (_owns_host_kv): under G>1 every rank of the serve group holds the
		# sequence, but only the leader drives its prefix state, so a
		# follower's count is not authoritative. Others send None.
		my_tokens = {}
		for uuid in completed_uuids:
			if uuid in self._uuid_to_local_map:
				local_idx = self._uuid_to_local_map[uuid]
				seq = self.global_batch.get_sequence(uuid)
				if seq is not None and local_idx in self.query_book:
					decoded_tokens = self._trajectory_decoded_tokens(seq)
					try:
						text = self._decode_tokens_to_string(decoded_tokens)
					except Exception:
						text = ""
					cached = None
					if self._owns_host_kv(seq):
						state = self._prefix.prefix_sequence_states.get(seq.global_idx)
						cached = 0 if state is None else int(state.compute_cached_tokens)
					my_tokens[uuid] = (text, cached)

		# All ranks participate in gather
		all_tokens = [None] * self.world_size
		dist.all_gather_object(all_tokens, my_tokens)

		# Merge. Under G>1 a uuid arrives from every rank of its serve group;
		# exactly one of them (the host-KV owner) carries its cached count.
		# Every rank merges the same gathered data, so a violation raises on
		# all ranks alike rather than desynchronising them.
		merged = {}
		owner_cached = {}
		for src_rank, rank_tokens in enumerate(all_tokens):
			if rank_tokens:
				for uuid, (text, cached) in rank_tokens.items():
					merged[uuid] = text
					if cached is None:
						continue
					if uuid in owner_cached and owner_cached[uuid][1] != cached:
						raise RuntimeError(
							f"cached_tokens for {uuid} disagree between host-KV "
							f"owners: rank {owner_cached[uuid][0]} reports "
							f"{owner_cached[uuid][1]}, rank {src_rank} reports {cached}"
						)
					owner_cached[uuid] = (src_rank, cached)
		missing = sorted(set(merged) - set(owner_cached))
		if missing:
			raise RuntimeError(
				f"no host-KV owner reported cached_tokens for completed "
				f"sequence(s) {missing[:8]} ({len(missing)} total)"
			)
		for uuid, (_, cached) in owner_cached.items():
			seq = self.global_batch.get_sequence(uuid)
			if seq is not None:
				seq.prefix_cached_tokens = cached
		return merged

	# ============ End Request Pool Methods ============

	def _bump_decode_row_epoch(self) -> int:
		"""Stamp a change to the ordered decode row set.

		Call sites are the two places `batch` is rebound (the page boundary
		planner and the async-load finalizer) and the host-rebalance remap of
		`_local_to_uuid_map`, which can change which sequence a row resolves to
		without changing `batch` at all. Anything that holds state keyed to the
		row order -- today, the resident sampling-parameter tensors -- is
		invalidated by this.
		"""
		self._decode_row_epoch += 1
		return self._decode_row_epoch

	def _build_sampling_tensors(self, batch_sequences: list) -> tuple:
		"""Build [B] sampling param tensors for the active decode batch.

		Reference implementation. The steady-state decode step path does NOT
		call this -- it reads the resident tensors
		(`batchgen.worker.sampling_residency`) instead, because this function's
		`torch.tensor(..., device=cuda)` calls are pageable-source H2D copies
		that block the host until the whole-model graph replay already queued on
		the stream retires. This stays as the reference the residency is tested
		against, and as the path every non-decode caller keeps using.

		Returns:
			(temps, top_ps, top_ks) tensors on the model's device, or (None, None, None)
			if no sequence in the batch carries sampling params.
		"""
		if not batch_sequences:
			return None, None, None

		has_sequence_params = any(
			getattr(seq, "sampling_params", None) is not None
			for seq in batch_sequences
		)
		if not has_sequence_params:
			return None, None, None

		device = next(self.model.parameters()).device
		params = [getattr(seq, "sampling_params", None) or {} for seq in batch_sequences]

		temps = torch.tensor(
			[p.get('temperature', 0.0) or 0.0 for p in params],
			dtype=torch.float32, device=device
		)
		top_ps = torch.tensor(
			[p.get('top_p', 1.0) or 1.0 for p in params],
			dtype=torch.float32, device=device
		)
		top_ks = torch.tensor(
			[p.get('top_k', 0) or 0 for p in params],
			dtype=torch.int64, device=device
		)
		return temps, top_ps, top_ks

	def _decode_batch_all_greedy(self, batch_sequences: list) -> bool:
		"""True iff every decode-batch sequence is greedy (effective temperature
		<= 0), resolving params exactly as _build_sampling_tensors. Pure host-side
		check (no device sync), so an all-greedy batch can skip sample_tokens and
		its per-token .any() syncs / H2D param builds.
		"""
		for seq in batch_sequences:
			seq_params = getattr(seq, "sampling_params", None)
			if ((seq_params or {}).get('temperature', 0.0) or 0.0) > 0:
				return False
		return True

	def _select_tokens(
		self,
		logits: torch.Tensor,
		batch_sequences: Optional[list] = None,
		residency=None,
		batch_rows: Optional[list] = None,
	) -> torch.Tensor:
		"""
		Select next tokens from logits using greedy or sampling strategy.
		Sampling parameters are per-sequence; a batch without any falls
		through to greedy argmax.

		Args:
			logits: [batch_size, vocab_size] logits from model
			batch_sequences: active decode-batch sequences, or None
			residency: optional `DecodeSamplingResidency` for the steady-state
				decode step path. When given, the per-request sampling tensors
				are read from device-resident buffers instead of being rebuilt
				and re-uploaded every step, and `sample_tokens` is handed the
				host-side branch decisions so it stops reducing values the host
				itself wrote. Every other call site passes nothing and keeps the
				rebuild path unchanged.
			batch_rows: the local decode-index list the rows came from, required
				with `residency` -- it is both the row-order identity the cache
				keys on and what the fail-loud shape/row checks name.

		Returns:
			[batch_size, 1] selected token indices
		"""
		from batchgen.sampling import sample_tokens

		if residency is not None:
			if batch_rows is None:
				raise ValueError(
					"_select_tokens: batch_rows is required with residency "
					"(it is the row-order identity the resident tensors key on)"
				)
			return self._select_tokens_resident(
				logits, batch_sequences or [], residency, batch_rows, sample_tokens
			)

		# Per-sequence sampling path: sampling params ride on the SequenceEntry
		# objects of the active decode batch.
		if (
			batch_sequences is not None
			and any(getattr(seq, "sampling_params", None) is not None for seq in batch_sequences)
		):
			active_sequences = batch_sequences
			# All-greedy fast path: if every sequence's effective temperature is
			# <= 0, argmax directly (fp32, bit-identical to sample_tokens' greedy
			# branch) instead of entering sample_tokens. This skips its two per-
			# token .any() device->host syncs (sampling.py:84,88) and the three
			# per-token H2D sampling-tensor builds — pure pipeline stalls for a
			# temp-0 batch. Host-side check (no device sync), recomputed each step
			# so no membership-invalidation hazard.
			if self._decode_batch_all_greedy(active_sequences):
				# argmax directly on the lm_head dtype: an fp32 upcast preserves
				# bf16 ordering exactly, and the .float() copy was a fresh
				# [bs, vocab] fp32 allocation on every decode step — large
				# enough to destabilize graph-enabled boots at high
				# gpu-memory-frac.
				return logits.argmax(dim=-1, keepdim=True)
			temps, top_ps, top_ks = self._build_sampling_tensors(active_sequences)
			if not getattr(self, '_logged_sampling', False) and self.rank == 0:
				logging.info(f"Using PER-SEQUENCE sampling for {logits.shape[0]} sequences")
				self._logged_sampling = True
			if temps is not None:
				return sample_tokens(logits, temperature=temps, top_p=top_ps, top_k=top_ks)

		# No sequence in the batch carries sampling params — greedy decoding.
		return torch.argmax(logits, dim=-1, keepdim=True)

	def _select_tokens_resident(
		self,
		logits: torch.Tensor,
		batch_sequences: list,
		residency,
		batch_rows: list,
		sample_tokens,
	) -> torch.Tensor:
		"""`_select_tokens` over device-resident sampling-parameter tensors.

		Reproduces the three branches of the rebuild path exactly:

		* no row carries `sampling_params` (`None`, not `{}`) -> the plain
		  `torch.argmax` at the end of `_select_tokens`;
		* every row is effectively greedy -> `logits.argmax` on the lm_head
		  dtype, with no parameter tensor built and `sample_tokens` not entered;
		* otherwise -> `sample_tokens` on the resident tensors.

		The two argmax branches are deliberately distinct calls, as before: they
		are reached under different conditions and must both stay reachable.
		"""
		plan = residency.plan(
			batch_sequences,
			logits=logits,
			membership_epoch=self.global_batch.composition_epoch,
			row_epoch=self._decode_row_epoch,
			batch_rows=batch_rows,
			verify=BATCHGEN_DECODE_ASSERT,
		)
		if not plan.has_params:
			return torch.argmax(logits, dim=-1, keepdim=True)
		if plan.all_greedy:
			# argmax directly on the lm_head dtype: an fp32 upcast preserves
			# bf16 ordering exactly, and the .float() copy was a fresh
			# [bs, vocab] fp32 allocation on every decode step.
			return logits.argmax(dim=-1, keepdim=True)
		if not getattr(self, '_logged_sampling', False) and self.rank == 0:
			logging.info(f"Using PER-SEQUENCE sampling for {logits.shape[0]} sequences")
			self._logged_sampling = True
		return sample_tokens(
			logits,
			temperature=plan.temps,
			top_p=plan.top_ps,
			top_k=plan.top_ks,
			host_decisions=plan.decisions,
			bad_row_counter=residency.bad_row_counter,
		)

	def _log_prefill_timing(self):
		"""Log prefill timing stats if available (GPT-OSS specific)."""
		try:
			from batchgen.models.openai.gpt_oss_120b.wrappers import PrefillTimingStats
			if PrefillTimingStats.enabled:
				PrefillTimingStats.log_summary()
				PrefillTimingStats.reset()  # Reset for next prefill batch
		except ImportError:
			pass  # Not GPT-OSS or module not available

	def _log_decode_timing(self):
		"""Log decode timing stats if available (GPT-OSS specific)."""
		try:
			from batchgen.models.openai.gpt_oss_120b.wrappers import DecodeTimingStats
			if DecodeTimingStats.enabled:
				DecodeTimingStats.log_summary()
				DecodeTimingStats.reset()  # Reset for next decode batch
		except ImportError:
			pass  # Not GPT-OSS or module not available

	# The run and decode watchdog handles are engine-owned state (D5); the
	# two properties bridge the historical attribute spellings, so a test
	# fixture's direct ``worker._watchdog = x`` keeps its read-write
	# semantics (getter is None until something is installed, setter
	# lazily builds the engine).

	@property
	def _watchdog(self):
		"""The engine-owned run watchdog handle."""
		engine = getattr(self, "_worker_lifecycle_engine", None)
		return None if engine is None else engine._watchdog

	@_watchdog.setter
	def _watchdog(self, watchdog):
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		engine._watchdog = watchdog

	@property
	def _decode_watchdog(self):
		"""The engine-owned per-decode-step watchdog handle."""
		engine = getattr(self, "_worker_lifecycle_engine", None)
		return None if engine is None else engine._decode_watchdog

	@_decode_watchdog.setter
	def _decode_watchdog(self, watchdog):
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		engine._decode_watchdog = watchdog

	def set_watchdog(self, watchdog) -> None:
		# The engine owns the handle; the worker only delegates.
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		return engine.set_watchdog(
			watchdog=watchdog,
		)

	def set_decode_watchdog(self, watchdog) -> None:
		# The engine owns the handle; the worker only delegates.
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		return engine.set_decode_watchdog(
			watchdog=watchdog,
		)

	# This worker's slot in the server's shared startup-phase record, installed
	# by the supervisor.  The handle is engine-owned state (D5); this property
	# bridges the historical attribute spelling.  The null default keeps every
	# phase-reporting step below working in a worker no server is watching
	# (tests, the legacy launcher) while still rejecting an undeclared phase
	# name.
	@property
	def _startup_phase_reporter(self):
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			return NULL_STARTUP_PHASE_REPORTER
		return engine._startup_phase_reporter

	@_startup_phase_reporter.setter
	def _startup_phase_reporter(self, reporter):
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		engine._startup_phase_reporter = reporter

	def set_startup_phase_reporter(self, reporter) -> None:
		# The engine owns the handle; the worker only delegates.
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		return engine.set_startup_phase_reporter(
			reporter=reporter,
		)

	def _startup_phase(self, name: str):
		# The engine owns the reporter; the worker only delegates.
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		return engine._startup_phase(
			name=name,
		)

	@property
	def _cohort_shutdown_probe(self):
		"""The engine-owned probe shared with the decode loop."""
		engine = getattr(self, "_rank_sync_engine", None)
		return None if engine is None else engine._cohort_shutdown_probe_value

	@_cohort_shutdown_probe.setter
	def _cohort_shutdown_probe(self, probe):
		engine = getattr(self, "_rank_sync_engine", None)
		if engine is None:
			engine = RankSyncEngine()
			self._rank_sync_engine = engine
		engine.set_cohort_shutdown_probe(probe=probe)

	def set_cohort_shutdown_probe(self, probe) -> None:
		self._cohort_shutdown_probe = probe

	def _cohort_shutdown_requested(self) -> bool:
		return self._rank_sync_engine._cohort_shutdown_requested()

	def _wait_decode_tokens(self, event) -> str:
		"""Wait for a decode step's sampled-token readback, pollably.

		This replaces the per-step ``event.synchronize()`` that is the measured
		wedge point.  A rank whose peer died mid-decode blocks there forever: it
		runs no Python, so the decode-step teardown boundary a few lines below
		it is unreachable, and aborting the dead communicator does not reliably
		release it.  Polling is the only way the main thread can see the
		teardown flag at all.

		Unarmed -- ``_cohort_shutdown_probe is None``, i.e. every path that
		never serves a worker pool -- this IS the legacy call and nothing else.
		There is no poll, no clock read and no behavior to regress.

		Armed, the wait has two phases.  First a bare query spin bounded by
		``_DECODE_EVENT_SPIN_BUDGET_S``: a healthy decode step's readback lands
		inside it, so the hot path stays a few cudaEventQuery calls with no
		sleep and no probe read.  Then the poll proper, which reads the probe
		BEFORE the event every iteration.  That order is deliberate: the event
		may never fire, so a teardown that is already requested must not be made
		to wait for it.  Returning ABANDONED is how a wedged rank gets to leave.

		Returns ``_DECODE_WAIT_COMPLETED`` -- identical semantics to
		``synchronize()`` returning -- or ``_DECODE_WAIT_ABANDONED``.  The caller
		must read none of the step's outputs on ABANDONED.

		No logging and no allocation happen in either loop; the only names
		touched are module constants and the two bound callables.
		"""
		probe = self._cohort_shutdown_probe
		if probe is None:
			event.synchronize()
			return _DECODE_WAIT_COMPLETED
		spin_until = time.perf_counter() + _DECODE_EVENT_SPIN_BUDGET_S
		while True:
			if event.query():
				return _DECODE_WAIT_COMPLETED
			if time.perf_counter() >= spin_until:
				break
		while True:
			if probe():
				return _DECODE_WAIT_ABANDONED
			if event.query():
				return _DECODE_WAIT_COMPLETED
			time.sleep(_DECODE_EVENT_POLL_INTERVAL_S)

	def _apply_decode_row_token(self, seq, token_id: int, row: int, local_iteration: int) -> None:
		"""Token-dependent per-row decode bookkeeping for one live row.

		The caller has already advanced ``decoded_length`` /
		``current_context_length`` for this step and appended ``token_id`` to
		the trajectory book. This is the single implementation of the
		per-step stop semantics (EOS, length limit, repetition breaker) for
		both the undeferred and the deferred decode step.
		"""
		# DIAG: Log first 3 tokens for first 10 seqs in each decode group
		if BATCHGEN_MULTI_BATCH_DIAG and self.rank == 0 and local_iteration <= 3 and row < 10:
			logging.info(
				f"[MULTI_DIAG] iter={local_iteration} seq={seq.uuid[:8]} "
				f"decoded_len={seq.decoded_length} token={token_id}"
			)
		if self._should_stop_at_eos(token_id, seq):
			seq.eos_reached = True

		if seq.decoded_length >= seq.max_decode_length:
			seq.eos_reached = True

		# Repetition detection: consecutive same-token check (BATCHGEN_REP_DETECTION=1)
		if REP_DETECTION and not seq._rep_detected and _repetition_check_enabled(seq):
			if token_id == seq._rep_last_token:
				seq._rep_count += 1
				if seq._rep_count >= 32:
					seq._rep_detected = True
					seq.eos_reached = True
					seq.log_event(SeqEvent.REPETITION, self.rank,
						f"token={token_id}, count={seq._rep_count}")
					lifespan.dump_lifespan(seq.uuid, seq.global_idx,
						seq._lifespan_log, "REPETITION")
					logging.warning(
						f"Rank {self.rank}: REPETITION {seq.uuid} gid={seq.global_idx} "
						f"token={token_id} x{seq._rep_count} at decoded_len={seq.decoded_length}"
					)
			else:
				seq._rep_last_token = token_id
				seq._rep_count = 1
			# Variable-length N-gram pattern check (every 64 tokens)
			if not seq._rep_detected and seq.decoded_length >= 6 and seq.decoded_length % 64 == 0:
				_dl = seq.decoded_length
				_tokens = self._trajectory_decoded_tokens(seq)
				if _check_repeating_pattern(_tokens, _dl):
					seq._rep_detected = True
					seq.eos_reached = True
					logging.warning(
						f"Rank {self.rank}: REPETITION (ngram) {seq.uuid} "
						f"gid={seq.global_idx} at decoded_len={_dl}"
					)

	def _require_decode_tokens_read(self, where: str) -> None:
		"""Fail loud if a host-token consumer runs ahead of the deferred readback.

		Under DECODE_DEFERRED_TOKEN_READBACK the last launched decode step's
		tokens are not in the trajectory book yet. Anything that reads host
		tokens or makes a decision from them (input-id rebuild, the page
		boundary planner) must drain that step first; reaching here with one
		pending is a loop-ordering bug, never something to paper over.
		"""
		if getattr(self, "_decode_tokens_unread", False):
			raise DeferredTokenReadbackError(
				f"Rank {getattr(self, 'rank', '?')}: {where} needs this rank's host "
				"tokens, but the last decode step's sampled-token readback is still "
				"deferred; the decode loop must drain the pending step first"
			)

	def _begin_deferred_decode_step(
		self,
		batch: List[int],
		batch_sequences: List[SequenceEntry],
		slot: int,
		bs: int,
		local_iteration: int,
	) -> PendingDecodeStep:
		"""Token-independent half of a launched step's bookkeeping.

		Decides the live rows exactly where the undeferred step does (after the
		previous step's tokens were consumed, before this step's) and advances
		them by one, so the next step's setup reads the same context lengths
		the undeferred loop would give it. The token value is not needed for
		any of this.
		"""
		row_active = [not self._is_sequence_completed(seq) for seq in batch_sequences]
		for seq, live in zip(batch_sequences, row_active):
			if not live:
				continue
			seq.advance_one_token()
		self._decode_tokens_unread = True
		return PendingDecodeStep(
			slot=slot,
			bs=bs,
			batch=list(batch),
			batch_sequences=list(batch_sequences),
			row_active=row_active,
			local_iteration=local_iteration,
		)

	def _consume_deferred_decode_tokens(
		self, step: PendingDecodeStep, token_ids: List[int]
	) -> None:
		"""Token-dependent half: trajectory append and stop decisions."""
		if len(token_ids) < len(step.batch_sequences):
			raise RuntimeError(
				f"decode sampled {len(token_ids)} tokens for "
				f"{len(step.batch_sequences)} rows"
			)
		# [COMPLETED_ROW_SKIP] with the mask decided at launch: completion
		# must not be re-evaluated here, the advance already moved the rows.
		self._append_trajectory_tokens(
			[seq for seq, live in zip(step.batch_sequences, step.row_active) if live],
			[tok for tok, live in zip(token_ids, step.row_active) if live],
		)
		for i, seq in enumerate(step.batch_sequences):
			if not step.row_active[i]:
				continue
			self._apply_decode_row_token(seq, token_ids[i], i, step.local_iteration)

	def _finish_deferred_decode_step(
		self,
		step: PendingDecodeStep,
		ring: TokenReadbackRing,
		*,
		overlapped: bool,
		marks: Optional[List[float]] = None,
	) -> str:
		"""Wait for a deferred step's tokens, drain its host-KV appends, consume.

		The same three phases, in the same order and with the same teardown
		exits, as the undeferred step's tail: pollable token wait (ABANDONED
		leaves before anything else), per-step [KV_APPEND_DRAIN], post-drain
		cohort flag test, bookkeeping.

		``overlapped``: the NEXT step is already enqueued on the stream, so the
		drain must not end in its device-wide sync -- that would wait for the
		whole next forward. Each append task's ``wait()`` already ends in its
		own copy-stream event sync (``SynchronizeWithEvent`` in the native
		task), so the step's host writes are complete and its staging tensors
		have no reader left; the device-wide sync only matters before GPU pages
		are freed, which happens at the page boundary, where this is called
		with ``overlapped=False``.

		Returns ``_DECODE_WAIT_COMPLETED``, ``_DECODE_WAIT_ABANDONED`` or
		``_DECODE_STEP_SHUTDOWN``; on the latter two the caller takes the
		ordered teardown exit and none of the step's tokens are read.
		``marks`` (optional) receives perf_counter readings after the wait,
		after the drain and after the bookkeeping.
		"""
		status = self._wait_decode_tokens(ring.event(step.slot))
		if marks is not None:
			marks.append(time.perf_counter())
		if status == _DECODE_WAIT_ABANDONED:
			ring.abandon(step.slot)
			return _DECODE_WAIT_ABANDONED
		if self._pending_kv_append_tasks:
			self._wait_pending_kv_append_tasks(
				defer_errors=True, device_sync=not overlapped
			)
		if marks is not None:
			marks.append(time.perf_counter())
		if self._cohort_shutdown_requested():
			ring.abandon(step.slot)
			return _DECODE_STEP_SHUTDOWN
		token_ids = ring.read(step.slot, step.bs)
		self._consume_deferred_decode_tokens(step, token_ids)
		self._decode_tokens_unread = False
		if marks is not None:
			marks.append(time.perf_counter())
		return _DECODE_WAIT_COMPLETED

	def _warn_sampling_bad_rows(self, residency) -> None:
		# D2: the engine never receives the worker; it reads explicit values.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._warn_sampling_bad_rows(
			residency,
		)

	def _poll_until(self, ready, deadline) -> bool:
		return self._rank_sync_engine._poll_until(
			rank=self.rank, ready=ready, deadline=deadline,
		)

	def _pending_kv_appends_done(self) -> bool:
		return self._rank_sync_engine._pending_kv_appends_done(
			pending_tasks=getattr(self, "_pending_kv_append_tasks", ()),
		)

	def _record_quiesce_device_event(self):
		return self._rank_sync_engine._record_quiesce_device_event(
			QuiesceContext(rank=self.rank, torch_device=self.torch_device),
		)

	def _self_exit_on_quiesce_deadline(self) -> None:
		outcome = self._rank_sync_engine._self_exit_on_quiesce_deadline(rank=self.rank)
		os._exit(outcome.exit_code)

	def _quiesce_decode_for_cohort_shutdown(self, pending_async_task=None) -> None:
		outcome = self._rank_sync_engine._quiesce_decode_for_cohort_shutdown(
			QuiesceContext(
				rank=self.rank, torch_device=self.torch_device,
				pending_kv_append_tasks=getattr(self, "_pending_kv_append_tasks", ()),
			),
			pending_async_task=pending_async_task,
			wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
			disable_decode_watchdog=self.disable_decode_watchdog,
		)
		if outcome.self_exit_required:
			self._self_exit_on_quiesce_deadline()

	@property
	def cohort_shutdown_observed(self) -> bool:
		"""True once the decode-step boundary check retired this rank.

		Read by the worker supervisor to name the exit path.  It is a latch, not
		a re-read of the probe: the supervisor must be able to tell a rank that
		left THROUGH the decode boundary from one that merely happened to have
		the flag set by the time it finished something else.
		"""
		return self._cohort_shutdown_observed

	def feed_watchdog(self) -> None:
		# The engine owns the handle; the worker only delegates.
		engine = getattr(self, "_worker_lifecycle_engine", None)
		if engine is None:
			from batchgen.worker.worker_lifecycle_engine import WorkerLifecycleEngine
			engine = WorkerLifecycleEngine()
			self._worker_lifecycle_engine = engine
		return engine.feed_watchdog()

	def feed_decode_watchdog(self) -> None:
		# The engine owns the handle (reached through the property bridge);
		# feeding mutates only the handle object itself.
		watchdog = self._decode_watchdog
		if watchdog is not None:
			watchdog.feed()

	def enable_decode_watchdog(self) -> None:
		# The engine owns the handle; enable/disable flip the handle's own
		# flag, so they act on the object, never on engine or worker state.
		watchdog = self._decode_watchdog
		if watchdog is not None and hasattr(watchdog, '_active'):
			watchdog._active = True
			watchdog.feed()  # Reset timer

	def disable_decode_watchdog(self) -> None:
		# Self-contained on the handle: the cohort-shutdown quiesce path runs
		# this method on a stand-in built from the worker's own source, with
		# no lifecycle engine behind it.
		watchdog = self._decode_watchdog
		if watchdog is not None and hasattr(watchdog, '_active'):
			watchdog._active = False

	@contextmanager
	def disable_watchdog(self):
		"""Context manager to temporarily disable watchdog during non-critical phases.

		Use this during tokenization, setup, and other phases where we don't want
		the watchdog to trigger. The watchdog should only monitor prefill and decode.
		"""
		if self._watchdog is not None:
			with self._watchdog.disable():
				yield
		else:
			yield

	# Thin delegations to `batchgen.worker.completion.CompletionHandler`.
	# The worker owns the canonical config (`self.eos_token_ids`,
	# `self.model_context_length`, `self.rank`);
	# `_make_completion_context` snapshots them into a frozen
	# `CompletionContext` per call.

	def _make_completion_context(self) -> CompletionContext:
		return CompletionContext(
			eos_token_ids=frozenset(self.eos_token_ids),
			model_context_length=self.model_context_length,
			rank=self.rank,
		)

	def _should_stop_at_eos(self, token_id: int, seq) -> bool:
		# A per-request ignore_eos keeps the EOS token from marking the sequence
		# done at the source, so every reader of eos_reached agrees.
		return CompletionHandler.should_stop_at_eos(
			self._make_completion_context(), token_id, getattr(seq, "ignore_eos", False)
		)

	def _is_sequence_completed(self, seq) -> bool:
		return CompletionHandler.is_sequence_completed(self._make_completion_context(), seq)

	def _get_finish_reason(self, seq) -> str:
		return CompletionHandler.get_finish_reason(self._make_completion_context(), seq)

	def _collective_gpu_kv_allocation_preflight(
		self, required_pages: int, free_pages: int
	) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._collective_gpu_kv_allocation_preflight(
			self._decode_phase_context(),
			required_pages,
			free_pages,
		)

	def _allocate_gpu_kv_two_page_buffer(
		self, 
		local_sequence_ids: List[int],
		load_from_host: bool = True,
		collective_preflight: bool = False,
	) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._allocate_gpu_kv_two_page_buffer(
			self._decode_phase_context(),
			local_sequence_ids,
			load_from_host,
			collective_preflight,
		)

	def _extend_gpu_kv_allocation(self, uuids: List[str]) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._extend_gpu_kv_allocation(
			self._decode_phase_context(),
			uuids,
		)

	def _deferred_kv_flush_context(self):
		"""The decode forward's deferred-append channel, frozen per flush."""
		from batchgen.worker.kv_capacity_engine import DeferredKVFlushContext
		return DeferredKVFlushContext(
			deferred_entries=getattr(self, '_deferred_kv_entries', []),
			deferred_entries_aux=getattr(self, '_deferred_kv_entries_aux', []),
			deferred_worker_view=getattr(self, '_deferred_kv_worker_view', None),
			deferred_batch=getattr(self, '_deferred_kv_batch', None),
			deferred_worker_view_aux=getattr(
				self, '_deferred_kv_worker_view_aux', None
			),
		)

	def _pending_kv_append_tensor_list(self) -> list:
		"""The append-tensor list, created here so both halves share ONE.

		The pre-move bodies created this list on first use INSIDE the launch
		and found it with hasattr on every later append, so it has to exist
		before the engine runs: a copy would strand the tensors the in-flight
		D2H copies read from, and the per-step drain clears the SAME object.
		An empty list reads exactly as that hasattr miss did, because the
		drain's only use of it is ``clear()``.
		"""
		if not hasattr(self, '_pending_kv_append_tensors'):
			self._pending_kv_append_tensors = []
		return self._pending_kv_append_tensors

	def _flush_deferred_kv_to_host(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPU_KV_UNCHANGED
		outcome = engine._flush_deferred_kv_to_host(
			self._deferred_kv_flush_context(),
			# A worker-owned container passed explicitly, exactly as the
			# pending KV-append channel reaches _wait_pending_kv_append_tasks.
			getattr(self, "_pending_kv_append_tasks", None),
			self._pending_kv_append_tensor_list(),
			_ensure_host_kv_append_capacity=self._ensure_host_kv_append_capacity,
		)
		# The channel reset, in the order the pre-move tail wrote it. The early
		# exit resets the two entry lists only, so the other three stay as the
		# forward left them.
		if outcome._deferred_kv_entries is not GPU_KV_UNCHANGED:
			self._deferred_kv_entries = outcome._deferred_kv_entries
		if outcome._deferred_kv_entries_aux is not GPU_KV_UNCHANGED:
			self._deferred_kv_entries_aux = outcome._deferred_kv_entries_aux
		if outcome._deferred_kv_batch is not GPU_KV_UNCHANGED:
			self._deferred_kv_batch = outcome._deferred_kv_batch
		if outcome._deferred_kv_worker_view is not GPU_KV_UNCHANGED:
			self._deferred_kv_worker_view = outcome._deferred_kv_worker_view
		if outcome._deferred_kv_worker_view_aux is not GPU_KV_UNCHANGED:
			self._deferred_kv_worker_view_aux = (
				outcome._deferred_kv_worker_view_aux
			)

	def _ensure_host_kv_append_capacity(
		self,
		sequence_ids: List[int],
		sequence_lengths: List[int],
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._ensure_host_kv_append_capacity(
			self._decode_phase_context(),
			sequence_ids,
			sequence_lengths,
		)

	def _aux_layers_with_slots(self):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import (
			GPU_KV_UNCHANGED,
			AuxLayerSlotsContext,
		)
		result, outcome = engine._aux_layers_with_slots(
			AuxLayerSlotsContext(
				aux_coordinator=getattr(
					self, "gpu_paged_kv_cache_manager", None
				),
				_aux_layers_with_slots_cache=getattr(
					self, "_aux_layers_with_slots_cache", False
				),
			),
		)
		# Only the resolving call caches; a hit and an uninitialized aux pool
		# both leave the memo exactly as it was (for the pool, still absent).
		if outcome._aux_layers_with_slots_cache is not GPU_KV_UNCHANGED:
			self._aux_layers_with_slots_cache = (
				outcome._aux_layers_with_slots_cache
			)
		return result

	def _append_decode_kv_to_host_aux_async(
		self,
		layer_idx: int,
		batch: List[int],
		k_tensor: torch.Tensor,
		v_tensor: torch.Tensor = None,
		scale_tensor: torch.Tensor = None,
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._append_decode_kv_to_host_aux_async(
			self._decode_phase_context(),
			# The same two worker-owned containers as the deferred flush; this
			# body drains them itself at its cap, so they come in by reference.
			getattr(self, "_pending_kv_append_tasks", None),
			self._pending_kv_append_tensor_list(),
			layer_idx,
			batch,
			k_tensor,
			v_tensor,
			scale_tensor,
			_aux_layers_with_slots=self._aux_layers_with_slots,
			_wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
		)

	def _initialize_core_components(self, num_queries: int) -> None:
		"""
		One-time initialization of heavy components.
		Called only on the first Init() call.
		"""
		logging.info(f"Rank {self.rank}: Performing one-time core initialization")
		
		config_torch_module_initializer()
		
		self.model_config = load_config(self.huggingface_ckpt_name)
		
		# Extract model's maximum context length from config
		# This is used for completion criteria: prompt_length + decoded_length < context_length
		model_max = getattr(self.model_config, 'max_position_embeddings', 131072)
		self.model_context_length = resolve_max_model_len(
			getattr(self.args, "max_model_len", None), model_max
		)
		if self.rank == 0:
			logging.info("Deployment max_model_len requested: %s", self.model_context_length)

		# Load tokenizer using BatchGen's tokenizer abstraction
		# This removes the dependency on transformers.AutoTokenizer
		# Pass model identifier for pattern matching; tokenizer loads from package dir
		self.tokenizer = load_tokenizer(self.huggingface_ckpt_name)

		# Set EOS token IDs from tokenizer (support multiple stop tokens)
		self.eos_token_id = self.tokenizer.eos_token_id
		self.eos_token_ids = getattr(self.tokenizer, 'eos_token_ids', {self.eos_token_id})
		self.pad_token_id = getattr(self.tokenizer, 'pad_token_id', 0)
		logging.info(f"Rank {self.rank}: EOS token IDs set to {self.eos_token_ids}, pad_token_id={self.pad_token_id}")

		logging.info(f"Rank {self.rank}: Start initializing engine config.")
		# Note: EngineConfig is created by the model-specific initializer which uses a Planner
		# to compute all config values. The initializer is the single source of truth.
		# No need to create a separate scheduler here - it would be thrown away anyway.

		self.device = self.args.device
		self.torch_device = torch.device(f"cuda:{self.args.device}")
		self.host_kv_cache_size = self.args.host_kv_cache_size
		self.global_host_kv_cache_size_gb = self.args.global_host_kv_cache_size_gb

		reset_query_book(self)
		self.model_batch_book = {}
		self.token_k_cache_byte_size = 2048
		self.num_k_storage_tokens = math.floor(50 * (1024**3) / 32 / 2048)

		input_arguments = {
			"huggingface_ckpt_name": self.huggingface_ckpt_name,
			"hf_cache_dir": self.hf_cache_dir,
			"cache_dir": self.cache_dir,
			"converted_ckpt_dir": self.converted_ckpt_dir,
			"max_prompt_length": self.max_input_length,
			"max_decoding_length": self.max_decoding_length,
			"device": self.device,
			"skeleton_state_dict": self.skeleton_state_dict,
			"shm_name": self.shm_name,
			"tensor_meta_shm_name": self.tensor_meta_shm_name,
			"engine_config_json_dir": None,
			"host_kv_cache_size": self.host_kv_cache_size,
			"global_host_kv_cache_size_gb": self.global_host_kv_cache_size_gb,
			"kv_dtype": self.kv_dtype,
			"dist_init_addr": self.dist_init_addr,
			"local_rank": self.local_rank,
			"rank": self.global_rank,
			"global_rank": self.global_rank,
			"world_size": self.world_size,
			"gpu_arch": self.gpu_arch,
			# EP with offloading settings
			"enable_ep_with_offloading": self.args.enable_ep_with_offloading,
			"ep_offloading_ratio": self.args.ep_offloading_ratio,
			"pre_dequantize_weights": self.args.pre_dequantize_weights,
			"distributed_weight_config": self.args.distributed_weight_config,
			"enable_deepep": getattr(self.args, "enable_deepep", False),
			"prefill_moe_mode": getattr(self.args, "prefill_moe_mode", None),
			"prefill_attention_tp": self.args.prefill_attention_tp,
			"prefill_moe_ep": self.args.prefill_moe_ep,
			"decode_attention_tp": self.args.decode_attention_tp,
			"decode_moe_ep": self.args.decode_moe_ep,
			"debug_num_layers": getattr(self.args, "debug_num_layers", None),
		}
		logging.info(f"kv_dtype: {input_arguments['kv_dtype']}")
			
		self.input_arguments = InputArguments(**input_arguments)
		self.initializer = get_initializer(self.huggingface_ckpt_name)
		self.initializer = self.initializer(self.input_arguments)
		self.core_engine, self.engine_config, self.model_config, self.loaded_model_config = (
			self.initializer.Init(self.weights_storage)
		)
		# --debug-num-layers must have been resolved by the initializer's
		# config parse (apply_layer_truncation); a model that ignored it would
		# silently serve all layers. Refuse by name instead.
		require_layer_truncation_applied(
			self.huggingface_ckpt_name,
			self.loaded_model_config,
			getattr(self.args, "debug_num_layers", None),
		)
		self.engine_config.Basic_Config.max_model_len = self.model_context_length
		self._weight_passes = _WeightPasses(self.core_engine, self.rank)
		# Pull the cuda-graph adapter from the initializer (None if the model
		# does not implement one). GraphRuntime owns the handle, the one
		# startup type backstop against the ModelCudaGraphAdapter ABC, and the
		# import of that ABC.
		self._graph.adopt_adapter(
			self.initializer, model_name=getattr(self, 'model_name', None)
		)

		if isinstance(self.host_paged_kv_worker_view, DualHostKVCoordinator):
			self.core_engine.host_paged_kv_worker_view = self.host_paged_kv_worker_view.primary
			self.host_paged_kv_worker_view_aux = self.host_paged_kv_worker_view.auxiliary
		else:
			self.core_engine.host_paged_kv_worker_view = self.host_paged_kv_worker_view
		self.engine_config.Basic_Config.num_queries = num_queries

		# Set CUDA graph config from command-line args. --enable-cuda-graph on a
		# model with no flag-driven graph path raises (validate_server_args
		# rejects it first, before any worker starts).
		require_cuda_graph_flag_supported(
			getattr(self, "model_name", None),
			enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False),
		)
		if self.args.disable_cuda_graphs:
			self.engine_config.Basic_Config.enable_cuda_graphs = False
		elif (
			"glm" in (getattr(self, "model_name", "") or "").lower()
			and glm5_any_cuda_graph_requested(
				getattr(self, "model_name", None),
				enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False),
			)
		):
			self.engine_config.Basic_Config.enable_cuda_graphs = True
		elif cli_enables_whole_model_graph(
			getattr(self, "model_name", None),
			enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False),
		):
			# K2.5 (cuda-graph adapter) and GPT-OSS-120B whole-model decode
			# graphs. The config flag defaults off; --enable-cuda-graph flips it
			# on so _warmup_cuda_graphs() reaches _setup_cuda_graphs().
			self.engine_config.Basic_Config.enable_cuda_graphs = True

		# Set EP offloading config from command-line args
		self.engine_config.EP_Config.enable_offloading = self.args.enable_ep_with_offloading
		self.engine_config.EP_Config.offloading_ratio = self.args.ep_offloading_ratio

		# Set pre-dequantize flag on model config (affects MoE routed expert weights only)
		if hasattr(self.model_config, 'pre_dequantize_weights'):
			self.model_config.pre_dequantize_weights = self.args.pre_dequantize_weights
		if self.engine_config.EP_Config.enable_offloading:
			logging.info(
				f"Rank {self.rank}: EP with offloading enabled, "
				f"offloading_ratio={self.engine_config.EP_Config.offloading_ratio}"
			)

		manager_class = get_parallel_strategy_manager(self.huggingface_ckpt_name)
		self._check_planned_server_layout(manager_class)
		self.parallel_manager = manager_class(
			self.loaded_model_config,
			self.engine_config,
			self.model_config,
			self.core_engine,
			self.skeleton_state_dict,
			self.local_rank,
			self.global_rank,
			self.world_size
		)
		self._resolve_server_layout()
		self._verify_manager_phase_contract()

		# The token pool is fixed for the lifetime of the worker. Its byte budget
		# is explicit, while the number of admitted trajectories is derived from
		# the model context and the canonical 64-token page size.
		self._initialize_trajectory_book()

		# NOTE: GPU KV cache size is calculated in generate() via _init_gpu_kv_with_actual_size()
		# after _load_decode_model() loads model weights to GPU. At this point (init),
		# only the model skeleton exists and weights haven't been loaded yet.

		logging.info(f"Rank {self.rank}: One-time core initialization completed")

	def _initialize_trajectory_book(self) -> None:
		"""Create or attach the node-shared fixed input-id trajectory pool."""
		if self._traj.trajectory_book is not None:
			return
		if self.model_context_length is None:
			raise RuntimeError("model context must be known before creating QueryBook")
		page_tokens = SequenceEntry.PAGE_SIZE
		capacity_bytes = int(self._input_ids_pool_size_gb * (1024 ** 3))
		page_bytes = page_tokens * QueryBook.TOKEN_BYTES
		page_count = capacity_bytes // page_bytes
		if page_count <= 0:
			raise ValueError(
				f"input_ids pool budget {capacity_bytes} bytes cannot hold one "
				f"{page_tokens}-token page"
			)
		storage, memfd = allocate_node_shared_tensor(
			label=f"{self._query_book_shm_prefix}trajectory_n{node_of_rank(self.rank, self.local_world_size)}",
			rows=page_count,
			width=page_tokens,
			dtype=torch.int32,
			is_creator=self.local_rank == 0,
			exchange=self._exchange_node_memfd_identity,
			barrier=dist.barrier,
		)
		self._traj.trajectory_memfd = memfd
		self._traj.trajectory_book = QueryBook(
			capacity_bytes=page_count * page_bytes,
			page_tokens=page_tokens,
			storage=storage,
		)
		logging.info(
			"Rank %s: unified trajectory pool ready: budget=%.3f GiB "
			"pages=%s page_tokens=%s max_context=%s sequence_capacity=%s",
			self.rank,
			self._traj.trajectory_book.memory_bytes / (1024 ** 3),
			self._traj.trajectory_book.page_count,
			page_tokens,
			self.model_context_length,
			self._traj.trajectory_book.reservation_total_capacity(self.model_context_length),
		)

	def _publish_trajectory_pool_capacity(self) -> None:
		"""Publish derived scheduling capacity once rank zero has a response queue."""
		if self.rank != 0 or self._response_queue is None or self._traj.trajectory_book is None:
			return
		signature = (
			self._traj.trajectory_book.reservation_total_capacity(self.model_context_length),
			self._traj.trajectory_book.reservation_free_count(self.model_context_length),
			self._traj.trajectory_book.free_page_count,
			self._traj.trajectory_book.active_count,
			self._traj.trajectory_book.largest_free_extent_pages,
		)
		if self._traj.trajectory_pool_capacity_signature == signature:
			return
		self._traj.trajectory_pool_capacity_signature = signature
		self._response_queue.put({
			"type": "trajectory_pool_capacity",
			# Reject pre-protocol snapshots: the legacy ``capacity`` field
			# represented free reservations and cannot size the fixed scheduler.
			"capacity_semantics_version": 1,
			# ``total_capacity`` is immutable for the worker lifetime and sizes
			# SchedulingPool.  ``capacity`` remains a compatibility spelling for
			# clients that only display the total.
			"total_capacity": signature[0],
			"capacity": signature[0],
			"free_reservations": signature[1],
			"free_pages": signature[2],
			"active_count": signature[3],
			"largest_free_extent_pages": signature[4],
			"page_tokens": self._traj.trajectory_book.page_tokens,
			"model_context_length": self.model_context_length,
			"max_model_len": self.model_context_length,
			"capacity_bytes": self._traj.trajectory_book.memory_bytes,
		})

	def _update_batch_config(self, num_queries: int) -> None:
		"""
		Update configuration for a new batch without reinitializing heavy components.
		Called on subsequent Init() calls after the first.
		"""
		# D5: pure worker-side binding (no separable build), so the body lives
		# on the composition root.
		logging.info(f"Rank {self.rank}: Updating batch config for new batch")

		# Update engine config with new batch parameters
		self.engine_config.Basic_Config.max_decoding_length = self.max_decoding_length
		self.engine_config.Basic_Config.set_max_prompt_length(self.max_input_length)
		self.engine_config.Basic_Config.num_queries = num_queries

		# Update input_arguments for any components that might reference them
		if hasattr(self, 'input_arguments'):
			self.input_arguments.max_prompt_length = self.max_input_length
			self.input_arguments.padding_length = self.max_input_length
			self.input_arguments.max_decoding_length = self.max_decoding_length
			self.input_arguments.num_queries = num_queries

		# Reset per-batch state
		reset_query_book(self)
		self.model_batch_book = {}

		logging.info(f"Rank {self.rank}: Batch config updated (max_input={self.max_input_length}, max_decode={self.max_decoding_length}, num_queries={num_queries})")

	def _update_config_after_tokenization(self) -> None:
		"""
		Update engine config after tokenization determines the actual max_input_length.
		This is called after _bind_admitted_prompts() has raised
		self.max_input_length to the longest admitted prompt.
		"""
		if self.engine_config is None:
			return
			
		old_max_prompt_length = self.engine_config.Basic_Config.get_max_prompt_length()
		if old_max_prompt_length != self.max_input_length:
			logging.info(
				f"Rank {self.rank}: Updating max_prompt_length from {old_max_prompt_length} to {self.max_input_length} "
				f"(based on actual longest prompt)"
			)
			self.engine_config.Basic_Config.set_max_prompt_length(self.max_input_length)
			
			if hasattr(self, 'input_arguments') and self.input_arguments is not None:
				self.input_arguments.max_prompt_length = self.max_input_length
				self.input_arguments.padding_length = self.max_input_length

	# ============ KV Cache Helper Methods ============

	def _shared_page_identity_sources(self, manager):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._shared_page_identity_sources(
			self._decode_phase_context(),
			manager,
		)

	def _host_identity_page_keys(
		self,
		manager,
		global_sequence_ids: Sequence[int],
		sequence_tokens: Sequence[int],
	):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._host_identity_page_keys(
			self._decode_phase_context(),
			manager,
			global_sequence_ids,
			sequence_tokens,
		)

	def _pool_host_identity_page_keys(
		self,
		pool_name: str,
		pool_manager,
		worker_view,
		global_sequence_ids: Sequence[int],
		sequence_tokens: Sequence[int],
	) -> List[List[int]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._pool_host_identity_page_keys(
			self._decode_phase_context(),
			pool_name,
			pool_manager,
			worker_view,
			global_sequence_ids,
			sequence_tokens,
		)

	def _assert_private_writable_page_keys(
		self,
		pool_name: str,
		pool_manager,
		global_sequence_ids: Sequence[int],
		page_keys: Sequence[Sequence[int]],
		page_size: int,
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._assert_private_writable_page_keys(
			self._decode_phase_context(),
			pool_name,
			pool_manager,
			global_sequence_ids,
			page_keys,
			page_size,
		)

	def _allocate_gpu_pages_with_host_identity(
		self,
		manager,
		global_sequence_ids: Sequence[int],
		sequence_tokens: Sequence[int],
	):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._allocate_gpu_pages_with_host_identity(
			self._decode_phase_context(),
			manager,
			global_sequence_ids,
			sequence_tokens,
		)

	def _bind_gpu_paged_kv_manager(self, manager) -> None:
		if self._held_decode_phase_context is not None:
			# The one post-setup reassignment of a decode-context field. A
			# decode phase holds the context built at its entry, so a rebind
			# while one is held would strand that phase on the old pool.
			raise RuntimeError(
				f"Rank {self.rank}: GPU KV manager rebind while a decode-phase "
				"context is held; the pool is created before decode-phase "
				"entry, never inside a decode phase"
			)
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVBindContext
		ctx = GPUKVBindContext(self.core_engine)
		outcome = engine._bind_gpu_paged_kv_manager(
			ctx,
			manager,
		)
		self.gpu_paged_kv_cache_manager = outcome.gpu_paged_kv_cache_manager
		self._gpu_kv_pool_created = outcome._gpu_kv_pool_created

	def _get_cuda_graph_gpu_manager(self):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVHandleContext
		ctx = GPUKVHandleContext(self.gpu_paged_kv_cache_manager, self.core_engine)
		return engine._get_cuda_graph_gpu_manager(
			ctx,
		)

	# Page-table capacity helpers — thin delegations to `KVCacheManager`.
	# `_make_page_table_capacity_request` normalizes the worker's optional
	# `engine_config` / `model_config` / `args` attributes into the typed
	# `PageTableCapacityRequest` frozen snapshot.

	def _deployment_context_bound_tokens(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import DeploymentContext
		ctx = DeploymentContext(getattr(self, "model_context_length", 0))
		return engine._deployment_context_bound_tokens(
			ctx,
		)

	def _make_page_table_capacity_request(self) -> PageTableCapacityRequest:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import PageTableContext
		ctx = PageTableContext(
			engine_config=getattr(self, "engine_config", None),
			model_config=getattr(self, "model_config", None),
			args=getattr(self, "args", None),
		)
		return engine._make_page_table_capacity_request(
			ctx,
			_deployment_context_bound_tokens=self._deployment_context_bound_tokens,
			_decode_graph_top_bucket=self._decode_graph_top_bucket,
		)

	def _with_cuda_graph_page_table_capacity(self, config):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		ctx = self._make_page_table_capacity_request()
		return engine._with_cuda_graph_page_table_capacity(
			ctx,
			config,
		)

	def _prepare_dual_kv_load_pointers(
		self,
		gpu_manager: DualKVCacheCoordinator,
		new_global_ids: List[int],
		existing_global_ids: Optional[List[int]] = None,
	) -> _DualKVLoadPointers:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._prepare_dual_kv_load_pointers(
			self._decode_phase_context(),
			gpu_manager,
			new_global_ids,
			existing_global_ids,
		)

	def _launch_dual_host_kv_load(self, pointers: _DualKVLoadPointers) -> DualAsyncKVTask:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._launch_dual_host_kv_load(
			self._decode_phase_context(),
			pointers,
		)

	def _load_host_kv_to_gpu(
		self,
		manager: GPUPagedKVCacheManager,
		global_sequence_ids: List[int],
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._load_host_kv_to_gpu(
			self._decode_phase_context(),
			manager,
			global_sequence_ids,
		)

		# Option 1 (unified resident TP): NO prefill->decode KDA reshard. Under
		# G>1 the sequence's serve-group ran prefill in TP-G lockstep, so each of
		# its G ranks already holds its own head-shard of the KDA recurrent/conv
		# state in the GPU state pool (slot keyed by global seq id, persists
		# prefill->decode). This host->GPU load handles only the MLA paged KV,
		# which is REPLICATED across the group — nothing to reshard.

	def _release_gpu_kv_pages(self, local_sequence_ids: List[int]) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_gpu_kv_pages(
			self._decode_phase_context(),
			local_sequence_ids,
		)

	def _recurrent_state_owner(self):
		"""Owner of the model's per-sequence recurrent state, or None.

		Read from the PSM like the other optional model declarations, so the
		worker names no model: a model that keeps no such state declares
		nothing, and before the PSM is built no state pool can exist yet.
		"""
		declares = getattr(
			getattr(self, "parallel_manager", None), "recurrent_state_owner", None
		)
		return None if declares is None else declares()

	def _release_kda_state_slots(self, global_sequence_ids: List[int]) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_kda_state_slots(
			self._decode_phase_context(),
			global_sequence_ids,
		)

	def _destroy_gpu_paged_kv_cache(
		self, *, empty_cuda_cache: bool = False, keep_buffers: bool = False
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVDestroyContext
		# A narrow value context, not the decode phase one: the destroy runs
		# in the phase-transition lifecycle, around the bind that reassigns
		# the pool handle, so the handle has to be read HERE. ``global_batch``
		# keeps its pre-move read's tolerance for a lifetime with no batch yet,
		# which the no-pool early return below reaches before any other read.
		return engine._destroy_gpu_paged_kv_cache(
			GPUKVDestroyContext(
				rank=self.rank,
				gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
				pool=getattr(self, "global_batch", None),
				gpu_resident=self._sequences_with_gpu_kv,
			),
			empty_cuda_cache=empty_cuda_cache,
			keep_buffers=keep_buffers,
		)

	# Phase 5.1b of worker decouple (issue #175): the 3 read-only KV stat
	# helpers below route through `KVCacheManager` when
	# BATCHGEN_WORKER_KV_STATS_NATIVE=1; COMPARE=1 runs both paths and
	# asserts equal results. Phase 5.1c deletes the legacy bodies after
	# parity validation.

	def _make_kv_cache_manager(self) -> KVCacheManager:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._make_kv_cache_manager(
			self._decode_phase_context(),
		)

	def _make_kv_utilization_request(self) -> KVUtilizationRequest:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._make_kv_utilization_request(
			self._decode_phase_context(),
		)

	def _get_host_kv_free_pages(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._get_host_kv_free_pages(
			self._decode_phase_context(),
		)

	def _legacy_get_host_kv_free_pages(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._legacy_get_host_kv_free_pages(
			self._decode_phase_context(),
		)

	def _get_or_create_gloo_group(self):
		return self._rank_sync_engine._get_or_create_gloo_group(
			rank=self.rank, world_size=self.world_size,
		)

	def _get_host_kv_utilization(self) -> Dict[str, int]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._get_host_kv_utilization(
			self._decode_phase_context(),
		)

	def _legacy_get_host_kv_utilization(self) -> Dict[str, int]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._legacy_get_host_kv_utilization(
			self._decode_phase_context(),
		)

	def _log_host_kv_health(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import HostKVHealthContext
		ctx = HostKVHealthContext(
			host_view=getattr(self, "host_paged_kv_worker_view", None),
			node_id=self.rank_ctx.node_id,
		)
		return engine._log_host_kv_health(
			ctx,
		)

	def _gather_host_kv_stats_by_node(self, worker_view: Optional[object]) -> List[Dict[str, int]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._gather_host_kv_stats_by_node(
			self._decode_phase_context(),
			worker_view,
		)

	def _host_kv_watermark_context(self):
		"""The watermark pair's frozen values; its launch flags are not facts."""
		from batchgen.worker.kv_capacity_engine import HostKVWatermarkContext
		return HostKVWatermarkContext(
			rank=self.rank,
			local_rank=self.local_rank,
			world_size=self.world_size,
			enable_decode_preemption=self.enable_decode_preemption,
			enable_host_kv_eviction=self.enable_host_kv_eviction,
			host_kv_watermark=self.host_kv_watermark,
			pool=self.global_batch,
			_watermark_check_counter=getattr(
				self, "_watermark_check_counter", None
			),
		)

	def _make_watermark_trigger_request(
		self, node_stats: List[dict]
	) -> WatermarkTriggerRequest:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._make_watermark_trigger_request(
			self._host_kv_watermark_context(),
			node_stats,
		)

	def _credit_reclaimable_prefix_pages(
		self, stats: Dict[str, int]
	) -> Dict[str, int]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._credit_reclaimable_prefix_pages(
			self._decode_phase_context(),
			stats,
		)

	def _check_host_kv_watermark_trigger(self) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPU_KV_UNCHANGED
		should_trigger, outcome = engine._check_host_kv_watermark_trigger(
			self._host_kv_watermark_context(),
			_get_host_kv_utilization=self._get_host_kv_utilization,
			_credit_reclaimable_prefix_pages=self._credit_reclaimable_prefix_pages,
		)
		# Each branch of the check writes one of these; the other stays as it
		# was, which for the counter is "still absent".
		if outcome._host_kv_page_stats is not GPU_KV_UNCHANGED:
			self._host_kv_page_stats = outcome._host_kv_page_stats
		if outcome._watermark_check_counter is not GPU_KV_UNCHANGED:
			self._watermark_check_counter = outcome._watermark_check_counter
		return should_trigger

	def _make_migration_plan_request(self, node_stats: dict) -> MigrationPlanRequest:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._make_migration_plan_request(
			self._decode_phase_context(),
			node_stats,
		)

	def _plan_kv_migration(self) -> List[MigrationOp]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPU_KV_UNCHANGED
		migrations, outcome = engine._plan_kv_migration(
			self._decode_phase_context(),
			getattr(self, '_logged_migration_skip_tp', False),
			_decode_attn_tp_size=self._decode_attn_tp_size,
			_get_host_kv_utilization=self._get_host_kv_utilization,
		)
		if outcome._logged_migration_skip_tp is not GPU_KV_UNCHANGED:
			self._logged_migration_skip_tp = outcome._logged_migration_skip_tp
		return migrations

	def _execute_kv_migrations_parallel(self, migrations: List[MigrationOp]) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._execute_kv_migrations_parallel(
			self._decode_phase_context(),
			migrations,
			_get_or_create_gloo_group=self._get_or_create_gloo_group,
			_execute_single_kv_migration=self._execute_single_kv_migration,
		)

	def _group_migrations_for_parallel_execution(self, migrations: List[MigrationOp]) -> List[List[MigrationOp]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._group_migrations_for_parallel_execution(
			self._decode_phase_context(),
			migrations,
		)

	def _execute_single_kv_migration(self, uuid: str, from_rank: int, to_rank: int) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		outcome = engine._execute_single_kv_migration(
			self._decode_phase_context(),
			uuid,
			from_rank,
			to_rank,
			_trajectory_tokens=self._trajectory_tokens,
			_trajectory_slot=self._trajectory_slot,
			_get_or_create_gloo_group=self._get_or_create_gloo_group,
		)
		# Only the destination rank stages a received trajectory; both stores
		# are created on first use and ADDED to, so the round's entry goes in
		# without replacing what an earlier round of the same wave left.
		if outcome is not None:
			if not hasattr(self, '_pending_migrated_query_book'):
				self._pending_migrated_query_book = {}
			if not hasattr(self, '_migrated_sequences'):
				self._migrated_sequences = set()
			self._migrated_sequences.add(outcome._migrated_sequences)
			self._pending_migrated_query_book[outcome._migrated_sequences] = (
				outcome._pending_migrated_query_book
			)
		# No barrier here - will be done in _rebalance_host_kv after all migrations

	def _rebalance_host_kv(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		# The migration receive stages its payload into this map DURING the
		# rebalance, so the container has to exist before the engine runs: the
		# pre-move code created it on first use inside the receive and found it
		# with hasattr afterwards. Creating it here gives both halves ONE live
		# object, and an empty map reads exactly as that hasattr miss did.
		if not hasattr(self, '_pending_migrated_query_book'):
			self._pending_migrated_query_book = {}
		return engine._rebalance_host_kv(
			self._decode_phase_context(),
			self.enable_decode_preemption,
			self.query_book,
			# A worker-owned container passed explicitly, exactly as the
			# pending KV-append channel reaches _wait_pending_kv_append_tasks.
			self._pending_migrated_query_book,
			_plan_kv_migration=self._plan_kv_migration,
			_execute_kv_migrations_parallel=self._execute_kv_migrations_parallel,
			_sync_sequence_metadata=self._sync_sequence_metadata,
			_bump_decode_row_epoch=self._bump_decode_row_epoch,
			_get_host_kv_utilization=self._get_host_kv_utilization,
		)

	# ============ UUID/Index Conversion Helpers ============
	#
	# Thin delegations to `batchgen.worker.indexing.IndexManager`. The worker
	# owns the canonical maps (`self._local_to_uuid_map`, `self._uuid_to_local_map`,
	# `self.global_batch`); `_make_index_lookup_req` snapshots them into a
	# frozen `IndexLookupRequest` per call.

	def _make_index_lookup_req(self) -> IndexLookupRequest:
		return IndexLookupRequest(
			rank=self.rank,
			local_to_uuid=self._local_to_uuid_map,
			uuid_to_local=self._uuid_to_local_map,
			global_batch=self.global_batch,
		)

	def _local_to_uuid(self, local_idx: int) -> str:
		return IndexManager.local_to_uuid(self._make_index_lookup_req(), local_idx)

	def _uuid_to_local(self, uuid: str) -> int:
		return IndexManager.uuid_to_local(self._make_index_lookup_req(), uuid)

	def _local_indices_to_global_seq_ids(self, local_indices: List[int]) -> List[int]:
		return IndexManager.local_indices_to_global_seq_ids(self._make_index_lookup_req(), local_indices)

	def _get_my_sequences_by_status(self, status: SequenceStatus) -> List[str]:
		return IndexManager.get_my_sequences_by_status(self._make_index_lookup_req(), status)

	def _get_local_indices_for_uuids(self, uuids: List[str]) -> List[int]:
		return IndexManager.get_local_indices_for_uuids(self._make_index_lookup_req(), uuids)

	def _update_batch_status(
		self, uuids: List[str], new_status: SequenceStatus, edge: StatusEdge
	):
		"""Update status for sequences, skipping if already in target status.

		Missing sequences and rejected transitions are logged and skipped;
		``SequenceBatch.plan_transitions`` drops the redundant and completed
		ones.
		"""
		return update_batch_status(self.global_batch, self.rank, uuids, new_status, edge)

	def _sync_sequence_metadata(self, decode_uuids: List[str]) -> None:
		"""
		Synchronize sequence metadata (decoded_length, current_context_length, 
		gpu_pages_allocated) across all ranks.
		
		Each rank reports its local sequences' state, and all ranks update their 
		local SequenceEntry objects with the gathered info.
		
		CRITICAL: Must be called at page boundaries to maintain consistent view.
		"""
		if not decode_uuids:
			return
		
		# Step 1: Each rank reports state for sequences it owns
		# CRITICAL FIX: Also compute and send prompt_length so receivers can validate ctx_len
		local_state = {}
		for uuid in decode_uuids:
			if uuid in self._uuid_to_local_map:
				seq = self.global_batch.get_sequence(uuid)
				# CRITICAL: Ensure current_context_length is consistent before sending
				# The invariant is: current_context_length = prompt_length + decoded_length
				expected_ctx = seq.original_prompt_length + seq.decoded_length
				if seq.current_context_length != expected_ctx:
					logging.warning(
						f"Rank {self.rank}: Correcting ctx_len for {uuid[:8]} before sync: "
						f"{seq.current_context_length} → {expected_ctx}"
					)
					seq.log_event(SeqEvent.CTX_REPAIR, self.rank,
						f"old={seq.current_context_length}, new={expected_ctx}")
					seq.repair_context_identity()
				seq.validate_metadata(f"rank {self.rank} _sync_sequence_metadata/send")

				local_state[uuid] = {
					'decoded_length': seq.decoded_length,
					'current_context_length': seq.current_context_length,
					'gpu_pages_allocated': seq.gpu_pages_allocated,
					'eos_reached': seq.eos_reached,
					'rep_detected': getattr(seq, '_rep_detected', False),
					'prompt_length': seq.prompt_length,  # Include for validation
					'reentry_decoded_baseline': seq.reentry_decoded_baseline,
					'max_decode_length': seq.max_decode_length,
					'original_max_decode_length': seq.original_max_decode_length,
					'host_pages_allocated': seq.host_pages_allocated,
					'host_owned_pages': seq.host_owned_pages,
					# KDA state record pages in the combined host budget
					# (表 B); a Host chain counter like host_owned_pages,
					# with the same single writer (the host-KV owner).
					'kda_record_pages': seq.kda_record_pages,
					'host_token_capacity': seq.host_token_capacity,
					# G>1: names the serve group, whose leader's Host counters
					# are the canonical ones (host_kv_owner_reports).
					'decode_dp_group': seq.decode_dp_group,
					# QueryBook metadata is process-local even though its token
					# pages are node-shared.  Publish the owner's lengths so
					# non-owning ranks can repair their mirror before re-entry.
					'trajectory_token_length': (
						self._traj.trajectory_book.metadata(self._trajectory_slot(seq)).token_length
						if self._traj.trajectory_book is not None
						and self._traj.trajectory_book.has_sequence(uuid)
						else None
					),
					'trajectory_decoded_length': (
						self._traj.trajectory_book.metadata(self._trajectory_slot(seq)).decoded_length
						if self._traj.trajectory_book is not None
						and self._traj.trajectory_book.has_sequence(uuid)
						else None
					),
					# total_decoded_before_eviction: needed so non-owning ranks
					# sort eviction candidates consistently in _prepare_prefill_batch.
					'total_decoded_before_eviction': seq.total_decoded_before_eviction,
				}
		
		# Step 2: All-gather state from all ranks
		all_states = [None] * self.world_size
		dist.all_gather_object(all_states, local_state)
		
		# Host chain counters have ONE writer per sequence, its host-KV owner.
		# At G>1 every rank of the serve group holds and reports the row, but
		# only the leader deducts attached and retained prefix pages from
		# host_owned_pages, so every other rank -- followers included -- takes
		# the counters from the leader's report, never from whichever group
		# rank merged last. At G==1 the single reporter is the owner.
		host_kv_reports = host_kv_owner_reports(
			all_states, group_size=self._decode_attn_tp_size()
		)

		# Step 3: Merge and update local SequenceEntry objects
		for rank_state in all_states:
			if rank_state:
				for uuid, state in rank_state.items():
					if uuid not in self._uuid_to_local_map:
						# This sequence belongs to another rank - update our local copy
						seq = self.global_batch.get_sequence(uuid)
						if seq is not None:
							seq.mirror_decode_state(
								state['decoded_length'],
								state['current_context_length'],
								state['gpu_pages_allocated'],
							)
							seq.eos_reached = state['eos_reached']
							if state.get('rep_detected', False):
								seq._rep_detected = True
							# Sync prompt_length too. For EVICTED sequences the
							# owner rewrites prompt_length at eviction time to
							# the reconstructed re-entry length; non-owners must
							# pick that up or prefill selection under-counts.
							if 'prompt_length' in state:
								seq.mirror_prompt_length(state['prompt_length'])
							if 'reentry_decoded_baseline' in state:
								seq.reentry_decoded_baseline = state['reentry_decoded_baseline']
							if 'max_decode_length' in state:
								seq.max_decode_length = state['max_decode_length']
							if 'original_max_decode_length' in state:
								seq.original_max_decode_length = state['original_max_decode_length']
							# Sync host KV fields for consistent migration planning
							host_state = host_kv_reports[uuid]
							seq.mirror_host_counters(
								host_state['host_pages_allocated'],
								host_state['host_owned_pages'],
								host_state['host_token_capacity'],
							)
							seq.kda_record_pages = host_state['kda_record_pages']
							# Eviction-related fields
							if 'total_decoded_before_eviction' in state:
								seq.total_decoded_before_eviction = state['total_decoded_before_eviction']
							
							# VALIDATION: Ensure received ctx_len is consistent
							expected_ctx = seq.original_prompt_length + seq.decoded_length
							if seq.current_context_length != expected_ctx:
								logging.error(
									f"Rank {self.rank}: [SYNC-VALIDATE] Received inconsistent ctx_len for {uuid[:8]}: "
									f"received={seq.current_context_length}, expected={expected_ctx} "
									f"(prompt={seq.prompt_length}, decoded={seq.decoded_length})"
								)
								seq.log_event(SeqEvent.CTX_REPAIR, self.rank,
									f"sync_recv old={seq.current_context_length}, new={expected_ctx}")
								seq.repair_context_identity()
							seq.validate_metadata(
								f"rank {self.rank} _sync_sequence_metadata/recv",
								require_owner_tensors=False,
							)
					# Keep the local QueryBook mirror aligned with the owner even
					# when this rank also holds a replicated decode entry.
					seq = self.global_batch.get_sequence(uuid)
					if seq is not None:
						self._sync_trajectory_metadata(seq, state)

		# A G>1 follower holds the row locally, so the merge above skipped it;
		# it still never writes the Host chain, so it adopts the leader's
		# counters here. This is what carries the leader's prefix attach and
		# commit-retain deductions to the followers before the decode boundary
		# requires the group to agree. A no-op on the owner and at G==1.
		for uuid, host_state in host_kv_reports.items():
			if uuid not in self._uuid_to_local_map:
				continue
			seq = self.global_batch.get_sequence(uuid)
			if seq is None or self._owns_host_kv(seq):
				continue
			seq.mirror_host_counters(
				host_state['host_pages_allocated'],
				host_state['host_owned_pages'],
				host_state['host_token_capacity'],
			)
			seq.kda_record_pages = host_state['kda_record_pages']
			seq.validate_metadata(
				f"rank {self.rank} _sync_sequence_metadata/host_kv_owner"
			)

	# Thin delegations to `batchgen.worker.sync.SyncCoordinator`. The worker
	# owns the canonical state; `_make_sync_context` snapshots it into a
	# frozen `SyncContext` per call. `SyncCoordinator` itself is constructed
	# lazily on first use so we don't touch `torch.distributed` before the
	# process group is initialized.

	def _make_sync_coordinator(self) -> SyncCoordinator:
		return self._rank_sync_engine._make_sync_coordinator()

	def _make_sync_context(self) -> SyncContext:
		return self._rank_sync_engine._make_sync_context(
			SyncContext(
				rank=self.rank, uuid_to_local=self._uuid_to_local_map,
				global_batch=self.global_batch, torch_device=self.torch_device,
			),
		)

	def _sync_completion_status_tensor(
		self,
		decode_uuids: List[str],
	) -> Tuple[Set[str], List[str]]:
		return self._rank_sync_engine._sync_completion_status_tensor(
			SyncContext(
				rank=self.rank, uuid_to_local=self._uuid_to_local_map,
				global_batch=self.global_batch, torch_device=self.torch_device,
			),
			decode_uuids=decode_uuids,
		)

	def _sync_decode_uuids_tensor(
		self,
		decode_uuids: List[str],
	) -> List[str]:
		return self._rank_sync_engine._sync_decode_uuids_tensor(
			SyncContext(
				rank=self.rank, uuid_to_local=self._uuid_to_local_map,
				global_batch=self.global_batch, torch_device=self.torch_device,
			),
			decode_uuids=decode_uuids,
		)

	# ============ QueryBook Buffer Pool ============

	def _exchange_node_memfd_identity(self, pid: int, fd: int) -> Tuple[int, int]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import NodeMemfdIdentityContext
		# A narrow value context, not the decode phase one: this collective
		# runs inside core initialization, before rank_ctx and the scheduling
		# state the phase context carries exist.
		return engine._exchange_node_memfd_identity(
			NodeMemfdIdentityContext(
				rank=self.rank,
				world_size=self.world_size,
				local_world_size=self.local_world_size,
				torch_device=self.torch_device,
			),
			pid,
			fd,
		)

	# ============ KV-Driven Batch Preparation ============

	def _get_node_for_rank(self, rank: int) -> int:
		"""Delegate: physical host-KV node id of a rank.

		The single definition is `RankContext.node_of`. The old
		`world_size <= local_world_size -> 0` special case is subsumed by it:
		every valid rank is < local_world_size in that configuration, so the
		floor division already yields 0.
		"""
		return self.rank_ctx.node_of(rank)

	def _get_num_nodes(self) -> int:
		"""Delegate: total number of physical host-KV nodes.

		The single definition is `RankContext.num_nodes`.
		"""
		return self.rank_ctx.num_nodes

	def _get_effective_chunk_size(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._get_effective_chunk_size(
			self._decode_phase_context(),
		)

	def _host_capacity_due_local(self, batch: List[int]) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._host_capacity_due_local(
			self._decode_phase_context(),
			batch,
			_is_sequence_completed=self._is_sequence_completed,
		)

	def _host_capacity_due_all_ranks(self, batch: List[int]) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._host_capacity_due_all_ranks(
			self._decode_phase_context(),
			batch,
			_is_sequence_completed=self._is_sequence_completed,
		)

	def _prefill_host_reservation_plan(
		self, prefill_uuids: List[str]
	) -> Tuple[Dict[str, Tuple[int, int]], List[Tuple[str, int]]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._prefill_host_reservation_plan(
			self._decode_phase_context(),
			prefill_uuids,
			_owns_host_kv=self._owns_host_kv,
		)

	def _collective_prefill_host_capacity_ok(
		self,
		owner_requests: List[Tuple[str, int]],
		local_error: bool = False,
	) -> Tuple[bool, Optional[Dict[int, Tuple[int, int]]]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._collective_prefill_host_capacity_ok(
			self._decode_phase_context(),
			owner_requests,
			local_error,
			kda_record_pages_per_sequence=self._kda_record_pages_per_sequence(),
			_prefill_pool_segment_host_pages=self._prefill_pool_segment_host_pages,
		)

	def _reclaim_host_prefix_pages_collective(
		self,
		page_target: Callable[[], int],
		*,
		reason: str,
	) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._reclaim_host_prefix_pages_collective(
			self._decode_phase_context(),
			page_target,
			reason=reason,
		)

	def _retry_prefill_host_capacity_after_reclaim(
		self,
		owner_requests: List[Tuple[str, int]],
		capacity_rows: Dict[int, Tuple[int, int]],
	) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		# The retry calls the capacity vote as a sibling, so the two values
		# the vote's own delegator resolves travel with it: the re-check
		# charges the same KDA record pages and pooled-segment pages.
		return engine._retry_prefill_host_capacity_after_reclaim(
			self._decode_phase_context(),
			owner_requests,
			capacity_rows,
			kda_record_pages_per_sequence=self._kda_record_pages_per_sequence(),
			_prefill_pool_segment_host_pages=self._prefill_pool_segment_host_pages,
		)

	def _reclaim_host_prefix_pages_for_growth(
		self,
		growth_entries: List[Tuple[str, int, object]],
		worker_view: Optional[object],
	) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._reclaim_host_prefix_pages_for_growth(
			self._decode_phase_context(),
			growth_entries,
			worker_view,
		)

	def _attach_prefix_cache_for_prefill(self, prefill_uuids: List[str]) -> None:
		"""Attach page-aligned cached prefixes for sequences this rank owns.

		Runs before the reservation plan so attached pages reduce the owner's
		private demand. The attachments participate in the wave's rollback:
		both the fresh-capacity rejection and the allocation rollback release
		them through ``_release_prefix_cache_attachments``. Prompts are read
		from the unified trajectory book (``seq.input_ids`` is retired).
		"""
		from batchgen.prefix_reuse.prefill import (
			PrefixCacheSequenceState,
			lookup_prefix_cache_for_prefill,
		)

		# Every rank that SERVES a sequence plans the wave (the G>1 plan is a
		# group collective); only the host-KV LEADER looks up and attaches.
		served = [
			uuid for uuid in prefill_uuids
			if self._owns_local_sequence(self.global_batch.get_sequence(uuid))
		]
		owned = [
			uuid for uuid in served
			if self._owns_host_kv(self.global_batch.get_sequence(uuid))
		]
		if not served:
			return
		prefix_states = {}
		if owned:
			prompt_token_ids = []
			for uuid in owned:
				seq = self.global_batch.get_sequence(uuid)
				prompt_token_ids.append(
					self._trajectory_tokens(seq, length=seq.prompt_length).tolist()
				)
			lookup = lookup_prefix_cache_for_prefill(
				coordinator=self.prefix_cache_coordinator,
				namespace_digest=self.prefix_cache_runtime_config.namespace_digest,
				prompt_token_ids=prompt_token_ids,
				page_size_tokens=(
					self.prefix_cache_runtime_config.group_specs[0].raw_page_tokens
				),
				num_groups=len(self.prefix_cache_runtime_config.group_specs),
			)
			for uuid, result, attached, compute_cached in zip(
				owned,
				lookup.lookup_results,
				lookup.attached_tokens,
				lookup.compute_cached_tokens,
			):
				seq = self.global_batch.get_sequence(uuid)
				state = PrefixCacheSequenceState(
					lookup_result=result,
					attached_tokens=int(attached),
					compute_cached_tokens=int(compute_cached),
				)
				self._prefix.install_state(seq.global_idx, state)
				prefix_states[seq.global_idx] = state
		# M3 Slice 2, SAME debug-state key as the commit side: one flag
		# governs the whole trajectory path, so lookups cannot be on while
		# commits are off. With it off nothing here runs and no attachment is
		# taken, so the restore seam stays empty and this wave is
		# byte-identical to a pre-Slice-2 one.
		#
		# Slice 3 moved this IN FRONT of the pool plan: a hit whose prefix the
		# wave materializes is a plan input. The reference this lookup takes
		# keeps the frontier's snapshot and registry entry from the plan to the
		# restore; the MLA pages the load reads are kept resident by the row's
		# prefix-cache attachment above, which the plan retains for the wave.
		if owned and self._trajectory_commit_requested(
			[self.global_batch.get_sequence(uuid) for uuid in served]
		):
			self._lookup_trajectory_frontiers(owned)
		# In-wave pool: plan this rank's shared segments from the same wave.
		# The plan only reads tokens and states; Host pages for the segments
		# are allocated inside the reservation transaction below.
		self._prefill_pool_wave = None
		if self._prefill_prefix_pool_enabled():
			self._prefill_pool_wave = self._plan_prefill_pool_wave(
				served, prefix_states
			)
			if self._prefill_pool_wave is None:
				from batchgen.prefix_reuse.config import (
					prefix_reuse_requires_prefill_pool,
					require_prefix_cache_model_support,
				)
				if prefix_reuse_requires_prefill_pool(
					require_prefix_cache_model_support(self.huggingface_ckpt_name)
				):
					# A pool-only model's hit (DSA dual-group, MLA-latent K3)
					# has no cross-wave materialization path; a wave the pool
					# declines recomputes, so its hits must not stay attached.
					# Full-K/V waves keep theirs for attach+suffix.
					seqs = [self.global_batch.get_sequence(uuid) for uuid in served]
					self._replace_prefix_lookup_hits(
						seqs, prefix_states, [0] * len(seqs)
					)
		else:
			# No pool, no plan: nothing materializes a frontier, so no row of
			# this wave restores. Declined here, at plan time, like every
			# other attachment the plan does not take.
			self._settle_trajectory_restore_plan(
				[self.global_batch.get_sequence(uuid) for uuid in served],
				{},
				"the prefill prefix pool is off, so no plan materializes a "
				"frontier",
			)

	def _reserve_prefill_host_kv(self, prefill_uuids: List[str]) -> bool:
		"""Atomically reserve host pages before IN_PREFILL is published.

		Selection is only a snapshot.  This second, immediate snapshot catches a
		capacity change before status, trajectory metadata, or local QueryBook
		bindings are mutated.  Allocator exceptions are converted into a
		collective failure and successful peers release their tentative pages.
		"""
		self._prefill_pool_wave = None
		wave_global_ids = [
			seq.global_idx
			for seq in (
				self.global_batch.get_sequence(uuid) for uuid in prefill_uuids
			)
			if seq is not None
		]
		reservations: Dict[str, Tuple[int, int]] = {}
		owner_requests: List[Tuple[str, int]] = []
		plan_error = False
		try:
			if self.enable_prefix_cache and self.prefix_cache_coordinator is not None:
				self._attach_prefix_cache_for_prefill(prefill_uuids)
			reservations, owner_requests = self._prefill_host_reservation_plan(
				prefill_uuids
			)
		except Exception:
			# Every rank must still reach the capacity collective below, or the
			# peers wait in all_gather forever while this rank raises.
			plan_error = True
			logging.exception(
				"Rank %s: prefix lookup or reservation plan failed before the "
				"host-KV capacity collective",
				self.rank,
			)
		capacity_ok, capacity_rows = self._collective_prefill_host_capacity_ok(
			owner_requests, local_error=plan_error
		)
		if plan_error:
			# A planned wave never allocated: dropping it frees its GPU pool.
			self._prefill_pool_wave = None
			self._release_prefix_cache_attachments(wave_global_ids)
			raise RuntimeError(
				f"Rank {self.rank}: host-KV prefill plan failed; the wave was "
				"rejected collectively before any allocator mutation"
			)
		if (
			not capacity_ok and capacity_rows is not None
			and self.enable_prefix_cache
		):
			# Selection sized this wave against free PLUS reclaimable pages, so
			# a shortfall here is the part of the budget that is still retained
			# rather than free. Release it once and re-decide, instead of
			# rejecting a wave the budget was right about (and re-selecting the
			# same wave on the next iteration). Entered on the rank-uniform
			# (verdict, rows) pair, so every rank reaches the retry's
			# collectives and the second capacity collective.
			capacity_ok = self._retry_prefill_host_capacity_after_reclaim(
				owner_requests, capacity_rows
			)
		if not capacity_ok:
			# Record the KIND of outcome (never a counter) for the no-progress
			# guard: a rejected transaction is a different stall cause from a
			# wave that selected nothing, so it must not share their streak --
			# but a rejection that repeats with everything else unchanged is
			# deterministic, not contention, and must still reach the limit.
			self._prefill_reservation_outcome = "rejected_by_capacity_snapshot"
			self._suspend_shared_prefix_credit("rejected_by_capacity_snapshot")
			if self.rank == 0:
				logging.warning(
					"[PREFILL] Host KV admission rejected by fresh capacity snapshot; "
					"leaving candidates queueing/evicted"
				)
			# The rejected wave stays QUEUEING/EVICTED; its lookup attachments
			# must not pin prefix pages past this decision, and the planned
			# wave (GPU pool included) must not outlive the rejection.
			self._prefill_pool_wave = None
			self._release_prefix_cache_attachments(wave_global_ids)
			return False

		host_view = getattr(self, "host_paged_kv_worker_view", None)
		if host_view is None:
			host_view = getattr(
				getattr(self, "core_engine", None),
				"host_paged_kv_worker_view",
				None,
			)
		global_ids = [
			self.global_batch.get_sequence(uuid).global_idx
			for uuid, _ in owner_requests
		]
		allocation_requests = [
			(self.global_batch.get_sequence(uuid).global_idx, tokens)
			for uuid, tokens in owner_requests
			if int(tokens) > 0
		]
		local_success = True
		registered = bool(owner_requests)
		try:
			if owner_requests:
				host_view.register_sequences(global_ids)
				if self._prefill_pool_wave is not None:
					# One Host copy per pooled segment and per KV group;
					# members reference the segment chains. Segment
					# pseudo-sids join this rollback.
					self._allocate_prefill_pool_host_pages(
						self._host_views_by_group(),
						{
							self.global_batch.get_sequence(uuid).global_idx:
							self._prefix.prefix_sequence_states[
								self.global_batch.get_sequence(uuid).global_idx
							]
							for uuid, _ in owner_requests
							if self.global_batch.get_sequence(uuid).global_idx
							in self._prefix.prefix_sequence_states
						},
					)
				if self.enable_prefix_cache:
					# Shared prefix pages join the sequence's page table before
					# private allocation so release_sequence_pages covers both.
					# A group's shared pages live in that group's own region.
					host_views = self._host_views_by_group()
					for uuid, _ in owner_requests:
						seq = self.global_batch.get_sequence(uuid)
						state = self._prefix.prefix_sequence_states.get(seq.global_idx)
						if state is None:
							continue
						for group_id, view in sorted(host_views.items()):
							shared = state.shared_page_ids_for_group(group_id)
							if shared:
								view.attach_shared_prefix_pages(
									seq.global_idx, list(shared)
								)
				if allocation_requests:
					host_view.allocate_pages_for_sequences(allocation_requests)
				# 方案甲: each owned sequence's KDA record pages leave the
				# free pool here, in the SAME transaction as its KV pages.
				# The selection and the preflight charged them exactly, so a
				# named refusal below fails the transaction collectively and
				# the wave stays queueing.
				self._reserve_kda_records([uuid for uuid, _ in owner_requests])
		except Exception:
			local_success = False
			logging.exception(
				"Rank %s: host-KV prefill allocation failed after collective preflight",
				self.rank,
			)

		if self.world_size > 1:
			allocation = torch.tensor(
				[1 if local_success else 0],
				dtype=torch.int32,
				device=self.torch_device,
			)
			dist.all_reduce(allocation, op=dist.ReduceOp.MIN)
			all_success = bool(int(allocation.item()))
		else:
			all_success = local_success

		if not all_success:
			if registered:
				try:
					host_view.release_sequence_pages(global_ids)
				except Exception:
					logging.exception(
						"Rank %s: failed to rollback host-KV prefill pages",
						self.rank,
					)
				try:
					host_view.unregister_sequences(global_ids)
				except Exception:
					logging.exception(
						"Rank %s: failed to rollback host-KV prefill registrations",
						self.rank,
					)
				try:
					self._rollback_kda_record_reservations(global_ids)
				except Exception:
					logging.exception(
						"Rank %s: failed to rollback KDA record reservations",
						self.rank,
					)
			if self._prefill_pool_wave is not None:
				wave = self._prefill_pool_wave
				# Members release first (their rows merely reference segment
				# pages), then each pseudo-sid frees and unregisters. The owner
				# drops only THIS wave's entries: earlier waves' members still
				# hold refs.
				for sid in self._prefix.drop_wave_refs(
					wave.global_ids, wave.segment_sids.values()
				):
					try:
						host_view.release_sequence_pages([sid])
					except Exception:
						pass
					try:
						host_view.unregister_sequences([sid])
					except Exception:
						pass
				self._prefill_pool_wave = None
			self._release_prefix_cache_attachments(wave_global_ids)
			self._prefill_reservation_outcome = "rolled_back_after_allocator_failure"
			self._suspend_shared_prefix_credit(
				"rolled_back_after_allocator_failure"
			)
			return False

		# Commit scalar reservation metadata only after every allocator agrees.
		kda_record_pages = self._kda_record_pages_per_sequence()
		for uuid, (pages, tokens) in reservations.items():
			seq = self.global_batch.get_sequence(uuid)
			seq.commit_host_reservation(pages, tokens, pages)
			# 表B producer: the record's pages were reserved above, in this
			# same transaction, so the eviction formula sees the real count
			# from this point on. The count is a model constant at fixed U,
			# replicated on every rank like the other reservation scalars;
			# a model without recurrent state keeps 0.
			seq.kda_record_pages = kda_record_pages
			# Attached prefix pages never enter the sequence's own chain, so
			# sharing deducts them and releasing the row returns only the
			# private remainder. Only the host-KV owner holds the prefix state
			# here; every other rank (G>1 followers included) shares 0 pages
			# and takes the owner's value at the post-prefill
			# _sync_sequence_metadata.
			state = (
				self._prefix.prefix_sequence_states.get(seq.global_idx)
				if self.enable_prefix_cache
				else None
			)
			attached_pages = (
				state.attached_tokens // seq.PAGE_SIZE if state is not None else 0
			)
			seq.share_owned_pages(
				attached_pages, where="prefill reservation commit"
			)
		self._prefill_reservation_outcome = "committed"
		# A committed wave proves the credit (if any) matched what the
		# allocator consumed, so the next round may credit again.
		self._prefix.resume_shared_prefix_credit()
		return True

	def _collective_host_kv_growth_capacity_ok(
		self,
		host_grow_requests: List[Tuple[int, int]],
		worker_view: Optional[object] = None,
	) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._collective_host_kv_growth_capacity_ok(
			self._decode_phase_context(),
			host_grow_requests,
			worker_view,
		)

	def _prepare_prefill_batch(self) -> List[str]:
		# Resolve explicit state values and bound operations.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		prefill_uuids, outcome = engine._prepare_prefill_batch(
			core_engine=self.core_engine,
			enable_host_kv_eviction=self.enable_host_kv_eviction,
			enable_prefix_cache=self.enable_prefix_cache,
			global_batch=self.global_batch,
			local_rank=self.local_rank,
			prefix_cache_coordinator=self.prefix_cache_coordinator,
			prefix_cache_debug_stats=self.prefix_cache_debug_stats,
			prefix_cache_runtime_config=self.prefix_cache_runtime_config,
			rank=self.rank,
			rank_ctx=self.rank_ctx,
			torch_device=self.torch_device,
			world_size=self.world_size,
			prefill_wave_ordinal=self._prefill_wave_ordinal,
			prefill_binding_cap_counts=self.prefill_binding_cap_counts,
			assign_decode_dp_groups=self._assign_decode_dp_groups,
			check_decode_dp_group_plan_identical=self._check_decode_dp_group_plan_identical,
			describe_prefill_admission_blockers=self._describe_prefill_admission_blockers,
			emit_prefix_cache_metric=self._emit_prefix_cache_metric,
			get_effective_chunk_size=self._get_effective_chunk_size,
			get_host_kv_free_pages=self._get_host_kv_free_pages,
			get_host_kv_total_pages=self._get_host_kv_total_pages,
			get_num_nodes=self._get_num_nodes,
			host_views_by_group=self._host_views_by_group,
			make_prefill_selection_request=self._make_prefill_selection_request,
			prefill_candidate_digest=self._prefill_candidate_digest,
			prefill_prefix_pool_enabled=self._prefill_prefix_pool_enabled,
			prefill_prefix_pressure=self._prefill_prefix_pressure,
			prefill_sequence_limits=self._prefill_sequence_limits,
			prefix_host_resource_fields=self._prefix_host_resource_fields,
			reject_unsatisfiable_prefill_requests=self._reject_unsatisfiable_prefill_requests,
			trajectory_frontier_eviction_hook=self._trajectory_frontier_eviction_hook,
			trajectory_tokens=self._trajectory_tokens,
		)
		if outcome.admission_state is not _UNSET:
			self._prefill_admission_state = outcome.admission_state
		if outcome.admission_selection is not _UNSET:
			self._prefill_admission_selection = outcome.admission_selection
		if outcome.admission_totals is not _UNSET:
			self._prefill_admission_totals = outcome.admission_totals
		if outcome.admission_live is not _UNSET:
			self._prefill_admission_live = outcome.admission_live
		if outcome.reservation_outcome is not _UNSET:
			self._prefill_reservation_outcome = outcome.reservation_outcome
		if outcome.wave_ordinal is not _UNSET:
			self._prefill_wave_ordinal = outcome.wave_ordinal
		return prefill_uuids

	def _describe_prefill_admission_blockers(
	    self,
	    selection: Optional[PrefillSelectionRequest],
	    totals: Optional[Tuple[int, ...]],
	) -> str:
		"""Name the candidates an admission selection left out, and why.

		Direct value handoff: the selection and the gathered per-node pool
		totals arrive as parameters from the call site that produced them,
		never through a shared worker attribute. Pool sizes come from the
		admission gather, not a rank-local stats read: the report is then
		identical on every rank and covers every node, so a multi-node stall
		can still say "can never fit".
		"""
		if selection is None:
			return "no admission snapshot"
		if (
			totals is None
			or len(totals) != selection.num_nodes
			or any(int(value) < 0 for value in totals)
		):
			# A node without a leader report has an unknown pool size; omit the
			# totals rather than printing a bogus "can never fit".
			totals = None
		return describe_prefill_blockers(selection, total_pages_by_node=totals)

	def _describe_last_prefill_admission(self) -> str:
		"""The no-progress guard's lazy stall report.

		The guard trips iterations after the wave that published the snapshot,
		so this worker-owned accessor reads the published
		``_prefill_admission_selection`` / ``_prefill_admission_totals`` pair
		-- the one remaining purpose of those attributes -- and hands the
		values to the describing method, which itself only takes parameters.
		"""
		return self._describe_prefill_admission_blockers(
			self._prefill_admission_selection,
			self._prefill_admission_totals,
		)

	def _get_host_kv_total_pages(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import HostKVStatsContext
		ctx = HostKVStatsContext(host_view=self.host_paged_kv_worker_view)
		return engine._get_host_kv_total_pages(
			ctx,
		)

	def _prefill_candidate_digest(self, candidate_uuids: List[str]) -> int:
		"""Delegate: the moved statements live in ``admission.prefill_selection``."""
		from batchgen.worker.admission import prefill_selection
		return prefill_selection._prefill_candidate_digest(
			self._prefill_phase_context(), candidate_uuids
		)

	def _prefill_prefix_pressure(self) -> Tuple[int, int, int]:
		"""``(resident_nodes, active_attachments, pending_loads)`` of this node.

		Folded into the admission state so the no-progress guard can tell a wave
		waiting on an in-flight prefix load or an attachment release from one
		that is truly stuck. Read on the node leader only and distributed by the
		admission gather, so every rank of the node sees one value. Diagnostic
		read: an unreadable coordinator reports the ``-1`` sentinel instead of
		masking the stall, and the sentinel is itself a state component.
		"""
		coordinator = getattr(self, "prefix_cache_coordinator", None)
		if not self.enable_prefix_cache or coordinator is None:
			return (-1, -1, -1)
		try:
			stats = coordinator.get_stats()
			return (
				int(stats.resident_nodes),
				int(stats.active_attachments),
				int(stats.pending_load_entries) + int(stats.pending_load_refs),
			)
		except Exception:
			logging.exception(
				"[PREFILL] prefix cache pressure unavailable for the admission state"
			)
			return (-1, -1, -1)

	def _prefill_admission_guard_state(self):
		"""The guard's state: the admission snapshot plus the wave's outcome.

		``_prefill_admission_state`` is built before the Host reservation, so a
		wave the fresh capacity transaction rejected would otherwise be
		indistinguishable from a wave that selected nothing — two different
		causes sharing one streak. ``None`` (no candidates) stays ``None``, which
		resets the guard.
		"""
		if self._prefill_admission_state is None:
			return None
		return self._prefill_admission_state + (self._prefill_reservation_outcome,)

	def _reject_unsatisfiable_prefill_requests(
		self,
		selection,
		per_node_host_total: List[int],
		required_pages: Dict[str, int],
	) -> List[str]:
		"""Fail every QUEUEING request larger than its node's whole Host pool.

		Such a request can never be admitted, by this wave or any later one, so
		leaving it queued blocks the queue until the no-progress guard kills the
		worker over one oversized prompt. It is reported on the same per-request
		error channel admission uses for ``context_length_exceeded``
		(``SequenceStatus`` has no failure state) and dropped from
		``global_batch``. Admission already bound the request a full
		model-context reservation in the unified trajectory pool (its token
		store), so that reservation is released here exactly as completion
		releases it, together with any local QueryBook slot; otherwise every
		rejected request would shrink the pool for the process lifetime.

		EVICTED candidates are deliberately NOT rejected here: a sequence that
		fitted the pool once and no longer does is an engine invariant
		violation, not a bad request, and must keep failing by name.

		Pure decision, no collective: ``per_node_host_total`` is gathered and
		the candidate snapshot was digest-checked, so every rank rejects exactly
		the same uuids. Returns the rejected uuids in candidate order.
		"""
		impossible: List[Tuple[str, int, int]] = []
		for candidate in selection.candidates:
			if candidate.is_evicted:
				continue
			total = int(per_node_host_total[candidate.node_id])
			if total < 0:
				continue
			needed = int(required_pages[candidate.uuid])
			if needed > total:
				impossible.append((candidate.uuid, needed, total))
		if not impossible:
			return []
		rejected: List[str] = []
		for uuid, needed, total in impossible:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				continue
			rejected.append(uuid)
			if self.rank == 0:
				logging.error(
					"[PREFILL] Rejecting %s: initial Host KV reservation %s pages "
					"exceeds the whole node pool (total=%s)",
					uuid[:8], needed, total,
				)
			if (
				self._traj.trajectory_book is not None
				and self._traj.trajectory_book.has_sequence(uuid)
			):
				self._traj.trajectory_book.release(self._traj.trajectory_book.slot_for(uuid))
				seq.release_buffer_slot()
			release_query_book_slot(
				uuid,
				query_book=self.query_book,
				table=self.seq_table,
			)
			if self.rank == 0 and self._response_queue is not None:
				self._response_queue.put({
					"type": "completion",
					"request_id": uuid,
					"batch_id": getattr(seq, "batch_id", None),
					"error": {
						"code": "host_kv_capacity_exceeded",
						"message": (
							f"Prompt needs {needed} Host KV pages, more than the "
							f"whole node pool ({total} pages)"
						),
					},
					"text": "",
				})
			self.global_batch.remove_sequence(uuid)
		self._publish_trajectory_pool_capacity()
		return rejected

	def _prefill_sequence_limits(self) -> dict:
		"""Return persistent model-state limits for prefill admission.

		Kimi-K3's TP8 attention group replicates each sequence's KDA state on
		all eight ranks of one node. Its limit is therefore per node, not per
		rank. Other models/PSMs return no limits and retain the host-KV-only
		selection contract.
		"""
		manager = getattr(self, "parallel_manager", None)
		method = getattr(manager, "prefill_sequence_limits", None)
		if method is None:
			return {}
		limits = method()
		if limits is None:
			return {}
		if not isinstance(limits, dict):
			raise TypeError(
				"parallel_manager.prefill_sequence_limits() must return a dict"
			)
		return limits

	def _plan_prefill_micro_batches(self, seq_lengths: List[int], full_seq_lengths: List[int], compute_cached_tokens: List[int]) -> Tuple[List[Tuple[int, int]], int, bool]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillMicroBatchPlanContext
		# The engine never reaches into the worker for the cap: the delegator
		# resolves the server mode's one cap and hands it over explicitly.
		# Read HERE, not from a held snapshot: the KV budget is re-measured
		# after every configure_prefill.
		return engine._plan_prefill_micro_batches(
			PrefillMicroBatchPlanContext(
				parallel_manager=self.parallel_manager,
				_prefill_prefix_kv_budget_bytes=self._prefill_prefix_kv_budget_bytes,
			),
			seq_lengths,
			full_seq_lengths,
			compute_cached_tokens,
			token_cap=self._server_prefill_token_cap(),
			attn_group_size=self._prefill_attn_tp_size(),
			# The temporary-KV config builder resolves the Host geometry from
			# the checkpoint name, which this context does not carry, so it
			# arrives as the worker method the pre-move body called.
			_prefix_materialization_kv_config=self._prefix_materialization_kv_config,
		)

	def _prefix_materialization_kv_config(self, full_seq_lengths: List[int]):
		"""The temporary GPU KV config of one prefix-hit micro-batch."""
		from batchgen.kv_cache.host_kv_mananger_config import build_gpu_kv_config
		from batchgen.prefix_reuse.materialization import temporary_gpu_kv_config

		return temporary_gpu_kv_config(
			build_gpu_kv_config(self.huggingface_ckpt_name, full_seq_lengths),
			full_seq_lengths,
		)

	def _prefill_model_pass_count(self, batch: List[int]) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillModelPassCountContext
		return engine._prefill_model_pass_count(
			PrefillModelPassCountContext(
				_prefill_pool_wave=self._prefill_pool_wave,
				enable_prepack=self.enable_prepack,
				engine_config=self.engine_config,
				pool=self.global_batch,
				local_to_uuid=self._local_to_uuid_map,
				prefix=self._prefix,
			),
			batch,
			# The micro-batch planner's own delegator, which resolves the
			# server mode's prefill cap and the phase's group width.
			_plan_prefill_micro_batches=self._plan_prefill_micro_batches,
		)

	def _streamed_sp8_prefill_pass_alignment(
		self, local_prefill_indices: List[int]
	) -> Tuple[int, int]:
		"""Return local/global pass counts for hierarchical streamed-SP8 and
		for resident-EP prefill (every pass joins EP-world collectives, so a
		rank with fewer micro-batches pads with collective-only passes)."""
		method = getattr(
			self.parallel_manager,
			"streamed_sp8_requires_global_pass_alignment",
			None,
		)
		resident = (
			hasattr(self.parallel_manager, "prefill_uses_resident_ep")
			and self.parallel_manager.prefill_uses_resident_ep()
		)
		replica = getattr(self, "_replica_plan_installed", False)
		if (
			not resident
			and not replica
			and (method is None or not method())
		):
			return 0, 0

		local_passes = self._prefill_model_pass_count(local_prefill_indices)
		global_passes = torch.tensor(
			[local_passes],
			dtype=torch.int64,
			device=self.torch_device,
		)
		dist.all_reduce(global_passes, op=dist.ReduceOp.MAX)
		global_passes = int(global_passes.item())
		if global_passes < local_passes:
			raise RuntimeError(
				f"Rank {self.rank}: global streamed-SP8 prefill pass count "
				f"{global_passes} is below local count {local_passes}"
			)
		return local_passes, global_passes

	def _suspend_shared_prefix_credit(self, reason: str) -> None:
		"""Delegate the credit latch while retaining worker logging context."""
		self._prefix.suspend_shared_prefix_credit(reason, rank=self.rank)

	def _shared_prefix_credit_enabled(self) -> bool:
		"""Whether this round may charge an in-wave shared prefix once."""
		# Keep the old short-circuit order: with the feature flag off the pool
		# configuration is intentionally allowed to be absent.
		if not self.shared_prefix_admission or not self.enable_prefix_cache:
			return False
		if self._prefix.shared_prefix_credit_suspended:
			return False
		if not self._prefill_prefix_pool_enabled():
			return False
		return self._prefix.shared_prefix_credit_enabled(
			shared_prefix_admission=self.shared_prefix_admission,
			enable_prefix_cache=self.enable_prefix_cache,
			pool_enabled=True,
			prefill_pool_page_budget=self._prefill_pool_page_budget,
		)

	def _prefix_page_digests(self, seq) -> Tuple[int, ...]:
		"""Worker identity wrapper around the shared digest walk."""
		return self._prefix.prefix_page_digests(
			global_id=int(seq.global_idx),
			prompt_length=int(seq.prompt_length),
			page_size=int(seq.PAGE_SIZE),
			tokens_for=lambda: self._trajectory_tokens(
				seq, length=seq.prompt_length
			).tolist(),
		)

	def _prune_prefix_page_digest_cache(self) -> None:
		"""Pass the live global ids; identity resolution stays on the worker."""
		if not self._prefix.prefix_page_digest_cache:
			return
		self._prefix.prune_prefix_page_digest_cache(
			[int(seq.global_idx) for seq in self.global_batch.sequences.values()]
		)

	def _admission_shared_prefix_segments(
		self, all_candidates: List[str]
	) -> Dict[str, Tuple[Tuple[int, int], ...]]:
		"""Resolve candidates on the worker, then run the pure store walk."""
		credit_enabled = self._shared_prefix_credit_enabled()
		if credit_enabled:
			self._prune_prefix_page_digest_cache()
		return self._prefix.admission_shared_prefix_segments(
			all_candidates,
			sequence_for=self.global_batch.get_sequence,
			tokens_for=lambda seq: self._trajectory_tokens(
				seq, length=seq.prompt_length
			).tolist(),
			credit_enabled=credit_enabled,
		)

	def _admission_order_key(self, seq) -> int:
		"""The order ``select_prefill_batch`` walks QUEUEING candidates in."""
		order = getattr(seq, "prefill_order", None)
		return int(seq.global_idx if order is None else order)

	def _make_prefill_selection_request(
		self, all_candidates: List[str], per_node_host_free: List[int],
		num_nodes: int, chunk_size: int, *,
		per_rank_sequence_free=None, per_node_sequence_free=None,
		per_node_host_reclaimable=None,
	) -> PrefillSelectionRequest:
		"""Delegate: the moved statements live in ``admission.prefill_selection``.

		The shared-prefix segment resolution stays here, in its original
		first-statement position: its chain (the trajectory token store, the
		prefix-pool gating) is worker state, and the context never carries a
		bound worker method, so the delegator resolves and hands the VALUE in.
		"""
		from batchgen.worker.admission import prefill_selection
		shared_segments = self._admission_shared_prefix_segments(all_candidates)
		return prefill_selection._make_prefill_selection_request(
			self._prefill_phase_context(), all_candidates, shared_segments,
			per_node_host_free, num_nodes, chunk_size,
			per_rank_sequence_free=per_rank_sequence_free,
			per_node_sequence_free=per_node_sequence_free,
			per_node_host_reclaimable=per_node_host_reclaimable,
			kda_record_pages=self._kda_record_pages_per_sequence(),
		)

	def _put_sequences_on_hold(self, uuids: List[str]) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._put_sequences_on_hold(
			self._decode_phase_context(),
			uuids,
			_sync_sequence_metadata=self._sync_sequence_metadata,
		)

	def _snapshot_decode_capacity(self) -> DecodeCapacitySnapshot:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._snapshot_decode_capacity(
			self._decode_phase_context(),
		)

	def _prepare_decode_batch(self) -> List[str]:
		"""Select the decode entry batch; the selection lives in ``DecodeEntry``.

		``DecodeEntry.select`` runs from the decode context. The worker keeps
		the model-specific admission guard below and the rank-0 summary log,
		in that original order: the guard raises before the log line.
		"""
		from batchgen.worker.admission.decode_entry import DecodeEntry
		decode_batch = DecodeEntry().select(
			self._decode_phase_context(),
			getattr(self, "_decode_padding_bsz", 0) or 0,
		)

		# An all_short whole-model capture never runs indexer scoring, so a
		# sequence whose KV budget can outgrow index_topk must never join the
		# decode batch of such a lifetime. Admission is deterministic across
		# ranks, so this raises on every rank together (a clean failure)
		# instead of one rank leaving the graph mid-collective.
		if decode_batch and self._graph.glm5_whole_model_all_short:
			index_topk = int(self._graph.glm5_whole_model_index_topk or 0)
			if index_topk:
				over_budget = [
					uuid for uuid in decode_batch
					if int(self.global_batch.get_sequence(uuid).kv_token_budget) > index_topk
				]
				if over_budget:
					raise RuntimeError(
						"GLM-5 all_short whole-model graph lifetime cannot admit "
						f"{len(over_budget)} sequence(s) with kv_token_budget > "
						f"index_topk={index_topk} (first: {over_budget[0]}); "
						"restart the server for workloads with longer budgets"
					)

		if self.rank == 0:
			logging.info(
				f"[DECODE] Prepared batch: {len(decode_batch)} sequences"
			)

		return decode_batch

	def _decode_shared_prefix_credit_enabled(self) -> bool:
		"""Delegate: the moved statements live in ``admission.decode_entry``."""
		from batchgen.worker.admission import decode_entry
		return decode_entry._decode_shared_prefix_credit_enabled(
			self._decode_phase_context()
		)

	def _local_decode_shared_prefix_runs(
		self, all_candidates: List[str]
	) -> Dict[str, Tuple[Tuple[int, int], ...]]:
		"""Delegate: the moved statements live in ``admission.decode_entry``."""
		from batchgen.worker.admission import decode_entry
		return decode_entry._local_decode_shared_prefix_runs(
			self._decode_phase_context(), all_candidates
		)

	def _gather_decode_shared_prefix_segments(
		self, all_candidates: List[str]
	) -> Dict[str, Tuple[Tuple[int, int], ...]]:
		"""Delegate: the moved statements live in ``admission.decode_entry``."""
		from batchgen.worker.admission import decode_entry
		return decode_entry._gather_decode_shared_prefix_segments(
			self._decode_phase_context(), all_candidates
		)

	def _make_decode_batch_request(
		self, all_candidates: List[str], capacity: DecodeCapacitySnapshot,
		shared_segments: Optional[Dict[str, Tuple[Tuple[int, int], ...]]] = None,
	) -> DecodeBatchRequest:
		"""Delegate: the moved statements live in ``admission.decode_entry``."""
		from batchgen.worker.admission import decode_entry
		return decode_entry._make_decode_batch_request(
			self._decode_phase_context(), all_candidates, capacity,
			getattr(self, "_decode_padding_bsz", 0) or 0,
			shared_segments=shared_segments,
		)

	def _check_and_handle_completions(
		self, 
		decode_uuids: List[str], 
		local_decode_indices: List[int],
		new_token_idx: int
	) -> Tuple[List[str], List[int], List[str]]:
		"""
		Check for completed sequences at page boundaries.
		A per-request ignore_eos is already honoured at the source: it keeps
		seq.eos_reached unset, so the EOS column below never fires for it.
		"""
		n = len(decode_uuids)
		if n == 0:
			return [], [], []

		# Vectorized completion check: build tensors once, compare in batch
		decoded_lens = torch.empty(n, dtype=torch.int64)
		max_lens = torch.empty(n, dtype=torch.int64)
		ctx_lens = torch.empty(n, dtype=torch.int64)
		eos_flags = torch.empty(n, dtype=torch.bool)

		seqs = []
		for i, uuid in enumerate(decode_uuids):
			seq = self.global_batch.get_sequence(uuid)
			seqs.append(seq)
			decoded_lens[i] = seq.decoded_length
			max_lens[i] = seq.max_decode_length
			ctx_lens[i] = seq.current_context_length
			eos_flags[i] = seq.eos_reached

		# Variable-length N-gram repetition detection at decision boundary
		# Catches repeating patterns of length 2-100 tokens (32 repetitions required)
		if REP_DETECTION:
			for i in range(n):
				seq = seqs[i]
				if (seq.decoded_length >= 64 and not seq._rep_detected
						and _repetition_check_enabled(seq)):
					uuid = decode_uuids[i]
					local_idx = self._uuid_to_local_map.get(uuid)
					if local_idx is not None and local_idx in self.query_book:
						dl = seq.decoded_length
						tokens = self._trajectory_decoded_tokens(seq)
						if _check_repeating_pattern(tokens, dl):
							seq._rep_detected = True
							seq.eos_reached = True
							logging.warning(
								f"Rank {self.rank}: REPETITION (ngram) {seq.uuid} "
								f"gid={seq.global_idx} at decoded_len={dl}"
							)

		rep_flags = torch.tensor([seqs[i]._rep_detected for i in range(n)], dtype=torch.bool)
		completed_mask = (
			(decoded_lens >= max_lens)
			| (ctx_lens >= self.model_context_length)
			| eos_flags
			| rep_flags
		)

		completed_uuids = []
		active_uuids = []
		active_local_indices = []
		for i in range(n):
			uuid = decode_uuids[i]
			if completed_mask[i]:
				completed_uuids.append(uuid)
				seq = seqs[i]
				logging.info(
					f"Rank {self.rank}: Sequence {uuid} completed at token {new_token_idx} "
					f"(decoded_length={seq.decoded_length}, eos_reached={seq.eos_reached})"
				)
			else:
				active_uuids.append(uuid)
				if uuid in self._uuid_to_local_map:
					active_local_indices.append(self._uuid_to_local_map[uuid])

		return active_uuids, active_local_indices, completed_uuids

	def _finish_prefill_completed_sequences(self, prefill_uuids: List[str]) -> List[str]:
		"""Complete the sequences whose budget is satisfied by the prefill token.

		Prefill already samples the first token and appends it through the
		unified trajectory book at the current tail (then increments
		``decoded_length``; see the writeback loop at the end of
		``prefill``/``prefill_prepacked``). For a
		``max_tokens=1`` request that token IS the whole completion, so the
		sequence is finished before decode starts. Previously every prefilled
		sequence was handed to the decode phase unconditionally, which
		 - loaded the decode model and configured decoding for nothing, and
		 - on a prefill-only model (Kimi-K3 ``stream_all_modules``, M-PR-6)
		   replaced the answer with decode's ``NotImplementedError`` text.

		Only the length budget is checked here: that is exactly the first test
		decode's own boundary check makes (``CompletionHandler`` /
		``_check_and_handle_completions``: ``decoded_length >=
		max_decode_length``), and it is also the test that wins in
		``get_finish_reason``, so these sequences report the same
		length-capped ``finish_reason`` they report today. Sequences that
		stop for any other reason (EOS, context limit) are left PREFILLED and
		reach decode exactly as before — ``max_tokens > 1`` behaviour is
		unchanged.

		Rank alignment: ``decoded_length`` is advanced only on the owning
		rank, so the set is derived AFTER ``_sync_sequence_metadata``
		replicates it to every rank. Every rank then computes the identical
		set from identical batch-global state — required both for the
		collectives below and because the resulting PREFILLED -> COMPLETED
		transition is what makes the decode ``while`` loop's
		``has_prefilled()`` false. A rank-divergent set would deadlock the
		next collective.

		Returns the list of completed uuids (identical on every rank).
		"""
		if not prefill_uuids:
			return []

		# Replicate owner-side decoded_length / current_context_length to all
		# ranks. Also required by _report_completion, which reads those fields
		# on rank 0 for sequences owned elsewhere.
		self._sync_sequence_metadata(prefill_uuids)

		completed_uuids = []
		for uuid in prefill_uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None or seq.status != SequenceStatus.PREFILLED:
				continue
			if seq.decoded_length >= seq.max_decode_length:
				completed_uuids.append(uuid)

		if not completed_uuids:
			return []

		if self.rank == 0:
			logging.info(
				f"[PREFILL] {len(completed_uuids)}/{len(prefill_uuids)} sequences "
				f"completed at prefill (decode budget satisfied by the first "
				f"sampled token); they skip the decode phase"
			)
			if getattr(self, "_replica_plan_installed", False):
				# Cumulative over the phase; per-wave deltas come from
				# consecutive lines. The uninstall log never fires on
				# prefill-only workloads, so this is the only readout.
				status = self.core_engine.weight_stream_status()
				logging.info(
					"[REPLICA] wave status rank=%d producer_seconds=%s "
					"counters=%s",
					self.rank,
					status.get("producer_seconds"),
					{
						module_type: {
							"copied": entry.get("copied", 0),
							"replica_pulled": entry.get("replica_pulled", 0),
						}
						for module_type, entry in status.get(
							"by_type", {}
						).items()
					},
				)

		# Same order as the decode-phase completion handling in generate():
		# gather text -> release KV -> scalar cleanup -> status -> report.
		# _gather_completed_tokens is a collective; every rank calls it with
		# the identical uuid list.
		gathered_texts = self._gather_completed_tokens(completed_uuids)

		my_completed = [u for u in completed_uuids if u in self._uuid_to_local_map]
		if my_completed:
			# prefill_prepacked writes KV straight to host, so most of these
			# never registered with the GPU paged manager.
			gpu_allocated = [u for u in my_completed if u in self._sequences_with_gpu_kv]
			kda_only = [u for u in my_completed if u not in self._sequences_with_gpu_kv]
			if gpu_allocated:
				self._release_gpu_kv_pages(self._get_local_indices_for_uuids(gpu_allocated))
			if kda_only:
				self._release_kda_state_slots([
					self.global_batch.get_sequence(uuid).global_idx
					for uuid in kda_only
				])
			# These rows complete out of PREFILLED, so this release removes
			# nothing from decode: the rows remaining in decode are exactly
			# the ones in decode right now.
			self._release_host_kv_pages_for_batch(
				my_completed,
				remaining_decode_uuids=self.global_batch.get_sequences_by_status(
					SequenceStatus.IN_DECODE
				),
			)
		for uuid in completed_uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is not None:
				seq.finish_and_release()
				self._sequences_with_gpu_kv.drop(uuid)

		self._update_batch_status(
			completed_uuids, SequenceStatus.COMPLETED, StatusEdge.COMPLETION
		)

		# Runs LAST: _report_completion pops the local-index map and frees the
		# buffer-pool slot.
		for uuid in completed_uuids:
			self._report_completion(uuid, gathered_text=gathered_texts.get(uuid))

		return completed_uuids

	def _try_load_new_sequences(
		self,
		current_decode_uuids: List[str],
		current_local_indices: List[int]
	) -> Tuple[List[str], List[int]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._try_load_new_sequences(
			self._decode_phase_context(),
			current_decode_uuids,
			current_local_indices,
			_assign_decode_dp_groups=self._assign_decode_dp_groups,
			_prepare_decode_batch=self._prepare_decode_batch,
			_update_batch_status=self._update_batch_status,
		)




	# ============ Batch Statistics ============

	def _log_batch_statistics(self) -> None:
		# D2: the engine never receives the worker; it reads the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._log_batch_statistics(
			self._decode_phase_context(),
		)

	# ============ Main Generation Loop ============

	def generate_persistent(self):
		"""Pool mode entry point: init core, empty batch, persistent generate() loop.

		Called from server_worker_main_loop when pool mode is active.
		Uses Init() to set up model/tokenizer/KV, then enters generate()
		with an empty global_batch that accepts sequences via admission messages.
		"""
		logging.info(f"Rank {self.rank}: Entering persistent generate() mode")

		# Use Init() to set up core components (model, tokenizer, KV config)
		# num_queries=0 means no sequences yet — they'll come via admission
		if not self._core_initialized:
			self.Init(None, self.max_decoding_length, 0)

		# Initialize empty global batch
		self.global_batch = SequenceBatch()

		# The unified trajectory pool was allocated once during core init. It is
		# fixed for the worker lifetime and derives scheduling capacity from its
		# total reservation capacity; free reservations are telemetry only.
		self._buffer_pool = None
		logging.info(
			f"Rank {self.rank}: unified trajectory pool active "
			f"(capacity={self._traj.trajectory_book.reservation_total_capacity(self.model_context_length)})"
		)

		# Initialize index maps
		self.seq_table.reset()
		self._bump_decode_row_epoch()
		self.num_global_queries = 0
		self.num_local_queries = 0
		self._rejected_sequences = []

		# Reset max_input_length from Init's 8192 default to 0.
		# Init(None,...) defaults max_input_length to 8192 for the initializer,
		# but once core components are ready we must reset it so the first
		# admission batch sets it from actual prompt lengths — which is what
		# _update_config_after_tokenization then propagates to max_prompt_length
		# in engine config BEFORE prefill/decode.
		# Without this, max_prompt_length stays at 8192 which causes wrong
		# KV_Storage_Config.reserved_length and GPU buffer sizing.
		self.max_input_length = 0

		# Enter the persistent generate loop
		self.generate()

	def _nsys_prefill_profile_begin(
		self,
		*,
		local_bsz: int,
		global_bsz: int,
	) -> bool:
		# D2: the engine never receives the worker; the delegator resolves the
		# server debug flag and passes the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		debug = self._debug_values() or {}
		return engine._nsys_prefill_profile_begin(
			self._decode_phase_context(),
			local_bsz=local_bsz,
			global_bsz=global_bsz,
			profile_enabled=self._debug_flag_enabled(
				debug.get("glm5_prefill_nsys_profile")
			),
		)

	def _nsys_prefill_profile_end(self, active: bool) -> None:
		# D2: the engine never receives the worker; it reads the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._nsys_prefill_profile_end(
			self._decode_phase_context(),
			active,
		)

	def _nsys_decode_profile_begin_forward(
		self,
		*,
		local_iteration: int,
		local_bsz: int,
		max_rank_bsz: int,
	) -> Optional[int]:
		# D2: the capture counters live on the engine; the delegator passes
		# the worker identity values.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._nsys_decode_profile_begin_forward(
			rank=self.rank,
			device=self.torch_device,
			local_iteration=local_iteration,
			local_bsz=local_bsz,
			max_rank_bsz=max_rank_bsz,
		)

	def _decode_profile_capture_state(self) -> DecodeProfileCapture:
		# One per worker generation; see batchgen.worker.decode_profile.
		capture = getattr(self, "_decode_profile_capture", None)
		if capture is None:
			capture = DecodeProfileCapture(
				self.rank,
				open_torch_decode_profiler,
				lambda: torch.cuda.synchronize(self.torch_device),
			)
			self._decode_profile_capture = capture
		return capture

	def _decode_profile_step(self, batchgen_debug, batch_rows: int) -> None:
		"""Server debug state ``decode_profile_steps = N``: a
		per-kernel breakdown of N decode steps without a server restart."""
		self._decode_profile_capture_state().step(batchgen_debug, batch_rows)

	def _group_profiled_line(self) -> str:
		"""Extra line of the batch group summary of a profiled generation."""
		if not self._decode_profile_capture_state().profiled:
			return ""
		return "\n  Profiled: yes (decode timings of this worker generation are not admissible)"

	def _nsys_decode_profile_end_forward(self, forward_idx: Optional[int]) -> None:
		# D2: the capture counters live on the engine; the delegator passes
		# the worker identity values.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._nsys_decode_profile_end_forward(
			forward_idx,
			rank=self.rank,
			device=self.torch_device,
		)

	def _ensure_pynccl_communicator(self) -> None:
		outcome = self._rank_sync_engine._ensure_pynccl_communicator(
			CommunicatorContext(
				rank=self.rank, world_size=self.world_size,
				local_rank=self.local_rank, torch_device=self.torch_device,
				pynccl_port_base=self.pynccl_port_base,
				pynccl_port_span=self.pynccl_port_span,
			),
		)
		self.comm = outcome.comm

	def _find_available_pynccl_port(self, host: str, start_port: int) -> int:
		return self._rank_sync_engine._find_available_pynccl_port(
			PortRangeContext(self.pynccl_port_base, self.pynccl_port_span),
			host=host, start_port=start_port,
		)

	def _verify_deployment_max_model_len(self, pool_gb: float) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import DeploymentVerifyContext
		ctx = DeploymentVerifyContext(
			rank=self.rank, local_rank=self.local_rank,
			world_size=self.world_size, local_world_size=self.local_world_size,
			huggingface_ckpt_name=self.huggingface_ckpt_name,
			model_context_length=self.model_context_length,
			args=self.args, traj=self._traj,
			_deployment_length_verified=getattr(
				self, "_deployment_length_verified", False
			),
		)
		outcome = engine._verify_deployment_max_model_len(
			ctx,
			pool_gb,
			_decode_attn_tp_size=self._decode_attn_tp_size,
			_host_views_by_group=self._host_views_by_group,
		)
		self.model_context_length = outcome.model_context_length
		self.engine_config.Basic_Config.max_model_len = outcome.engine_config_max_model_len
		self._deployment_length_verified = outcome._deployment_length_verified

	def _snapshot_server_config(self) -> None:
		"""Snapshot the [SERVER_CONFIG] values while their owners are live.

		Runs as the final act of the startup decode-residency seam step
		(``_probe_startup_transient``), after the decode pool is sized and
		the startup graphs are captured, and before the lifecycle's switch
		to prefill can retire the decode pool. Every value is read from the
		object that owns it (parallel-strategy manager declaration, its graph
		declaration, host-KV view, device-KV manager, trajectory book); local rank
		0 publishes the snapshot with the deployment capacity and the server
		logs it once per generation and node (batchgen.worker.server_config).
		"""
		from batchgen.parallel_declaration import resolve_server_layout
		from batchgen.worker.server_config import ServerConfig

		# The report is rendered from the layout the planner resolved before
		# the manager was built. What the manager declares now, with the model
		# built, must be that same layout: the reported layout is the executed one.
		layout = self._server_layout
		built, declaration = resolve_server_layout(
			self.parallel_manager, int(self.world_size), self._graph
		)
		if built != layout:
			raise RuntimeError(
				"the layout the built model declares differs from the layout "
				f"resolved at construction: built={built} resolved={layout}"
			)
		slots = layout.declaration(declaration.decode_graph).rendered_slots()
		graph = declaration.decode_graph
		gpu_manager = self.gpu_paged_kv_cache_manager
		if gpu_manager is None:
			raise RuntimeError(
				"server config snapshot needs the sized device-KV pool; it "
				"must run before the startup switch to prefill retires it"
			)
		if self.gpu_kv_cache_size_gb is None:
			raise RuntimeError(
				"server config snapshot needs the measured device-KV size"
			)
		book = self._traj.trajectory_book
		if book is None:
			raise RuntimeError("server config snapshot needs the trajectory pool")
		self.server_config = ServerConfig(
			prefill_attn=slots["prefill_attention"],
			prefill_moe=slots["prefill_moe"],
			decode_attn=slots["decode_attention"],
			decode_moe=slots["decode_moe"],
			cuda_graphs=graph.mode != "off",
			graph_buckets=graph.buckets,
			host_kv_gib=float(self.global_host_kv_cache_size_gb),
			host_kv_pages=self._get_host_kv_total_pages(),
			device_kv_gib=float(self.gpu_kv_cache_size_gb),
			device_kv_pages=int(gpu_manager.get_stats().num_total_pages),
			gpu_memory_frac=float(self.gpu_memory_frac),
			max_pool=int(
				book.reservation_total_capacity(self.model_context_length)
			),
			# The engine's resolved layer count, and the checkpoint's full
			# count stamped by apply_layer_truncation at config parse. A model
			# whose initializer predates the stamp serves all layers, so its
			# full count IS its effective count.
			num_layers=int(self.model_config.num_hidden_layers),
			num_layers_full=int(getattr(
				self.loaded_model_config,
				"num_hidden_layers_full",
				self.model_config.num_hidden_layers,
			)),
		).as_dict()

	def prepare_deployment(self) -> None:
		"""Resolve and verify L against decode residency before worker readiness.

		The measured provisional budget is retained for every model and mode;
		it reserves the configured fraction's slack for later allocations.
		Both lifecycles probe the startup decode transient at the per-rank cap
		right after the pool is sized (``_probe_startup_transient``); it is
		published, not yet reserved. That same seam step ends by snapshotting
		the [SERVER_CONFIG] values while the pool and any startup-captured
		graphs are still live.

		On the default lifecycle a decode instance the strategy manager keeps
		across the switch to prefill has its decode graphs captured here,
		inside that probe and before readiness
		(``_startup_decode_graph_capture``); every later activation replays
		them. An instance the manager rebuilds per phase captures at its
		decode configure.
		"""
		# D5: pure orchestration of worker methods, so the body lives on the
		# composition root.
		# Startup precedes any admission wave: resolve the empty wave's debug
		# flags once, so the prefill key below is derived the same way as
		# every later wave's. On the persistent branch the two wave fields
		# this sets are read by nothing until the first real wave overwrites
		# them.
		self._begin_prefill_wave([])
		with self._startup_phase("model-build"):
			if not self._core_initialized:
				self.Init(None, 1, 0)
		with self._startup_phase("communicator-init"):
			self._ensure_pynccl_communicator()
		with self._startup_phase("decode-shard-build"):
			if self._persistent_phase_enabled():
				self._build_persistent_phase_instances()
			else:
				# The empty startup wave's debug flags are resolved above, so
				# the prefill key's mode is the server constant; nothing needs
				# priming for the decode-first build below.
				prefill_key = self._desired_phase_key("prefill", wave_uuids=())
				self._load_decode_model(comm=self.comm)
				self._init_gpu_kv_with_actual_size()
				self._probe_startup_transient(
					seam=_startup_transient.SEAM_DEPLOYMENT_PREPARE,
					capture=self._startup_decode_graph_capture(prefill_key),
				)
				self._transition_phase(prefill_key)
				self.set_phase("prefill")
				self._install_prefill_weight_copy_pipeline(False)
		logging.info("Deployment max_model_len verified: %s", self.model_context_length)

	def prepare_kimi_k3_startup(self) -> None:
		"""Run Kimi-K3's workload-independent one-time work before readiness.

		Everything here is fixed by the checkpoint and the topology, not by the
		request: core components, required CUDA-extension loading, the PyNccl
		communicator, the model build, the resident-EP decode shards, and — on
		the distributed weight store — the streamed-SP8 buffers plus the single
		H2D weight schedule. Doing it on the first admission instead made a
		healthy server take minutes to answer its first request.

		What stays at admission time cannot be sized here: the QueryBook buffer
		pool needs the tokenized prompt/decode widths, and the resident prefill
		output needs the micro-batch token count of the admitted sequences.

		Collective (Init, _ensure_pynccl_communicator and configure_decoding all
		run torch.distributed collectives) and idempotent.
		"""
		if self._k3_startup_completed:
			return

		logging.info(
			f"Rank {self.rank}: [K3_STARTUP] Building model and weight pipeline "
			f"before readiness"
		)
		# Each step below reports itself as a named startup phase: every one is
		# long, silent and workload-independent, so a step that STOPS -- a
		# checkpoint read that never returns, a rendezvous a peer never joins --
		# is indistinguishable from a step that is merely slow until the
		# server's watchdog names the phase this rank has been sitting in.
		with self._startup_phase("model-build"):
			self.Init(None, _K3_STARTUP_MAX_DECODING_LENGTH, 0)
		with self._startup_phase("extension-preload"):
			self._preload_kimi_k3_runtime_extensions()
		# Model-specific native dependencies beyond the family's (e.g. a
		# sparse-attention indexer's kernels), owned by the model package.
		preload_model_extensions = getattr(
			self.parallel_manager, "preload_runtime_extensions", None
		)
		if preload_model_extensions is not None:
			with self._startup_phase("model-extension-preload"):
				preload_model_extensions()
		with self._startup_phase("communicator-init"):
			self._ensure_pynccl_communicator()
			# The resident-EP decode MoE runs its own all_gather/all_reduce, so
			# the manager needs the communicator before configure_decoding, not
			# at the first decode phase.
			self.parallel_manager.set_comm(self.comm)

		# Decode first: configure_decoding materializes the stacked MXFP4 EP
		# shard that both phases keep resident. _load_decode_model sizes it at
		# the per-rank decode width (_max_decode_rank_bsz), the same width the
		# runtime decode configure and the decode admission cap use, so the
		# padded MoE buffers are already sized for the largest admitted batch.
		# This decode entry precedes any prefill entry, and that order needs
		# no priming: the decode phase key derives its mode from the one
		# server constant, so the later resumable decode exit compares equal
		# whatever entry order the startup used.
		startup_prefill_mode = self._server_prefill_moe_mode()
		with self._startup_phase("decode-shard-build"):
			self._load_decode_model(comm=self.comm)

		# Then hand the built model to the server prefill mode every wave uses,
		# so the first admission inherits this phase directly instead of
		# rebuilding the streamed-SP8 buffers itself.
		with self._startup_phase("prefill-configure"):
			self.parallel_manager.set_prefill_moe_mode(startup_prefill_mode)
			prefill_key = PhaseKey("prefill", startup_prefill_mode, ())
			self._phase_profile_overrides = ()
			self._transition_phase(prefill_key)
			self.set_phase("prefill")
			self._install_prefill_weight_copy_pipeline(k3_prefill_profile=False)

		# Slice 3: the DeepEP buffer lives for the process; build it before
		# readiness so the first decode configure does not pay the NVSHMEM
		# handshake inside the measured wall.
		prewarm_exchange = getattr(self.parallel_manager, "prewarm_deepep_exchange", None)
		if prewarm_exchange is not None:
			with self._startup_phase("prewarm"):
				prewarm_exchange()

		self._k3_startup_completed = True
		logging.info(f"Rank {self.rank}: [K3_STARTUP] Prefill phase ready")

	def _preload_kimi_k3_runtime_extensions(self) -> None:
		"""Load K3's first-forward CUDA extensions before HTTP readiness."""
		from batchgen.moe.dispatch_scatter_3d import _load_dispatch_reduce_module
		from batchgen_kernels.conv1d import _get_ext as _get_causal_conv1d_ext
		try:
			from batchgen_kernels.attention.kda_fused_decode import (
				_get_ext as _get_kda_fused_decode_ext,
			)
		except ImportError as exc:
			raise RuntimeError(
				f"Rank {self.rank}: required Kimi-K3 extension "
				f"kda_fused_decode failed to load - {exc}"
			) from exc

		required_extensions = (
			("causal_conv1d", _get_causal_conv1d_ext),
			("dispatch_scatter_3d", _load_dispatch_reduce_module),
			("kda_fused_decode", _get_kda_fused_decode_ext),
		)
		for name, loader in required_extensions:
			if loader() is None:
				raise RuntimeError(
					f"Rank {self.rank}: required Kimi-K3 extension {name} failed to load"
				)
			logging.info(
				f"Rank {self.rank}: [K3_STARTUP] Loaded runtime extension {name}"
			)

		# K3's pure-BF16 NoPE decode consumes these two symbols directly.  Import,
		# validate, and kernel-warm them here so its function-local cached import
		# cannot trigger extension setup after the server has reported ready.
		try:
			import flash_mla
		except ImportError as e:
			raise RuntimeError(
				f"Rank {self.rank}: required Kimi-K3 extension flash_mla failed to load - {e}"
			)
		for symbol in ("flash_mla_with_kvcache", "get_mla_metadata"):
			if not callable(getattr(flash_mla, symbol, None)):
				raise RuntimeError(
					f"Rank {self.rank}: required Kimi-K3 extension flash_mla is "
					f"missing callable {symbol}"
				)
		self._warmup_kimi_k3_flash_mla(flash_mla)
		logging.info(
			f"Rank {self.rank}: [K3_STARTUP] Loaded and warmed runtime extension flash_mla"
		)

	def _warmup_kimi_k3_flash_mla(self, flash_mla) -> None:
		"""Launch the exact K3 decode kernel once before HTTP readiness."""
		device = torch.device("cuda", torch.cuda.current_device())
		cache_seqlens = torch.ones((1,), dtype=torch.int32, device=device)
		query = torch.zeros(
			(1, 1, 12, 576), dtype=torch.bfloat16, device=device
		)
		blocked_k = torch.zeros(
			(1, 64, 1, 576), dtype=torch.bfloat16, device=device
		)
		block_table = torch.zeros((1, 1), dtype=torch.int32, device=device)
		# Warm the same capability-selected kernel the decode forward uses
		# (flash_mla on Hopper, flashinfer trtllm-gen on Blackwell).
		from batchgen.attention.mla.paged_decode import mla_paged_decode

		mla_paged_decode(query, blocked_k, block_table, cache_seqlens, 512, 576 ** -0.5)
		torch.cuda.synchronize(device)

	def _group_token_totals(self):
		"""(sequences, prompt tokens, decoded tokens) of the current batch group."""
		group = [self.global_batch.get_sequence(u) for u in self._group_uuids]
		group = [s for s in group if s is not None]  # rejected at admission
		return (
			len(group),
			sum(s.prompt_length for s in group),
			sum(s.decoded_length for s in group),
		)

	def _group_decode_rows_summary(self) -> str:
		"""The batch summary's per-group rows line, with its leading newline.

		Empty when decode runs pure-DP (G==1), so that summary stays
		byte-identical; for G>1 the current batch group's rows per serve group.
		"""
		G = self._decode_attn_tp_size()
		if G <= 1:
			return ""
		from batchgen.decode_dp_group import (
			count_rows_per_group,
			format_decode_group_summary,
			num_decode_dp_groups,
		)
		group = [self.global_batch.get_sequence(u) for u in self._group_uuids]
		rows = count_rows_per_group(
			(s.decode_dp_group for s in group if s is not None),
			num_decode_dp_groups(self.world_size, G),
		)
		return "\n" + format_decode_group_summary(rows, G)

	def generate(self):
		"""
		Main Loop: Config Prefill -> Prefill -> Config Decode -> Decode (Continuous).
		"""
		# Initialize timing trackers
		generation_start_time = time.perf_counter()
		prefill_time = 0.0
		decoding_time = 0.0
		config_prefill_time = 0.0
		config_decode_time = 0.0

		# Initialize cumulative decode counters (persist across prefill/decode switches)
		self._timing_logged = False  # Print timing once per batch group
		# Sequences of the current batch group. global_batch keeps completed
		# sequences across groups, so the summaries count only these to match
		# the per-group timers.
		self._group_uuids = {seq.uuid for seq in self.global_batch}
		self._decode_group_idx = 0  # Track decode groups for diagnostic logging
		self._cumulative_decode_iterations = 0
		self._cumulative_decode_boundaries = 0
		self._cumulative_boundary_ms = 0.0
		self._cumulative_forward_ms = 0.0
		
		# NOTE: torch.distributed was initialized at worker startup, long before
		# this loop. This is just a sanity check - should never fail here.
		logging.info(f"Rank {self.rank}: Verifying distributed connections...")
		if not dist.is_initialized():
			raise RuntimeError(f"Rank {self.rank}: torch.distributed not initialized")
		if not self._check_and_reinit_pynccl():
			raise RuntimeError(f"Rank {self.rank}: Failed to ensure healthy PyNccl communicator")
		logging.info(f"Rank {self.rank}: Distributed connections verified")
		
		# Ensure communicator is ready
		self._ensure_pynccl_communicator()

		iteration = 0

		if self._persistent_phase_enabled():
			self._build_persistent_phase_instances()

		# Persistent loop: continues until all completed AND no more admissions expected
		while True:
			# --- Cohort teardown boundary ---
			# Carries the decode-step exit the rest of the way out.  Without it
			# the decode phase below is re-entered while its sequences are still
			# IN_DECODE -- its setup issues collectives before decoding_continuous
			# returns at its own check again -- so the rank would spin on
			# aborted communicators instead of leaving.
			#
			# This tests the LATCH, deliberately not the probe.  Reading the flag
			# here would also retire an IDLE pool, which today leaves through the
			# queue sentinel a few lines below and is counted as
			# ordered-via-sentinel; the cohort flag is set just before that
			# sentinel, so a probe test would silently take over every clean
			# teardown.  Only a rank that actually left the decode loop at its
			# boundary exits here.
			if self._cohort_shutdown_observed:
				break

			# --- ADMISSION CHECK: Poll for new sequences from IntakePool ---
			if self._admission_queue is not None:
				admitted = self._poll_admissions()
				if admitted and self.rank == 0:
					logging.info(f"[POOL] Admitted new sequences, total in batch: {len(self.global_batch)}")
					self._timing_logged = False  # Reset for new batch group

			# --- TERMINATION CHECK ---
			if self.global_batch.all_completed():
				self._pause_phase_switch_clock()
				# Print timing summary when all current work is done
				if not self._timing_logged and self.rank == 0:
					gen_time = time.perf_counter() - generation_start_time
					num_seq, total_prompt, total_decoded = self._group_token_totals()
					pf_tp = total_prompt / prefill_time if prefill_time > 0 else 0
					dc_tp = total_decoded / decoding_time if decoding_time > 0 else 0
					ov_tp = (total_prompt + total_decoded) / gen_time if gen_time > 0 else 0
					logging.info(
						f"Pool batch group completed:\n"
						f"  Sequences: {num_seq}\n"
						f"  Prefill: {prefill_time:.1f}s ({pf_tp:,.0f} tok/s)\n"
						f"  Decode: {decoding_time:.1f}s ({dc_tp:,.0f} tok/s)\n"
						f"  Total: {gen_time:.1f}s ({ov_tp:,.0f} tok/s)\n"
						f"  Prompt tokens: {total_prompt:,}, Decoded tokens: {total_decoded:,}"
						f"{self._group_profiled_line()}"
						f"{self._group_decode_rows_summary()}"
					)
					self._timing_logged = True
				if self._shutdown_requested:
					break  # Pool mode: shutdown requested and all done
				# Pool mode: wait briefly for more work before exiting
				# status tensor encoding: [has_new_work, shutdown]
				import queue as queue_mod
				if self.rank == 0:
					try:
						msg = self._admission_queue.get(timeout=1.0)
						if msg is None:
							self._shutdown_requested = True
							status = torch.tensor([0, 1], dtype=torch.int32, device=self.torch_device)
							dist.broadcast(status, src=0)
						elif isinstance(msg, dict) and msg.get("type") in self._QUEUE_MESSAGE_TYPES:
							# Broadcast that a message arrived
							status = torch.tensor([1, 0], dtype=torch.int32, device=self.torch_device)
							dist.broadcast(status, src=0)
							container = [msg]
							dist.broadcast_object_list(container, src=0)
							# A new batch group starts BEFORE its sequences are
							# admitted into it.
							if msg.get("type") == "admit":
								self._group_uuids = set()
							if self._take_queue_message(msg):
								# Reset per-batch-group timing so each admission cycle
								# emits its own "Pool batch group completed" summary.
								prefill_time = 0.0
								decoding_time = 0.0
								generation_start_time = time.perf_counter()
								self._timing_logged = False
								# Continue loop — new sequences will be picked up
						elif isinstance(msg, dict) and "prompts" in msg:
							# Legacy /v1/inference payload -- see the matching
							# guard in _poll_admissions. The `else` below would
							# swallow it and the caller would then steal the next
							# completion off the shared response queue.
							raise LegacyInferenceDeprecated()
						else:
							# An unknown message must fail loudly: dropping it
							# here would lose it without a trace.
							raise RuntimeError(
								f"Rank {self.rank}: unexpected admission-queue message: {msg!r}"
							)
					except queue_mod.Empty:
						# No work arrived, broadcast no-work to other ranks
						status = torch.tensor([0, 0], dtype=torch.int32, device=self.torch_device)
						dist.broadcast(status, src=0)
						continue  # Try again
				else:
					# Non-rank-0: wait for rank 0's broadcast
					status = torch.tensor([0, 0], dtype=torch.int32, device=self.torch_device)
					dist.broadcast(status, src=0)
					has_new = status[0].item() == 1
					is_shutdown = status[1].item() == 1
					if has_new:
						container = [None]
						dist.broadcast_object_list(container, src=0)
						if container[0].get("type") == "admit":
							self._group_uuids = set()
						if self._take_queue_message(container[0]):
							# Reset per-batch-group timing (matches rank-0 branch).
							prefill_time = 0.0
							decoding_time = 0.0
							generation_start_time = time.perf_counter()
							self._timing_logged = False
					elif is_shutdown:
						self._shutdown_requested = True
					# Continue loop regardless
				if self.global_batch.all_completed() and self._shutdown_requested:
					break
				if self.global_batch.all_completed():
					continue  # Keep waiting

			iteration += 1
			self._resume_phase_switch_clock()
			if self.rank == 0:
				logging.info(f"--- Iteration {iteration} ---")

			# HBM diagnostic: track memory across iterations to detect leaks
			if torch.cuda.is_available():
				free_mem, total_mem = torch.cuda.mem_get_info(self.local_rank)
				allocated = torch.cuda.memory_allocated(self.local_rank) / 1e9
				reserved = torch.cuda.memory_reserved(self.local_rank) / 1e9
				logging.info(
					f"[HBM] Rank {self.rank} iter {iteration} START: "
					f"free={free_mem/1e9:.2f}GB alloc={allocated:.2f}GB rsv={reserved:.2f}GB"
				)

			# NOTE: Watchdog is fed within prefill and decode loops, not here.
			# This ensures we only monitor the actual inference phases.

			# =================================================================
			# 1. PREFILL PHASE: Fill Host KV Cache
			# =================================================================
			if self.global_batch.has_queueing() or (self.enable_host_kv_eviction and self.global_batch.has_evicted()):
				dist.barrier()

				# CRITICAL FIX: Sync sequence metadata BEFORE rebalancing
				# After decode interruption or prefill completion, each rank has divergent
				# metadata for sequences it doesn't own locally. This sync ensures all ranks
				# have consistent current_context_length values before migration. PREFILLED
				# sequences must be synced because their attention mask has been updated
				# (prompt_len + 1) after prefill, and migration includes PREFILLED status.
				# EVICTED sequences MUST be synced too: the owner rewrites their
				# prompt_length at eviction time (in _page_boundary_fast) to the
				# reconstructed re-entry length, and _prepare_prefill_batch (called
				# a few lines below) reads prompt_length on all ranks to size the
				# host KV reservation. Without this sync, non-owners read the stale
				# original prompt length, under-count host KV pages, over-admit, and
				# crash at allocate_pages_for_sequences.
				prefilled_uuids = [seq.uuid for seq in self.global_batch if seq.status == SequenceStatus.PREFILLED]
				on_hold_uuids = [seq.uuid for seq in self.global_batch if seq.status == SequenceStatus.ON_HOLD]
				in_decode_uuids = [seq.uuid for seq in self.global_batch if seq.status == SequenceStatus.IN_DECODE]
				evicted_uuids_for_sync = (
					[seq.uuid for seq in self.global_batch if seq.status == SequenceStatus.EVICTED]
					if self.enable_host_kv_eviction else []
				)
				all_active_uuids = prefilled_uuids + on_hold_uuids + in_decode_uuids + evicted_uuids_for_sync
				if all_active_uuids:
					self._sync_sequence_metadata(all_active_uuids)
					logging.debug(
						f"Rank {self.rank}: Synced metadata for {len(all_active_uuids)} sequences before rebalance "
						f"(prefilled={len(prefilled_uuids)}, on_hold={len(on_hold_uuids)}, "
						f"in_decode={len(in_decode_uuids)}, evicted={len(evicted_uuids_for_sync)})"
					)

				# This ensures batch selection uses accurate post-migration capacities
				if self.enable_decode_preemption:
					rebalance_start = time.perf_counter()
					self._rebalance_host_kv()
					if self.rank == 0:
						logging.info(
							f"[PREFILL] Host KV rebalancing: {(time.perf_counter() - rebalance_start)*1000:.1f}ms"
						)

				prefill_uuids = self._prepare_prefill_batch()
				self._begin_prefill_wave(prefill_uuids)
				pool_wave_start = (
					time.perf_counter()
					if prefill_uuids and self._prefill_prefix_pool_enabled()
					else None
				)
				# One-node pure-DP Host admission is rank-independent. Place
				# this selected wave once, BEFORE the reservation registers
				# Host pages on an owner rank — reassigning afterwards would
				# strand registered pages on the old owner. Evicted sequences
				# keep the rank owning their Host KV.
				if (
					pool_wave_start is not None
					and self._get_num_nodes() == 1
					and not self._prefill_sequence_limits()
				):
					wave_seqs = [
						self.global_batch.get_sequence(uuid) for uuid in prefill_uuids
					]
					queueing = [
						seq.status == SequenceStatus.QUEUEING for seq in wave_seqs
					]
					# The packer pins an evicted member on the rank holding
					# its Host KV, so it only needs one placeable member.
					placeable = (
						any(queueing) if self._prefix_rank_packing_mode(wave_seqs)
						else all(queueing)
					)
					if placeable:
						self._assign_ranks_for_prefix_sharing(prefill_uuids, current_wave=True)
				if prefill_uuids and not self._reserve_prefill_host_kv(prefill_uuids):
					# The fresh capacity transaction rejected the snapshot.  Keep
					# QUEUEING/EVICTED state untouched and retry on a later scheduler
					# iteration after the live pool has changed.
					prefill_uuids = []
				# Hard guard: an iteration that admits nothing while nothing is
				# live runs no decode either, so it repeats unchanged. Fail by
				# name after a bounded streak instead of spinning forever.
				# Both inputs are rank-uniform -- the live bit is the OR the
				# admission collective gathered, the state is gathered or
				# derived from a digest-checked snapshot -- so every rank
				# raises on the SAME iteration instead of diverging on the
				# failure path.
				self._prefill_progress_guard.observe(
					admitted=len(prefill_uuids),
					live=self._prefill_admission_live,
					state=self._prefill_admission_guard_state(),
					describe=self._describe_last_prefill_admission,
				)
				
				if prefill_uuids:
					if self.rank == 0:
						logging.info(f"[PREFILL] Starting for {len(prefill_uuids)} sequences")
					for uuid in prefill_uuids:
						seq = self.global_batch.get_sequence(uuid)
						is_reentry = seq.evicted_token_ids is not None
						seq.log_event(SeqEvent.PREFILL_START, self.rank,
							f"evicted_reentry={is_reentry}")
					self._update_batch_status(prefill_uuids, SequenceStatus.IN_PREFILL, StatusEdge.PREFILL)

					# A. Config Prefill (this adds new sequences to _uuid_to_local_map)
					config_start = time.perf_counter()
					self._config_prefill_for_batch(prefill_uuids)
					config_prefill_time += time.perf_counter() - config_start

					# Get local indices AFTER config (new sequences now in map)
					local_prefill_indices = self._get_local_indices_for_uuids(prefill_uuids)
					local_prefill_passes, global_prefill_passes = (
						self._streamed_sp8_prefill_pass_alignment(
							local_prefill_indices
						)
					)
					self._prefill_global_passes = global_prefill_passes

					# B. Execute Prefill
					self._log_phase_switch("prefill")
					_prefill_profile_active = self._nsys_prefill_profile_begin(
						local_bsz=len(local_prefill_indices),
						global_bsz=len(prefill_uuids),
					)
					if local_prefill_indices:
						if torch.cuda.is_available():
							free_mem, total_mem = torch.cuda.mem_get_info(self.local_rank)
							allocated = torch.cuda.memory_allocated(self.local_rank) / 1e9
							logging.info(
								f"[HBM] Rank {self.rank} BEFORE prefill ({len(local_prefill_indices)} seqs): "
								f"free={free_mem/1e9:.2f}GB alloc={allocated:.2f}GB"
							)
						# DEBUG instrumentation (env-gated, off by default):
						# per-allocation attribution of the prefill HBM peak.
						# BATCHGEN_MEM_PROFILE=1 turns on torch's allocator history
						# recorder around the prefill forward and dumps a snapshot
						# (also on OOM, via the finally) to BATCHGEN_MEM_PROFILE_DIR.
						_memprof = os.environ.get("BATCHGEN_MEM_PROFILE", "0") == "1"
						if _memprof:
							_memprof_base = torch.cuda.memory_allocated()
							# context="alloc"/stacks="python": frames on allocation
							# events only. K3 prefill does ~1e6 allocations (the
							# 896-expert moe_infer loop), so recording free-event
							# and C++ stacks too would double cost for no signal.
							torch.cuda.memory._record_memory_history(
								context="alloc",
								stacks=os.environ.get("BATCHGEN_MEM_PROFILE_STACKS", "python"),
								max_entries=int(os.environ.get("BATCHGEN_MEM_PROFILE_ENTRIES", "3000000")),
							)
							torch.cuda.reset_peak_memory_stats()
							logging.info(
								f"[MEMPROF] Rank {self.rank}: recording ON, "
								f"baseline_alloc={_memprof_base/2**30:.3f}GiB"
							)
						prefill_start = time.perf_counter()
						try:
							with torch.inference_mode():
								# M3 Slice 2 restore. THE single
								# pre-suffix-prefill seam: above the
								# prepack/plain dispatch so both paths get the
								# restored KDA state, and above every forward
								# launch of this wave, so the slot write is
								# ordered before any kernel that reads it.
								self._restore_trajectory_frontiers(
									local_prefill_indices
								)
								if self.enable_prepack:
									self.prefill_prepacked(local_prefill_indices)
								else:
									self.prefill(local_prefill_indices)
						finally:
							self._close_active_prefix_materializations()
							if _memprof:
								logging.info(
									f"[MEMPROF] Rank {self.rank}: "
									f"peak_alloc={torch.cuda.max_memory_allocated()/2**30:.3f}GiB "
									f"cur_alloc={torch.cuda.memory_allocated()/2**30:.3f}GiB "
									f"reserved={torch.cuda.memory_reserved()/2**30:.3f}GiB "
									f"peak_reserved={torch.cuda.max_memory_reserved()/2**30:.3f}GiB "
									f"baseline_alloc={_memprof_base/2**30:.3f}GiB"
								)
								_memprof_path = os.path.join(
									os.environ.get("BATCHGEN_MEM_PROFILE_DIR", "/tmp"),
									f"memprof_rank{self.rank}_{int(time.time())}.pickle",
								)
								try:
									torch.cuda.memory._dump_snapshot(_memprof_path)
									logging.info(f"[MEMPROF] Rank {self.rank}: snapshot -> {_memprof_path}")
								except Exception as _memprof_err:
									logging.error(f"[MEMPROF] Rank {self.rank}: dump failed: {_memprof_err}")
								torch.cuda.memory._record_memory_history(enabled=None)
						prefill_time += time.perf_counter() - prefill_start

						# CRITICAL: Wait for all async KV offloads to complete before decode.
						# async_offload_layer_kv_to_host returns a future backed by a
						# std::async CPU thread that issues cudaMemcpyAsync on a d2h
						# stream. Discarding the future (fire-and-forget) is unsafe —
						# the CPU thread may not have run yet, so torch.cuda.synchronize
						# would have nothing to wait for. Wait on every captured future
						# first, then sync the device to flush the d2h stream.
						from batchgen.models.wrappers.attention import AttnWrapperBase as _AWB
						_offload_wait_start = time.perf_counter()
						num_retired = _AWB.retire_pending_prefill_offloads(
							device=self.torch_device,
							reason="end of prefill",
						)
						# Every D2H of the wave has retired, and the segment
						# pseudo sequences still hold their page tables: the
						# only window where a row's destination Host bytes can
						# be read back and compared to its source.
						self._verify_prefill_pool_offload_bytes()
						self._finish_prefill_pool_wave()
						self._commit_prefix_cache_for_prefill(
							local_prefill_indices
						)
						# 方案甲: the wave's REAL prefill end. Every rank
						# writes its rows' state into their per-sequence
						# records (reserved at admission) and frees the GPU
						# KDA slots. After the prefix-reuse commit boundary
						# above, which still reads the live slots.
						self._offload_kda_states_at_prefill_end(
							local_prefill_indices
						)
						if num_retired:
							# Every rank logs: r28 showed node 1 entering the first
							# decode configure ~30 s after node 0 with nothing in
							# its log; the offload wait is the first suspect.
							logging.info(
								f"[PREFILL_SYNC] Rank {self.rank}: waited on {num_retired} "
								f"async KV offload tasks in "
								f"{time.perf_counter() - _offload_wait_start:.2f}s"
							)

					transport_only_passes = (
						global_prefill_passes - local_prefill_passes
					)
					if transport_only_passes:
						resident_padding = (
							hasattr(self.parallel_manager, "prefill_uses_resident_ep")
							and self.parallel_manager.prefill_uses_resident_ep()
						)
						replica_padding = (
							not resident_padding
							and getattr(self, "_replica_plan_installed", False)
						)
						logging.info(
							f"Rank {self.rank}: joining {transport_only_passes} "
							+ ("resident-EP prefill passes with no local rows"
							   if resident_padding else
							   "replica produce-only prefill passes with no local rows"
							   if replica_padding else
							   "streamed-SP8 prefill weight schedules with no local rows")
						)
						transport_start = time.perf_counter()
						# A hierarchical source rank still acquires every layer's
						# shard, so each transport-only pass is a weight pass.
						with self._weight_passes.scope("prefill"):
							for transport_pass in range(transport_only_passes):
								self.feed_watchdog()
								self._weight_passes.begin(
									carry=transport_pass + 1 < transport_only_passes,
									produce_only=replica_padding,
								)
								if not replica_padding:
									with torch.inference_mode():
										if resident_padding:
											self._sync_prefill_moe_rank_counts(
												0, reason="resident_padding_pass",
											)
											self.parallel_manager.run_resident_ep_collective_only_prefill()
										else:
											self.parallel_manager.run_streamed_sp8_transport_only_prefill(
												1
											)
								# A replica produce-only pass needs no forward:
								# end() waits for the producer to publish this
								# rank's owned records and decline its pulls.
								self._weight_passes.end()
						prefill_time += time.perf_counter() - transport_start
					self._nsys_prefill_profile_end(_prefill_profile_active)
					self._mark_phase_end("prefill")

					# Cleanup & Status Update
					self._unregister_fp8_weights()
					for uuid in prefill_uuids:
						seq = self.global_batch.get_sequence(uuid)
						seq.log_event(SeqEvent.PREFILL_DONE, self.rank,
							f"decoded_len={seq.decoded_length}")
					self._update_batch_status(prefill_uuids, SequenceStatus.PREFILLED, StatusEdge.PREFILL)
					pool_rank_ready_s = (
						time.perf_counter() - pool_wave_start
						if pool_wave_start is not None else None
					)
					dist.barrier()
					# M3 Slice 1c: THE post-barrier finalize. Every rank of
					# every serve group has returned from its own unit writes
					# before any rank gets past the barrier above, so a frontier
					# record installed here binds a complete U-unit snapshot.
					# This is also where an arena no commit consumed gives its
					# Host pages back.
					self._finalize_trajectory_frontiers()
					# 方案甲, same ordering point: every rank of every serve
					# group has returned from its own record unit writes, so
					# the owner can retain each written record's pages.
					self._retain_kda_records_at_prefill_end()
					if pool_wave_start is not None:
						logging.info("[METRICS] %s", json.dumps({
							"component": "prefix_pool",
							"phase": "wave",
							"rank": self.rank,
							"sequences": len(prefill_uuids),
							"rank_ready_s": pool_rank_ready_s,
							"wave_s": time.perf_counter() - pool_wave_start,
						}, separators=(",", ":")))

					# C4: a request whose whole budget is the prefill-sampled
					# token is DONE here. Completing it now (instead of sending
					# it into decode to be completed on the first boundary
					# check) keeps the decode phase — and its decode-model load
					# — off the critical path for max_tokens=1, and is the only
					# way a prefill-only model can answer at all.
					self._finish_prefill_completed_sequences(prefill_uuids)

				# After prefill completes, poll for newly arrived sequences.
				# If more QUEUEING sequences exist, loop back to the prefill
				# phase instead of entering decode.
				#
				# Deliberately NO _prepare_prefill_batch here: the loop-top
				# poll -> metadata sync -> rebalance -> prepare sequence is the
				# single wave-formation path, so the back-to-back wave is
				# planned exactly once, from post-sync metadata. The old probe
				# prepared the wave a second time here -- on pre-sync non-owner
				# prompt_length, before the loop-top admission poll -- and
				# discarded it, so every back-to-back wave paid a full extra
				# planning pass (four collectives) and doubled its per-wave
				# admission records. Capacity is decided by the one loop-top
				# prepare: when it admits nothing, its empty prefill_uuids
				# falls through to the decode phase on that iteration.
				#
				# The prefill_uuids guard keeps an iteration that ran no wave
				# from looping back: without it, a QUEUEING backlog with no
				# Host KV capacity would spin on empty prepares instead of
				# entering decode to free pages.
				if self._admission_queue is not None:
					self._poll_admissions()
				if prefill_uuids and self.global_batch.has_queueing():
					if self.rank == 0:
						logging.info(
							f"[PREFILL] Back-to-back prefill: "
							f"{self.global_batch.count_by_status(SequenceStatus.QUEUEING)}"
							f" sequences queueing"
						)
					continue  # loop back to prefill phase

			# =================================================================
			# 2. DECODE PHASE: Continuous Batching (Host -> GPU Streaming)
			# =================================================================
			while (self.global_batch.has_prefilled() or
			   self.global_batch.has_in_decode() or
			   self.global_batch.has_on_hold()):
				# NOTE: Barrier removed - tensor sync operations below provide synchronization

				# ============ STEP A: Load model FIRST (needed for accurate GPU KV size) ============
				# The decode configure is sized at the per-rank decode width
				# (_max_decode_rank_bsz), never at an estimate of this wave's
				# candidates: the padded MoE buffers, the GPU KV pool measured
				# after them and the decode admission cap (_decode_padding_bsz)
				# all derive from that one width, so a cold configure and a
				# reused instance build the same ledger.
				logging.info(
					f"[DECODE] Rank {self.rank}: entering decode configure "
					f"(decode_width={self._max_decode_rank_bsz()})"
				)
				self._load_decode_model(self.comm)

				if torch.cuda.is_available():
					free_mem, total_mem = torch.cuda.mem_get_info(self.local_rank)
					allocated = torch.cuda.memory_allocated(self.local_rank) / 1e9
					logging.info(
						f"[HBM] Rank {self.rank} AFTER decode model: "
						f"free={free_mem/1e9:.2f}GB alloc={allocated:.2f}GB"
					)

				# ============ STEP B: Init GPU KV with ACTUAL size ============
				# Only initializes if not already done; subsequent iterations skip
				self._init_gpu_kv_with_actual_size()

				# ============ Decode-phase entry: ONE admission context per wave ============
				# The GPU KV pool bind above (STEP B) is the only post-setup
				# reassignment of a context field, so the phase context is
				# built after it and held until the wave leaves, on every
				# path (loop-back, completion break, cohort shutdown break,
				# watermark break, exception).
				self._enter_decode_phase_context()
				try:
					# ============ STEP C: Prepare decode batch (uses real GPU KV capacity) ============
					decode_uuids = self._prepare_decode_batch()

					# Include currently running sequences - PRESERVE ORDER
					current_decoding = self.global_batch.get_sequences_by_status(SequenceStatus.IN_DECODE)
					seen = set(decode_uuids)
					for uuid in current_decoding:
						if uuid not in seen:
							decode_uuids.append(uuid)
							seen.add(uuid)
				
					# Sort for deterministic cross-rank ordering
					decode_uuids.sort(key=lambda u: self.global_batch.get_sequence(u).global_idx)

					# OPTIMIZATION: Use tensor-based sync instead of expensive all_gather_object
					# This reduces completion sync from ~5-10ms to ~0.2ms per decode iteration

					# Step 1: Sync decode_uuids across ranks using tensor operations
					# This ensures all ranks have the same decode candidates
					decode_uuids = self._sync_decode_uuids_tensor(decode_uuids)

					# Step 2: Sync completion status using tensor-based all_reduce
					# Returns (completed_set, active_list) - active_list is already sorted by global_idx
					global_completed, decode_uuids = self._sync_completion_status_tensor(decode_uuids)

					if global_completed:
						# Refresh rank-0's sequence replicas first: _report_completion
						# reads prompt_length/decoded_length from the local entry,
						# which is stale here for sequences owned by other ranks
						# (only the completion BIT was all-reduced above).
						self._sync_sequence_metadata(list(global_completed))
						# Gather decoded tokens from owning ranks before reporting
						# (each rank only writes decoded tokens for its own sequences)
						gathered_texts = self._gather_completed_tokens(list(global_completed))
						# ORDERING FIX: release resources BEFORE _report_completion
						# pops local_map entries. See matching fix in _page_boundary_fast
						# Phase 4.A and in the legacy decode path.
						completed_list = list(global_completed)
						my_completed = [u for u in completed_list if u in self._uuid_to_local_map]
						if my_completed:
							# Only release GPU pages for seqs that were actually GPU-allocated.
							# prefill_prepacked writes KV directly to host (never registers
							# with the GPU paged manager), so zero-tok-EOS prefill completions
							# are in _uuid_to_local_map but never in manager._sequences.
							# _sequences_with_gpu_kv is the source-of-truth tracking set
							# (added at :1619/:4904/:6191, discarded on release/eviction).
							gpu_allocated = [u for u in my_completed if u in self._sequences_with_gpu_kv]
							if gpu_allocated:
								self._release_gpu_kv_pages(self._get_local_indices_for_uuids(gpu_allocated))
							# The rows remaining in decode are the ones read into
							# current_decoding above minus the rows the completion
							# sync just moved to COMPLETED; no other status write
							# runs between that read and this call.
							self._release_host_kv_pages_for_batch(
								my_completed,
								remaining_decode_uuids=[
									u for u in current_decoding
									if u not in global_completed
								],
							)
						# All-ranks scalar cleanup
						for uuid in completed_list:
							seq = self.global_batch.get_sequence(uuid)
							if seq is not None:
								seq.finish_and_release()
								self._sequences_with_gpu_kv.drop(uuid)
						# Report completions (pops local_map; runs LAST).
						# Guard: only report if status actually reached COMPLETED.
						# _sync_completion_status_tensor may detect eos_reached=True
						# for a PREFILLED sequence (stale from pre-eviction), but
						# PREFILLED→COMPLETED is an invalid transition. Without this
						# guard, _report_completion pops local_map for a sequence
						# whose status never changed, creating an orphan.
						for uuid in completed_list:
							seq = self.global_batch.get_sequence(uuid)
							if seq is not None and seq.status == SequenceStatus.COMPLETED:
								self._report_completion(uuid, gathered_text=gathered_texts.get(uuid))
							elif seq is not None:
								logging.warning(
									f"Rank {self.rank}: Skipping _report_completion for {uuid[:8]} "
									f"(status={seq.status.name}, expected COMPLETED). "
									f"Likely stale eos_reached from pre-eviction cycle."
								)

					if not decode_uuids:
						break
				
					for uuid in decode_uuids:
						seq = self.global_batch.get_sequence(uuid)
						prev_status = "ON_HOLD" if seq.had_initial_gpu_reservation else "PREFILLED"
						seq.log_event(SeqEvent.DECODE_START, self.rank,
							f"from={prev_status}")

					# ============ CRITICAL: Sync metadata before decode config ============
					# After decode→prefill→decode transitions, sequence metadata
					# (decoded_length, current_context_length, host_pages_allocated) may be
					# stale on non-owning ranks. The last sync was at the previous decode
					# group's final boundary. Sequences decoded additional tokens after that
					# boundary without cross-rank sync. Without this sync,
					# _allocate_gpu_kv_two_page_buffer may allocate too few GPU pages
					# (capped by stale host_pages_allocated), causing KV corruption at the
					# DECISION_INTERVAL boundary (~134-token truncation bug).
					if decode_uuids:
						self._sync_sequence_metadata(decode_uuids)

					# M2b: stamp the decode DP-group before local-index resolution so
					# the G ranks of a group resolve the SAME sequences (no-op, G==1).
					self._assign_decode_dp_groups(decode_uuids)
					# The local rows this resolves are the rows the decode forward
					# asks KDA state for, so refuse a row that the group map does
					# not own here instead of inside prepare_decode_step.
					self._check_local_binding_matches_group(
						decode_uuids, "decode entry"
					)
					# 方案甲: decode admission acquires a slot of the decode
					# layout for every first-entry row and restores its state
					# from the per-sequence record; rows holding a live slot
					# (ON_HOLD re-entry, continuing decode) are left alone.
					self._restore_kda_states_for_decode(decode_uuids)
					local_decode_indices = self._get_local_indices_for_uuids(decode_uuids)
					global_decode_sequences = self._debug_sequences_for_decode_uuids(decode_uuids)
					self._adopt_debug_state("decode")
					phase_state.bind_debug(
						AttnWrapperBase,
						batchgen_debug=self._debug_values(),
					)
					self._configure_glm5_dispatch_trace(global_decode_sequences)

					# B. Config Decode
					config_start = time.perf_counter()
					self._config_decoding_for_batch(decode_uuids, local_decode_indices)
					self._sync_decode_moe_rank_counts(
						local_decode_indices,
						reason="pre_decode_warmup",
					)
					self._bind_decode_attention_metadata_for_graph_config(local_decode_indices)
					config_decode_time += time.perf_counter() - config_start
					self._update_batch_status(decode_uuids, SequenceStatus.IN_DECODE, StatusEdge.DECODE_ENTRY)
					self._sync_sequence_metadata(decode_uuids)

					# Model-owned decode prewarm/capture against the live GPU KV
					# manager: Kimi-K3's segmented attention + resident-MXFP4 MoE
					# graphs are captured here, and GLM-5's geometry-keyed JIT
					# prewarm re-runs here only when the page-table geometry
					# changed (a retained lifecycle already ran it before
					# readiness, in _capture_startup_decode_graphs).
					self._prewarm_decode_jit()

					# The round's criticality probe request. A request that differs
					# from the probe in the resident decode graph (none is a value)
					# arms a recapture, which the warmup below then runs.
					self._configure_criticality_probe(
						self._debug_values()
					)

					# CUDA Graph Warmup (configure-time). A decode instance kept
					# across phases had its graphs captured before readiness
					# (_startup_decode_graph_capture), so this finds them and
					# captures nothing.
					has_queueing = self.global_batch.has_queueing()
					if self._decode_graph_capture_needed_at_configure(has_queueing):
						if has_queueing:
							logging.info(
								f"Rank {self.rank}: warming GLM-5 CUDA graph with queued "
								"prefill work still pending when the requested graph path supports it"
							)
						self._warmup_cuda_graphs()

					# C. Execute Continuous Decode
					decode_start = time.perf_counter()
					# One scope around the whole decode loop: every exit of it,
					# including the early cohort-shutdown returns, closes the pass
					# the last step carried.
					with torch.inference_mode(), self._weight_passes.scope("decode"):
						if local_decode_indices:
							new_tokens = self._rebuild_input_tokens(local_decode_indices)
						else:
							new_tokens = torch.empty((0, 1), dtype=torch.int64, device=self.torch_device)

						self._log_phase_switch("decode")
						self.decoding_continuous(new_tokens, decode_uuids, local_decode_indices)
					self._mark_phase_end("decode")
					decoding_time += time.perf_counter() - decode_start

					# The decode loop returned because this cohort is being torn
					# down.  Stop here: the cleanup immediately below ends in
					# dist.barrier(), a fresh collective on a communicator that was
					# very likely just aborted, and the rank that reaches it either
					# raises or re-wedges.  Leaving both loops instead carries the
					# rank out of generate() having issued nothing further, which is
					# what lets the supervisor run the ordered teardown.
					if self._cohort_shutdown_observed:
						break

					# D. Cleanup
					self._finish_decode_interval()
					dist.barrier()

					# Poll for new admissions after each decode interval.
					# This ensures newly submitted batches are admitted to global_batch
					# so has_queueing() can detect them and trigger prefill.
					if self._admission_queue is not None:
						admitted = self._poll_admissions()
						if admitted and self.rank == 0:
							logging.info(f"[DECODE] Mid-cycle admission, total in batch: {len(self.global_batch)}")

					# Check if there are queued sequences waiting for prefill AND
					# host KV has enough free capacity to make prefill worthwhile.
					# Without the watermark check, decode oscillates: breaks every
					# DECISION_INTERVAL, puts all seqs ON_HOLD during a phase transition, prefills
					# only a handful of sequences, then resumes — destroying throughput.
					has_pending = self.global_batch.has_queueing() or (
						self.enable_host_kv_eviction and self.global_batch.has_evicted()
					)
					needs_prefill = has_pending and self._check_host_kv_watermark_trigger()
					if needs_prefill:
						if self.rank == 0:
							num_queued = len(self.global_batch.get_sequences_by_status(SequenceStatus.QUEUEING))
							num_evicted = len(self.global_batch.get_sequences_by_status(SequenceStatus.EVICTED)) if self.enable_host_kv_eviction else 0
							logging.info(f"[DECODE] Breaking for prefill (watermark) - {num_queued} queued, {num_evicted} evicted")
						in_decode_uuids = [
							u for u in decode_uuids
							if self.global_batch.get_sequence(u).status == SequenceStatus.IN_DECODE
						]
						# DIAG: Log ON_HOLD transition details
						if BATCHGEN_MULTI_BATCH_DIAG and self.rank == 0 and in_decode_uuids:
							sample = in_decode_uuids[:5]
							for u in sample:
								s = self.global_batch.get_sequence(u)
								logging.info(
									f"[MULTI_DIAG] ON_HOLD transition: {u[:8]} gid={s.global_idx} "
									f"decoded={s.decoded_length} ctx={s.current_context_length} "
									f"prompt={s.prompt_length} gpu_pages={s.gpu_pages_allocated}"
								)
							logging.info(f"[MULTI_DIAG] Putting {len(in_decode_uuids)} seqs ON_HOLD (decode_group={self._decode_group_idx})")
						if in_decode_uuids:
							self._put_sequences_on_hold(in_decode_uuids)
						self._decode_group_idx += 1
						break
				finally:
					self._exit_decode_phase_context()
		
		# Log timing stats
		generation_time = time.perf_counter() - generation_start_time
		phase_switching_time = config_prefill_time + config_decode_time

		# Compute throughput metrics from the last batch group (the timers
		# above restart with each pool admission group)
		num_sequences, total_prompt_tokens, total_decoded_tokens = self._group_token_totals()

		# Calculate throughput (tokens/second)
		prefill_throughput = total_prompt_tokens / prefill_time if prefill_time > 0 else 0
		decode_throughput = total_decoded_tokens / decoding_time if decoding_time > 0 else 0
		total_tokens = total_prompt_tokens + total_decoded_tokens
		overall_throughput = total_tokens / generation_time if generation_time > 0 else 0

		if self.rank == 0:
			logging.info(
				f"Generation completed:\n"
				f"  Prefill total time: {prefill_time:.1f}s\n"
				f"  Decoding total time: {decoding_time:.1f}s\n"
				f"  Generation total time: {generation_time:.1f}s\n"
				f"  Phase switching time: {phase_switching_time:.1f}s\n"
				f"  Config prefill time: {config_prefill_time:.1f}s\n"
				f"  Config decoding time: {config_decode_time:.1f}s\n"
				f"  ---\n"
				f"  Total sequences: {num_sequences}\n"
				f"  Total prompt tokens: {total_prompt_tokens:,}\n"
				f"  Total decoded tokens: {total_decoded_tokens:,}\n"
				f"  Prefill throughput: {prefill_throughput:,.1f} tokens/s\n"
				f"  Decode throughput: {decode_throughput:,.1f} tokens/s\n"
				f"  Overall throughput: {overall_throughput:,.1f} tokens/s"
			)

			# Compute and log batch statistics
			self._log_batch_statistics()
			self._log_decode_timing()

	def _decode_tokens_to_string(self, tokens: torch.Tensor, min_tokens: int = 1) -> str:
		"""Decode token IDs to string, ending at (and including) the first EOS token.

		The stop token is always decoded with the completion; the tokenizer's
		``decode(skip_special_tokens=True)`` decides whether it shows in the
		text (see ``BaseTokenizer.decode``). A stop token that terminates the
		model's output grammar (GPT-OSS ``<|call|>``, ``<|return|>``) stays,
		so its parser can tell a complete message from a ``max_tokens``
		truncation; every other stop token is dropped by the decode.

		Args:
			tokens: Tensor of token IDs, shape [1, seq_len] or [seq_len]
			min_tokens: Minimum tokens before considering EOS (to avoid empty outputs)

		Returns:
			Decoded string, ending at the first valid EOS position
		"""
		# Flatten to 1D if needed
		if tokens.dim() > 1:
			tokens = tokens.squeeze(0)

		tokens_list = tokens.tolist()

		# Find first EOS token position (after min_tokens)
		eos_positions = [i for i, t in enumerate(tokens_list) if t in self.eos_token_ids and i >= min_tokens]

		if eos_positions:
			end_pos = eos_positions[0] + 1  # Include the stop token itself
		else:
			# The min-token floor only defers to a LATER EOS. When the
			# sequence genuinely ended below the floor (e.g. a first-token
			# stop: nothing but padding follows the early EOS), honor that
			# stop; the old fallback decoded the whole non-pad slice and
			# resurrected the stop token as text.
			early_eos = [
				i for i, t in enumerate(tokens_list[:min_tokens])
				if t in self.eos_token_ids
			]
			if early_eos and all(
				t == self.pad_token_id
				for t in tokens_list[early_eos[0] + 1:]
			):
				end_pos = early_eos[0] + 1  # Include the stop token itself
			else:
				# No EOS found, use all non-padding tokens
				non_pad = [i for i, t in enumerate(tokens_list) if t != self.pad_token_id]
				end_pos = non_pad[-1] + 1 if non_pad else len(tokens_list)

		# Decode tokens up to end position
		return self.tokenizer.decode(tokens_list[:end_pos], skip_special_tokens=(not self.detokenization_include_special_tokens))

	# ============ Phase Configuration ============

	@staticmethod
	def _weight_copy_task_fingerprint(weight_copy_task) -> tuple:
		"""Immutable identity of an H2D weight-copy schedule.

		Both the module types and the per-type ORDER matter: the copy engine
		drains each type's list front to front and the consumer blocks on the
		head, so two tasks are interchangeable only if their lists are equal.
		"""
		return tuple(
			(str(module_type), tuple(str(name) for name in names))
			for module_type, names in sorted((weight_copy_task or {}).items())
		)

	def _uninstall_replica_transport(self) -> None:
		"""Tear the replica plan down in the spec v4 order (4.5).

		The producer is already stopped by every caller. The group barrier
		orders every member's last pull before any member drops its imports
		or rebuilds its ring; a group of one passes it trivially.
		"""
		if not getattr(self, "_replica_plan_installed", False):
			return
		# The phase's transport counters, before they are lost with the plan.
		# Zero replica_pulled with a plan installed means the pull path never
		# ran — that is a finding, never a pass.
		status = self.core_engine.weight_stream_status()
		by_type = {
			module_type: {
				"copied": entry.get("copied", 0),
				"replica_pulled": entry.get("replica_pulled", 0),
			}
			for module_type, entry in status.get("by_type", {}).items()
		}
		logging.info(
			"[REPLICA] uninstall rank=%d counters=%s producer_seconds=%s",
			self.rank,
			by_type,
			status.get("producer_seconds"),
		)
		dist.barrier()
		self.core_engine.uninstall_replica_plan()
		self._replica_plan_installed = False

	def _install_cross_node_broadcast_plan(self) -> None:
		"""Declare this member's cross-node transport plan (replica seam S3).

		Runs on the streamed hierarchical path only: it derives the member's
		cross-node group, record kinds and frame-ordered broadcast plan from
		the installed weight-copy task and keeps them on the worker, where the
		producer binding (engine side, validated on the node) picks them up.
		The seam is the only cross-node payload transport (S4): a streamed
		hierarchical multi-node member that cannot derive a plan fails the
		launch instead of falling back to a model-layer path.
		"""
		self._cross_node_broadcast_plan = None
		transport = getattr(
			self.parallel_manager, "_distributed_weight_transport", None
		)
		if transport != "hierarchical_gdr":
			return
		if self.world_size % self.local_world_size:
			logging.info(
				"[XREPLICA] no cross-node plan: world %d is not a whole "
				"number of %d-rank nodes", self.world_size,
				self.local_world_size,
			)
			return
		num_nodes = self.world_size // self.local_world_size
		if num_nodes < 2:
			return
		from batchgen.weight_replica_transport import build_cross_node_plan

		try:
			plan = build_cross_node_plan(
				self.weight_copy_task,
				num_nodes=num_nodes,
				local_world=self.local_world_size,
				rank=self.rank,
				num_experts=int(self.parallel_manager.num_experts),
			)
		except ValueError as error:
			raise RuntimeError(
				"hierarchical_gdr requires a cross-node seam plan; "
				f"derivation failed: {error}"
			) from error
		self._cross_node_broadcast_plan = plan
		if self.rank == plan.group.source_root or self.local_rank == 0:
			logging.info(
				"[XREPLICA] cross-node plan: slot=%d group=%s source_root=%d "
				"frames=%d cross_records=%d",
				plan.group.local_slot, list(plan.group.ranks),
				plan.group.source_root, len(plan.broadcast.frames),
				sum(1 for kind in plan.kinds.values()
					if kind == "CrossReplica"),
			)

	def _start_cross_comm_thread(self) -> None:
		"""Bind the engine-bound cross-node transport to the K3 layer (S3b).

		The NCCL collective of each frame is issued by the layer at its
		deterministic launch point (the model thread's gate, see
		``StreamedSP8LayerBuffer.seam_broadcaster``), never from a free-running
		thread: ``NCCL_LAUNCH_ORDER_IMPLICIT`` turns each GPU's host launch
		order into completion edges, so a cross-node launch issued out of that
		order deadlocks against the TP8 collectives. This thread only waits
		for each launched frame's CUDA event and feeds the engine: receiver
		completions through the mailbox, and the source reclaim gate.
		"""
		import queue as _queue

		from batchgen.moe.streamed_sp8_mxfp4 import StreamedSP8LayerBuffer
		from batchgen.weight_replica_group import derive_frame_plan

		plan = self._cross_node_broadcast_plan
		group, root, is_source = self.parallel_manager.cross_seam_transport()
		frame_plan = derive_frame_plan(self.weight_copy_task)
		if plan is None or group is None or frame_plan is None:
			raise RuntimeError(
				"seam broadcaster needs a declared plan, a cross group and a "
				"frame plan"
			)
		layer_position = {
			int(layer): position
			for position, layer in enumerate(frame_plan.layer_sequence)
		}
		layers_per_pass = len(frame_plan.layer_sequence)
		expected = {
			frame.frame % layers_per_pass: len(frame.records)
			for frame in plan.broadcast.frames
		}
		engine = self.core_engine
		rank = self.rank
		comm_stream = torch.cuda.Stream(device=self.local_rank)
		done = _queue.Queue()
		stop_event = threading.Event()

		class _SeamBroadcaster:
			"""Issue one frame's cross-node collective at the layer's gate."""

			def __init__(self):
				self.last_flat = None

			def _next_flat(self, position: int) -> int:
				if self.last_flat is None:
					return position
				last = self.last_flat % layers_per_pass
				step = position - last
				if step <= 0:
					step += layers_per_pass
				return self.last_flat + step

			def enqueue(self, layer_idx: int) -> None:
				position = layer_position.get(int(layer_idx))
				if position is None or position not in expected:
					raise RuntimeError(
						f"Rank {rank}: layer {layer_idx} has no cross-node frame"
					)
				flat = self._next_flat(position)
				want = expected[position]
				staged = engine.replica_cross_wait_staged(
					flat, want, int(PREFETCH_TIMEOUT_MS)
				)
				if len(staged) < want:
					raise RuntimeError(
						f"Rank {rank}: frame {flat} (layer {layer_idx}) staged "
						f"{len(staged)}/{want} records before the launch timeout"
					)
				staged = sorted(staged)
				# The collective runs on the process group's own internal
				# stream; an event recorded on the ambient stream completes
				# immediately and does NOT cover the NCCL work, so completion
				# is tracked through the Work handles the group returns.
				# One NCCL group per frame: the frame's records x tensors are
				# issued as a single coalesced launch. Issued one by one, these
				# per-record messages serialize on the stream and stay far
				# below large-message RDMA bandwidth, so receivers stall on
				# ring landings. The whole frame is ring-resident (two frames
				# of slots), so completing it as one unit cannot starve the
				# producer.
				records = []
				with torch.cuda.stream(comm_stream):
					with dist._coalescing_manager(
						group=group, device=comm_stream.device, async_ops=True,
					) as coalesced:
						for _index, mtype, mname, _source in staged:
							# Resolve by the record's (frame, index) key: a
							# (type, name) scan can land on another in-flight
							# frame's slot (name recurs across passes).
							views = engine.replica_cross_slot_views(flat, _index)
							for tensor_name in sorted(views):
								dist.broadcast(
									views[tensor_name], root,
									group=group, async_op=True,
								)
							records.append(_index)
				self.last_flat = flat
				done.put((flat, list(coalesced.works), records))

		PREFETCH_TIMEOUT_MS = 300_000

		def _complete() -> None:
			while not stop_event.is_set():
				try:
					flat, works, records = done.get(timeout=1.0)
				except _queue.Empty:
					continue
				try:
					# The frame's coalesced group completes as one unit; every
					# record is then released (source) or reported landed
					# (receiver) through the same per-record seam calls.
					for work in works:
						while not work.is_completed():
							if stop_event.is_set():
								return
							time.sleep(0.001)
					for record_index in records:
						if is_source:
							engine.replica_cross_source_done(
								flat, record_index
							)
						else:
							engine.replica_cross_complete(flat, record_index)
					engine.replica_cross_frame_done(flat)
				except RuntimeError as error:
					if stop_event.is_set():
						return
					logging.error(
						"[XREPLICA] rank %d completion of frame %d failed: %s",
						rank, flat, error,
					)
					return

		StreamedSP8LayerBuffer.seam_broadcaster = _SeamBroadcaster()
		thread = threading.Thread(
			target=_complete, name="xreplica-complete", daemon=True
		)
		thread.start()
		self._cross_comm_stop = stop_event
		self._cross_comm_thread = thread
		if is_source or self.local_rank == 0:
			logging.info(
				"[XREPLICA] seam broadcaster bound: source=%s root=%d "
				"frames/pass=%d (launch at the layer gate)",
				is_source, root, len(expected),
			)

	def _stop_cross_comm_thread(self) -> None:
		from batchgen.moe.streamed_sp8_mxfp4 import StreamedSP8LayerBuffer

		StreamedSP8LayerBuffer.seam_broadcaster = None
		stop_event = getattr(self, "_cross_comm_stop", None)
		thread = getattr(self, "_cross_comm_thread", None)
		if stop_event is None or thread is None:
			return
		stop_event.set()
		thread.join(timeout=10.0)
		if thread.is_alive():
			logging.warning(
				"[XREPLICA] comm thread did not stop within 10 s"
			)
		self._cross_comm_stop = None
		self._cross_comm_thread = None

	def _install_replica_transport(self) -> None:
		# The engine reads a frozen context and returns what to bind (D1):
		# this delegator resolves the worker-computed values into the
		# context and performs the binds the install reports back.
		from batchgen.worker.replica_transport_engine import (
			ReplicaTransportContext,
			_install_replica_transport,
		)

		ctx = ReplicaTransportContext(
			rank=self.rank,
			world_size=self.world_size,
			local_rank=self.local_rank,
			local_world_size=self.local_world_size,
			parallel_manager=self.parallel_manager,
			daemon_weight_source=bool(
				getattr(self.args, "distributed_weight_config", None)
			),
			cross_node_broadcast_plan=getattr(
				self, "_cross_node_broadcast_plan", None
			),
			weight_copy_task=self.weight_copy_task,
			weight_copy_fingerprint=str(
				self._weight_copy_task_fingerprint(
					{
						module_type: sorted(names)
						for module_type, names in (
							self.weight_copy_task or {}
						).items()
					}
				)
			),
			core_engine=self.core_engine,
			num_prefill_module_buffer=(
				self.engine_config.GPU_Buffer_Config
				.num_prefill_module_buffer
			),
			replica_block_cache=self._replica_block_cache,
			shm_prefix=self._query_book_shm_prefix,
		)
		outcome = _install_replica_transport(
			ctx, exchange=self._exchange_node_memfd_identity
		)
		if outcome.staggered_weight_copy_task is not None:
			self.weight_copy_task = outcome.staggered_weight_copy_task
		if outcome.replica_plan_installed:
			self._replica_plan_installed = True

	def _install_prefill_weight_copy_pipeline(self, k3_prefill_profile: bool) -> None:
		"""Point the H2D copy engine at the prefill weight-copy schedule.

		Requires ``self.weight_copy_task`` from the configure_prefill that just
		ran. Shared by the pre-readiness Kimi-K3 startup and by every per-batch
		prefill config, so the install rules live in one place no matter which
		caller runs first.

		Every install restarts the schedule at its head. That is where the last
		weight pass of the previous phase parked the producer, and the node
		daemon's schedule is cyclic, so no transport carries a cursor or a slot
		across the phase boundary.
		"""
		streamed_sp8 = (
			hasattr(self.parallel_manager, "prefill_uses_streamed_sp8")
			and self.parallel_manager.prefill_uses_streamed_sp8()
		)
		# Resident decode leaves a streamed-SP8 ring in its prefill layout, so
		# only the first streamed-SP8 install allocates it.
		sp8_reentry = streamed_sp8 and self._streamed_sp8_h2d_installed
		self._weight_passes.close()
		self.core_engine.stop_h2d_worker()
		self._stop_cross_comm_thread()
		self._uninstall_replica_transport()
		fingerprint = self._weight_copy_task_fingerprint(self.weight_copy_task)
		if sp8_reentry:
			# configure_prefill rebuilt the task from scratch, but the
			# distributed transport still serves the first install's schedule.
			if fingerprint != self._streamed_sp8_weight_copy_fingerprint:
				raise RuntimeError(
					f"Rank {self.rank}: streamed-SP8 weight-copy schedule "
					"changed after the H2D pipeline was installed; the "
					"distributed weight schedule no longer matches the rebuilt task"
				)
		if not sp8_reentry:
			self.core_engine.reset_prefill_buffer()
		self.core_engine.reset_weight_stream_profile(k3_prefill_profile)
		if streamed_sp8 or k3_prefill_profile:
			from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
				KimiK3MXFP4ExpertWrapper,
			)
			KimiK3MXFP4ExpertWrapper.reset_prefill_profile(k3_prefill_profile)
			from batchgen.moe.streamed_sp8_mxfp4 import (
				StreamedSP8MXFP4MoELayer,
			)
			StreamedSP8MXFP4MoELayer.reset_prefill_profile(k3_prefill_profile)
		self.core_engine.set_weight_copy_queue(self.weight_copy_task)
		if not streamed_sp8 and any(self.weight_copy_task.values()):
			self._install_replica_transport()
		if streamed_sp8 and any(self.weight_copy_task.values()):
			self._install_cross_node_broadcast_plan()
			if (
				self._cross_node_broadcast_plan is not None
				and getattr(
					self.parallel_manager, "cross_seam_enabled", None
				) is not None
				and self.parallel_manager.cross_seam_enabled()
			):
				# Replica seam S3b: the engine owns the record state machine
				# (CrossReplica kinds from the plan) and the comm thread owns
				# the payload collective; the layer runs the uniform
				# single-node ingress (PSM passed it cross_group=None).
				self._install_replica_transport()
				if self._replica_plan_installed:
					self.core_engine.replica_cross_enable()
					self._start_cross_comm_thread()
		if any(self.weight_copy_task.values()):
			self.core_engine.start_h2d_worker()
		self._streamed_sp8_h2d_installed = streamed_sp8
		self._streamed_sp8_weight_copy_fingerprint = (
			fingerprint if streamed_sp8 else None
		)

	def _assert_phase_switch_clean(
		self, direction: str, *, reused: bool
	) -> None:
		"""Fail loud when a phase switch left the other phase's state behind.

		Checks worker-owned switch state only, which is what this module can
		observe cheaply and deterministically:

		* ``prefill_to_decode`` — the prefill routed-expert weight ring must
		  have been released BEFORE the decode model was built. It used to stay
		  mapped through the whole decode configure, so the switch ran at the
		  tightest free-HBM point of the batch; that is a cleanup bug, not a
		  design choice, so it fails the switch instead of degrading it.
		* ``decode_to_prefill`` — the decode-only graph state must be gone.
		  A stale manager or captured segment keeps Python references to the
		  decode model and its static KV buffers alive, so they survive
		  empty_cache() and the next prefill runs with that memory still held.

		Raises RuntimeError; there is no degraded mode. A violated invariant
		means the next phase runs with the previous phase's HBM still mapped,
		which shows up later as an unrelated OOM or a silent capacity loss.
		"""
		if direction == "prefill_to_decode":
			if reused:
				pm = self.parallel_manager
				if not getattr(pm, "decode_experts_resident", False):
					raise RuntimeError(
						f"Rank {self.rank}: prefill->decode switch activated a "
						"reused decode instance whose routed experts are not "
						"mapped; a graph replay would read unmapped memory"
					)
				self._assert_kv_region_mapped("prefill->decode")
				self._assert_decode_graph_state_kept("prefill->decode")
				self._assert_decode_attention_weights_registered()
			return
		if direction == "decode_to_prefill":
			if reused:
				# Partly inverted on the reuse path, deliberately: the decode
				# graphs are supposed to outlive this switch (tearing them down
				# is what forces the recapture this lifecycle exists to remove),
				# while the two large memory classes — the KV pool and the
				# routed experts — give their physical pages back to the
				# prefill phase at addresses those same graphs baked.
				self._assert_decode_graph_state_kept("decode->prefill")
				self._assert_kv_region_released("decode->prefill")
				pm = self.parallel_manager
				if getattr(pm, "decode_experts_resident", False):
					raise RuntimeError(
						f"Rank {self.rank}: decode->prefill switch left the decode "
						"routed experts mapped; prefill needs that memory back"
					)
				return
			leftovers = [
				name
				for name in (
					"cuda_graph_manager",
					"whole_model_segment",
				)
				if getattr(self._graph, name, None) is not None
			]
			if leftovers:
				raise RuntimeError(
					f"Rank {self.rank}: decode->prefill switch left decode-only GPU "
					f"state mapped: {', '.join(leftovers)} still set; their Python "
					"references keep the decode model and captured static buffers "
					"alive across the prefill phase"
				)
			return
		raise ValueError(f"unknown phase-switch direction {direction!r}")

	def _read_phase_k3_prefill_profile(self):
		return self._phase_k3_prefill_profile

	def _read_phase_prefill_debug(self):
		return self._phase_prefill_debug

	def _desired_phase_key(
	    self, phase: str, *, wave_uuids: Tuple[str, ...] = (),
	) -> PhaseKey:
		"""Resolve the compatibility key for the next phase entry.

		Every key carries the server's prefill MoE mode; only the profile
		overrides a wave's batch debug flags select differ between waves.

		``wave_uuids`` is the prefill wave this key is requested for, handed
		directly by the caller (direct value handoff, never a shared worker
		attribute); it must be the wave ``_begin_prefill_wave`` resolved.
		A decode key is wave-independent and ignores it.
		"""
		if phase == "decode":
			# The decode key carries the server's prefill MoE mode, the same
			# value every prefill key carries, so the decode key and the live
			# prefill key always compare equal on the mode field. Deriving it
			# from the one server constant (not a per-entry record, not a
			# manager attribute committed only on a rebuild) means no entry
			# order — builder-made, resumed, or decode-first startup — can
			# read None and turn a resumable exit into RETIRE.
			return PhaseKey(
				"decode",
				self._server_prefill_moe_mode(),
				getattr(self, "_phase_profile_overrides", ()),
			)
		if phase != "prefill":
			raise ValueError(f"unsupported phase {phase!r}")

		wave_uuids = tuple(wave_uuids)
		if wave_uuids != getattr(self, "_prefill_wave_uuids", None):
			raise RuntimeError(
				f"Rank {self.rank}: prefill phase key requested for "
				f"{len(wave_uuids)} sequences that _begin_prefill_wave did not "
				"resolve; a wave's debug flags are resolved once, from all of "
				"its sequences, before any planner reads them"
			)
		prefill_debug = self._prefill_wave_debug
		k3_prefill_profile = self._debug_flag_enabled(
			prefill_debug.get("k3_prefill_profile")
		)
		self._weight_passes.end_delay_s = self._weight_pass_end_delay(
			prefill_debug.get("weight_pass_end_delay")
		)
		phase_state.bind_debug(AttnWrapperBase, batchgen_debug=prefill_debug or None)
		from batchgen.moe.streamed_sp8_mxfp4 import StreamedSP8MXFP4MoELayer
		StreamedSP8MXFP4MoELayer.verify_bytes_enabled = self._debug_flag_enabled(
			prefill_debug.get("k3_seam_verify_bytes")
		)
		self._phase_prefill_debug = prefill_debug
		self._phase_k3_prefill_profile = k3_prefill_profile
		self._phase_profile_overrides = (
			(("k3_prefill_profile", k3_prefill_profile),)
			if "k3_prefill_profile" in prefill_debug
			else ()
		)
		return PhaseKey(
			"prefill", self._server_prefill_moe_mode(), self._phase_profile_overrides
		)

	def _begin_prefill_wave(self, prefill_uuids: List[str]) -> None:
		"""Resolve a prefill wave's batch debug flags, once.

		Resolved from ALL of the wave's sequences on every rank, before rank
		placement, the prefix-pool plan and the phase key read them, so a
		group that serves only some of the wave never re-derives different
		flags from its subset. ``_desired_phase_key`` refuses a wave that was
		not resolved here.
		"""
		self._adopt_debug_state("prefill")
		self._prefill_wave_uuids = tuple(prefill_uuids)
		self._prefill_wave_debug = self._debug_values() or {}
		# What the wave's planners and probes read; the phase key re-binds the
		# same value when it is resolved.
		self._phase_prefill_debug = self._prefill_wave_debug

	def _server_prefill_moe_mode(self) -> Optional[str]:
		"""The prefill MoE mode every wave of this server runs in.

		Read once from the parallel manager and kept for the process: prefill
		parallelism never changes inside a server, and no batch or debug flag
		changes it (a request cannot carry debug switches at all). The server
		chooses it at start with ``--prefill-moe-mode``, else the model's
		default. Prefill MoE modes are a manager capability declared by the
		pair ``default_prefill_moe_mode`` / ``set_prefill_moe_mode``; a manager
		without it has no mode (None) and one that declares half of it is
		refused by name.
		"""
		resolved = getattr(self, "_server_prefill_moe_mode_resolved", None)
		if resolved is None:
			manager = self.parallel_manager
			declares = (
				hasattr(manager, "default_prefill_moe_mode"),
				hasattr(manager, "set_prefill_moe_mode"),
			)
			if declares[0] != declares[1]:
				raise RuntimeError(
					f"{type(manager).__name__} declares only one of "
					"default_prefill_moe_mode / set_prefill_moe_mode; the "
					"prefill MoE mode capability needs both"
				)
			requested = getattr(
				getattr(self, "args", None), "prefill_moe_mode", None
			)
			if requested is not None and not declares[0]:
				raise ValueError(
					f"--prefill-moe-mode {requested} is set but "
					f"{type(manager).__name__} has no prefill MoE modes"
				)
			# The manager reads the server option from its engine config
			# and returns it as its default when one was given.
			mode = manager.default_prefill_moe_mode() if declares[0] else None
			if requested is not None and mode != requested:
				raise RuntimeError(
					f"{type(manager).__name__} resolved prefill MoE mode "
					f"{mode!r}, but the server was started with "
					f"--prefill-moe-mode {requested}"
				)
			resolved = (mode,)
			self._server_prefill_moe_mode_resolved = resolved
			logging.info(
				"Rank %s: server prefill MoE mode is %s for every wave",
				self.rank,
				mode,
			)
		return resolved[0]

	def _server_prefill_token_cap(self) -> int:
		"""Per-micro-batch prefill token cap of every wave of this server.

		One value for the server's lifetime, because the prefill MoE mode is:
		receipt-time placement, the wave's prefix-pool plan and the live
		prefill all read it and so score and split a sequence identically.
		"""
		from batchgen.config.config import prefill_token_cap_for_mode

		return prefill_token_cap_for_mode(
			self.engine_config.Module_Batching_Config,
			self._server_prefill_moe_mode(),
		)

	def _require_server_prefill_moe_mode(self, desired: PhaseKey) -> None:
		"""Every phase entry carries the server's prefill MoE mode.

		The mode is chosen once at server start and is part of every PhaseKey
		only so that keys compare whole; a key carrying another mode would
		enter an instance this server was not started to run.
		"""
		server_mode = self._server_prefill_moe_mode()
		if desired.prefill_moe_mode != server_mode:
			raise RuntimeError(
				f"Rank {self.rank}: phase_enter({desired!r}) carries prefill MoE "
				f"mode {desired.prefill_moe_mode!r}, but this server runs "
				f"{server_mode!r} for its lifetime; the mode is chosen once at "
				"start (--prefill-moe-mode) and no wave changes it"
			)

	def _verify_manager_phase_contract(self) -> None:
		"""Refuse service when the active manager misses a required hook."""
		# D5: read-only check over a declared input (raise semantics
		# unchanged).
		verify_manager_phase_contract(parallel_manager=self.parallel_manager)

	def _phase_exit_mode(self, live: PhaseKey, desired: PhaseKey) -> ExitMode:
		"""SUSPEND only when the outgoing instance can be resumed as is.

		The outgoing instance is resumable only when its key fields equal the
		incoming key's (the next entry of its phase derives its key from this
		wave). Otherwise the transition RETIREs, and
		``_retire_kept_phase_instances`` retires every kept instance with it,
		so every instance a SUSPEND leaves kept shares the live key's fields;
		``_require_resumable_instance`` refuses any other by name.
		"""
		key_fields_unchanged = (
			live.prefill_moe_mode == desired.prefill_moe_mode
			and live.profile_overrides == desired.profile_overrides
		)
		if key_fields_unchanged and self.parallel_manager.holds_instance(live.phase):
			return ExitMode.SUSPEND
		return ExitMode.RETIRE

	def _retire_kept_phase_instances(self, live: PhaseKey) -> None:
		"""After ``phase_exit(live, RETIRE)``, retire every other kept instance.

		RETIRE is followed by ``deep_free_model_memory``: an instance kept past
		it would reference a model the worker freed (Kimi-K3 serves both phases
		from one model) or carry state built for a key no later entry asks for.
		Each kept instance is retired under the key it was entered with.
		"""
		manager = self.parallel_manager
		self._kept_phase_keys.pop(live.phase, None)
		if manager.holds_instance(live.phase):
			raise RuntimeError(
				f"Rank {self.rank}: {type(manager).__name__}.phase_exit"
				f"({live!r}, RETIRE) still holds a {live.phase} instance"
			)
		for phase in PHASES:
			kept = self._kept_phase_keys.get(phase)
			if not manager.holds_instance(phase):
				self._kept_phase_keys.pop(phase, None)
				continue
			if kept is None:
				raise RuntimeError(
					f"Rank {self.rank}: {type(manager).__name__} holds a {phase} "
					"instance the worker never entered"
				)
			# The record goes only after the exit succeeded: an exit that
			# raises leaves the manager holding the instance, and the worker
			# must still know under which key.
			manager.phase_exit(kept, ExitMode.RETIRE)
			if manager.holds_instance(phase):
				raise RuntimeError(
					f"Rank {self.rank}: {type(manager).__name__}.phase_exit"
					f"({kept!r}, RETIRE) still holds a {phase} instance"
				)
			self._kept_phase_keys.pop(phase, None)

	def _require_resumable_instance(self, desired: PhaseKey) -> None:
		"""A kept instance is resumed only under the key it was entered with."""
		manager = self.parallel_manager
		if not manager.holds_instance(desired.phase):
			return
		kept = self._kept_phase_keys.get(desired.phase)
		if kept != desired:
			raise RuntimeError(
				f"Rank {self.rank}: entering {desired!r} would resume the "
				f"{desired.phase} instance kept under {kept!r}; an instance is "
				"resumed only under its own key and is retired otherwise"
			)

	def _prepare_phase_exit(self, live: PhaseKey, desired: PhaseKey) -> None:
		"""Stop worker-owned consumers before the manager exit hook."""
		self._weight_passes.close()
		self.core_engine.stop_h2d_worker()
		self.core_engine.clear_kv_copy_queue()
		self._uninstall_replica_transport()
		if live.phase == "prefill" and desired.phase == "decode":
			if not self._streamed_sp8_h2d_installed:
				self.core_engine.reset_decoding_buffer()

	def _release_suspended_decode_kv_pool(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVPoolContext
		ctx = GPUKVPoolContext(
			rank=self.rank, gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
			gpu_kv_cache_size_gb=self.gpu_kv_cache_size_gb,
		)
		return engine._release_suspended_decode_kv_pool(
			ctx,
			_assert_kv_pool_addresses_are_fixed=self._assert_kv_pool_addresses_are_fixed,
			_destroy_gpu_paged_kv_cache=self._destroy_gpu_paged_kv_cache,
		)

	def _transition_phase(
		self, desired: PhaseKey, *, comm=None, max_num_seq: int | None = None
	) -> tuple[bool, bool]:
		"""Run one worker phase transition and return (changed, resumed).

		Invariants: every entered key carries the server's prefill MoE mode,
		checked before the live phase is left, so only profile overrides can
		change the key between waves. A kept phase instance is resumed only
		under the PhaseKey it was entered with, and a RETIRE leaves no kept
		instance behind, so no instance outlives the model
		``deep_free_model_memory`` drops. Once the outgoing phase has exited
		nothing is live, so a failed entry leaves ``_live_phase_key`` None and
		the next transition only enters.
		"""
		live = self._live_phase_key
		if live == desired:
			return False, False
		self._require_server_prefill_moe_mode(desired)
		manager = self.parallel_manager
		if live is not None:
			exit_mode = self._phase_exit_mode(live, desired)
			self._prepare_phase_exit(live, desired)
			if live.phase == "decode":
				if exit_mode is ExitMode.RETIRE:
					self._destroy_gpu_paged_kv_cache()
				elif self._persistent_phase_enabled():
					self._destroy_gpu_paged_kv_cache(keep_buffers=True)
				else:
					# KV pages go before the manager's exit, and that order is
					# safe: _release_fixed_address_pool synchronizes the device
					# before unmapping, so no replay is in flight, and between
					# here and phase_exit nothing launches GPU work. What phase_exit
					# then drops (K3: the decode graph and resident shard via
					# _retire_resident_ep_decode; GLM: the expert arena) is host
					# bookkeeping, graph-exec destruction or an unmap, none of
					# which reads the pool. A kept graph replays only after
					# _remap_reused_kv_pool maps the pool back.
					self._release_suspended_decode_kv_pool()
			manager.phase_exit(live, exit_mode)
			if exit_mode is ExitMode.RETIRE:
				self._retire_kept_phase_instances(live)
				if live.phase != "decode":
					self._destroy_gpu_paged_kv_cache()
				self.deep_free_model_memory()
			self._live_phase_key = None
		self._require_resumable_instance(desired)
		# A decode entry resumes exactly when the manager still holds a decode
		# instance after the outgoing phase has exited (a RETIRE retires every
		# kept instance, so after one nothing is held): that is the instance
		# phase_enter activates.
		resumed = (
			desired.phase == "decode"
			and manager.holds_instance("decode")
		)
		if desired.phase == "decode":
			self.init_nvshmem()
		elif hasattr(manager, "set_comm"):
			manager.set_comm(self.comm)
		self.model, self.weight_copy_task = manager.phase_enter(
			desired,
			PhaseEnterContext(comm=comm, max_num_seq=max_num_seq),
		)
		self._live_phase_key = desired
		if manager.holds_instance(desired.phase):
			self._kept_phase_keys[desired.phase] = desired
		else:
			self._kept_phase_keys.pop(desired.phase, None)
		return True, resumed

	def _log_prefill_entry_hbm(self, when: str) -> None:
		# D2: the engine never receives the worker; it reads the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._log_prefill_entry_hbm(
			self._decode_phase_context(),
			when,
		)

	def _config_prefill_for_batch(self, prefill_uuids: List[str]) -> None:
		# Resolve explicit state values, live readers, and bound operations.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		# The engine never reaches into the worker for the cap: the delegator
		# resolves the server mode's one cap and hands it over explicitly.
		return engine._config_prefill_for_batch(
			prefill_uuids,
			token_cap=self._server_prefill_token_cap(),
			attn_group_size=self._prefill_attn_tp_size(),
			live_phase_key=self._live_phase_key,
			pending_kv_append_tasks=getattr(self, "_pending_kv_append_tasks", ()),
			phase_k3_prefill_profile=self._read_phase_k3_prefill_profile,
			phase_prefill_debug=self._read_phase_prefill_debug,
			prefix=self._prefix,
			traj=self._traj,
			uuid_to_local_map=self._uuid_to_local_map,
			enable_prefix_cache=self.enable_prefix_cache,
			global_batch=self.global_batch,
			local_rank=self.local_rank,
			parallel_manager=self.parallel_manager,
			query_book=self.query_book,
			rank=self.rank,
			torch_device=self.torch_device,
			world_size=self.world_size,
			assign_decode_dp_groups=self._assign_decode_dp_groups,
			bind_local_sequence_to_query_book=self._bind_local_sequence_to_query_book,
			check_local_binding_matches_group=self._check_local_binding_matches_group,
			desired_phase_key=self._desired_phase_key,
			install_prefill_weight_copy_pipeline=self._install_prefill_weight_copy_pipeline,
			log_phase_memory_ledger=self._log_phase_memory_ledger,
			log_prefill_entry_hbm=self._log_prefill_entry_hbm,
			measure_prefill_prefix_kv_budget=self._measure_prefill_prefix_kv_budget,
			mirror_group_host_kv=self._mirror_group_host_kv,
			owns_local_sequence=self._owns_local_sequence,
			persistent_phase_enabled=self._persistent_phase_enabled,
			request_phase_instance_reuse=self._request_phase_instance_reuse,
			sync_prefill_moe_rank_counts=self._sync_prefill_moe_rank_counts,
			trajectory_commit_requested=self._trajectory_commit_requested,
			trajectory_slot=self._trajectory_slot,
			transition_phase=self._transition_phase,
			wait_pending_kv_append_tasks=self._wait_pending_kv_append_tasks,
			set_phase=self.set_phase,
		)

	def _load_decode_model(self, comm=None) -> None:
		"""
		Load model for decoding phase. Must be called ONCE at the start of decode phase,
		BEFORE batch selection, so we know actual GPU KV capacity.

		Uses unified configure_decoding() which handles all scenarios:
		- Multi-node (world_size > 8): all experts persistent
		- Single-node with EP offloading: partial persistence based on offloading_ratio
		- Single-node without offloading: all experts persistent

		The per-rank buffer width is always the decode width
		(``_max_decode_rank_bsz``), the single source every decode configure
		and the decode admission cap (``_decode_padding_bsz``) derive from.

		Args:
			comm: NCCL communicator for distributed MoE forward.
		"""
		desired_key = self._desired_phase_key("decode")
		self._request_phase_instance_reuse()
		padding_bsz = self._max_decode_rank_bsz()
		self._check_decode_width_within_graph_buckets(padding_bsz)
		phase_changed, resumed = self._transition_phase(
			desired_key, comm=comm, max_num_seq=padding_bsz
		)
		if not phase_changed:
			return
		if resumed:
			self._remap_reused_kv_pool()
		else:
			self._log_phase_memory_ledger("after_configure_decoding")
			self._decode_padding_bsz = padding_bsz
		self._assert_phase_switch_clean(
			"prefill_to_decode", reused=resumed
		)
		self.set_phase("decode")
		self._install_decode_weight_copy_queue()
		if self.rank == 0:
			logging.info(
				"[DECODE] %s",
				"Reused decode instance activated" if resumed else "Model loaded for decoding phase",
			)
			if not resumed:
				self._log_decode_parameter_residency()

	def _install_decode_weight_copy_queue(self) -> None:
		"""Point the stopped H2D copy engine at the decode weight-copy schedule.

		Only a rank that offloads part of its routed experts has one. Every
		other rank installs an empty schedule, which also uninstalls the prefill
		lists, so its decode forwards arm no weight pass. Shared by the first
		decode build, by every later activation of a reused instance, whose task
		is the one its build produced, and by the persistent-phase activation.
		"""
		task = {}
		if self.weight_copy_task.get("routed_expert"):
			if self._streamed_sp8_h2d_installed:
				raise RuntimeError(
					f"Rank {self.rank}: streamed decode cannot replace an "
					"installed streamed-SP8 prefill pipeline; use resident-EP "
					"decode so the distributed weight schedule stays aligned"
				)
			task = self.weight_copy_task
		self.core_engine.set_weight_copy_queue(task)
		# Only start the H2D worker if there are experts to offload.
		if any(task.values()):
			self.core_engine.start_h2d_worker()

	def _max_decode_rank_bsz(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import DecodeRankBszContext
		ctx = DecodeRankBszContext(
			engine_config=self.engine_config,
			args=getattr(self, "args", None),
		)
		return engine._max_decode_rank_bsz(
			ctx,
			_decode_attn_tp_size=self._decode_attn_tp_size,
			_whole_model_decode_graphs_requested=self._whole_model_decode_graphs_requested,
		)

	def _manager_decode_graphs_persist(self) -> bool:
		"""Whether the strategy manager's kept decode instance owns decode
		graphs that persist across a SUSPEND.

		Such a manager captures its own ladder (``prewarm_decode_graphs``)
		instead of the worker's whole-model graphs, and replays it for the
		rest of the process, so the capture belongs before readiness exactly
		as a whole-model capture does. A manager without the property (every
		rebuild-per-configure lifecycle) answers False and nothing changes
		for it.
		"""
		return bool(getattr(
			self.parallel_manager, "decode_graphs_persist_across_suspend", False
		))

	def _whole_model_decode_graphs_requested(self) -> bool:
		"""Whether this deployment requests whole-model decode graphs: GLM-5
		whole-model, GPT-OSS-120B or Kimi K2.5 under ``--enable-cuda-graph``.
		Eager deployments answer False, and nothing that keys on this
		predicate changes for them."""
		args = getattr(self, "args", None)
		if args is None or getattr(args, "disable_cuda_graphs", False):
			return False
		model_name = getattr(self, "model_name", None)
		if (
			"glm" in (model_name or "").lower()
			and self._glm5_whole_model_graph_requested_for_current_batch()
		):
			return True
		return cli_enables_whole_model_graph(
			model_name,
			enable_cuda_graph=getattr(args, "enable_cuda_graph", False),
		)

	def _decode_graph_bucket_sizes(self) -> list:
		"""The decode graph bucket ladder: the configured ladder with its top
		raised to the per-rank decode width (``_max_decode_rank_bsz``) when
		the width is wider, and the width itself always a bucket."""
		return decode_graph_bucket_sizes(
			int(self.args.cuda_graph_max_bucket_size),
			int(self.args.cuda_graph_num_buckets),
			self._max_decode_rank_bsz(),
		)

	def _decode_graph_top_bucket(self) -> Optional[int]:
		"""Largest decode graph bucket when whole-model graphs are requested,
		else None."""
		if not self._whole_model_decode_graphs_requested():
			return None
		return max(self._decode_graph_bucket_sizes())

	def _assert_decode_step_within_graph_buckets(self, max_rank_bsz: int) -> None:
		"""Decode-step invariant on a whole-model graph deployment: the step's
		globally-synced max per-rank batch fits the top bucket. The top is the
		captured ladder's when a graph is live, else the derived ladder's.
		Admission is bounded by the decode width the ladder covers, so a wider
		step is a regression; every rank sees the same width and raises
		together. Eager deployments return without a check."""
		bucketing = self._graph.whole_model_bucketing
		if (
			self._graph.whole_model_graph
			and self._graph.cuda_graph_manager is not None
			and bucketing is not None
		):
			top = int(max(bucketing.bucket_sizes))
		elif self._whole_model_decode_graphs_requested():
			top = int(max(self._decode_graph_bucket_sizes()))
		else:
			return
		if int(max_rank_bsz) <= top:
			return
		raise DecodeWidthExceedsGraphBucketError(
			f"Rank {self.rank}: decode step max per-rank batch {int(max_rank_bsz)} "
			"exceeds the largest whole-model decode graph bucket "
			f"{top} while decode admission is "
			f"bounded by the per-rank decode width {self._max_decode_rank_bsz()} "
			f"(admission cap _decode_padding_bsz="
			f"{getattr(self, '_decode_padding_bsz', None)}); refusing to run the "
			"step eager. Raise --cuda-graph-max-bucket-size to at least "
			f"{int(max_rank_bsz)} and report the admission path that exceeded "
			"the decode width."
		)

	def _check_decode_width_within_graph_buckets(self, decode_width: int) -> None:
		"""Configure-time invariant: on a deployment that requests whole-model
		decode graphs, the planned per-rank decode width fits the ladder that
		will be captured. Raises ``DecodeWidthExceedsGraphBucketError``;
		a no-op on eager deployments."""
		if not self._whole_model_decode_graphs_requested():
			return
		check_decode_width_within_buckets(
			decode_width, self._decode_graph_bucket_sizes()
		)

	def _log_decode_parameter_residency(self) -> None:
		# D2: the engine never receives the worker; the delegator resolves the
		# live decode model beside the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._log_decode_parameter_residency(
			self._decode_phase_context(),
			decode_model=getattr(self, "model", None),
		)

	def _remap_reused_kv_pool(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVPoolContext
		ctx = GPUKVPoolContext(
			rank=self.rank, gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
			_gpu_kv_pool_created=self._gpu_kv_pool_created,
		)
		return engine._remap_reused_kv_pool(
			ctx,
			_assert_kv_pool_addresses_are_fixed=self._assert_kv_pool_addresses_are_fixed,
		)

	def _assert_kv_pool_addresses_are_fixed(self, context: str) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVPoolContext
		ctx = GPUKVPoolContext(
			rank=self.rank, gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
		)
		return engine._assert_kv_pool_addresses_are_fixed(
			ctx,
			context,
		)

	def _assert_kv_region_mapped(self, context: str) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVPoolContext
		ctx = GPUKVPoolContext(
			rank=self.rank, gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
			_gpu_kv_pool_created=self._gpu_kv_pool_created,
		)
		return engine._assert_kv_region_mapped(
			ctx,
			context,
		)

	def _assert_kv_region_released(self, context: str) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVPoolContext
		ctx = GPUKVPoolContext(
			rank=self.rank, gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
		)
		return engine._assert_kv_region_released(
			ctx,
			context,
		)

	def _request_phase_instance_reuse(self) -> bool:
		"""Ask the strategy manager to keep this process's phase instances.

		Returns whether the request was made. The manager still decides whether
		it can honour it: a rank that streams part of its routed experts has no
		fixed-address stacks to unmap and remap, so it keeps its legacy loader and
		leaves ``decode_instance`` None, and ``holds_instance("decode")`` stays
		false for the rest of the run — that rank rebuilds each phase
		exactly as it did before.

		This is not a mode and not a flag. Every deployment that alternates
		prefill and decode runs through here; legacy non-pool serving, which never
		alternated, was removed from the server.
		``--persistent-phase-instances`` has its own gate and never reaches here.
		"""
		pm = self.parallel_manager
		if not hasattr(pm, "reuse_phase_instances") or not hasattr(
			pm, "activate_decoding"
		):
			return False
		pm.reuse_phase_instances = True
		return True


	def _decode_graph_state_present(self) -> bool:
		"""Whether any captured decode graph state is currently held."""
		return any(
			getattr(self._graph, name, None) is not None
			for name in (
				"cuda_graph_manager",
				"whole_model_segment",
			)
		)


	def _finish_decode_interval(self) -> None:
		"""End-of-interval cleanup for the decode model that just ran.

		The rebuild path unregisters the model's FP8 weight pointers and
		deep-frees it, because its next decode configure builds a new model.
		Persistent and reused instances are never rebuilt; they are switched
		back in and their captured graphs replayed. Running this cleanup on a
		reused instance nulled the graph manager, so the next activation
		re-entered capture, and nulled every attention wrapper's fused
		Q-A/KV-A pointers, which that capture requires.
		"""
		if self._persistent_phase_enabled() or self.parallel_manager.holds_instance("decode"):
			return
		self._unregister_fp8_weights()
		self.deep_free_model_memory()

	def _assert_decode_graph_state_kept(self, context: str) -> None:
		"""A reused instance's captured graphs outlive every phase switch."""
		if self._graph.decode_graph_captures > 0 and not (
			self._decode_graph_state_present()
		):
			raise RuntimeError(
				f"Rank {self.rank}: {context} switch tore down the captured "
				"decode graph state of a reused instance; it is captured once "
				"per process and must survive every phase switch"
			)

	def _assert_decode_graph_capture_allowed(self) -> None:
		"""Capture-once on the reuse lifecycle, for every decode graph path.

		The building switch captures a reused instance's graphs and every
		later activation replays them. Getting here again means their state
		was torn down; recapturing would hide that, and it needs model state
		(fused attention pointers, MoE pointer tables) a torn-down instance no
		longer has. The criticality probe's armed recapture is the one
		exception: it releases only the graph state, never the model state.
		"""
		if (
			self._graph.decode_graph_captures > 0
			and self.parallel_manager.holds_instance("decode")
			and not getattr(self, "_criticality_probe_recapture", False)
		):
			raise RuntimeError(
				f"Rank {self.rank}: decode graph capture requested again for a "
				"reused decode instance; its graphs are captured once per "
				"process and their state must survive every phase switch"
			)

	def _record_decode_graph_capture(self) -> None:
		"""Count one completed decode graph capture for the live decode owner."""
		self._graph.decode_graph_captures = self._graph.decode_graph_captures + 1
		post_readiness.record(
			post_readiness.GRAPH_CAPTURE,
			f"decode graph capture #{self._graph.decode_graph_captures}",
		)

	def _assert_decode_attention_weights_registered(self) -> None:
		"""A reused decode instance keeps its resident attention weights.

		The build registers them once; its graphs were captured against them,
		and an eager step or a capture reads the fused Q-A/KV-A pointers. Nothing
		on the reuse lifecycle may unregister them.
		"""
		missing = []
		for layer_idx, layer in enumerate(self.model.model.layers):
			wrapper = layer.self_attn
			if not getattr(wrapper, "persistent", False):
				continue
			if not hasattr(wrapper, "_fp8_qkv_a_proj"):
				continue
			if (
				wrapper._fp8_qkv_a_proj is None
				or getattr(wrapper, "_fp8_qkv_a_scale", None) is None
			):
				missing.append(layer_idx)
		if missing:
			raise RuntimeError(
				f"Rank {self.rank}: prefill->decode switch activated a reused "
				"decode instance whose fused Q-A/KV-A attention weights are "
				f"unregistered on {len(missing)} layer(s) (first {missing[:5]}); "
				"they must stay registered across the prefill phase"
			)

	def _persistent_phase_enabled(self) -> bool:
		"""True when --persistent-phase-instances keeps both phase instances."""
		if not getattr(self.args, "persistent_phase_instances", False):
			return False
		if self._traj.trajectory_book is None:
			raise RuntimeError(
				"--persistent-phase-instances requires the unified trajectory pool"
			)
		pm = self.parallel_manager
		if not hasattr(pm, "activate_decoding"):
			raise RuntimeError(
				f"--persistent-phase-instances is not supported by {type(pm).__name__}"
			)
		pm.persistent_phase_instances = True
		return True


	def _build_persistent_phase_instances(self) -> None:
		"""Build persistent phase instances and the decode pool before serving."""
		pm = self.parallel_manager
		if pm.decode_instance is not None:
			return
		start = time.perf_counter()
		if hasattr(pm, "set_comm"):
			pm.set_comm(self.comm)
		if hasattr(pm, "share_skeleton_on_device"):
			pm.share_skeleton_on_device()
		prefill_mode = self._server_prefill_moe_mode()
		prefill_key = PhaseKey("prefill", prefill_mode, ())
		self._phase_profile_overrides = ()
		if hasattr(pm, "set_prefill_moe_mode"):
			pm.set_prefill_moe_mode(prefill_mode)
		self._transition_phase(prefill_key)
		self.set_phase("prefill")
		self._install_prefill_weight_copy_pipeline(False)
		decode_key = self._desired_phase_key("decode")
		decode_width = self._max_decode_rank_bsz()
		self._check_decode_width_within_graph_buckets(decode_width)
		_, resumed = self._transition_phase(
			decode_key,
			comm=self.comm,
			max_num_seq=decode_width,
		)
		if resumed:
			self._remap_reused_kv_pool()
		self._assert_phase_switch_clean("prefill_to_decode", reused=resumed)
		self.set_phase("decode")
		self._install_decode_weight_copy_queue()
		self._decode_padding_bsz = decode_width
		self._init_gpu_kv_with_actual_size()
		capture = self._glm5_whole_model_graph_requested_for_current_batch()
		# The probe runs the capture exactly once whether or not it can
		# measure it, so capture behavior is unchanged by the probe. With no
		# graph to capture, a manager whose decode prewarm compiles kernels
		# still runs that prewarm here, before readiness.
		if capture:
			startup_work = self._capture_startup_decode_graphs
		elif self._manager_decode_prewarm_compiles_kernels():
			startup_work = self._prewarm_startup_decode_jit
		else:
			startup_work = None
		self._probe_startup_transient(
			seam=_startup_transient.SEAM_PERSISTENT_BUILD,
			capture=startup_work,
		)
		self._transition_phase(prefill_key)
		self.set_phase("prefill")
		self._install_prefill_weight_copy_pipeline(False)
		logging.info(
			"[PERSISTENT_PHASE] rank=%d instances built at startup in %.1fs graphs_captured=%s",
			self.rank,
			time.perf_counter() - start,
			capture,
		)

	def _startup_decode_graph_capture(
		self, next_key: PhaseKey
	) -> Optional[Callable[[], None]]:
		"""The decode graph capture the default lifecycle runs before readiness.

		Asked at the startup decode configure, right before the switch to
		``next_key``. Decode graphs belong to the decode instance that captured
		them. When the strategy manager keeps that instance across the switch
		(the exit-mode decision ``_transition_phase`` makes next is SUSPEND,
		i.e. ``holds_instance("decode")``), every later activation replays its
		graphs, so they are captured here, once per process, and the first
		decode configure finds ``_cuda_graph_manager`` set and captures nothing.
		A manager that retires its decode instance on the switch (build-always
		managers; a rank streaming part of its routed experts) rebuilds it, and
		its graphs, at every decode configure, so this returns None for it.

		Two kinds of deployment capture here, by who owns the graphs: the
		worker's whole-model graphs, and a manager-owned ladder that persists
		across SUSPEND (``_manager_decode_graphs_persist``).

		Kernel compilation is a separate matter from graphs. A manager whose
		decode prewarm compiles kernels keyed on the KV geometry
		(``_manager_decode_prewarm_compiles_kernels``) needs that prewarm
		before readiness in EVERY lifecycle - graphs or not, instance kept or
		rebuilt - because the compiled kernels live in the process, not in
		the decode instance. When no graph is captured here, the prewarm
		alone is returned (``_prewarm_startup_decode_jit``); deferring it to
		the first decode configure would compile after readiness.
		"""
		graphs = (
			self._whole_model_decode_graphs_requested()
			or self._manager_decode_graphs_persist()
		)
		compiles = self._manager_decode_prewarm_compiles_kernels()
		if not (graphs or compiles):
			return None
		live = self._live_phase_key
		if live is None or live.phase != "decode":
			raise RuntimeError(
				f"Rank {self.rank}: startup decode graph capture is decided at "
				f"the startup decode configure, which requires a live decode "
				f"phase; live phase key={live!r}"
			)
		if graphs and self._phase_exit_mode(live, next_key) is ExitMode.SUSPEND:
			return self._capture_startup_decode_graphs
		return self._prewarm_startup_decode_jit if compiles else None

	def _manager_decode_prewarm_compiles_kernels(self) -> bool:
		"""Whether the strategy manager's decode prewarm compiles kernels
		keyed on the KV geometry (GLM-5's geometry-keyed JIT), as opposed to
		capturing graphs. Declared by the manager; a manager without the
		property answers False.
		"""
		return bool(getattr(
			self.parallel_manager, "decode_prewarm_compiles_kernels", False
		))

	def _prewarm_startup_decode_jit(self) -> None:
		"""Run the manager's decode prewarm before readiness, with no decode
		row: every rank binds an empty local batch and the global maximum is
		pinned to one row, exactly as the startup graph capture does.
		"""
		self._sync_decode_moe_rank_counts([], reason="startup_graph_capture")
		self._current_decode_max_rank_batch_size = 1
		self._bind_decode_attention_metadata_for_graph_config([])
		self._prewarm_decode_jit()

	def _capture_startup_decode_graphs(self) -> None:
		"""Capture the whole decode graph bucket ladder before readiness.

		No decode row exists yet: every rank binds an empty local batch and the
		global maximum is pinned to one row, which makes ``_setup_cuda_graphs``
		capture every bucket of ``_decode_graph_bucket_sizes``. Shared by both
		lifecycles that keep their decode instance.

		A capture that returns without graphs fails the startup: otherwise the
		capture silently moves back to the first decode configure, after
		readiness.

		The decode JIT prewarm runs first, right before
		``_warmup_cuda_graphs``: the KV pool is sized and the decode instance
		is live here, so the geometry-keyed kernels (Triton/DeepGEMM) compile
		before readiness and the first decode configure's prewarm finds its
		geometry already done. That same prewarm IS the capture for a
		manager-owned ladder (``_manager_decode_graphs_persist``): the manager
		captures the buckets it will replay and fails loud if it captured
		none, so the worker's whole-model capture and its counter below run
		only for the graphs the worker owns.
		"""
		captures = self._graph.decode_graph_captures
		self._prewarm_startup_decode_jit()
		if not self._whole_model_decode_graphs_requested():
			return
		self._warmup_cuda_graphs()
		if (
			self._graph.decode_graph_captures != captures + 1
			or not self._decode_graph_state_present()
		):
			raise RuntimeError(
				f"Rank {self.rank}: startup decode graph capture produced no "
				f"decode graphs (captures {captures} -> "
				f"{self._graph.decode_graph_captures}, graph state "
				f"present={self._decode_graph_state_present()}); the graphs "
				"are requested and the decode instance is kept, so they must "
				"be captured before readiness"
			)

	def _prewarm_decode_jit(self) -> None:
		"""Run the strategy manager's decode prewarm against the live KV manager.

		The manager owns what "prewarm" means for its model (Kimi captures its
		planner-chosen decode graphs; GLM-5 compiles the geometry-keyed JIT
		kernels and dedupes on unchanged geometry). On a whole-model-graph
		deployment the worker also hands down the bucket ladder it will
		capture, so the prewarm's geometry span matches the graphs. A manager
		without the hook has no decode prewarm.

		A prewarm failure propagates: at startup it fails the launch, at a
		decode configure it fails the batch, in both cases loudly.
		"""
		prewarm = getattr(self.parallel_manager, "prewarm_decode_graphs", None)
		if prewarm is None:
			return
		buckets = (
			self._decode_graph_bucket_sizes()
			if self._whole_model_decode_graphs_requested()
			else None
		)
		prewarm(self._get_cuda_graph_gpu_manager(), decode_buckets=buckets)

	def arm_late_compile_guard_at_readiness(self) -> None:
		"""Arm the strategy manager's late-compile guard as this worker's rank
		reports ready: every kernel compile after this point is a defect the
		guard reports. A manager without the hook (no prewarm registry yet)
		arms nothing of its own. Every model arms the post-readiness event
		record: a later compile or graph capture is logged as one
		``[POST_READINESS]`` line and counted.
		"""
		arm = getattr(self.parallel_manager, "arm_late_compile_guard", None)
		if arm is not None:
			arm()
		post_readiness.arm(self.rank)

	def _probe_startup_transient(
		self, *, seam: str, capture: Optional[Callable[[], None]]
	) -> None:
		"""Measure the startup decode transient at the per-rank cap; publish it.

		Runs at the startup decode configure on every rank: after
		``configure_decoding`` at the cap and after the GPU KV pool is sized,
		while decode is the live phase, before readiness. Collective when CUDA
		and torch.distributed are up (one ``all_gather_object``).

		Flavors:
		- eager: the cap-sized synthetic decode step the parallel strategy
		  manager provides as ``startup_decode_probe_step(padding_bsz)``. The
		  eager decode step is otherwise inline in the decode loop and needs
		  admitted rows, so a manager without the hook is reported, by name,
		  as unavailable rather than approximated.
		- capture: ``capture`` is the decode graph capture this lifecycle
		  performs at startup (None when it captures none). It is invoked
		  exactly once, measured or not.

		Report-only: the result is logged and stored in
		``self.startup_transient`` for the deployment-capacity publication;
		nothing reads it for sizing. As the final act of this seam step the
		[SERVER_CONFIG] values are snapshotted (``_snapshot_server_config``)
		while the sized decode pool and any startup-captured graphs are
		still live; the lifecycle's switch to prefill next may retire them.
		"""
		padding_bsz = getattr(self, "_decode_padding_bsz", None)
		if getattr(self, "_phase", None) != "decode" or not padding_bsz:
			raise RuntimeError(
				f"Rank {self.rank}: startup transient probe requires the decode "
				f"phase configured at its padding; phase={getattr(self, '_phase', None)!r} "
				f"padding_bsz={padding_bsz!r}"
			)
		transient = _startup_transient
		cuda = torch.cuda if torch.cuda.is_available() else None
		pm = self.parallel_manager
		step = getattr(pm, "startup_decode_probe_step", None)
		if cuda is None:
			eager = transient.StartupTransient.missing(
				transient.FLAVOR_EAGER, seam, padding_bsz, "CUDA is unavailable"
			)
		elif step is None:
			eager = transient.StartupTransient.missing(
				transient.FLAVOR_EAGER, seam, padding_bsz,
				f"{type(pm).__name__} provides no cap-sized synthetic decode step",
			)
		else:
			try:
				eager = transient.measure_eager(
					lambda: step(padding_bsz),
					cuda=cuda, device=self.local_rank, seam=seam, padding_bsz=padding_bsz,
				)
			except Exception as exc:
				# The synthetic step is a measurement, not startup work: while
				# the value is report-only, a probe defect on one model must
				# not kill every deployment of it. Published by name instead;
				# once the reservation feeds the pool budget, this becomes a
				# startup failure.
				transient.logger.exception(
					"[STARTUP_TRANSIENT] rank=%s eager probe step failed", self.rank
				)
				eager = transient.StartupTransient.missing(
					transient.FLAVOR_EAGER, seam, padding_bsz,
					f"probe step failed: {type(exc).__name__}: {exc}",
				)
		if capture is None:
			captured = transient.StartupTransient.missing(
				transient.FLAVOR_CAPTURE, seam, padding_bsz,
				"this lifecycle captures no decode graph at startup",
			)
		elif cuda is None:
			capture()
			captured = transient.StartupTransient.missing(
				transient.FLAVOR_CAPTURE, seam, padding_bsz, "CUDA is unavailable"
			)
		else:
			captured = transient.measure_capture(
				capture, cuda=cuda, device=self.local_rank, seam=seam,
				padding_bsz=padding_bsz,
			)
		local = [eager, captured]
		transient.log_ledger_line(f"rank={self.rank}", local)
		if cuda is not None and dist.is_initialized():
			gathered = [None] * self.world_size
			dist.all_gather_object(gathered, local)
			deployment = transient.reduce_across_ranks(gathered)
		else:
			deployment = local
		if self.rank == 0:
			transient.log_ledger_line("deployment", deployment)
		self.startup_transient = [item.as_dict() for item in deployment]
		# Residency is complete and still live here (pool sized, startup
		# graphs captured): snapshot [SERVER_CONFIG] before either lifecycle
		# switches to prefill and retires the decode pool.
		self._snapshot_server_config()

	def _mark_phase_end(self, phase: str) -> None:
		# D2: the phase-switch clock lives on the engine.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._mark_phase_end(
			phase,
		)

	def _pause_phase_switch_clock(self) -> None:
		# D2: the phase-switch clock lives on the engine.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._pause_phase_switch_clock()

	def _resume_phase_switch_clock(self) -> None:
		# D2: the phase-switch clock lives on the engine.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._resume_phase_switch_clock()

	def _log_phase_memory_ledger(self, label: str) -> None:
		# D2: the engine never receives the worker; the delegator resolves the
		# live model binding and the switch counter beside the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._log_phase_memory_ledger(
			self._decode_phase_context(),
			label,
			decode_model=getattr(self, "model", None),
			phase_mem_switch_index=getattr(self, "_phase_mem_switch_index", 0),
		)

	def _log_phase_switch(self, phase: str) -> None:
		# D2: the phase-switch clock lives on the engine; the delegator
		# resolves the identity and persistence values.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._log_phase_switch(
			phase,
			rank=self.rank,
			persistent_phase=self._persistent_phase_enabled(),
		)

	def _init_gpu_kv_with_actual_size(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVInitContext, GPU_KV_UNCHANGED
		ctx = GPUKVInitContext(
			rank=self.rank, local_rank=self.local_rank,
			torch_device=self.torch_device, gpu_memory_frac=self.gpu_memory_frac,
			gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
			_phase=getattr(self, "_phase", None),
			_gpu_kv_cached_pool_gb=self._gpu_kv_cached_pool_gb,
		)
		outcome = engine._init_gpu_kv_with_actual_size(
			ctx,
			_remap_reused_kv_pool=self._remap_reused_kv_pool,
			_initialize_gpu_kv_manager_fixed_size=self._initialize_gpu_kv_manager_fixed_size,
			_verify_deployment_max_model_len=self._verify_deployment_max_model_len,
		)
		if outcome is not None:
			self.gpu_kv_cache_size_gb = outcome.gpu_kv_cache_size_gb
			if outcome._gpu_kv_sizing_provisional is not GPU_KV_UNCHANGED:
				self._gpu_kv_sizing_provisional = outcome._gpu_kv_sizing_provisional
			if outcome._gpu_kv_cached_pool_gb is not GPU_KV_UNCHANGED:
				self._gpu_kv_cached_pool_gb = outcome._gpu_kv_cached_pool_gb

	def _config_decoding_for_batch(
		self,
		decode_uuids: List[str],
		local_decode_indices: List[int]
	) -> None:
		"""
		Configure decoding for a specific batch - allocates GPU KV pages.

		NOTE: This method is SIMPLIFIED - model loading and GPU KV manager init
		now happen earlier in generate() via _load_decode_model() and
		_init_gpu_kv_with_actual_size(). This method only handles:
		1. Context length repair
		2. Validation/diagnostics
		3. GPU KV page allocation
		"""
		start_time = time.perf_counter()
		if self._live_phase_key is None or self._live_phase_key.phase != "decode":
			raise RuntimeError("decode admission requires a live decode phase")
		self.parallel_manager.admit(
			self._live_phase_key,
			AdmitContext(
				uuids=list(decode_uuids),
				local_indices=list(local_decode_indices),
			),
		)

		# ============ CRITICAL FIX: Repair current_context_length for ALL sequences FIRST ============
		# This must happen BEFORE any validation or diagnostics that read current_context_length.
		# The root cause of ctx_len=0 bug is that current_context_length can become stale during
		# decode→prefill→decode transitions, especially after migrations.
		# The fix: current_context_length = prompt_length + decoded_length is ALWAYS the correct value
		# for sequences that have started decoding (decoded_length > 0 or have been prefilled).
		ctx_len_repaired_count = 0
		for uuid in decode_uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				continue
			
			# Compute the correct context length
			# For sequences with decoded tokens: ctx_len = prompt_length + decoded_length
			# For freshly prefilled sequences: ctx_len should equal prompt_length (decoded_length=0)
			expected_ctx = seq.original_prompt_length + seq.decoded_length
			
			# Repair if mismatched
			if seq.current_context_length != expected_ctx:
				old_ctx = seq.current_context_length
				seq.log_event(SeqEvent.CTX_REPAIR, self.rank,
					f"config_decode old={old_ctx}, new={expected_ctx}")
				seq.repair_context_identity()
				ctx_len_repaired_count += 1
				if old_ctx == 0 or abs(old_ctx - expected_ctx) > 100:
					# Only log significant mismatches to avoid log spam
					logging.warning(
						f"Rank {self.rank}: Repaired {uuid[:8]} gid={seq.global_idx}: "
						f"ctx_len {old_ctx} → {expected_ctx} (prompt={seq.prompt_length}, decoded={seq.decoded_length})"
					)
		
		if ctx_len_repaired_count > 0:
			logging.info(
				f"Rank {self.rank}: Repaired current_context_length for {ctx_len_repaired_count}/{len(decode_uuids)} sequences"
			)
		
		# ============ END CRITICAL FIX ============

		for uuid in decode_uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				raise RuntimeError(
					f"Rank {self.rank}: decode uuid {uuid[:8]} missing at _config_decoding_for_batch entry"
				)
			seq.validate_metadata(f"rank {self.rank} _config_decoding_for_batch/entry")
		
		# VALIDATION: Verify decode_uuids consistency across all ranks
		local_uuid_count = torch.tensor([len(decode_uuids)], dtype=torch.int64, device=self.torch_device)
		all_uuid_counts = [torch.zeros_like(local_uuid_count) for _ in range(self.world_size)]
		dist.all_gather(all_uuid_counts, local_uuid_count)
		uuid_counts = [int(t.item()) for t in all_uuid_counts]
		
		if len(set(uuid_counts)) > 1:
			logging.error(
				f"Rank {self.rank}: CRITICAL - decode_uuids count mismatch at _config_decoding_for_batch entry! Counts: {uuid_counts}."
			)
		
		# DIAGNOSTIC: Log sequence states at decode config entry
		# This helps identify KV corruption issues during prefill→decode transitions
		resuming_seqs = []
		fresh_seqs = []
		for uuid in decode_uuids:
			seq = self.global_batch.get_sequence(uuid)
			
			seq_info = {
				'uuid': seq.uuid[:8],
				'global_idx': seq.global_idx,
				'status': seq.status.name,
				'decoded_length': seq.decoded_length,
				'current_context_length': seq.current_context_length,
				'gpu_pages_allocated': seq.gpu_pages_allocated,
				'had_initial_gpu_reservation': seq.had_initial_gpu_reservation,
			}
			if seq.decoded_length > 0:
				resuming_seqs.append(seq_info)
			else:
				fresh_seqs.append(seq_info)
		
		if resuming_seqs and BATCHGEN_CB_DEBUG:
			logging.debug(
				f"Rank {self.rank}: _config_decoding_for_batch: "
				f"{len(resuming_seqs)} RESUMING sequences (decoded_length > 0). "
				f"First 5: {resuming_seqs[:5]}"
			)
			# Check for potential issues: sequences with decoded tokens but no GPU reservation flag reset
			problematic = [s for s in resuming_seqs 
						   if s['gpu_pages_allocated'] == 0 and s['had_initial_gpu_reservation']]
			if problematic:
				logging.error(
					f"Rank {self.rank}: POTENTIAL BUG: {len(problematic)} sequences have "
					f"decoded_length>0, gpu_pages_allocated=0, but had_initial_gpu_reservation=True! "
					f"First 5: {problematic[:5]}"
				)
		
		if fresh_seqs and self.rank == 0 and BATCHGEN_CB_DEBUG:
			logging.debug(
				f"_config_decoding_for_batch: {len(fresh_seqs)} FRESH sequences (decoded_length=0)"
			)

		# ============ SIMPLIFIED: Model and GPU KV manager already initialized ============
		# Model loading and GPU KV manager init now happen in generate() BEFORE batch selection
		# via _load_decode_model() and _init_gpu_kv_with_actual_size()
		assert self.model is not None, (
			"Model must be loaded before _config_decoding_for_batch(). "
			"Ensure _load_decode_model() was called first."
		)
		assert self.gpu_paged_kv_cache_manager is not None and self.gpu_paged_kv_cache_manager.is_initialized, (
			"GPU KV manager must be initialized before _config_decoding_for_batch(). "
			"Ensure _init_gpu_kv_with_actual_size() was called first."
		)

		# Allocate GPU KV for sequences
		# Every rank participates, including ranks with no locally owned rows, so
		# one rank cannot mutate its allocator after another rank reports failure.
		alloc_ok = self._allocate_gpu_kv_two_page_buffer(
			local_decode_indices,
			load_from_host=True,
			collective_preflight=True,
		)
		if alloc_ok:
			# _allocate_gpu_kv_two_page_buffer already sets gpu_pages_allocated,
			# mark_initial_gpu_reservation_done, and _sequences_with_gpu_kv.
			# Keep these for safety / idempotence.
			for local_idx in local_decode_indices:
				uuid = self._local_to_uuid_map[local_idx]
				seq = self.global_batch.get_sequence(uuid)
				seq.grant_gpu_pages(seq.get_gpu_pages_for_two_page_buffer(), initial=True)
				self._sequences_with_gpu_kv.mark_resident(uuid)
		else:
			raise RuntimeError(
				f"Rank {self.rank}: collective GPU KV allocation preflight failed for "
				f"{len(local_decode_indices)} locally owned sequences; "
				"decode admission exceeded the available replica capacity"
			)
		
		if self.rank == 0:
			logging.info(f"[DECODE] Config completed: {(time.perf_counter() - start_time)*1000:.1f}ms, {len(decode_uuids)} sequences")


	def _release_host_kv_pages_for_batch(
		self, uuids: List[str], *, remaining_decode_uuids: List[str]
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_host_kv_pages_for_batch(
			self._decode_phase_context(), uuids,
			remaining_decode_uuids=remaining_decode_uuids,
		)

	def _emit_prefix_cache_metric(self, phase: str, **fields) -> None:
		# D2: the engine never receives the worker; it reads the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._emit_prefix_cache_metric(
			self._decode_phase_context(),
			phase,
			**fields,
		)

	def _host_views_by_group(self) -> dict:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._host_views_by_group(
			self._decode_phase_context(),
		)

	def _prefix_host_resource_fields(self) -> dict[str, int]:
		# D2: the engine never receives the worker; it reads the frozen context.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._prefix_host_resource_fields(
			self._decode_phase_context(),
		)

	def _maybe_emit_prefix_drain_metric(self) -> None:
		# D2: the engine never receives the worker; it reads the frozen context
		# and latches the drain through the PrefixReuseState owner call.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._maybe_emit_prefix_drain_metric(
			self._decode_phase_context(),
		)

	def _close_prefix_materialization(
		self, materialization, *, empty_cuda_cache: bool
	) -> None:
		try:
			materialization.close(empty_cuda_cache=empty_cuda_cache)
		finally:
			if self.prefix_cache_debug_stats:
				fields = materialization.take_metrics_fields()
				if fields is not None:
					self._emit_prefix_cache_metric(
						"prefix_h2d",
						**fields,
					)

	def _close_active_prefix_materializations(self) -> None:
		"""Release temporary prefix-prefill GPU buffers after success or error."""

		from batchgen.models.wrappers.attention import AttnWrapperBase as _AWB

		phase_state.bind_prepack(_AWB, prefill_prefix_materialization=None)
		if not self._prefix.active_prefix_materializations:
			return
		try:
			_AWB.retire_pending_prefill_offloads(
				device=self.torch_device,
				reason="prefix materialization cleanup",
			)
		except Exception:
			logging.exception(
				"Rank %s failed to retire prefix prefill offloads",
				self.rank,
			)
		for materialization in self._prefix.drain_materializations():
			try:
				self._close_prefix_materialization(
					materialization,
					empty_cuda_cache=True,
				)
			except Exception:
				logging.exception(
					"Rank %s failed to close prefix materialization",
					self.rank,
				)

	# ============ IN-WAVE PREFIX POOL (batchgen/prefix_reuse) ============

	def _prefill_pool_parallel_context(self):
		"""The ONE PSM handle the pool's placement and geometry readers take.

		Resolved per call, never held: the phase lifecycle rebinds the manager,
		and the four readers that share this context are each asked again on
		every wave.
		"""
		from batchgen.worker.prefill_engine import PrefillPoolParallelContext
		return PrefillPoolParallelContext(parallel_manager=self.parallel_manager)

	def _prefill_prefix_pool_enabled(self) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPrefixPoolEnabledContext
		return engine._prefill_prefix_pool_enabled(
			PrefillPrefixPoolEnabledContext(
				parallel_manager=self.parallel_manager,
				engine_config=self.engine_config,
				enable_prefix_cache=self.enable_prefix_cache,
				prefix_runtime=self.prefix_cache_runtime_config,
				# The pre-move body read this diagnostic latch with the same
				# default, twice: a launch that never armed it answers False.
				_prefix_integrity=getattr(self, "_prefix_integrity", False),
			),
			attn_group_size=self._prefill_attn_tp_size(),
			_pool_prefill_group_safe=self._pool_prefill_group_safe,
		)

	def _pool_prefill_group_safe(self) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._pool_prefill_group_safe(
			self._prefill_pool_parallel_context(),
		)

	def _prefill_pool_group(self):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._prefill_pool_group(
			self._prefill_pool_parallel_context(),
			attn_group_size=self._prefill_attn_tp_size(),
		)

	def _prefill_pool_free_state_slots(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolStateSlotsContext
		return engine._prefill_pool_free_state_slots(
			PrefillPoolStateSlotsContext(traj=self._traj),
		)

	def _next_pool_segment_sid(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PoolSegmentSidContext
		return engine._next_pool_segment_sid(
			PoolSegmentSidContext(prefix=self._prefix),
		)

	def _prefix_rank_packing_mode(self, seqs) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._prefix_rank_packing_mode(
			seqs,
			mode=self.args.prefix_rank_assignment_mode,
		)

	def _prefix_rank_cost_profile_disabled(self, seqs) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._prefix_rank_cost_profile_disabled(
			seqs,
			value=self.args.prefix_rank_cost_profile,
		)

	def _cached_prefix_rank_cost_profile(self, disabled: bool=False):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			PREFILL_UNCHANGED,
			PrefixRankCostProfileContext,
		)
		profile, outcome = engine._cached_prefix_rank_cost_profile(
			PrefixRankCostProfileContext(
				rank=self.rank,
				world_size=self.world_size,
				model_name=self.model_name,
				# ``None`` is the pre-move ``hasattr`` miss: this process has
				# resolved neither arm yet.
				_prefix_rank_cost_profiles=getattr(
					self, "_prefix_rank_cost_profiles", None
				),
			),
			disabled,
			attn_group_size=self._prefill_attn_tp_size(),
		)
		# The cache is CREATED on first use and then ADDED to, in that order;
		# an outcome carrying the container would drop whatever the other A/B
		# arm resolved earlier in this process. A cache hit adds nothing.
		if not hasattr(self, '_prefix_rank_cost_profiles'):
			self._prefix_rank_cost_profiles = {}
		if outcome.cache_entry is not PREFILL_UNCHANGED:
			cache_key, cached_profile = outcome.cache_entry
			self._prefix_rank_cost_profiles[cache_key] = cached_profile
		return profile

	def _stamp_prefix_prefill_order(self, uuids: List[str]) -> None:
		"""Order a pool-served admission by prompt prefix, not by arrival.

		Prefill waves are cut by free Host-KV pages in candidate order, and a
		wave releases its prefix pool before the next one starts. A prefix
		family split across that cut therefore recomputes its shared prefix.
		Sorting the admission lexicographically by prompt token ids is a
		prefix-tree DFS order, so a family stays contiguous and the cut falls
		between families instead of inside one.

		Identical on every rank: admission is broadcast from rank 0 and every
		rank tokenizes, so the prompt ids read here are already replicated.
		``global_idx`` grows across admissions and the base is this
		admission's smallest one, so earlier admissions still order first.
		"""
		seqs = [self.global_batch.get_sequence(uuid) for uuid in uuids]
		seqs = [seq for seq in seqs if seq is not None]
		if not seqs or not self._prefix_rank_packing_mode(seqs):
			return
		base = min(seq.global_idx for seq in seqs)
		ordered = sorted(
			seqs,
			key=lambda seq: (
				self._trajectory_tokens(seq, length=seq.prompt_length).tolist(),
				seq.global_idx,
			),
		)
		for offset, seq in enumerate(ordered):
			seq.prefill_order = base + offset
		if self.rank == 0:
			logging.info(
				f"[PREFIX_ORDER] Stamped prefill_order on {len(ordered)} sequences"
			)

	def _assign_ranks_for_prefix_sharing(
		self, uuids: List[str], *, current_wave: bool = False
	) -> None:
		"""Keep prompts sharing a prefix on one DP rank: each rank has its own pool.

		``packing_v2`` batches balance predicted executor seconds instead of
		computed tokens, and leave a re-entering sequence on the rank that still
		holds its Host KV: that sequence only pins load onto its rank.
		"""
		from batchgen.prefix_reuse.wave_plan import assign_ranks_for_sharing

		pending = set(uuids)
		seqs = [self.global_batch.get_sequence(uuid) for uuid in uuids]
		seqs = [seq for seq in seqs if seq is not None]

		def prompt_tokens(seq):
			# Prompts live in the node-shared trajectory book after admission
			# (a re-entry's reconstructed prompt included), so every rank reads
			# the same tokens.
			return self._trajectory_tokens(seq, length=seq.prompt_length)

		packing = None
		if self._prefix_rank_packing_mode(seqs):
			from batchgen.prefix_reuse.rank_packing import (
				pack_wave_ranks,
				prompt_score_from_length,
			)

			profile = self._cached_prefix_rank_cost_profile(
				self._prefix_rank_cost_profile_disabled(seqs)
			)
			page_tokens = int(self.prefix_cache_runtime_config.group_specs[0].raw_page_tokens)
			chunk_tokens = self._server_prefill_token_cap()

			def pinned_load(seq):
				# Length-only on purpose: a pinned sequence's token storage may
				# live on another node (its Host KV migrated away), and the
				# score of a lone prompt depends only on its length anyway.
				return prompt_score_from_length(
					int(seq.prompt_length),
					block_tokens=page_tokens,
					chunk_tokens=chunk_tokens,
					profile=profile,
				)

			# Only sequences that still owe a prefill load a rank. Completed or
			# already-prefilled ones from earlier batches do not, and counting
			# them skews the packing (one rank received a whole admission).
			owes_prefill = (
				SequenceStatus.QUEUEING, SequenceStatus.IN_PREFILL, SequenceStatus.EVICTED
			)
			fixed = []
			if not current_wave:
				for seq in self.global_batch:
					if (
						seq.uuid in pending or seq.assigned_rank is None
						or seq.status not in owes_prefill
					):
						continue
					fixed.append((seq.assigned_rank, pinned_load(seq)))
			queued = []
			for seq in seqs:
				reentry = (
					seq.status == SequenceStatus.EVICTED
					or getattr(seq, "evicted_token_ids", None) is not None
				)
				if reentry:
					# A re-entry stays on the rank that holds its Host KV; an
					# ownerless re-entry cannot be packed identically anywhere.
					if seq.assigned_rank is None:
						raise RuntimeError(
							f"re-entering sequence {seq.uuid} has no Host-KV owner rank"
						)
					fixed.append((seq.assigned_rank, pinned_load(seq)))
				else:
					queued.append(seq)
			seqs = queued
			prompts = [prompt_tokens(seq).tolist() for seq in seqs]
			packing = pack_wave_ranks(
				prompts,
				world_size=self.world_size,
				block_tokens=page_tokens,
				chunk_tokens=chunk_tokens,
				profile=profile,
				fixed=fixed,
			)
			ranks = packing.ranks
			# Every rank packs the same wave from synced metadata. A divergence
			# would hand two ranks different owners for one sequence, so compare
			# a digest rather than discover it as a missing local slot later.
			# The input fingerprint tells an input divergence (unsynced prompts or
			# pinned loads) apart from a non-deterministic packer.
			mod = (1 << 61) - 1
			digest = 0
			for index, rank in enumerate(ranks):
				digest = (digest * 1_000_003 + (index + 1) * 131 + rank + 1) % mod
			hasher = hashlib.blake2b(digest_size=7)
			for seq in seqs:
				hasher.update(prompt_tokens(seq).numpy().tobytes())
				hasher.update(int(seq.prompt_length).to_bytes(8, "little"))
			for rank, load in fixed:
				hasher.update(f"{rank}:{load:.9e};".encode())
			inputs = int.from_bytes(hasher.digest(), "little")
			check = torch.tensor(
				[inputs, digest], dtype=torch.int64, device=self.torch_device
			)
			gathered = [torch.zeros_like(check) for _ in range(self.world_size)]
			dist.all_gather(gathered, check)
			if len({int(item[1].item()) for item in gathered}) != 1:
				same_inputs = len({int(item[0].item()) for item in gathered}) == 1
				if not same_inputs:
					# Every rank saw the digests differ, so this extra collective is
					# reached everywhere. Name the first prompt whose tokens differ,
					# with its trajectory slot on each rank.
					per_prompt = torch.tensor(
						[
							int.from_bytes(hashlib.blake2b(
								prompt_tokens(seq).numpy().tobytes(),
								digest_size=7,
							).digest(), "little")
							for seq in seqs
						] + [getattr(seq, "_buffer_slot", -1) for seq in seqs],
						dtype=torch.int64, device=self.torch_device,
					)
					views = [torch.zeros_like(per_prompt) for _ in range(self.world_size)]
					dist.all_gather(views, per_prompt)
					n = len(seqs)
					for index in range(n):
						hashes = {int(view[index].item()) for view in views}
						if len(hashes) > 1:
							logging.error(
								"[PREFIX_POOL] rank %d: first diverging prompt #%d uuid=%s "
								"prompt_length=%d slots_by_rank=%s differing_ranks_by_hash=%d",
								self.rank, index, seqs[index].uuid, seqs[index].prompt_length,
								[int(view[n + index].item()) for view in views], len(hashes),
							)
							break
				raise RuntimeError(
					"packing_v2 prefix rank assignment diverged across ranks "
					f"({'identical inputs: packer non-determinism' if same_inputs else 'inputs differ across ranks'}): "
					f"rank {self.rank} digest {digest} inputs {inputs} "
					f"prompts {len(prompts)} tokens {sum(map(len, prompts))} fixed {len(fixed)}"
				)
		else:
			loads = [0] * self.world_size
			if not current_wave:
				for seq in self.global_batch:
					if seq.uuid in pending or seq.assigned_rank is None:
						continue
					loads[seq.assigned_rank] += int(getattr(seq, "prompt_length", 0) or 0)
			ranks = assign_ranks_for_sharing(
				[prompt_tokens(seq).tolist() for seq in seqs],
				world_size=self.world_size,
				block_tokens=int(self.prefix_cache_runtime_config.group_specs[0].raw_page_tokens),
				initial_loads=loads,
			)
		for seq, rank in zip(seqs, ranks):
			if current_wave and seq.assigned_rank == self.rank and rank != self.rank:
				local_idx = release_query_book_slot(
					seq.uuid,
					query_book=self.query_book,
					table=self.seq_table,
				)
				if local_idx is None:
					raise RuntimeError(
						f"Rank {self.rank}: missing local slot for reassigned {seq.uuid}"
					)
			self.global_batch.assign_rank(seq.uuid, rank)
		if self.rank == 0:
			counts = [0] * self.world_size
			for rank in ranks:
				counts[rank] += 1
			if packing is not None:
				logging.info(
					"[PREFIX_POOL] packing_v2 rank assignment: %d sequences, per-rank %s, "
					"predicted seconds %s, round %d",
					len(seqs), counts,
					[round(value, 4) for value in packing.predicted],
					packing.round_used,
				)
			else:
				logging.info(
					"[PREFIX_POOL] %s rank assignment: %d sequences, per-rank %s",
					"wave" if current_wave else "sharing-aware", len(seqs), counts,
				)

	def _materialized_prefix_hits(self, seqs, *, page_tokens: int, group):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import MaterializedPrefixHitsContext
		# Read HERE, not from a held snapshot: the session index is folded and
		# the attachments are taken and consumed within one prefill, and this
		# derivation runs once per wave plan.
		return engine._materialized_prefix_hits(
			MaterializedPrefixHitsContext(
				rank=self.rank,
				prefix_runtime=self.prefix_cache_runtime_config,
				traj=self._traj,
				prefix=self._prefix,
			),
			seqs,
			page_tokens=page_tokens,
			group=group,
			# Each collaborator is the worker's own method of that name, which
			# is what the pre-move body called.
			_trajectory_commit_requested=self._trajectory_commit_requested,
			_trajectory_tokens=self._trajectory_tokens,
			_unmaterializable_frontier=self._unmaterializable_frontier,
			_owns_host_kv=self._owns_host_kv,
		)

	def _unmaterializable_frontier(self, seq, *, boundary: int, owning_group_id: int, page_tokens: int) -> Optional[str]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		# No context: the predicate reads no worker state at all.
		return engine._unmaterializable_frontier(
			seq,
			boundary=boundary,
			owning_group_id=owning_group_id,
			page_tokens=page_tokens,
		)

	def _plan_prefill_pool_wave(self, uuids, prefix_states):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolWavePlanContext
		# The engine never reaches into the worker for the cap: the delegator
		# resolves the server mode's one cap and hands it over explicitly.
		# The page budget is read HERE, not from a held snapshot: it is
		# re-measured after every configure_prefill and the plan must see the
		# one the current prefill phase measured.
		return engine._plan_prefill_pool_wave(
			PrefillPoolWavePlanContext(
				rank=self.rank,
				torch_device=self.torch_device,
				parallel_manager=self.parallel_manager,
				huggingface_ckpt_name=self.huggingface_ckpt_name,
				pool=self.global_batch,
				prefix_runtime=self.prefix_cache_runtime_config,
				_prefill_pool_page_budget=self._prefill_pool_page_budget,
			),
			uuids,
			prefix_states,
			token_cap=self._server_prefill_token_cap(),
			# Each collaborator is the worker's own method of that name, which
			# is what the pre-move body called; none of them shares this read
			# set.
			_trajectory_tokens=self._trajectory_tokens,
			_prefill_pool_group=self._prefill_pool_group,
			_prefill_pool_layout=self._prefill_pool_layout,
			_prefill_pool_free_state_slots=self._prefill_pool_free_state_slots,
			_prefill_pool_psm_layout=self._prefill_pool_psm_layout,
			_materialized_prefix_hits=self._materialized_prefix_hits,
			_check_pool_plan_identical=self._check_pool_plan_identical,
			_replace_prefix_lookup_hits=self._replace_prefix_lookup_hits,
			_settle_trajectory_restore_plan=self._settle_trajectory_restore_plan,
		)

	def _prefill_pool_psm_layout(self):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._prefill_pool_psm_layout(
			self._prefill_pool_parallel_context(),
		)

	def _prefill_pool_page_dims(self, geometry) -> tuple:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._prefill_pool_page_dims(
			self._prefill_pool_parallel_context(),
			geometry,
		)

	def _prefill_pool_page_bytes(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolPageBytesContext
		return engine._prefill_pool_page_bytes(
			PrefillPoolPageBytesContext(
				prefix_runtime=self.prefix_cache_runtime_config,
				huggingface_ckpt_name=self.huggingface_ckpt_name,
			),
			# Both siblings have their own read sets, so they arrive as the
			# worker delegators the pre-move body called.
			_prefill_pool_layout=self._prefill_pool_layout,
			_prefill_pool_page_dims=self._prefill_pool_page_dims,
		)

	def _measure_prefill_prefix_kv_budget(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			PREFILL_UNCHANGED,
			PrefillPrefixKVBudgetContext,
		)
		# Read HERE, not from a held snapshot: this runs after every
		# configure_prefill, and both budgets are what the previous run of it
		# left behind.
		outcome = engine._measure_prefill_prefix_kv_budget(
			PrefillPrefixKVBudgetContext(
				rank=self.rank,
				local_rank=self.local_rank,
				torch_device=self.torch_device,
				engine_config=self.engine_config,
				_prefill_prefix_kv_budget_bytes=self._prefill_prefix_kv_budget_bytes,
				_prefill_pool_page_budget=self._prefill_pool_page_budget,
			),
			# Both collaborators have their own read sets, so they arrive as
			# the worker delegators the pre-move body called.
			_prefill_prefix_pool_enabled=self._prefill_prefix_pool_enabled,
			_prefill_pool_page_bytes=self._prefill_pool_page_bytes,
		)
		# The KV budget is rebound on every path that returns; the pool budget
		# only past the pool gate, so its field stays at the sentinel on the
		# early exit -- which ``None`` could not stand for, because that is the
		# KV budget's own "no workspace" value.
		if outcome._prefill_prefix_kv_budget_bytes is not PREFILL_UNCHANGED:
			self._prefill_prefix_kv_budget_bytes = (
				outcome._prefill_prefix_kv_budget_bytes
			)
		if outcome._prefill_pool_page_budget is not PREFILL_UNCHANGED:
			self._prefill_pool_page_budget = outcome._prefill_pool_page_budget

	def _construct_prefill_pool(self, wave) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			PREFILL_UNCHANGED,
			PrefillPoolConstructionContext,
		)
		# Read HERE, not from a held snapshot: the page budget is re-measured
		# after every configure_prefill, and the construction must see the one
		# the current prefill phase measured.
		outcome = engine._construct_prefill_pool(
			PrefillPoolConstructionContext(
				rank=self.rank,
				local_rank=self.local_rank,
				torch_device=self.torch_device,
				huggingface_ckpt_name=self.huggingface_ckpt_name,
				_prefill_pool_page_budget=self._prefill_pool_page_budget,
			),
			wave,
			# Each collaborator is the worker's own method of that name, which
			# is what the pre-move body called.
			_prefill_pool_group=self._prefill_pool_group,
			_prefill_pool_page_bytes=self._prefill_pool_page_bytes,
			_prefill_pool_layout=self._prefill_pool_layout,
			_prefill_pool_page_dims=self._prefill_pool_page_dims,
			_new_pool_kernel_dump_recorder=self._new_pool_kernel_dump_recorder,
			_pool_pad_poison_enabled=self._pool_pad_poison_enabled,
		)
		# The baseline is stamped on the one path that returns; every earlier
		# exit of that body raises, so the sentinel guard is what says so.
		if outcome._prefill_pool_base is not PREFILL_UNCHANGED:
			self._prefill_pool_base = outcome._prefill_pool_base

	def _check_pool_plan_identical(self, plan, group) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PoolPlanIdentityContext
		return engine._check_pool_plan_identical(
			PoolPlanIdentityContext(
				rank=self.rank,
				torch_device=self.torch_device,
			),
			plan,
			group,
			attn_group_size=self._prefill_attn_tp_size(),
		)

	def _prefill_pool_layout(self, geometry) -> tuple:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			PREFILL_UNCHANGED,
			PrefillPoolLayoutContext,
		)
		layout, outcome = engine._prefill_pool_layout(
			PrefillPoolLayoutContext(
				model=self.model,
				# The pre-move body read the cache with this default: the
				# attribute does not exist until a prefill measured the
				# layout, and the refusal below is what "absent" must reach.
				_prefill_pool_layout_cache=getattr(
					self, "_prefill_pool_layout_cache", None
				),
			),
			geometry,
			# The dual-host predicate is the worker's isinstance carve-out and
			# the PSM override reads the PSM handle; neither shares this read
			# set, so both arrive as the delegators the pre-move body called.
			_prefill_host_view_is_dual=self._prefill_host_view_is_dual,
			_prefill_pool_psm_layout=self._prefill_pool_psm_layout,
		)
		# Only the DSA walk caches; the two early exits leave the field at the
		# sentinel, which ``None`` could not stand for -- ``None`` is the
		# "nothing measured yet" value the context carries in.
		if outcome._prefill_pool_layout_cache is not PREFILL_UNCHANGED:
			self._prefill_pool_layout_cache = (
				outcome._prefill_pool_layout_cache
			)
		return layout

	def _replace_prefix_lookup_hits(self, seqs, prefix_states, chain_tokens, retain=frozenset(), restore_boundaries=None) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefixLookupReplacementContext
		return engine._replace_prefix_lookup_hits(
			PrefixLookupReplacementContext(
				rank=self.rank,
				prefix_coordinator=self.prefix_cache_coordinator,
				prefix=self._prefix,
			),
			seqs,
			prefix_states,
			chain_tokens,
			retain,
			restore_boundaries,
		)

	def _settle_trajectory_restore_plan(self, seqs, drops, default_reason) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import TrajectoryRestoreSettleContext
		# Read HERE, not from a held snapshot: this runs on every return path
		# of a wave plan, and the stores it reads are rebound per phase.
		return engine._settle_trajectory_restore_plan(
			TrajectoryRestoreSettleContext(
				rank=self.rank,
				traj=self._traj,
				prefix=self._prefix,
			),
			seqs,
			drops,
			default_reason,
		)

	def _prefill_host_view_is_dual(self) -> bool:
		# S5a rewrite carve-out #5 (spec §S5b F3 block): the engine module must
		# stay importable without the CUDA/native kv_cache chain, so the
		# DualHostKVCoordinator isinstance stays on the worker (this file
		# already imports the class) and the moved body reads this predicate
		# through the rebound self.
		return isinstance(self.host_paged_kv_worker_view, DualHostKVCoordinator)

	def _prefill_pool_segment_host_pages(self) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolWaveContext
		# Read HERE, not from a held snapshot: the wave is planned, replaced
		# and dropped inside one prefill, and this count is asked for both
		# before and after those transitions.
		return engine._prefill_pool_segment_host_pages(
			PrefillPoolWaveContext(_prefill_pool_wave=self._prefill_pool_wave),
		)

	def _allocate_prefill_pool_host_pages(self, host_views, prefix_states) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolHostPageContext
		# Read HERE, not from a held snapshot: the wave is planned, replaced
		# and dropped inside one prefill, and this allocation runs once per
		# wave against the one in flight.
		return engine._allocate_prefill_pool_host_pages(
			PrefillPoolHostPageContext(
				_prefill_pool_wave=self._prefill_pool_wave,
				prefix=self._prefix,
			),
			host_views,
			prefix_states,
			# The allocator is handed on as a CALLABLE, which is what the
			# pre-move body handed on; the page count is a sibling reader with
			# its own context.
			_next_pool_segment_sid=self._next_pool_segment_sid,
			_prefill_pool_segment_host_pages=self._prefill_pool_segment_host_pages,
		)

	def _materialized_pool_layers(self):
		"""The attention layers that materialize, in Host physical order.

		The n-th materializing layer must be pool row n: both the pool and the
		Host cache hold one dense row per cached attention layer, in engine
		order, and the load addresses them by that one index. Asserted rather
		than assumed -- a model whose two orders disagree would load every
		layer's prefix into the wrong row, and attention would read plausible
		numbers from the wrong depth.
		"""
		from batchgen.models.wrappers.attention import AttnWrapperBase

		layer_map = AttnWrapperBase.prefill_pool_layer_map
		if not layer_map:
			raise RuntimeError(
				"a materialized segment needs the pool's engine-layer map"
			)
		layers = []
		for engine_layer, decoder_layer in enumerate(self.model.model.layers):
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

	def _materialized_segment_loader(self, wave):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			MaterializedSegmentStagingContext,
		)
		return engine._materialized_segment_loader(
			MaterializedSegmentStagingContext(
				rank=self.rank,
				torch_device=self.torch_device,
				huggingface_ckpt_name=self.huggingface_ckpt_name,
			),
			wave,
			# The Host views are rebound per phase, so the engine asks for
			# them through this delegator, which is what the pre-move body
			# called.
			_host_views_by_group=self._host_views_by_group,
		)

	def _prefix_pool_index_key_carrier(self, aux_geometry) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		# No context: the carrier reads no worker state at all.
		return engine._prefix_pool_index_key_carrier(
			aux_geometry,
		)

	def _materialized_pool_index_key_layers(self, pool):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			MaterializedIndexKeyLayersContext,
		)
		# Read HERE, not from a held snapshot: the model is bound and dropped
		# with the phase, and this walk runs inside a chunk load.
		return engine._materialized_pool_index_key_layers(
			MaterializedIndexKeyLayersContext(model=self.model),
			pool,
		)

	def _load_materialized_segments(self, wave, rows, loaders) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import MaterializedSegmentLoadContext
		return engine._load_materialized_segments(
			MaterializedSegmentLoadContext(rank=self.rank),
			wave,
			rows,
			loaders,
			# The latent walk is the worker's own model-state seam method and
			# the index-key walk a sibling with its own read set; both are the
			# delegators the pre-move body called.
			_materialized_pool_layers=self._materialized_pool_layers,
			_materialized_pool_index_key_layers=self._materialized_pool_index_key_layers,
		)

	def _prefill_prepacked_pool(self, batch: list[int]) -> torch.Tensor:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPoolWaveRunContext
		# Read HERE, not from a held snapshot: the planned wave is bound per
		# wave and the memory baseline is written by the pool construction the
		# body may itself trigger on its first statement.
		return engine._prefill_prepacked_pool(
			PrefillPoolWaveRunContext(
				rank=self.rank,
				local_rank=self.local_rank,
				world_size=self.world_size,
				engine_config=self.engine_config,
				pool=self.global_batch,
				local_to_uuid=self._local_to_uuid_map,
				parallel_manager=self.parallel_manager,
				_weight_passes=self._weight_passes,
				_prefill_pool_wave=self._prefill_pool_wave,
				_prefill_pool_base=self._prefill_pool_base,
			),
			batch,
			# Fourteen collaborators, each this worker's own method of that
			# name -- what the pre-move body called. The model pass is one of
			# them since D7.5: it no longer accepts the worker, so the pooled
			# driver reaches it through this delegator, which builds its
			# context.
			_construct_prefill_pool=self._construct_prefill_pool,
			_new_pool_epilogue_tracer=self._new_pool_epilogue_tracer,
			_bind_prefill_pool_segments=self._bind_prefill_pool_segments,
			_bind_prefill_pool_layer_state=self._bind_prefill_pool_layer_state,
			_materialized_segment_loader=self._materialized_segment_loader,
			feed_watchdog=self.feed_watchdog,
			_install_prefill_pool_rows=self._install_prefill_pool_rows,
			_load_materialized_segments=self._load_materialized_segments,
			_prefill_model_pass=self._prefill_model_pass,
			_select_tokens=self._select_tokens,
			_release_kda_state_slots=self._release_kda_state_slots,
			_drop_prefill_pool_offload_recorder=self._drop_prefill_pool_offload_recorder,
			_unbind_prefill_pool_segments=self._unbind_prefill_pool_segments,
			_write_prefill_tokens=self._write_prefill_tokens,
		)

	def _pool_probe_context(self):
		"""The rank and the debug state this wave adopted, per call.

		``_phase_prefill_debug`` is read plainly, exactly as the pre-move
		bodies read it: it is bound when the wave begins, so every pooled probe
		runs after it exists.
		"""
		from batchgen.worker.prefill_engine import PoolProbeContext
		return PoolProbeContext(
			rank=self.rank,
			_phase_prefill_debug=self._phase_prefill_debug,
		)

	def _pool_probe_debug(self, wave):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._pool_probe_debug(
			self._pool_probe_context(),
			wave,
		)

	def _new_pool_epilogue_tracer(self, wave):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._new_pool_epilogue_tracer(
			self._pool_probe_context(),
			wave,
		)

	def _prefill_model_pass(
		self, input_ids, tail_rows, *, lmhead_fp32, trace=None, layer_probe=None
	):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillModelPassContext
		# Read HERE, not from a held snapshot: the model is bound and dropped
		# with the phase, and this pass runs once per micro-batch or chunk.
		return engine._prefill_model_pass(
			PrefillModelPassContext(
				model=self.model,
				parallel_manager=self.parallel_manager,
			),
			input_ids,
			tail_rows,
			lmhead_fp32=lmhead_fp32,
			trace=trace,
			layer_probe=layer_probe,
			# The unsharded-gather record has its own read set (the rank and
			# the manager it asserts the premise against), so it stays this
			# worker's method of that name.
			_record_unsharded_epilogue_gather=self._record_unsharded_epilogue_gather,
		)

	def _record_unsharded_epilogue_gather(self, tracer, selected, *, num_global_rows) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import UnshardedEpilogueGatherContext
		# NOT the probe context the three recorders share: this record never
		# reads the probe state, and it does read the manager the premise is
		# asserted against. Resolved per call, because the phase lifecycle
		# rebinds the manager.
		return engine._record_unsharded_epilogue_gather(
			UnshardedEpilogueGatherContext(
				rank=self.rank,
				parallel_manager=self.parallel_manager,
			),
			tracer,
			selected,
			num_global_rows=num_global_rows,
		)

	def _new_pool_kernel_dump_recorder(self, wave):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._new_pool_kernel_dump_recorder(
			self._pool_probe_context(),
			wave,
		)

	def _pool_pad_poison_enabled(self, wave) -> bool:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._pool_pad_poison_enabled(
			self._pool_probe_context(),
			wave,
			_debug_flag_enabled=self._debug_flag_enabled,
		)

	def _new_pool_offload_check_recorder(self, wave):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		return engine._new_pool_offload_check_recorder(
			self._pool_probe_context(),
			wave,
			_debug_flag_enabled=self._debug_flag_enabled,
		)

	def _verify_prefill_pool_offload_bytes(self) -> None:
		"""Compare every pooled row's Host destination bytes to its source.

		Runs at the one point where that is both meaningful and safe: after the
		wave's D2H has retired, so the destination pages are written, and before
		``_finish_prefill_pool_wave`` publishes the segments and drops the
		pseudo-sequence page tables the check reads back through.
		"""
		from batchgen.models.wrappers.attention import AttnWrapperBase
		from batchgen.prefix_reuse.offload_check import verify_pool_offload_rows

		from batchgen.prefix_reuse.probe_guard import run_probe

		recorder = AttnWrapperBase.prefill_pool_offload_recorder
		if recorder is None:
			return
		# Cleared before the comparison, not after: the recorder is this wave's
		# and must not survive a failure in the verification of its own rows.
		phase_state.bind_prefill_pool(
			AttnWrapperBase, prefill_pool_offload_recorder=None
		)
		wave = self._prefill_pool_wave
		wave_tag = (
			f"m{len(wave.uuids)}s{len(wave.plan.segments)}"
			if wave is not None
			else "-"
		)
		run_probe(
			"offload_check.verify",
			lambda: verify_pool_offload_rows(
				recorder.rows, logger=logging, wave_tag=wave_tag
			),
			rank=self.rank,
		)

	def _finish_prefill_pool_wave(self) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import (
			PREFILL_UNCHANGED,
			PrefillPoolWaveFinishContext,
		)
		# Read HERE, not from a held snapshot: this runs once per wave and the
		# wave handle is whatever the current prefill phase planned.
		outcome = engine._finish_prefill_pool_wave(
			PrefillPoolWaveFinishContext(
				_prefill_pool_wave=self._prefill_pool_wave,
				pool=self.global_batch,
				prefix_runtime=self.prefix_cache_runtime_config,
				prefix_coordinator=self.prefix_cache_coordinator,
				prefix=self._prefix,
			),
			# Neither collaborator shares this read set, so both arrive as the
			# worker methods the pre-move body called.
			_owns_host_kv=self._owns_host_kv,
			_host_views_by_group=self._host_views_by_group,
		)
		# The wave handle is cleared on every path that got past the "no wave
		# in flight" exit, which leaves the field at the sentinel -- and
		# ``None`` could not stand for that, because ``None`` is exactly what
		# the clear assigns.
		if outcome._prefill_pool_wave is not PREFILL_UNCHANGED:
			self._prefill_pool_wave = outcome._prefill_pool_wave

	def _release_pool_segment_refs(self, global_id: int) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_pool_segment_refs(
			self._decode_phase_context(), global_id,
		)

	def _release_prefix_cache_attachments(
		self, global_sequence_ids: Sequence[int]
	) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._release_prefix_cache_attachments(
			self._decode_phase_context(), global_sequence_ids,
		)

	def _trajectory_commit_requested(self, batch_sequences) -> bool:
		"""Server-level ``debug_state.prefix_trajectory_commit`` (M3 1b).

		Same seam as ``prefix_pool_offload_check``: the key is part of the
		server's debug state, so it can be turned on against a server that is
		already up. A value other than ``"on"``/``"off"`` is refused by name
		rather than read as off -- a mistyped flag would look like a clean run
		with no frontier committed.
		"""
		return self._traj.commit_requested(
			self._debug_values()
		)

	def _trajectory_group_geometry(self) -> tuple:
		"""(G, this rank's rank-in-group, whether it leads its serve group).

		The KDA state is head-sharded across the G ranks of a serve group, so
		rank ``r`` of the group holds the ``r``-th consecutive head block --
		and therefore owns record units ``[r*U/g, (r+1)*U/g)`` of a snapshot.
		The group leader is ``decode_dp_group * G`` (``host_kv_owner_rank``),
		so within the group the leader is index 0 and this rank's position is
		simply ``rank % G`` -- the same arithmetic, read from the other end, so
		there is no second notion of group membership.
		"""
		return self._traj.group_geometry(
			decode_attn_tp_size=self._decode_attn_tp_size(), rank=self.rank
		)

	def _get_trajectory_frontier_committer(self):
		"""One trajectory-frontier committer per rank, built on first use.

		The snapshot arena shares the pool-segment negative pseudo-sid
		namespace (``_next_pool_segment_sid``), so the two Host-page
		mechanisms cannot collide, and its page geometry comes from the
		prefix-cache runtime config -- the same ``host_page_bytes_all_layers``
		the frontier charge is expressed in.
		"""
		runtime = self.prefix_cache_runtime_config
		return self._traj.build_committer(
			rank=self.rank,
			runtime=runtime,
			group_geometry=self._trajectory_group_geometry(),
			unit_count=self._trajectory_record_unit_count(),
			host_views_provider=self._host_views_by_group,
			next_pseudo_sid=self._next_pool_segment_sid,
		)

	def _trajectory_record_unit_count(self) -> int:
		"""U: the head-unit count every trajectory record splits into.

		A property of the MODEL for the life of the server: the largest
		attention group size among the family's implemented layouts
		(``SUPPORTED_LAYOUTS``) on this world, owned by
		``max_supported_attention_group_size``. Deriving it from the support
		table -- never from the group that happens to be serving -- is what
		makes a record written under one attention group size readable under
		every other implemented one.
		"""
		from batchgen.parallel_declaration import (
			max_supported_attention_group_size,
			read_supported_layouts,
		)

		return max_supported_attention_group_size(
			read_supported_layouts(self.parallel_manager),
			int(self.world_size),
		)

	# ============ Per-sequence KDA record lifecycle (方案甲) ============
	# The DEFAULT host lifecycle: every sequence of a model with recurrent
	# state goes through the host on ONE path, with no gate. Reservation at
	# prefill admission, write + GPU-slot free at the real prefill end,
	# restore at decode admission, release with the host KV at eviction and
	# completion. The prefix-reuse frontier channel above stays a separate,
	# debug-gated store for cross-request reuse; the two never share records.

	def _get_kda_record_store(self):
		"""The per-sequence KDA record store, or None for a stateless model.

		Built on first use like the frontier committer, but gate-free: it
		exists on every deployment whose model keeps recurrent state, prefix
		cache or not, so its page geometry comes from the host KV configs
		captured at init rather than the prefix-cache runtime config. It
		shares the negative pseudo-sid namespace and the Host-page machinery
		with the frontier committer, never its records.
		"""
		return self._traj.build_kda_record_store(
			rank=self.rank,
			group_geometry=self._trajectory_group_geometry(),
			unit_count=self._trajectory_record_unit_count(),
			host_views_provider=self._host_views_by_group,
			next_pseudo_sid=self._next_pool_segment_sid,
			page_tokens=self._host_kv_page_tokens,
			host_page_bytes_all_layers=self._host_kv_page_bytes_all_layers,
			shared_map_factory=self._kda_record_shared_map,
		)

	def _kda_record_shared_map(self, record_pages: int):
		"""Attach the node's durable KDA record map, sized exactly.

		The region is a server-owned memfd (it survives every pool
		restart); the first cohort whose model keeps recurrent state sizes
		it here to the exact figure its geometry needs, later cohorts
		validate that the persisted header matches theirs.  Capacity is the
		node's sequence capacity -- every sequence that can hold a record
		at once -- so a full map is an accounting bug by name, never a
		growth path.
		"""
		from batchgen.prefix_reuse.kda_record_map import (
			KDARecordMapGeometry,
			KDARecordSharedMap,
			attach_kda_record_map_region,
		)

		creator_pid, memfd_fd = self._kda_record_map_memfd_identity
		if self._traj.trajectory_book is None:
			raise RuntimeError(
				"the KDA record map is sized from the trajectory book's "
				"sequence capacity, which must exist before the first "
				"record store build"
			)
		geometry = KDARecordMapGeometry(
			capacity=int(
				self._traj.trajectory_book.reservation_total_capacity(
					self.model_context_length
				)
			),
			group_ids=tuple(
				sorted(int(g) for g in self._host_views_by_group())
			),
			pages_per_group=int(record_pages),
			unit_count=int(self._trajectory_record_unit_count()),
			host_page_bytes_all_layers=int(
				self._host_kv_page_bytes_all_layers
			),
		)
		region = attach_kda_record_map_region(
			creator_pid=creator_pid,
			memfd_fd=memfd_fd,
			required_bytes=KDARecordSharedMap.required_bytes(geometry),
		)
		return KDARecordSharedMap(
			region.buffer, geometry=geometry, lock=region
		)

	def _recover_kda_record_orphans(self) -> None:
		"""Pool startup: release the records a dead cohort left behind.

		The orphan this repairs: a record RETAINED before the restart has
		prefix-resident Host pages named only by the persisted map -- the
		cohort reconcile (``release_all_sequences``) recovers chain-owned
		pages but cannot name resident ones, and the host budget is one
		combined pool, so every orphan shrinks usable host KV until a cold
		restart.

		Runs on the node's local leader only, immediately after the host KV
		views attach and before any capacity read; the readiness barrier
		orders it before every rank's record-store build, so the stores
		rehydrate exactly the surviving entries.  The restart route fails
		every in-flight batch (#490), so the live set handed to the sweep
		is empty; a future keep-sequences restart passes its survivors
		through the same parameter.
		"""
		if self.local_rank != 0:
			return
		creator_pid, memfd_fd = self._kda_record_map_memfd_identity
		if memfd_fd < 0:
			# No server-owned region was published (a directly constructed
			# worker outside the server); there is nothing persisted to
			# recover and the store build will refuse to run without the
			# region if the model keeps recurrent state.
			return
		from batchgen.prefix_reuse.kda_record_map import (
			KDARecordSharedMap,
			attach_kda_record_map_region,
		)
		from batchgen.prefix_reuse.trajectory_commit import (
			HostKVSnapshotArenaAllocator,
		)
		from batchgen.worker import kda_lifecycle

		region = attach_kda_record_map_region(
			creator_pid=creator_pid, memfd_fd=memfd_fd
		)
		if region is None:
			# Size zero: nothing was ever persisted (first cohort, or a
			# model without recurrent state).
			return
		try:
			shared_map = KDARecordSharedMap.from_existing(
				region.buffer, lock=region
			)
			view = self.host_paged_kv_worker_view
			views = (
				view.views_by_group()
				if isinstance(view, DualHostKVCoordinator)
				else {0: view}
			)
			allocator = HostKVSnapshotArenaAllocator(
				host_views_provider=lambda: views,
				page_tokens=self._host_kv_page_tokens,
				host_page_bytes_all_layers=(
					self._host_kv_page_bytes_all_layers
				),
				next_pseudo_sid=self._next_pool_segment_sid,
			)
			kda_lifecycle.release_restart_orphans(
				shared_map, allocator, (), rank=self.rank
			)
		finally:
			region.close()

	def _kda_record_pages_per_sequence(self) -> int:
		"""Host pages ONE sequence's record reserves -- a model constant at
		fixed U; exactly 0 for a model without recurrent state."""
		store = self._get_kda_record_store()
		return 0 if store is None else int(store.record_pages)

	def _reserve_kda_records(self, owner_uuids) -> None:
		"""Admission: reserve each owned sequence's record pages, exactly.

		Runs inside the host-KV reservation transaction, on the host-KV owner
		of each sequence, after the KV pages allocated. The pure selection
		and the capacity preflight already charged these pages, so a refusal
		here (``KDARecordReservationUnavailable``, named) is an accounting
		bug surfacing -- it fails the transaction collectively and the wave
		stays queueing; a committed write can then never hit out-of-space.
		"""
		store = self._get_kda_record_store()
		if store is None:
			return
		for uuid in owner_uuids:
			seq = self.global_batch.get_sequence(uuid)
			store.reserve(int(seq.global_idx))

	def _rollback_kda_record_reservations(self, global_ids) -> None:
		"""Give back this wave's record reservations after a failed admission."""
		store = self._traj.kda_record_store
		if store is None:
			return
		store.rollback_reserved([int(gid) for gid in global_ids])

	def _kda_record_mirror_payload(self, uuids) -> dict:
		"""The owner's record arenas for the G>1 host-KV mirror."""
		store = self._traj.kda_record_store
		if store is None:
			return {}
		return store.mirror_payload([
			int(self.global_batch.get_sequence(uuid).global_idx)
			for uuid in uuids
		])

	def _adopt_kda_record_mirror(self, payload: dict) -> None:
		"""Follower side of the mirror: install the owner's record arenas."""
		if not payload:
			return
		store = self._get_kda_record_store()
		if store is None:
			raise RuntimeError(
				f"Rank {self.rank}: the serve-group leader mirrored "
				f"{len(payload)} KDA record arena(s) but this rank has no "
				"KDA state pool to serve them with"
			)
		store.adopt(payload)

	def _offload_kda_states_at_prefill_end(self, local_sequence_ids) -> None:
		"""Write every prefilled row's state into its record; free the slots.

		The sequence's REAL prefill end: after the prefix-reuse commit
		boundary (which still reads live slots) and before the wave's status
		flips to PREFILLED. Every rank of an owning group writes its own
		unit windows (synchronous pageable D2H, the snapshot reader's
		existing mechanism; no new stream machinery), then frees its rows'
		GPU slots -- which is what ends the slot's prefill-wave occupancy.
		"""
		from batchgen.worker import kda_lifecycle
		store = self._get_kda_record_store()
		if store is None or not local_sequence_ids:
			return
		sequences = []
		for local_idx in local_sequence_ids:
			uuid = self._local_to_uuid_map.get(local_idx)
			seq = (
				self.global_batch.get_sequence(uuid)
				if uuid is not None
				else None
			)
			if seq is None:
				continue
			sequences.append((int(seq.global_idx), int(seq.prompt_length)))
		kda_lifecycle.offload_prefill_states(
			store,
			self._traj.free_kda_sequences,
			sequences,
			rank=self.rank,
		)

	def _retain_kda_records_at_prefill_end(self) -> None:
		"""Post-barrier: the owner makes every written record resident.

		Runs right after the pass's unconditional ``dist.barrier()`` -- the
		same ordering point the frontier finalize uses -- so every rank of a
		serve group has returned from its own unit writes before the pages
		outlive their pseudo row. Mirrored records are the owner's to
		retain, so a follower retains nothing.
		"""
		store = self._traj.kda_record_store
		if store is None:
			return
		store.retain_written()

	def _restore_kda_states_for_decode(self, decode_uuids) -> None:
		"""Decode admission: restore first-entry rows from their records.

		A row still holding a live slot (ON_HOLD re-entry, continuing decode)
		carries newer state than its record and is left alone; a first entry
		from PREFILLED holds no slot and restores into a slot of the decode
		layout. A row with neither is state loss and raises by name.
		"""
		from batchgen.worker import kda_lifecycle
		store = self._get_kda_record_store()
		if store is None:
			return
		group_size, group_rank, _is_leader = self._trajectory_group_geometry()
		sequence_ids = [
			int(self.global_batch.get_sequence(uuid).global_idx)
			for uuid in decode_uuids
			if uuid in self._uuid_to_local_map
		]
		kda_lifecycle.restore_decode_states(
			store,
			sequence_ids,
			group_size=group_size,
			group_rank=group_rank,
			rank=self.rank,
		)

	def _trajectory_frontier_eviction_hook(self):
		"""The frontier eviction seam, or None when no frontier is committed.

		Returns the committer's hook only once a committer EXISTS, so the
		prefix eviction path keeps its exact previous behavior on every run
		that never turned the flag on.
		"""
		return self._traj.trajectory_frontier_eviction_hook()

	def _get_trajectory_restorer(self):
		"""M3 Slice 2 restorer, or None when no frontier has been committed.

		Deliberately does NOT construct a committer: with nothing committed on
		this rank every lookup is a guaranteed miss, so a lookup must not be
		the thing that builds the commit-side machinery (and must not raise
		``TrajectoryStateUnavailable`` on a deployment that has no KDA pool).
		The arena reader shares the committer's negative pseudo-sid namespace
		(``_next_pool_segment_sid``), so its read row cannot collide with a
		pool segment or with an arena being written.
		"""
		return self._traj.build_restorer(
			rank=self.rank,
			host_views_provider=self._host_views_by_group,
			next_pseudo_sid=self._next_pool_segment_sid,
		)

	def _trajectory_commit_tokens(self, seq) -> int:
		"""Page-aligned boundary this sequence would commit at, or 0.

		ONE owner of the figure, read by the config-time reservation and by the
		commit boundary, so the arena is sized for exactly the boundary that is
		later stored. Returns 0 when the prompt does not END on a publish
		boundary: Slice 1c refuses to store a snapshot whose live slot is ahead
		of the boundary it would claim, so such a sequence gets no arena at all
		and no rank writes a shard for it.
		"""
		return self._traj.commit_tokens(self.prefix_cache_runtime_config, seq)

	def _reserve_trajectory_arenas(self, uuids) -> dict:
		"""Pre-allocate each committing sequence's U-unit snapshot arena.

		Runs in prefill config, on the serve-group LEADER only, because the
		arena's page ids have to be on the host-KV mirror that runs at the end
		of that same config -- that mirror is the existing channel every rank
		uses to find its own shard window, and allocating later would leave the
		followers with no way to learn it without a new collective.

		The pages leave the Host free pool here, which is the R1 invariant
		unchanged: the boundary planner sees them gone and cannot double-promise
		them. Every arena reserved here is either consumed by a commit or given
		back by ``_finalize_trajectory_frontiers``.

		This is also where the committer takes its INSTALL DECISION, which is
		why the reservation is handed the frontier identity and not just a page
		count: the session key and the boundary are already known here, so a
		sequence whose frontier is already committed reserves nothing and pays
		neither the D2H nor the shard writes at the commit boundary.

		No-op at G==1: one rank owns the whole arena, so it allocates, writes
		and retains it inside the commit step exactly as before.
		"""
		group_size, _group_rank, is_leader = self._trajectory_group_geometry()
		if group_size <= 1 or not is_leader:
			return {}
		committer = self._get_trajectory_frontier_committer()
		runtime = self.prefix_cache_runtime_config
		page_tokens = int(runtime.group_specs[0].raw_page_tokens)
		payload = {}
		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None or not self._owns_host_kv(seq):
				continue
			commit_tokens = self._trajectory_commit_tokens(seq)
			if commit_tokens == 0:
				continue
			global_id = int(seq.global_idx)
			if global_id in committer.reserved_sequence_ids():
				continue
			arena = committer.reserve_arena(
				sequence_id=global_id,
				prefix_page_count=commit_tokens // page_tokens,
				namespace_digest=runtime.namespace_digest,
				# The same page-aligned prefix the commit boundary will pass,
				# so the decision taken here and the one taken at the barrier
				# are about the same frontier.
				frontier_token_ids=self._trajectory_tokens(
					seq, length=int(commit_tokens)
				).tolist(),
			)
			if arena is None:
				# Pool pressure, or a frontier that is already committed and
				# needs no second record: either way the committer named and
				# counted it, and this sequence gets no shard write this pass.
				continue
			payload[global_id] = {
				"pseudo_sid": int(arena.pseudo_sid),
				"unit_count": int(arena.unit_count),
				"pages_per_group": int(arena.pages_per_group),
				"capacity_bytes": int(arena.capacity_bytes),
				"pages": {
					int(group_id): [int(page) for page in pages]
					for group_id, pages in arena.page_ids_by_group.items()
				},
			}
		return payload

	def _trajectory_restore_payload(self) -> dict:
		"""The leader's frontier hits for this pass, for the mirror.

		A follower keeps no registry, so it restores on the LEADER's decision:
		one decision for the whole group means hit/miss and boundary cannot
		differ across ranks that must run prefill in lockstep.

		Only rows the wave PLANNED to restore are mirrored (their state
		carries the attachment's boundary as ``trajectory_restore_boundary``);
		every other attachment was declined when the wave was planned, and a
		row with no planned restore has no restore for a follower to apply.
		The leader's lookup agreement rides along for the follower's
		token-identity check.
		"""
		group_size, _group_rank, is_leader = self._trajectory_group_geometry()
		def _planned_boundary(global_id: int) -> int:
			state = self._prefix.prefix_sequence_states.get(int(global_id))
			return 0 if state is None else int(state.trajectory_restore_boundary)

		return self._traj.restore_payload(
			group_size=group_size,
			is_leader=is_leader,
			planned_boundary_for=_planned_boundary,
		)

	def _trajectory_session_summary(self) -> dict:
		"""This serve group's committed sessions, for the world map.

		Leader-only: the leader holds its group's ONE frontier registry (the
		1c single-registry ruling), so its view is the whole truth about the
		group and a follower has nothing of its own to publish. The summary is
		compact -- one (owning group, boundary, frontier index key) triple per
		session, no tokens -- and rides the host-KV mirror's existing
		world-wide object gather, so no collective is added.

		Published at mirror time, which is the END of a pass's prefill config,
		while this pass's own records are installed later at the post-barrier
		finalize. A session therefore becomes pinnable one pass after it is
		committed; a same-pass continuation could not hit anyway, since its
		record does not exist until finalize.
		"""
		group_size, _group_rank, is_leader = self._trajectory_group_geometry()
		return self._traj.session_summary(
			group_size=group_size, is_leader=is_leader, rank=self.rank
		)

	def _fold_trajectory_session_groups(self, gathered) -> None:
		"""Delegate the rank-identical fold to the trajectory owner."""
		self._traj.fold_session_groups(gathered, rank=self.rank)

	def _trajectory_session_residency(self, uuids, *, num_groups: int) -> dict:
		"""``{uuid: (owning group, boundary tokens)}`` for continuations.

		The cost-credit input of ``_assign_decode_dp_groups``; no group is
		stamped here. Already grouped sequences keep their group. Evicted
		re-entries use their saved group and never read node-local tokens here.

		Resolution is the map's, which probes the SAME
		``frontier_index_key`` derivation the registry index is built from, so
		nothing here re-implements the hashing or the boundary search. A miss
		returns nothing for that sequence and default assignment is unchanged.
		"""
		index = self._traj.trajectory_session_groups
		if not index:
			return {}
		if not self.enable_prefix_cache:
			return {}
		runtime = self.prefix_cache_runtime_config
		if runtime is None or self._traj.trajectory_book is None:
			return {}
		sequences = [self.global_batch.get_sequence(uuid) for uuid in sorted(uuids)]
		if not self._trajectory_commit_requested(
			[seq for seq in sequences if seq is not None]
		):
			return {}
		namespace_digest = runtime.namespace_digest
		residency = {}
		for seq in sequences:
			if seq is None or seq.decode_dp_group is not None:
				continue
			if seq.evicted_from_dp_group is not None:
				continue
			if not self._traj.trajectory_book.has_sequence(seq.uuid):
				# No trajectory reservation: the prompt is not readable yet, so
				# this sequence cannot supply a residency credit yet.
				continue
			entry = index.resolve(
				namespace_digest=namespace_digest,
				prompt_token_ids=self._trajectory_tokens(
					seq, length=seq.prompt_length
				).tolist(),
			)
			if entry is None:
				continue
			if not 0 <= int(entry.owning_group_id) < int(num_groups):
				raise RuntimeError(
					f"Rank {self.rank}: session {entry.session_key} is owned "
					f"by serve group {entry.owning_group_id}, which does not "
					f"exist in a {int(num_groups)}-group world"
				)
			residency[seq.uuid] = (int(entry.owning_group_id), int(entry.boundary_tokens))
		return residency

	def _trajectory_arena_from_payload(self, entry: dict):
		"""Rebuild the leader's arena object from its mirrored page ids."""
		return self._traj.arena_from_payload(entry)

	def _adopt_mirrored_trajectory_arenas(self, arenas: dict) -> None:
		"""Follower side: take the leader's arenas for this pass."""
		if not arenas:
			return
		committer = self._get_trajectory_frontier_committer()
		self._traj.adopt_mirrored_arenas(arenas, committer=committer)

	def _lookup_trajectory_frontiers(self, uuids) -> None:
		"""M3 Slice 2 admission lookup, beside the prefix-cache lookup.

		Runs on the sequences this rank owns the Host KV for -- the same filter
		the prefix lookup and the frontier COMMIT use, so a record is only ever
		probed on the rank whose registry holds it and whose node holds its
		arena pages. A hit takes a reference immediately; the reference is what
		keeps the record un-evictable until the restore finishes.

		Group affinity is M2's, not a new mechanism: ``decode_dp_group`` is
		already stamped and ``_assign_decode_dp_groups`` is idempotent (a
		sequence that carries a group keeps it), which is exactly how an
		evicted re-entry stays on the ranks holding its head-sharded KDA state.
		The restore asserts the record's owning group against that stamp rather
		than re-deriving an affinity of its own.
		"""
		restorer = self._get_trajectory_restorer()
		if restorer is None:
			return
		namespace_digest = self.prefix_cache_runtime_config.namespace_digest
		for uuid in uuids:
			seq = self.global_batch.get_sequence(uuid)
			if seq is None or not self._owns_host_kv(seq):
				continue
			global_id = int(seq.global_idx)
			if global_id in self._traj.trajectory_attachments:
				# Back-to-back prefill of the same row: the earlier attachment
				# is still live, so do not take a second reference for it.
				continue
			attachment = restorer.lookup(
				namespace_digest=namespace_digest,
				prompt_token_ids=self._trajectory_tokens(
					seq, length=seq.prompt_length
				).tolist(),
				sequence_id=global_id,
			)
			if attachment is not None:
				self._traj.trajectory_attachments[global_id] = attachment

	def _restore_trajectory_frontiers(self, local_indices) -> None:
		"""Restore every pinned snapshot into its KDA slot before prefill.

		THE ordering guarantee: this runs in the worker's host-side sequence
		before any suffix-prefill kernel of the wave is launched, and the slot
		write is a ``copy_`` from pageable host memory on the current stream,
		so the restored bytes are in the slot before the forward reads it.

		Empty whenever the flag is off -- nothing is attached and no row is
		planned to restore, so this is one state lookup per row and a return.

		Executes the wave plan's decision, it does not take one: every
		attachment still live here belongs to a row the plan materialized
		(``trajectory_restore_boundary``), because the plan declined all the
		others. One that is not is a broken invariant and is raised, after
		its reference is consumed.

		The converse is raised too. A planned row's compute starts at the
		boundary and the wave is already built around that start, so a
		planned row must reach the forward with its restored state: one with
		no source to restore from (no live attachment on the rank holding the
		registry, no mirrored leader decision on a follower) fails here as
		``TrajectoryPlannedRestoreFailed``, and every refusal inside the
		restore of a planned row fails loud the same way.
		"""
		from batchgen.prefix_reuse.trajectory_restore import (
			DECLINE_NOT_PLANNED,
			FAIL_NO_RESTORE_SOURCE,
			TrajectoryPlannedRestoreFailed,
		)

		for local_idx in local_indices:
			uuid = self._local_to_uuid_map.get(local_idx)
			seq = (
				self.global_batch.get_sequence(uuid)
				if uuid is not None
				else None
			)
			if seq is None:
				continue
			global_id = int(seq.global_idx)
			state = self._prefix.prefix_sequence_states.get(global_id)
			planned = 0 if state is None else int(state.trajectory_restore_boundary)
			if (
				planned
				and global_id not in self._traj.trajectory_attachments
				and global_id not in self._traj.trajectory_mirrored_restores
			):
				raise TrajectoryPlannedRestoreFailed(
					reason=FAIL_NO_RESTORE_SOURCE,
					detail=(
						"the wave plan restores this row but the restore seam "
						"holds neither its live attachment nor a mirrored "
						"leader decision for it"
					),
					rank=self.rank,
					sequence_id=global_id,
					session_key="unknown",
					boundary_tokens=planned,
				)
		if self._traj.trajectory_mirrored_restores:
			self._restore_mirrored_trajectory_units(local_indices)
		if not self._traj.trajectory_attachments:
			return
		restorer = self._get_trajectory_restorer()
		if restorer is None:
			raise RuntimeError(
				f"Rank {self.rank}: {len(self._traj.trajectory_attachments)} live "
				"trajectory attachment(s) reached the restore seam but this "
				"rank has no restorer; their planned rows would run without "
				"their restored state"
			)

		for local_idx in local_indices:
			uuid = self._local_to_uuid_map.get(local_idx)
			seq = (
				self.global_batch.get_sequence(uuid)
				if uuid is not None
				else None
			)
			if seq is None:
				continue
			attachment = self._traj.trajectory_attachments.pop(
				int(seq.global_idx), None
			)
			if attachment is None:
				continue
			state = self._prefix.prefix_sequence_states.get(int(seq.global_idx))
			if state is None or not int(state.trajectory_restore_boundary):
				restorer.decline(
					attachment,
					reason=DECLINE_NOT_PLANNED,
					detail="reached the restore seam with no planned restore",
				)
				raise RuntimeError(
					f"Rank {self.rank}: sequence {int(seq.global_idx)} reached "
					"the trajectory restore with a live attachment its wave "
					"plan never planned; the plan must decline it"
				)
			restorer.restore(
				attachment,
				serving_group_id=int(seq.decode_dp_group or 0),
				# The position the suffix prefill will start at, which the plan
				# set to the snapshot boundary.
				compute_cached_tokens=int(state.compute_cached_tokens),
			)

	def _restore_mirrored_trajectory_units(self, local_indices) -> None:
		"""Follower side of the restore: this rank's units, leader's decision.

		A follower holds no frontier record -- the leader's registry is the
		group's only one, so a leader-side eviction can never leave a stale
		record here pointing at freed arena pages. What it holds is the hit the
		leader mirrored for this pass, which is why the whole group restores or
		recomputes together.
		"""
		mirrored = self._traj.trajectory_mirrored_restores
		if not mirrored:
			return
		# Build the committer FIRST. It is this rank's only source of the
		# snapshot layout, and ``_get_trajectory_restorer`` refuses to build
		# one for itself -- so without this a follower whose leader mirrored a
		# hit but no arena this pass would find no restorer and skip the
		# restore silently, while its peers restored. That is the divergence
		# the mirrored decision exists to prevent, so it must not be
		# reintroduced by construction order.
		committer = self._get_trajectory_frontier_committer()
		restorer = self._get_trajectory_restorer()
		if restorer is None:
			raise RuntimeError(
				f"Rank {self.rank}: its serve-group leader mirrored "
				f"{len(mirrored)} trajectory restore(s) but this rank has no "
				"restorer; the group's prefill would diverge"
			)
		for local_idx in local_indices:
			uuid = self._local_to_uuid_map.get(local_idx)
			seq = (
				self.global_batch.get_sequence(uuid)
				if uuid is not None
				else None
			)
			if seq is None:
				continue
			entry = mirrored.pop(int(seq.global_idx), None)
			if entry is None:
				continue
			state = self._prefix.prefix_sequence_states.get(int(seq.global_idx))
			restorer.restore_mirrored_units(
				sequence_id=int(seq.global_idx),
				arena=self._trajectory_arena_from_payload(entry),
				layout=committer.unit_layout,
				session_key=str(entry["session_key"]),
				boundary_tokens=int(entry["boundary_tokens"]),
				lcp_tokens=int(entry["lcp_tokens"]),
				owning_group_id=int(entry["owning_group_id"]),
				serving_group_id=int(seq.decode_dp_group or 0),
				compute_cached_tokens=(
					int(state.compute_cached_tokens) if state is not None else 0
				),
			)

	def _trajectory_restore_fields(self) -> dict:
		"""Drain-counter fields, or empty when the path never ran."""
		return self._traj.restore_fields()

	def _resident_frontier_page_ids(self, *, token_ids, commit_tokens):
		"""Resident Host pages backing a committed prefix, per KV group.

		``retain_inserted_prefix_pages`` reports only the pages THIS commit
		inserted; a frontier whose leading nodes already existed is backed by
		the coordinator's older pages. A frontier record has to name the pages
		eviction will actually report, or it would outlive them, so the set is
		read back from the coordinator. ``estimate_lookup`` is the read-only
		form (it takes no attachment), and the commit's own active attachment
		already protects the nodes while this runs. ``None`` means the
		coordinator does not hold the whole prefix as resident pages.
		"""
		runtime = self.prefix_cache_runtime_config
		estimate = self.prefix_cache_coordinator.estimate_lookup(
			list(runtime.namespace_digest),
			[int(token_id) for token_id in token_ids[: int(commit_tokens)]],
		)
		if int(estimate.common_cached_tokens) != int(commit_tokens):
			return None
		pages = {}
		for span in estimate.materialization_spans:
			pages[int(span.group_id)] = [
				int(getattr(page, "page_id", page)) for page in span.pages
			]
		if len(pages) != len(runtime.group_specs):
			return None
		return pages

	def _write_trajectory_units(self, local_sequence_ids) -> None:
		"""Follower side of the commit boundary: write THIS rank's units.

		Runs on every rank of a head-sharded serve group that is NOT the
		host-KV leader. It mutates no allocator state: the arena's pages were
		allocated by the leader and mirrored here, and the write narrows this
		rank's own page-table row to its own unit windows before copying into
		them.

		Which sequences get their units written is the LEADER's decision,
		carried here as the set of arenas it mirrored, so the ranks of a group
		cannot disagree about which frontiers exist.
		"""
		group_size, group_rank, is_leader = self._trajectory_group_geometry()
		if group_size <= 1 or is_leader or not self._traj.trajectory_arena_payload:
			return
		committer = self._get_trajectory_frontier_committer()
		for local_idx in local_sequence_ids:
			uuid = self._local_to_uuid_map.get(local_idx)
			seq = (
				self.global_batch.get_sequence(uuid)
				if uuid is not None
				else None
			)
			if seq is None:
				continue
			global_id = int(seq.global_idx)
			if global_id not in self._traj.trajectory_arena_payload:
				continue
			commit_tokens = self._trajectory_commit_tokens(seq)
			if commit_tokens == 0:
				continue
			token_ids = self._trajectory_tokens(
				seq, length=seq.prompt_length
			).tolist()
			try:
				committer.write_units(
					sequence_id=global_id,
					frontier_token_ids=token_ids[:commit_tokens],
					prompt_token_count=len(token_ids),
				)
			except Exception:
				# A unit write is a memcpy into pages this rank already holds
				# the ids of: the only way it fails is a bug, and a bug here
				# would leave the leader installing a record whose units are
				# missing. Named and re-raised rather than degraded.
				logging.exception(
					"[TRAJECTORY_FRONTIER] Rank %s group_rank=%s/%s FAILED to "
					"write its snapshot units for sequence %s; the group's "
					"frontier must not be installed",
					self.rank,
					group_rank,
					group_size,
					global_id,
				)
				raise

	def _finalize_trajectory_frontiers(self) -> None:
		"""Install every pending frontier; give back every unused arena.

		THE post-barrier step. It is called immediately after the pass's
		existing unconditional ``dist.barrier()``, which is the ordering point
		that makes a G-shard record sound: every rank of every serve group has
		returned from its own shard write before any rank reaches here, so a
		record installed now binds a COMPLETE snapshot. Before the barrier no
		record exists at all, so a crash, a rejected wave or any named skip
		leaves the previously committed frontier exactly as it was.

		No-op at G==1, where the commit step installs its own record: one rank
		owns the whole arena and there is nothing to wait for.
		"""
		committer = self._traj.trajectory_frontier_committer
		if committer is None:
			return
		group_size, _group_rank, _is_leader = self._trajectory_group_geometry()
		if group_size <= 1:
			return
		try:
			outcome = committer.finalize()
		except Exception:
			logging.exception(
				"[TRAJECTORY_FRONTIER] Rank %s: finalizing the pass's frontier "
				"records failed; previously committed frontiers are unchanged",
				self.rank,
			)
			return
		self._traj.trajectory_arena_payload = {}
		if outcome.installed or outcome.rolled_back_sequence_ids or outcome.failed_sequence_ids:
			logging.info(
				"[TRAJECTORY_FRONTIER] Rank %s finalize: installed=%s "
				"rolled_back=%s deduped=%s failed=%s dedup_total=%s",
				self.rank,
				[item.session_key for item in outcome.installed],
				list(outcome.rolled_back_sequence_ids),
				list(outcome.deduped_sequence_ids),
				list(outcome.failed_sequence_ids),
				committer.dedup_skips(),
			)

	def _commit_trajectory_frontier(self, *, seq, token_ids, commit_tokens):
		"""M3 Slice 1b: snapshot the KDA slot into Host KV pages (flag-gated).

		Runs INSIDE the retention transaction, after ``retain_inserted_prefix
		_pages`` and its ``host_owned_pages`` deduction. Per R1 the snapshot
		bytes go into Host KV pages taken from the SAME allocator, so
		``host_owned_pages`` is not touched here and nothing is credited back
		to it when the snapshot is freed.
		"""
		pages = self._resident_frontier_page_ids(
			token_ids=token_ids, commit_tokens=commit_tokens
		)
		if pages is None:
			logging.info(
				"[%s] rank=%s seq=%s SKIPPED frontier commit: the coordinator "
				"does not hold all %s committed tokens as resident pages in "
				"every KV group",
				self._traj.FRONTIER_PREFIX,
				self.rank,
				seq.global_idx,
				int(commit_tokens),
			)
			return None
		committer = self._get_trajectory_frontier_committer()
		return committer.commit(
			namespace_digest=self.prefix_cache_runtime_config.namespace_digest,
			frontier_token_ids=token_ids[: int(commit_tokens)],
			page_ids_by_group=pages,
			# Group affinity: the KDA state is head-sharded for the layout its
			# decode group holds, so a snapshot is only restorable into that
			# group (same invariant as today's re-entry pinning).
			owning_group_id=int(seq.decode_dp_group or 0),
			sequence_id=seq.global_idx,
			# Slice 1c's boundary identity: the live slot holds the state after
			# every token the prefill just ran, so it only describes this
			# boundary when the two are the same number.
			prompt_token_count=len(token_ids),
		)

	def _commit_prefix_cache_for_prefill(
		self, local_sequence_ids: Sequence[int]
	) -> None:
		"""Publish completed prompt pages after every D2H offload retires."""

		if not self.enable_prefix_cache or not local_sequence_ids:
			return
		from batchgen.prefix_reuse.commit import (
			build_prefix_commit_request,
			collect_group_pages_for_commit,
			retain_inserted_prefix_pages,
		)
		from batchgen.prefix_reuse.eviction import (
			commit_prefix_pages_with_capacity_retry,
		)

		host_views = self._host_views_by_group()
		runtime = self.prefix_cache_runtime_config
		page_size = int(runtime.group_specs[0].raw_page_tokens)
		page_tokens_by_group = {
			int(spec.group_id): int(spec.raw_page_tokens)
			for spec in runtime.group_specs
		}
		# ONE guard for the whole pass: with the flag off nothing below changes.
		commit_sequences = [
			self.global_batch.get_sequence(self._local_to_uuid_map[local_idx])
			for local_idx in local_sequence_ids
		]
		trajectory_frontier = self._trajectory_commit_requested(
			commit_sequences
		)
		if trajectory_frontier:
			# M3 Slice 1c: at G>1 every rank of the serve group snapshots its
			# own head shard, so the followers do their write here too. The
			# loop below stays leader-only (it publishes prefix pages and moves
			# host_owned_pages, which exactly one rank may do).
			self._write_trajectory_units(local_sequence_ids)
		for local_idx in local_sequence_ids:
			uuid = self._local_to_uuid_map[local_idx]
			seq = self.global_batch.get_sequence(uuid)
			if not self._owns_host_kv(seq):
				continue
			token_ids = self._trajectory_tokens(
				seq, length=seq.prompt_length
			).tolist()
			commit_tokens = (
				len(token_ids) // runtime.publish_boundary_tokens
			) * runtime.publish_boundary_tokens
			if commit_tokens == 0:
				continue
			pages = collect_group_pages_for_commit(
				worker_views_by_group=host_views,
				sequence_id=seq.global_idx,
				commit_tokens=commit_tokens,
				raw_page_tokens_by_group=page_tokens_by_group,
			)
			request = build_prefix_commit_request(
				namespace_digest=runtime.namespace_digest,
				token_ids=token_ids,
				publish_boundary_tokens=runtime.publish_boundary_tokens,
				pages_by_group=pages,
			)
			if request is None:
				continue

			commit_outcome = commit_prefix_pages_with_capacity_retry(
				request=request,
				coordinator=self.prefix_cache_coordinator,
				worker_views_by_group=host_views,
				max_scan_nodes=runtime.max_nodes,
				frontier_hook=self._trajectory_frontier_eviction_hook(),
			)
			result = commit_outcome.commit_result
			commit_handle = int(result.active_attachment_handle)
			if result.inserted_nodes and not commit_handle:
				raise RuntimeError(
					"prefix commit inserted pages without protecting the active sequence"
				)
			if commit_handle:
				# Keep the new resident pages pinned until this sequence releases
				# its Host page table, including during back-to-back prefill.
				state = self._prefix.prefix_sequence_states.get(seq.global_idx)
				if state is None:
					self.prefix_cache_coordinator.release_attachment(commit_handle)
					raise RuntimeError(
						"prefix commit has no active sequence state"
					)
				self._prefix.append_commit_handle(seq.global_idx, commit_handle)
			retained = retain_inserted_prefix_pages(
				commit_result=result,
				request=request,
				worker_views_by_group=host_views,
				sequence_id=seq.global_idx,
			)
			# Retained pages left the sequence chain for prefix residency. Every
			# group retains the same page count; host_owned_pages counts one.
			# Leader-only at G>1: the followers adopt the result at the
			# post-prefill _sync_sequence_metadata (host_kv_owner_reports).
			seq.share_owned_pages(
				len(retained.get(0, ())), where="prefix commit retain"
			)
			if trajectory_frontier:
				# M3 Slice 1b, inside this same transaction: the snapshot's
				# Host pages come from the SAME allocator, so the deduction
				# above is the only host_owned_pages move at this boundary.
				self._commit_trajectory_frontier(
					seq=seq,
					token_ids=token_ids,
					commit_tokens=commit_tokens,
				)
			logging.info(
				"[PREFIX_CACHE] Rank %s committed sequence=%s tokens=%s "
				"inserted_nodes=%s retained_pages=%s",
				self.rank,
				seq.global_idx,
				result.committed_tokens,
				result.inserted_nodes,
				sum(len(value) for value in retained.values()),
			)
			if self.prefix_cache_debug_stats:
				eviction = commit_outcome.eviction_result
				self._emit_prefix_cache_metric(
					"prefix_host_commit",
					sequence_id=int(seq.global_idx),
					committed_tokens=int(result.committed_tokens),
					inserted_nodes=int(result.inserted_nodes),
					existing_nodes=int(result.existing_nodes),
					retained_pages=sum(
						len(value) for value in retained.values()
					),
					retry_evicted_nodes=(
						int(eviction.evicted_nodes)
						if eviction is not None
						else 0
					),
					retry_protected_nodes=(
						int(eviction.protected_nodes)
						if eviction is not None
						else 0
					),
					retry_freed_group_entries=(
						int(eviction.freed_group_entries)
						if eviction is not None
						else 0
					),
					retry_freed_page_handles=(
						int(eviction.freed_page_handles)
						if eviction is not None
						else 0
					),
					**self._prefix_host_resource_fields(),
				)

	# ============ Prefill and Decode ============

	def prefill(self, batch: list[int]):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		# PrefillEngine is stateless; this lazy path (shared by every delegator) only serves test fakes built without __init__ -- deliberate, not a special-case branch.
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillBatchForwardContext
		# Read HERE, not from a held snapshot: the model, its config and the
		# weight-copy pipeline are bound and dropped with the phase.
		return engine.prefill(
			PrefillBatchForwardContext(
				rank=self.rank,
				torch_device=self.torch_device,
				model=self.model,
				model_config=self.model_config,
				engine_config=self.engine_config,
				pool=self.global_batch,
				local_to_uuid=self._local_to_uuid_map,
				_weight_passes=self._weight_passes,
			),
			batch,
			# Nine collaborators, each this worker's own method of that name --
			# what the pre-move body called. The deepseek-family name reader
			# is one of them: removing model-specific branches is Phase E2's,
			# so the branch is kept and only its route changes.
			_bind_prefill_host_views=self._bind_prefill_host_views,
			_prefill_deepseek_family_name=self._prefill_deepseek_family_name,
			_trajectory_tokens=self._trajectory_tokens,
			feed_watchdog=self.feed_watchdog,
			_bind_prefill_step_metadata=self._bind_prefill_step_metadata,
			_bind_prefill_step_batch=self._bind_prefill_step_batch,
			_select_tokens=self._select_tokens,
			_append_trajectory_batch=self._append_trajectory_batch,
			_should_stop_at_eos=self._should_stop_at_eos,
		)

	def prefill_prepacked(self, batch: list[int]):
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillPrepackedRunContext
		# Read HERE, not from a held snapshot: the model, its config, the
		# prefix cache handles and the weight-copy pipeline are bound and
		# dropped with the phase, and the planned wave and the aligned global
		# pass count are rebound per batch.
		return engine.prefill_prepacked(
			PrefillPrepackedRunContext(
				rank=self.rank,
				world_size=self.world_size,
				torch_device=self.torch_device,
				model=self.model,
				model_config=self.model_config,
				engine_config=self.engine_config,
				pool=self.global_batch,
				local_to_uuid=self._local_to_uuid_map,
				parallel_manager=self.parallel_manager,
				core_engine=self.core_engine,
				prefix=self._prefix,
				prefix_coordinator=self.prefix_cache_coordinator,
				prefix_runtime=self.prefix_cache_runtime_config,
				prefix_cache_debug_stats=self.prefix_cache_debug_stats,
				_weight_passes=self._weight_passes,
				_prefill_pool_wave=self._prefill_pool_wave,
				# The pass alignment that precedes a resident-EP prefill binds
				# this; the pre-move body read it with the same default, so the
				# default lives here rather than turning "absent" into an
				# AttributeError at the context.
				_prefill_global_passes=getattr(
					self, "_prefill_global_passes", None
				),
				_phase_prefill_debug=self._phase_prefill_debug,
			),
			batch,
			# The engine never reaches into the worker for the cap: the
			# delegator resolves the server mode's one cap and hands it over
			# explicitly.
			token_cap=self._server_prefill_token_cap(),
			# Twenty-two collaborators, each this worker's own method of that
			# name -- what the pre-move body called. Five are model-named
			# readers/emitters: removing model-specific branches from the
			# worker and the engines is a separate phase, so the branches are
			# kept and only their route changes. The shared model pass is one
			# of them: it no longer accepts the worker, so this delegator hands
			# over the worker's own same-name delegator, which builds the
			# pass's context and supplies the unsharded-gather recorder.
			_bind_prefill_host_views=self._bind_prefill_host_views,
			_prefill_prepacked_pool=self._prefill_prepacked_pool,
			_prefill_deepseek_family_name=self._prefill_deepseek_family_name,
			_trajectory_tokens=self._trajectory_tokens,
			_plan_prefill_micro_batches=self._plan_prefill_micro_batches,
			_debug_flag_enabled=self._debug_flag_enabled,
			_k3_prefill_profile_flag_name=self._k3_prefill_profile_flag_name,
			_glm5_lmhead_fp32_flag_name=self._glm5_lmhead_fp32_flag_name,
			feed_watchdog=self.feed_watchdog,
			_sync_prefill_moe_rank_counts=self._sync_prefill_moe_rank_counts,
			_prefix_materialization_kv_config=self._prefix_materialization_kv_config,
			_new_prefill_temporary_gpu_kv_manager=self._new_prefill_temporary_gpu_kv_manager,
			_install_prefill_prepack_metadata=self._install_prefill_prepack_metadata,
			_prefill_model_pass=self._prefill_model_pass,
			_select_tokens=self._select_tokens,
			_retire_prefill_pending_offloads=self._retire_prefill_pending_offloads,
			_close_prefix_materialization=self._close_prefix_materialization,
			_clear_prefill_prefix_materialization=self._clear_prefill_prefix_materialization,
			_emit_k3_prefill_profile_log=self._emit_k3_prefill_profile_log,
			_reset_prefill_prepack_metadata=self._reset_prefill_prepack_metadata,
			_log_prefill_timing=self._log_prefill_timing,
			_write_prefill_tokens=self._write_prefill_tokens,
		)

	def _write_prefill_tokens(self, batch: list[int], new_tokens: torch.Tensor) -> torch.Tensor:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_prefill_engine", None)
		if engine is None:
			from batchgen.worker.prefill_engine import PrefillEngine
			engine = PrefillEngine()
			self._prefill_engine = engine
		from batchgen.worker.prefill_engine import PrefillTokenWritebackContext
		# Read HERE, not from a held snapshot: both prefill drivers end on this
		# call and the local map is rebuilt per batch.
		return engine._write_prefill_tokens(
			PrefillTokenWritebackContext(
				rank=self.rank,
				pool=self.global_batch,
				local_to_uuid=self._local_to_uuid_map,
			),
			batch,
			new_tokens,
			# Both are this worker's own methods of that name.
			_append_trajectory_token=self._append_trajectory_token,
			_should_stop_at_eos=self._should_stop_at_eos,
		)

	# ============ PREFILL MODEL-STATE BINDER (S5b) ============
	# The worker implements PrefillModelStateBinder (batchgen/worker/prefill_engine.py):
	# every model-wrapper class-state statement the moved prefill bodies made
	# stays here, one method per contiguous run of the original body, moved
	# verbatim; PrefillEngine calls each at its run's former position, so the
	# engine module never names a model wrapper.

	def _bind_prefill_host_views(self) -> None:
		"""Bind the host KV worker views the prefill forward offloads through."""
		phase_state.bind_decode_entry(
			AttnWrapperBase,
			host_paged_kv_worker_view=getattr(self.core_engine, "host_paged_kv_worker_view", None),
			host_paged_kv_worker_view_aux=getattr(self, "host_paged_kv_worker_view_aux", None),
		)

	def _bind_prefill_pool_segments(self, wave) -> None:
		"""Bind one pool wave's views, pool, segment sids and loaded segments."""
		phase_state.bind_decode_entry(
			AttnWrapperBase,
			host_paged_kv_worker_view=getattr(self.core_engine, "host_paged_kv_worker_view", None),
			host_paged_kv_worker_view_aux=getattr(self, "host_paged_kv_worker_view_aux", None),
		)
		phase_state.bind_prefill_pool(
			AttnWrapperBase,
			prefill_pool=wave.pool,
			# A recurrent layer forks a row's state from its parent segment's
			# state slot, which is keyed by that segment's pseudo sequence id.
			prefill_pool_segment_sids=wave.segment_sids,
			# A LOADED segment ran no row, so it left no recurrent state to
			# fork: its reader resumes from the slot the trajectory restore
			# bound before this wave, which the level cut verifies.
			prefill_pool_materialized_segments=tuple(
				sorted(wave.materialized)
			),
		)

	def _bind_prefill_pool_layer_state(self, wave, pool_layout) -> None:
		"""Bind the wave's pool layer map and its fresh offload recorder."""
		phase_state.bind_prefill_pool(
			AttnWrapperBase,
			prefill_pool_layer_map=(
				tuple(pool_layout()["layer_map"]) if pool_layout is not None else None
			),
			# Always reassigned, never left over: a wave that died before its
			# verification point cannot leak its records into the next one.
			prefill_pool_offload_recorder=(
				self._new_pool_offload_check_recorder(wave)
			),
		)

	def _install_prefill_pool_rows(self, rows, host_ids, host_starts) -> None:
		"""Install one pool chunk's packed-row metadata on the attention wrappers."""
		phase_state.bind_prepack(
			AttnWrapperBase,
			prepack_mode=True,
			prepack_cu_seqlens=rows.cu_seqlens_q,
			prepack_max_seqlen=rows.max_seqlen_q,
			prepack_num_sequences=len(rows.items),
			prepack_seq_lengths=[item.tokens for item in rows.items],
		)
		phase_state.bind_step(
			AttnWrapperBase,
			position_ids=rows.position_ids,
			cur_batch=host_ids,
		)
		phase_state.bind_prefill_pool(
			AttnWrapperBase,
			prefill_pool_batch=rows,
			prefill_pool_row_starts=host_starts,
		)

	def _drop_prefill_pool_offload_recorder(self) -> None:
		"""Drop the wave's offload recorder (not handed to verification)."""
		phase_state.bind_prefill_pool(
			AttnWrapperBase, prefill_pool_offload_recorder=None
		)

	def _unbind_prefill_pool_segments(self) -> None:
		"""Clear every pool-wave binding the wrappers carried for the wave."""
		phase_state.bind_prefill_pool(
			AttnWrapperBase,
			prefill_pool=None,
			prefill_pool_batch=None,
			prefill_pool_row_starts=None,
			prefill_pool_segment_sids=None,
			prefill_pool_materialized_segments=(),
			prefill_pool_layer_map=None,
		)
		phase_state.bind_prepack(
			AttnWrapperBase,
			prepack_mode=False,
			prepack_cu_seqlens=None,
			prepack_max_seqlen=None,
			prepack_num_sequences=None,
			prepack_seq_lengths=None,
		)

	def _bind_prefill_step_metadata(self, attention_mask) -> None:
		"""Bind one padded prefill micro-batch's mask and derived positions."""
		phase_state.bind_step(
			Attn_Wrapper,
			attention_mask=attention_mask,
			position_ids=create_position_ids_from_attention_mask(
				attention_mask
			),
		)

	def _bind_prefill_step_batch(self, cur_batch_local) -> None:
		"""Bind the global sequence ids of one padded prefill micro-batch."""
		phase_state.bind_step(
			Attn_Wrapper,
			cur_batch=self._local_indices_to_global_seq_ids(cur_batch_local),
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
		"""Install one prepacked micro-batch's metadata on the wrappers."""
		phase_state.bind_prepack(
			Attn_Wrapper,
			prepack_mode=True,
			prepack_cu_seqlens=batch_cu_seqlens,
			prepack_max_seqlen=batch_max_seqlen,
			prepack_num_sequences=batch_num_seqs,
			prepack_seq_lengths=batch_seq_lengths,
		)
		phase_state.bind_step(
			Attn_Wrapper,
			position_ids=batch_position_ids_flat,
			cur_batch=prefill_sequence_spans_to_global_seq_ids(batch_spans),
		)

		# CRITICAL: Also bind to AttnWrapperBase for models using new wrapper system (GPT-OSS)
		# Without this, GPT-OSS uses _forward_prefill instead of _forward_prefill_prepacked,
		# which does NOT offload KV to host, causing decode to read garbage.
		phase_state.bind_prepack(
			AttnWrapperBase,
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
			prefill_prefix_materialization=(
				prefix_materialization
			),
		)
		phase_state.bind_step(
			AttnWrapperBase,
			position_ids=batch_position_ids_flat,
			cur_batch=Attn_Wrapper.cur_batch,
		)

	def _retire_prefill_pending_offloads(self, device, reason):
		"""Retire pending prefill KV offloads; returns the retired task count."""
		return AttnWrapperBase.retire_pending_prefill_offloads(
			device=device,
			reason=reason,
		)

	def _clear_prefill_prefix_materialization(self) -> None:
		"""Detach the released prefix materialization from the wrappers."""
		phase_state.bind_prepack(
			AttnWrapperBase, prefill_prefix_materialization=None
		)

	def _reset_prefill_prepack_metadata(self) -> None:
		"""Reset the prepack metadata after the prepacked forward loop."""
		phase_state.bind_prepack(
			Attn_Wrapper,
			prepack_mode=False,
			prepack_cu_seqlens=None,
			prepack_max_seqlen=None,
			prepack_num_sequences=None,
			prepack_seq_lengths=None,
		)

		# Also reset AttnWrapperBase for models using new wrapper system (GPT-OSS)
		phase_state.bind_prepack(
			AttnWrapperBase,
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

	# S5b model-name routing (spec F3): the moved prefill bodies read these
	# model-family constants through the worker so no model-name literal enters
	# batchgen/worker/. Each returns exactly the original string constant.

	def _prefill_deepseek_family_name(self) -> str:
		return "deepseek"

	def _k3_prefill_profile_flag_name(self) -> str:
		return "k3_prefill_profile"

	def _glm5_lmhead_fp32_flag_name(self) -> str:
		return "glm5_lmhead_fp32"

	def _new_prefill_temporary_gpu_kv_manager(self, gpu_config) -> GPUPagedKVCacheManager:
		# S5b carve-out #6 (spec §S5b): the engine module must stay importable
		# without the native kv_cache chain, so the temporary prefix-hit GPU KV
		# manager is constructed here, where the class is already imported.
		return GPUPagedKVCacheManager(
			config=gpu_config,
			device=self.local_rank,
		)

	def _emit_k3_prefill_profile_log(self, k3_profile_topk) -> None:
		"""Log the per-rank K3 prefill profile record (one JSON line)."""
		from batchgen.models.moonshotai.kimi_linear.k3.mxfp4_expert import (
			KimiK3MXFP4ExpertWrapper,
		)
		from batchgen.moe.streamed_sp8_mxfp4 import (
			StreamedSP8MXFP4MoELayer,
		)
		free_hbm, total_hbm = torch.cuda.mem_get_info(self.local_rank)
		# The top-k ``.cpu()`` transfers above have drained the compute stream.
		# Pending ingress events precede the ready events that stream waited on,
		# so every timing pair is complete before ``elapsed_time`` is queried.
		logging.info("[K3_PREFILL_PROFILE] %s", json.dumps({
			"rank": self.rank,
			"hbm": {
				"current_allocated_bytes": torch.cuda.memory_allocated(
					self.local_rank
				),
				"current_reserved_bytes": torch.cuda.memory_reserved(
					self.local_rank
				),
				"peak_allocated_bytes": torch.cuda.max_memory_allocated(
					self.local_rank
				),
				"peak_reserved_bytes": torch.cuda.max_memory_reserved(
					self.local_rank
				),
				"free_bytes": free_hbm,
				"total_bytes": total_hbm,
			},
			"weight_stream": self.core_engine.get_weight_stream_profile(),
			# The exact module counts of the profiled forward's passes.
			"weight_passes": self._weight_passes.totals,
			"expert_consumer": (
				KimiK3MXFP4ExpertWrapper.prefill_profile_snapshot()
			),
			"streamed_sp8": (
				StreamedSP8MXFP4MoELayer.prefill_profile_snapshot()
			),
			"logit_topk": k3_profile_topk,
		}, separators=(",", ":")))

	# ============ RANK-0 BOUNDARY DECISION COMPUTATION ============

	def _make_boundary_decision_request(
		self,
		decode_uuids: List[str],
		global_seq_state: Dict[str, Dict],
		global_candidate_info: Dict[str, Dict],
		per_rank_free: List[int],
		per_rank_total: List[int],
		chunk_size: int,
		per_node_host_stats: Optional[List[Dict[str, int]]],
	) -> BoundaryDecisionRequest:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._make_boundary_decision_request(
			self._decode_phase_context(),
			decode_uuids,
			global_seq_state,
			global_candidate_info,
			per_rank_free,
			per_rank_total,
			chunk_size,
			per_node_host_stats,
			getattr(self, "_decode_padding_bsz", 0) or 0,
		)

	def _compute_boundary_decisions(
		self,
		decode_uuids: List[str],
		global_seq_state: Dict[str, Dict],
		global_candidate_info: Dict[str, Dict],
		per_rank_free: List[int],
		per_rank_total: List[int],
		chunk_size: int,
		per_node_host_stats: Optional[List[Dict[str, int]]],
	) -> 'BoundaryDecisions':
		"""Compute the rank-0 page-boundary decision.

		Delegates to ``BoundaryHandler``; the NCCL gather that builds the
		input dicts and the broadcast/execution of the result stay on the
		worker (in ``_page_boundary_fast``).
		"""
		# STAYS on the worker: moves with the admission-policy seam (sub-project admission-policy-seam).
		return BoundaryHandler.compute_decisions(
			self._make_boundary_decision_request(
				decode_uuids, global_seq_state, global_candidate_info,
				per_rank_free, per_rank_total, chunk_size, per_node_host_stats,
			)
		)

	def _apply_boundary_decisions(
		self,
		decisions,
		decode_uuids: List[str],
		batch: List[int],
		gpu_manager,
		worker_view,
		global_seq_state,
		chunk_size: int,
		timing,
		boundary_start: float,
		t0: float,
	):
		"""Carry out the broadcast boundary decisions on this rank.

		The carry-out lives in ``BoundaryExecutor.apply`` and runs from the
		decode context. The worker supplies the completion outlet and keeps
		the pointer bundle of a load the carry-out launched.
		"""
		from batchgen.worker.admission.boundary_executor import BoundaryExecutor, CompletionIO
		*outcome, async_load_tensors = BoundaryExecutor().apply(
			self._decode_phase_context(),
			CompletionIO(
				gather_completed_tokens=self._gather_completed_tokens,
				report_completion=self._report_completion,
			),
			decisions, decode_uuids, batch, gpu_manager, worker_view,
			global_seq_state, chunk_size, timing, boundary_start, t0,
		)
		if async_load_tensors is not None:
			self._async_load_tensors = async_load_tensors
		return tuple(outcome)

	def _plan_boundary(self, decode_uuids: List[str], gpu_manager, timing, t0: float):
		"""Gather, decide on rank 0 and broadcast the page-boundary decisions.

		The work lives in ``BoundaryPlanner.plan`` and runs from the decode
		context. The worker supplies its completion rule and the decode
		padding batch size.
		"""
		from batchgen.worker.admission.boundary_planner import BoundaryPlanner
		return BoundaryPlanner().plan(
			self._decode_phase_context(),
			self._is_sequence_completed,
			getattr(self, "_decode_padding_bsz", 0) or 0,
			decode_uuids, gpu_manager, timing, t0,
		)

	def _page_boundary_fast(
		self,
		decode_uuids: List[str],
		batch: List[int],
		gpu_manager: GPUPagedKVCacheManager,
		pending_async_load_task: Optional[object],
		pending_load_uuids: List[str],
		pending_load_local_indices: List[int],
		pending_load_global_ids: List[int],
		cumulative_completed: int = 0,  # Track total completed so far
	) -> Tuple[List[str], List[int], Optional[object], List[str], List[int], List[int], FastBoundaryTimingStats, bool]:
		"""
		OPTIMIZED page boundary with consolidated collective operations.

		Reduces 10+ collectives to 2-3 by batching:
		1. Single all_gather_object for: sequence metadata + completion status + extension info + free pages
		2. One final barrier

		CRITICAL INVARIANTS FOR RANK ALIGNMENT:
		- All ranks must compute IDENTICAL decode_uuids, completed_uuids, onhold_uuids, new_load_uuids
		- Local operations (GPU page allocation, KV release) are rank-specific but globally coordinated
		- All decisions are based on gathered global state, not local state

		Returns:
			(decode_uuids, batch, new_async_task, new_load_uuids, new_load_local, new_load_global, timing, watermark_triggered)
		"""
		# STAYS on the worker: moves with the admission-policy seam (sub-project admission-policy-seam).
		# Completion, eviction and load decisions read every row's stop state;
		# a deferred step's tokens must already be consumed on this rank.
		self._require_decode_tokens_read("_page_boundary_fast")
		timing = FastBoundaryTimingStats()
		boundary_start = time.perf_counter()
		
		# ========== PHASE 0: Wait for pending async operations ==========
		t0 = time.perf_counter()
		timing.num_kv_append_tasks = self._wait_pending_kv_append_tasks(sync_distributed_errors=True)
		timing.wait_kv_append_ms = (time.perf_counter() - t0) * 1000
		
		# Validate the entry UUID set before any conditional pending-load/empty
		# return.  Otherwise one rank can return while another enters the Phase 1
		# all-gather, deadlocking the process group.  This is deliberately a
		# cheap object gather at the boundary; the normal non-empty path performs
		# the full payload gather below as its next collective.
		t_sync = time.perf_counter()
		if self.world_size > 1:
			local_decode_set = tuple(sorted(set(decode_uuids)))
			all_decode_sets = [None] * self.world_size
			dist.all_gather_object(all_decode_sets, local_decode_set)
			all_sets_equal = all(s == local_decode_set for s in all_decode_sets if s is not None)
			if not all_sets_equal:
				logging.error(
					f"Rank {self.rank}: decode_uuids DESYNC detected at boundary start: "
					f"rank_sets={all_decode_sets}"
				)
				raise RuntimeError(
					"[SCHED_INVARIANT] decode UUID set diverged before boundary "
					"pending-load/empty handling"
				)
		timing.sync_decode_uuids_ms = (time.perf_counter() - t_sync) * 1000
		
		# Integrate previous async load if any
		if pending_load_uuids:  # ALL ranks have identical pending_load_uuids
			t0 = time.perf_counter()

			if BATCHGEN_CB_DEBUG:
				logging.debug(
					f"Rank {self.rank}: Integrating {len(pending_load_uuids)} async-loaded sequences"
				)

			if pending_async_load_task is not None:
				pending_async_load_task.wait()
				torch.cuda.synchronize(self.torch_device)

			timing.wait_async_load_ms = (time.perf_counter() - t0) * 1000

			# barrier ensures all ranks finish async load before continuing
			dist.barrier()
			
			t0 = time.perf_counter()
			decode_uuids, batch = self._finalize_async_load_minimal(
				pending_async_load_task,
				pending_load_uuids,
				pending_load_local_indices,
				pending_load_global_ids,
				decode_uuids,
				batch,
				gpu_manager
			)
			timing.finalize_load_ms = (time.perf_counter() - t0) * 1000
			
			# Rebuild page table to include newly loaded sequences
			if batch and gpu_manager is not None and gpu_manager.is_initialized:
				self._rebuild_page_table_for_batch(batch, gpu_manager)
				# Verify page table matches batch, fix if needed
				if gpu_manager._gpu_page_table_manager:
					post_finalize_slot_order = list(gpu_manager._gpu_page_table_manager.slot_to_seq_id) if gpu_manager._gpu_page_table_manager.slot_to_seq_id else []
					post_finalize_batch_global_ids = self._local_indices_to_global_seq_ids(batch)
					if post_finalize_slot_order != post_finalize_batch_global_ids:
						gpu_manager.rebuild_page_table(post_finalize_batch_global_ids)

		if not decode_uuids:
			timing.total_ms = (time.perf_counter() - boundary_start) * 1000
			return decode_uuids, batch, None, [], [], [], timing, False
		
		decisions, global_seq_state, worker_view, chunk_size, t0 = self._plan_boundary(
			decode_uuids, gpu_manager, timing, t0,
		)

		(
			decode_uuids, batch, new_async_task, new_load_uuids,
			new_load_local, new_load_global, no_decode_rows_left,
		) = self._apply_boundary_decisions(
			decisions, decode_uuids, batch, gpu_manager, worker_view,
			global_seq_state, chunk_size, timing, boundary_start, t0,
		)
		if no_decode_rows_left:
			return decode_uuids, batch, None, [], [], [], timing, False

		# ========== FINAL PAGE TABLE REBUILD ==========
		t0 = time.perf_counter()
		if BATCHGEN_CB_DEBUG:
			global_ids_for_rebuild = self._local_indices_to_global_seq_ids(batch) if batch else []
			logging.debug(
				f"Rank {self.rank}: FINAL REBUILD: batch_size={len(batch)}, "
				f"global_ids_count={len(global_ids_for_rebuild)}"
			)
		self._rebuild_page_table_for_batch(batch, gpu_manager)
		if BATCHGEN_CB_DEBUG and gpu_manager and gpu_manager.is_initialized:
			mgr = gpu_manager._gpu_page_table_manager
			if mgr and mgr.gpu_table is not None:
				logging.debug(
					f"Rank {self.rank}: After rebuild: gpu_table.shape={mgr.gpu_table.shape}, "
					f"slot_to_seq_id_len={len(mgr.slot_to_seq_id)}"
				)
		timing.rebuild_ms = (time.perf_counter() - t0) * 1000
		
		# ========== UPDATE MOE BUFFER SIZE ==========
		# Find max batch size across all ranks to minimize all-gather/all-reduce communication
		t0 = time.perf_counter()
		self._sync_decode_moe_rank_counts(batch, reason="page_boundary")
		timing.moe_buffer_update_ms = (time.perf_counter() - t0) * 1000
		
		# ========== SINGLE FINAL BARRIER ==========
		t0 = time.perf_counter()
		dist.barrier()
		timing.barrier_ms = (time.perf_counter() - t0) * 1000
		
		# ========== COLLECT STATUS COUNTS ==========
		timing.total_active = len(decode_uuids)
		timing.total_prefilled = len(self.global_batch.get_sequences_by_status(SequenceStatus.PREFILLED))
		timing.total_completed_cumulative = len(self.global_batch.get_sequences_by_status(SequenceStatus.COMPLETED))
		
		# ========== VERIFY BATCH CONSISTENCY ==========
		# Compare the LOCAL batch against the LOCAL subset of decode_uuids.
		# (Earlier versions passed the full cross-rank decode_uuids to
		# batch_matches_expected_uuid_order, which returns False whenever
		# len(batch) != len(decode_uuids) — i.e., always on world_size > 1.
		# The self-assignment `batch = expected_local` that followed was a
		# no-op; the error line was spurious noise.)
		expected_local = self._get_local_indices_for_uuids(decode_uuids)
		if list(batch) != expected_local:
			actual_uuids = local_indices_to_uuid_order(batch, self._local_to_uuid_map)
			expected_uuids_local = [
				self._local_to_uuid_map.get(idx) for idx in expected_local
			]
			logging.error(
				f"Rank {self.rank}: BATCH MISMATCH after boundary! "
				f"batch={batch} expected_local={expected_local} "
				f"actual_uuids={actual_uuids} expected_uuids={expected_uuids_local}"
			)
			batch = expected_local
			self._rebuild_page_table_for_batch(batch, gpu_manager)
			logging.info(f"Rank {self.rank}: Page table rebuilt after batch correction")
		
		# FINAL VERIFICATION: Ensure page table matches batch before returning
		if batch and gpu_manager and gpu_manager.is_initialized:
			mgr = gpu_manager._gpu_page_table_manager
			if mgr and mgr.gpu_table is not None:
				if len(mgr.slot_to_seq_id) != len(batch):
					logging.error(
						f"Rank {self.rank}: CRITICAL - Page table STILL mismatched at function return! "
						f"active_slots={len(mgr.slot_to_seq_id)}, batch_size={len(batch)}, "
						f"gpu_table.shape={tuple(mgr.gpu_table.shape)}"
					)
		
		timing.total_ms = (time.perf_counter() - boundary_start) * 1000

		# Periodic host KV diagnostic summary
		self._boundary_count += 1
		if self.rank == 0 and BATCHGEN_CB_DEBUG and self._boundary_count % 10 == 0:
			worker_view = getattr(self.core_engine, "host_paged_kv_worker_view", None)
			if worker_view is not None:
				hs = worker_view.get_stats()
				used = hs.num_total_pages - hs.num_free_pages
				pct = (used / hs.num_total_pages * 100) if hs.num_total_pages > 0 else 0
				# Gather status counts
				status_counts = {}
				for s in SequenceStatus:
					cnt = len(self.global_batch.get_sequences_by_status(s))
					if cnt > 0:
						status_counts[s.name] = cnt
				# Per-sequence host page stats
				host_pages_list = []
				for uuid in decode_uuids:
					seq = self.global_batch.get_sequence(uuid)
					if seq is not None:
						host_pages_list.append(seq.host_pages_allocated)
				chunk_val = self._get_effective_chunk_size()
				hp_min = min(host_pages_list) if host_pages_list else 0
				hp_max = max(host_pages_list) if host_pages_list else 0
				hp_avg = sum(host_pages_list) / len(host_pages_list) if host_pages_list else 0
				logging.info(
					f"[HOST_KV_SUMMARY][Iter {self._boundary_count}] "
					f"host_pages: total={hs.num_total_pages} free={hs.num_free_pages} "
					f"used={used} ({pct:.1f}%) "
					f"chunk_size={chunk_val} | {status_counts} | "
					f"per_seq_host_pages: min={hp_min} max={hp_max} avg={hp_avg:.0f}"
				)

		# Check watermark trigger for dynamic prefill switching
		watermark_triggered = self._check_host_kv_watermark_trigger()

		return decode_uuids, batch, new_async_task, new_load_uuids, new_load_local, new_load_global, timing, watermark_triggered

	def _finalize_async_load_minimal(
		self,
		async_task: object,
		pending_uuids: List[str],
		pending_local_indices: List[int],
		pending_global_ids: List[int],
		current_decode_uuids: List[str],
		current_batch: List[int],
		gpu_manager: GPUPagedKVCacheManager
	) -> Tuple[List[str], List[int]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		# The engine drops the load tensors part-way through, before a step
		# that can raise; the one-slot holder carries that back on either exit.
		async_load_tensors_ref = (
			[self._async_load_tensors]
			if hasattr(self, "_async_load_tensors")
			else None
		)
		try:
			updated_uuids, updated_batch = engine._finalize_async_load_minimal(
				self._decode_phase_context(),
				async_task,
				pending_uuids,
				pending_local_indices,
				pending_global_ids,
				current_decode_uuids,
				current_batch,
				gpu_manager,
				query_book=self.query_book,
				async_load_tensors_ref=async_load_tensors_ref,
			)
		finally:
			if async_load_tensors_ref is not None:
				self._async_load_tensors = async_load_tensors_ref[0]
		# This returns a NEW ordered row list, so stamp it here rather than at
		# each caller: both the page-boundary planner and the decode loop call
		# this, and a caller that forgets would leave row-keyed state stale.
		self._bump_decode_row_epoch()
		return updated_uuids, updated_batch

	def _integrate_pending_async_load(
		self,
		pending_async_task: Optional[object],
		pending_load_uuids: List[str],
		pending_load_local_indices: List[int],
		pending_load_global_ids: List[int],
		decode_uuids: List[str],
		batch: List[int],
		gpu_manager,
	) -> Tuple[List[str], List[int]]:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		return engine._integrate_pending_async_load(
			self._decode_phase_context(),
			pending_async_task,
			pending_load_uuids,
			pending_load_local_indices,
			pending_load_global_ids,
			decode_uuids,
			batch,
			gpu_manager,
			_finalize_async_load_minimal=self._finalize_async_load_minimal,
		)

	def _ensure_decode_metadata_capacity(self, batch_size: int) -> None:
		"""Allocate reusable decode metadata buffers sized for the local batch."""
		current = self._decode_cache_seqlens_i32
		if current is not None and current.shape[0] >= batch_size:
			return

		capacity = max(1, batch_size)
		# Allocate OUTSIDE inference_mode so these persistent, reused buffers are
		# normal tensors. Otherwise, when this lazily (re)allocates inside the
		# decode loop's inference_mode, they become "inference tensors" and the
		# later configure-time bind (_bind_decode_attention_metadata_for_graph_config,
		# called from generate() outside inference_mode on each new prefill wave)
		# fails with "Inplace update to inference tensor outside InferenceMode".
		with torch.inference_mode(False):
			self._decode_cache_seqlens_i32 = torch.empty(
				(capacity,), dtype=torch.int32, device=self.torch_device
			)
			self._decode_position_ids_i64 = torch.empty(
				(capacity, 1), dtype=torch.int64, device=self.torch_device
			)
			self._decode_cache_seqlens_cpu_staging = torch.empty(
				(capacity,), dtype=torch.int32, pin_memory=True
			)
		self._decode_metadata_batch_key = None
		self._decode_metadata_cpu_seqlens = None

	def _bind_decode_attention_metadata(
		self,
		batch_sequences: List[SequenceEntry],
		cache_seqlens: List[int],
	) -> Tuple[torch.Tensor, torch.Tensor]:
		"""Bind cache_seqlens/position_ids while avoiding steady-state HtoD copies.

		The first decode step for a batch seeds the reusable device buffers from
		CPU sequence metadata. While the same local batch remains active, every
		sequence advances by exactly one token per step, so metadata advances with
		device-side increments instead of rebuilding CUDA tensors from Python lists.
		"""
		batch_size = len(cache_seqlens)
		self._ensure_decode_metadata_capacity(batch_size)

		batch_key = tuple(seq.global_idx for seq in batch_sequences)
		cache_seqlens_key = tuple(int(v) for v in cache_seqlens)
		prev_key = self._decode_metadata_batch_key
		prev_seqlens = self._decode_metadata_cpu_seqlens
		can_advance_on_device = (
			prev_key == batch_key
			and prev_seqlens is not None
			and len(prev_seqlens) == batch_size
			and all(cur == prev + 1 for cur, prev in zip(cache_seqlens_key, prev_seqlens))
		)

		cache_view = self._decode_cache_seqlens_i32[:batch_size]
		position_view = self._decode_position_ids_i64[:batch_size]

		if can_advance_on_device:
			cache_view.add_(1)
			position_view.add_(1)
		else:
			staging = self._decode_cache_seqlens_cpu_staging
			# Module-attribute read: the flag's single definition lives on
			# decode_engine and is documented as flippable on that module at
			# runtime; a from-import here would freeze a copy.
			_deferred = _decode_engine.DECODE_DEFERRED_TOKEN_READBACK
			if _deferred:
				# With the readback deferred the host runs one step ahead of
				# the stream, so the previous step's copy out of this pinned
				# buffer may not have executed yet: rewriting it now would
				# hand that step this step's lengths. The wait is on a copy
				# queued before the previous forward, so it is already done
				# or about to be; it never waits for a forward.
				_staging_event = getattr(self, "_decode_metadata_staging_event", None)
				if _staging_event is not None:
					_staging_event.synchronize()
			for i, value in enumerate(cache_seqlens_key):
				staging[i] = value
			cache_view.copy_(staging[:batch_size], non_blocking=True)
			if _deferred:
				if getattr(self, "_decode_metadata_staging_event", None) is None:
					self._decode_metadata_staging_event = torch.cuda.Event()
				self._decode_metadata_staging_event.record(
					torch.cuda.current_stream(self.torch_device)
				)
			position_view[:, 0].copy_(cache_view.to(dtype=torch.int64))
			position_view.sub_(1)

		self._decode_metadata_batch_key = batch_key
		self._decode_metadata_cpu_seqlens = cache_seqlens_key
		return cache_view, position_view

	def _bind_decode_attention_metadata_for_graph_config(
		self,
		local_decode_indices: List[int],
	) -> None:
		"""Bind decode metadata before configure-time CUDA graph capture."""
		if local_decode_indices:
			batch_sequences = [
				self.global_batch.get_sequence(self._local_to_uuid_map[idx])
				for idx in local_decode_indices
			]
			cache_seqlens = []
			for seq in batch_sequences:
				expected = seq.original_prompt_length + seq.decoded_length
				ctx_len = seq.current_context_length
				if ctx_len != expected:
					ctx_len = seq.repair_context_identity()
				cache_seqlens.append(ctx_len)
			cache_view, position_view = self._bind_decode_attention_metadata(
				batch_sequences,
				cache_seqlens,
			)
			max_ctx = max(cache_seqlens)
			cur_batch = self._local_indices_to_global_seq_ids(local_decode_indices)
		else:
			cache_view = torch.zeros((0,), dtype=torch.int32, device=self.torch_device)
			position_view = torch.zeros((0, 1), dtype=torch.int64, device=self.torch_device)
			max_ctx = 0
			cur_batch = []

		phase_state.bind_step(
			Attn_Wrapper,
			attention_mask=None,
			cache_seqlens=cache_view,
			position_ids=position_view,
			max_seqlen=max_ctx,
			cur_batch=cur_batch,
		)
		phase_state.bind_step(
			AttnWrapperBase,
			attention_mask=None,
			cache_seqlens=cache_view,
			position_ids=position_view,
			max_seqlen=max_ctx,
			cur_batch=cur_batch,
		)
		index_topk = getattr(self.model_config, "index_topk", None)
		if index_topk is not None and cache_view.numel() > 0:
			GLM5AttnWrapper._dsa_short_count = int((cache_view <= int(index_topk)).sum().item())
		else:
			GLM5AttnWrapper._dsa_short_count = 0 if cache_view.numel() == 0 else None

		# GLM-5.2 DSA indexer reuse: clear prev top-k once per decode step (before layer 0)
		# so shared layers never reuse a stale value carried over from the previous step.
		GLM5AttnWrapper._dsa_prev_topk_indices = None
		gpu_manager = self._get_cuda_graph_gpu_manager()
		if gpu_manager is not None and cur_batch:
			manager = getattr(gpu_manager, "primary", gpu_manager)
			page_manager = getattr(manager, "_gpu_page_table_manager", None)
			if page_manager is not None:
				slot_order = list(page_manager.slot_to_seq_id) if page_manager.slot_to_seq_id else []
				if slot_order != cur_batch:
					manager.rebuild_page_table(cur_batch)

	def _sync_decode_moe_rank_counts(self, batch: List[int], *, reason: str) -> int:
		outcome = self._rank_sync_engine._sync_decode_moe_rank_counts(
			self._decode_phase_context(),
			batch,
			reason=reason,
			decode_local_count_tensor=self._decode_local_count_tensor,
			decode_all_rank_counts=self._decode_all_rank_counts,
			previous_max=int(
				getattr(self, "_current_decode_max_rank_batch_size", 0) or 0
			),
		)
		self._decode_local_count_tensor = outcome.local_count_tensor
		self._decode_all_rank_counts = outcome.all_rank_counts
		self._current_decode_local_batch_size = outcome.current_local_batch_size
		self._current_decode_max_rank_batch_size = outcome.max_batch_size
		self._current_decode_rank_token_counts = outcome.rank_token_counts
		return outcome.max_batch_size

	def _sync_prefill_moe_rank_counts(
		self, local_token_count: int, *, reason: str
	) -> int:
		return self._rank_sync_engine._sync_prefill_moe_rank_counts(
			PrefillMoeContext(
				rank=self.rank, world_size=self.world_size,
				torch_device=self.torch_device, parallel_manager=self.parallel_manager,
			),
			local_token_count=local_token_count, reason=reason,
			decode_attn_tp_size=self._decode_attn_tp_size,
		)

	def _warmup_cuda_graphs(self):
		"""One-time CUDA graph warmup phase with model guard.

		Called from generate() after model and GPU KV manager are ready.
		Only captures graphs for supported models (currently GPT-OSS-120B).
		"""
		# Model guard: only capture for supported models
		# Phase C: layer / MoE / DSA / DSA-full segmented graph modes are retired
		# (predicate functions return False); only the whole-model graph remains
		# on GLM-5, plus K2.5's per-layer attn segment and GPT-OSS-120B's
		# whole-model graph.
		model_name = getattr(self, 'model_name', '') or ''
		model_name_l = model_name.lower()
		glm5_whole_graph_enabled = (
			self._glm5_whole_model_graph_requested_for_current_batch()
		)
		if not self.engine_config.Basic_Config.enable_cuda_graphs:
			if glm5_whole_graph_enabled:
				self.engine_config.Basic_Config.enable_cuda_graphs = True
			else:
				return
		if (
			"gpt-oss-120b" not in model_name_l
			and not is_kimi_k25_backend_model(model_name)
			and not glm5_whole_graph_enabled
		):
			logging.info(f"Rank {self.rank}: CUDA graphs not supported for '{model_name}', skipping")
			return

		gpu_manager = self._get_cuda_graph_gpu_manager()
		if gpu_manager is None:
			logging.warning(f"Rank {self.rank}: No GPU KV manager, skipping CUDA graph warmup")
			return

		self._setup_cuda_graphs(gpu_manager)
		self._finalize_gpu_kv_pool_after_capture(gpu_manager)

	@staticmethod
	def _glm5_dsa_graph_score_capacity_tokens(
		primary_page_table,
		primary_page_size: int,
		aux_page_table,
		aux_page_size: int,
		*,
		deployment_context_tokens: int,
		span_cap_tokens: int | None = None,
	) -> int:
		"""Token span the whole-model decode graph is captured for.

		`deployment_context_tokens` is the bound from
		`_deployment_context_bound_tokens` and is REQUIRED: it is the only term
		here that does not move with the batch, and dropping it (which an
		optional argument defaulting to None used to allow whenever the model
		config carried no `max_position_embeddings`) leaves the span at
		whatever the page tables happened to be sized for when the FIRST
		decode batch created them.

		The page-table terms stay in the `min` as hardware limits — a span
		wider than a table's columns is unaddressable — and `span_cap_tokens`
		applies the context-proportional statics budget.
		"""
		if int(deployment_context_tokens) <= 0:
			raise RuntimeError(
				"the DSA CUDA graph span requires a positive deployment context "
				f"bound, got {deployment_context_tokens}; model_context_length is "
				"set during core initialization and must be available before capture"
			)
		primary_capacity = int(primary_page_table.shape[1]) * int(primary_page_size)
		aux_capacity = int(aux_page_table.shape[1]) * int(aux_page_size)
		capacities = [
			primary_capacity,
			aux_capacity,
			int(deployment_context_tokens),
		]
		if span_cap_tokens is not None and int(span_cap_tokens) > 0:
			capacities.append(int(span_cap_tokens))
		capacity = min(capacities)
		if capacity <= 0:
			raise RuntimeError(
				"GLM-5 DSA CUDA graph requires positive primary/aux page-table capacity"
			)
		return capacity

	def _glm5_dsa_graph_required_tokens(
		self,
		active_sequence_ids: Sequence[int],
		*,
		page_size: int,
	) -> int:
		"""Smallest page-aligned decode length the current graph must cover.

		Budget-based: ``kv_token_budget`` bounds every row's final length for
		the whole graph lifetime, so a graph specialized on this value can never
		be outgrown mid-lifetime. With no live row to read a budget from, the
		graph must cover any row admission can still produce, which is the
		deployment bound. The worker-wide ``max_input_length +
		max_decoding_length`` describes only the first pool batch.
		"""
		budgets = [
			int(seq.kv_token_budget)
			for seq in self.global_batch
			if seq.status != SequenceStatus.COMPLETED
		] if self.global_batch is not None else []
		if not budgets and active_sequence_ids:
			by_gid = {
				int(seq.global_idx): seq
				for seq in self.global_batch
			} if self.global_batch is not None else {}
			budgets = [
				int(by_gid[seq_id].kv_token_budget)
				for seq_id in active_sequence_ids
				if int(seq_id) in by_gid
			]
		if budgets:
			required = max(budgets)
		else:
			required = self._deployment_context_bound_tokens()
			if required <= 0:
				raise RuntimeError(
					"GLM-5 DSA graph span with no live row requires the deployment "
					"max_model_len, which is unset before core init"
				)
		return math.ceil(required / int(page_size)) * int(page_size)

	def _debug_flag_enabled(self, value) -> bool:
		if isinstance(value, bool):
			return value
		if isinstance(value, (int, float)):
			return value != 0
		if isinstance(value, str):
			return value.strip().lower() in {"1", "true", "yes", "on"}
		return False

	def _weight_pass_end_delay(self, value) -> float:
		"""Seconds this rank sleeps before closing each prefill weight pass.

		``value`` is the ``weight_pass_end_delay`` debug-state entry,
		``{"rank": <global rank>, "seconds": <float>}``; any other rank, or no
		entry, gets 0.
		"""
		if value is None:
			return 0.0
		if (
			not isinstance(value, dict)
			or not isinstance(value.get("rank"), int)
			or not isinstance(value.get("seconds"), (int, float))
			or not 0 < value["seconds"] <= 60
		):
			raise ValueError(
				"debug_state.weight_pass_end_delay must be "
				'{"rank": <int>, "seconds": <0 < s <= 60>}, '
				f"got {value!r}"
			)
		return float(value["seconds"]) if value["rank"] == self.rank else 0.0

	def _glm5_graph_path_log_requested_for_current_batch(self) -> bool:
		debug = self._debug_values() or {}
		if not isinstance(debug, dict):
			return False
		return self._debug_flag_enabled(debug.get("glm5_graph_path_log"))

	def _glm5_whole_model_graph_requested_for_current_batch(self) -> bool:
		# Phase C: whole-model graph is the only supported GLM-5 graph mode.
		# Activation gated solely by --enable-cuda-graph CLI flag (translated
		# into engine_config.Basic_Config.enable_cuda_graphs upstream).
		# Old per-mode env vars (BATCHGEN_GLM5_WHOLE_MODEL_CUDA_GRAPH etc.)
		# are retired — `BATCHGEN_DECODE_GRAPH_COMPARE=1` (developer-only)
		# is the supported way to enable the compare facility.
		if getattr(getattr(self, "args", None), "disable_cuda_graphs", False):
			return False
		return glm5_whole_model_cuda_graph_requested(
			getattr(self, "model_name", None),
			enable_cuda_graph=getattr(
				getattr(self, "args", None),
				"enable_cuda_graph",
				False,
			),
		)

	def _glm5_whole_model_graph_compare_requested_for_current_batch(self) -> bool:
		debug = self._debug_values() or {}
		if not isinstance(debug, dict):
			return False
		return self._debug_flag_enabled(debug.get("glm5_whole_model_graph_compare"))

	def _glm5_whole_model_graph_timing_requested_for_current_batch(self) -> bool:
		debug = self._debug_values() or {}
		if isinstance(debug, dict) and self._debug_flag_enabled(debug.get("glm5_whole_model_graph_timing")):
			return True
		return self._glm5_whole_model_graph_compare_requested_for_current_batch()

	def _glm5_whole_model_graph_compare_fail_on_mismatch(self) -> bool:
		debug = self._debug_values() or {}
		if not isinstance(debug, dict):
			return False
		return self._debug_flag_enabled(debug.get("glm5_whole_model_graph_compare_fail"))

	def _glm5_whole_model_graph_debug_value(self, key: str):
		"""The current batch's ``batchgen_debug[key]`` (None when absent)."""
		debug = self._debug_values() or {}
		if not isinstance(debug, dict):
			return None
		return debug.get(key)

	def _glm5_whole_model_graph_compare_tolerance(self, key: str) -> float:
		"""``glm5_whole_model_graph_compare_atol`` / ``_rtol``: default 1e-2.

		A number, or a string ``float()`` parses (the grammar of the env vars
		these keys replace). Anything else is refused by name.
		"""
		value = self._glm5_whole_model_graph_debug_value(key)
		if value is None:
			return 1e-2
		if isinstance(value, bool) or not isinstance(value, (int, float, str)):
			raise ValueError(f"debug_state.{key} must be a number, got {value!r}")
		try:
			return float(value)
		except ValueError as exc:
			raise ValueError(f"debug_state.{key} must be a number, got {value!r}") from exc

	def _glm5_whole_model_graph_probe_layers(self, num_layers: int) -> tuple:
		"""``glm5_whole_model_graph_probe_layers``: decoder layers to probe.

		``"all"``, a comma-separated index string (the grammar of the env var
		this key replaces), or a list of ints; absent/empty means no probes.
		Anything else is refused by name.
		"""
		value = self._glm5_whole_model_graph_debug_value("glm5_whole_model_graph_probe_layers")
		if value is None:
			return ()
		if isinstance(value, str):
			if value.strip().lower() == "all":
				return tuple(range(num_layers))
			return tuple(int(part.strip()) for part in value.split(",") if part.strip())
		if isinstance(value, (list, tuple)) and all(
			isinstance(item, int) and not isinstance(item, bool) for item in value
		):
			return tuple(value)
		raise ValueError(
			"debug_state.glm5_whole_model_graph_probe_layers must be \"all\", a "
			f"comma-separated index string or a list of ints, got {value!r}"
		)

	@contextmanager
	def _glm5_force_segmented_graph_eager(self):
		# The per-layer graph modes this used to switch off are retired, so
		# nothing is forced any more: the eager re-run only gets its own copy
		# of the bound debug values, restored afterwards.
		old_debug = getattr(AttnWrapperBase, "batchgen_debug", None)
		debug = dict(old_debug) if isinstance(old_debug, dict) else {}
		phase_state.bind_debug(AttnWrapperBase, batchgen_debug=debug)
		try:
			yield
		finally:
			phase_state.bind_debug(AttnWrapperBase, batchgen_debug=old_debug)

	def _glm5_decode_model_forward(self, new_tokens: torch.Tensor):
		def _forward():
			return self.model(
				new_tokens,
				attention_mask=Attn_Wrapper.attention_mask,
				position_ids=Attn_Wrapper.position_ids,
				use_cache=False,
			)

		# Phase C: layer/MoE/DSA segmented graph modes are retired; the
		# whole-model graph composes per-layer captures internally so the
		# eager fallback always runs through `_forward()` directly. The
		# legacy `_glm5_force_segmented_graph_eager` wrap stays for the
		# compare-mode eager re-run path (used in the legacy whole-model
		# compare branch that still wraps `self.model.model(...)`).
		if self._glm5_whole_model_graph_requested_for_current_batch():
			with self._glm5_force_segmented_graph_eager():
				return _forward()
		return _forward()

	def _glm5_whole_model_graph_capture_signature(self, bucket_size: Optional[int] = None):
		gpu_manager = self._get_cuda_graph_gpu_manager()
		if gpu_manager is None:
			return None
		primary_manager = getattr(gpu_manager, "primary", gpu_manager)
		aux_manager = getattr(
			gpu_manager,
			"auxiliary",
			getattr(self.core_engine, "gpu_paged_kv_manager_aux", None),
		)
		if aux_manager is None:
			return None

		def _table_sig(manager):
			get_storage = getattr(manager, "get_cuda_graph_page_table_storage", None)
			get_graph_table = getattr(manager, "get_cuda_graph_page_table", None)
			try:
				if get_storage is not None:
					table = get_storage()
				else:
					table = get_graph_table() if get_graph_table is not None else None
			except RuntimeError:
				return None
			if table is None:
				return None
			return (
				int(table.data_ptr()),
				tuple(int(dim) for dim in table.shape),
				str(table.dtype),
				str(table.device),
			)

		return (
			_table_sig(primary_manager),
			_table_sig(aux_manager),
			# The round's criticality probe request (None without one): its
			# spin nodes change the graph, so a graph captured for another
			# request must not replay.
			getattr(self, "_criticality_probe_request", None),
		)

	def _configure_criticality_probe(self, debug: Optional[dict]) -> None:
		"""Decode configure: record the round's criticality probe request.

		The request, its flag and its validation belong to the model's graph
		adapter; a model without one has no probe and the request is None.
		The resident decode graph outlives decode rounds, so a request that
		differs from the installed probe's (None is a value on both sides)
		arms ONE recapture: the warmup that follows releases the resident
		graph and captures it again, instrumented for a new request and plain
		for the first round without one. An equal request keeps the graph.
		Every rank merges the same global decode sequences, so every rank
		takes the same decision; the recapture runs behind the capture path's
		rank barriers.
		"""
		adapter = self._graph.cuda_graph_adapter
		requested = None
		if adapter is not None:
			args = getattr(self, "args", None)
			graph_enabled = bool(getattr(args, "enable_cuda_graph", False)) and not bool(
				getattr(args, "disable_cuda_graphs", False)
			)
			requested = adapter.criticality_probe_request(debug, graph_enabled=graph_enabled)
			adapter.set_criticality_probe_request(requested)
		installed_probe = getattr(self, "_criticality_probe", None)
		installed = None if installed_probe is None else installed_probe.signature()
		self._criticality_probe_request = requested
		if installed == requested:
			return
		if self.rank == 0:
			logging.info(
				"[CRITICALITY_PROBE] decode configure: request changed "
				"(installed=%s, requested=%s); recapturing the decode graph",
				"none" if installed is None else "probe",
				"none" if requested is None else "probe",
			)
		self._criticality_probe_recapture = True

	def _decode_graph_capture_needed_at_configure(self, has_queueing: bool) -> bool:
		"""Whether this decode configure runs the CUDA graph warmup/capture.

		Phase C: layer / DSA / MoE / segmented graph modes are retired; only
		the whole-model graph remains for GLM-5. Warmup triggers when (a) the
		generic should_warmup helper says so, (b) the whole-model graph is
		requested but no graph manager exists, (c) the current bucket is
		missing, or (d) a changed criticality probe request armed a recapture.
		A decode instance whose graphs were captured before readiness answers
		False on every configure.
		"""
		from batchgen.models.glm.glm5.cuda_graph_policy import (
			should_warmup_cuda_graphs_before_decode,
		)

		glm5_whole_graph_requested = (
			self._glm5_whole_model_graph_requested_for_current_batch()
		)
		generic_cuda_graph_warmup_needed = should_warmup_cuda_graphs_before_decode(
			graph_manager_is_initialized=self._graph.cuda_graph_manager is not None,
			global_batch_has_queueing=has_queueing,
			model_name=getattr(self, "model_name", None),
			enable_cuda_graph=getattr(self.args, "enable_cuda_graph", False),
		)
		return bool(
			generic_cuda_graph_warmup_needed
			or (glm5_whole_graph_requested and self._graph.cuda_graph_manager is None)
			or self._glm5_whole_model_graph_current_bucket_missing()
			or self._criticality_probe_recapture
		)

	def _glm5_whole_model_graph_current_bucket_missing(self) -> bool:
		model_name_l = (getattr(self, 'model_name', '') or '').lower()
		if (
			not self._glm5_whole_model_graph_requested_for_current_batch()
			or "glm" not in model_name_l
		):
			return False
		if self._graph.glm5_whole_model_graph_unavailable_reason:
			return False
		max_bsz = int(getattr(self, "_current_decode_max_rank_batch_size", 0) or 0)
		if max_bsz <= 0:
			return False
		capture_attempted = bool(
			self._graph.glm5_whole_model_graph_capture_attempted_for_batch
		)
		if self._graph.cuda_graph_manager is None or not self._graph.glm5_whole_model_graph:
			return not capture_attempted
		try:
			bucket = self._graph.cuda_graph_manager.bucketing.get_padded_size(max_bsz)
		except ValueError:
			return False
		if bucket in self._graph.glm5_whole_model_graph_failed_buckets:
			return False
		if not self._graph.cuda_graph_manager.has_bucket_for_all_segments(max_bsz):
			if capture_attempted:
				return False
			return True
		current_max_seqlen = int(getattr(AttnWrapperBase, "max_seqlen", 0) or 0)
		captured_max_seqlen = int(getattr(self._graph.whole_model_segment, "max_seqlen", 0) or 0)
		if (
			current_max_seqlen > 0
			and captured_max_seqlen > 0
			and current_max_seqlen > captured_max_seqlen
		):
			if (
				capture_attempted
				and not self._graph.glm5_whole_model_graph_state_change_after_capture_logged
			):
				logging.info(
					f"Rank {self.rank}: GLM-5 whole-model CUDA graph max_seqlen "
					f"{captured_max_seqlen} is below current decode max_seqlen "
					f"{current_max_seqlen}; using eager decode instead of recapturing"
				)
				self._graph.glm5_whole_model_graph_state_change_after_capture_logged = True
			return not capture_attempted
		signature = self._glm5_whole_model_graph_capture_signature(bucket)
		if signature != self._graph.glm5_whole_model_graph_signature:
			if (
				capture_attempted
				and not self._graph.glm5_whole_model_graph_state_change_after_capture_logged
			):
				logging.info(
					f"Rank {self.rank}: GLM-5 whole-model CUDA graph page-table storage "
					"changed after configured capture; using eager decode instead of recapturing"
				)
				self._graph.glm5_whole_model_graph_state_change_after_capture_logged = True
			return not capture_attempted
		return False

	def _release_glm5_whole_model_graph_state(self, *, empty_cuda_cache: bool = False) -> None:
		manager = self._graph.cuda_graph_manager
		segment = self._graph.whole_model_segment
		device = getattr(self, "torch_device", None)
		if torch.cuda.is_available() and getattr(device, "type", None) == "cuda":
			torch.cuda.synchronize(device)
		drop_bucket = getattr(manager, "drop_bucket", None)
		bucketing = getattr(manager, "bucketing", None)
		if drop_bucket is not None and bucketing is not None:
			for bucket in list(getattr(bucketing, "bucket_sizes", []) or []):
				drop_bucket(int(bucket))
		elif segment is not None:
			release = getattr(segment, "release_static_buffers", None)
			if release is not None:
				bucket_sizes = list(getattr(self._graph.whole_model_bucketing, "bucket_sizes", []) or [])
				for bucket in bucket_sizes:
					release(int(bucket))
		self._graph.cuda_graph_manager = None
		self._graph.whole_model_segment = None
		self._graph.glm5_whole_model_all_short = False
		self._graph.glm5_whole_model_index_topk = 0
		self._graph.whole_model_bucketing = None
		self._graph.whole_model_graph = False
		self._graph.glm5_whole_model_graph = False
		self._graph.glm5_whole_model_graph_signature = None
		# The probe belongs to the released graph (its spin nodes bake the
		# probe's delay table), so it goes with it.
		self._criticality_probe = None
		# Phase B: also drop the adapter's reference to the captured segment so
		# the next worker generation starts from a clean adapter context.
		if self._graph.cuda_graph_adapter is not None:
			try:
				self._graph.cuda_graph_adapter.release_all(manager=None)
			except Exception as _exc:
				logging.warning(
					"Phase B: failed to release adapter state: %s", _exc,
				)
		manager = None
		segment = None
		gc.collect()
		if empty_cuda_cache and torch.cuda.is_available():
			torch.cuda.empty_cache()

	# Path states that mean "this step cannot replay the graph" but are still
	# served correctly by eager decode, so a required graph must NOT make them
	# fatal. A step longer than the captured span is the only such state: the
	# eager decode path is length-agnostic. Every other reason means the
	# capture itself is missing or stale, which stays fail-loud.
	_WHOLE_GRAPH_EAGER_SERVABLE_REASONS = frozenset({"max_seqlen_exceeds_capture"})

	def _warn_decode_graph_span_exceeded(self, step_max_seqlen: int, span: int) -> None:
		# D2: the engine never receives the worker; the span-warn clock is
		# written through the GraphRuntime state object the delegator passes.
		engine = getattr(self, "_step_observability_engine", None)
		if engine is None:
			from batchgen.worker.step_observability_engine import StepObservabilityEngine
			engine = StepObservabilityEngine()
			self._step_observability_engine = engine
		return engine._warn_decode_graph_span_exceeded(
			self._decode_phase_context(),
			step_max_seqlen,
			span,
			graph_state=self._graph,
		)

	def _glm5_whole_graph_path_state(self, max_rank_bsz: int):
		model_name_l = (getattr(self, "model_name", "") or "").lower()
		if (
			not self._glm5_whole_model_graph_requested_for_current_batch()
			or "glm" not in model_name_l
		):
			return "disabled", None, "not_requested"
		if max_rank_bsz <= 0:
			return "eager", None, "empty_global_batch"
		if self._graph.glm5_whole_model_graph_unavailable_reason:
			return "eager", None, "unavailable"
		manager = self._graph.cuda_graph_manager
		if manager is None or not self._graph.glm5_whole_model_graph:
			return "eager", None, "no_manager"
		try:
			bucket = manager.bucketing.get_padded_size(max_rank_bsz)
		except ValueError:
			return "eager", None, "over_bucket"
		if bucket in self._graph.glm5_whole_model_graph_failed_buckets:
			return "eager", bucket, "failed_bucket"
		if not manager.has_bucket_for_all_segments(max_rank_bsz):
			return "eager", bucket, "bucket_not_captured"
		current_max_seqlen = int(getattr(AttnWrapperBase, "max_seqlen", 0) or 0)
		captured_max_seqlen = int(getattr(self._graph.whole_model_segment, "max_seqlen", 0) or 0)
		if (
			current_max_seqlen > 0
			and captured_max_seqlen > 0
			and current_max_seqlen > captured_max_seqlen
		):
			return "eager", bucket, "max_seqlen_exceeds_capture"
		# An all_short capture never runs indexer scoring, so rows past
		# index_topk must leave the graph; the eager path still selects
		# top-k correctly for them.
		index_topk_cfg = int(self._graph.glm5_whole_model_index_topk or 0)
		if (
			self._graph.glm5_whole_model_all_short
			and index_topk_cfg > 0
			and current_max_seqlen > index_topk_cfg
		):
			return "eager", bucket, "all_short_exceeded"
		signature = self._glm5_whole_model_graph_capture_signature(bucket)
		if signature != self._graph.glm5_whole_model_graph_signature:
			return "eager", bucket, "page_table_storage_changed"
		return "graph", bucket, "captured"

	def _prepare_glm5_layer_graph_inputs(
		self,
		*,
		local_bsz: int,
		bucket: int,
		gpu_manager,
		graph_max_seqlen_override: int | None = None,
	):
		primary_manager = getattr(gpu_manager, "primary", gpu_manager)
		aux_manager = getattr(
			gpu_manager,
			"auxiliary",
			getattr(self.core_engine, "gpu_paged_kv_manager_aux", None),
		)
		if aux_manager is None:
			raise RuntimeError("GLM-5 layer graph replay requires auxiliary GPU KV manager")

		active_sequence_ids = list(getattr(AttnWrapperBase, "cur_batch", None) or [])

		def _graph_slots(manager):
			ensure_graph_table = getattr(manager, "ensure_cuda_graph_page_table", None)
			if ensure_graph_table is not None:
				ensure_graph_table(active_sequence_ids)
			slot_indices = manager._gpu_page_table_manager._slot_index_tensor
			if slot_indices is None:
				slot_indices = torch.arange(
					local_bsz,
					dtype=torch.int32,
					device=self.torch_device,
				)
			return slot_indices[:local_bsz].to(dtype=torch.int32, device=self.torch_device)

		cache_seqlens = getattr(AttnWrapperBase, "cache_seqlens", None)
		position_ids = getattr(AttnWrapperBase, "position_ids", None)
		if cache_seqlens is None or position_ids is None:
			raise RuntimeError("GLM-5 layer graph replay requires decode metadata")
		if local_bsz > 0:
			cache_seqlens_i32 = cache_seqlens[:local_bsz].to(dtype=torch.int32, device=self.torch_device)
			position_ids_i64 = position_ids[:local_bsz].to(dtype=torch.int64, device=self.torch_device)
		else:
			cache_seqlens_i32 = torch.empty((0,), dtype=torch.int32, device=self.torch_device)
			position_ids_i64 = torch.empty((0, 1), dtype=torch.int64, device=self.torch_device)

		num_valid_tokens = torch.empty((1,), dtype=torch.int32, device=self.torch_device)
		num_valid_tokens.fill_(local_bsz)
		return {
			"cache_seqlens": cache_seqlens_i32,
			"position_ids": position_ids_i64,
			"primary_slot_indices": _graph_slots(primary_manager),
			"aux_slot_indices": _graph_slots(aux_manager),
			"num_valid_tokens": num_valid_tokens,
		}

	def _log_glm5_graph_path_for_forward(
		self,
		*,
		local_bsz: int,
		max_rank_bsz: int,
		rank_counts,
		gpu_manager,
		decode_iter: int,
	) -> None:
		# Phase C: layer / DSA / MoE / segmented graph modes are retired;
		# the log shows only the whole-model graph path.
		model_name_l = (getattr(self, "model_name", "") or "").lower()
		if "glm" not in model_name_l or not self._glm5_graph_path_log_requested_for_current_batch():
			return
		whole_path, whole_bucket, whole_reason = self._glm5_whole_graph_path_state(max_rank_bsz)
		counts_repr = None if rank_counts is None else f"device_tensor(shape={tuple(rank_counts.shape)})"
		logging.info(
			"[GLM5_GRAPH_PATH] rank=%s decode_iter=%s local_bsz=%s "
			"max_rank_bsz=%s rank_counts=%s "
			"whole=%s whole_bucket=%s whole_reason=%s",
			self.rank,
			decode_iter,
			local_bsz,
			max_rank_bsz,
			counts_repr,
			whole_path,
			whole_bucket,
			whole_reason,
		)

	def _make_glm5_whole_model_capture_inputs(
		self,
		*,
		bucket: int,
		num_heads: int,
	):
		return {
			"input_ids": torch.empty((0, 1), dtype=torch.int64, device=self.torch_device),
			"cache_seqlens": torch.empty((0,), dtype=torch.int32, device=self.torch_device),
			"position_ids": torch.empty((0, 1), dtype=torch.int64, device=self.torch_device),
			"primary_slot_indices": torch.empty((0,), dtype=torch.int32, device=self.torch_device),
			"aux_slot_indices": torch.empty((0,), dtype=torch.int32, device=self.torch_device),
			"rank_token_counts": torch.zeros((self.world_size,), dtype=torch.int64, device=self.torch_device),
			"num_valid_tokens": torch.zeros((1,), dtype=torch.int32, device=self.torch_device),
		}

	def _finalize_gpu_kv_pool_after_capture(self, gpu_manager) -> None:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		from batchgen.worker.kv_capacity_engine import GPUKVFinalizeContext
		ctx = GPUKVFinalizeContext(
			rank=self.rank, local_rank=self.local_rank,
			torch_device=self.torch_device, gpu_memory_frac=self.gpu_memory_frac,
			gpu_paged_kv_cache_manager=self.gpu_paged_kv_cache_manager,
			gpu_kv_cache_size_gb=self.gpu_kv_cache_size_gb,
			_gpu_kv_sizing_provisional=self._gpu_kv_sizing_provisional,
			whole_model_bucketing=self._graph.whole_model_bucketing,
		)
		outcome = engine._finalize_gpu_kv_pool_after_capture(
			ctx,
			gpu_manager,
		)
		if outcome is not None:
			self._gpu_kv_sizing_provisional = outcome._gpu_kv_sizing_provisional
			self._gpu_kv_cached_pool_gb = outcome._gpu_kv_cached_pool_gb

	def _setup_cuda_graphs(self, gpu_manager):
		"""Capture from values and live helpers, then bind the final outcome.

		On an exception no outcome fields are bound, even where the original
		method had already assigned them. Explicit helpers and graph/model/KV
		mutations stay live; a caught OOM that returns normally binds its outcome.
		"""
		from batchgen.worker.graph_runtime import GRAPH_SETUP_UNCHANGED, GraphSetupContext

		ctx = GraphSetupContext(
			_graph=self._graph,
			model_name=self.model_name,
			args=self.args,
			torch_device=self.torch_device,
			model_config=self.model_config,
			model=self.model,
			core_engine=self.core_engine,
			rank=self.rank,
			world_size=self.world_size,
			disable_decode_host_kv_staging=self.glm5_disable_decode_host_kv_staging,
			_decode_graph_ladder_logged=getattr(self, "_decode_graph_ladder_logged", False),
			_current_decode_local_batch_size=getattr(self, "_current_decode_local_batch_size", 0),
			_current_decode_max_rank_batch_size=getattr(self, "_current_decode_max_rank_batch_size", 0),
			_current_decode_rank_token_counts=getattr(self, "_current_decode_rank_token_counts", None),
			_criticality_probe_recapture=getattr(self, "_criticality_probe_recapture", False),
			_criticality_probe_request=getattr(self, "_criticality_probe_request", None),
		)
		outcome = self._graph._setup_cuda_graphs(
			ctx, gpu_manager,
			_decode_graph_bucket_sizes=self._decode_graph_bucket_sizes,
			_max_decode_rank_bsz=self._max_decode_rank_bsz,
			_assert_decode_graph_capture_allowed=self._assert_decode_graph_capture_allowed,
			_bind_graph_capture_kv_manager=self._bind_graph_capture_kv_manager,
			_bind_graph_capture_kv_managers=self._bind_graph_capture_kv_managers,
			_record_decode_graph_capture=self._record_decode_graph_capture,
			_glm5_whole_model_graph_requested_for_current_batch=self._glm5_whole_model_graph_requested_for_current_batch,
			_glm5_whole_model_graph_capture_signature=self._glm5_whole_model_graph_capture_signature,
			_glm5_whole_model_graph_timing_requested_for_current_batch=self._glm5_whole_model_graph_timing_requested_for_current_batch,
			_glm5_dsa_graph_score_capacity_tokens=self._glm5_dsa_graph_score_capacity_tokens,
			_deployment_context_bound_tokens=self._deployment_context_bound_tokens,
			_warn_decode_graph_span_exceeded=self._warn_decode_graph_span_exceeded,
			_glm5_dsa_graph_required_tokens=self._glm5_dsa_graph_required_tokens,
			_release_glm5_whole_model_graph_state=self._release_glm5_whole_model_graph_state,
			_glm5_whole_model_graph_probe_layers=self._glm5_whole_model_graph_probe_layers,
			_make_glm5_whole_model_capture_inputs=self._make_glm5_whole_model_capture_inputs,
		)
		if outcome._decode_graph_ladder_logged is not GRAPH_SETUP_UNCHANGED:
			self._decode_graph_ladder_logged = outcome._decode_graph_ladder_logged
		if outcome._criticality_probe is not GRAPH_SETUP_UNCHANGED:
			self._criticality_probe = outcome._criticality_probe
		if outcome._criticality_probe_recapture is not GRAPH_SETUP_UNCHANGED:
			self._criticality_probe_recapture = outcome._criticality_probe_recapture

	def _bind_graph_capture_kv_managers(self, primary_manager, aux_manager) -> None:
		"""Binder for graph capture: bind the primary and aux KV managers."""
		phase_state.bind_decode_entry(
			AttnWrapperBase,
			gpu_paged_kv_manager=primary_manager,
			gpu_paged_kv_manager_aux=aux_manager,
		)

	def _bind_graph_capture_kv_manager(self, gpu_manager) -> None:
		"""Binder for graph capture: bind the single KV manager."""
		phase_state.bind_decode_entry(
			AttnWrapperBase, gpu_paged_kv_manager=gpu_manager
		)

	def _bind_decode_entry_model_state(
		self,
		gpu_manager,
		worker_view,
		scale_dict,
		past_key_states,
		past_value_states,
		batch,
	):
		phase_state.bind_decode_entry(
			Attn_Wrapper,
			gpu_paged_kv_manager=gpu_manager,
			host_paged_kv_worker_view=worker_view,
			scale=scale_dict,
			past_key_states=past_key_states,
		)
		phase_state.bind_step(
			Attn_Wrapper,
			cur_batch=self._local_indices_to_global_seq_ids(batch) if batch else [],
		)

		# Also bind to AttnWrapperBase for models using new wrapper system (e.g., GPT-OSS)
		if isinstance(gpu_manager, DualKVCacheCoordinator):
			phase_state.bind_decode_entry(
				AttnWrapperBase,
				gpu_paged_kv_manager=gpu_manager.primary,
				gpu_paged_kv_manager_aux=gpu_manager.auxiliary,
			)
		else:
			phase_state.bind_decode_entry(
				AttnWrapperBase,
				gpu_paged_kv_manager=gpu_manager,
				gpu_paged_kv_manager_aux=None,
			)
		phase_state.bind_decode_entry(
			AttnWrapperBase,
			host_paged_kv_worker_view=worker_view,
			host_paged_kv_worker_view_aux=getattr(self, "host_paged_kv_worker_view_aux", None),
		)
		phase_state.bind_step(AttnWrapperBase, cur_batch=Attn_Wrapper.cur_batch)

		# CRITICAL FIX: Ensure page table matches cur_batch at entry
		# This fixes order mismatch that can occur during decode→prefill→decode transitions
		if gpu_manager and gpu_manager._gpu_page_table_manager:
			entry_slot_order = list(gpu_manager._gpu_page_table_manager.slot_to_seq_id) if gpu_manager._gpu_page_table_manager.slot_to_seq_id else []
			entry_cur_batch = list(Attn_Wrapper.cur_batch) if Attn_Wrapper.cur_batch else []
			if entry_slot_order != entry_cur_batch:
				logging.error(
					f"Rank {self.rank}: ORDER MISMATCH at decoding_continuous entry: "
					f"slot_to_seq_id={entry_slot_order[:5]}{'...' if len(entry_slot_order) > 5 else ''} (len={len(entry_slot_order)}), "
					f"cur_batch={entry_cur_batch[:5]}{'...' if len(entry_cur_batch) > 5 else ''} (len={len(entry_cur_batch)}). Rebuilding page table..."
				)
				# Rebuild page table to match cur_batch order
				if entry_cur_batch:
					gpu_manager.rebuild_page_table(entry_cur_batch)
					logging.info(f"Rank {self.rank}: Page table rebuilt to match cur_batch order")
			else:
				if BATCHGEN_CB_DEBUG:
					logging.debug(
						f"Rank {self.rank}: decoding_continuous entry OK. "
						f"batch_size={len(batch)}, cur_batch={entry_cur_batch[:5]}{'...' if len(entry_cur_batch) > 5 else ''}"
					)

	def _read_decode_step_model_metadata(
		self,
		global_decode_sequences,
		batch,
		probe_adapter,
		probe_round_request,
		probe_mismatch_logged,
	):
		phase_state.bind_debug(
			AttnWrapperBase,
			batchgen_debug=self._debug_values(),
		)
		if (
			AttnWrapperBase.batchgen_debug is not None
			and probe_adapter is not None
			and not probe_mismatch_logged
		):
			try:
				_step_probe_request = probe_adapter.criticality_probe_request(
					AttnWrapperBase.batchgen_debug, graph_enabled=True
				)
			except ValueError as _probe_exc:
				_step_probe_request = _probe_exc
			if _step_probe_request != probe_round_request:
				probe_mismatch_logged = True
				logging.warning(
					"Rank %s: [CRITICALITY_PROBE] a job admitted mid-round requests a "
					"different criticality probe (%s); this round keeps the request "
					"it was configured with until the next decode configure",
					self.rank,
					_step_probe_request,
				)
		self._decode_profile_step(AttnWrapperBase.batchgen_debug, len(batch))
		self._configure_glm5_dispatch_trace(global_decode_sequences)
		return probe_mismatch_logged

	def _rebind_decode_replay_model_metadata(
		self,
		batch_sequences,
		cache_seqlens,
		max_ctx,
		batch,
		new_tokens,
		page_table_verified,
		gpu_manager,
	):
		if batch:
			phase_state.bind_step(
				Attn_Wrapper,
				attention_mask=None,  # Removed: no longer used in decode
			)
			(
				decode_cache_seqlens_view,
				decode_position_ids_view,
			) = self._bind_decode_attention_metadata(batch_sequences, cache_seqlens)
			phase_state.bind_step(
				Attn_Wrapper,
				cache_seqlens=decode_cache_seqlens_view,
				position_ids=decode_position_ids_view,
				max_seqlen=max_ctx,
			)

			# CRITICAL: Also bind to AttnWrapperBase for models using new wrapper system (GPT-OSS)
			phase_state.bind_step(
				AttnWrapperBase,
				attention_mask=None,  # Removed: no longer used in decode
				cache_seqlens=Attn_Wrapper.cache_seqlens,
				position_ids=Attn_Wrapper.position_ids,
				max_seqlen=max_ctx,
			)

			# Per-step DSA dispatch hint: count sequences whose cache is
			# short enough to take the dense short-circuit instead of
			# indexer scoring. Computing once here instead of inside
			# every layer's _forward_decode_dsa drops 77 of 78 D2H syncs
			# per decode step on DSA models (GLM-5).
			_reset_glm5_dsa_step_state(
				GLM5AttnWrapper,
				Attn_Wrapper.cache_seqlens,
				getattr(self.model_config, "index_topk", None),
			)

			if new_tokens.shape[0] != len(batch):
				new_tokens = self._rebuild_input_tokens(batch)
		else:
			phase_state.bind_step(
				Attn_Wrapper,
				attention_mask=None,
				position_ids=torch.zeros((0, 1), dtype=torch.int64, device=self.torch_device),
				cache_seqlens=torch.zeros((0,), dtype=torch.int32, device=self.torch_device),
				max_seqlen=0,
				cur_batch=[],
			)
			new_tokens = torch.zeros((0, 1), dtype=torch.int64, device=self.torch_device)
			# Also bind empty state to AttnWrapperBase for GPT-OSS
			phase_state.bind_step(
				AttnWrapperBase,
				attention_mask=None,
				position_ids=Attn_Wrapper.position_ids,
				cache_seqlens=Attn_Wrapper.cache_seqlens,
				max_seqlen=0,
				cur_batch=[],
			)
			GLM5AttnWrapper._dsa_short_count = 0
			GLM5AttnWrapper.glm5_dsa_graph_forward_state = None
			self._decode_metadata_batch_key = None
			self._decode_metadata_cpu_seqlens = None

		if batch:
			phase_state.bind_step(
				Attn_Wrapper,
				cur_batch=self._local_indices_to_global_seq_ids(batch),
			)
			phase_state.bind_step(AttnWrapperBase, cur_batch=Attn_Wrapper.cur_batch)

			# OPTIMIZATION: Only check page table if not already verified this batch
			# Between boundaries, batch doesn't change so page table stays valid
			if not page_table_verified:
				# CRITICAL FIX: Ensure page table order matches batch order BEFORE forward pass
				# This is the root cause of KV corruption after resume - if they don't match,
				# cache_seqlens[i] will correspond to wrong page_table[i], causing gibberish output
				if gpu_manager and gpu_manager._gpu_page_table_manager:
					slot_order = list(gpu_manager._gpu_page_table_manager.slot_to_seq_id) if gpu_manager._gpu_page_table_manager.slot_to_seq_id else []
					batch_global_order = Attn_Wrapper.cur_batch
					if slot_order != batch_global_order:
						# Fix: Rebuild page table to match batch order
						gpu_manager.rebuild_page_table(batch_global_order)
						# Log page rebuild for affected sequences
						for seq in batch_sequences:
							seq.log_event(SeqEvent.PAGE_REBUILD, self.rank,
								f"batch_size={len(batch)}")
				page_table_verified = True

		return new_tokens, page_table_verified

	def _install_decode_kv_append_callbacks(self, batch, batch_sequences):
		# KV append callback — deferred: accumulate during forward, single sync after
		current_batch = list(batch)
		_kv_worker_view = getattr(self.core_engine, "host_paged_kv_worker_view", None)

		if _kv_worker_view is not None:
			# ``batch_sequences`` was resolved from this same ``batch``
			# above and neither the batch nor the local->uuid map moves
			# inside a step, so re-resolving every row through
			# _local_to_uuid_map + get_sequence here was pure
			# duplication.
			_kv_seq_ids = []
			_kv_seq_lengths = []
			for seq in batch_sequences:
				_kv_seq_ids.append(seq.global_idx)
				_kv_seq_lengths.append(seq.current_context_length - 1)
			self._deferred_kv_batch = (_kv_seq_ids, _kv_seq_lengths)
			self._deferred_kv_entries = []
			self._deferred_kv_entries_aux = []
			self._deferred_kv_worker_view = _kv_worker_view
			self._deferred_kv_worker_view_aux = getattr(self, "host_paged_kv_worker_view_aux", None)

		if BATCHGEN_SYNC_KV and _kv_worker_view is not None:
			# SYNC MODE: Immediately write each layer's KV to host (no deferral)
			_sync_kv_seq_ids = _kv_seq_ids
			_sync_kv_seq_lengths = _kv_seq_lengths
			_sync_kv_worker_view = _kv_worker_view
			def kv_append_callback(layer_idx: int, k_tensor: torch.Tensor, v_tensor: torch.Tensor = None):
				if k_tensor.dim() == 3:
					k_tensor = k_tensor.unsqueeze(2)
				if v_tensor is not None and v_tensor.dim() == 3:
					v_tensor = v_tensor.unsqueeze(2)
				torch.cuda.synchronize(self.torch_device)
				task = _sync_kv_worker_view.async_append_decode_kv_to_host(
					layer_idx=layer_idx,
					sequence_ids=_sync_kv_seq_ids,
					k_tensor=k_tensor,
					v_tensor=v_tensor,
					sequence_lengths=_sync_kv_seq_lengths,
				)
				if task is not None:
					task.wait()
		else:
			def kv_append_callback(layer_idx: int, k_tensor: torch.Tensor, v_tensor: torch.Tensor = None):
				self._deferred_kv_entries.append((layer_idx, k_tensor, v_tensor))

		phase_state.bind_kv_append(Attn_Wrapper, kv_append_callback=kv_append_callback)
		# Also bind to AttnWrapperBase for models using new wrapper system (e.g., GPT-OSS)
		phase_state.bind_kv_append(AttnWrapperBase, kv_append_callback=kv_append_callback)

		# DSA: auxiliary KV append callback for indexer host cache.
		# In deferred mode (BATCHGEN_SYNC_KV=0, the default) layers push
		# to _deferred_kv_entries_aux; _flush_deferred_kv_to_host launches
		# primary and aux appends together and the per-step
		# [KV_APPEND_DRAIN] after the token readback completes both.
		aux_view = getattr(self, "host_paged_kv_worker_view_aux", None)
		if aux_view is not None:
			if BATCHGEN_SYNC_KV:
				def kv_append_callback_aux(
					layer_idx: int,
					k_tensor: torch.Tensor,
					v_tensor: torch.Tensor = None,
					scale_tensor: torch.Tensor = None,
				):
					self._append_decode_kv_to_host_aux_async(
						layer_idx, current_batch, k_tensor, v_tensor,
						scale_tensor,
					)
			else:
				def kv_append_callback_aux(
					layer_idx: int,
					k_tensor: torch.Tensor,
					v_tensor: torch.Tensor = None,
					scale_tensor: torch.Tensor = None,
				):
					valid_layers = self._aux_layers_with_slots()
					if valid_layers is not None and layer_idx not in valid_layers:
						return
					self._deferred_kv_entries_aux.append(
						(layer_idx, k_tensor, v_tensor, scale_tensor)
					)
			phase_state.bind_kv_append(
				AttnWrapperBase, kv_append_callback_aux=kv_append_callback_aux
			)
		else:
			phase_state.bind_kv_append(AttnWrapperBase, kv_append_callback_aux=None)

	# One reader per bound decode-step term (S6 fold: the S4b binder named
	# one reader per call site; the bodies were identical, and ``Attn_Wrapper``
	# is ``AttnWrapperBase``).
	def _read_decode_max_seqlen(self):
		return int(getattr(AttnWrapperBase, "max_seqlen", 0) or 0)

	def _read_decode_cur_batch(self):
		return tuple(getattr(AttnWrapperBase, "cur_batch", None) or ())

	def _read_decode_cache_seqlens(self):
		return AttnWrapperBase.cache_seqlens

	def _read_decode_position_ids(self):
		return AttnWrapperBase.position_ids

	def _read_decode_attention_mask(self):
		return AttnWrapperBase.attention_mask

	def _read_decode_kv_append_callbacks(self):
		return (
			getattr(AttnWrapperBase, 'kv_append_callback', None),
			getattr(AttnWrapperBase, 'kv_append_callback_aux', None),
		)

	def _read_decode_step_graph(self):
		"""The model-owned decode-graph step policy, or None.

		Declared accessor on the strategy manager (``decode_step_graph``):
		the decode driver reads it once per decode round and drives each
		step through ``begin_decode_step`` / ``replay_whole_model_step`` /
		``end_decode_step``. A model without one decodes through the plain
		eager forward or the worker-owned whole-model graph arms.
		"""
		accessor = getattr(self.parallel_manager, "decode_step_graph", None)
		return accessor() if accessor is not None else None

	def _teardown_decode_model_state(self):
		phase_state.bind_kv_append(Attn_Wrapper, kv_append_callback=None)
		phase_state.bind_decode_entry(
			Attn_Wrapper,
			scale=None,
			past_key_states=None,
			gpu_paged_kv_manager=None,
			host_paged_kv_worker_view=None,
		)
		phase_state.bind_step(Attn_Wrapper, cur_batch=None)

		# Also cleanup AttnWrapperBase for models using new wrapper system (e.g., GPT-OSS)
		phase_state.bind_decode_entry(
			AttnWrapperBase,
			gpu_paged_kv_manager=None,
			gpu_paged_kv_manager_aux=None,
			host_paged_kv_worker_view=None,
			host_paged_kv_worker_view_aux=None,
		)
		phase_state.bind_step(
			AttnWrapperBase,
			cache_seqlens=None,
			attention_mask=None,
			position_ids=None,
			max_seqlen=None,
			cur_batch=None,
		)
		# A profile window never outlives the decode round that opened it.
		self._decode_profile_capture_state().end_round()
		self._flush_glm5_dispatch_trace_summary("decode_end")
		phase_state.bind_debug(AttnWrapperBase, batchgen_debug=None)
		GLM5AttnWrapper.glm5_dispatch_trace_enabled = False
		GLM5AttnWrapper.glm5_dispatch_trace_id = None
		GLM5AttnWrapper.glm5_dispatch_trace_context = None
		GLM5AttnWrapper.glm5_dispatch_counts = {}
		GLM5AttnWrapper.glm5_dispatch_seen = set()
		phase_state.bind_kv_append(
			AttnWrapperBase,
			kv_append_callback=None,
			kv_append_callback_aux=None,
		)
		GLM5AttnWrapper.glm5_decode_primary_slot_indices = None
		GLM5AttnWrapper.glm5_decode_aux_slot_indices = None
		GLM5AttnWrapper.glm5_dsa_graph_forward_state = None

	def _whole_model_replay_page_inputs(self, **kwargs):
		from batchgen.models.openai.gpt_oss_120b.whole_model_graph_inputs import (
			whole_model_replay_page_inputs,
		)
		return whole_model_replay_page_inputs(**kwargs)

	def _compare_glm5_whole_model_graph_logits(self, **kwargs):
		from batchgen.models.glm.glm5.whole_model_cuda_graph_segments import (
			compare_glm5_whole_model_graph_logits,
		)
		return compare_glm5_whole_model_graph_logits(
			**kwargs,
			atol=self._glm5_whole_model_graph_compare_tolerance("glm5_whole_model_graph_compare_atol"),
			rtol=self._glm5_whole_model_graph_compare_tolerance("glm5_whole_model_graph_compare_rtol"),
		)

	def _decode_whole_model_segment_name(self):
		return self._graph.whole_model_segment_name or "glm5_whole_model"

	def decoding_continuous(
		self,
		new_tokens: torch.Tensor,
		decode_uuids: List[str],
		batch: List[int],
		past_key_states: Optional[torch.Tensor] = None,
		past_value_states: Optional[torch.Tensor] = None,
		scale_dict: Optional[dict] = None,
	) -> Tuple[List[str], List[int]]:
		"""
		Continuous decoding with optimized collective operations.

		Key optimizations:
		1. Single batched all_gather per page boundary (vs 10+ in original)
		2. Single page table rebuild per boundary (vs 4 in original)
		3. Reduced logging overhead
		4. No timing object allocation in hot path
		"""
		if self._held_decode_phase_context is None:
			raise RuntimeError(
				f"Rank {self.rank}: decoding_continuous entered with no held "
				"decode-phase context; a decode phase enters through "
				"_enter_decode_phase_context in generate()"
			)
		if "deepseek" in self.model_config.model_type:
			self.model.model._use_flash_attention_2 = True

		strategy = strategy_for(self.engine_config.Basic_Config.attn_mode)
		if strategy is not DecodeStrategy.DECOUPLED_GPU:
			self._decoding_legacy_modes(new_tokens, decode_uuids, batch, 1, strategy)
			return decode_uuids, batch

		return DecoupledGpuDecode().run(
			self,
			self,
			decode_uuids,
			batch,
			new_tokens,
			past_key_states,
			past_value_states,
			scale_dict,
			profile_capture=self._decode_profile_capture_state(),
		)

	def _wait_pending_kv_append_tasks(
		self,
		*,
		sync_distributed_errors: bool = False,
		defer_errors: bool = False,
		device_sync: bool = True,
	) -> int:
		# Resolve values and live collaborators at the worker boundary.
		engine = getattr(self, "_kv_capacity_engine", None)
		if engine is None:
			from batchgen.worker.kv_capacity_engine import KVCapacityEngine
			engine = KVCapacityEngine()
			self._kv_capacity_engine = engine
		deferred_errors = getattr(
			self, "_deferred_kv_append_wait_errors", None
		)
		outcome = engine._wait_pending_kv_append_tasks(
			self._decode_phase_context(),
			sync_distributed_errors=sync_distributed_errors,
			defer_errors=defer_errors,
			device_sync=device_sync,
			pending_tasks=getattr(self, "_pending_kv_append_tasks", None),
			pending_tensors=getattr(self, "_pending_kv_append_tensors", None),
			deferred_errors=deferred_errors,
		)
		if outcome.new_deferred_errors is not None and deferred_errors is None:
			self._deferred_kv_append_wait_errors = list(outcome.new_deferred_errors)
		return outcome.num_tasks

	def _rebuild_page_table_for_batch(
		self,
		batch: List[int],
		gpu_manager: GPUPagedKVCacheManager
	) -> None:
		"""Consolidated page table rebuild - single place to rebuild."""
		if gpu_manager is None or not gpu_manager.is_initialized:
			phase_state.bind_step(Attn_Wrapper, cur_batch=[])
			return

		if not batch:
			# Clear the page table to empty state when batch is empty
			phase_state.bind_step(Attn_Wrapper, cur_batch=[])
			gpu_manager.clear_page_table()
			return
		
		global_ids = self._local_indices_to_global_seq_ids(batch)
		# DEFENSIVE FIX: Filter out sequences not registered in the GPU manager.
		# During decode→prefill→decode transitions with mid-decode admission, the
		# batch can contain sequences whose GPU KV allocation failed or was not
		# yet registered. Passing such IDs to rebuild_page_table crashes with
		# KeyError. Filter them here and log.
		manager_sequences = getattr(gpu_manager, '_sequences', None)
		if manager_sequences is not None:
			allocated_ids = [gid for gid in global_ids if gid in manager_sequences]
			if len(allocated_ids) < len(global_ids):
				missing = [gid for gid in global_ids if gid not in manager_sequences]
				logging.error(
					f"Rank {self.rank}: _rebuild_page_table_for_batch: filtering "
					f"{len(missing)} unallocated sequences out of {len(global_ids)}: "
					f"first_missing={missing[:10]}"
				)
				global_ids = allocated_ids
		if not global_ids:
			phase_state.bind_step(Attn_Wrapper, cur_batch=[])
			gpu_manager.clear_page_table()
			return
		gpu_manager.rebuild_page_table(global_ids)
		phase_state.bind_step(Attn_Wrapper, cur_batch=global_ids)


	def _rebuild_input_tokens(self, batch: List[int]) -> torch.Tensor:
		"""Build input tokens from each sequence's last decoded position."""
		self._require_decode_tokens_read("_rebuild_input_tokens")
		if not batch:
			return torch.empty((0, 1), dtype=torch.int64, device=self.torch_device)
		
		tokens = []
		for local_idx in batch:
			uuid = self._local_to_uuid_map.get(local_idx)
			if uuid is None:
				continue
			seq = self.global_batch.get_sequence(uuid)
			if seq is None:
				continue
			if self._traj.trajectory_book is None:
				continue
			# Use the turn ledger: later user prompts make the latest generated
			# token non-contiguous with the original prompt boundary.
			token = self._traj.trajectory_book.last_generated_token(
				self._trajectory_slot(seq)
			).to(dtype=torch.int64).view(1, 1)
			tokens.append(token)

		result = torch.cat(tokens, dim=0).to(self.torch_device) if tokens else torch.empty((0, 1), dtype=torch.int64, device=self.torch_device)
		
		if result.shape[0] != len(batch):
			logging.error(
				f"Rank {self.rank}: _rebuild_input_tokens MISMATCH: "
				f"batch_size={len(batch)}, result_size={result.shape[0]}, "
				f"tokens_collected={len(tokens)}"
			)
		
		return result



	def _legacy_decode_step_bound(self, decode_uuids: List[str]) -> int:
		"""Exclusive step bound of a legacy decode call, from the decode set's budgets.

		Every row enters the call with its prefill token decoded, so no row
		needs more than ``max_decode_length - 1`` further steps and the largest
		budget in the set bounds the call. ``decode_uuids`` is the rank-synced
		decode set and admission sets ``max_decode_length`` identically on every
		rank, so every rank runs the same number of steps. The worker-wide
		``max_decoding_length`` must not be used: in pool mode it is the first
		batch's budget, so it would end every call at that budget and, at 1,
		run no step at all for any later batch.
		"""
		return max(
			(self.global_batch.get_sequence(uuid).max_decode_length for uuid in decode_uuids),
			default=0,
		)

	def _decoding_legacy_modes(
		self,
		new_tokens: torch.Tensor,
		decode_uuids: List[str],
		batch: List[int],
		start_token_idx: int,
		strategy: DecodeStrategy,
	) -> None:
		"""Legacy decoding for modes 0, 1, 2 with continuous batching support."""
		new_token_idx = start_token_idx

		while new_token_idx < self._legacy_decode_step_bound(decode_uuids) and (decode_uuids or batch):
			if self.rank == 0:
				logging.info(f"Decoding new token idx: {new_token_idx}")
			
			# Page boundary check - use DECISION_INTERVAL
			if new_token_idx > 0 and new_token_idx % self.DECISION_INTERVAL == 0:
				dist.barrier()
				
				# FIXED: Use updated _check_and_handle_completions
				decode_uuids, batch, completed_uuids = self._check_and_handle_completions(
					decode_uuids, batch, new_token_idx
				)
				
				if completed_uuids:
					self._update_batch_status(
						completed_uuids, SequenceStatus.COMPLETED, StatusEdge.COMPLETION
					)
					# Gather decoded tokens from owning ranks before reporting
					gathered_texts = self._gather_completed_tokens(completed_uuids)
					# ORDERING FIX: release GPU/host KV BEFORE _report_completion
					# pops local_map entries. Previously the filter below
					# captured an empty list because _report_completion ran
					# first and popped every local_map entry on the owner.
					my_completed = [u for u in completed_uuids if u in self._uuid_to_local_map]
					if my_completed:
						# Intersect with source-of-truth GPU-allocated set (see
						# note at the matching site ~line 5435).
						gpu_allocated = [u for u in my_completed if u in self._sequences_with_gpu_kv]
						if gpu_allocated:
							self._release_gpu_kv_pages(self._get_local_indices_for_uuids(gpu_allocated))
					# decode_uuids was just rebuilt as the decode set minus
					# completed_uuids, which were moved to COMPLETED above, so
					# it names exactly the rows remaining in decode.
					self._release_host_kv_pages_for_batch(
						completed_uuids,
						remaining_decode_uuids=decode_uuids,
					)
					# Report completions (this pops local_map; must run LAST).
					for uuid in completed_uuids:
						self._report_completion(uuid, gathered_text=gathered_texts.get(uuid))
				
				if decode_uuids:
					decode_uuids, batch = self._try_load_new_sequences(decode_uuids, batch)
				
				dist.barrier()
				
				if not decode_uuids:
					break
			

			if strategy is DecodeStrategy.CPU_ATTN:
				"""CPU ATTN MODE - NO ATTN MICRO BATCH"""
				with torch.inference_mode():
					phase_state.bind_step(Attn_Wrapper, cur_batch=[batch])
					# Build attention mask on-the-fly from sequence metadata
					cache_seqlens = []
					for query_idx in batch:
						uuid = self._local_to_uuid_map[query_idx]
						seq = self.global_batch.get_sequence(uuid)
						cache_seqlens.append(seq.current_context_length)
					max_len = max(cache_seqlens, default=0)
					seqlens_tensor = torch.tensor(cache_seqlens, dtype=torch.int64)
					positions = torch.arange(max_len)
					attention_mask = (positions.unsqueeze(0) < seqlens_tensor.unsqueeze(1)).to(torch.int64)
					if "deepseek" not in self.model_config.model_type:
						position_ids = (seqlens_tensor - 1).unsqueeze(-1)
					else:
						position_ids = create_position_ids_from_attention_mask(attention_mask)

					phase_state.bind_step(
						Attn_Wrapper,
						attention_mask=attention_mask,
						position_ids=position_ids,
					)
					self._weight_passes.begin(carry=True)
					new_tokens = self.model(
						new_tokens.to(self.torch_device),
						attention_mask=attention_mask.to(self.torch_device),
						use_cache=False,
					)
					batch_sequences = [
						self.global_batch.get_sequence(self._local_to_uuid_map[local_idx])
						for local_idx in batch
					]
					new_tokens = self._select_tokens(new_tokens.logits[:, -1, :], batch_sequences)
					self._weight_passes.end()
					self.update_new_token(new_tokens, batch, new_token_idx)

					# Update sequence state
					for i, local_idx in enumerate(batch):
						uuid = self._local_to_uuid_map[local_idx]
						seq = self.global_batch.get_sequence(uuid)
						seq.advance_one_token()

						# Only mark eos_reached if we should stop at EOS
						token_id = new_tokens[i].item()
						if self._should_stop_at_eos(token_id, seq):
							seq.eos_reached = True

						# Always check max length
						if seq.decoded_length >= seq.max_decode_length:
							seq.eos_reached = True

						# Repetition detection (BATCHGEN_REP_DETECTION=1)
						if REP_DETECTION and not seq._rep_detected and _repetition_check_enabled(seq):
							if token_id == seq._rep_last_token:
								seq._rep_count += 1
								if seq._rep_count >= 32:
									seq._rep_detected = True
									seq.eos_reached = True
									seq.log_event(SeqEvent.REPETITION, self.rank,
										f"token={token_id}, count={seq._rep_count}")
									lifespan.dump_lifespan(seq.uuid, seq.global_idx,
										seq._lifespan_log, "REPETITION")
							else:
								seq._rep_last_token = token_id
								seq._rep_count = 1

				new_token_idx += 1

			elif strategy is DecodeStrategy.LEGACY_MICROBATCH_GPU:
				"""GPU ATTN MODE - ATTN MICRO BATCH"""
				micro_batch_size = self.engine_config.Module_Batching_Config.attn_decoding_micro_batch_size
				num_micro_batches = math.ceil(len(batch) / micro_batch_size)
				micro_batches = [
					batch[micro_batch_idx * micro_batch_size : (micro_batch_idx + 1) * micro_batch_size]
					for micro_batch_idx in range(num_micro_batches)
				]
				phase_state.bind_step(Attn_Wrapper, cur_batch=micro_batches)
				cache_seqlens = [
					self.global_batch.get_sequence(self._local_to_uuid_map[query_idx]).current_context_length
					for query_idx in batch
				]
				max_cache_len = max(cache_seqlens, default=0)
				
				if (new_token_idx - 1) % 32 == 0:
					for idx in range(new_token_idx - 1, new_token_idx + 31):
						past_kv_byte_size = legacy_past_kv_byte_size(
							self.model_config,
							max_input_length=self.max_input_length,
							token_idx=idx,
							max_cache_len=max_cache_len,
						)

						for layer_idx in range(self.model_config.num_hidden_layers):
							for micro_batch_idx in range(num_micro_batches):
								cur_batch = micro_batches[micro_batch_idx]
								self.core_engine.submit_to_KV_queue(
									cur_batch, micro_batch_idx, layer_idx, past_kv_byte_size,
								)

				with torch.inference_mode():
					# Build attention mask on-the-fly from sequence metadata
					max_len = max_cache_len
					seqlens_tensor = torch.tensor(cache_seqlens, dtype=torch.int64, device=self.torch_device)
					positions = torch.arange(max_len, device=self.torch_device)
					attention_mask = (positions.unsqueeze(0) < seqlens_tensor.unsqueeze(1)).to(torch.int64)
					if "deepseek" in self.model_config.model_type:
						position_ids = create_position_ids_from_attention_mask(attention_mask)
					else:
						position_ids = (seqlens_tensor - 1).unsqueeze(-1)

					phase_state.bind_step(
						Attn_Wrapper,
						attention_mask=attention_mask,
						position_ids=position_ids,
					)
					self._weight_passes.begin(carry=True)
					new_tokens = self.model(
						new_tokens.to(self.torch_device),
						attention_mask=attention_mask.to(self.torch_device),
						use_cache=False,
					)
					batch_sequences = [
						self.global_batch.get_sequence(self._local_to_uuid_map[local_idx])
						for local_idx in batch
					]
					new_tokens = self._select_tokens(new_tokens.logits[:, -1, :], batch_sequences)
					self._weight_passes.end()
					self.update_new_token(new_tokens, batch, new_token_idx)

					# Update sequence state
					for i, local_idx in enumerate(batch):
						uuid = self._local_to_uuid_map[local_idx]
						seq = self.global_batch.get_sequence(uuid)
						seq.advance_one_token()

						# Only mark eos_reached if we should stop at EOS
						token_id = new_tokens[i].item()
						if self._should_stop_at_eos(token_id, seq):
							seq.eos_reached = True

						# Always check max length
						if seq.decoded_length >= seq.max_decode_length:
							seq.eos_reached = True

						# Repetition detection (BATCHGEN_REP_DETECTION=1)
						if REP_DETECTION and not seq._rep_detected and _repetition_check_enabled(seq):
							if token_id == seq._rep_last_token:
								seq._rep_count += 1
								if seq._rep_count >= 32:
									seq._rep_detected = True
									seq.eos_reached = True
									seq.log_event(SeqEvent.REPETITION, self.rank,
										f"token={token_id}, count={seq._rep_count}")
									lifespan.dump_lifespan(seq.uuid, seq.global_idx,
										seq._lifespan_log, "REPETITION")
							else:
								seq._rep_last_token = token_id
								seq._rep_count = 1

				new_token_idx += 1

			elif strategy is DecodeStrategy.HYBRID_CPU_GPU:
				"""CPU-GPU Parallel ATTN - Deprecated"""
				logging.warning("RUNTIME_ATTN_MODE 2 is deprecated")
				new_token_idx += 1

	# ============ Utility Methods ============

	def set_phase(self, phase: str):
		"""Control different behavior of the engine in different phases."""
		# Kept on the worker too: the KV sizing guard needs to know which
		# phase it is running in, and the wrapper class attributes below are
		# model-side state.
		self._phase = phase
		torch.cuda.empty_cache()
		self.core_engine.set_phase(phase)
		phase_state.bind_phase(Attn_Wrapper, phase=phase)
		phase_state.bind_phase(Expert_Wrapper, phase=phase)
		phase_state.bind_phase(BaseModuleWrapper, phase=phase)

	def update_new_token(
		self, new_tokens: torch.Tensor, query_idx: List[int], new_token_idx: int
	):
		new_tokens = new_tokens.to("cpu")
		for idx, q_idx in enumerate(query_idx):
			uuid = self._local_to_uuid_map[q_idx]
			seq = self.global_batch.get_sequence(uuid)
			self._append_trajectory_token(seq, int(new_tokens[idx].item()))

	def init_nvshmem(self):
		return self._rank_sync_engine.init_nvshmem(rank=self.rank)

	def _check_and_reinit_pynccl(self) -> bool:
		outcome = self._rank_sync_engine._check_and_reinit_pynccl(
			CommunicatorContext(
				rank=self.rank, world_size=self.world_size,
				local_rank=self.local_rank, torch_device=self.torch_device,
				pynccl_port_base=self.pynccl_port_base,
				pynccl_port_span=self.pynccl_port_span,
			),
		)
		self.comm = outcome.comm
		return outcome.healthy

	def _unregister_fp8_weights(self):
		# D5: operates on the model tree alone; the worker resolves the
		# declared inputs at its boundary.
		unregister_fp8_weights(
			model=self.model,
			loaded_model_config=self.loaded_model_config,
			model_config=self.model_config,
		)

	def _release_decode_graph_state(self) -> None:
		"""Drop the decode instance's captured graphs and their bookkeeping."""
		# D5: the engine releases the graph-state object it is handed and
		# returns the one worker-bound value; the worker binds it here, at
		# the same moment the pre-seam body wrote it (no later statement of
		# the release reads the probe).
		outcome = release_decode_graph_state(graph=self._graph)
		# The probe's spin nodes live in the graphs dropped above.
		self._criticality_probe = outcome.criticality_probe

	def deep_free_model_memory(self):
		"""Release model memory without CPU transfer overhead.

		Previous implementation moved model to CPU before deletion, causing
		unnecessary PCIe traffic for large models. This minimal approach:
		1. Synchronizes CUDA to ensure pending ops complete
		2. Deletes model reference directly
		3. Releases memory back to CUDA allocator
		"""
		# D5: teardown composition root, the mirror of Init/prepare_deployment,
		# so the body lives on the worker. Its `del self.model` must drop the
		# worker's reference BETWEEN the synchronize and the empty_cache()
		# calls below, which an outcome bound after an engine call cannot do.
		if not hasattr(self, 'model') or self.model is None:
			return

		# Checked before anything is freed, so a refusal leaves the model and
		# its buffers exactly as they were.
		# Deep free is the model's retirement, and no held instance may pin
		# memory past it: a SUSPEND never reaches here, and the RETIRE path
		# retires every kept instance first (_retire_kept_phase_instances).
		# A decode hold still present would keep captured graphs and the
		# resident shard mapped under the next model build and OOM it (the
		# K3.1 4-node H20 startup failure), so it is refused by name, not
		# silently preserved.
		for held_phase in PHASES:
			if self.parallel_manager.holds_instance(held_phase):
				raise RuntimeError(
					f"Rank {self.rank}: deep_free_model_memory with a held "
					f"{held_phase} instance; a hold never outlives the model "
					"it references — retire it before the deep free"
				)

		self._phase_mem_switch_index = (
			getattr(self, "_phase_mem_switch_index", 0) + 1
		)
		self._log_phase_memory_ledger("deep_free_enter")

		# Stage timings on every rank: the first decode configure after the
		# streamed wave-1 prefill spent 34 s here on rank 0 (r30) / ~30 s on
		# node 1 (r29), intermittently, with nothing logged.
		_df_t0 = time.perf_counter()
		# Ensure all GPU operations complete before deletion
		if torch.cuda.is_available():
			torch.cuda.synchronize(self.torch_device)
		_df_t1 = time.perf_counter()

		# Free WGMMA shared buffers if they exist (class-level, survives model deletion).
		# Only when the GLM-5 model module is already loaded: importing it here
		# on a non-GLM-5 server walks the GLM-5 JIT extensions -- MEASURED r33
		# (K3, 2x8 H200, shared TORCH_EXTENSIONS_DIR): del=30.2 s on every rank
		# of one node (0.2 s on the other) at the first decode configure.
		_glm5_model_module = sys.modules.get("batchgen.models.glm.glm5.model")
		if _glm5_model_module is not None:
			Glm5MoE = getattr(_glm5_model_module, "Glm5MoE", None)
			if Glm5MoE is not None and getattr(Glm5MoE, '_wgmma_shared_bufs', None) is not None:
				Glm5MoE._wgmma_shared_bufs.free_buffers()
				Glm5MoE._wgmma_shared_bufs = None
				Glm5MoE._wgmma_next_layer_id = 0

		# Delete model directly without CPU transfer
		del self.model
		self.model = None
		self._release_decode_graph_state()

		# Defense-in-depth: free PSM-owned GPU buffers that survive model deletion
		# (INT4 contiguous weight buffers, MoE class-level buffers)
		_df_t2 = time.perf_counter()
		if hasattr(self, 'parallel_manager') and self.parallel_manager is not None:
			pm = self.parallel_manager
			if hasattr(pm, "_release_streamed_sp8_prefill"):
				pm._release_streamed_sp8_prefill()
			# The worker is not the only owner of the model: the parallel strategy
			# manager keeps its own reference from configure_prefill/
			# configure_decoding. Leaving that reference set is what made this
			# function a measured no-op on the decode->prefill switch (allocated
			# bytes unchanged across the call): the decode model was really freed
			# later, by the refcount drop when configure_prefill rebound pm.model,
			# so it stayed resident through the KV destroy and the first part of the
			# prefill configure. Dropping it here is what makes the function free
			# what its name says it frees.
			#
			# Persistent instances own their model tuples; the guard keeps those
			# references intact while a suspend transition is in progress.
			if not getattr(pm, "persistent_phase_instances", False):
				if getattr(pm, "model", None) is not None:
					pm.model = None
			for attr in ('_int4_packed_gpu_buf', '_int4_scale_gpu_buf'):
				if hasattr(pm, attr):
					delattr(pm, attr)
		_df_t3 = time.perf_counter()

		# Release memory
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		_df_t4 = time.perf_counter()
		gc.collect()
		logging.info(
			f"[DECODE] Rank {self.rank}: deep_free_model_memory sync={_df_t1 - _df_t0:.1f}s "
			f"del={_df_t2 - _df_t1:.1f}s release_streamed={_df_t3 - _df_t2:.1f}s "
			f"empty_cache={_df_t4 - _df_t3:.1f}s gc={time.perf_counter() - _df_t4:.1f}s"
		)
		if torch.cuda.is_available():
			torch.cuda.empty_cache()
		# After empty_cache: what is still held here is what this switch
		# did NOT give back, which is the number the rebuild path's
		# net-zero invariant is read from.
		self._log_phase_memory_ledger("deep_free_done")
