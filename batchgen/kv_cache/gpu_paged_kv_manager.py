from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Model-agnostic GPU paged KV pool allocator, CUDA-graph page-table manager, and precision-preserving single/multi-token decode writer.',
    "state_lifetime": 'phase',
    "owned_mutable_state": (
        'GPUPagedKVCacheManager._sequences',
        'GPUPagedKVCacheManager._free_pages',
        'GPUPagedKVCacheManager._gpu_page_table_manager',
        'GPUPagedKVCacheManager._scoring_page_table_dirty',
        'GPUPagedKVCacheManager._cached_decode_write_plan',
    ),
    "allowed_collaborators": (
        'batchgen.cuda_graph.vmm_arena',
        'batchgen.kv_cache.coordinator_utils',
        'batchgen.kv_cache.gpu_kv_kernels',
        'batchgen.ops.attention.mla.context_parallel',
        'batchgen.ops.attention.mla.kv_shard',
    ),
}

import contextlib
import logging
import os
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from batchgen.config.config import (
	DevicePagedKVConfig,
	EngineConfig,
	ModelConfig,
)
from batchgen.kv_cache.coordinator_utils import (
	ceil_div as _ceil_div,
)
from batchgen.kv_cache.coordinator_utils import (
	resolve_from_layer_mapping,
	validate_layer_mapping,
)
from batchgen.kv_cache.gpu_kv_kernels import (
	run_paged_kv_token_update_fused,
)
try:
	from batchgen.ops.attention.mla.context_parallel import (
		ContextParallelError,
		KVOwnership,
		owned_page_rows,
		pages_on_rank,
	)
except ModuleNotFoundError:
	class ContextParallelError(ValueError):
		pass

	class KVOwnership:  # pragma: no cover - requires context_parallel module
		pass

	def pages_on_rank(num_pages, page_size, ownership, rank):
		if ownership is not None:
			raise ModuleNotFoundError(
				"context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
			)
		if not isinstance(num_pages, int) or isinstance(num_pages, bool) or num_pages < 0:
			raise ContextParallelError(f"num_pages must be >= 0, got {num_pages!r}")
		return num_pages

	def owned_page_rows(ownership, rank, tables, counts, page_size):
		if ownership is not None:
			raise ModuleNotFoundError(
				"context-parallel KV requires batchgen.ops.attention.mla.context_parallel"
			)
		if len(tables) != len(counts):
			raise ContextParallelError(
				f"owned_page_rows: {len(tables)} rows but {len(counts)} counts"
			)
		rows = []
		for row_idx, (table, count) in enumerate(zip(tables, counts)):
			count = int(count)
			if count < 0 or count > len(table):
				raise ContextParallelError(
					f"owned_page_rows: row {row_idx} needs {count} pages but holds {len(table)}"
				)
			rows.append([int(page) for page in table[:count]])
		return rows


def _kv_shard_owner_of(own, positions):
	from batchgen.ops.attention.mla.kv_shard import owner_of
	return owner_of(own, positions)


def _kv_shard_local_positions(own, positions):
	from batchgen.ops.attention.mla.kv_shard import local_positions
	return local_positions(own, positions)

# Debug logging level for continuous batching page boundary
BATCHGEN_CB_DEBUG = os.environ.get("BATCHGEN_CB_LOG", "").upper() == "DEBUG"

# Default initial per-sequence token capacity used when first creating the
# GPU-side page table. 16384 tokens -> with 64-token pages means 256 pages
# per sequence (this is conservative and can be recomputed from config).
DEFAULT_INITIAL_TOKEN_CAPACITY = 16384


def _require_positive(value: Optional[int], field_name: str) -> int:
	"""Ensures that ``value`` is a strictly positive integer."""
	if value is None or value <= 0:
		raise ValueError(f"{field_name} must be > 0, got {value}")
	return int(value)


def _as_int_tensor(values: Iterable[int]) -> torch.Tensor:
	return torch.as_tensor(list(values), dtype=torch.int32)


# One carve alignment of slack when sizing a fixed-address KV reservation.
_CARVE_SLACK_BYTES = 512


def _tensor_nbytes(shape: Sequence[int], dtype: torch.dtype) -> int:
	"""Bytes a contiguous tensor of ``shape``/``dtype`` occupies."""
	element_size = torch.empty((), dtype=dtype).element_size()
	count = 1
	for dim in shape:
		count *= int(dim)
	return count * element_size


def _positive_or_none(value: Optional[int]) -> Optional[int]:
	if value is None:
		return None
	if value > 0:
		return int(value)
	return None


def _resolve_positive(
	primary: Optional[int], fallback: Optional[int], field_name: str
) -> int:
	for candidate in (primary, fallback):
		if candidate is not None and candidate > 0:
			return int(candidate)
	raise ValueError(f"{field_name} must be > 0")


def _normalize_device(
	device_like: Union[torch.device, str, int],
) -> torch.device:
	if isinstance(device_like, torch.device):
		return device_like
	if isinstance(device_like, str):
		return torch.device(device_like)
	if isinstance(device_like, int):
		return torch.device(f"cuda:{device_like}")
	raise ValueError(f"Unsupported device specification: {device_like}")


class _DtypeResolver:
	_DTYPE_MAP: Dict[str, torch.dtype] = {
		"uint8": torch.uint8,
		"fp8_ds_mla": torch.uint8,
		"float32": torch.float32,
		"float16": torch.float16,
		"bfloat16": torch.bfloat16,
		"float8_e4m3fn": torch.float8_e4m3fn,
		"float8_e5m2": torch.float8_e5m2,
	}

	@classmethod
	def from_string(cls, dtype_str: Optional[str]) -> torch.dtype:
		if dtype_str is None:
			return torch.bfloat16
		normalized = dtype_str.lower().replace("torch.", "")
		if normalized not in cls._DTYPE_MAP:
			raise ValueError(f"Unsupported kv dtype '{dtype_str}'")
		return cls._DTYPE_MAP[normalized]


@dataclass(frozen=True, eq=False)
class DecodeTokenWritePlan:
	"""Validated step addressing shared by layer writes on the issuing stream.

	Source references prevent identity reuse. Inference tensors do not track
	versions and cannot enter the automatic cache. Explicit plans are step-scoped
	leases: callers keep unversioned inputs immutable and prepare inside capture
	when capturing, so replay includes the addressing computations.
	"""

	offsets: torch.Tensor
	flat_indices: torch.Tensor
	flat_slots: torch.Tensor
	active: torch.Tensor
	inputs: Tuple[Optional[torch.Tensor], ...]
	versions: Tuple[Optional[int], ...]
	geometry: Tuple[int, int, int]

	@property
	def cacheable(self) -> bool:
		return all(t is None or v is not None for t, v in zip(self.inputs, self.versions))

	def matches(self, inputs, geometry) -> bool:
		return len(self.inputs) == len(self.versions) == len(inputs) and self.geometry == geometry and all(
			old is new and (new is None or version == _decode_index_version(new))
			for old, new, version in zip(self.inputs, inputs, self.versions)
		)


def _decode_index_version(tensor: Optional[torch.Tensor]) -> Optional[int]:
	if tensor is None or tensor.is_inference():
		return None
	return tensor._version


@dataclass(frozen=True)
class GPUPagedKVStats:
	num_total_pages: int
	num_free_pages: int
	num_used_pages: int
	num_total_pages_allocated: int


@dataclass(frozen=True)
class PrefixGPUShareStats:
	logical_page_references: int
	physical_pages: int
	keyed_physical_pages: int
	multi_referenced_pages: int
	reused_logical_references: int


@dataclass(frozen=True)
class CUDAGraphPageTableState:
	"""Fixed-capacity page-table state for CUDA graph consumers."""

	table: torch.Tensor
	slot_indices: torch.Tensor
	slot_to_seq_id: torch.Tensor
	num_valid_slots: int
	max_slots: int
	max_pages_per_sequence: int
	rebuild_version: int


@dataclass(frozen=True)
class GPUPagedKVSuffixAppendPlan:
	"""Destination metadata for multi-token suffix writes into GPU paged KV."""

	sequence_ids: List[int]
	prefix_values: Tuple[int, ...]
	suffix_values: Tuple[int, ...]
	slot_values: Tuple[int, ...]
	total_suffix_tokens: int
	prefix_lens: torch.Tensor
	suffix_lens: torch.Tensor
	cache_seqlens: torch.Tensor
	token_starts: torch.Tensor
	slot_indices: torch.Tensor
	page_table: torch.Tensor

	@property
	def batch_size(self) -> int:
		return len(self.sequence_ids)


@dataclass(frozen=True)
class GPUPagedKVConfig:
	num_layers: int
	num_pages: int
	page_size_tokens: int
	num_k_heads: int
	k_head_dim: int
	num_v_heads: Optional[int]
	v_head_dim: Optional[int]
	kv_dtype: torch.dtype
	cuda_graph_max_pages_per_sequence: Optional[int] = None
	cuda_graph_max_slots: Optional[int] = None
	logical_to_physical_layer: Optional[Sequence[int]] = None
	max_model_len: Optional[int] = None
	prefill_pool_dtype: Optional[torch.dtype] = None

	@classmethod
	def from_device_config(
		cls,
		*,
		device_config: DevicePagedKVConfig,
		model_config: ModelConfig,
		kv_dtype: Optional[torch.dtype] = None,
	) -> "GPUPagedKVConfig":
		num_layers = _resolve_positive(
			_positive_or_none(device_config.num_layers),
			_positive_or_none(model_config.num_hidden_layers),
			"Device_Paged_KV_Config.num_layers",
		)
		pages_per_layer = _require_positive(
			device_config.num_pages_per_layer,
			"Device_Paged_KV_Config.num_pages_per_layer",
		)
		page_size = _require_positive(
			device_config.page_size, "Device_Paged_KV_Config.page_size"
		)
		model_heads = _positive_or_none(
			model_config.num_key_value_heads
		) or _positive_or_none(model_config.num_attention_heads)
		num_k_heads = _resolve_positive(
			_positive_or_none(device_config.num_k_heads),
			model_heads,
			"Device_Paged_KV_Config.num_k_heads",
		)
		num_kv_dim = _resolve_positive(
			_positive_or_none(device_config.k_head_dim),
			_positive_or_none(model_config.head_dim),
			"Device_Paged_KV_Config.k_head_dim",
		)
		raw_v_heads = device_config.num_v_heads
		if raw_v_heads is None or raw_v_heads < 0:
			raise ValueError("Device_Paged_KV_Config.num_v_heads must be >= 0")
		if raw_v_heads == 0:
			resolved_v_heads = 0
			resolved_v_dim = 0
		else:
			resolved_v_heads = _resolve_positive(
				_positive_or_none(raw_v_heads),
				num_k_heads,
				"Device_Paged_KV_Config.num_v_heads",
			)
			resolved_v_dim = _resolve_positive(
				_positive_or_none(device_config.v_head_dim),
				num_kv_dim,
				"Device_Paged_KV_Config.v_head_dim",
			)

		dtype = kv_dtype
		if dtype is None:
			dtype = _DtypeResolver.from_string(device_config.kv_dtype)

		return cls(
			num_layers=num_layers,
			num_pages=pages_per_layer,
			page_size_tokens=page_size,
			num_k_heads=num_k_heads,
			k_head_dim=num_kv_dim,
			num_v_heads=resolved_v_heads,
			v_head_dim=resolved_v_dim,
			kv_dtype=dtype,
		)

	@classmethod
	def from_engine(
		cls, *, engine_config: EngineConfig, model_config: ModelConfig
	) -> "GPUPagedKVConfig":
		basic = engine_config.Basic_Config
		dtype = getattr(basic, "kv_dtype_torch", None)
		if dtype is None:
			dtype = _DtypeResolver.from_string(getattr(basic, "kv_dtype", None))
		return cls.from_device_config(
			device_config=engine_config.Device_Paged_KV_Config,
			model_config=model_config,
			kv_dtype=dtype,
		)

	@property
	def has_v_cache(self) -> bool:
		return bool(self.num_v_heads and self.v_head_dim)


def _normalize_gpu_layer_mapping(
	mapping: Optional[Sequence[int]],
	num_layers: int,
) -> Optional[Tuple[int, ...]]:
	if mapping is None:
		return None
	normalized = tuple(int(layer_id) for layer_id in mapping)
	validate_layer_mapping("GPU KV", "paged", normalized)
	for logical_layer_id, physical_layer_id in enumerate(normalized):
		if physical_layer_id >= int(num_layers):
			raise ValueError(
				"GPU KV logical_to_physical_layer entry out of range: "
				f"logical layer {logical_layer_id} maps to physical layer "
				f"{physical_layer_id}, but num_layers={num_layers}"
			)
	return normalized


class _TensorStack:
	"""A lightweight stack backed by a tensor for deterministic page allocation.

	Pops return the top ``count`` elements in stack-pop order (top first, so a
	fresh stack pops ascending page ids ``[0, 1, ..., count - 1]``). Pushing a
	batch stores it reversed so freeing an ascending run and re-popping it
	preserves ascending contiguity for Host<->GPU DMA coalescing.
	"""

	def __init__(self, capacity: int):
		self._buffer = torch.empty(capacity, dtype=torch.int32)
		self._size = 0
		if capacity > 0:
			self.push(torch.arange(capacity, dtype=torch.int32))

	@property
	def size(self) -> int:
		return self._size

	@property
	def capacity(self) -> int:
		return self._buffer.numel()

	def push(self, values: torch.Tensor | Iterable[int]) -> None:
		if isinstance(values, torch.Tensor):
			tensor = values.to(dtype=torch.int32).reshape(-1)
		else:
			tensor = torch.as_tensor(list(values), dtype=torch.int32).reshape(-1)
		count = int(tensor.numel())
		if count == 0:
			return
		if self._size + count > self.capacity:
			raise RuntimeError("TensorStack overflow")
		self._buffer[self._size : self._size + count] = tensor.flip(0)
		self._size += count

	def pop(self, count: int) -> torch.Tensor:
		if count < 0:
			raise ValueError("count must be non-negative")
		if count > self._size:
			raise RuntimeError("Insufficient elements in TensorStack")
		start = self._size - count
		result = self._buffer[start : self._size].flip(0).clone()
		self._size = start
		return result


@dataclass
class _SequenceState:
	pages: torch.Tensor

	def capacity_tokens(self, page_size_tokens: int) -> int:
		return int(self.pages.numel()) * page_size_tokens

	def append_pages(self, new_pages: torch.Tensor) -> None:
		if self.pages.numel() == 0:
			self.pages = new_pages.clone()
		else:
			self.pages = torch.cat([self.pages, new_pages], dim=0)


class GPUPagedKVGeometry:
	"""Utility helpers mirroring the host geometry checks.

	``ownership``/``rank`` make this the ONE global->local boundary (decode
	context parallel): callers keep passing GLOBAL token counts, and
	``required_pages`` answers with the pages THIS RANK stores of such a
	sequence — the owned pages, which can be zero for a short sequence on a
	late rank. With ``ownership=None`` (replicated KV) every identity is
	bit-identical to the pre-ownership arithmetic.
	"""

	def __init__(
		self,
		config: GPUPagedKVConfig,
		ownership: Optional[KVOwnership] = None,
		rank: Optional[int] = None,
	):
		self._config = config
		if (ownership is None) != (rank is None):
			raise ContextParallelError(
				"GPUPagedKVGeometry: ownership and rank come together "
				f"(got ownership={ownership!r}, rank={rank!r})"
			)
		if ownership is not None:
			# Validates page-granular ownership and the rank once, loudly.
			ownership.local_page_count(0, config.page_size_tokens, rank)
		self._ownership = ownership
		self._rank = rank

	@property
	def config(self) -> GPUPagedKVConfig:
		return self._config

	@property
	def ownership(self) -> Optional[KVOwnership]:
		return self._ownership

	@property
	def ownership_rank(self) -> Optional[int]:
		return self._rank

	def ensure_layer_bounds(self, layer_idx: int, context: str) -> None:
		if layer_idx < 0 or layer_idx >= self._config.num_layers:
			raise IndexError(f"{context}: layer_idx {layer_idx} out of range")

	def ensure_positive_tokens(self, num_tokens: int, context: str) -> None:
		if num_tokens <= 0:
			raise ValueError(
				f"{context}: num_tokens must be > 0, got {num_tokens}"
			)

	def required_pages(
		self,
		num_tokens: Union[int, Sequence[int], torch.Tensor],
	) -> Union[int, torch.Tensor]:
		"""Pages THIS RANK needs for sequences of GLOBAL ``num_tokens``."""

		page_size = self._config.page_size_tokens
		if isinstance(num_tokens, int):
			self.ensure_positive_tokens(num_tokens, "required_pages")
			global_pages = _ceil_div(num_tokens, page_size)
			return pages_on_rank(
				global_pages, page_size, self._ownership, self._rank or 0
			)

		tokens = self._normalize_token_vector(num_tokens, "required_pages")
		global_pages = torch.div(
			tokens + (page_size - 1), page_size, rounding_mode="floor"
		)
		if self._ownership is None:
			return global_pages
		own = self._ownership
		pages_per_run = own.interleave // page_size
		span = pages_per_run * own.group_size
		full = torch.div(global_pages, span, rounding_mode="floor")
		rest = global_pages - full * span
		in_rest = (rest - self._rank * pages_per_run).clamp(
			min=0, max=pages_per_run
		)
		return full * pages_per_run + in_rest

	def _normalize_token_vector(
		self, values: Union[Sequence[int], torch.Tensor], context: str
	) -> torch.Tensor:
		tokens = torch.as_tensor(values, dtype=torch.long, device="cpu")
		if tokens.dim() != 1:
			raise ValueError(
				f"{context}: expected 1-D tensor of token counts, got shape {tuple(tokens.shape)}"
			)
		if tokens.numel() == 0:
			raise ValueError(f"{context}: token count vector must be non-empty")
		if torch.any(tokens <= 0):
			raise ValueError(f"{context}: all token counts must be positive")
		return tokens


class GPUPagedKVLayout:
	"""Computes tensor shapes and byte sizes similar to the host layout."""

	def __init__(self, config: GPUPagedKVConfig):
		self._config = config
		element_size = torch.tensor([], dtype=config.kv_dtype).element_size()
		self._k_page_bytes = (
			config.page_size_tokens
			* config.num_k_heads
			* config.k_head_dim
			* element_size
		)
		if config.has_v_cache:
			self._v_page_bytes = (
				config.page_size_tokens
				* config.num_v_heads
				* config.v_head_dim
				* element_size
			)
		else:
			self._v_page_bytes = 0

	@property
	def k_page_bytes(self) -> int:
		return self._k_page_bytes

	@property
	def v_page_bytes(self) -> int:
		return self._v_page_bytes


class _GPUPageTableManager:
	"""Maintains active and CUDA-graph page-table views.

	``gpu_table`` preserves the active-table semantics:
	``[current_slots, current_max_pages]`` aligned to the latest rebuild.
	CUDA graph consumers use ``get_cuda_graph_table()``, which exposes
	separate fixed-capacity storage updated in-place by rebuilds.
	"""

	def __init__(
		self,
		device: torch.device,
		max_pages_per_sequence: int,
		max_slots: int,
	):
		self.device = device
		self.graph_max_pages_per_sequence = int(max_pages_per_sequence)
		self.max_pages_per_sequence = int(max_pages_per_sequence)
		self.max_slots = int(max_slots)
		self.seq_id_to_slot: Dict[int, int] = {}
		self.slot_to_seq_id: List[
			Optional[int]
		] = []  # this is also sequence order
		# Active GPU tensor of shape [current_slots, current_max_pages].
		self.gpu_table: Optional[torch.Tensor] = None
		# Grow-only flat GPU slab backing ``gpu_table`` across batch-size churn
		# so rebuilds avoid per-boundary GPU allocations and -1 fill kernels.
		self._gpu_table_storage: Optional[torch.Tensor] = None
		# Stable graph tensor of shape [max_slots, graph_max_pages_per_sequence].
		self._cuda_graph_table: Optional[torch.Tensor] = None
		self._cuda_graph_table_valid: bool = False
		self._cuda_graph_slot_count: int = 0
		# Per-slot count of graph-table columns this manager has ever written,
		# i.e. the only columns that can hold anything but the ``-1`` the
		# storage was created with. It is what makes a refresh cost
		# O(the rows' real page counts) instead of O(the reserved width): the
		# table is sized for the DEPLOYMENT context bound (16384 columns at a
		# 1M span and 64-token pages) while a decode row owns ~100, so a
		# full-width clear moved tens of MB per step to re-establish ``-1`` in
		# columns that already held it. Invariant, maintained by
		# ``_update_cuda_graph_table`` / ``clear_cuda_graph_rows`` as the only
		# writers: ``table[slot, j] == -1`` for every ``j >= extent[slot]``.
		# Sized here, not when the table is lazily created, so the list is
		# never short of ``max_slots`` for a caller that reaches the refresh
		# first.
		self._cuda_graph_row_extents: List[int] = [0] * int(max_slots)
		# Small cached 1-D slot_ids,like [0, 1, 2, ...] total length is len(sequence_ids)
		self._slot_index_tensor: Optional[torch.Tensor] = None
		# Cached tensor mirroring slot_to_seq_id on device for downstream consumers.
		self._slot_to_seq_id_tensor: Optional[torch.Tensor] = None
		# Fixed-capacity backing for the two 1-D tensors above. Both are part
		# of the CUDA-graph-visible state (``get_cuda_graph_state``) and the
		# Kimi-K2.5 graph adapter reads them directly, so a rebuild updates
		# them in place instead of allocating. This is hardening rather than a
		# requirement of the GLM-5 path, which binds its slot indices as static
		# graph inputs and copies values into them.
		# ``_slot_index_storage`` is a constant arange, so a prefix of it holds
		# exactly the values the per-rebuild tensor held.
		self._slot_index_storage: Optional[torch.Tensor] = None
		self._slot_to_seq_id_storage: Optional[torch.Tensor] = None
		# Number of slots the current 1-D views expose.
		self._slot_count: int = 0
		# Flattened list of active page indices ordered by slot_to_seq_id.
		self._active_page_indices_cpu: Optional[torch.Tensor] = None
		# Monotonic version bumped on every logical page-table rebuild/clear so
		# decode-side gather caches can invalidate even when the GPU tensor is
		# reused in place and keeps the same data_ptr().
		self.rebuild_version: int = 0
		# Decode context parallel only: a reserved, never-written pool page id
		# written at COLUMN 0 of a row whose sequence has NO page on this rank.
		# The trtllm-gen decode launch clamps a zero length to 1 and reads
		# column 0 of that row, so column 0 must name a valid (mapped, finite)
		# page, never the ``-1`` empty rows are otherwise padded with; the
		# row's partial attention is then discarded by the LSE merge's
		# ``present`` mask. ``None`` (replicated KV) keeps rows all ``-1``:
		# a replicated row always has >= 1 page.
		self.zero_length_pad_page: Optional[int] = None
		self._last_cpu_table: Optional[torch.Tensor] = None
		self._last_zero_length_pad_page: Optional[int] = None
		self._last_gpu_table_id: Optional[int] = None
		self._last_rebuild_unchanged: bool = False
		self._last_cuda_graph_table_id: Optional[int] = None
		self._last_sequences_ref: Optional[Dict[int, _SequenceState]] = None
		self._last_pages_version: Optional[int] = None
		# 2-slot pinned CPU staging ring for async H2D page-table transfers.
		# Writing into ``1 - self._last_valid_slot`` keeps ``_last_cpu_table``
		# intact while avoiding pageable staging allocations; a per-slot CUDA
		# event ensures a slot is never overwritten while an earlier async H2D
		# copy is still reading it.
		self._pinned_cpu_ring: List[Optional[torch.Tensor]] = [None, None]
		self._pinned_ring_events: List[Optional[torch.cuda.Event]] = [None, None]
		self._last_valid_slot: int = 0
		# 2-slot pinned int64 staging ring for async H2D _slot_to_seq_id updates.
		self._slot_to_seq_id_pinned_ring: List[Optional[torch.Tensor]] = [None, None]
		self._slot_to_seq_id_ring_events: List[Optional[torch.cuda.Event]] = [None, None]
		self._slot_to_seq_id_ring_slot: int = 0

	@property
	def last_rebuild_unchanged(self) -> bool:
		return self._last_rebuild_unchanged

	def _acquire_cpu_staging(
		self, num_slots: int, desired_pages: int
	) -> Tuple[torch.Tensor, Optional[int]]:
		"""Return a writable CPU staging slice ``[num_slots, desired_pages]``.

		On CUDA devices, returns a view into the non-active slot of a 2-slot
		pinned host buffer ring after waiting on that slot's prior copy event.
		On CPU devices (unit tests), returns a plain CPU tensor.
		"""
		if self.device.type != "cuda" or num_slots == 0 or desired_pages == 0:
			return torch.full((num_slots, desired_pages), -1, dtype=torch.int32), None
		write_slot = 1 - self._last_valid_slot
		prior_event = self._pinned_ring_events[write_slot]
		if prior_event is not None:
			prior_event.synchronize()
		buf = self._pinned_cpu_ring[write_slot]
		needed = int(num_slots) * int(desired_pages)
		if buf is None or int(buf.numel()) < needed:
			cur_elems = 0 if buf is None else int(buf.numel())
			new_elems = max(((needed + 4095) // 4096) * 4096, cur_elems)
			# Allocate outside InferenceMode so cached staging buffers can be
			# mutated both inside the decode inference_mode loop and during
			# non-inference_mode decode-entry/watermark rebuilds.
			with torch.inference_mode(False):
				buf = torch.empty(
					(new_elems,),
					dtype=torch.int32,
					pin_memory=True,
				)
			self._pinned_cpu_ring[write_slot] = buf
			self._pinned_ring_events[write_slot] = None
		cpu_view = buf[:needed].view(num_slots, desired_pages)
		cpu_view.numpy().fill(-1)
		return cpu_view, write_slot

	@torch.inference_mode(False)
	def rebuild(
		self,
		sequence_ids: Sequence[int],
		sequences: Dict[int, _SequenceState],
		*,
		pages_version: Optional[int] = None,
	) -> torch.Tensor:
		"""(Re)build the GPU page table for the provided sequence order.

		This preserves the original active-table API while also refreshing
		the separate graph-stable backing table when the active batch fits
		within reserved CUDA graph metadata capacity.
		"""
		# Address metadata must retain version counters even inside decode's
		# inference_mode: the per-step write cache detects in-place updates.
		wanted_order = list(sequence_ids)
		self._last_sequences_ref = sequences
		num_slots = len(wanted_order)
		order_match = self.slot_to_seq_id == wanted_order

		# O(1) short-circuit when the sequence order and page-mutation version
		# are both unchanged since the last rebuild.
		if (
			pages_version is not None
			and order_match
			and self.gpu_table is not None
			and self.gpu_table.shape[0] == num_slots
			and self._last_pages_version == pages_version
			and self._last_gpu_table_id == id(self.gpu_table)
			and self._last_zero_length_pad_page == self.zero_length_pad_page
			and (
				num_slots > self.max_slots
				or (
					self._cuda_graph_table_valid
					and self._cuda_graph_table is not None
					and self._last_cuda_graph_table_id == id(self._cuda_graph_table)
					and self._cuda_graph_slot_count == num_slots
				)
			)
		):
			self._last_rebuild_unchanged = True
			self.rebuild_version += 1
			return self.gpu_table[:num_slots, :]

		# Compute the maximum number of pages required by the provided sequences.
		max_required = 0
		for seq_id in wanted_order:
			state = sequences.get(seq_id)
			if state is None:
				continue
			max_required = max(max_required, int(state.pages.numel()))

		desired_pages = max_required + 1

		old_shape = self.gpu_table.shape if self.gpu_table is not None else None
		
		shape_match = self.gpu_table is not None and self.gpu_table.shape[0] == num_slots
		cols_match = self.gpu_table is not None and self.gpu_table.shape[1] == desired_pages

		reuse_existing = (
			self.gpu_table is not None
			and shape_match
			and cols_match
			and order_match
		)

		# DEBUG: Log detailed rebuild info
		if BATCHGEN_CB_DEBUG:
			logging.info(
				f"GPUPageTableManager.rebuild: "
				f"num_slots={num_slots}, new_max={desired_pages}, "
				f"old_shape={old_shape}, "
				f"shape_match={shape_match}, cols_match={cols_match}, "
				f"order_match={order_match}, "
				f"reuse_existing={reuse_existing}"
			)

		# Build the complete page table once in pinned CPU staging using fast
		# NumPy row copies so active-table and CUDA-graph refreshes are async
		# H2D copies (or a complete no-op when every row is unchanged), rather
		# than O(B) PyTorch slice-assign dispatches.
		cpu_table, write_slot = self._acquire_cpu_staging(num_slots, desired_pages)
		cpu_np = cpu_table.numpy()
		row_counts: List[int] = [0] * num_slots
		zero_pad = self.zero_length_pad_page
		for slot, seq_id in enumerate(wanted_order):
			state = sequences.get(seq_id)
			if state is None or state.pages.numel() == 0:
				if zero_pad is not None:
					# Context parallel: a zero-length row's column 0 must
					# be a readable page (see zero_length_pad_page).
					cpu_np[slot, 0] = zero_pad
					row_counts[slot] = 1
				continue
			pages = state.pages
			pages_cpu = (
				pages
				if (pages.device.type == "cpu" and pages.dtype == torch.int32)
				else pages.to("cpu", dtype=torch.int32)
			)
			pages_np = pages_cpu.numpy()
			count = int(pages_np.size)
			cpu_np[slot, :count] = pages_np
			row_counts[slot] = count

		table_unchanged = (
			reuse_existing
			and self._last_cpu_table is not None
			and self._last_gpu_table_id == id(self.gpu_table)
			and self._last_cpu_table.shape == cpu_table.shape
			and self._last_zero_length_pad_page == self.zero_length_pad_page
			and bool(np.array_equal(self._last_cpu_table.numpy(), cpu_np))
		)

		if reuse_existing:
			table = self.gpu_table
		else:
			needed = int(num_slots) * int(desired_pages)
			if needed == 0:
				with torch.inference_mode(False):
					table = torch.empty(
						(num_slots, desired_pages),
						dtype=torch.int32,
						device=self.device,
					)
			else:
				storage = self._gpu_table_storage
				if storage is None or int(storage.numel()) < needed:
					cur_elems = 0 if storage is None else int(storage.numel())
					new_elems = max(
						((needed + 4095) // 4096) * 4096,
						cur_elems * 2,
					)
					with torch.inference_mode(False):
						storage = torch.empty(
							(new_elems,),
							dtype=torch.int32,
							device=self.device,
						)
					self._gpu_table_storage = storage
				table = storage[:needed].view(num_slots, desired_pages)

		# Replace mappings with exactly the requested order. This keeps
		# the slot mapping deterministic and equal in length to num_slots.
		self.seq_id_to_slot = {
			seq_id: idx for idx, seq_id in enumerate(wanted_order)
		}
		self.slot_to_seq_id = list(wanted_order)
		self.max_pages_per_sequence = int(desired_pages)

		# Reuse can retain a wider allocation after rows shrink. Clear its full
		# tail so the device table still equals the host-owned page-ID snapshot.
		fill_region = table[:num_slots, :]

		# The active and graph-stable tables may have been created while the
		# decode loop was under inference_mode. Watermark-driven rebuilds can run
		# outside that context, where mutating an inference tensor is illegal.
		with torch.inference_mode():
			cpu_table_read = False
			if not table_unchanged:
				if write_slot is not None:
					fill_region.copy_(cpu_table, non_blocking=True)
					cpu_table_read = True
				else:
					fill_region.copy_(cpu_table)
			if not reuse_existing:
				self.gpu_table = table
			# Refresh the graph-stable copy on every rebuild: a reused active
			# table can still gain pages (decode extension), and a stale graph
			# row would send KV writes to page -1. Copy directly async H2D from
			# pinned ``cpu_table`` on CUDA to avoid an extra SM-bound D2D copy.
			graph_read_cpu = self._update_cuda_graph_table(
				wanted_order,
				sequences,
				max_required,
				fill_region=fill_region,
				cpu_table=cpu_table if write_slot is not None else None,
				row_counts=row_counts,
				table_unchanged=table_unchanged,
			)
			if write_slot is not None and (cpu_table_read or graph_read_cpu):
				ev = self._pinned_ring_events[write_slot]
				if ev is None:
					ev = torch.cuda.Event()
					self._pinned_ring_events[write_slot] = ev
				ev.record()
		if not table_unchanged:
			self._last_cpu_table = cpu_table
			if write_slot is not None:
				self._last_valid_slot = write_slot
			# Lazy: invalidate flat active page indices instead of building eagerly.
			self._active_page_indices_cpu = None
		self._last_zero_length_pad_page = self.zero_length_pad_page
		self._last_gpu_table_id = id(self.gpu_table)
		self._last_pages_version = pages_version
		self._last_rebuild_unchanged = table_unchanged
		if not (
			order_match
			and self._slot_count == num_slots
			and self._slot_to_seq_id_tensor is not None
		):
			self._refresh_slot_view_tensors(wanted_order)
		self.rebuild_version += 1
		
		# DEBUG: Log final state after rebuild
		if BATCHGEN_CB_DEBUG:
			final_shape = self.gpu_table.shape if self.gpu_table is not None else None
			return_shape = table[:num_slots, :].shape
			logging.info(
				f"GPUPageTableManager.rebuild DONE: "
				f"self.gpu_table.shape={final_shape}, return_shape={return_shape}, "
				f"slot_to_seq_id_len={len(self.slot_to_seq_id)}"
			)
		
		return table[:num_slots, :]

	def rebuild_from_mirrored(
		self,
		source: "_GPUPageTableManager",
		sequence_ids: Sequence[int],
		sequences: Dict[int, _SequenceState],
		*,
		pages_version: Optional[int] = None,
	) -> torch.Tensor:
		"""Mirror ``source``'s already-rebuilt page table without rebuilding CPU staging.

		Valid only when the coordinator guarantees primary and auxiliary hold
		identical physical page ids (no keyed/shared pages assigned yet) on the
		same device and with matching zero-length pad pages. Copies ``source``'s
		active table GPU->GPU (or CPU->CPU) and updates this manager's own
		CUDA-graph backing table and slot tensors in place.
		"""
		wanted_order = list(sequence_ids)
		self._last_sequences_ref = sequences
		num_slots = len(wanted_order)
		order_match = self.slot_to_seq_id == wanted_order

		if (
			pages_version is not None
			and order_match
			and self.gpu_table is not None
			and self.gpu_table.shape[0] == num_slots
			and self._last_pages_version == pages_version
			and self._last_gpu_table_id == id(self.gpu_table)
			and self._last_zero_length_pad_page == self.zero_length_pad_page
			and (
				num_slots > self.max_slots
				or (
					self._cuda_graph_table_valid
					and self._cuda_graph_table is not None
					and self._last_cuda_graph_table_id == id(self._cuda_graph_table)
					and self._cuda_graph_slot_count == num_slots
				)
			)
		):
			self._last_rebuild_unchanged = True
			self.rebuild_version += 1
			return self.gpu_table[:num_slots, :]

		src_table = source.gpu_table
		if (
			src_table is None
			or source.device != self.device
			or source.zero_length_pad_page != self.zero_length_pad_page
			or source.slot_to_seq_id != wanted_order
		):
			return self.rebuild(wanted_order, sequences, pages_version=pages_version)

		desired_pages = int(src_table.shape[1])
		max_required = max(0, desired_pages - 1)
		shape_match = self.gpu_table is not None and self.gpu_table.shape[0] == num_slots
		cols_match = self.gpu_table is not None and self.gpu_table.shape[1] == desired_pages
		reuse_existing = (
			self.gpu_table is not None
			and shape_match
			and cols_match
			and order_match
		)
		table_unchanged = (
			reuse_existing
			and source._last_rebuild_unchanged
			and self._last_gpu_table_id == id(self.gpu_table)
			and self._last_zero_length_pad_page == self.zero_length_pad_page
			and self._last_cpu_table is not None
			and source._last_cpu_table is not None
			and self._last_cpu_table.shape == source._last_cpu_table.shape
		)
		if reuse_existing:
			table = self.gpu_table
		else:
			needed = int(num_slots) * int(desired_pages)
			if needed == 0:
				with torch.inference_mode(False):
					table = torch.empty(
						(num_slots, desired_pages),
						dtype=torch.int32,
						device=self.device,
					)
			else:
				storage = self._gpu_table_storage
				if storage is None or int(storage.numel()) < needed:
					cur_elems = 0 if storage is None else int(storage.numel())
					new_elems = max(
						((needed + 4095) // 4096) * 4096,
						cur_elems * 2,
					)
					with torch.inference_mode(False):
						storage = torch.empty(
							(new_elems,),
							dtype=torch.int32,
							device=self.device,
						)
					self._gpu_table_storage = storage
				table = storage[:needed].view(num_slots, desired_pages)

		self.seq_id_to_slot = dict(source.seq_id_to_slot)
		self.slot_to_seq_id = list(wanted_order)
		self.max_pages_per_sequence = int(desired_pages)
		fill_region = table[:num_slots, :desired_pages]
		row_counts = [
			(
				int(sequences[sid].pages.numel())
				if (sid in sequences and sequences[sid].pages.numel() > 0)
				else (1 if self.zero_length_pad_page is not None else 0)
			)
			for sid in wanted_order
		]

		with torch.inference_mode():
			if not table_unchanged:
				fill_region.copy_(src_table[:num_slots, :desired_pages])
			if not reuse_existing:
				self.gpu_table = table
			self._update_cuda_graph_table(
				wanted_order,
				sequences,
				max_required,
				fill_region=fill_region,
				cpu_table=None,
				row_counts=row_counts,
				table_unchanged=table_unchanged,
			)
		if not table_unchanged:
			self._last_cpu_table = source._last_cpu_table
			self._active_page_indices_cpu = None
		self._last_zero_length_pad_page = self.zero_length_pad_page
		self._last_gpu_table_id = id(self.gpu_table)
		self._last_pages_version = pages_version
		self._last_rebuild_unchanged = table_unchanged
		if not (
			order_match
			and self._slot_count == num_slots
			and self._slot_to_seq_id_tensor is not None
		):
			if (
				num_slots <= self.max_slots
				and source._slot_to_seq_id_tensor is not None
				and source._slot_to_seq_id_tensor.device == self.device
				and int(source._slot_to_seq_id_tensor.shape[0]) >= num_slots
			):
				if self._slot_index_storage is None:
					with torch.inference_mode(False):
						self._slot_index_storage = torch.arange(
							self.max_slots, dtype=torch.int32, device=self.device
						)
				if self._slot_to_seq_id_storage is None:
					with torch.inference_mode(False):
						self._slot_to_seq_id_storage = torch.zeros(
							self.max_slots, dtype=torch.int64, device=self.device
						)
				if num_slots:
					with torch.inference_mode():
						self._slot_to_seq_id_storage[:num_slots].copy_(
							source._slot_to_seq_id_tensor[:num_slots]
						)
				self._slot_index_tensor = self._slot_index_storage[:num_slots]
				self._slot_to_seq_id_tensor = self._slot_to_seq_id_storage[:num_slots]
				self._slot_count = num_slots
			else:
				self._refresh_slot_view_tensors(wanted_order)
		self.rebuild_version += 1
		return table[:num_slots, :]

	def _update_cuda_graph_table(
		self,
		sequence_ids: Sequence[int],
		sequences: Dict[int, _SequenceState],
		max_required: int,
		*,
		fill_region: Optional[torch.Tensor] = None,
		cpu_table: Optional[torch.Tensor] = None,
		row_counts: Optional[List[int]] = None,
		table_unchanged: bool = False,
	) -> bool:
		num_slots = len(sequence_ids)
		if num_slots > self.max_slots or max_required > self.graph_max_pages_per_sequence:
			self._cuda_graph_table_valid = False
			return False
		table = self._ensure_cuda_graph_table()
		extents = self._cuda_graph_row_extents
		if (
			table_unchanged
			and self._cuda_graph_table_valid
			and self._last_cuda_graph_table_id == id(table)
			and self._cuda_graph_slot_count == num_slots
			and row_counts is not None
			and extents[:num_slots] == row_counts
		):
			return False
		read_cpu_table = False
		# Bulk refresh bounded by the active batch's max dirty width. The
		# reserved width is the deployment context bound; writing all of it for
		# every row would move tens of MB per step. Everything past
		# ``max(previous, count)`` is already ``-1`` by the extent invariant.
		if (cpu_table is not None or fill_region is not None) and row_counts is not None:
			max_dirty = 0
			for slot in range(num_slots):
				dirty = row_counts[slot] if row_counts[slot] >= extents[slot] else extents[slot]
				if dirty > max_dirty:
					max_dirty = dirty
			if num_slots > 0 and max_dirty > 0:
				src_cols = int(cpu_table.shape[1]) if cpu_table is not None else int(fill_region.shape[1])
				copy_cols = min(max_dirty, src_cols)
				if copy_cols > 0:
					# Always copy GPU->GPU from ``fill_region`` when available:
					# ``fill_region`` was already populated by a contiguous 1D
					# pinned async H2D copy, whereas slicing ``cpu_table[:, :copy_cols]``
					# (``copy_cols = desired_pages - 1``) produces a non-contiguous
					# CPU view that forces PyTorch to materialize a pageable temp
					# buffer and synchronously drain the compute stream.
					if fill_region is not None:
						table[:num_slots, :copy_cols].copy_(
							fill_region[:, :copy_cols]
						)
					elif cpu_table is not None:
						src_cpu = (
							cpu_table
							if copy_cols == int(cpu_table.shape[1])
							else cpu_table[:, :copy_cols].contiguous()
						)
						table[:num_slots, :copy_cols].copy_(
							src_cpu, non_blocking=True
						)
						read_cpu_table = True
				if max_dirty > copy_cols:
					table[:num_slots, copy_cols:max_dirty].fill_(-1)
			extents[:num_slots] = row_counts
		else:
			for slot, seq_id in enumerate(sequence_ids):
				state = sequences.get(seq_id)
				count = 0 if state is None else int(state.pages.numel())
				previous = extents[slot]
				if count:
					pages = state.pages.to(self.device, dtype=torch.int32)
					table[slot, :count] = pages[:count]
				elif self.zero_length_pad_page is not None:
					# Context parallel: keep column 0 readable for a zero-length
					# row (see zero_length_pad_page). The pad write counts toward
					# the extent so clear_cuda_graph_rows restores the -1.
					table[slot, 0] = self.zero_length_pad_page
					count = 1
				if previous > count:
					table[slot, count:previous] = -1
				extents[slot] = count
		# Slots the previous batch used and this one does not: bulk-clear up to
		# the widest previously written retired extent in one kernel launch.
		retired_end = min(self._cuda_graph_slot_count, self.max_slots)
		if num_slots < retired_end:
			max_retired = 0
			for slot in range(num_slots, retired_end):
				if extents[slot] > max_retired:
					max_retired = extents[slot]
			if max_retired > 0:
				table[num_slots:retired_end, :max_retired].fill_(-1)
			for slot in range(num_slots, retired_end):
				extents[slot] = 0
		self._cuda_graph_slot_count = num_slots
		self._cuda_graph_table_valid = True
		self._last_cuda_graph_table_id = id(table)
		return read_cpu_table

	def clear_cuda_graph_rows(self) -> None:
		"""Restore the graph table to all ``-1`` without touching unused columns.

		Only the columns this manager has written can differ from ``-1``, so
		resetting the reserved width would re-write (at a 1M span) tens of MB
		of columns that already hold it.
		"""
		self._last_cpu_table = None
		self._last_cuda_graph_table_id = None
		self._last_pages_version = None
		if self._cuda_graph_table is None:
			return
		table = self._cuda_graph_table
		extents = self._cuda_graph_row_extents
		max_extent = 0
		last_slot = -1
		for slot, extent in enumerate(extents):
			if extent:
				if extent > max_extent:
					max_extent = extent
				last_slot = slot
				extents[slot] = 0
		if last_slot >= 0 and max_extent > 0:
			table[: last_slot + 1, :max_extent].fill_(-1)

	def _ensure_cuda_graph_table(self) -> torch.Tensor:
		if self._cuda_graph_table is None:
			self._cuda_graph_table = torch.full(
				(self.max_slots, self.graph_max_pages_per_sequence),
				-1,
				dtype=torch.int32,
				device=self.device,
			)
		return self._cuda_graph_table

	def get_cuda_graph_table(self) -> torch.Tensor:
		table = self._ensure_cuda_graph_table()
		if not self._cuda_graph_table_valid:
			raise RuntimeError(
				"CUDA graph page table is not valid for the active rebuild; "
				f"capacity=({self.max_slots}, {self.graph_max_pages_per_sequence})"
			)
		return table

	def get_cuda_graph_state(self) -> CUDAGraphPageTableState:
		table = self.get_cuda_graph_table()
		slot_indices = self.get_slot_index_tensor()
		slot_to_seq_id = self.get_slot_to_seq_id_tensor()
		return CUDAGraphPageTableState(
			table=table,
			slot_indices=slot_indices,
			slot_to_seq_id=slot_to_seq_id,
			num_valid_slots=self._cuda_graph_slot_count,
			max_slots=self.max_slots,
			max_pages_per_sequence=self.graph_max_pages_per_sequence,
			rebuild_version=self.rebuild_version,
		)

	@property
	def slot_index_tensor(self) -> Optional[torch.Tensor]:
		"""Returns the cached 1-D slot-index tensor, or None before rebuild()."""
		return self._slot_index_tensor

	def get_slot_index_tensor(self) -> torch.Tensor:
		"""Returns a cached 1-D tensor mapping logical batch order to slots."""
		if self._slot_index_tensor is None:
			raise RuntimeError(
				"GPU page table slot indices unavailable; call rebuild() first"
			)
		tensor = self._slot_index_tensor
		return tensor

	def get_active_page_indices(self) -> torch.Tensor:
		if self._active_page_indices_cpu is None:
			if self.gpu_table is None:
				raise RuntimeError(
					"Active page indices unavailable; call rebuild() first"
				)
			self._active_page_indices_cpu = self._build_flat_page_index_tensor(
				self.slot_to_seq_id, self._last_sequences_ref or {}
			)
		return self._active_page_indices_cpu

	def get_slot_to_seq_id_tensor(
		self, batch_size: Optional[int] = None
	) -> torch.Tensor:
		"""Returns cached sequence ids ordered by the current slot mapping."""
		if self._slot_to_seq_id_tensor is None:
			raise RuntimeError(
				"GPU page table seq-id tensor unavailable; call rebuild() first"
			)
		tensor = self._slot_to_seq_id_tensor
		if batch_size is None:
			return tensor
		if batch_size > tensor.shape[0]:
			raise ValueError(
				f"Requested batch_size {batch_size} exceeds cached slot-to-seq tensor length {tensor.shape[0]}"
			)
		return tensor[:batch_size]

	def _stage_slot_seq_ids_pinned(
		self, sequence_ids: Sequence[int]
	) -> Tuple[torch.Tensor, int]:
		"""Fill the next slot of the 2-slot pinned int64 ring for async H2D."""
		num_slots = len(sequence_ids)
		write_slot = self._slot_to_seq_id_ring_slot
		prior_event = self._slot_to_seq_id_ring_events[write_slot]
		if prior_event is not None:
			prior_event.synchronize()
		buf = self._slot_to_seq_id_pinned_ring[write_slot]
		min_cap = max(self.max_slots, num_slots)
		if buf is None or int(buf.numel()) < min_cap:
			with torch.inference_mode(False):
				buf = torch.empty(
					(min_cap,), dtype=torch.int64, pin_memory=True
				)
			self._slot_to_seq_id_pinned_ring[write_slot] = buf
			self._slot_to_seq_id_ring_events[write_slot] = None
		buf.numpy()[:num_slots] = np.asarray(sequence_ids, dtype=np.int64)
		return buf[:num_slots], write_slot

	def _record_slot_seq_id_ring_event(self, write_slot: int) -> None:
		ev = self._slot_to_seq_id_ring_events[write_slot]
		if ev is None:
			ev = torch.cuda.Event()
			self._slot_to_seq_id_ring_events[write_slot] = ev
		ev.record()
		self._slot_to_seq_id_ring_slot = 1 - write_slot

	@torch.inference_mode(False)
	def _refresh_slot_view_tensors(self, sequence_ids: Sequence[int]) -> None:
		"""Point the 1-D graph-visible tensors at fixed-capacity prefixes.

		``_slot_index_tensor`` becomes a prefix of a constant arange and
		``_slot_to_seq_id_tensor`` a prefix of storage written in place via a
		2-slot pinned int64 ring + async H2D on CUDA, so both keep one address
		for the manager's life with zero pageable compute-stream sync. A batch
		past the reserved slot capacity keeps a per-rebuild allocation rather
		than growing the fixed storage; no captured graph can serve such a
		batch.
		"""
		num_slots = len(sequence_ids)
		if num_slots > self.max_slots:
			self._slot_index_tensor = torch.arange(
				num_slots, dtype=torch.int32, device=self.device
			)
			if self.device.type == "cuda" and num_slots:
				pinned_view, write_slot = self._stage_slot_seq_ids_pinned(
					sequence_ids
				)
				with torch.inference_mode(False):
					dst = torch.empty(
						(num_slots,), dtype=torch.int64, device=self.device
					)
					dst.copy_(pinned_view, non_blocking=True)
				self._record_slot_seq_id_ring_event(write_slot)
				self._slot_to_seq_id_tensor = dst
			else:
				self._slot_to_seq_id_tensor = torch.as_tensor(
					list(sequence_ids), dtype=torch.int64, device=self.device
				)
			self._slot_count = num_slots
			return
		if self._slot_index_storage is None:
			with torch.inference_mode(False):
				self._slot_index_storage = torch.arange(
					self.max_slots, dtype=torch.int32, device=self.device
				)
		if self._slot_to_seq_id_storage is None:
			with torch.inference_mode(False):
				self._slot_to_seq_id_storage = torch.zeros(
					self.max_slots, dtype=torch.int64, device=self.device
				)
		if num_slots:
			# In place: the storage may have been created under inference_mode
			# by an earlier rebuild inside the decode loop.
			if self.device.type == "cuda":
				pinned_view, write_slot = self._stage_slot_seq_ids_pinned(
					sequence_ids
				)
				with torch.inference_mode():
					self._slot_to_seq_id_storage[:num_slots].copy_(
						pinned_view, non_blocking=True
					)
				self._record_slot_seq_id_ring_event(write_slot)
			else:
				with torch.inference_mode():
					self._slot_to_seq_id_storage[:num_slots].copy_(
						torch.as_tensor(
							list(sequence_ids), dtype=torch.int64
						)
					)
		self._slot_index_tensor = self._slot_index_storage[:num_slots]
		self._slot_to_seq_id_tensor = self._slot_to_seq_id_storage[:num_slots]
		self._slot_count = num_slots

	def _build_flat_page_index_tensor(
		self, sequence_ids: Sequence[int], sequences: Dict[int, _SequenceState]
	) -> torch.Tensor:
		buffers: List[torch.Tensor] = []
		for seq_id in sequence_ids:
			state = sequences.get(seq_id)
			if state is None or state.pages.numel() == 0:
				continue  
			buffers.append(state.pages.to("cpu", dtype=torch.int64))
		if not buffers:
			return torch.empty(0, dtype=torch.int64)
		return torch.cat(buffers, dim=0)


class GPUPagedKVCacheManager:
	"""Per-GPU paged KV cache manager inspired by the host implementation."""

	def __init__(
		self,
		engine_config: Optional[EngineConfig] = None,
		model_config: Optional[ModelConfig] = None,
		*,
		config: Optional[GPUPagedKVConfig] = None,
		device: Optional[Union[str, int, torch.device]] = None,
		fixed_address_pool: bool = False,
		kv_ownership: Optional[KVOwnership] = None,
		kv_ownership_rank: Optional[int] = None,
	):
		"""``kv_ownership``/``kv_ownership_rank`` put this manager under decode
		context parallel: THE one global->local boundary. Invariant it
		establishes (``None`` = replicated KV, nothing changes):

		Under context parallel, rank ``r``'s device KV for a sequence of
		GLOBAL length ``n`` is a dense LOCAL sequence of
		``ownership.local_length(n, r)`` tokens at local positions
		``0..local_length-1``; its page-table row lists the rank's OWN pages
		in order — local page ``j`` holds global page
		``ownership.global_page_of_local(j, page_size, r)``
		(``j * G + r`` at interleave == page_size). Callers keep passing
		GLOBAL lengths and positions; allocation/growth demand
		(``required_pages``), decode write targets
		(``decode_write_targets``) and the host-restore page filter
		(``owned_host_page_rows``) convert here and nowhere else.
		"""
		if config is not None and (
			engine_config is not None or model_config is not None
		):
			raise ValueError(
				"Pass either `config` or (`engine_config`, `model_config`), not both"
			)

		if config is None:
			if engine_config is None or model_config is None:
				raise ValueError(
					"engine_config and model_config must be provided when config is absent"
				)
			config = GPUPagedKVConfig.from_engine(
				engine_config=engine_config, model_config=model_config
			)
			device_handle = engine_config.Basic_Config.device
			if device_handle is None:
				raise ValueError(
					"engine_config.Basic_Config.device must be specified for GPU KV manager"
				)
			resolved_device = _normalize_device(device_handle)
		else:
			if device is None:
				raise ValueError(
					"device must be provided when initializing with GPUPagedKVConfig"
				)
			resolved_device = _normalize_device(device)

		self._engine_config = engine_config
		self.config = config
		self._logical_to_physical_layer = _normalize_gpu_layer_mapping(
			self.config.logical_to_physical_layer,
			self.config.num_layers,
		)
		if (kv_ownership is None) != (kv_ownership_rank is None):
			raise ContextParallelError(
				"GPUPagedKVCacheManager: kv_ownership and kv_ownership_rank "
				"come together (None for replicated KV)"
			)
		self._kv_ownership = kv_ownership
		self._kv_ownership_rank = (
			None if kv_ownership_rank is None else int(kv_ownership_rank)
		)
		self._geometry = GPUPagedKVGeometry(
			self.config, self._kv_ownership, self._kv_ownership_rank
		)
		self._layout = GPUPagedKVLayout(self.config)
		self.device = resolved_device
		# Fixed-address pool: the KV tensors are carved from one reserved
		# virtual range instead of being cudaMalloc'd per initialize(), so a
		# destroy()/initialize() cycle across a phase switch returns the
		# physical pages to the driver while every pointer a decode graph
		# baked — pool bases, page-pointer tables, page-table storage — stays
		# put. These fields are set before _reset_runtime_state() and are NOT
		# cleared by it: that is what makes them survive destroy().
		self._fixed_address_pool = bool(fixed_address_pool)
		self._pool_arena = None
		self._fixed_pool_tensors: Optional[
			Tuple[torch.Tensor, Optional[torch.Tensor]]
		] = None
		# Depth of active decode-admission / capacity-snapshot sections (#424).
		self._capacity_snapshot_depth = 0
		self._reset_runtime_state()

	# ------------------------------------------------------------------
	# Public APIs
	# ------------------------------------------------------------------
	def initialize(self) -> None:
		"""Instantiates GPU tensors and prepares allocator state."""

		if self._is_initialized:
			logging.warning(
				"GPUPagedKVCacheManager.initialize called while already initialized; skipping"
			)
			return

		self._set_device()
		shape = (
			self.config.num_layers,
			self.config.num_pages,
			self.config.page_size_tokens,
			self.config.num_k_heads,
			self.config.k_head_dim,
		)
		v_shape = (
			(
				self.config.num_layers,
				self.config.num_pages,
				self.config.page_size_tokens,
				self.config.num_v_heads,
				self.config.v_head_dim,
			)
			if self.config.has_v_cache
			else None
		)
		if self._fixed_address_pool:
			self._initialize_fixed_address_pool(shape, v_shape)
			self._reserve_zero_length_pad_page()
			self._initialize_padding_pages()
			self._is_initialized = True
			return

		# The pool tensors live in a dedicated allocator pool: its segments
		# never serve other allocations, so when destroy() drops the tensors
		# the segments are whole-segment free and return to CUDA. Without the
		# isolation, allocations made while the pool is down (prefill
		# transients, the fresh page-table manager built inside destroy)
		# land in the freed segments and pin them partially occupied, and a
		# later same-size pool allocation OOMs against the fragmented cache.
		mem_pool_ctx = contextlib.nullcontext()
		if self.device.type == "cuda":
			self._mem_pool = torch.cuda.MemPool()
			mem_pool_ctx = torch.cuda.use_mem_pool(self._mem_pool, device=self.device)
		with mem_pool_ctx:
			# Initialize KV cache with zeros
			self._k_cache = torch.zeros(
				shape, dtype=self.config.kv_dtype, device=self.device
			)
			logging.debug("Initialized K cache %s", tuple(self._k_cache.shape))

			if self.config.has_v_cache:
				v_shape = (
					self.config.num_layers,
					self.config.num_pages,
					self.config.page_size_tokens,
					self.config.num_v_heads,
					self.config.v_head_dim,
				)
				self._v_cache = torch.zeros(
					v_shape, dtype=self.config.kv_dtype, device=self.device
				)
				logging.debug("Initialized V cache %s", tuple(self._v_cache.shape))
			else:
				self._v_cache = None

			self._refresh_page_pointer_tables()

		total_bytes = self._k_cache.element_size() * self._k_cache.numel() + (
			self._v_cache.element_size() * self._v_cache.numel()
			if self._v_cache is not None
			else 0
		)
		logging.debug(
			"GPUPagedKVCacheManager ready (device=%s, layers=%d, pages=%d, v_cache=%s, total_bytes=%d (%.2fGB))",
			self.device,
			self.config.num_layers,
			self.config.num_pages,
			"enabled" if self.config.has_v_cache else "disabled",
			total_bytes,
			total_bytes / (1024**3),
		)
		self._reserve_zero_length_pad_page()
		self._is_initialized = True

	@property
	def kv_ownership(self) -> Optional[KVOwnership]:
		"""Decode context-parallel ownership (None = replicated KV)."""
		return self._kv_ownership

	@property
	def kv_ownership_rank(self) -> Optional[int]:
		"""This rank's index in the context-parallel group (None = replicated)."""
		return self._kv_ownership_rank

	@property
	def zero_length_pad_page(self) -> Optional[int]:
		"""The reserved pad page id (context parallel only; see the page-table
		manager's field of the same name)."""
		return self._gpu_page_table_manager.zero_length_pad_page

	def _reserve_zero_length_pad_page(self) -> None:
		"""Take ONE pool page out of circulation under context parallel.

		A rank can hold no token of a short sequence, yet the trtllm-gen
		decode launch clamps that row's length to 1 and reads page-table
		column 0, so column 0 must name a valid page. The reserved page is
		never in any sequence's page list and never written (an owner row
		always has a real page: allocation precedes the write), so it holds
		the pool's initialization zeros — finite values whose partial
		attention the LSE merge discards via the ``present`` mask.

		Exact capacity identity: under context parallel the pool serves
		``num_pages - 1`` allocatable pages; replicated KV reserves nothing.
		Popped from the fresh free stack at every initialize(), so both pools
		of a dual coordinator reserve the SAME page id and their tables stay
		mirrored.
		"""
		if self._kv_ownership is None:
			return
		if self._free_pages.size < 1:
			raise ContextParallelError(
				"context-parallel KV pool needs at least one page to reserve "
				"as the zero-length pad page"
			)
		pad = int(self._free_pages.pop(1)[0].item())
		self._gpu_page_table_manager.zero_length_pad_page = pad

	def _make_pool_arena(self, nbytes: int):
		"""Reserve one virtual range for the KV pool.

		Split out so the fixed-address lifecycle can be exercised without a
		device: CUDA VMM is the only production implementation.
		"""
		if self.device.type != "cuda" or self.device.index is None:
			raise RuntimeError(
				"fixed_address_pool needs an indexed CUDA device, got "
				f"{self.device}"
			)
		from batchgen.cuda_graph.vmm_arena import VmmArena

		# 512 MiB chunks keep the round-up waste under 0.5 GiB and the
		# map/unmap handle count small.
		return VmmArena(self.device, nbytes, chunk_bytes=512 << 20)

	@torch.inference_mode()
	def _initialize_padding_pages(self) -> None:
		"""Only padding can be read before the first write after a VMM map."""
		pad = self.zero_length_pad_page
		page_id = 0 if pad is None else pad
		self._k_cache[:, page_id].zero_()
		if self._v_cache is not None:
			self._v_cache[:, page_id].zero_()

	def _initialize_fixed_address_pool(self, shape, v_shape) -> None:
		"""Map (or re-map) the reserved KV range and restore its tensors.

		The first call reserves one virtual range sized for the pool and carves
		the K (and optional V) tensor out of it. Later calls only map fresh
		physical memory under the *same* addresses, so the page-pointer tables
		built on the first call stay correct and anything that baked a pool
		pointer — a captured decode graph above all — keeps dereferencing the
		right memory after a phase switch.
		"""
		if self._pool_arena is None:
			k_bytes = _tensor_nbytes(shape, self.config.kv_dtype)
			v_bytes = (
				_tensor_nbytes(v_shape, self.config.kv_dtype) if v_shape else 0
			)
			self._pool_arena = self._make_pool_arena(
				k_bytes + v_bytes + _CARVE_SLACK_BYTES
			)
			self._pool_arena.map()
			k_cache = self._pool_arena.carve(shape, self.config.kv_dtype)
			v_cache = (
				self._pool_arena.carve(v_shape, self.config.kv_dtype)
				if v_shape
				else None
			)
			self._fixed_pool_tensors = (k_cache, v_cache)
		elif not self._pool_arena.is_mapped:
			self._pool_arena.map()

		self._k_cache, self._v_cache = self._fixed_pool_tensors
		self._refresh_page_pointer_tables()
		logging.debug(
			"GPUPagedKVCacheManager fixed-address pool mapped (device=%s, "
			"pages=%d, k_ptr=0x%x)",
			self.device,
			self.config.num_pages,
			self._k_cache.data_ptr(),
		)

	def _release_fixed_address_pool(self) -> None:
		"""Return the pool's physical pages while keeping every address.

		Unlike ``destroy()`` on the allocator-backed path this keeps the carved
		tensors, the page-pointer tables and the page-table manager — only the
		physical memory goes back to the driver, which is what the prefill
		phase needs.
		"""
		self._cached_decode_write_plan = None
		self._set_device()
		if self.device.type == "cuda":
			# Nothing may still be reading the pool when its pages go back.
			torch.cuda.synchronize(self.device)
		self._sequences = {}
		self._free_pages = _TensorStack(self.config.num_pages)
		self._gpu_page_refcounts = {}
		self._tracked_refcounts_dict = self._gpu_page_refcounts
		self._multi_ref_gpu_pages = set()
		self._multi_ref_version = 0
		self._exclusive_count_cache = {}
		self._tracked_refcount_len = 0
		self._shared_page_key_to_gpu_page = {}
		self._gpu_page_to_shared_key = {}
		self._load_skip_leading_pages = {}
		self.clear_page_table()
		if self._pool_arena is not None and self._pool_arena.is_mapped:
			self._pool_arena.unmap()
		self._is_initialized = False

	@property
	def uses_fixed_address_pool(self) -> bool:
		"""True when destroy()/initialize() unmap and map one reserved range.

		The phase-switch lifecycle needs this: it releases the pool's physical
		pages for the prefill phase and maps them back afterwards, and anything
		that baked a pool pointer (a captured decode graph above all) is only
		still correct because the addresses did not move.
		"""
		return self._fixed_address_pool

	@property
	def geometry(self) -> GPUPagedKVGeometry:
		"""Global-to-local page geometry for this GPU KV pool."""
		return self._geometry

	@property
	def pool_is_mapped(self) -> bool:
		"""True when the KV pool's physical memory is currently mapped."""
		if self._fixed_address_pool:
			return self._pool_arena is not None and self._pool_arena.is_mapped
		return self._is_initialized

	def assert_pool_mapped(self, context: str) -> None:
		"""Fail loud before anything dereferences an unmapped KV pool."""
		if not self.pool_is_mapped:
			raise RuntimeError(
				f"{context}: GPU KV pool is not mapped; a decode replay or KV "
				"access in this state would read unmapped device memory"
			)

	@contextlib.contextmanager
	def capacity_snapshot(self):
		"""Hold the KV region mapped for a decode admission / capacity read.

		PR #424 made decode admission read live all-rank capacity, so the pool
		must not be torn down underneath a snapshot. Entering this section
		asserts the pool is mapped and makes ``destroy()`` fail loud instead of
		unmapping it mid-decision.
		"""
		self.assert_pool_mapped("capacity_snapshot")
		self._capacity_snapshot_depth += 1
		try:
			yield self
		finally:
			self._capacity_snapshot_depth -= 1

	def destroy(self, *, empty_cuda_cache: bool = False) -> None:
		"""
		Releases GPU buffers and resets the allocator state so it can be reused.

		Args:
			empty_cuda_cache: If ``True``, clears PyTorch’s CUDA caching allocator
				after all tensor references have been dropped, allowing reserved
				memory to be returned to the driver. The default is ``False``.

				This is typically used only when transitioning from the decode
				stage to the prefill stage. During the prefill stage, the GPU will
				continue to rely on the caching allocator’s memory, so clearing the
				cache is usually unnecessary.

				When the manager allocated its tensors in a dedicated MemPool
				(CUDA devices), the cache is cleared regardless of this flag:
				the dead pool's segments cannot serve any other allocation, so
				they are returned to CUDA here.

		This is idempotent: calling destroy() twice in a row (e.g. back-to-back
		prefill cycles in generate()) is a no-op on the second call because
		_reset_runtime_state has already set _is_initialized=False and cleared
		all GPU buffer references. We log at debug level (not warning) to avoid
		scaring operators.
		"""

		if not self._is_initialized:
			logging.debug(
				"GPUPagedKVCacheManager.destroy called while uninitialized; "
				"no-op (state was already reset by a prior destroy call)"
			)
			return

		# #424 invariant: decode admission reads live all-rank capacity, so the
		# KV region may never be torn down while a snapshot is in flight.
		if self._capacity_snapshot_depth > 0:
			raise RuntimeError(
				"GPUPagedKVCacheManager.destroy() called inside a decode "
				f"admission / capacity snapshot ({self._capacity_snapshot_depth} "
				"open): the KV region must stay mapped for the whole section"
			)

		if self._fixed_address_pool:
			self._release_fixed_address_pool()
			return

		had_mem_pool = self._mem_pool is not None
		self._reset_runtime_state()
		# A dedicated pool's segments are invisible to other allocations
		# (that is the point of the isolation), so unlike general cached
		# segments they are useless while the pool is down: always return
		# them to CUDA. Prefill then reuses the memory through cudaMalloc
		# instead of through the allocator cache.
		if empty_cuda_cache or had_mem_pool:
			self._release_cached_cuda_memory()

	def allocate_pages(self, sequence_id: int, num_tokens: int) -> List[int]:
		"""Allocates enough pages to hold ``num_tokens`` for ``sequence_id``.

		``num_tokens`` is the GLOBAL length; under context parallel the demand
		is this rank's owned pages, which can be ZERO — the sequence is then
		registered with an empty page list so it still occupies a page-table
		slot (its row reads the zero-length pad page).
		"""

		self._ensure_initialized()
		required_pages = self._geometry.required_pages(num_tokens)
		state = self._sequences.get(sequence_id)
		current_pages = state.pages.numel() if state else 0
		missing = max(0, required_pages - current_pages)
		if missing == 0:
			if state is None:
				self._sequences[sequence_id] = _SequenceState(
					pages=torch.empty(0, dtype=torch.int32)
				)
				self._clear_active_page_pointer_tables()
			return []
		if missing > self._free_pages.size:
			raise RuntimeError(
				f"Insufficient free pages: need {missing}, have {self._free_pages.size}"
			)
		new_pages = self._free_pages.pop(missing)
		self._retain_gpu_pages(new_pages)
		if state is None:
			state = _SequenceState(pages=new_pages)
			self._sequences[sequence_id] = state
		else:
			state.append_pages(new_pages)
		self._clear_active_page_pointer_tables()
		return new_pages.tolist()

	def allocate_pages_for_sequences(
		self, sequence_ids: Sequence[int], num_tokens: Sequence[int]
	) -> Dict[int, List[int]]:
		"""Allocates enough pages to hold `num_tokens` for each sequence.

		All or nothing. The rows are validated one at a time while earlier
		rows already hold pages, so a row that fails (no positive page count,
		not enough free pages) first returns every row this call allocated,
		last row first. That restores the free stack in its original order,
		which a peer pool that mirrors this one relies on (see
		``DualKVCacheCoordinator._rollback_allocations``).
		"""

		self._ensure_initialized()
		if len(sequence_ids) != len(num_tokens):
			raise ValueError(
				"allocate_pages_for_sequences: sequence_ids and num_tokens must be the same length"
			)
		if not sequence_ids:
			return {}

		required_pages = self._geometry.required_pages(num_tokens).tolist()
		allocations: Dict[int, List[int]] = {}
		# (seq_id, page count before this call or None if created, new pages)
		undo: List[Tuple[int, Optional[int], torch.Tensor]] = []

		try:
			for seq_id, required in zip(sequence_ids, required_pages):
				required_int = int(required)
				if required_int < 0:
					raise ValueError(
						f"allocate_pages_for_sequences: required pages must be >= 0 for seq {seq_id}, got {required_int}"
					)
				if required_int == 0 and self._kv_ownership is None:
					# Replicated KV: geometry rejects non-positive token
					# counts, so a zero page demand cannot arise; keep the
					# historical loud failure.
					raise ValueError(
						f"allocate_pages_for_sequences: required pages must be positive for seq {seq_id}, got {required_int}"
					)

				state = self._sequences.get(seq_id)
				current = state.pages.numel() if state else 0
				missing = max(0, required_int - current)
				if missing == 0:
					if state is None:
						# Context parallel: this rank owns no page of the
						# sequence, but the row still needs a page-table slot
						# (and a mirrored entry in a dual coordinator).
						self._sequences[seq_id] = _SequenceState(
							pages=torch.empty(0, dtype=torch.int32)
						)
						undo.append((seq_id, None, torch.empty(0, dtype=torch.int32)))
					allocations[seq_id] = []
					continue

				if missing > self._free_pages.size:
					raise RuntimeError(
						f"Insufficient free pages for seq {seq_id}: need {missing}, free {self._free_pages.size}"
					)

				new_pages = self._free_pages.pop(missing)
				self._retain_gpu_pages(new_pages)
				if state is None:
					self._sequences[seq_id] = _SequenceState(pages=new_pages)
					self._load_skip_leading_pages.pop(int(seq_id), None)
				else:
					state.append_pages(new_pages)
				undo.append((seq_id, int(current) if state else None, new_pages))
				allocations[seq_id] = new_pages.tolist()
		except BaseException:
			self._undo_row_allocations(undo)
			raise
		if undo:
			self._clear_active_page_pointer_tables()
		return allocations

	def _undo_row_allocations(
		self, undo: Sequence[Tuple[int, Optional[int], torch.Tensor]]
	) -> None:
		"""Return the pages one call allocated, last row first.

		Each row's pages were popped as one slice and ``_release_gpu_pages``
		pushes them back as the same slice, so releasing the rows in reverse
		order leaves the free stack exactly as the call found it. The pages
		were free before the call, so their only reference is this call's
		and the release reclaims them all.
		"""

		for seq_id, previous_count, new_pages in reversed(undo):
			if previous_count is None:
				del self._sequences[seq_id]
			else:
				state = self._sequences[seq_id]
				state.pages = state.pages[:previous_count].clone()
			self._release_gpu_pages(new_pages)
		if undo:
			self._pages_version += 1

	def count_new_shared_pages(
		self,
		sequence_ids: Sequence[int],
		num_tokens: Sequence[int],
		page_keys_by_sequence: Sequence[Sequence[int]],
	) -> int:
		"""Read-only preview of ``allocate_pages_for_sequences_with_page_keys``.

		Returns the number of distinct physical pages the allocation would
		take from the free pool: a key already mapped by a resident sequence
		costs nothing, and a key shared between sequences of this batch is
		counted once. Runs the same validation as the allocation so a request
		the preview accepts cannot fail validation later; never mutates state.
		"""

		rows, new_keys = self._normalize_shared_page_keys(
			sequence_ids, num_tokens, page_keys_by_sequence
		)
		# Cache immutable tuple key inputs for an immediate follow-up
		# allocate_pages_for_sequences_with_page_keys call at the same
		# _pages_version so dual-pool preflight + allocate avoids a duplicate
		# full normalization pass.
		if isinstance(page_keys_by_sequence, tuple):
			self._last_normalized_shared_keys = (
				self._pages_version,
				id(page_keys_by_sequence),
				tuple(int(s) for s in sequence_ids),
				tuple(int(t) for t in num_tokens),
				page_keys_by_sequence,
				rows,
				new_keys,
			)
		return len(new_keys)

	def _normalize_shared_page_keys(
		self,
		sequence_ids: Sequence[int],
		num_tokens: Sequence[int],
		page_keys_by_sequence: Sequence[Sequence[int]],
	) -> Tuple[List[List[int]], set]:
		"""Validate keyed-allocation inputs once for the preview and the real one.

		Returns the per-sequence key rows and the set of keys this pool does
		not map yet (one new physical page each). The preview and the
		allocation MUST agree, so every rule lives here:

		- one key per required page, no duplicate key inside a row, new
		  sequences only;
		- shared keys form a LEADING run of each row. A key is shared when
		  this pool already maps it or when another row of the same call
		  carries it. Sharing comes from attaching a committed prefix chain,
		  which is page aligned and always starts at logical page 0, so an
		  interior shared page means the caller's page identity is wrong --
		  and the admission credit
		  (``count_mapped_leading_shared_pages``, ``plan_shared_runs``)
		  credits leading runs only, so an interior share would be charged as
		  if it were private.
		"""

		self._ensure_initialized()
		if self._kv_ownership is not None:
			# Host page keys identify GLOBAL pages; a context-parallel pool
			# holds only owned pages, and the admission credit
			# (count_mapped_leading_shared_pages) counts LEADING global runs
			# that this pool cannot see whole. Shared-page identity under
			# context parallel is a separate design; refuse rather than
			# mis-filter (FAIL FAST).
			raise ContextParallelError(
				"keyed (shared-page) GPU allocation is not defined under "
				"context-parallel KV"
			)
		if not (
			len(sequence_ids)
			== len(num_tokens)
			== len(page_keys_by_sequence)
		):
			raise ValueError(
				"shared GPU allocation inputs must have equal lengths"
			)
		if len(set(int(seq_id) for seq_id in sequence_ids)) != len(sequence_ids):
			raise ValueError("shared GPU allocation sequence ids must be unique")

		required_counts = self._geometry.required_pages(num_tokens).tolist()
		sequences = self._sequences
		mapped = self._shared_page_key_to_gpu_page
		rows: List[List[int]] = []
		seen_keys: set[int] = set()
		multi_row_keys: set[int] = set()
		for seq_id, required, raw_keys in zip(
			sequence_ids, required_counts, page_keys_by_sequence
		):
			if int(seq_id) in sequences:
				raise ValueError(
					"shared GPU allocation requires a new sequence: "
					f"{seq_id}"
				)
			if isinstance(raw_keys, tuple) and (
				not raw_keys or type(raw_keys[0]) is int
			):
				keys = list(raw_keys)
			else:
				keys = list(map(int, raw_keys))
			if len(keys) != int(required):
				raise ValueError(
					"Host page-key count does not match required GPU pages: "
					f"sequence={seq_id}, keys={len(keys)}, required={required}"
				)
			key_set = set(keys)
			if len(key_set) != len(keys):
				raise ValueError(
					f"sequence {seq_id} contains duplicate Host page keys"
				)
			rows.append(keys)
			if seen_keys:
				overlap = seen_keys & key_set
				if overlap:
					multi_row_keys.update(overlap)
			seen_keys.update(key_set)

		new_keys = seen_keys - mapped.keys()
		shared_keys = (seen_keys - new_keys) | multi_row_keys
		if shared_keys:
			for seq_id, keys in zip(sequence_ids, rows):
				if not keys:
					continue
				if keys[0] not in shared_keys:
					if not shared_keys.isdisjoint(keys):
						for index, key in enumerate(keys):
							if key in shared_keys:
								raise ValueError(
									"shared GPU page keys must form a leading run: "
									f"sequence={seq_id} shares page {index} after a "
									"private page"
								)
				else:
					first_private = 0
					n_keys = len(keys)
					while first_private < n_keys and keys[first_private] in shared_keys:
						first_private += 1
					if first_private < n_keys and not shared_keys.isdisjoint(
						keys[first_private:]
					):
						for index in range(first_private + 1, n_keys):
							if keys[index] in shared_keys:
								raise ValueError(
									"shared GPU page keys must form a leading run: "
									f"sequence={seq_id} shares page {index} after a "
									"private page"
								)
		return rows, new_keys

	def count_mapped_leading_shared_pages(
		self, page_keys: Sequence[int]
	) -> int:
		"""Leading ``page_keys`` that already map to a resident GPU page.

		Read-only. Admission uses it to charge a sequence only for what the
		pool does NOT already hold: a prefix another sequence already mapped
		costs nothing to join, because ``allocate_pages_for_sequences_with_page_keys``
		reuses that physical page instead of taking a new one.

		Counts a LEADING run, stopping at the first unmapped key, because a
		page table is read from the start: a mapped page behind an unmapped one
		still needs the pages before it to be loaded.
		"""

		self._ensure_initialized()
		if self._kv_ownership is not None:
			raise ContextParallelError(
				"shared-page admission credit is not defined under "
				"context-parallel KV (see _normalize_shared_page_keys)"
			)
		mapped = 0
		for key in page_keys:
			if int(key) not in self._shared_page_key_to_gpu_page:
				break
			mapped += 1
		return mapped

	def allocate_pages_for_sequences_with_page_keys(
		self,
		sequence_ids: Sequence[int],
		num_tokens: Sequence[int],
		page_keys_by_sequence: Sequence[Sequence[int]],
	) -> Dict[int, List[int]]:
		"""Allocate logical pages while sharing identical physical page keys.

		``page_keys_by_sequence`` contains stable Host physical page ids in
		logical order. Equal keys map to one GPU physical page and are released
		only after the last sequence reference disappears.
		"""

		cached = self._last_normalized_shared_keys
		self._last_normalized_shared_keys = None
		if (
			cached is not None
			and isinstance(page_keys_by_sequence, tuple)
			and cached[0] == self._pages_version
			and cached[1] == id(page_keys_by_sequence)
			and cached[4] is page_keys_by_sequence
			and cached[2] == tuple(int(s) for s in sequence_ids)
			and cached[3] == tuple(int(t) for t in num_tokens)
		):
			self._ensure_initialized()
			normalized_rows, new_keys = cached[5], cached[6]
		else:
			normalized_rows, new_keys = self._normalize_shared_page_keys(
				sequence_ids, num_tokens, page_keys_by_sequence
			)
		return self._allocate_pages_from_normalized_keys(
			sequence_ids, normalized_rows, new_keys
		)

	def _allocate_pages_from_normalized_keys(
		self,
		sequence_ids: Sequence[int],
		normalized_rows: List[List[int]],
		new_keys: set,
	) -> Dict[int, List[int]]:
		if len(new_keys) > self._free_pages.size:
			raise RuntimeError(
				"Insufficient free pages for shared GPU allocation: "
				f"need {len(new_keys)}, have {self._free_pages.size}"
			)

		# Verify prefix-tree sharing invariant BEFORE mutating key_to_gpu:
		# pre-existing resident shared pages (key not in new_keys) MUST form a
		# contiguous leading prefix of each sequence. A resident page appearing
		# after a newly allocated page would make leading-offset skipping
		# impossible and could race with active decode readers during async H2D.
		for seq_id, keys in zip(sequence_ids, normalized_rows):
			seen_new = False
			for index, key in enumerate(keys):
				if key in new_keys:
					seen_new = True
				elif seen_new:
					raise ValueError(
						"pre-existing resident shared GPU page appears after "
						f"a newly allocated page: sequence={seq_id}, page={index}"
					)

		key_to_gpu = self._shared_page_key_to_gpu_page
		gpu_to_key = self._gpu_page_to_shared_key
		refcounts = self._gpu_page_refcounts
		sequences = self._sequences
		new_page_by_key: Dict[int, int] = {}
		if new_keys:
			new_pages = self._free_pages.pop(len(new_keys)).tolist()
			for key, page in zip(sorted(new_keys), new_pages):
				page_id = int(page)
				new_page_by_key[key] = page_id
				key_to_gpu[key] = page_id
				gpu_to_key[page_id] = key

		allocations: Dict[int, List[int]] = {}
		has_new = bool(new_page_by_key)
		claimed_for_load: set[int] = set()
		for seq_id, keys in zip(sequence_ids, normalized_rows):
			skip = 0
			n_keys = len(keys)
			while skip < n_keys and (
				keys[skip] not in new_keys or keys[skip] in claimed_for_load
			):
				skip += 1
			if skip < n_keys:
				claimed_for_load.update(keys[skip:])

			pages = [key_to_gpu[key] for key in keys]
			for page_id in pages:
				prev = refcounts.get(page_id, 0)
				new_count = prev + 1
				refcounts[page_id] = new_count
				if prev == 0:
					self._tracked_refcount_len += 1
				elif new_count == 2:
					self._multi_ref_gpu_pages.add(page_id)
					self._multi_ref_version += 1
			page_tensor = torch.tensor(pages, dtype=torch.int32)
			sid = int(seq_id)
			sequences[sid] = _SequenceState(pages=page_tensor)
			self._load_skip_leading_pages[sid] = skip
			allocations[sid] = (
				[new_page_by_key[key] for key in keys if key in new_page_by_key]
				if has_new
				else []
			)

		if allocations:
			self._clear_active_page_pointer_tables()
		return allocations

	def get_load_skip_leading_pages(
		self, sequence_ids: Sequence[int]
	) -> torch.Tensor:
		"""Return per-sequence leading pages already resident or claimed for load.

		Returns a contiguous 1-D CPU ``int64`` tensor aligned with
		``sequence_ids`` (0 for sequences allocated without shared prefix reuse).
		"""
		self._ensure_initialized()
		skips = [
			int(self._load_skip_leading_pages.get(int(seq_id), 0))
			for seq_id in sequence_ids
		]
		return torch.tensor(skips, dtype=torch.int64, device="cpu")

	def clear_load_skip_leading_pages(
		self, sequence_ids: Sequence[int]
	) -> None:
		"""Drop recorded leading-page skip counts for ``sequence_ids``."""
		for seq_id in sequence_ids:
			self._load_skip_leading_pages.pop(int(seq_id), None)

	def grow_sequence_pages(
		self, sequence_id: int, num_pages: int
	) -> List[int]:
		"""Appends ``num_pages`` new pages to an already allocated sequence."""

		allocations = self.grow_pages_for_sequences([sequence_id], [num_pages])
		return allocations.get(sequence_id, [])

	def grow_pages_for_sequences(
		self, sequence_ids: Sequence[int], num_pages: Sequence[int]
	) -> Dict[int, List[int]]:
		"""Appends explicit page counts for the provided ``sequence_ids``."""

		self._ensure_initialized()
		if self._kv_ownership is not None:
			# A raw page count does not say whether it is global or local, so
			# this call cannot be converted at the boundary. Decode growth
			# under context parallel goes through extend_pages_for_sequence
			# (GLOBAL tokens), which converts exactly.
			raise ContextParallelError(
				"grow_pages_for_sequences takes raw page counts and is not "
				"defined under context-parallel KV; grow with "
				"extend_pages_for_sequence(sequence_id, new_total_tokens)"
			)
		if len(sequence_ids) != len(num_pages):
			raise ValueError(
				"grow_pages_for_sequences: sequence_ids and num_pages must be the same length"
			)
		if not sequence_ids:
			return {}

		missing = [
			seq_id for seq_id in sequence_ids if seq_id not in self._sequences
		]
		if missing:
			raise KeyError(
				"grow_pages_for_sequences: sequences not allocated: "
				+ ", ".join(str(seq_id) for seq_id in missing)
			)

		available = self._free_pages.size
		normalized_counts: List[int] = []
		for seq_id, count in zip(sequence_ids, num_pages):
			if count <= 0:
				raise ValueError(
					f"grow_pages_for_sequences: num_pages must be positive for seq {seq_id}, got {count}"
				)
			if count > available:
				raise RuntimeError(
					f"grow_pages_for_sequences: insufficient free pages for seq {seq_id}: need {count}, free {available}"
				)
			available -= count
			normalized_counts.append(int(count))

		allocations: Dict[int, List[int]] = {}
		for seq_id, count in zip(sequence_ids, normalized_counts):
			new_pages = self._free_pages.pop(count)
			self._retain_gpu_pages(new_pages)
			state = self._sequences[seq_id]
			state.append_pages(new_pages)
			allocations[seq_id] = new_pages.tolist()

		if allocations:
			self._clear_active_page_pointer_tables()
		return allocations

	def prepare_prefill_suffix_append(
		self,
		*,
		sequence_ids: Sequence[int],
		prefix_lens: Sequence[int] | torch.Tensor,
		suffix_lens: Sequence[int] | torch.Tensor,
		rebuild_page_table: bool = True,
	) -> GPUPagedKVSuffixAppendPlan:
		"""Prepare destinations for flattened multi-token suffix K/V."""

		self._ensure_initialized()
		if self._kv_ownership is not None:
			# Prefill suffix tokens are written at GLOBAL positions into every
			# page of the sequence; a context-parallel pool holds only owned
			# pages at local positions. The DCP decode pool is filled by the
			# host restore (C6), never by a prefill-direct device write.
			raise ContextParallelError(
				"prepare_prefill_suffix_append is not defined under "
				"context-parallel KV; decode KV is built by the host restore"
			)
		sequence_ids = [int(seq_id) for seq_id in sequence_ids]
		if not sequence_ids:
			raise ValueError(
				"prepare_prefill_suffix_append: sequence_ids must be non-empty"
			)
		prefix_values = self._normalize_cpu_int_vector(
			prefix_lens,
			expected_len=len(sequence_ids),
			name="prefix_lens",
		)
		suffix_values = self._normalize_cpu_int_vector(
			suffix_lens,
			expected_len=len(sequence_ids),
			name="suffix_lens",
		)
		full_lengths = [
			prefix + suffix
			for prefix, suffix in zip(prefix_values, suffix_values)
		]
		for seq_id, prefix, suffix, full_length in zip(
			sequence_ids,
			prefix_values,
			suffix_values,
			full_lengths,
		):
			if full_length <= 0:
				raise ValueError(
					"prepare_prefill_suffix_append: full sequence length must "
					f"be positive for seq {seq_id}, got prefix={prefix}, "
					f"suffix={suffix}"
				)
			state = self._sequences.get(seq_id)
			if state is None:
				if prefix > 0:
					raise KeyError(
						"prepare_prefill_suffix_append: prefix-reused sequence "
						f"{seq_id} is not allocated on GPU"
					)
				self.allocate_pages(seq_id, full_length)
				continue
			required_pages = int(self._geometry.required_pages(full_length))
			missing_pages = max(0, required_pages - int(state.pages.numel()))
			if missing_pages:
				self.grow_sequence_pages(seq_id, missing_pages)

		# The suffix write lands on every page from the prefix boundary on.
		# A page shared with another sequence may only be READ, so a write
		# destination that is not private is a corruption bug: name it here
		# instead of silently overwriting a sibling's committed prefix.
		page_tokens = int(self.config.page_size_tokens)
		for seq_id, prefix, full_length in zip(
			sequence_ids, prefix_values, full_lengths
		):
			self._assert_pages_are_private_for_writes(
				"prepare_prefill_suffix_append",
				seq_id,
				first_page=int(prefix) // page_tokens,
				last_page_exclusive=int(
					self._geometry.required_pages(full_length)
				),
			)

		if rebuild_page_table:
			page_table = self.rebuild_page_table(sequence_ids)
		else:
			page_table = self._gpu_page_table_manager.gpu_table
			if page_table is None:
				raise RuntimeError(
					"prepare_prefill_suffix_append: GPU page table is not initialized"
				)

		slot_values = []
		for seq_id in sequence_ids:
			slot = self._gpu_page_table_manager.seq_id_to_slot.get(seq_id)
			if slot is None:
				raise RuntimeError(
					"prepare_prefill_suffix_append: missing page-table slot "
					f"for sequence {seq_id}"
				)
			slot_values.append(int(slot))

		return GPUPagedKVSuffixAppendPlan(
			sequence_ids=sequence_ids,
			prefix_values=tuple(prefix_values),
			suffix_values=tuple(suffix_values),
			slot_values=tuple(slot_values),
			total_suffix_tokens=sum(suffix_values),
			prefix_lens=torch.tensor(
				prefix_values, dtype=torch.int32, device=self.device
			),
			suffix_lens=torch.tensor(
				suffix_values, dtype=torch.int32, device=self.device
			),
			cache_seqlens=torch.tensor(
				full_lengths, dtype=torch.int32, device=self.device
			),
			token_starts=torch.tensor(
				prefix_values, dtype=torch.int32, device=self.device
			),
			slot_indices=torch.tensor(
				slot_values, dtype=torch.int32, device=self.device
			),
			page_table=page_table,
		)

	def append_layer_prefill_suffix_tokens(
		self,
		*,
		k_tensor: torch.Tensor,
		v_tensor: Optional[torch.Tensor],
		append_plan: GPUPagedKVSuffixAppendPlan,
		layer_idx: int,
	) -> None:
		"""Write flattened multi-token suffix K/V into GPU paged KV."""

		op_name = "append_layer_prefill_suffix_tokens"
		self._ensure_initialized()
		layer_idx = self.resolve_physical_layer(layer_idx)
		k_tensor = self._prepare_flat_suffix_tensor(
			k_tensor,
			expected_heads=self.config.num_k_heads,
			expected_dim=self.config.k_head_dim,
			expected_tokens=append_plan.total_suffix_tokens,
			name="k_tensor",
			op_name=op_name,
		)
		if v_tensor is not None:
			if not self.config.has_v_cache:
				raise ValueError(
					f"{op_name}: V tensor provided but V cache disabled"
				)
			v_tensor = self._prepare_flat_suffix_tensor(
				v_tensor,
				expected_heads=int(self.config.num_v_heads),
				expected_dim=int(self.config.v_head_dim),
				expected_tokens=append_plan.total_suffix_tokens,
				name="v_tensor",
				op_name=op_name,
			)

		k_layer = self._k_cache[layer_idx]
		v_layer = self._v_cache[layer_idx] if self._v_cache is not None else None
		source_offset = 0
		for seq_id, prefix, suffix, slot in zip(
			append_plan.sequence_ids,
			append_plan.prefix_values,
			append_plan.suffix_values,
			append_plan.slot_values,
		):
			end_offset = source_offset + suffix
			if suffix:
				self._write_token_range_to_cache_by_page_table(
					cache_layer=k_layer,
					page_table=append_plan.page_table,
					slot_index=slot,
					sequence_id=seq_id,
					token_start=prefix,
					values=k_tensor[source_offset:end_offset],
					context=op_name,
				)
				if v_layer is not None and v_tensor is not None:
					self._write_token_range_to_cache_by_page_table(
						cache_layer=v_layer,
						page_table=append_plan.page_table,
						slot_index=slot,
						sequence_id=seq_id,
						token_start=prefix,
						values=v_tensor[source_offset:end_offset],
						context=op_name,
					)
			source_offset = end_offset

	@torch.inference_mode(False)
	def clear_page_table(self) -> None:
		"""Clear the GPU page table to empty state (0 sequences).
		
		This should be called when all sequences have been freed and the batch is empty.
		"""
		self._ensure_initialized()
		mgr = self._gpu_page_table_manager
		
		# Clear the GPU table to empty shape [0, max_pages]
		max_pages = mgr.max_pages_per_sequence if mgr.max_pages_per_sequence > 0 else 1
		mgr.gpu_table = torch.full(
			(0, max_pages), -1, dtype=torch.int32, device=mgr.device
		)
		mgr._last_cpu_table = None
		mgr._last_gpu_table_id = None
		mgr._last_pages_version = None
		# The graph table can have been lazily created under inference_mode.
		with torch.inference_mode():
			mgr._ensure_cuda_graph_table()
			mgr.clear_cuda_graph_rows()
		mgr._cuda_graph_table_valid = True
		mgr._cuda_graph_slot_count = 0
		
		# Clear the slot mappings
		mgr.seq_id_to_slot = {}
		mgr.slot_to_seq_id = []
		mgr._refresh_slot_view_tensors([])
		mgr._active_page_indices_cpu = torch.empty(0, dtype=torch.int64)
		mgr.rebuild_version += 1
		
		# Clear active page pointer tables
		self._clear_active_page_pointer_tables()
		self._scoring_page_table_dirty = False

	def reset_allocations(self) -> None:
		"""Free every sequence and restore the fresh-allocator state in place.

		Unlike ``destroy()``, the KV tensors and the CUDA-graph page-table
		storage keep their addresses, so graphs captured against them stay
		valid. The KV cache is zeroed to match a freshly initialized manager.
		"""
		self._ensure_initialized()
		self._sequences = {}
		self._free_pages = _TensorStack(self.config.num_pages)
		# Every physical page goes back to the free stack, so the shared-page
		# registry and the refcounts must go with it: a key left mapped here
		# would hand a later keyed allocation a page that is ALSO free for
		# somebody else, and a stale refcount would make the next release of
		# that page look like an underflow. `_release_fixed_address_pool` and
		# `_reset_runtime_state` already clear all three; this flush path did
		# not, which is the one place the keyed registry could outlive its
		# pages.
		self._gpu_page_refcounts = {}
		self._tracked_refcounts_dict = self._gpu_page_refcounts
		self._multi_ref_gpu_pages = set()
		self._multi_ref_version = 0
		self._exclusive_count_cache = {}
		self._tracked_refcount_len = 0
		self._shared_page_key_to_gpu_page = {}
		self._gpu_page_to_shared_key = {}
		self._load_skip_leading_pages = {}
		# The rebuilt stack holds EVERY page again, so the context-parallel
		# pad page must come back out of circulation (same id: fresh stack).
		self._reserve_zero_length_pad_page()
		self.clear_page_table()
		self._k_cache.zero_()
		if self._v_cache is not None:
			self._v_cache.zero_()

	def rebuild_page_table(self, sequence_ids: Sequence[int]) -> torch.Tensor:
		"""Rebuilds the GPU page table following ``sequence_ids`` order.

		Args:
			sequence_ids: Logical sequence ordering to materialize on device.

		Returns:
			torch.Tensor: GPU-resident page table view aligned with ``sequence_ids``.
		"""
		import logging

		self._ensure_initialized()
		self._cached_decode_write_plan = None
		ordered_ids = list(sequence_ids)
		if not ordered_ids:
			raise ValueError(
				"rebuild_page_table: sequence_ids must be non-empty"
			)

		# Do not silently filter active sequences. The decode batch, page-table
		# rows, cache_seqlens, and GLM-5 DSA slot indices must have identical
		# order and length; filtering here would shift page-table rows under
		# still-active batch entries and silently corrupt survivor sequences.
		missing = [
			seq_id for seq_id in ordered_ids if seq_id not in self._sequences
		]
		if missing:
			raise KeyError(
				"rebuild_page_table: unallocated active sequence ids: "
				+ ", ".join(str(seq_id) for seq_id in missing[:20])
			)

		# DEBUG: Log before rebuild
		old_shape = self._gpu_page_table_manager.gpu_table.shape if self._gpu_page_table_manager.gpu_table is not None else None
		
		table = self._gpu_page_table_manager.rebuild(
			ordered_ids, self._sequences, pages_version=self._pages_version
		)
		
		# DEBUG: Log after rebuild
		new_shape = self._gpu_page_table_manager.gpu_table.shape if self._gpu_page_table_manager.gpu_table is not None else None
		logging.debug(
			f"rebuild_page_table: requested {len(ordered_ids)} seqs, "
			f"old_shape={old_shape}, new_shape={new_shape}, "
			f"returned_shape={table.shape}"
		)
		
		# Lazy pointer-table materialization: mark active tables valid and
		# invalidate any stale cached gather instead of running an eager
		# [num_layers, total_pages] CPU index_select on every boundary rebuild.
		if not (
			self._gpu_page_table_manager._last_rebuild_unchanged
			and self._active_page_ptr_tables_valid
		):
			self._active_page_indices = None
			self._k_active_page_ptr_table = None
			self._v_active_page_ptr_table = None
		self._active_page_ptr_tables_valid = True
		self._scoring_page_table_dirty = False
		return table

	def _rebuild_page_table_from_mirrored(
		self,
		source: "GPUPagedKVCacheManager",
		sequence_ids: Sequence[int],
	) -> torch.Tensor:
		"""Rebuild page table by mirroring ``source`` when physical page ids match."""
		self._ensure_initialized()
		ordered_ids = list(sequence_ids)
		if not ordered_ids:
			raise ValueError(
				"rebuild_page_table: sequence_ids must be non-empty"
			)
		missing = [
			seq_id for seq_id in ordered_ids if seq_id not in self._sequences
		]
		if missing:
			raise KeyError(
				"rebuild_page_table: unallocated active sequence ids: "
				+ ", ".join(str(seq_id) for seq_id in missing[:20])
			)
		table = self._gpu_page_table_manager.rebuild_from_mirrored(
			source._gpu_page_table_manager,
			ordered_ids,
			self._sequences,
			pages_version=self._pages_version,
		)
		if not (
			self._gpu_page_table_manager._last_rebuild_unchanged
			and self._active_page_ptr_tables_valid
		):
			self._active_page_indices = None
			self._k_active_page_ptr_table = None
			self._v_active_page_ptr_table = None
		self._active_page_ptr_tables_valid = True
		self._scoring_page_table_dirty = False
		return table

	def free_pages_for_sequences(self, sequence_ids: Sequence[int]) -> None:
		"""Batch version of :meth:`free_sequence` for releasing multiple IDs."""

		self._cached_decode_write_plan = None
		self._ensure_initialized()
		if not sequence_ids:
			return

		missing = [
			seq_id for seq_id in sequence_ids if seq_id not in self._sequences
		]
		if missing:
			raise KeyError(
				"free_pages_for_sequences: unknown sequence ids: "
				+ ", ".join(str(seq_id) for seq_id in missing)
			)

		for seq_id in sequence_ids:
			state = self._sequences.pop(seq_id)
			self._exclusive_count_cache.pop(seq_id, None)
			self._load_skip_leading_pages.pop(int(seq_id), None)
			self._release_gpu_pages(state.pages)

		if sequence_ids:
			self._clear_active_page_pointer_tables()

	def _check_private_tail(self, sequence_id: int, count: int) -> None:
		self._ensure_initialized()
		state = self._get_sequence_state(sequence_id)
		if type(count) is not int or not 0 < count < state.pages.numel():
			raise ValueError(f"Invalid GPU tail size {count} for sequence {sequence_id}")
		for page in state.pages[-count:].tolist():
			if self._gpu_page_refcounts.get(page) != 1 or page in self._gpu_page_to_shared_key:
				raise RuntimeError(f"GPU page {page} is not a private lookahead page")

	def trim_sequence_pages(self, sequence_id: int, count: int) -> None:
		"""Return unused private tail pages after fencing all decode readers."""
		self._check_private_tail(sequence_id, count)
		state = self._sequences[sequence_id]
		self._release_gpu_pages(state.pages[-count:])
		state.pages = state.pages[:-count]
		self._clear_active_page_pointer_tables()

	def _release_sequence_prefix_pages(
		self, sequence_id: int, num_pages: int
	) -> List[int]:
		"""Release the oldest pages of one active sequence.

		This is used by page-level sliding-window caches. The remaining pages
		keep their order, so the sequence's page table becomes window-local
		after the caller rebuilds it.
		"""

		self._ensure_initialized()
		sequence_id = int(sequence_id)
		num_pages = int(num_pages)
		if num_pages < 0:
			raise ValueError(
				f"_release_sequence_prefix_pages: num_pages must be >= 0, got {num_pages}"
			)
		if num_pages == 0:
			return []
		state = self._sequences.get(sequence_id)
		if state is None:
			raise KeyError(
				f"_release_sequence_prefix_pages: unknown sequence id {sequence_id}"
			)
		current_pages = int(state.pages.numel())
		if num_pages > current_pages:
			raise ValueError(
				"_release_sequence_prefix_pages: cannot release "
				f"{num_pages} pages from sequence {sequence_id} with only "
				f"{current_pages} pages"
			)

		released = state.pages[:num_pages].clone()
		state.pages = state.pages[num_pages:].clone()
		self._release_gpu_pages(released)
		self._clear_active_page_pointer_tables()
		return released.tolist()

	def get_context_kv_page_ptrs(
		self, sequence_id: int, layer_idx: int, context_length: int
	) -> Tuple[List[int], Optional[List[int]]]:
		"""Returns contiguous GPU page pointers for context loading."""

		self._ensure_initialized()
		layer_idx = self.resolve_physical_layer(layer_idx)
		state = self._get_sequence_state(sequence_id)
		required_pages = self._geometry.required_pages(context_length)
		if required_pages > state.pages.numel():
			raise ValueError(
				f"Sequence {sequence_id} requires {required_pages} pages, only {state.pages.numel()} allocated"
			)
		page_indices = state.pages[:required_pages].tolist()
		k_ptrs = [
			self._k_cache[layer_idx, idx].data_ptr() for idx in page_indices
		]
		v_ptrs = None
		if self._v_cache is not None:
			v_ptrs = [
				self._v_cache[layer_idx, idx].data_ptr() for idx in page_indices
			]
		return k_ptrs, v_ptrs

	def get_sequence_layer_page_pointers(
		self, sequence_id: int, layer_idx: int
	) -> Tuple[List[int], Optional[List[int]]]:
		"""Returns page pointers for copy operations between host and device."""

		self._ensure_initialized()
		layer_idx = self.resolve_physical_layer(layer_idx)
		state = self._get_sequence_state(sequence_id)
		page_indices = state.pages.tolist()
		k_ptrs = [
			self._k_cache[layer_idx, idx].data_ptr() for idx in page_indices
		]
		if self._v_cache is None:
			return k_ptrs, None
		v_ptrs = [
			self._v_cache[layer_idx, idx].data_ptr() for idx in page_indices
		]
		return k_ptrs, v_ptrs

	def decode_write_targets(
		self,
		positions: torch.Tensor,
		slot_indices: torch.Tensor,
	) -> Tuple[torch.Tensor, torch.Tensor]:
		"""Write targets for one decode step's new tokens.

		``positions`` [B]: each row's new-token GLOBAL position (device
		tensor; decode passes ``cache_seqlens - 1`` as ``sequence_lengths``).
		``slot_indices`` [B]: the rows' page-table slots (``-1`` already means
		"skip this row" to the write kernels — CUDA-graph bucket padding).

		Returns ``(token_indices, slot_indices)`` for the paged write kernels.
		Replicated KV: the inputs, unchanged. Context parallel: a row whose
		new token THIS RANK owns gets its LOCAL position and keeps its slot;
		every other row's slot becomes ``-1``, which the kernels skip
		(``_paged_cache_update_with_page_table_kernel`` and the fused indexer
		K writer both return on ``slot < 0``). Pure device-tensor arithmetic:
		no host synchronization, so a captured decode graph can bake it (K8).
		"""
		if self._kv_ownership is None:
			return positions, slot_indices
		own = self._kv_ownership
		rank = self._kv_ownership_rank
		token_indices = _kv_shard_local_positions(own, positions).to(positions.dtype)
		owner = _kv_shard_owner_of(own, positions)
		slots = torch.where(
			owner.to(slot_indices.device) == rank,
			slot_indices,
			torch.full_like(slot_indices, -1),
		)
		return token_indices, slots

	def update_layer_decode_new_token(
		self,
		k_tensor: torch.Tensor,
		v_tensor: Optional[torch.Tensor],
		sequence_lengths: torch.Tensor,
		layer_idx: int,
		batch_slice: Optional[tuple] = None,  # (start_idx, end_idx) for micro-batching
		slot_indices: Optional[torch.Tensor] = None,
	) -> None:
		"""Writes single-position KV tokens for ``layer_idx`` using the cached
		GPU page table order.

		The provided ``k_tensor`` (and optional ``v_tensor``) must align with
		the sequence ordering used when ``allocate_pages_for_sequences`` last
		triggered a rebuild of the GPU page table.
		
		Args:
			batch_slice: Optional tuple (start_idx, end_idx) indicating which slice 
				of the full batch this call represents. When provided, the page table 
				and slot_indices will be sliced accordingly.
			slot_indices: Optional explicit page-table slot indices aligned with
				``k_tensor`` / ``sequence_lengths`` batch order.
		"""
		layer_idx = self.resolve_physical_layer(layer_idx)
		# self._validate_token_inputs(k_tensor, v_tensor)
		batch_size, seq_len, _, _ = k_tensor.shape
		if seq_len != 1:
			raise ValueError(
				"update_layer_decode_new_token: k_tensor must have sequence dimension 1, "
				f"got {seq_len}"
			)

		page_table = self._gpu_page_table_manager.gpu_table
		if page_table is None:
			raise RuntimeError(
				f"update_layer_decode_new_token: GPU page table is not initialized; "
				"call allocate_pages_for_sequences before updating tokens"
			)

		# all the tensors are continuous
		# slot_indices = self._gpu_page_table_manager.get_slot_index_tensor()
		if slot_indices is None:
			slot_indices = self._gpu_page_table_manager._slot_index_tensor
		else:
			slot_indices = slot_indices.to(device=page_table.device, dtype=torch.int32)
		token_indices = sequence_lengths

		# Apply batch slice if provided (for micro-batching)
		# NOTE: We keep the FULL page_table but slice slot_indices.
		# slot_indices[i] tells the kernel which row of page_table to use for token i.
		# For micro-batch [start_idx:end_idx], token i corresponds to global slot (start_idx + i),
		# so slot_indices should be [start_idx, start_idx+1, ..., end_idx-1].
		if batch_slice is not None:
			start_idx, end_idx = batch_slice
			# slot_indices[start_idx:end_idx] gives us [start_idx, start_idx+1, ..., end_idx-1]
			# which correctly maps micro-batch tokens to full page table rows
			if slot_indices.shape[0] != batch_size:
				slot_indices = slot_indices[start_idx:end_idx]
			if token_indices.shape[0] != batch_size:
				token_indices = token_indices[start_idx:end_idx]
		page_table_view = page_table  # Always use full page table
		if slot_indices.shape[0] != batch_size:
			raise ValueError(
				"update_layer_decode_new_token: slot_indices must align with k_tensor batch, "
				f"got slot_indices.shape[0]={slot_indices.shape[0]}, batch_size={batch_size}"
			)
		if token_indices.shape[0] != batch_size:
			raise ValueError(
				"update_layer_decode_new_token: sequence_lengths must align with k_tensor batch, "
				f"got sequence_lengths.shape[0]={token_indices.shape[0]}, batch_size={batch_size}"
			)
		# The one global->local boundary for decode writes: owner rows get
		# their local position, non-owner rows a -1 slot the kernel skips.
		# Identity under replicated KV.
		token_indices, slot_indices = self.decode_write_targets(
			token_indices, slot_indices
		)
		k_tokens = k_tensor.view(batch_size, -1)

		if v_tensor is not None and self._v_cache is not None:
			v_tokens: Optional[torch.Tensor] = v_tensor.view(batch_size, -1)
		else:
			v_tokens = None

		k_cache_layer = self._k_cache[layer_idx]
		v_cache_layer = None
		if self._v_cache is not None:
			v_cache_layer = self._v_cache[layer_idx]

		# DEBUG: Verify GPU KV write parameters before kernel
		debug_kv_write = layer_idx == 0 and os.environ.get("BATCHGEN_DEBUG_KV_WRITE", "0") == "1"
		if debug_kv_write:
			print(f"\n[GPU KV WRITE L0] === Before Triton Kernel ===")
			print(f"[GPU KV WRITE L0] batch_size={batch_size}, k_tokens.shape={k_tokens.shape}")
			print(f"[GPU KV WRITE L0] slot_indices[:5]={slot_indices[:min(5,len(slot_indices))].tolist()}")
			print(f"[GPU KV WRITE L0] token_indices[:5]={token_indices[:min(5,len(token_indices))].tolist()}")
			print(f"[GPU KV WRITE L0] page_table.shape={page_table_view.shape}")
			print(f"[GPU KV WRITE L0] page_size_tokens={self.config.page_size_tokens}")
			print(f"[GPU KV WRITE L0] k_tokens[0,:8]={k_tokens[0,:8].tolist()}")
			if v_tokens is not None:
				print(f"[GPU KV WRITE L0] v_tokens[0,:8]={v_tokens[0,:8].tolist()}")
			else:
				print(f"[GPU KV WRITE L0] v_tokens=None (BUG: V should be written for GQA!)")

		self._write_decode_tokens(
			layer_idx, k_tokens, v_tokens, page_table_view,
			slot_indices, token_indices,
		)

		# DEBUG: Verify write happened by reading back from cache
		if debug_kv_write:
			torch.cuda.synchronize()
			seq0_slot = int(slot_indices[0].item())
			seq0_pos = int(token_indices[0].item())
			page_idx = seq0_pos // self.config.page_size_tokens
			offset = seq0_pos % self.config.page_size_tokens
			gpu_page = int(page_table_view[seq0_slot, page_idx].item())

			# k_tokens shape: [batch, num_heads * head_dim] = [batch, 8*64] = [batch, 512]
			# k_tokens[0] layout: [head0_dim0..63, head1_dim0..63, ..., head7_dim0..63]
			# k_cache_layer shape: [num_pages, page_size, num_heads, head_dim]
			# To compare head 0, we need:
			#   k_tokens[0, 0:64] = head 0, all dims
			#   k_cache_layer[gpu_page, offset, 0, :] = head 0, all dims
			head_dim = self.config.k_head_dim  # 64
			k_written_head0 = k_tokens[0, 0:head_dim].tolist()  # head 0, all 64 dims
			k_read_head0 = k_cache_layer[gpu_page, offset, 0, :].tolist()  # head 0, all 64 dims

			print(f"[GPU KV WRITE L0] === After Triton Kernel ===")
			print(f"[GPU KV WRITE L0] seq0: slot={seq0_slot}, pos={seq0_pos}, page_idx={page_idx}, offset={offset}, gpu_page={gpu_page}")
			print(f"[GPU KV WRITE L0] k_tokens[0, 0:8] (head0 dims 0-7) = {k_written_head0[:8]}")
			print(f"[GPU KV WRITE L0] k_cache[{gpu_page}][{offset}][0,:8] (head0 dims 0-7) = {k_read_head0[:8]}")

			# Check if ALL dims of head 0 match
			k_match = all(abs(w - r) < 1e-3 for w, r in zip(k_written_head0, k_read_head0))
			print(f"[GPU KV WRITE L0] K head0 write {'SUCCEEDED' if k_match else 'FAILED'}")
			if not k_match:
				# Find first mismatch
				for i, (w, r) in enumerate(zip(k_written_head0, k_read_head0)):
					if abs(w - r) >= 1e-3:
						print(f"[GPU KV WRITE L0] K head0 MISMATCH at dim {i}: written={w}, read={r}")
						break

			if v_cache_layer is not None and v_tokens is not None:
				v_written_head0 = v_tokens[0, 0:head_dim].tolist()
				v_read_head0 = v_cache_layer[gpu_page, offset, 0, :].tolist()
				print(f"[GPU KV WRITE L0] v_tokens[0, 0:8] (head0 dims 0-7) = {v_written_head0[:8]}")
				print(f"[GPU KV WRITE L0] v_cache[{gpu_page}][{offset}][0,:8] (head0 dims 0-7) = {v_read_head0[:8]}")
				v_match = all(abs(w - r) < 1e-3 for w, r in zip(v_written_head0, v_read_head0))
				print(f"[GPU KV WRITE L0] V head0 write {'SUCCEEDED' if v_match else 'FAILED'}")
				if not v_match:
					for i, (w, r) in enumerate(zip(v_written_head0, v_read_head0)):
						if abs(w - r) >= 1e-3:
							print(f"[GPU KV WRITE L0] V head0 MISMATCH at dim {i}: written={w}, read={r}")
							break

	def prepare_decode_token_write_plan(
		self, slot_indices: torch.Tensor,
		token_start_positions: Optional[torch.Tensor] = None,
		*, batch: int, width: int,
		token_indices: Optional[torch.Tensor] = None,
		valid_token_widths: Optional[torch.Tensor] = None,
		num_valid_tokens: Optional[torch.Tensor] = None,
	) -> DecodeTokenWritePlan:
		"""Validate and expand one step's addressing independently of layer data."""
		page_table = self._gpu_page_table_manager.gpu_table
		if page_table is None:
			raise RuntimeError("update_layer_decode_tokens: GPU page table is not initialized")
		if type(batch) is not int or batch < 0 or type(width) is not int or width < 1:
			raise ValueError("decode write plan requires B >= 0 and S >= 1")
		if page_table.ndim != 2 or page_table.dtype not in (torch.int32, torch.int64):
			raise ValueError("page_table must be a two-dimensional int32/int64 tensor")
		device = page_table.device
		if (token_start_positions is None) == (token_indices is None):
			raise ValueError("supply exactly one of token_start_positions and token_indices")
		if valid_token_widths is not None and num_valid_tokens is not None:
			raise ValueError("valid_token_widths and num_valid_tokens are mutually exclusive")

		def validate_index(tensor, shape, name):
			if not isinstance(tensor, torch.Tensor) or tuple(tensor.shape) != shape:
				raise ValueError(f"{name} must have shape {shape}")
			if tensor.dtype not in (torch.int32, torch.int64) or tensor.device != device:
				raise ValueError(f"{name} must be int32/int64 on the page table device")

		validate_index(slot_indices, (batch,), "slot_indices")
		offsets = torch.arange(width, device=device)
		if token_indices is None:
			validate_index(token_start_positions, (batch,), "token_start_positions")
			flat_indices = (token_start_positions.to(torch.int64)[:, None] + offsets).reshape(-1)
		else:
			validate_index(token_indices, (batch * width,), "token_indices")
			flat_indices = token_indices.contiguous()
		flat_slots = slot_indices.repeat_interleave(width)
		active = flat_slots >= 0
		if valid_token_widths is not None:
			validate_index(valid_token_widths, (batch,), "valid_token_widths")
			torch._assert_async(
				((valid_token_widths >= 0) & (valid_token_widths <= width)).all(),
				"valid_token_widths must be in [0, S]",
			)
			active = active & (offsets[None, :] < valid_token_widths[:, None]).reshape(-1)
		if num_valid_tokens is not None:
			if not isinstance(num_valid_tokens, torch.Tensor) or num_valid_tokens.numel() != 1:
				raise ValueError("num_valid_tokens must contain one element")
			validate_index(num_valid_tokens, tuple(num_valid_tokens.shape), "num_valid_tokens")
			torch._assert_async(
				((num_valid_tokens >= 0) & (num_valid_tokens <= batch * width)).all(),
				"num_valid_tokens must be in [0, B*S]",
			)
			active = active & (torch.arange(batch * width, device=device) < num_valid_tokens.reshape(()))
		torch._assert_async(
			((~active) | ((flat_slots < page_table.shape[0]) & (flat_indices >= 0)
				& (flat_indices < page_table.shape[1] * self.config.page_size_tokens))).all(),
			"active decode slot or token index is outside the page table",
		)
		flat_slots = flat_slots.masked_fill(~active, -1)
		inputs = (page_table, slot_indices, token_start_positions, token_indices,
			valid_token_widths, num_valid_tokens)
		return DecodeTokenWritePlan(
			offsets, flat_indices, flat_slots, active, inputs,
			tuple(_decode_index_version(t) for t in inputs),
			(batch, width, self.config.page_size_tokens),
		)

	def update_layer_decode_tokens(
		self,
		k_tensor: torch.Tensor,
		v_tensor: Optional[torch.Tensor],
		layer_idx: int,
		slot_indices: torch.Tensor,
		token_start_positions: Optional[torch.Tensor] = None,
		*,
		token_indices: Optional[torch.Tensor] = None,
		valid_token_widths: Optional[torch.Tensor] = None,
		num_valid_tokens: Optional[torch.Tensor] = None,
		scale_tensor: Optional[torch.Tensor] = None,
		prepared_write_plan: Optional[DecodeTokenWritePlan] = None,
	) -> None:
		"""Write [B, S, H, D] verify tokens without host readback.

		Starts are absolute, zero-based positions. Supply exactly one of starts
		[B] and expanded indices [B*S]. Widths [B] select each row's prefix;
		num_valid_tokens is an alternative device scalar counting a flat prefix.
		Negative slots are padding. The caller reserves all active pages first.
		Value validation uses device assertions, so CUDA failures are asynchronous.
		Page-split e4m3 keys (or their uint8 carrier) require separate FP32
		scales [B, S] (or [B, S, 1]).
		"""
		if type(layer_idx) is not int or layer_idx < 0:
			raise ValueError("layer_idx must be a non-negative integer")
		layer_idx = self.resolve_physical_layer(layer_idx)
		page_table = self._gpu_page_table_manager.gpu_table
		if page_table is None:
			raise RuntimeError("update_layer_decode_tokens: GPU page table is not initialized")
		if k_tensor.ndim != 4 or k_tensor.shape[1] < 1:
			raise ValueError("k_tensor must have shape [B, S, H, D] with S >= 1")
		batch, width, heads, dim = k_tensor.shape
		device = page_table.device
		if k_tensor.device != device or not k_tensor.is_contiguous():
			raise ValueError("k_tensor must be contiguous on the page table device")
		if heads != self.config.num_k_heads:
			raise ValueError("k_tensor head count does not match configuration")
		if self._k_cache.element_size() == 1 and scale_tensor is None:
			raise ValueError("page-split FP8 decode writes require scale_tensor")
		inputs = (page_table, slot_indices, token_start_positions, token_indices,
			valid_token_widths, num_valid_tokens)
		geometry = (batch, width, self.config.page_size_tokens)
		plan = prepared_write_plan
		if plan is not None:
			if not isinstance(plan, DecodeTokenWritePlan) or not plan.matches(inputs, geometry):
				raise ValueError("prepared_write_plan does not match the current decode metadata")
		else:
			# A captured graph must include the addressing producers on replay.
			capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
			cached = self._cached_decode_write_plan
			if not capturing and cached is not None and cached.matches(inputs, geometry):
				plan = cached
			else:
				self._cached_decode_write_plan = None
				plan = self.prepare_decode_token_write_plan(
					slot_indices, token_start_positions, batch=batch, width=width,
					token_indices=token_indices, valid_token_widths=valid_token_widths,
					num_valid_tokens=num_valid_tokens,
				)
				if not capturing and plan.cacheable:
					self._cached_decode_write_plan = plan
				elif not capturing and not self._unversioned_decode_plan_warned:
					logging.warning("Decode write metadata has inference tensors without version counters; "
						"automatic plan reuse is disabled; supply an explicit step-scoped plan to reuse metadata")
					self._unversioned_decode_plan_warned = True
		flat_slots, flat_indices = plan.flat_slots, plan.flat_indices
		k_tokens = k_tensor.view(batch * width, heads * dim)
		v_tokens = None
		if v_tensor is not None:
			expected = (batch, width, self.config.num_v_heads, self.config.v_head_dim)
			if self._v_cache is None or tuple(v_tensor.shape) != expected:
				raise ValueError("v_tensor shape does not match configuration")
			if v_tensor.device != device or not v_tensor.is_contiguous():
				raise ValueError("v_tensor must be contiguous on the page table device")
			v_tokens = v_tensor.view(batch * width, -1)
		elif self._v_cache is not None:
			raise ValueError("v_tensor is required when the V cache is enabled")
		if scale_tensor is not None:
			if tuple(scale_tensor.shape) not in ((batch, width), (batch, width, 1)):
				raise ValueError("scale_tensor must have shape [B, S] or [B, S, 1]")
			if scale_tensor.dtype != torch.float32 or scale_tensor.device != device or not scale_tensor.is_contiguous():
				raise ValueError("scale_tensor must be contiguous FP32 on the page table device")
		self._write_decode_tokens(
			layer_idx, k_tokens, v_tokens, page_table, flat_slots, flat_indices,
			scale_tensor=scale_tensor,
		)

	def _write_decode_tokens(
		self, layer_idx, k_tokens, v_tokens, page_table, slot_indices,
		token_indices, *, scale_tensor=None,
	) -> None:
		"""Shared single/multi-token dispatch; reinterpret page-split bytes only."""
		k_cache = self._k_cache[layer_idx]
		v_cache = None if self._v_cache is None else self._v_cache[layer_idx]
		if scale_tensor is not None:
			if (v_cache is not None or v_tokens is not None or k_cache.shape[2] != 1
				or k_cache.element_size() != 1 or not k_cache.is_contiguous()
				or k_tokens.dtype not in (torch.float8_e4m3fn, torch.uint8)
				or k_tokens.shape[1] + 4 != k_cache.shape[3]):
				raise ValueError("page-split KV requires FP8 e4m3 keys, one head, and four scale bytes per token")
			pages, page_size, _, carrier_dim = k_cache.shape
			data_dim = carrier_dim - 4
			page_bytes = page_size * carrier_dim
			base = k_cache.view(torch.uint8)
			# Strides preserve the page pitch while exposing its two regions.
			k_cache = base.as_strided((pages, page_size, data_dim), (page_bytes, data_dim, 1))
			v_cache = base.as_strided(
				(pages, page_size, 4), (page_bytes, 4, 1),
				storage_offset=base.storage_offset() + page_size * data_dim,
			)
			k_tokens = k_tokens.view(torch.uint8)
			v_tokens = scale_tensor.view(torch.uint8).view(k_tokens.shape[0], 4)
		elif k_cache.element_size() == 1:
			raise ValueError(
				"page-split FP8 decode writes require scale_tensor; "
				"use update_layer_decode_tokens for S=1 as well"
			)
		elif k_tokens.shape[1] != self.config.num_k_heads * self.config.k_head_dim:
			raise ValueError("k_tensor head dimension does not match configuration; page-split KV requires scale_tensor")
		if k_tokens.dtype != k_cache.dtype or (v_tokens is not None and v_tokens.dtype != v_cache.dtype):
			raise ValueError("decode KV source dtype must equal cache dtype")
		run_paged_kv_token_update_fused(
			k_cache=k_cache, k_tokens=k_tokens, page_table=page_table,
			slot_indices=slot_indices, token_indices=token_indices,
			page_size_tokens=self.config.page_size_tokens,
			v_cache=v_cache, v_tokens=v_tokens,
		)

	def get_layer_kv_cache(
		self, layer_idx: int
	) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""Return one layer's K/V cache tensors, without the active page table.

		The cache tensors exist from ``initialize`` on, at fixed addresses,
		whether or not this rank holds any sequence. A CUDA graph that brings
		its own static page table (the GPT-OSS whole-model decode graph) needs
		only these, and must capture on a rank that has never built an active
		page table.
		"""
		self._ensure_initialized()
		layer_idx = self.resolve_physical_layer(layer_idx)
		return (
			self._k_cache[layer_idx],
			None if self._v_cache is None else self._v_cache[layer_idx],
		)

	def get_layer_kv_with_page_table(
		self, layer_idx: int
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
		"""Returns layer tensors alongside a placeholder for the page table."""
		self._ensure_initialized()
		gpu_table = self._gpu_page_table_manager.gpu_table
		if gpu_table is not None:
			k_cache, v_cache = self.get_layer_kv_cache(layer_idx)
			return (k_cache, v_cache, gpu_table)
		else:
			raise RuntimeError(
				"get_layer_kv_with_page_table: GPU page table is not initialized; "
				"call allocate_pages_for_sequences and build_page_table before using this method"
			)

	def get_layer_kv_with_scoring_page_table(
		self, layer_idx: int
	) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
		"""Return deployment-capacity rows in the current active slot order.

		DSA allocates logits for the deployment context length even for short
		prefixes. Its block table must therefore expose that full capacity.
		The fixed backing is shared with graphs and refreshed by every rebuild;
		cache_seqlens, not the table width, bounds the visible token prefix.
		"""
		self._ensure_initialized()
		mgr = self._gpu_page_table_manager
		if self._scoring_page_table_dirty:
			raise RuntimeError("rebuild or clear the scoring page table after allocation changes")
		table = mgr.get_cuda_graph_table()
		k_cache, v_cache = self.get_layer_kv_cache(layer_idx)
		return k_cache, v_cache, table[:len(mgr.slot_to_seq_id)]

	def get_page_table_version(self) -> int:
		"""Return a monotonic version for the active page-table contents."""
		self._ensure_initialized()
		return self._gpu_page_table_manager.rebuild_version

	def get_cuda_graph_page_table(self) -> torch.Tensor:
		"""Return the fixed-capacity page table for CUDA graph consumers."""
		self._ensure_initialized()
		return self._gpu_page_table_manager.get_cuda_graph_table()

	def get_cuda_graph_page_table_storage(self) -> torch.Tensor:
		"""Return fixed CUDA-graph page-table storage without validating contents.

		Graph capture needs a stable tensor pointer before every future decode row
		is necessarily allocated in the active GPU manager. Replay paths must use
		``get_cuda_graph_page_table``/``get_cuda_graph_page_table_state`` so they
		still require valid active contents.
		"""
		self._ensure_initialized()
		return self._gpu_page_table_manager._ensure_cuda_graph_table()

	def ensure_cuda_graph_page_table(self, sequence_ids: Sequence[int]) -> torch.Tensor:
		"""Refresh and return graph-stable page-table storage for a capture."""
		self._ensure_initialized()
		self._cached_decode_write_plan = None
		ordered_ids = list(sequence_ids)
		mgr = self._gpu_page_table_manager
		if mgr._cuda_graph_table_valid and mgr.slot_to_seq_id == ordered_ids:
			return mgr.get_cuda_graph_table()
		if ordered_ids:
			self.rebuild_page_table(ordered_ids)
		else:
			self.clear_page_table()
		return self.get_cuda_graph_page_table()

	def get_cuda_graph_page_table_state(self) -> CUDAGraphPageTableState:
		"""Return graph-stable page table plus active-slot metadata."""
		self._ensure_initialized()
		return self._gpu_page_table_manager.get_cuda_graph_state()

	@property
	def page_table_gpu_table(self) -> Optional[torch.Tensor]:
		"""Return the active page-table GPU tensor, or None when absent."""
		if self._gpu_page_table_manager is None:
			return None
		return self._gpu_page_table_manager.gpu_table

	@property
	def page_table_slot_index_tensor(self) -> Optional[torch.Tensor]:
		"""Return the active page-table slot-index tensor, or None when absent."""
		if self._gpu_page_table_manager is None:
			return None
		return self._gpu_page_table_manager.slot_index_tensor

	@property
	def page_table_slot_order(self) -> Optional[List[int]]:
		"""Return the active page table's slot-to-sequence order, or None if uninitialized."""
		if self._gpu_page_table_manager is None:
			return None
		slot_order = self._gpu_page_table_manager.slot_to_seq_id
		return list(slot_order) if slot_order else []

	@property
	def free_page_count(self) -> int:
		"""Return the current number of unallocated GPU KV pages."""
		return int(self._free_pages.size)

	def free_page_count_fast(self) -> int:
		"""Read the CPU free-stack size without tensor comparisons or device waits."""
		return self.free_page_count

	def count_exclusive_gpu_pages(self, seq_id: int) -> int:
		"""Physical pages freed by evicting this row, excluding shared prefixes.

		Sequence page ids and reference counts are CPU allocator metadata.
		A keyed page with one remaining reference is exclusive too. Unknown
		sequences or broken reference counts are allocator errors, not zero credit.
		"""
		state = self._sequences[seq_id]
		if state.pages.device.type != "cpu":
			raise RuntimeError("Sequence page ids must remain CPU allocator metadata")
		fast_ok = (
			hasattr(state, "append_pages")
			and getattr(self, "_tracked_refcounts_dict", None) is self._gpu_page_refcounts
			and len(self._gpu_page_refcounts) == getattr(self, "_tracked_refcount_len", -1)
		)
		if fast_ok:
			n_pages = int(state.pages.numel())
			if not self._multi_ref_gpu_pages:
				return n_pages
			cached = self._exclusive_count_cache.get(seq_id)
			if (
				cached is not None
				and cached[0] == id(state)
				and cached[1] == id(state.pages)
				and cached[2] == self._multi_ref_version
				and cached[3] == n_pages
			):
				return cached[4]
		exclusive = 0
		for page_id in state.pages.tolist():
			count = self._gpu_page_refcounts.get(page_id, 0)
			if count <= 0:
				raise RuntimeError(f"GPU page {page_id} has no live reference")
			exclusive += count == 1
		if fast_ok:
			self._exclusive_count_cache[seq_id] = (
				id(state),
				id(state.pages),
				self._multi_ref_version,
				n_pages,
				exclusive,
			)
		return exclusive

	@property
	def has_shared_page_keys(self) -> bool:
		"""Return whether any GPU pages are currently deduplicated by host page key."""
		return bool(self._shared_page_key_to_gpu_page)

	def has_sequence(self, sequence_id: int) -> bool:
		"""Return whether ``sequence_id`` currently holds GPU KV pages."""
		return sequence_id in self._sequences

	def allocated_sequence_ids(self) -> set[int]:
		"""Return a snapshot set of sequence ids currently holding GPU KV pages."""
		return set(self._sequences.keys())

	def get_kv_tensors(self) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""Exposes the raw K/V cache tensors."""

		self._ensure_initialized()
		return self._k_cache, self._v_cache

	def get_stats(self) -> GPUPagedKVStats:
		"""Returns allocator statistics for observability."""

		num_used = self.config.num_pages - self._free_pages.size
		return GPUPagedKVStats(
			num_total_pages=self.config.num_pages,
			num_free_pages=self._free_pages.size,
			num_used_pages=num_used,
			num_total_pages_allocated=num_used,
		)

	def get_prefix_gpu_share_stats(self) -> PrefixGPUShareStats:
		"""Return aggregate physical-page sharing without exposing page ids."""

		refcounts = tuple(self._gpu_page_refcounts.values())
		return PrefixGPUShareStats(
			logical_page_references=sum(refcounts),
			physical_pages=len(refcounts),
			keyed_physical_pages=len(self._shared_page_key_to_gpu_page),
			multi_referenced_pages=sum(count > 1 for count in refcounts),
			reused_logical_references=sum(
				max(0, count - 1) for count in refcounts
			),
		)

	def copy_kv_to_tensor(self, sequence_id: int) -> torch.Tensor:
		"""Extract KV cache for a sequence from paged storage into a contiguous tensor.

		Reconstructs the full KV tensor by gathering pages according to the page table.

		Args:
			sequence_id: Global sequence ID

		Returns:
			Contiguous K tensor of shape [num_layers, num_pages_used, page_size, num_heads, head_dim]
			For MLA, V cache is not used (returns None implicitly)
		"""
		self._ensure_initialized()

		# Get the sequence's slot in the page table
		slot = self._gpu_page_table_manager.seq_id_to_slot.get(sequence_id)
		if slot is None:
			raise ValueError(f"copy_kv_to_tensor: sequence {sequence_id} not found in page table")

		# Get the sequence state to know how many pages it uses
		state = self._sequences.get(sequence_id)
		if state is None:
			raise ValueError(f"copy_kv_to_tensor: sequence {sequence_id} has no state")

		num_pages_used = state.pages.numel()
		page_indices = state.pages  # CPU tensor of page indices

		# Reconstruct continuous tensor from paged storage
		# Output shape: [num_layers, num_pages_used, page_size, num_heads, head_dim]
		k_output = torch.empty(
			(self.config.num_layers, num_pages_used, self.config.page_size_tokens,
			 self.config.num_k_heads, self.config.k_head_dim),
			dtype=self.config.kv_dtype,
			device=self.device
		)

		# Copy each page from paged storage to contiguous tensor
		for page_offset, page_idx in enumerate(page_indices):
			page_idx_int = int(page_idx.item())
			# Copy all layers for this page
			# _k_cache shape: [num_layers, num_pages, page_size, num_heads, head_dim]
			k_output[:, page_offset, :, :, :] = self._k_cache[:, page_idx_int, :, :, :]

		return k_output

	def copy_tensor_to_kv(self, sequence_id: int, k_tensor: torch.Tensor) -> None:
		"""Insert received KV tensor into paged storage.

		This is the inverse of copy_kv_to_tensor - scatters a contiguous tensor
		into the paged KV cache according to the page table.

		Args:
			sequence_id: Global sequence ID
			k_tensor: Contiguous K tensor [num_layers, num_pages_used, page_size, num_heads, head_dim]
		"""
		self._ensure_initialized()

		# Get the sequence's page indices
		state = self._sequences.get(sequence_id)
		if state is None:
			raise ValueError(f"copy_tensor_to_kv: sequence {sequence_id} has no state")

		num_pages_used = state.pages.numel()
		page_indices = state.pages  # CPU tensor of page indices

		# Validate input shape
		expected_shape = (self.config.num_layers, num_pages_used, self.config.page_size_tokens,
						  self.config.num_k_heads, self.config.k_head_dim)
		if k_tensor.shape != expected_shape:
			raise ValueError(
				f"copy_tensor_to_kv: k_tensor shape {k_tensor.shape} does not match "
				f"expected {expected_shape} for sequence {sequence_id}"
			)

		# Scatter contiguous tensor into paged storage
		for page_offset, page_idx in enumerate(page_indices):
			page_idx_int = int(page_idx.item())
			# Copy all layers for this page
			# _k_cache shape: [num_layers, num_pages, page_size, num_heads, head_dim]
			self._k_cache[:, page_idx_int, :, :, :] = k_tensor[:, page_offset, :, :, :]

	# ------------------------------------------------------------------
	# Internal helpers
	# ------------------------------------------------------------------
	def _set_device(self) -> None:
		if self.device.type == "cuda":
			torch.cuda.set_device(self.device)

	def _ensure_initialized(self) -> None:
		if not self._is_initialized:
			raise RuntimeError(
				"GPUPagedKVCacheManager.initialize must be called before use"
			)

	@property
	def is_initialized(self) -> bool:
		return self._is_initialized

	@property
	def uses_logical_layer_mapping(self) -> bool:
		return self._logical_to_physical_layer is not None

	def resolve_physical_layer(self, logical_layer_id: int) -> int:
		logical_layer_id = int(logical_layer_id)
		if logical_layer_id < 0:
			raise IndexError("resolve_physical_layer: logical layer id must be >= 0")
		if self._logical_to_physical_layer is None:
			self._geometry.ensure_layer_bounds(
				logical_layer_id, "resolve_physical_layer"
			)
			return logical_layer_id
		return resolve_from_layer_mapping(
			"GPU KV",
			"paged",
			self._logical_to_physical_layer,
			logical_layer_id,
		)

	def _get_sequence_state(self, sequence_id: int) -> _SequenceState:
		state = self._sequences.get(sequence_id)
		if state is None:
			raise KeyError(f"Sequence {sequence_id} not registered on GPU")
		return state

	def is_shared_page_key_mapped(self, page_key: int) -> bool:
		"""Does this pool already hold a physical page for ``page_key``?

		Read-only. A caller that reserves pages a sequence will WRITE uses
		it to prove the write head is private before it hands the key in.
		"""

		self._ensure_initialized()
		return int(page_key) in self._shared_page_key_to_gpu_page

	def _assert_pages_are_private_for_writes(
		self,
		op_name: str,
		sequence_id: int,
		*,
		first_page: int,
		last_page_exclusive: int,
	) -> None:
		"""Fail loud when a page a sequence writes is shared with another row.

		Dedup is only safe because a shared page is immutable: the sharers
		READ a committed prefix. Every page from the write head on must
		therefore be referenced by this sequence alone, i.e. refcount 1.

		A refcount-1 page that still carries a page key is fine: the key is
		this row's own private Host page, it is registered only so a later
		batch can recognise it, and it leaves the registry the moment this row
		releases the page. What may never happen is a write to a page a second
		reader is holding.
		"""

		state = self._sequences.get(int(sequence_id))
		if state is None:
			raise KeyError(
				f"{op_name}: sequence {sequence_id} is not allocated on GPU"
			)
		pages = state.pages[max(0, int(first_page)):int(last_page_exclusive)]
		for offset, page in enumerate(pages.tolist()):
			page_id = int(page)
			refcount = int(self._gpu_page_refcounts.get(page_id, 0))
			shared_key = self._gpu_page_to_shared_key.get(page_id)
			if refcount != 1:
				raise RuntimeError(
					f"{op_name}: sequence {sequence_id} would write logical "
					f"page {max(0, int(first_page)) + offset} on a page it does "
					f"not own (refcount={refcount}, shared_key={shared_key}); "
					"a shared prefix page is read-only"
				)

	def _retain_gpu_pages(self, pages: torch.Tensor) -> None:
		for page in pages.tolist():
			page_id = int(page)
			prev = self._gpu_page_refcounts.get(page_id, 0)
			new_count = prev + 1
			self._gpu_page_refcounts[page_id] = new_count
			if prev == 0:
				self._tracked_refcount_len += 1
			elif new_count == 2:
				self._multi_ref_gpu_pages.add(page_id)
				self._multi_ref_version += 1

	def _release_gpu_pages(self, pages: torch.Tensor) -> None:
		self._cached_decode_write_plan = None
		reclaimed: List[int] = []
		for page in pages.tolist():
			page_id = int(page)
			count = self._gpu_page_refcounts.get(page_id)
			if count is None or count <= 0:
				raise RuntimeError(
					f"GPU page {page_id} has no live reference"
				)
			if count > 1:
				new_count = count - 1
				self._gpu_page_refcounts[page_id] = new_count
				if new_count == 1:
					self._multi_ref_gpu_pages.discard(page_id)
					self._multi_ref_version += 1
				continue
			del self._gpu_page_refcounts[page_id]
			self._tracked_refcount_len -= 1
			if page_id in self._multi_ref_gpu_pages:
				self._multi_ref_gpu_pages.discard(page_id)
				self._multi_ref_version += 1
			shared_key = self._gpu_page_to_shared_key.pop(page_id, None)
			if shared_key is not None:
				mapped_page = self._shared_page_key_to_gpu_page.pop(
					shared_key, None
				)
				if mapped_page != page_id:
					raise RuntimeError(
						"GPU shared-page registry is inconsistent"
					)
			reclaimed.append(page_id)
		if reclaimed:
			self._free_pages.push(
				torch.tensor(reclaimed, dtype=torch.int32)
			)

	def _normalize_cpu_int_vector(
		self,
		values: Sequence[int] | torch.Tensor,
		*,
		expected_len: int,
		name: str,
	) -> List[int]:
		tensor = torch.as_tensor(values, dtype=torch.long, device="cpu")
		if tensor.dim() != 1 or tensor.numel() != expected_len:
			raise ValueError(
				f"{name} must be 1-D with length {expected_len}, "
				f"got shape={tuple(tensor.shape)}"
			)
		if not bool(torch.all(tensor >= 0).item()):
			raise ValueError(f"{name} values must be non-negative")
		return [int(value) for value in tensor.tolist()]

	def _prepare_flat_suffix_tensor(
		self,
		tensor: torch.Tensor,
		*,
		expected_heads: int,
		expected_dim: int,
		expected_tokens: int,
		name: str,
		op_name: str,
	) -> torch.Tensor:
		if tensor.dim() == 2 and expected_heads == 1:
			tensor = tensor.unsqueeze(1)
		expected_shape = (expected_tokens, expected_heads, expected_dim)
		if tensor.dim() != 3 or tuple(tensor.shape) != expected_shape:
			raise ValueError(
				f"{op_name}: {name} must have shape {expected_shape}, "
				f"got {tuple(tensor.shape)}"
			)
		if tensor.device != self.device:
			raise ValueError(f"{op_name}: {name} must be on device {self.device}")
		return tensor.contiguous()

	def _write_token_range_to_cache_by_page_table(
		self,
		*,
		cache_layer: torch.Tensor,
		page_table: torch.Tensor,
		slot_index: int,
		sequence_id: int,
		token_start: int,
		values: torch.Tensor,
		context: str,
	) -> None:
		remaining = int(values.shape[0])
		source_offset = 0
		token_index = int(token_start)
		while remaining:
			page_slot = token_index // self.config.page_size_tokens
			if page_slot >= page_table.shape[1]:
				raise RuntimeError(
					f"{context}: sequence {sequence_id} exceeds page table"
				)
			gpu_page = int(page_table[slot_index, page_slot].item())
			if gpu_page < 0:
				raise RuntimeError(
					f"{context}: sequence {sequence_id} has no GPU page "
					f"for logical page {page_slot}"
				)
			page_offset = token_index % self.config.page_size_tokens
			take = min(
				remaining, self.config.page_size_tokens - page_offset
			)
			cache_layer[gpu_page, page_offset : page_offset + take].copy_(
				values[source_offset : source_offset + take]
			)
			remaining -= take
			source_offset += take
			token_index += take

	def _validate_token_inputs(
		self,
		k_tensor: torch.Tensor,
		v_tensor: Optional[torch.Tensor],
	) -> None:
		if k_tensor.dim() != 4:
			raise ValueError(
				"k_tensor must have shape [batch, seq, heads, dim]"
			)
		batch_size, _, num_k_heads, k_head_dim = k_tensor.shape
		if (
			num_k_heads != self.config.num_k_heads
			or k_head_dim != self.config.k_head_dim
		):
			raise ValueError("k_tensor head shape mismatch with configuration")
		if k_tensor.device != self.device:
			raise ValueError(f"k_tensor must be on device {self.device}")
		if v_tensor is None:
			if self.config.has_v_cache:
				logging.debug(
					"V cache enabled but v_tensor missing; skipping V updates"
				)
			return
		if not self.config.has_v_cache:
			raise ValueError("V tensor provided but V cache disabled")
		if v_tensor.dim() != 4:
			raise ValueError(
				"v_tensor must have shape [batch, seq, heads, dim]"
			)
		if v_tensor.shape[:2] != k_tensor.shape[:2]:
			raise ValueError(
				"k_tensor and v_tensor must share batch/seq dimensions"
			)
		_, _, num_v_heads, v_head_dim = v_tensor.shape
		if (
			num_v_heads != self.config.num_v_heads
			or v_head_dim != self.config.v_head_dim
		):
			raise ValueError("v_tensor head shape mismatch with configuration")
		if v_tensor.device != self.device:
			raise ValueError(f"v_tensor must be on device {self.device}")

	def _prepare_sequence_lengths(
		self,
		*,
		op_name: str,
		batch_size: int,
		sequence_lengths: torch.Tensor,
	) -> torch.Tensor:
		if not isinstance(sequence_lengths, torch.Tensor):
			raise TypeError(
				f"{op_name}: sequence_lengths must be a torch.Tensor on device {self.device}"
			)
		if sequence_lengths.dim() != 1:
			raise ValueError(
				f"{op_name}: sequence_lengths must be 1-D, got {sequence_lengths.shape}"
			)
		if sequence_lengths.numel() != batch_size:
			raise ValueError(
				f"{op_name}: sequence_lengths must have {batch_size} elements, "
				f"got {sequence_lengths.numel()}"
			)
		if sequence_lengths.device != self.device:
			raise ValueError(
				f"{op_name}: sequence_lengths must be on device {self.device}"
			)
		if sequence_lengths.dtype not in (torch.int32, torch.int64):
			raise TypeError(
				f"{op_name}: sequence_lengths must be int32/int64, got {sequence_lengths.dtype}"
			)
		return sequence_lengths.contiguous()

	def _resolve_token_location(
		self,
		state: _SequenceState,
		sequence_id: int,
		token_index: int,
		context: str,
	) -> Tuple[int, int]:
		if state.pages.numel() == 0:
			raise RuntimeError(
				f"{context}: sequence {sequence_id} has no allocated GPU pages"
			)
		page_size = self.config.page_size_tokens
		page_slot = token_index // page_size
		if page_slot >= state.pages.numel():
			raise RuntimeError(
				f"{context}: sequence {sequence_id} token {token_index} exceeds allocated pages {state.pages.numel()}"
			)
		offset = token_index % page_size
		gpu_page = int(state.pages[page_slot].item())
		return gpu_page, offset

	def _build_page_table(
		self,
		sequence_ids: Sequence[int],
		layer_idx: int,
	) -> torch.Tensor:
		"""
		Build a page table on GPU.

		Returns:
			page_table: [batch, max_pages_per_sequence] int32 on self.device,
			padded with -1 where a sequence has fewer pages.
		"""
		self._ensure_initialized()
		self.resolve_physical_layer(layer_idx)

		seq_states = [
			self._get_sequence_state(seq_id) for seq_id in sequence_ids
		]

		page_tensors = [
			state.pages.to(self.device, dtype=torch.int32)
			for state in seq_states
		]

		page_table = pad_sequence(
			page_tensors,
			batch_first=True,  # -> [batch, max_len]
			padding_value=-1,
		)

		return page_table

	def _refresh_page_pointer_tables(self) -> None:
		self._k_page_ptr_table = self._build_page_pointer_table(
			self._k_cache, self._layout.k_page_bytes
		)
		if self.config.has_v_cache:
			self._v_page_ptr_table = self._build_page_pointer_table(
				self._v_cache, self._layout.v_page_bytes
			)
		else:
			self._v_page_ptr_table = None
		self._clear_active_page_pointer_tables()

	def _build_page_pointer_table(
		self, cache_tensor: torch.Tensor, page_bytes: int
	) -> torch.Tensor:
		"""Builds a page pointer table for ``cache_tensor``.

		The result is a CPU tensor of shape [num_layers, num_pages] containing
		the device pointers (as int64) to each [layer, page, ...] slice.
		"""

		if cache_tensor is None:
			raise ValueError("cache_tensor must not be None")

		if cache_tensor.dim() < 2:
			raise ValueError(
				f"cache_tensor must have at least 2 dims, got {cache_tensor.dim()}"
			)
		num_layers, num_pages = cache_tensor.shape[:2]
		base_ptr = cache_tensor.data_ptr()
		elem_size = cache_tensor.element_size()

		# Use strides (in elements) to compute per-(layer,page) offsets.
		stride_layer, stride_page = cache_tensor.stride()[:2]
		dev = cache_tensor.device

		layer_idx = torch.arange(
			num_layers, dtype=torch.int64, device=dev
		).view(-1, 1)
		page_idx = torch.arange(num_pages, dtype=torch.int64, device=dev).view(
			1, -1
		)

		offset_elems = layer_idx * stride_layer + page_idx * stride_page
		offset_bytes = offset_elems * elem_size

		base_ptr_tensor = torch.tensor(base_ptr, dtype=torch.int64, device=dev)

		pointer_table = (base_ptr_tensor + offset_bytes).to(
			device="cpu", dtype=torch.int64
		)

		return pointer_table

	def _reset_runtime_state(self) -> None:
		self._cached_decode_write_plan: Optional[DecodeTokenWritePlan] = None
		self._unversioned_decode_plan_warned = False
		self._scoring_page_table_dirty = True
		self._k_cache = None
		self._v_cache = None
		self._k_page_ptr_table = None
		self._v_page_ptr_table = None
		self._active_page_indices = None
		self._k_active_page_ptr_table = None
		self._v_active_page_ptr_table = None
		self._active_page_ptr_tables_valid = False
		self._pages_version: int = 0
		self._last_normalized_shared_keys = None
		# Dropped AFTER every tensor allocated under use_mem_pool: with all
		# blocks freed, the dead pool's segments become releasable.
		self._mem_pool = None
		self._free_pages = _TensorStack(self.config.num_pages)
		self._sequences: Dict[int, _SequenceState] = {}
		self._gpu_page_refcounts: Dict[int, int] = {}
		self._tracked_refcounts_dict: Dict[int, int] = self._gpu_page_refcounts
		self._multi_ref_gpu_pages: set[int] = set()
		self._multi_ref_version: int = 0
		self._exclusive_count_cache: Dict[int, Tuple[int, int, int, int, int]] = {}
		self._tracked_refcount_len: int = 0
		self._shared_page_key_to_gpu_page: Dict[int, int] = {}
		self._gpu_page_to_shared_key: Dict[int, int] = {}
		self._load_skip_leading_pages: Dict[int, int] = {}
		max_pages_per_seq = self._resolve_page_table_max_pages_per_sequence()
		max_slots = self._resolve_page_table_max_slots()
		self._gpu_page_table_manager = _GPUPageTableManager(
			device=self.device,
			max_pages_per_sequence=max_pages_per_seq,
			max_slots=max_slots,
		)
		self._is_initialized = False

	def _resolve_page_table_max_slots(self) -> int:
		env_value = _positive_or_none(
			int(os.environ["BATCHGEN_GPU_PAGE_TABLE_MAX_SLOTS"])
			if "BATCHGEN_GPU_PAGE_TABLE_MAX_SLOTS" in os.environ
			else None
		)
		# Decoupled from pool size (measure-once-cache contract): explicit
		# capacities define the table SHAPE independent of the pool's page
		# count, so captured graphs survive a pool resize. Stored values are
		# runtime-bounded by the live pool.
		if env_value is not None:
			return max(1, env_value)
		config_value = _positive_or_none(
			getattr(self.config, "cuda_graph_max_slots", None)
		)
		if config_value is not None:
			return max(1, config_value)

		candidates: List[int] = []
		if self._engine_config is not None:
			basic = self._engine_config.Basic_Config
			module_batching = self._engine_config.Module_Batching_Config
			for value in (
				module_batching.global_batch_size,
				module_batching.attn_decoding_micro_batch_size,
				basic.num_queries,
			):
				normalized = _positive_or_none(value)
				if normalized is not None:
					candidates.append(normalized)
		if not candidates:
			candidates.append(self.config.num_pages)
		return max(1, max(candidates))

	def _resolve_page_table_max_pages_per_sequence(self) -> int:
		# Serving supplies this from the verified deployment L for every model
		# and every KV region, including eager decode. A standalone manager's
		# explicit config is its contract; batch hints never size a row.
		if self.config.max_model_len is not None:
			return _ceil_div(self.config.max_model_len, self.config.page_size_tokens)
		if self._engine_config is not None:
			length = self._engine_config.Basic_Config.max_model_len
			if length is None or length < 2:
				raise ValueError("GPU page-table sizing requires deployment max_model_len")
			return _ceil_div(int(length), self.config.page_size_tokens)
		config_value = _positive_or_none(self.config.cuda_graph_max_pages_per_sequence)
		if config_value is not None:
			return config_value
		return _ceil_div(DEFAULT_INITIAL_TOKEN_CAPACITY, self.config.page_size_tokens)

	def _release_cached_cuda_memory(self) -> None:
		self._cached_decode_write_plan = None
		if self.device.type != "cuda":
			return
		self._set_device()
		torch.cuda.synchronize(self.device)
		torch.cuda.empty_cache()

	def _update_active_page_pointer_tables(self) -> None:
		active_indices = self._gpu_page_table_manager.get_active_page_indices()
		self._active_page_indices = active_indices
		self._k_active_page_ptr_table = self._select_active_page_columns(
			self._k_page_ptr_table, active_indices
		)
		if self.config.has_v_cache:
			self._v_active_page_ptr_table = self._select_active_page_columns(
				self._v_page_ptr_table, active_indices
			)
		else:
			self._v_active_page_ptr_table = None

	def _clear_active_page_pointer_tables(self) -> None:
		self._cached_decode_write_plan = None
		self._scoring_page_table_dirty = True
		self._active_page_indices = None
		self._k_active_page_ptr_table = None
		self._v_active_page_ptr_table = None
		self._active_page_ptr_tables_valid = False
		self._pages_version += 1
		self._last_normalized_shared_keys = None

	def _ensure_active_page_pointer_tables_materialized(self) -> None:
		if not self._active_page_ptr_tables_valid:
			return
		if self._k_active_page_ptr_table is None or self._active_page_indices is None:
			self._update_active_page_pointer_tables()

	def _select_active_page_columns(
		self,
		base_table: Optional[torch.Tensor],
		page_indices: torch.Tensor,
	) -> torch.Tensor:
		if base_table is None:
			raise RuntimeError(
				"Base page pointer table unavailable; ensure initialize() was called"
			)
		if page_indices.numel() == 0:
			num_layers = base_table.shape[0]
			return base_table.new_empty((num_layers, 0))
		index = page_indices
		if index.device != base_table.device or index.dtype != torch.long:
			index = index.to(device=base_table.device, dtype=torch.long)
		return torch.index_select(base_table, dim=1, index=index)

	def _get_active_page_ptr_table(self, *, is_value: bool) -> torch.Tensor:
		self._ensure_active_page_pointer_tables_materialized()
		table = (
			self._v_active_page_ptr_table
			if is_value
			else self._k_active_page_ptr_table
		)
		if table is None:
			cache_name = "V" if is_value else "K"
			raise RuntimeError(
				f"{cache_name} page pointer table unavailable; call rebuild_page_table() first"
			)
		return table

	def _materialize_layer_pointer_tensor(
		self,
		*,
		pointer_table: torch.Tensor,
		page_counts: Sequence[int],
	) -> torch.Tensor:
		num_layers, total_pages = pointer_table.shape
		seq_count = len(page_counts)
		max_pages = max(page_counts, default=0)
		if seq_count == 0:
			raise RuntimeError(
				"_materialize_layer_pointer_tensor: no active sequences available"
			)
		result = pointer_table.new_zeros((num_layers, seq_count, max_pages))
		cursor = 0
		for seq_idx, count in enumerate(page_counts):
			if count < 0:
				raise ValueError(
					"_materialize_layer_pointer_tensor: page counts must be non-negative"
				)
			if count == 0:
				continue
			next_cursor = cursor + count
			if next_cursor > total_pages:
				raise RuntimeError(
					"_materialize_layer_pointer_tensor: page count prefix exceeds available columns"
				)
			result[:, seq_idx, :count] = pointer_table[:, cursor:next_cursor]
			cursor = next_cursor
		if cursor != total_pages:
			raise RuntimeError(
				"_materialize_layer_pointer_tensor: page counts do not sum to available columns"
			)
		return result

	def _require_active_slot_order(self, *, op_name: str) -> List[int]:
		if not self._active_page_ptr_tables_valid:
			raise RuntimeError(
				f"{op_name}: active page tables unavailable; call rebuild_page_table() first"
			)
		slot_order = self._gpu_page_table_manager.slot_to_seq_id
		if not slot_order:
			raise RuntimeError(
				f"{op_name}: no active sequences tracked; call rebuild_page_table() with active sequences"
			)
		return slot_order

	def _build_sequence_page_counts(
		self, slot_order: Sequence[int]
	) -> List[int]:
		return [
			int(self._get_sequence_state(seq_id).pages.numel())
			for seq_id in slot_order
		]

	def export_layer_page_pointer_table(
		self,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""Materializes layer-major device pointer tensors using current slots.

		The returned tensors are CPU-resident matrices shaped ``[num_layers,
		total_pages]`` where ``total_pages`` is the sum of pages allocated for
		the sequences tracked by ``_gpu_page_table_manager`` in slot order. The
		optional second tensor is present only when the V cache is enabled.
		"""

		self._ensure_initialized()
		k_ptrs = self._get_active_page_ptr_table(is_value=False)

		v_ptrs: Optional[torch.Tensor] = None
		if self.config.has_v_cache:
			v_ptrs = self._get_active_page_ptr_table(is_value=True)

		return k_ptrs, v_ptrs

	def export_active_sequence_page_counts(self) -> torch.Tensor:
		"""Returns active per-sequence page counts in slot order.

		The order matches ``export_layer_page_pointer_table`` by mirroring the
		slot ordering maintained within ``_gpu_page_table_manager``. The result
		is a CPU ``int32`` tensor of shape ``[num_active_sequences]``.
		"""

		self._ensure_initialized()
		slot_order = self._require_active_slot_order(
			op_name="export_active_sequence_page_counts"
		)
		page_counts = self._build_sequence_page_counts(slot_order)
		return torch.tensor(page_counts, dtype=torch.int32, device="cpu")

	def export_cpu_page_table(self, sequence_ids: Sequence[int]) -> torch.Tensor:
		"""Snapshot host-owned page IDs in caller order for attention planning.

		No device readback: allocator sequence state is authoritative on the CPU.
		Match the device table capacity so graph metadata can be refreshed in place.
		"""
		self._ensure_initialized()
		width = self._gpu_page_table_manager.gpu_table.shape[1]
		table = torch.full((len(sequence_ids), width), -1, dtype=torch.int32)
		for row, seq_id in enumerate(sequence_ids):
			pages = self._get_sequence_state(seq_id).pages
			if pages.device.type != "cpu":
				raise RuntimeError("attention planning requires CPU-owned allocator page IDs")
			table[row, :pages.numel()] = pages
		return table

	def get_active_page_table(self, sequence_ids: Sequence[int]) -> torch.Tensor:
		"""Return the device counterpart of ``export_cpu_page_table`` without copies.

		Rebuild owns both the active table and its host slot order. Consumers must
		request that exact order; a stale cohort is an error, never a CPU export.
		The active width (not the graph reservation width) matches the CPU export.
		"""
		self._ensure_initialized()
		mgr = self._gpu_page_table_manager
		if mgr is None or mgr.gpu_table is None:
			raise RuntimeError("GPU page table is not initialized; rebuild_page_table before attention")
		table = mgr.gpu_table
		if list(sequence_ids) != mgr.slot_to_seq_id:
			raise ValueError("active page-table row order differs from the attention batch; rebuild_page_table first")
		if (table.ndim != 2 or table.shape[0] != len(sequence_ids) or table.shape[1] == 0
				or table.dtype != torch.int32 or table.device != self._k_cache.device):
			raise ValueError("active page table must be an int32 matrix on the KV cache device")
		return table

	def owned_host_page_rows(
		self,
		host_tables: Sequence[Sequence[int]],
		local_counts: Sequence[int],
	) -> List[List[int]]:
		"""Host page ids THIS RANK restores, row for row (the restore filter).

		``host_tables[i]`` is sequence ``i``'s FULL host page chain in global
		page order; ``local_counts[i]`` the rank's device page count for it
		(``export_active_sequence_page_counts`` in the same order). Context
		parallel: local page ``j`` is loaded from host page
		``global_page_of_local(j)`` — rank ``r`` loads exactly the global
		pages ``p`` with ``(p // ppr) % G == r``, in order. Replicated: the
		leading ``local_counts[i]`` pages, exactly today's restore.
		"""
		return owned_page_rows(
			self._kv_ownership,
			self._kv_ownership_rank if self._kv_ownership is not None else 0,
			host_tables,
			local_counts,
			self.config.page_size_tokens,
		)

	def get_padded_3d_page_pointers(
		self,
	) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""
		Returns layer-major pointer tensors grouped by sequence and page.

		Returns:
			k_tensor: Shape [num_layers, num_active_sequences, max_pages]
			v_tensor: Shape [num_layers, num_active_sequences, max_pages] (if enabled)
		"""

		self._ensure_initialized()
		slot_order = self._require_active_slot_order(
			op_name="get_padded_3d_page_pointers"
		)
		page_counts = self._build_sequence_page_counts(slot_order)

		k_tensor = self._materialize_layer_pointer_tensor(
			pointer_table=self._get_active_page_ptr_table(is_value=False),
			page_counts=page_counts,
		)

		v_tensor: Optional[torch.Tensor] = None
		if self.config.has_v_cache:
			v_tensor = self._materialize_layer_pointer_tensor(
				pointer_table=self._get_active_page_ptr_table(is_value=True),
				page_counts=page_counts,
			)

		return k_tensor, v_tensor

	def export_sequence_page_counts(
		self, sequence_ids: Sequence[int]
	) -> torch.Tensor:
		"""Return per-sequence page counts for ``sequence_ids`` without touching
		``_gpu_page_table_manager``."""
		self._ensure_initialized()
		ordered_ids = [int(seq_id) for seq_id in sequence_ids]
		if not ordered_ids:
			raise ValueError(
				"export_sequence_page_counts: sequence_ids must be non-empty"
			)
		page_counts = self._build_sequence_page_counts(ordered_ids)
		return torch.tensor(page_counts, dtype=torch.int32, device="cpu")

	def get_flat_2d_page_pointers_for_sequences(
		self,
		sequence_ids: Sequence[int],
		skip_leading_pages: Optional[Union[Sequence[int], torch.Tensor]] = None,
		max_pages_per_sequence: Optional[Union[Sequence[int], torch.Tensor]] = None,
	) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
		"""Export packed 2D device pointer tables ONLY for ``sequence_ids``.

		When ``skip_leading_pages`` is supplied (1-D CPU int sequence/tensor of
		length ``len(sequence_ids)``), emits device pointers starting at logical
		page ``skip_i`` so already-resident shared prefix pages are never
		overwritten by async H2D loads.

		When ``max_pages_per_sequence`` is supplied (1-D CPU int sequence/tensor
		of length ``len(sequence_ids)``), caps the emitted logical page end to
		``end_i = min(total_pages_i, max_pages_i)`` so empty future decode
		buffer pages reserved beyond populated prompt/context tokens are not
		copied. Emits logical pages ``[skip_i .. end_i)`` with
		``active_page_counts[i] = end_i - skip_i`` (handling 0 cleanly).
		"""
		self._ensure_initialized()
		ordered_ids = [int(seq_id) for seq_id in sequence_ids]
		if not ordered_ids:
			raise ValueError(
				"get_flat_2d_page_pointers_for_sequences: sequence_ids must be non-empty"
			)
		if skip_leading_pages is None:
			skips = [0] * len(ordered_ids)
		else:
			if isinstance(skip_leading_pages, torch.Tensor):
				if skip_leading_pages.dim() != 1:
					raise ValueError(
						"get_flat_2d_page_pointers_for_sequences: "
						"skip_leading_pages must be 1-D"
					)
				skips = [int(v) for v in skip_leading_pages.tolist()]
			else:
				skips = [int(v) for v in skip_leading_pages]
			if len(skips) != len(ordered_ids):
				raise ValueError(
					"get_flat_2d_page_pointers_for_sequences: "
					f"skip_leading_pages length ({len(skips)}) must match "
					f"sequence_ids length ({len(ordered_ids)})"
				)
		max_pages: Optional[List[int]]
		if max_pages_per_sequence is None:
			max_pages = None
		else:
			if isinstance(max_pages_per_sequence, torch.Tensor):
				if max_pages_per_sequence.dim() != 1:
					raise ValueError(
						"get_flat_2d_page_pointers_for_sequences: "
						"max_pages_per_sequence must be 1-D"
					)
				max_pages = [int(v) for v in max_pages_per_sequence.tolist()]
			else:
				max_pages = [int(v) for v in max_pages_per_sequence]
			if len(max_pages) != len(ordered_ids):
				raise ValueError(
					"get_flat_2d_page_pointers_for_sequences: "
					f"max_pages_per_sequence length ({len(max_pages)}) must match "
					f"sequence_ids length ({len(ordered_ids)})"
				)
		states = [self._get_sequence_state(seq_id) for seq_id in ordered_ids]
		page_counts: List[int] = []
		buffers: List[torch.Tensor] = []
		for idx, (seq_id, state, skip_i) in enumerate(
			zip(ordered_ids, states, skips)
		):
			total_i = int(state.pages.numel())
			if skip_i < 0 or skip_i > total_i:
				raise ValueError(
					"get_flat_2d_page_pointers_for_sequences: "
					f"skip_leading_pages={skip_i} out of range [0, {total_i}] "
					f"for sequence {seq_id}"
				)
			if max_pages is not None:
				max_i = max_pages[idx]
				if max_i < 0:
					raise ValueError(
						"get_flat_2d_page_pointers_for_sequences: "
						f"max_pages_per_sequence={max_i} must be non-negative "
						f"for sequence {seq_id}"
					)
				end_i = min(total_i, max_i)
				if end_i < skip_i:
					raise ValueError(
						"get_flat_2d_page_pointers_for_sequences: "
						f"max_pages_per_sequence={max_i} (clamped end={end_i}) "
						f"< skip_leading_pages={skip_i} for sequence {seq_id}"
					)
			else:
				end_i = total_i
			copy_i = end_i - skip_i
			page_counts.append(copy_i)
			if copy_i > 0:
				buffers.append(
					state.pages[skip_i:end_i].to("cpu", dtype=torch.int64)
				)
		active_page_counts = torch.tensor(
			page_counts, dtype=torch.int32, device="cpu"
		)
		total_pages_per_seq = active_page_counts
		flat_indices = (
			torch.cat(buffers, dim=0)
			if buffers
			else torch.empty(0, dtype=torch.int64)
		)
		k_device_ptrs_2d = self._select_active_page_columns(
			self._k_page_ptr_table, flat_indices
		)
		v_device_ptrs_2d: Optional[torch.Tensor] = None
		if self.config.has_v_cache:
			v_device_ptrs_2d = self._select_active_page_columns(
				self._v_page_ptr_table, flat_indices
			)
		return (
			active_page_counts,
			total_pages_per_seq,
			k_device_ptrs_2d,
			v_device_ptrs_2d,
		)

	def get_padded_3d_page_pointers_for_sequences(
		self, sequence_ids: Sequence[int]
	) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
		"""Gather 3D page pointers ONLY for ``sequence_ids`` directly from
		``_k_page_ptr_table``/``_v_page_ptr_table`` and ``_sequences``.

		Does not mutate ``_gpu_page_table_manager``, ``gpu_table``,
		``_last_cpu_table``, or ``_cuda_graph_table``. Shapes, dtypes, and zero
		padding match ``get_padded_3d_page_pointers()``.
		"""
		self._ensure_initialized()
		ordered_ids = [int(seq_id) for seq_id in sequence_ids]
		if not ordered_ids:
			raise ValueError(
				"get_padded_3d_page_pointers_for_sequences: sequence_ids must be non-empty"
			)
		states = [self._get_sequence_state(seq_id) for seq_id in ordered_ids]
		page_counts = [int(state.pages.numel()) for state in states]
		buffers = [
			state.pages.to("cpu", dtype=torch.int64)
			for state in states
			if state.pages.numel() > 0
		]
		flat_indices = (
			torch.cat(buffers, dim=0)
			if buffers
			else torch.empty(0, dtype=torch.int64)
		)
		k_selected = self._select_active_page_columns(
			self._k_page_ptr_table, flat_indices
		)
		k_tensor = self._materialize_layer_pointer_tensor(
			pointer_table=k_selected,
			page_counts=page_counts,
		)
		v_tensor: Optional[torch.Tensor] = None
		if self.config.has_v_cache:
			v_selected = self._select_active_page_columns(
				self._v_page_ptr_table, flat_indices
			)
			v_tensor = self._materialize_layer_pointer_tensor(
				pointer_table=v_selected,
				page_counts=page_counts,
			)
		return k_tensor, v_tensor

	# In gpu_paged_kv_manager.py
	def extend_pages_for_sequence(self, sequence_id: int, new_total_tokens: int) -> int:
		self._ensure_initialized()
		
		state = self._sequences.get(sequence_id)
		current_pages = state.pages.numel() if state else 0
		required_pages = self._geometry.required_pages(new_total_tokens)
		additional_pages = max(0, required_pages - current_pages)
		
		if additional_pages <= 0:
			return 0
		
		if additional_pages > self._free_pages.size:
			raise RuntimeError(
				f"Insufficient free pages: need {additional_pages}, have {self._free_pages.size}"
			)
		
		new_pages = self._free_pages.pop(additional_pages)
		self._retain_gpu_pages(new_pages)
		
		if state is None:
			self._sequences[sequence_id] = _SequenceState(pages=new_pages)
		else:
			state.append_pages(new_pages)
		self._clear_active_page_pointer_tables()
		
		return additional_pages

	def extend_pages_for_sequences(
		self,
		sequence_ids: Sequence[int],
		new_total_tokens: Sequence[int],
	) -> List[int]:
		"""Batched ``extend_pages_for_sequence`` with a single capacity check and invalidation."""
		self._ensure_initialized()
		if len(sequence_ids) != len(new_total_tokens):
			raise ValueError(
				"extend_pages_for_sequences: sequence_ids and new_total_tokens must have equal length"
			)
		if not sequence_ids:
			return []
		required_counts = self._geometry.required_pages(new_total_tokens).tolist()
		deltas: List[int] = []
		total_additional = 0
		for seq_id, required in zip(sequence_ids, required_counts):
			state = self._sequences.get(seq_id)
			current_pages = int(state.pages.numel()) if state else 0
			additional = max(0, int(required) - current_pages)
			deltas.append(additional)
			total_additional += additional
		if total_additional <= 0:
			return deltas
		if total_additional > self._free_pages.size:
			raise RuntimeError(
				f"Insufficient free pages: need {total_additional}, have {self._free_pages.size}"
			)
		for seq_id, additional in zip(sequence_ids, deltas):
			if additional <= 0:
				continue
			new_pages = self._free_pages.pop(additional)
			self._retain_gpu_pages(new_pages)
			state = self._sequences.get(seq_id)
			if state is None:
				self._sequences[seq_id] = _SequenceState(pages=new_pages)
			else:
				state.append_pages(new_pages)
		self._clear_active_page_pointer_tables()
		return deltas
