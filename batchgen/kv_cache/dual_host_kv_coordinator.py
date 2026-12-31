"""Coordinator for dual host KV caches (MLA + Indexer) used by DSA models.

DSA models (DeepSeek-V3.2, GLM-5) require two host paged KV caches:
  - Primary: MLA compressed KV (dim=576)
  - Auxiliary: Indexer KV for token scoring (dim=128)

This coordinator wraps two MLAHostPagedKVWorkerView instances and delegates
all lifecycle operations to both, keeping them synchronized. It duck-types
the worker view API so callers can use it as a drop-in replacement.

For operations that require different data per pool (offload, load-to-device),
callers must use explicit dual APIs. Primary-only operations are invalid for
DSA because they can leave the indexer KV stale while the sequence remains
marked GPU/host-resident.
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Model-agnostic dual host-KV coordinator pairing paged host pools and validating accepted-prefix batched appends.',
    "state_lifetime": 'process',
    "owned_mutable_state": (
        'DualHostKVCoordinator.primary',
        'DualHostKVCoordinator.auxiliary',
    ),
    "allowed_collaborators": (
        'batchgen.kv_cache.host_kv_mananger_config',
        'batchgen.kv_cache.dual_kv_cache_coordinator',
        'batchgen.kv_cache.gpu_paged_kv_manager',
        'batchgen.kv_cache.position_mapped_gpu_paged_kv_manager',
    ),
}

import inspect
import logging
from dataclasses import dataclass, fields, is_dataclass
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import torch

from batchgen.eventlog.process import native_log_level
from batchgen.runtime.native_loader import core_engine as bg_lib

if TYPE_CHECKING:
	from batchgen.kv_cache.host_kv_mananger_config import KVProfileSource

logger = logging.getLogger(__name__)


def _prepare_variable_count_append(entries, sequence_ids, raw_start_positions, token_counts):
	"""Validate CPU acceptance metadata and tensor metadata before native enqueue."""
	for name, values in (("sequence_ids", sequence_ids),
		("raw_start_positions", raw_start_positions), ("token_counts", token_counts)):
		if not isinstance(values, (list, tuple)):
			raise ValueError(f"{name} must be a CPU list or tuple of integers")
		minimum = -(2**63) if name == "sequence_ids" else 0
		if any(type(value) is not int or value < minimum or value > 2**63 - 1 for value in values):
			raise ValueError(f"{name} must contain int64 values; starts/counts must be non-negative")
	batch = len(sequence_ids)
	if len(raw_start_positions) != batch or len(token_counts) != batch:
		raise ValueError("raw_start_positions/token_counts must match sequence_ids")
	active_ids = [sid for sid, count in zip(sequence_ids, token_counts) if count > 0]
	if len(set(active_ids)) != len(active_ids):
		raise ValueError("active sequence_ids must be unique")
	prepared = []
	width = None
	device = None
	for entry in entries:
		if not isinstance(entry, (list, tuple)) or len(entry) not in (3, 4):
			raise ValueError("entries must be (layer_idx, K, V[, scale_tensor])")
		layer, k_tensor, v_tensor = entry[:3]
		scales = entry[3] if len(entry) == 4 else None
		if type(layer) is not int or layer < 0:
			raise ValueError("layer_idx must be a non-negative integer")
		if not isinstance(k_tensor, torch.Tensor) or k_tensor.ndim != 4:
			raise ValueError("K must have shape [B, S, H, D]")
		if k_tensor.shape[0] != batch or any(dim < 1 for dim in k_tensor.shape[1:]):
			raise ValueError("K must match the batch and have positive S, H, D")
		if width is not None and k_tensor.shape[1] != width:
			raise ValueError("all entries must have the same token width S")
		width = k_tensor.shape[1]
		if device is not None and k_tensor.device != device:
			raise ValueError("all entries must use the same device")
		device = k_tensor.device
		if scales is None:
			if k_tensor.dtype != torch.bfloat16 and not (
				k_tensor.dtype == torch.uint8 and v_tensor is None and k_tensor.shape[2] == 1
			):
				raise ValueError("primary K must be BF16 or packed uint8 (MLA only); FP8 K requires scale_tensor")
		else:
			if k_tensor.dtype not in (torch.float8_e4m3fn, torch.uint8) or k_tensor.shape[2] != 1 or v_tensor is not None:
				raise ValueError("page-split K requires one FP8 e4m3 head and no V")
			if not isinstance(scales, torch.Tensor) or scales.dtype != torch.float32:
				raise ValueError("scale_tensor must be FP32")
			if tuple(scales.shape) not in ((batch, width), (batch, width, 1)):
				raise ValueError("scale_tensor must have shape [B, S] or [B, S, 1]")
		if v_tensor is not None:
			if (not isinstance(v_tensor, torch.Tensor) or v_tensor.ndim != 4
				or tuple(v_tensor.shape[:2]) != (batch, width)
				or any(dim < 1 for dim in v_tensor.shape[2:]) or v_tensor.dtype != k_tensor.dtype):
				raise ValueError("V must match K batch, token width and dtype")
		for tensor in (k_tensor, v_tensor, scales):
			if tensor is not None and (tensor.device != device or not tensor.is_contiguous()):
				raise ValueError("K, V and scales must be contiguous on the same device")
		prepared.append(tuple(entry))
	if any(count > (width or 0) for count in token_counts):
		raise ValueError("token_counts must be in [0, S]")
	if any(start > 2**63 - 1 - count for start, count in zip(raw_start_positions, token_counts)):
		raise ValueError("accepted token range overflows int64")
	return prepared


def async_append_decode_kv_to_host_variable_count_batched_kernel(
	worker_view, *, entries, sequence_ids, raw_start_positions, token_counts,
):
	"""Append accepted prefixes in one native call; CUDA validation is native.

	Acceptance counts are already on the CPU at this boundary. This wrapper
	never reads a device tensor or falls back to per-layer copies. Native tasks
	retain all source tensors until their copy stream completes.
	"""
	prepared = _prepare_variable_count_append(
		entries, sequence_ids, raw_start_positions, token_counts,
	)
	return worker_view.async_append_decode_kv_to_host_variable_count_batched_kernel(
		entries=prepared, sequence_ids=sequence_ids,
		raw_start_positions=raw_start_positions, token_counts=token_counts,
	)


@dataclass
class NoOpAsyncKVTask:
	"""Completed async KV task used when all pages are already GPU-resident."""

	tensors: Any = None
	abort_kda_restore: Any = None

	def done(self) -> bool:
		return True

	def wait(self) -> None:
		return None

	def result(self) -> None:
		return self.wait()


@dataclass
class DualAsyncKVTask:
	"""Composite async task that owns both primary and auxiliary KV work."""

	primary_task: Any
	aux_task: Any
	tensors: Any = None
	abort_kda_restore: Any = None

	def __post_init__(self) -> None:
		if self.primary_task is None or self.aux_task is None:
			raise RuntimeError(
				"DualAsyncKVTask requires both primary and auxiliary tasks"
			)

	def done(self) -> bool:
		"""Have both halves finished?  Never waits.

		The composite exists so one Python object can stand in for a single
		native ``KVAsyncTask``, and the teardown quiesce needs the same
		non-blocking completion probe from either shape: the native task's
		``done()`` is a zero-timeout future status test, so this is a status
		read per half and nothing else.  It must stay non-blocking --
		``KVAsyncTask.wait`` is bound without releasing the GIL, so a wait taken
		on a teardown path freezes every escape hatch in the worker, which is
		exactly what the quiesce's probes exist to avoid.

		No guard and no fallback: a half that cannot answer without blocking
		raises, and the one caller that must not fail during teardown
		(``BatchGenWorker._quiesce_decode_for_cohort_shutdown``) treats a
		raising probe as "not proven done" and ends the process instead of
		unwinding over live readers.
		"""
		return bool(self.primary_task.done() and self.aux_task.done())

	def wait(self) -> None:
		errors = []
		for name, task in (
			("primary", self.primary_task),
			("auxiliary", self.aux_task),
		):
			try:
				task.wait()
			except Exception as e:
				errors.append((name, e))
		if errors:
			if len(errors) == 1:
				raise errors[0][1]
			names = ", ".join(name for name, _ in errors)
			raise RuntimeError(
				f"DualAsyncKVTask wait failed for both KV loads: {names}"
			) from errors[0][1]

	def result(self) -> None:
		return self.wait()


def _as_int64_list(values: Any) -> List[int]:
	"""Convert a 1-D CPU tensor or int sequence into a plain ``list[int]``."""
	if isinstance(values, torch.Tensor):
		return [int(v) for v in values.tolist()]
	return [int(v) for v in values]


def _as_tensor_keepalive_list(
	tensors: Any,
	k_device_ptrs: Any,
	v_device_ptrs: Any,
) -> List[torch.Tensor]:
	"""Flatten keepalive containers (dataclass/dict/sequence/tensor) to ``list[torch.Tensor]``."""
	result: List[torch.Tensor] = []
	seen: set[int] = set()

	def _add(candidate: Any) -> None:
		if isinstance(candidate, torch.Tensor):
			ident = id(candidate)
			if ident not in seen:
				seen.add(ident)
				result.append(candidate)

	if tensors is not None:
		if isinstance(tensors, torch.Tensor):
			_add(tensors)
		elif isinstance(tensors, dict):
			for val in tensors.values():
				_add(val)
		elif is_dataclass(tensors):
			for f in fields(tensors):
				_add(getattr(tensors, f.name, None))
		elif isinstance(tensors, (list, tuple)):
			for val in tensors:
				_add(val)
		elif hasattr(tensors, "__dict__"):
			for val in vars(tensors).values():
				_add(val)
	_add(k_device_ptrs)
	_add(v_device_ptrs)
	return result


def invoke_flat_paged_kv_load(
	view: Any,
	*,
	sequence_ids,
	active_page_counts,
	total_pages_per_seq,
	k_device_ptrs,
	v_device_ptrs,
	tensors=None,
	host_page_offsets=None,
):
	"""Invoke ``view.async_load_layer_paged_kv_to_device_flat`` cleanly.

	Normalizes ``sequence_ids``, ``active_page_counts``, and
	``total_pages_per_seq`` to ``list[int]`` and ``tensors`` to
	``list[torch.Tensor]`` to match the pybind11 C++ binding signature
	``(std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>,
	torch::Tensor, std::optional<torch::Tensor>, std::vector<torch::Tensor>,
	std::optional<torch::Tensor>)``.
	Supports both the 7-argument offset-aware signature and narrower
	4-/5-/6-argument bindings (failing loudly if non-zero ``host_page_offsets``
	are passed to a binding that cannot accept them).
	"""
	fn = view.async_load_layer_paged_kv_to_device_flat
	seq_ids_list = _as_int64_list(sequence_ids)
	active_counts_list = _as_int64_list(active_page_counts)
	total_pages_list = _as_int64_list(total_pages_per_seq)
	offsets_tensor: Optional[torch.Tensor] = None
	has_nonzero_offsets = False
	if host_page_offsets is not None:
		if isinstance(host_page_offsets, torch.Tensor):
			offsets_tensor = host_page_offsets.to(device="cpu", dtype=torch.int64).contiguous()
		else:
			offsets_tensor = torch.tensor(
				[int(v) for v in host_page_offsets], dtype=torch.int64, device="cpu"
			)
		has_nonzero_offsets = any(v > 0 for v in offsets_tensor.tolist())
	keepalive_tensors = _as_tensor_keepalive_list(
		tensors, k_device_ptrs, v_device_ptrs
	)
	if offsets_tensor is not None:
		keepalive_tensors.append(offsets_tensor)
	doc = getattr(fn, "__doc__", "") or ""
	try:
		sig = inspect.signature(fn)
	except (TypeError, ValueError):
		sig = None
	if sig is not None:
		params = list(sig.parameters.values())
		has_varargs = any(
			p.kind in (
				inspect.Parameter.VAR_POSITIONAL,
				inspect.Parameter.VAR_KEYWORD,
			)
			for p in params
		)
		if not has_varargs:
			names = {p.name for p in params}
			supports_offsets = "host_page_offsets" in names
			if has_nonzero_offsets and not supports_offsets:
				raise RuntimeError(
					"async_load_layer_paged_kv_to_device_flat binding does not "
					"support host_page_offsets; rebuild core_engine before "
					"skipping already-resident shared prefix pages"
				)
			if supports_offsets:
				return fn(
					seq_ids_list,
					active_counts_list,
					total_pages_list,
					k_device_ptrs,
					v_device_ptrs,
					keepalive_tensors,
					offsets_tensor if has_nonzero_offsets else None,
				)
			if "total_pages_per_seq" in names and "tensors" in names:
				return fn(
					seq_ids_list,
					active_counts_list,
					total_pages_list,
					k_device_ptrs,
					v_device_ptrs,
					keepalive_tensors,
				)
			if "total_pages_per_seq" in names:
				return fn(
					seq_ids_list,
					active_counts_list,
					total_pages_list,
					k_device_ptrs,
					v_device_ptrs,
				)
			if len(params) == 4:
				return fn(
					seq_ids_list,
					active_counts_list,
					k_device_ptrs,
					v_device_ptrs,
				)
			if len(params) == 5:
				return fn(
					seq_ids_list,
					active_counts_list,
					total_pages_list,
					k_device_ptrs,
					v_device_ptrs,
				)
			return fn(
				seq_ids_list,
				active_counts_list,
				total_pages_list,
				k_device_ptrs,
				v_device_ptrs,
				keepalive_tensors,
			)
	# pybind11 builtins or *args/**kwargs mocks: check pybind11 docstring
	# signature if present, else use the full signature.
	first_sig_line = ""
	for line in doc.splitlines():
		stripped = line.strip()
		if "async_load_layer_paged_kv_to_device_flat(" in stripped:
			first_sig_line = stripped
			break
	if first_sig_line:
		has_total = "total_pages_per_seq" in first_sig_line
		has_tensors = "tensors" in first_sig_line
		has_offsets = "host_page_offsets" in first_sig_line
		if has_nonzero_offsets and not has_offsets:
			raise RuntimeError(
				"async_load_layer_paged_kv_to_device_flat native binding does "
				"not expose host_page_offsets; rebuild core_engine before "
				"skipping already-resident shared prefix pages"
			)
		if has_offsets:
			return fn(
				seq_ids_list,
				active_counts_list,
				total_pages_list,
				k_device_ptrs,
				v_device_ptrs,
				keepalive_tensors,
				offsets_tensor if has_nonzero_offsets else None,
			)
		if has_total and has_tensors:
			return fn(
				seq_ids_list,
				active_counts_list,
				total_pages_list,
				k_device_ptrs,
				v_device_ptrs,
				keepalive_tensors,
			)
		if has_total:
			return fn(
				seq_ids_list,
				active_counts_list,
				total_pages_list,
				k_device_ptrs,
				v_device_ptrs,
			)
		return fn(
			seq_ids_list,
			active_counts_list,
			k_device_ptrs,
			v_device_ptrs,
		)
	if has_nonzero_offsets:
		return fn(
			seq_ids_list,
			active_counts_list,
			total_pages_list,
			k_device_ptrs,
			v_device_ptrs,
			keepalive_tensors,
			offsets_tensor,
		)
	return fn(
		seq_ids_list,
		active_counts_list,
		total_pages_list,
		k_device_ptrs,
		v_device_ptrs,
		keepalive_tensors,
	)


def _try_set_logger_name(config, name: str) -> bool:
	"""Try to set a custom logger name on a C++ HostPagedKVConfig.

	Returns True if the field exists and was set, False otherwise.
	"""
	try:
		config.logger_name = name
		return True
	except AttributeError:
		return False


def _build_host_config_from_profile(
	profile,
	shm_name: str,
	num_pages: int,
	model_name: str | KVProfileSource,
	*,
	primary_kv_layout: Any = None,
) -> Any:
	"""Build a bg_lib.HostPagedKVConfig from a _HostKVModelProfile."""
	from batchgen.kv_cache.host_kv_mananger_config import (
		_apply_k_dtype, _dtype_size_bytes, apply_page_format,
	)

	config = bg_lib.HostPagedKVConfig()
	config.log_level = native_log_level()
	config.shm_name = shm_name
	config.num_layers = profile.num_layers
	config.num_pages = num_pages
	config.page_size_tokens = profile.page_size
	config.num_k_heads = profile.num_k_heads
	config.k_head_dim = profile.k_head_dim
	config.num_v_heads = profile.num_v_heads
	config.v_head_dim = profile.v_head_dim
	config.k_element_size_bytes = _dtype_size_bytes(profile.kv_dtype)
	_apply_k_dtype(config, profile, model_name, primary_kv_layout=primary_kv_layout)
	config.v_element_size_bytes = (
		0 if profile.num_v_heads == 0 else config.k_element_size_bytes
	)
	config.sequence_table_capacity = (
		profile.sequence_table_capacity or config.num_pages
	)
	config.alignment_bytes = profile.alignment_bytes
	# The page format belongs to the physical layout (it is hashed into the
	# region fingerprint), so it must be stamped on both the manager-side and
	# the worker-side config of the SAME region.
	apply_page_format(
		config,
		getattr(profile, "page_format", None) or "contiguous_aos",
	)
	if getattr(profile, "logical_to_physical_layer", None) is not None:
		config.logical_to_physical_layer = list(profile.logical_to_physical_layer)
	return config


def _compute_dual_page_count(
	model_name: str | KVProfileSource, host_kv_cache_size: int,
) -> Tuple[Any, Any, int]:
	"""Compute shared page count from combined budget.

	Returns:
		(primary_profile, aux_profile, num_pages)
	"""
	from batchgen.kv_cache.host_kv_mananger_config import (
		_resolve_profile, _resolve_indexer_profile,
	)
	primary_profile = _resolve_profile(model_name)
	aux_profile = _resolve_indexer_profile(model_name)
	if primary_profile.page_size != aux_profile.page_size:
		raise ValueError(
			f"DSA primary/aux host KV page size mismatch: "
			f"primary={primary_profile.page_size}, aux={aux_profile.page_size}"
		)

	primary_layer_bytes = primary_profile.bytes_per_page() * primary_profile.num_layers
	aux_layer_bytes = aux_profile.bytes_per_page() * aux_profile.num_layers
	combined = primary_layer_bytes + aux_layer_bytes

	num_pages = int(host_kv_cache_size) // combined
	if num_pages <= 0:
		raise ValueError(
			f"host_kv_cache_size ({host_kv_cache_size}) too small for dual KV cache "
			f"(combined bytes per page = {combined})"
		)
	return primary_profile, aux_profile, num_pages


class DualHostKVCoordinator:
	"""Synchronizes a primary and auxiliary host paged KV worker view.

	Both views track identical sequences with identical page allocations.
	All lifecycle operations are mirrored. Return values come from the
	primary view for backward compatibility.

	Attributes:
		primary: MLA host KV worker view (dim=576 for GLM-5)
		auxiliary: Indexer host KV worker view (dim=128 for GLM-5)
	"""

	def __init__(self, primary, auxiliary) -> None:
		if auxiliary is None:
			raise RuntimeError("DualHostKVCoordinator requires auxiliary host KV for DSA")
		self.primary = primary
		self.auxiliary = auxiliary
		# The native worker-view API has no page-level rollback operation.  If
		# one side accepts a mirrored growth and the other side rejects it, the
		# two shared-memory regions cannot be repaired safely in Python (releasing
		# the sequence would discard its already-valid pages).  Poison the
		# coordinator and fail every subsequent operation so the worker restarts
		# instead of continuing with divergent primary/auxiliary metadata.
		self._transaction_error: RuntimeError | None = None

	def _ensure_transaction_healthy(self, operation: str) -> None:
		if self._transaction_error is not None:
			raise RuntimeError(
				f"{operation}: dual host KV coordinator is poisoned after a partial "
				"mirrored operation; restart the worker before reusing either view"
			) from self._transaction_error

	def _poison_after_partial_operation(
		self, operation: str, error: BaseException
	) -> RuntimeError:
		if self._transaction_error is None:
			self._transaction_error = RuntimeError(
				f"{operation}: mirrored primary/auxiliary host KV operation was "
				"partially applied; the worker must restart"
			)
		logger.critical(
			"%s; refusing further host KV operations until worker restart",
			self._transaction_error,
			exc_info=error,
		)
		return self._transaction_error

	@staticmethod
	def build_host_configs(
		model_name: str | KVProfileSource,
		host_kv_cache_size: int,
		primary_shm_name: str | None = None,
		aux_shm_name: str | None = None,
	) -> Optional[Tuple[Any, Any]]:
		"""Primary and aux Host-KV configs for a DSA model, or None otherwise.

		The single source of the proportional split: the server's managers, the
		workers' views and both sides' prefix-cache config must see the same
		page count.
		"""
		from batchgen.kv_cache.host_kv_mananger_config import (
			is_dsa_model, HOST_KV_SHM_NAME, HOST_KV_AUX_SHM_NAME,
		)
		if not is_dsa_model(model_name):
			return None

		if primary_shm_name is None:
			primary_shm_name = HOST_KV_SHM_NAME
		if aux_shm_name is None:
			aux_shm_name = HOST_KV_AUX_SHM_NAME
		if not primary_shm_name or not aux_shm_name:
			raise ValueError("Host KV shared-memory names must be non-empty")
		from batchgen.kv_cache.host_kv_mananger_config import (
			_extract_primary_kv_layout,
		)

		primary_profile, aux_profile, num_pages = _compute_dual_page_count(
			model_name, host_kv_cache_size,
		)
		primary_layout = _extract_primary_kv_layout(model_name, None)
		return (
			_build_host_config_from_profile(
				primary_profile,
				primary_shm_name,
				num_pages,
				model_name,
				primary_kv_layout=primary_layout,
			),
			_build_host_config_from_profile(
				aux_profile, aux_shm_name, num_pages, model_name,
			),
		)

	@classmethod
	def from_budget(
		cls,
		model_name: str | KVProfileSource,
		host_kv_cache_size: int,
		core_engine_module,
		enable_thp: bool = False,
		memfd_creator_pid: int = -1,
		memfd_fd: int = -1,
		aux_memfd_fd: int = -1,
		primary_shm_name: str | None = None,
		aux_shm_name: str | None = None,
	) -> Optional["DualHostKVCoordinator"]:
		"""Factory: split budget proportionally, create both worker views.

		Returns DualHostKVCoordinator or None if not a DSA model.
		"""
		configs = cls.build_host_configs(
			model_name, host_kv_cache_size, primary_shm_name, aux_shm_name,
		)
		if configs is None:
			return None
		primary_config, aux_config = configs

		# Set distinct logger names to avoid C++ logger name collision
		_try_set_logger_name(primary_config, "HostPagedKVWorkerView")
		_try_set_logger_name(aux_config, "HostPagedKVWorkerView_aux")

		# Both regions are always anonymous memfds owned by the server process,
		# so every attacher needs the creator pid and its two fds.
		primary_config.enable_thp = enable_thp
		primary_config.memfd_creator_pid = memfd_creator_pid
		primary_config.memfd_fd = memfd_fd
		aux_config.enable_thp = enable_thp
		aux_config.memfd_creator_pid = memfd_creator_pid
		aux_config.memfd_fd = aux_memfd_fd

		# Select the mapped view when the config carries a logical->physical
		# layer map (GLM-5.2 aux stores only its 21 indexer layers); the mapped
		# view translates engine layer ids inside every API, so callers keep
		# logical indexing.
		from batchgen.kv_cache.host_kv_mananger_config import build_host_kv_worker_view

		primary_view = build_host_kv_worker_view(core_engine_module, primary_config)
		try:
			aux_view = build_host_kv_worker_view(core_engine_module, aux_config)
		except RuntimeError as e:
			raise RuntimeError(
				"Cannot create auxiliary KV worker view for DSA model; "
				"primary-only DSA mode is invalid"
			) from e

		coordinator = cls(primary_view, aux_view)
		logger.info(
			"DualHostKVCoordinator created: %d pages, "
			"primary k_dim=%d, aux k_dim=%d, aux page_format=%s",
			primary_config.num_pages, primary_config.k_head_dim,
			aux_config.k_head_dim,
			getattr(aux_config, "page_format", "contiguous_aos"),
		)
		return coordinator

	@classmethod
	def create_managers(
		cls,
		model_name: str | KVProfileSource,
		host_kv_cache_size: int,
		enable_thp: bool = False,
		primary_shm_name: str | None = None,
		aux_shm_name: str | None = None,
	) -> Optional[Tuple[Any, Any]]:
		"""Server-side factory: create and initialize both host KV managers.

		Returns (primary_manager, aux_manager) or None if not DSA.
		"""
		return create_dual_host_kv_managers(
			model_name, host_kv_cache_size, enable_thp, primary_shm_name, aux_shm_name,
			coordinator=cls,
		)

	@staticmethod
	def _initialize_managers(configs, enable_thp):
		primary_config, aux_config = configs

		# Set distinct logger names to avoid C++ logger name collision
		_try_set_logger_name(primary_config, "HostPagedKVManager")
		_try_set_logger_name(aux_config, "HostPagedKVManager_aux")

		# Older prebuilt core_engine wheels do not expose the optional THP
		# attribute. Keep the default (disabled) path compatible while still
		# failing explicitly if fast-init was requested without a matching ABI.
		if hasattr(primary_config, "enable_thp"):
			primary_config.enable_thp = enable_thp
			aux_config.enable_thp = enable_thp
		elif enable_thp:
			raise RuntimeError(
				"fast-init requires a core_engine build with HostPagedKVConfig.enable_thp"
			)

		primary_mgr = bg_lib.MLAHostPagedKVManager(primary_config)
		primary_mgr.initialize(True)
		try:
			aux_mgr = bg_lib.MLAHostPagedKVManager(aux_config)
			aux_mgr.initialize(True)
		except RuntimeError as e:
			raise RuntimeError(
				"Cannot create auxiliary KV manager for DSA model; "
				"primary-only DSA mode is invalid"
			) from e

		logger.info(
			"DualHostKVCoordinator managers created: %d pages, "
			"primary k_dim=%d, aux k_dim=%d, aux page_format=%s",
			primary_config.num_pages, primary_config.k_head_dim,
			aux_config.k_head_dim,
			getattr(aux_config, "page_format", "contiguous_aos"),
		)
		return primary_mgr, aux_mgr

	# -- Lifecycle --

	def initialize(self, **kwargs) -> None:
		self.primary.initialize(**kwargs)
		self.require_auxiliary("initialize").initialize(**kwargs)

	def require_auxiliary(self, context: str):
		if self.auxiliary is None:
			raise RuntimeError(f"{context}: auxiliary host KV is required for DSA")
		return self.auxiliary

	def views_by_group(self) -> dict:
		"""The prefix-cache KV group of each region: 0 MLA latent, 1 indexer keys.

		Same order as ``build_host_configs()``, which the prefix-cache group
		specs are derived from, so a caller holding a group id can reach the
		exact region that stores that group's pages.
		"""
		return {0: self.primary, 1: self.require_auxiliary("views_by_group")}

	# -- Sequence management (mirrored) --

	def register_sequences(self, sequence_ids) -> None:
		self.primary.register_sequences(sequence_ids)
		try:
			self.require_auxiliary("register_sequences").register_sequences(sequence_ids)
		except Exception:
			try:
				self.primary.unregister_sequences(sequence_ids)
			except Exception:
				logger.exception(
					"Failed to rollback primary host KV registration for %s",
					list(sequence_ids)[:10],
				)
			raise

	def set_sequence_pages(self, sequence_id, page_ids) -> None:
		self.primary.set_sequence_pages(sequence_id, page_ids)
		self.require_auxiliary("set_sequence_pages").set_sequence_pages(
			sequence_id, page_ids
		)

	def allocate_pages_for_sequences(self, seq_token_pairs) -> None:
		seq_token_pairs = list(seq_token_pairs)
		sequence_ids = [seq_id for seq_id, _ in seq_token_pairs]
		self.primary.allocate_pages_for_sequences(seq_token_pairs)
		try:
			self.require_auxiliary("allocate_pages_for_sequences").allocate_pages_for_sequences(seq_token_pairs)
		except Exception:
			try:
				self.primary.release_sequence_pages(sequence_ids)
			except Exception:
				logger.exception(
					"Failed to rollback primary host KV allocation for %s",
					sequence_ids[:10],
				)
			raise

	def grow_pages_for_sequences(self, seq_page_pairs) -> None:
		self._ensure_transaction_healthy("grow_pages_for_sequences")
		seq_page_pairs = list(seq_page_pairs)
		needed = sum(int(pages) for _, pages in seq_page_pairs)
		primary_stats = self.primary.get_stats()
		aux = self.require_auxiliary("grow_pages_for_sequences")
		aux_stats = aux.get_stats()
		if needed > primary_stats.num_free_pages or needed > aux_stats.num_free_pages:
			raise RuntimeError(
				"grow_pages_for_sequences: insufficient mirrored host KV free pages: "
				f"need={needed}, primary_free={primary_stats.num_free_pages}, "
				f"aux_free={aux_stats.num_free_pages}"
			)
		self.primary.grow_pages_for_sequences(seq_page_pairs)
		try:
			aux.grow_pages_for_sequences(seq_page_pairs)
		except Exception as error:
			# Native host views expose no safe page-level compensation.  Do not
			# release the sequence (that would discard its existing pages); poison
			# this coordinator and force a worker restart instead.
			raise self._poison_after_partial_operation(
				"grow_pages_for_sequences", error
			) from error

	def release_sequence_pages(self, sequence_ids) -> None:
		self.primary.release_sequence_pages(sequence_ids)
		self.require_auxiliary("release_sequence_pages").release_sequence_pages(sequence_ids)

	def release_all_sequences(self) -> None:
		"""Release every host-KV sequence in both mirrored managers."""
		self.primary.release_all_sequences()
		self.require_auxiliary("release_all_sequences").release_all_sequences()

	def unregister_sequences(self, sequence_ids) -> None:
		self.primary.unregister_sequences(sequence_ids)
		self.require_auxiliary("unregister_sequences").unregister_sequences(sequence_ids)

	# -- Query: report the capacity-tighter of {primary, auxiliary} --

	def get_stats(self):
		primary_stats = self.primary.get_stats()
		aux_stats = self.require_auxiliary("get_stats").get_stats()
		if primary_stats.num_total_pages != aux_stats.num_total_pages:
			raise RuntimeError(
				"primary/auxiliary host KV total-page mismatch: "
				f"primary={primary_stats.num_total_pages}, aux={aux_stats.num_total_pages}"
			)
		# Both views share num_pages (see _compute_dual_page_count), but they
		# can drift if mirroring ever fails partway (e.g. aux register raises
		# after primary succeeds). Report whichever side has fewer free pages
		# so the watermark fires on the tighter bound, not the optimistic one.
		if aux_stats.num_free_pages < primary_stats.num_free_pages:
			return aux_stats
		return primary_stats

	# -- Migration / load helpers --

	def async_load_layer_paged_kv_to_device(self, **kwargs):
		raise RuntimeError(
			"DSA dual host KV load must use async_load_layer_paged_kv_to_device_dual(); "
			"primary-only loads can leave auxiliary/indexer KV stale"
		)

	def supports_flat_2d_load(self) -> bool:
		"""True when both wrapped host views expose the flat 2D load entrypoint."""
		return (
			hasattr(self.primary, "async_load_layer_paged_kv_to_device_flat")
			and self.auxiliary is not None
			and hasattr(self.auxiliary, "async_load_layer_paged_kv_to_device_flat")
		)

	def async_load_layer_paged_kv_to_device_dual(
		self,
		*,
		sequence_ids,
		primary_active_page_counts,
		primary_k_device_ptrs,
		primary_v_device_ptrs,
		aux_active_page_counts,
		aux_k_device_ptrs,
		aux_v_device_ptrs,
		primary_total_pages_per_seq=None,
		aux_total_pages_per_seq=None,
		primary_host_page_offsets=None,
		aux_host_page_offsets=None,
		tensors=None,
		on_primary_launched: Optional[Callable[[Any], None]] = None,
	) -> DualAsyncKVTask | NoOpAsyncKVTask:
		"""Launch both loads, handing off the primary before auxiliary launch.

		The callback assumes ownership of the primary task and all pointer
		keepalives so an auxiliary launch error can use the owner's bounded
		drain. Without a callback, this method drains the primary on failure.
		"""
		aux = self.require_auxiliary("async_load_layer_paged_kv_to_device_dual")
		primary_counts_list = primary_active_page_counts.tolist()
		aux_counts_list = aux_active_page_counts.tolist()
		if primary_counts_list != aux_counts_list:
			raise RuntimeError(
				"primary/auxiliary host load page-count mismatch: "
				f"primary={primary_counts_list}, "
				f"auxiliary={aux_counts_list}"
			)
		if primary_host_page_offsets is not None or aux_host_page_offsets is not None:
			if primary_host_page_offsets is None or aux_host_page_offsets is None:
				raise RuntimeError(
					"primary/auxiliary host_page_offsets must both be provided or both None"
				)
			if _as_int64_list(primary_host_page_offsets) != _as_int64_list(aux_host_page_offsets):
				raise RuntimeError(
					"primary/auxiliary host_page_offsets mismatch: "
					f"primary={_as_int64_list(primary_host_page_offsets)}, "
					f"auxiliary={_as_int64_list(aux_host_page_offsets)}"
				)
		if all(int(c) == 0 for c in primary_counts_list):
			return NoOpAsyncKVTask(tensors=tensors)
		use_flat = (
			primary_k_device_ptrs.dim() == 2
			and aux_k_device_ptrs.dim() == 2
			and self.supports_flat_2d_load()
		)
		if use_flat:
			p_total = (
				primary_active_page_counts
				if primary_total_pages_per_seq is None
				else primary_total_pages_per_seq
			)
			a_total = (
				aux_active_page_counts
				if aux_total_pages_per_seq is None
				else aux_total_pages_per_seq
			)
			primary_task = invoke_flat_paged_kv_load(
				self.primary,
				sequence_ids=sequence_ids,
				active_page_counts=primary_active_page_counts,
				total_pages_per_seq=p_total,
				k_device_ptrs=primary_k_device_ptrs,
				v_device_ptrs=primary_v_device_ptrs,
				tensors=tensors,
				host_page_offsets=primary_host_page_offsets,
			)
			if on_primary_launched is not None:
				on_primary_launched(primary_task)
			try:
				aux_task = invoke_flat_paged_kv_load(
					aux,
					sequence_ids=sequence_ids,
					active_page_counts=aux_active_page_counts,
					total_pages_per_seq=a_total,
					k_device_ptrs=aux_k_device_ptrs,
					v_device_ptrs=aux_v_device_ptrs,
					tensors=tensors,
					host_page_offsets=aux_host_page_offsets,
				)
			except Exception as aux_launch_error:
				if on_primary_launched is not None:
					raise aux_launch_error
				try:
					primary_task.wait()
				except Exception as primary_wait_error:
					raise RuntimeError(
						"Auxiliary KV load launch failed after primary launch, "
						"and primary load did not drain cleanly"
					) from primary_wait_error
				raise aux_launch_error
			return DualAsyncKVTask(primary_task, aux_task, tensors=tensors)
		if primary_host_page_offsets is not None and any(
			v > 0 for v in _as_int64_list(primary_host_page_offsets)
		):
			raise RuntimeError(
				"async_load_layer_paged_kv_to_device_dual: non-zero "
				"host_page_offsets require flat 2D load support on both views"
			)
		primary_task = self.primary.async_load_layer_paged_kv_to_device(
			sequence_ids=sequence_ids,
			active_page_counts=primary_active_page_counts,
			k_device_ptrs=primary_k_device_ptrs,
			v_device_ptrs=primary_v_device_ptrs,
		)
		if on_primary_launched is not None:
			on_primary_launched(primary_task)
		try:
			aux_task = aux.async_load_layer_paged_kv_to_device(
				sequence_ids=sequence_ids,
				active_page_counts=aux_active_page_counts,
				k_device_ptrs=aux_k_device_ptrs,
				v_device_ptrs=aux_v_device_ptrs,
			)
		except Exception as aux_launch_error:
			if on_primary_launched is not None:
				# The round channel retains primary + pointers for bounded quiesce.
				raise aux_launch_error
			try:
				primary_task.wait()
			except Exception as primary_wait_error:
				raise RuntimeError(
					"Auxiliary KV load launch failed after primary launch, "
					"and primary load did not drain cleanly"
				) from primary_wait_error
			raise aux_launch_error
		return DualAsyncKVTask(primary_task, aux_task, tensors=tensors)

	def async_load_owned_kv_pages_to_device_dual(
		self,
		*,
		primary_host_page_ids,
		primary_active_page_counts,
		primary_k_device_ptrs,
		primary_v_device_ptrs,
		aux_host_page_ids,
		aux_active_page_counts,
		aux_k_device_ptrs,
		aux_v_device_ptrs,
		tensors=None,
	) -> DualAsyncKVTask:
		"""Dual load by EXPLICIT host page ids (decode context parallel).

		The sequence-id load copies a LEADING run of each host chain; a
		context-parallel rank restores its OWNED pages (global pages
		``(p // ppr) % G == r``), so each pool's filtered page-id rows are
		passed outright and read through the page-id load
		(``async_load_prefix_pages_to_device``). The two pools' rows are
		filtered by ONE ownership, hence the mirrored page-count check. The
		host region itself stays one full copy (C6).
		"""
		aux = self.require_auxiliary("async_load_owned_kv_pages_to_device_dual")
		if primary_active_page_counts.tolist() != aux_active_page_counts.tolist():
			raise RuntimeError(
				"primary/auxiliary owned-page load count mismatch: "
				f"primary={primary_active_page_counts.tolist()}, "
				f"auxiliary={aux_active_page_counts.tolist()}"
			)
		primary_task = self.primary.async_load_prefix_pages_to_device(
			host_page_ids=primary_host_page_ids,
			active_page_counts=primary_active_page_counts,
			k_device_ptrs=primary_k_device_ptrs,
			v_device_ptrs=primary_v_device_ptrs,
		)
		try:
			aux_task = aux.async_load_prefix_pages_to_device(
				host_page_ids=aux_host_page_ids,
				active_page_counts=aux_active_page_counts,
				k_device_ptrs=aux_k_device_ptrs,
				v_device_ptrs=aux_v_device_ptrs,
			)
		except Exception as aux_launch_error:
			try:
				primary_task.wait()
			except Exception as primary_wait_error:
				raise RuntimeError(
					"Auxiliary owned-page KV load launch failed after primary "
					"launch, and primary load did not drain cleanly"
				) from primary_wait_error
			raise aux_launch_error
		return DualAsyncKVTask(primary_task, aux_task, tensors=tensors)

	def async_offload_layer_kv_to_host(self, **kwargs):
		raise RuntimeError(
			"DSA dual host KV offload must explicitly offload both primary and auxiliary KV; "
			"primary-only offload is unsafe"
		)

	def async_append_decode_kv_to_host_variable_count_batched_kernel_dual(
		self, *, primary_entries, auxiliary_entries, sequence_ids,
		raw_start_positions, token_counts,
	) -> DualAsyncKVTask:
		"""Validate both pools, then enqueue one accepted-prefix copy per pool."""
		self._ensure_transaction_healthy("variable-count host KV append")
		aux = self.require_auxiliary("variable-count host KV append")
		primary_entries = _prepare_variable_count_append(
			primary_entries, sequence_ids, raw_start_positions, token_counts,
		)
		auxiliary_entries = _prepare_variable_count_append(
			auxiliary_entries, sequence_ids, raw_start_positions, token_counts,
		)
		args = dict(sequence_ids=sequence_ids, raw_start_positions=raw_start_positions,
			token_counts=token_counts)
		primary_task = self.primary.async_append_decode_kv_to_host_variable_count_batched_kernel(
			entries=primary_entries, **args,
		)
		try:
			aux_task = aux.async_append_decode_kv_to_host_variable_count_batched_kernel(
				entries=auxiliary_entries, **args,
			)
		except Exception as error:
			try:
				primary_task.wait()
			finally:
				raise self._poison_after_partial_operation("variable-count host KV append", error) from error
		return DualAsyncKVTask(primary_task, aux_task, tensors=(primary_entries, auxiliary_entries))


def create_dual_host_kv_managers(
	model_name: str,
	host_kv_cache_size: int,
	enable_thp: bool = False,
	primary_shm_name: str | None = None,
	aux_shm_name: str | None = None,
	*,
	allowed_numa_nodes: tuple[int, ...] = (),
	coordinator=DualHostKVCoordinator,
) -> Optional[Tuple[Any, Any]]:
	"""Apply creator placement to both regions before either manager initializes."""
	configs = coordinator.build_host_configs(
		model_name, host_kv_cache_size, primary_shm_name, aux_shm_name,
	)
	if configs is None:
		return None
	if allowed_numa_nodes:
		for config in configs:
			config.allowed_numa_nodes = allowed_numa_nodes
	return coordinator._initialize_managers(configs, enable_thp)


# ---------------------------------------------------------------------------
# Sharded Host-to-GPU KV loader for replicated decode attention groups
# ---------------------------------------------------------------------------

import time
from typing import Dict
import torch.distributed as dist

from batchgen.kv_cache.dual_kv_cache_coordinator import DualKVCacheCoordinator
from batchgen.kv_cache.gpu_paged_kv_manager import GPUPagedKVCacheManager
from batchgen.kv_cache.position_mapped_gpu_paged_kv_manager import (
    PositionMappedGPUPagedKVCacheManager,
)

@dataclass(frozen=True)
class ContiguousAllGatherRun:
    """One aligned contiguous GPU page span gathered in-place across ranks."""

    start_gpu_page: int
    aligned_pages: int
    shard_len: int


@dataclass(frozen=True)
class ShardedPoolLoadPlan:
    """Per-rank H2D copy plan and collective all-gather spans for one pool."""

    unique_page_count: int
    local_host_page_ids: Tuple[int, ...]
    local_gpu_page_ids: Tuple[int, ...]
    allgather_runs: Tuple[ContiguousAllGatherRun, ...]
    remainder_page_count: int


def _normalize_device(device_like: Any) -> torch.device:
    if isinstance(device_like, torch.device):
        return device_like
    if isinstance(device_like, int):
        return torch.device(f"cuda:{device_like}")
    if isinstance(device_like, str):
        return torch.device(device_like)
    return torch.device("cpu")


def _is_plain_paged_gpu_pool(pool: Any) -> bool:
    if not isinstance(pool, GPUPagedKVCacheManager):
        return False
    if isinstance(pool, PositionMappedGPUPagedKVCacheManager):
        return False
    if not getattr(pool, "is_initialized", False):
        return False
    if getattr(pool, "kv_ownership", None) is not None:
        return False
    k_cache = getattr(pool, "_k_cache", None)
    if not isinstance(k_cache, torch.Tensor) or not k_cache.is_contiguous():
        return False
    if k_cache.dim() < 2:
        return False
    k_ptrs = getattr(pool, "_k_page_ptr_table", None)
    if not isinstance(k_ptrs, torch.Tensor):
        return False
    if pool.config.has_v_cache:
        v_cache = getattr(pool, "_v_cache", None)
        v_ptrs = getattr(pool, "_v_page_ptr_table", None)
        if not isinstance(v_cache, torch.Tensor) or not v_cache.is_contiguous():
            return False
        if v_cache.dim() < 2 or not isinstance(v_ptrs, torch.Tensor):
            return False
    return True


def _host_view_supports_prefix_page_load(view: Any) -> bool:
    return (
        view is not None
        and callable(getattr(view, "build_page_table", None))
        and callable(getattr(view, "async_load_prefix_pages_to_device", None))
    )


def _resolve_host_view(ctx: Any) -> Any:
    host_view = getattr(ctx, "host_view", None)
    if host_view is not None:
        return host_view
    core_engine = getattr(ctx, "core_engine", None)
    return getattr(core_engine, "host_paged_kv_worker_view", None)


def _resolve_pool_view_pairs(
    ctx: Any, manager: Any
) -> Optional[List[Tuple[GPUPagedKVCacheManager, Any]]]:
    host_view = _resolve_host_view(ctx)
    if host_view is None:
        return None
    if isinstance(manager, DualKVCacheCoordinator):
        if getattr(manager, "kv_ownership", None) is not None:
            return None
        if not (
            _is_plain_paged_gpu_pool(manager.primary)
            and _is_plain_paged_gpu_pool(manager.auxiliary)
        ):
            return None
        if not isinstance(host_view, DualHostKVCoordinator):
            return None
        primary_view = getattr(host_view, "primary", None)
        aux_view = getattr(host_view, "auxiliary", None)
        if not (
            _host_view_supports_prefix_page_load(primary_view)
            and _host_view_supports_prefix_page_load(aux_view)
        ):
            return None
        return [
            (manager.primary, primary_view),
            (manager.auxiliary, aux_view),
        ]
    if _is_plain_paged_gpu_pool(manager):
        if isinstance(host_view, DualHostKVCoordinator):
            return None
        if not _host_view_supports_prefix_page_load(host_view):
            return None
        return [(manager, host_view)]
    return None


def _resolve_replicated_tp_group(ctx: Any) -> Optional[Tuple[Any, int, int]]:
    """Resolve ``(tp_group, group_size, group_rank)`` for an intra-node group."""
    facts = getattr(ctx, "facts", None)
    if facts is None:
        return None

    group_size = int(getattr(facts, "attn_tp_size", 1) or 1)
    if group_size <= 1:
        return None

    world_size = int(getattr(facts, "world_size", 1) or 1)
    rank = int(getattr(facts, "rank", 0) or 0)
    raw_local_world_size = getattr(facts, "local_world_size", None)
    local_world_size = (
        world_size if raw_local_world_size is None else int(raw_local_world_size)
    )
    if (
        world_size < group_size
        or world_size % group_size != 0
        or local_world_size < group_size
        or rank < 0
        or rank >= world_size
    ):
        return None

    # Require the entire replicated decode attention group to reside on one
    # physical node so all G ranks share one Host KV memfd (matching host page
    # keys / GPU page allocations) and communicate over intra-node links.
    group_base = (rank // group_size) * group_size
    group_last = group_base + group_size - 1
    if (group_base // local_world_size) != (group_last // local_world_size):
        return None

    if not dist.is_initialized():
        return None

    pm = getattr(ctx, "parallel_manager", None)
    group = getattr(pm, "decode_attn_tp_group", None)
    if group is None:
        group = getattr(pm, "attn_tp_group", None)

    if group is None:
        if group_size != world_size:
            return None
        try:
            actual_size = int(dist.get_world_size())
            group_rank = int(dist.get_rank())
        except Exception:
            return None
    else:
        try:
            actual_size = int(dist.get_world_size(group))
            group_rank = int(dist.get_rank(group))
        except Exception:
            return None

    if actual_size != group_size or not (0 <= group_rank < group_size):
        return None
    return group, group_size, group_rank


def can_use_sharded_replicated_kv_load(ctx: Any, manager: Any) -> bool:
    """Return True when sharded H2D + in-place AllGather is valid for ``ctx``."""
    if manager is None or not getattr(manager, "is_initialized", False):
        return False
    if getattr(manager, "kv_ownership", None) is not None:
        return False
    if _resolve_replicated_tp_group(ctx) is None:
        return False
    if _resolve_pool_view_pairs(ctx, manager) is None:
        return False
    return True


def plan_sharded_pool_load(
    pool: GPUPagedKVCacheManager,
    host_view: Any,
    global_sequence_ids: Sequence[int],
    *,
    group_size: int,
    group_rank: int,
    max_pages_per_sequence: Optional[Sequence[int]] = None,
) -> ShardedPoolLoadPlan:
    """Deduplicate, sort, coalesce, and shard one pool's H2D + AllGather plan."""
    if group_size <= 1:
        raise ValueError(f"group_size must be > 1, got {group_size}")
    if not (0 <= group_rank < group_size):
        raise ValueError(
            f"group_rank must be in [0, {group_size}), got {group_rank}"
        )

    ordered_ids = [int(seq_id) for seq_id in global_sequence_ids]
    if not ordered_ids:
        return ShardedPoolLoadPlan(
            unique_page_count=0,
            local_host_page_ids=(),
            local_gpu_page_ids=(),
            allgather_runs=(),
            remainder_page_count=0,
        )

    host_tables = host_view.build_page_table(ordered_ids)
    if len(host_tables) != len(ordered_ids):
        raise RuntimeError(
            "Sharded KV load: build_page_table row count mismatch: "
            f"expected {len(ordered_ids)}, got {len(host_tables)}"
        )

    if max_pages_per_sequence is not None and len(max_pages_per_sequence) != len(ordered_ids):
        raise ValueError(
            "Sharded KV load: max_pages_per_sequence length mismatch: "
            f"expected {len(ordered_ids)}, got {len(max_pages_per_sequence)}"
        )

    num_pool_pages = int(pool.config.num_pages)
    # Map every GPU page owned by ``ordered_ids`` to its Host page id (int)
    # when populated, or ``None`` when it is an unwritten future-decode
    # headroom page (``INITIAL_GPU_PAGE_BUFFER``). Keeping owned headroom in
    # the GPU-span map lets NVLink AllGather bridge inter-sequence gaps into
    # one contiguous collective (instead of 512 disjoint NCCL runs that stall
    # ``ncclGroupEnd``), while PCIe H2D still copies ONLY populated pages and
    # pages of other already-live sequences are never touched.
    gpu_to_host: Dict[int, Optional[int]] = {}
    for idx, (seq_id, host_pages) in enumerate(zip(ordered_ids, host_tables)):
        state = pool._get_sequence_state(seq_id)
        all_gpu_pages = state.pages.tolist()
        if max_pages_per_sequence is not None:
            cap = int(max_pages_per_sequence[idx])
            if cap < 0:
                raise ValueError(
                    f"Sharded KV load: negative max_pages={cap} for sequence {seq_id}"
                )
            populated_count = min(len(all_gpu_pages), cap)
        else:
            populated_count = len(all_gpu_pages)
        if populated_count > len(host_pages):
            raise RuntimeError(
                "Sharded KV load: GPU allocated page count exceeds host page "
                f"table for sequence {seq_id} "
                f"(gpu_pages={populated_count}, host_pages={len(host_pages)})"
            )
        for page_idx, gpu_page_raw in enumerate(all_gpu_pages):
            gpu_page = int(gpu_page_raw)
            if gpu_page < 0 or gpu_page >= num_pool_pages:
                raise RuntimeError(
                    f"Sharded KV load: invalid GPU page id {gpu_page} "
                    f"for sequence {seq_id} (num_pages={num_pool_pages})"
                )
            if page_idx < populated_count:
                host_page = int(host_pages[page_idx])
                if host_page < 0:
                    raise RuntimeError(
                        f"Sharded KV load: invalid host page id {host_page} "
                        f"for sequence {seq_id}"
                    )
                prev_host = gpu_to_host.get(gpu_page)
                if prev_host is not None:
                    if prev_host != host_page:
                        raise RuntimeError(
                            "Sharded KV load: conflicting host pages for shared "
                            f"GPU page {gpu_page}: {prev_host} vs {host_page}"
                        )
                    continue
                gpu_to_host[gpu_page] = host_page
            elif gpu_page not in gpu_to_host:
                gpu_to_host[gpu_page] = None

    unique_populated = sum(1 for hp in gpu_to_host.values() if hp is not None)
    if unique_populated == 0:
        return ShardedPoolLoadPlan(
            unique_page_count=0,
            local_host_page_ids=(),
            local_gpu_page_ids=(),
            allgather_runs=(),
            remainder_page_count=0,
        )

    sorted_items = sorted(gpu_to_host.items())
    raw_runs: List[Tuple[int, List[Optional[int]]]] = []
    run_start = sorted_items[0][0]
    run_hosts: List[Optional[int]] = [sorted_items[0][1]]
    prev_gpu = run_start
    for gpu_page, host_page in sorted_items[1:]:
        if gpu_page == prev_gpu + 1:
            run_hosts.append(host_page)
        else:
            raw_runs.append((run_start, run_hosts))
            run_start = gpu_page
            run_hosts = [host_page]
        prev_gpu = gpu_page
    raw_runs.append((run_start, run_hosts))

    # Trim leading/trailing pure headroom from each run so NVLink AllGather
    # only spans populated intervals (bridging owned internal gaps only).
    runs: List[Tuple[int, List[Optional[int]]]] = []
    for start, host_ids in raw_runs:
        first_pop = 0
        while first_pop < len(host_ids) and host_ids[first_pop] is None:
            first_pop += 1
        if first_pop == len(host_ids):
            continue
        last_pop = len(host_ids) - 1
        while last_pop > first_pop and host_ids[last_pop] is None:
            last_pop -= 1
        runs.append((start + first_pop, host_ids[first_pop : last_pop + 1]))

    local_host_ids: List[int] = []
    local_gpu_ids: List[int] = []
    allgather_runs: List[ContiguousAllGatherRun] = []
    remainder_total = 0

    for start, host_ids in runs:
        length = len(host_ids)
        shard_len = length // group_size
        aligned = shard_len * group_size
        rem = length - aligned
        if shard_len > 0:
            lo = group_rank * shard_len
            hi = lo + shard_len
            for offset in range(lo, hi):
                hp = host_ids[offset]
                if hp is not None:
                    local_host_ids.append(hp)
                    local_gpu_ids.append(start + offset)
            if any(hp is not None for hp in host_ids[:aligned]):
                allgather_runs.append(
                    ContiguousAllGatherRun(
                        start_gpu_page=start,
                        aligned_pages=aligned,
                        shard_len=shard_len,
                    )
                )
        if rem > 0:
            for offset in range(aligned, length):
                hp = host_ids[offset]
                if hp is not None:
                    local_host_ids.append(hp)
                    local_gpu_ids.append(start + offset)
                    remainder_total += 1

    return ShardedPoolLoadPlan(
        unique_page_count=unique_populated,
        local_host_page_ids=tuple(local_host_ids),
        local_gpu_page_ids=tuple(local_gpu_ids),
        allgather_runs=tuple(allgather_runs),
        remainder_page_count=remainder_total,
    )


def _launch_pool_h2d_load(
    pool: GPUPagedKVCacheManager,
    host_view: Any,
    plan: ShardedPoolLoadPlan,
) -> Tuple[Any, Tuple[torch.Tensor, ...]]:
    """Launch this rank's Copy-Engine H2D page transfer for one KV pool."""
    count = len(plan.local_gpu_page_ids)
    if count == 0:
        return None, ()

    host_page_ids = (
        torch.tensor(plan.local_host_page_ids, dtype=torch.int64, device="cpu")
        .unsqueeze(0)
        .contiguous()
    )
    active_page_counts = torch.tensor([count], dtype=torch.int32, device="cpu")
    gpu_indices = torch.tensor(
        plan.local_gpu_page_ids, dtype=torch.long, device="cpu"
    )
    k_ptrs = (
        torch.index_select(pool._k_page_ptr_table, dim=1, index=gpu_indices)
        .unsqueeze(1)
        .contiguous()
    )
    v_ptrs: Optional[torch.Tensor] = None
    keepalive: List[torch.Tensor] = [
        host_page_ids,
        active_page_counts,
        gpu_indices,
        k_ptrs,
    ]
    if pool.config.has_v_cache:
        v_ptrs = (
            torch.index_select(pool._v_page_ptr_table, dim=1, index=gpu_indices)
            .unsqueeze(1)
            .contiguous()
        )
        keepalive.append(v_ptrs)

    task = host_view.async_load_prefix_pages_to_device(
        host_page_ids=host_page_ids,
        active_page_counts=active_page_counts,
        k_device_ptrs=k_ptrs,
        v_device_ptrs=v_ptrs,
    )
    return task, tuple(keepalive)


_MAX_COALESCED_ALLGATHER_OPS = 256


def _allgather_sharded_pools(
    planned_pools: Sequence[Tuple[GPUPagedKVCacheManager, Any, ShardedPoolLoadPlan]],
    *,
    tp_group: Any,
    group_rank: int,
    device: torch.device,
) -> None:
    """Gather all sharded contiguous GPU page runs in-place across ``tp_group``.

    Bounds the number of ``all_gather_into_tensor`` calls queued inside any
    single ``dist._coalescing_manager`` (``ncclGroupStart`` / ``ncclGroupEnd``)
    so heavy mid-decode page fragmentation never triggers NCCL's O(N^2) group
    planner stall or internal memory blowup.
    """
    work_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    with torch.inference_mode():
        for pool, _, plan in planned_pools:
            if not plan.allgather_runs:
                continue
            k_cache, v_cache = pool.get_kv_tensors()
            caches = (k_cache,) if v_cache is None else (k_cache, v_cache)
            num_layers = int(pool.config.num_layers)
            for cache in caches:
                for run in plan.allgather_runs:
                    out_start = run.start_gpu_page
                    out_end = out_start + run.aligned_pages
                    in_start = out_start + group_rank * run.shard_len
                    in_end = in_start + run.shard_len
                    for layer_idx in range(num_layers):
                        layer_cache = cache[layer_idx]
                        out_view = (
                            layer_cache[out_start:out_end]
                            .view(torch.uint8)
                            .reshape(-1)
                        )
                        in_view = (
                            layer_cache[in_start:in_end]
                            .view(torch.uint8)
                            .reshape(-1)
                        )
                        work_items.append((out_view, in_view))

        if not work_items:
            return

        # Omit ``device`` so PyTorch's fast-path ``all_gather_single_coalesced``
        # returns its actual Work handle instead of being overwritten by a
        # trailing ``_end_coalescing(device)`` call.
        for batch_start in range(0, len(work_items), _MAX_COALESCED_ALLGATHER_OPS):
            batch = work_items[batch_start : batch_start + _MAX_COALESCED_ALLGATHER_OPS]
            with dist._coalescing_manager(
                group=tp_group, async_ops=True
            ) as coalesced:
                for out_view, in_view in batch:
                    dist.all_gather_into_tensor(
                        out_view,
                        in_view,
                        group=tp_group,
                        async_op=True,
                    )
            coalesced.wait()


def _pool_restored_bytes(
    pool: GPUPagedKVCacheManager, unique_page_count: int
) -> int:
    layout = pool._layout
    return (
        int(unique_page_count)
        * int(pool.config.num_layers)
        * (int(layout.k_page_bytes) + int(layout.v_page_bytes))
    )


def load_replicated_host_kv_sharded(
    ctx: Any,
    manager: Any,
    global_sequence_ids: Sequence[int],
    *,
    metrics: Optional[dict] = None,
    max_pages_per_sequence: Optional[Sequence[int]] = None,
) -> bool:
    """Load replicated Host KV pages using sharded H2D + in-place AllGather.

    Returns ``True`` if the sharded path handled the load, or ``False`` if the
    preconditions do not hold and the caller should execute the per-rank path.
    """
    if not can_use_sharded_replicated_kv_load(ctx, manager):
        return False

    ordered_ids = [int(seq_id) for seq_id in global_sequence_ids]
    if not ordered_ids:
        return True

    resolved_group = _resolve_replicated_tp_group(ctx)
    pool_view_pairs = _resolve_pool_view_pairs(ctx, manager)
    if resolved_group is None or pool_view_pairs is None:
        return False
    tp_group, group_size, group_rank = resolved_group

    facts = getattr(ctx, "facts", None)
    device_like = getattr(facts, "device", None)
    if device_like is None:
        device_like = pool_view_pairs[0][0].device
    device = _normalize_device(device_like)

    copy_start = time.perf_counter()

    planned_pools: List[Tuple[GPUPagedKVCacheManager, Any, ShardedPoolLoadPlan]] = []
    for pool, host_view in pool_view_pairs:
        plan = plan_sharded_pool_load(
            pool,
            host_view,
            ordered_ids,
            group_size=group_size,
            group_rank=group_rank,
            max_pages_per_sequence=max_pages_per_sequence,
        )
        planned_pools.append((pool, host_view, plan))

    launched: List[Tuple[Any, Tuple[torch.Tensor, ...]]] = []
    try:
        for pool, host_view, plan in planned_pools:
            task, keepalive = _launch_pool_h2d_load(pool, host_view, plan)
            if task is not None:
                launched.append((task, keepalive))
    except Exception:
        for task, _ in launched:
            try:
                task.wait()
            except Exception:
                logger.exception(
                    "Failed to drain earlier sharded H2D task after launch error"
                )
        raise

    wait_errors: List[Exception] = []
    for task, _ in launched:
        try:
            task.wait()
        except Exception as exc:
            wait_errors.append(exc)
    if wait_errors:
        if len(wait_errors) == 1:
            raise wait_errors[0]
        raise RuntimeError(
            f"Sharded H2D KV load failed across {len(wait_errors)} pools"
        ) from wait_errors[0]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    h2d_duration = time.perf_counter() - copy_start

    ag_start = time.perf_counter()
    _allgather_sharded_pools(
        planned_pools,
        tp_group=tp_group,
        group_rank=group_rank,
        device=device,
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ag_duration = time.perf_counter() - ag_start

    load_duration = time.perf_counter() - copy_start
    total_unique_pages = sum(plan.unique_page_count for _, _, plan in planned_pools)
    total_h2d_pages = sum(len(plan.local_gpu_page_ids) for _, _, plan in planned_pools)
    total_ag_runs = sum(len(plan.allgather_runs) for _, _, plan in planned_pools)

    if metrics is not None:
        total_bytes = sum(
            _pool_restored_bytes(pool, plan.unique_page_count)
            for pool, _, plan in planned_pools
        )
        metrics["host_kv_load"] += load_duration
        metrics["host_kv_bytes"] += total_bytes

    rank_id = int(getattr(facts, "rank", 0) or 0)
    if rank_id == 0:
        logger.info(
            "[SHARDED_HOST_KV] seqs=%d group_size=%d unique_pages=%d "
            "local_h2d_pages=%d ag_runs=%d h2d_s=%.4f ag_s=%.4f total_s=%.4f",
            len(ordered_ids),
            group_size,
            total_unique_pages,
            total_h2d_pages,
            total_ag_runs,
            h2d_duration,
            ag_duration,
            load_duration,
        )
    else:
        logger.debug(
            "Rank %s (group_rank=%d/%d): sharded Host KV load for %d sequences "
            "(unique_pages=%d, local_h2d_pages=%d, allgather_runs=%d) in %.4fs",
            rank_id,
            group_rank,
            group_size,
            len(ordered_ids),
            total_unique_pages,
            total_h2d_pages,
            total_ag_runs,
            load_duration,
        )
    return True
