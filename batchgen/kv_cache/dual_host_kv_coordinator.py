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
    "allowed_collaborators": ('batchgen.kv_cache.host_kv_mananger_config',),
}

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

import torch

from batchgen.eventlog.process import native_log_level
from batchgen.runtime.native_loader import core_engine as bg_lib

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
			if k_tensor.dtype != torch.bfloat16:
				raise ValueError("primary K must be BF16; FP8 K requires scale_tensor")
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
class DualAsyncKVTask:
	"""Composite async task that owns both primary and auxiliary KV work."""

	primary_task: Any
	aux_task: Any
	tensors: Any = None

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


def _try_set_logger_name(config, name: str) -> bool:
	"""Try to set a custom logger name on a C++ HostPagedKVConfig.

	Returns True if the field exists and was set, False otherwise.
	"""
	try:
		config.logger_name = name
		return True
	except AttributeError:
		return False


def _build_host_config_from_profile(profile, shm_name: str, num_pages: int) -> Any:
	"""Build a bg_lib.HostPagedKVConfig from a _HostKVModelProfile."""
	from batchgen.kv_cache.host_kv_mananger_config import (
		_dtype_size_bytes, apply_page_format,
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
	model_name: str, host_kv_cache_size: int,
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
		model_name: str,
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
		primary_profile, aux_profile, num_pages = _compute_dual_page_count(
			model_name, host_kv_cache_size,
		)
		return (
			_build_host_config_from_profile(primary_profile, primary_shm_name, num_pages),
			_build_host_config_from_profile(aux_profile, aux_shm_name, num_pages),
		)

	@classmethod
	def from_budget(
		cls,
		model_name: str,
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
		model_name: str,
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
		tensors=None,
		on_primary_launched: Optional[Callable[[Any], None]] = None,
	) -> DualAsyncKVTask:
		"""Launch both loads, handing off the primary before auxiliary launch.

		The callback assumes ownership of the primary task and all pointer
		keepalives so an auxiliary launch error can use the owner's bounded
		drain. Without a callback, this method drains the primary on failure.
		"""
		aux = self.require_auxiliary("async_load_layer_paged_kv_to_device_dual")
		if primary_active_page_counts.tolist() != aux_active_page_counts.tolist():
			raise RuntimeError(
				"primary/auxiliary host load page-count mismatch: "
				f"primary={primary_active_page_counts.tolist()}, "
				f"auxiliary={aux_active_page_counts.tolist()}"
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
