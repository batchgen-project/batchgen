from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": 'Model-agnostic GPU slot pool manager for per-sequence KDA recurrent attention states.',
    "state_lifetime": 'phase',
    "owned_mutable_state": (
        "KDAStateGPUManager._recurrent_state",
        "KDAStateGPUManager._conv_q",
        "KDAStateGPUManager._conv_k",
        "KDAStateGPUManager._conv_v",
        "KDAStateGPUManager._free_state_items",
        "KDAStateGPUManager._sequence_state_items",
        "KDAStateGPUManager._prepared_state_slots",
        "KDAStateGPUManager._prepared_state_slot_count",
        "KDAStateGPUManager._is_initialized",
        "KDAStateGPUManager._spec_checkpoint_workspace",
        "KDAStateGPUManager._spec_verify_owner",
    ),
    "allowed_collaborators": (
        'batchgen.kv_cache.coordinator_utils',
        'batchgen.kv_cache.gpu_paged_kv_manager',
        'batchgen.kv_cache.gpu_kv_kernels',
    ),
}

import logging
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from batchgen.kv_cache.coordinator_utils import (
    resolve_from_layer_mapping,
)
from batchgen.kv_cache.gpu_paged_kv_manager import (
    _normalize_device,
    _normalize_gpu_layer_mapping,
    _TensorStack,
)


@dataclass(frozen=True)
class KDAStateGPUConfig:
    """Geometry for the fixed-size per-sequence KDA state pool.

    Unlike the rolling compressor there is no ring: the fla kernel updates
    each sequence's recurrent + short-conv state *in place*, so a sequence
    owns exactly one slot per state item for its whole lifetime.

    ``conv_width`` is the conv KERNEL width W; the conv pools store the last
    W-1 raw inputs per slot — the ``causal_conv1d.cu`` state contract
    (per-layer view shape ``(num_state_items, conv_dim, W-1)``).
    """

    num_kda_layers: int
    num_state_items: int
    num_heads: int  # HV (number of value heads)
    head_dim: int = 128
    conv_dim: Optional[int] = None  # num_heads * head_dim; derived if None
    conv_width: int = 4  # kernel width W; pools store W-1 entries per slot
    recurrent_dtype: torch.dtype = torch.float32
    conv_dtype: torch.dtype = torch.bfloat16
    cuda_graph_max_slots: Optional[int] = None
    logical_to_physical_layer: Optional[Sequence[int]] = None
    recurrent_layout: str = "kv"

    def __post_init__(self) -> None:
        if self.recurrent_layout not in ("kv", "vk"):
            raise ValueError(f"Unknown KDA recurrent_layout {self.recurrent_layout!r}")

    def resolved_conv_dim(self) -> int:
        if self.conv_dim is not None:
            return int(self.conv_dim)
        return int(self.num_heads) * int(self.head_dim)

    def per_sequence_state_bytes(self) -> int:
        """Exact recurrent plus three short-conv pools, for one rank."""
        recurrent = (
            self.num_kda_layers * self.num_heads * self.head_dim ** 2
            * self.recurrent_dtype.itemsize
        )
        conv = (
            3 * self.num_kda_layers * self.resolved_conv_dim()
            * (self.conv_width - 1) * self.conv_dtype.itemsize
        )
        return recurrent + conv


@dataclass(frozen=True)
class KDASpecCheckpointWorkspace:
    """Setup-allocated post-token checkpoints in physical KDA layer order.

    One outstanding verify may own this workspace at a time. Its views stay
    valid until commit/abort; another verify must not overwrite them sooner.
    """

    rec_ckpts: torch.Tensor
    conv_q_ckpts: torch.Tensor
    conv_k_ckpts: torch.Tensor
    conv_v_ckpts: torch.Tensor

    def layer(self, physical_layer: int) -> Tuple[torch.Tensor, ...]:
        return tuple(t[physical_layer] for t in self.tensors())

    def tensors(self) -> Tuple[torch.Tensor, ...]:
        return (self.rec_ckpts, self.conv_q_ckpts,
                self.conv_k_ckpts, self.conv_v_ckpts)

    @property
    def capacity_tokens(self) -> int:
        return self.rec_ckpts.shape[1] * self.rec_ckpts.shape[2]

    @property
    def allocated_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.tensors())

    def for_verify(self, batch: int, width: int) -> "KDASpecCheckpointWorkspace":
        """View the fixed storage as the current batch/width, without allocating.

        Checkpoint cost depends on the product of rows and verified tokens.
        Retiling these two dimensions lets the same byte budget serve any
        admitted shape, including a wider batch at a smaller draft depth.
        """
        _spec_size(batch, "batch", 0)
        _spec_size(width, "width", 1)
        tokens = batch * width
        if tokens > self.capacity_tokens:
            raise ValueError("verify exceeds the setup-allocated checkpoint workspace")
        return KDASpecCheckpointWorkspace(*(
            t.flatten(1, 2)[:, :tokens].view(t.shape[0], batch, width, *t.shape[3:])
            for t in self.tensors()
        ))


def _spec_size(value: int, name: str, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_speculative_rows(slot_indices, accepted_counts, pool, width):
    """Validate metadata on host and row values on device, without readback.

    Active slots must be unique. Zero-accept rows may duplicate any slot or
    use -1 padding. Invalid active slots/counts fail before state is written.
    """
    for name, tensor in (("slot_indices", slot_indices),
                         ("accepted_counts", accepted_counts)):
        if tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a one-dimensional integer tensor")
        if tensor.device != pool.device:
            raise ValueError(f"{name} must be on the state device")
    if slot_indices.shape != accepted_counts.shape:
        raise ValueError("slot_indices and accepted_counts must have equal shapes")
    active = accepted_counts > 0
    torch._assert_async(
        ((accepted_counts >= 0) & (accepted_counts <= width)).all(),
        "accepted_counts outside verify width",
    )
    torch._assert_async(
        ((~active) | ((slot_indices >= 0) & (slot_indices < pool.shape[0]))).all(),
        "active state slot out of range",
    )
    rows = torch.arange(slot_indices.shape[0], device=pool.device)
    duplicates = (
        (slot_indices[:, None] == slot_indices[None, :])
        & active[:, None] & active[None, :] & (rows[:, None] != rows[None, :])
    )
    torch._assert_async(~duplicates.any(), "active state slots must be unique")


def commit_speculative_state_rows(pool, slot_indices, active, values):
    """Write only active, unique slots; inactive aliases never write back.

    The CPU implementation is a tensor oracle. CUDA uses the existing masked
    paged-copy operator with one state row per page, so there is no dynamic
    mask compaction, host readback or launch per sequence.
    """
    if pool.device.type == "cpu":
        pool.index_copy_(0, slot_indices[active].long(), values[active])
    elif pool.device.type == "cuda":
        _commit_speculative_state_rows_paged(pool, slot_indices, active, values)
    else:
        raise ValueError("speculative state commit supports only CPU or CUDA")


def _commit_speculative_state_rows_paged(pool, slot_indices, active, values):
    from batchgen.kv_cache.gpu_kv_kernels import run_paged_kv_token_update_fused

    batch = slot_indices.shape[0]
    rows = torch.arange(batch, dtype=torch.int32, device=pool.device)
    run_paged_kv_token_update_fused(
        k_cache=pool.unsqueeze(1),
        k_tokens=values.flatten(1).contiguous(),
        page_table=slot_indices.to(torch.int64).reshape(batch, 1),
        slot_indices=torch.where(active, rows, -1),
        token_indices=torch.zeros_like(rows), page_size_tokens=1,
    )


@dataclass(frozen=True)
class KDAStateGPUStats:
    num_total_state_items: int
    num_free_state_items: int
    num_used_state_items: int
    num_active_sequences: int


class KDAStateGPUManager:
    """GPU storage for per-sequence Kimi Delta Attention recurrent + conv state.

    Each active sequence owns one fixed-size state item (one slot) per KDA
    layer. The fla kernel mutates ``recurrent_state`` and the three short
    causal-conv states in place, so this manager only handles slot
    allocation, view export, free-list bookkeeping, and zero-on-alloc.

    M5.1: this manager is the canonical, CUDA-graph-ready home of the KDA
    state — the recurrent pool, the three conv pools and the persistent
    decode slot-index buffer are each allocated ONCE with a fixed address.
    ``KimiLinearKDAWrapper``'s per-layer pools are views of these tensors
    and its slot facade delegates all alloc/free/zeroing here. Per-layer
    conv views are ``(num_state_items, conv_dim, conv_width-1)`` — the
    ``causal_conv1d.cu`` layout (matching the wrapper).
    """

    manager_name = "KDAStateGPUManager"

    def __init__(
        self,
        *,
        config: KDAStateGPUConfig,
        device: Union[str, int, torch.device],
    ) -> None:
        self.config = config
        self.recurrent_layout = config.recurrent_layout
        self.device = _normalize_device(device)
        if self.config.num_kda_layers <= 0:
            raise ValueError("num_kda_layers must be > 0")
        if self.config.num_state_items <= 0:
            raise ValueError("num_state_items must be > 0")
        if self.config.num_heads <= 0:
            raise ValueError("num_heads must be > 0")
        if self.config.head_dim <= 0:
            raise ValueError("head_dim must be > 0")
        if self.config.conv_width < 2:
            raise ValueError(
                "conv_width must be >= 2 (pools store W-1 entries per slot)"
            )
        if self.config.resolved_conv_dim() <= 0:
            raise ValueError("conv_dim must be > 0")
        self._logical_to_physical_layer = _normalize_gpu_layer_mapping(
            self.config.logical_to_physical_layer,
            self.config.num_kda_layers,
        )
        self._validate_layer_mapping_isolation()
        self._reset_runtime_state()

    def _validate_layer_mapping_isolation(self) -> None:
        """Every logical KDA layer must own its own physical state row.

        Each KDA layer owns one row of the 4-D recurrent and conv pools, so two
        logical layers resolving to the same physical row share all four states.
        ``_normalize_gpu_layer_mapping`` checks range and non-emptiness but NOT
        injectivity, and a shared row cannot be distinguished from a correct run
        by any downstream assertion -- the states simply overwrite each other.

        A non-injective map is therefore a CONFIGURATION error and is refused
        here, at construction, before a single state row exists. Logging it and
        continuing (the earlier behaviour) let the corrupted-sharing run
        proceed on a line nobody reads in a serving log.

        The healthy case is one INFO line of counts. The resolved map itself can
        be hundreds of entries per rank, so it goes to DEBUG.
        """

        mapping = self._logical_to_physical_layer
        if mapping is None:
            logging.info(
                "[KDA_STATE] identity layer map over %d KDA layers "
                "(each layer owns its own state row)",
                self.config.num_kda_layers,
            )
            return
        physical = [int(row) for row in mapping if int(row) >= 0]
        duplicates = sorted(
            {row for row in physical if physical.count(row) > 1}
        )
        if duplicates:
            raise ValueError(
                f"KDA state layer map is NOT injective: physical rows "
                f"{duplicates} are each claimed by more than one logical KDA "
                f"layer, so those layers would share one recurrent and conv "
                f"state. Map: {list(mapping)}"
            )
        logging.info(
            "[KDA_STATE] layer map resolved over %d KDA layers: %d mapped to "
            "their own row, %d unmapped",
            self.config.num_kda_layers,
            len(physical),
            len(mapping) - len(physical),
        )
        logging.debug(
            "[KDA_STATE] layer map logical->physical %s", list(mapping)
        )

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------
    def initialize(self, arena=None) -> None:
        if self._is_initialized:
            return
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)
        cfg = self.config
        conv_dim = cfg.resolved_conv_dim()

        def backing(shape, dtype):
            if arena is None:
                return torch.zeros(shape, dtype=dtype, device=self.device)
            tensor = arena.carve(shape, dtype)
            tensor[:, 0].zero_()
            return tensor

        slots = (cfg.num_kda_layers, cfg.num_state_items + 1)
        self._recurrent_state_backing = backing(
            (*slots, cfg.num_heads, cfg.head_dim, cfg.head_dim), cfg.recurrent_dtype,
        )
        self._recurrent_state = self._recurrent_state_backing[:, 1:]
        channels, history = 3 * conv_dim, cfg.conv_width - 1
        if self.recurrent_layout == "vk":
            self._conv_qkv_backing = backing(
                (*slots, history, channels), cfg.conv_dtype,
            ).transpose(2, 3)
        else:
            self._conv_qkv_backing = backing((*slots, channels, history), cfg.conv_dtype)
        # The public slot numbers start at zero. The reserved row is reachable
        # only through the combined pools used by null-aware kernels.
        live_conv = self._conv_qkv_backing[:, 1:]
        self._conv_q, self._conv_k, self._conv_v = live_conv.split(conv_dim, dim=2)
        self._free_state_items = _TensorStack(cfg.num_state_items)
        self._ensure_prepared_state_slot_buffer()
        self._is_initialized = True

    def reset_after_remap(self) -> None:
        """Discard refill scratch. Live slots are zeroed on allocation."""
        self._ensure_initialized()
        if self._sequence_state_items:
            raise RuntimeError("Cannot reset live KDA sequence state after remap")
        self._free_state_items = _TensorStack(self.config.num_state_items)
        if self._prepared_state_slot_count:
            self._write_prepared_state_slots(())
        self._prepared_state_slots_last = None
        self._prepared_binding = None
        self._recurrent_state_backing[:, 0].zero_()
        self._conv_qkv_backing[:, 0].zero_()


    def destroy(self, *, empty_cuda_cache: bool = False) -> None:
        if not self._is_initialized:
            return
        self._reset_runtime_state()
        if empty_cuda_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # slot allocation / free
    # ------------------------------------------------------------------
    def allocate_state_item(
        self, sequence_id: int, *, zero_state: bool = True
    ) -> int:
        self._ensure_initialized()
        return self._ensure_state_item(int(sequence_id), zero_state=zero_state)

    def allocate_state_items_for_sequences(
        self, sequence_ids: Sequence[int]
    ) -> dict[int, int]:
        self._ensure_initialized()
        return {
            int(seq_id): self._ensure_state_item(int(seq_id))
            for seq_id in sequence_ids
        }

    def allocate_slots_without_zero(
        self, sequence_ids: Sequence[int]
    ) -> dict[int, int]:
        """Bind free slots for full-slot overwrite (e.g. decode H2D restore).

        Skips zeroing recurrent and conv pools because the caller immediately
        overwrites 100% of every allocated slot. Auxiliary ``_block_reps`` rows
        (if present) are still zeroed since H2D restore does not write them.
        Atomic on slot exhaustion: either every requested sequence gets a slot
        or none are taken.
        """
        self._ensure_initialized()
        ordered_sids = [int(seq_id) for seq_id in sequence_ids]
        new_sids: list[int] = []
        seen_new: set[int] = set()
        for sid in ordered_sids:
            if sid not in self._sequence_state_items and sid not in seen_new:
                new_sids.append(sid)
                seen_new.add(sid)
        if new_sids:
            if self._free_state_items.size < len(new_sids):
                raise RuntimeError("Insufficient free KDA state items")
            popped = self._free_state_items.pop(len(new_sids)).tolist()
            # _TensorStack.pop(n) returns slots in pop order (top of stack first),
            # matching sequential allocate_state_item() calls.
            new_slots = [int(slot) for slot in popped]
            for sid, slot in zip(new_sids, new_slots):
                self._sequence_state_items[sid] = slot
            block_reps = getattr(self, "_block_reps", None)
            if block_reps is not None:
                idx = self._slot_index_tensor_async(new_slots)
                block_reps.index_fill_(0, idx, 0)
        return {sid: self._sequence_state_items[sid] for sid in ordered_sids}

    def release_sequence_states(self, sequence_ids: Sequence[int]) -> None:
        self._ensure_initialized()
        reclaimed: list[int] = []
        for seq_id in [int(seq_id) for seq_id in sequence_ids]:
            state_item_id = self._sequence_state_items.pop(seq_id, None)
            if state_item_id is not None:
                reclaimed.append(state_item_id)
        if reclaimed:
            self._free_state_items.push(reclaimed)
            self._state_slot_epoch += 1

    def reset_state_items(self, state_item_ids: Sequence[int]) -> None:
        """Zero recurrent + conv (+ aux, if present) state for the slots."""
        self._ensure_initialized()
        slots = [int(s) for s in state_item_ids]
        if not slots:
            return
        for slot in slots:
            if slot < 0 or slot >= self.config.num_state_items:
                raise IndexError(f"state item id {slot} out of range")
        idx = self._slot_index_tensor_async(slots)
        # index_fill_ over the state-item dim (dim=1) for every layer at once.
        self._recurrent_state.index_fill_(1, idx, 0)
        self._conv_qkv_backing[:, 1:].index_fill_(1, idx, 0)
        # Per-slot auxiliary rows (block_reps on branches that carry them)
        # are zeroed too so the F4 zero-on-alloc covers every pool.
        block_reps = getattr(self, "_block_reps", None)
        if block_reps is not None:
            block_reps.index_fill_(0, idx, 0)

    # ------------------------------------------------------------------
    # view export
    # ------------------------------------------------------------------
    def get_layer_recurrent_view(self, logical_layer: int) -> torch.Tensor:
        """Recurrent state view [num_state_items, HV, head_dim, head_dim]."""
        self._ensure_initialized()
        physical = self.resolve_physical_layer(logical_layer)
        return self._recurrent_state[physical]

    def get_layer_conv_views(
        self, logical_layer: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Conv views (q, k, v), each [num_state_items, conv_dim, width-1]."""
        self._ensure_initialized()
        physical = self.resolve_physical_layer(logical_layer)
        return (
            self._conv_q[physical],
            self._conv_k[physical],
            self._conv_v[physical],
        )

    def get_layer_pools_with_null(self, logical_layer: int):
        """Combined convolution and recurrent pools including reserved row 0."""
        self._ensure_initialized()
        physical = self.resolve_physical_layer(logical_layer)
        return self._conv_qkv_backing[physical], self._recurrent_state_backing[physical]

    def get_recurrent_tensors(self) -> torch.Tensor:
        self._ensure_initialized()
        return self._recurrent_state

    def get_conv_tensors(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._ensure_initialized()
        return (self._conv_q, self._conv_k, self._conv_v)

    def per_sequence_state_bytes(self) -> int:
        return self.config.per_sequence_state_bytes()

    def select_speculative_kda_tier(
        self, batch_size: int, verify_width: int, *, checkpoint_budget_bytes: int
    ) -> str:
        """Select by the exact checkpoint payload bytes, without allocating."""
        _spec_size(batch_size, "batch_size", 0)
        _spec_size(verify_width, "verify_width", 1)
        _spec_size(checkpoint_budget_bytes, "checkpoint_budget_bytes", 0)
        needed = batch_size * verify_width * self.per_sequence_state_bytes()
        # A zero budget disables checkpointing for every rank, including an empty one.
        return "checkpoint" if checkpoint_budget_bytes > 0 and needed <= checkpoint_budget_bytes else "readonly_recompute"

    def allocate_spec_checkpoint_workspace(
        self, max_batch: int, max_verify_width: int
    ) -> KDASpecCheckpointWorkspace:
        """Setup only; retain addresses on repeat calls with the same capacity.

        Capacity changes require destroy/initialize, so a captured graph cannot
        silently retain an obsolete allocation. Verify never allocates a
        checkpoint tensor.
        """
        self._ensure_initialized()
        _spec_size(max_batch, "max_batch", 0)
        _spec_size(max_verify_width, "max_verify_width", 1)
        existing = self._spec_checkpoint_workspace
        if existing is not None:
            if existing.rec_ckpts.shape[1:3] != (max_batch, max_verify_width):
                raise ValueError("reset the manager before changing checkpoint capacity")
            return existing
        cfg = self.config
        prefix = (cfg.num_kda_layers, max_batch, max_verify_width)
        rec = torch.empty(
            (*prefix, cfg.num_heads, cfg.head_dim, cfg.head_dim),
            dtype=cfg.recurrent_dtype, device=self.device,
        )
        conv_shape = (*prefix, cfg.resolved_conv_dim(), cfg.conv_width - 1)
        conv = tuple(torch.empty(conv_shape, dtype=cfg.conv_dtype, device=self.device)
                     for _ in range(3))
        self._spec_checkpoint_workspace = KDASpecCheckpointWorkspace(rec, *conv)
        self._prewarm_speculative_commit()
        return self._spec_checkpoint_workspace

    def _prewarm_speculative_commit(self) -> None:
        """Compile the masked copy before readiness, with no live-state writes.

        Triton specializes integer arguments on one and divisibility by 16.
        Cover those launch-size classes; state strides and dtypes are fixed.
        """
        if self.device.type != "cuda":
            return
        for pool in (self._recurrent_state, self._conv_q):
            flat = pool.flatten(0, 1)
            for batch in (1, 2, 16):
                slots = torch.zeros(batch, dtype=torch.int64, device=self.device)
                active = torch.zeros(batch, dtype=torch.bool, device=self.device)
                values = flat[:1].expand(batch, *flat.shape[1:]).contiguous()
                _commit_speculative_state_rows_paged(flat, slots, active, values)

    def get_spec_checkpoint_workspace(self) -> KDASpecCheckpointWorkspace:
        self._ensure_initialized()
        if self._spec_checkpoint_workspace is None:
            raise RuntimeError("allocate the speculative checkpoint workspace at setup")
        return self._spec_checkpoint_workspace

    def begin_speculative_verify(self, owner: object) -> None:
        """Lease live-state provenance and scratch across model interfaces."""
        self._ensure_initialized()
        if owner is None:
            raise ValueError("a speculative transaction must have an owner")
        if self._spec_verify_owner is not None:
            raise RuntimeError("commit or abort the outstanding verify on this state manager")
        self._spec_verify_owner = owner

    def end_speculative_verify(self, owner: object) -> None:
        self.require_speculative_verify_owner(owner)
        self._spec_verify_owner = None

    def require_speculative_verify_owner(self, owner: object) -> None:
        if self._spec_verify_owner is not owner:
            raise RuntimeError("speculative transaction no longer owns this state manager")

    @torch.no_grad()
    def commit_from_checkpoints(
        self, slot_indices: torch.Tensor, accepted_counts: torch.Tensor,
        rec_ckpts: torch.Tensor, conv_q_ckpts: torch.Tensor,
        conv_k_ckpts: torch.Tensor, conv_v_ckpts: torch.Tensor,
    ) -> None:
        """Commit post-token checkpoints, in physical layer order.

        Pass slices narrowed to the actual verify width, not the workspace's
        capacity. Counts are device tensors in [0, width], including the
        bonus token when it was verified. Zero counts preserve all live bits.
        """
        self._ensure_initialized()
        pools = (self._recurrent_state, self._conv_q, self._conv_k, self._conv_v)
        checkpoints = (rec_ckpts, conv_q_ckpts, conv_k_ckpts, conv_v_ckpts)
        batch = slot_indices.shape[0]
        if rec_ckpts.ndim != 6 or rec_ckpts.shape[2] < 1:
            raise ValueError("recurrent checkpoints must be [layers, batch, width, H, D, D]")
        width = rec_ckpts.shape[2]
        # Validate the complete transaction before touching any layer/pool.
        for pool, ckpt in zip(pools, checkpoints):
            if (ckpt.ndim != pool.ndim + 1 or ckpt.shape[0] != pool.shape[0]
                    or ckpt.shape[1] < batch or ckpt.shape[2] != width
                    or ckpt.shape[3:] != pool.shape[2:]
                    or ckpt.dtype != pool.dtype or ckpt.device != pool.device):
                raise ValueError("checkpoint geometry, dtype or device does not match state")
        validate_speculative_rows(slot_indices, accepted_counts, pools[0][0], width)
        positions = (accepted_counts.to(torch.long) - 1).clamp(0, width - 1)
        rows = torch.arange(batch, device=self.device)
        for pool, ckpt in zip(pools, checkpoints):
            selected = ckpt[:, rows, positions]
            layers = torch.arange(pool.shape[0], device=self.device)[:, None]
            slots = slot_indices[None, :] + layers * pool.shape[1]
            active = (accepted_counts > 0).expand(pool.shape[0], batch)
            commit_speculative_state_rows(
                pool.flatten(0, 1), slots.flatten(), active.flatten(), selected.flatten(0, 1)
            )

    @torch.no_grad()
    def commit_readonly_advance(
        self, slot_indices: torch.Tensor, accepted_counts: torch.Tensor,
        verify_inputs_per_layer, advance_fn,
    ) -> None:
        """Advance every physical layer through the injected model operator.

        ``verify_inputs_per_layer`` is a sequence in physical pool order;
        each entry exposes ``verify_width``. ``advance_fn`` receives the four
        live layer views, slot_indices, accepted_counts, and the saved entry.
        Model math is injected here; this storage module never imports it.
        """
        self._ensure_initialized()
        if len(verify_inputs_per_layer) != self.config.num_kda_layers:
            raise ValueError("saved verify inputs must cover every physical KDA layer")
        widths = tuple(inputs.verify_width for inputs in verify_inputs_per_layer)
        if not widths or widths[0] < 1 or any(w != widths[0] for w in widths):
            raise ValueError("saved verify inputs must have one positive verify width")
        validate_speculative_rows(
            slot_indices, accepted_counts, self._recurrent_state[0], widths[0]
        )
        for physical, inputs in enumerate(verify_inputs_per_layer):
            advance_fn(
                self._recurrent_state[physical], self._conv_q[physical],
                self._conv_k[physical], self._conv_v[physical],
                slot_indices, accepted_counts, inputs,
            )


    def get_conv_qkv_tensor(self) -> torch.Tensor:
        """Combined live convolution rows [layers, slots, 3 * channels, history]."""
        self._ensure_initialized()
        return self._conv_qkv_backing[:, 1:]

    # ------------------------------------------------------------------
    # decode-step slot preparation (CUDA graph static buffer)
    # ------------------------------------------------------------------
    def prepare_decode_step(
        self, sequence_ids: Sequence[int], *, live_count: Optional[int] = None,
    ) -> torch.Tensor:
        """Fill the static slot-index buffer with each sequence's slot.

        The first live_count rows select live slots. Trailing graph scratch
        rows map to zero in the one-based buffer.
        Returns a view of the zero-based slot buffer.
        """
        self._ensure_initialized()
        ids = tuple(int(seq_id) for seq_id in sequence_ids)
        slots = tuple(
            self._get_sequence_state_item(int(seq_id))
            for seq_id in ids
        )
        # Bindings are host-owned. Comparing both identities and slots catches
        # reorder, retirement and slot reuse without inspecting device tensors.
        binding = (ids, slots, self._state_slot_epoch, live_count)
        if binding != self._prepared_binding:
            self._write_prepared_state_slots(slots, live_count=live_count)
            self._prepared_binding = binding
            self._prepared_state_slot_view = self._prepared_state_slots[:len(slots)]
        return self._prepared_state_slot_view

    def get_prepared_state_slots(self) -> torch.Tensor:
        self._ensure_initialized()
        return self._prepared_state_slot_view

    def get_prepared_state_slots_plus1(self) -> torch.Tensor:
        self._ensure_initialized()
        return self._prepared_state_slots_plus1[: self._prepared_state_slot_count]

    # ------------------------------------------------------------------
    # sequence -> slot lookup
    # ------------------------------------------------------------------
    @property
    def sequence_state_items(self) -> dict[int, int]:
        return dict(self._sequence_state_items)

    def get_sequence_state_item(self, sequence_id: int) -> int:
        self._ensure_initialized()
        return self._get_sequence_state_item(int(sequence_id))

    def has_sequence_state_item(self, sequence_id: int) -> bool:
        self._ensure_initialized()
        return int(sequence_id) in self._sequence_state_items

    def get_stats(self) -> KDAStateGPUStats:
        self._ensure_initialized()
        used = self.config.num_state_items - self._free_state_items.size
        return KDAStateGPUStats(
            num_total_state_items=self.config.num_state_items,
            num_free_state_items=self._free_state_items.size,
            num_used_state_items=used,
            num_active_sequences=len(self._sequence_state_items),
        )

    # ------------------------------------------------------------------
    # layer mapping
    # ------------------------------------------------------------------
    @property
    def uses_logical_layer_mapping(self) -> bool:
        return self._logical_to_physical_layer is not None

    def resolve_physical_layer(self, logical_layer_id: int) -> int:
        logical_layer_id = int(logical_layer_id)
        if logical_layer_id < 0:
            raise IndexError("logical layer id must be >= 0")
        if self._logical_to_physical_layer is None:
            if logical_layer_id >= self.config.num_kda_layers:
                raise IndexError(
                    f"layer_idx {logical_layer_id} out of range"
                )
            return logical_layer_id
        return resolve_from_layer_mapping(
            "GPU KDA state",
            "state",
            self._logical_to_physical_layer,
            logical_layer_id,
        )

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _reset_runtime_state(self) -> None:
        self._is_initialized = False
        self._recurrent_state_backing: Optional[torch.Tensor] = None
        self._conv_qkv_backing: Optional[torch.Tensor] = None
        self._recurrent_state: Optional[torch.Tensor] = None
        self._conv_q: Optional[torch.Tensor] = None
        self._conv_k: Optional[torch.Tensor] = None
        self._conv_v: Optional[torch.Tensor] = None
        self._free_state_items: Optional[_TensorStack] = None
        self._sequence_state_items: dict[int, int] = {}
        self._prepared_state_slots: Optional[torch.Tensor] = None
        self._prepared_state_slots_plus1: Optional[torch.Tensor] = None
        self._prepared_state_slots_host: Optional[torch.Tensor] = None
        self._prepared_state_slots_last: Optional[Tuple[Tuple[int, ...], int]] = None
        self._prepared_state_slot_count = 0
        self._prepared_binding = None
        self._prepared_state_slot_view = None
        self._state_slot_epoch = 0
        self._spec_checkpoint_workspace: Optional[KDASpecCheckpointWorkspace] = None
        self._spec_verify_owner: Optional[object] = None
        self._block_reps_idx_pinned_ring: List[Optional[torch.Tensor]] = [None, None]
        self._block_reps_idx_ring_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._block_reps_idx_ring_slot: int = 0
        self._block_reps_idx_device_buf: Optional[torch.Tensor] = None

    def _slot_index_tensor_async(self, slots: Sequence[int]) -> torch.Tensor:
        """Stage int64 slot indices via a 2-slot pinned ring with async H2D."""
        num_slots = len(slots)
        if self.device.type != "cuda" or num_slots == 0:
            return torch.as_tensor(slots, dtype=torch.long, device=self.device)
        write_slot = self._block_reps_idx_ring_slot
        prior_ev = self._block_reps_idx_ring_events[write_slot]
        if prior_ev is not None:
            prior_ev.synchronize()
        host_buf = self._block_reps_idx_pinned_ring[write_slot]
        if host_buf is None or int(host_buf.numel()) < num_slots:
            cur = 0 if host_buf is None else int(host_buf.numel())
            cap = max(num_slots, cur * 2, 256)
            with torch.inference_mode(False):
                host_buf = torch.empty((cap,), dtype=torch.int64, pin_memory=True)
            self._block_reps_idx_pinned_ring[write_slot] = host_buf
            self._block_reps_idx_ring_events[write_slot] = None
        dev_buf = self._block_reps_idx_device_buf
        if dev_buf is None or int(dev_buf.numel()) < num_slots:
            cur = 0 if dev_buf is None else int(dev_buf.numel())
            cap = max(num_slots, cur * 2, 256)
            with torch.inference_mode(False):
                dev_buf = torch.empty((cap,), dtype=torch.int64, device=self.device)
            self._block_reps_idx_device_buf = dev_buf
        host_buf.numpy()[:num_slots] = np.asarray(slots, dtype=np.int64)
        idx_view = dev_buf[:num_slots]
        with torch.inference_mode(False):
            idx_view.copy_(host_buf[:num_slots], non_blocking=True)
        ev = self._block_reps_idx_ring_events[write_slot]
        if ev is None:
            ev = torch.cuda.Event()
            self._block_reps_idx_ring_events[write_slot] = ev
        ev.record()
        self._block_reps_idx_ring_slot = 1 - write_slot
        return idx_view

    def _ensure_initialized(self) -> None:
        if not self._is_initialized:
            raise RuntimeError(
                "KDAStateGPUManager.initialize must be called before use"
            )

    def _ensure_state_item(
        self, sequence_id: int, *, zero_state: bool = True
    ) -> int:
        state_item_id = self._sequence_state_items.get(sequence_id)
        if state_item_id is not None:
            return state_item_id
        if self._free_state_items.size <= 0:
            raise RuntimeError("Insufficient free KDA state items")
        state_item = self._free_state_items.pop(1)
        try:
            state_item_id = int(state_item[0].item())
            if zero_state:
                # Recycled slots must be zero across all layers before publication.
                self.reset_state_items([state_item_id])
            else:
                block_reps = getattr(self, "_block_reps", None)
                if block_reps is not None:
                    idx = self._slot_index_tensor_async([state_item_id])
                    block_reps.index_fill_(0, idx, 0)
        except BaseException:
            self._free_state_items.push(state_item)
            raise
        self._sequence_state_items[sequence_id] = state_item_id
        self._state_slot_epoch += 1
        return state_item_id

    def _get_sequence_state_item(self, sequence_id: int) -> int:
        state_item_id = self._sequence_state_items.get(int(sequence_id))
        if state_item_id is None:
            raise KeyError(
                f"Sequence {sequence_id} has no KDA state item"
            )
        return state_item_id

    def _ensure_prepared_state_slot_buffer(self) -> torch.Tensor:
        if self._prepared_state_slots is None:
            max_slots = self.config.cuda_graph_max_slots
            if max_slots is None:
                max_slots = 1024
            # Allocate persistent mutable staging buffers outside inference_mode
            # so later in-place updates work whether the caller is inside or
            # outside torch.inference_mode() (e.g. prewarm vs graph capture).
            with torch.inference_mode(False):
                self._prepared_state_slots = torch.full(
                    (int(max_slots),), -1, dtype=torch.int32, device=self.device
                )
                self._prepared_state_slots_plus1 = torch.zeros_like(
                    self._prepared_state_slots
                )
            self._prepared_state_slot_view = self._prepared_state_slots[:0]
        return self._prepared_state_slots

    def _write_prepared_state_slots(
        self, slots: Sequence[int], *, live_count: Optional[int] = None,
    ) -> None:
        buffer = self._ensure_prepared_state_slot_buffer()
        count = len(slots)
        if count > int(buffer.numel()):
            raise ValueError(
                "prepare_decode_step batch exceeds prepared state-slot buffer"
            )
        slots_tuple = tuple(int(s) for s in slots)
        if live_count is None:
            live_count = count
        if not 0 <= live_count <= count:
            raise ValueError("live_count outside prepared batch")
        if (slots_tuple, live_count) == self._prepared_state_slots_last:
            return
        live_slots = [slot for slot in slots_tuple[:live_count] if slot >= 0]
        if len(set(live_slots)) != len(live_slots):
            raise ValueError("live KDA decode rows must own distinct state slots")
        if count:
            if self.device.type == "cuda":
                if (
                    self._prepared_state_slots_host is None
                    or int(self._prepared_state_slots_host.numel()) < int(buffer.numel())
                ):
                    with torch.inference_mode(False):
                        self._prepared_state_slots_host = torch.empty(
                            (int(buffer.numel()),), dtype=torch.int32, pin_memory=True
                        )
                host_slice = self._prepared_state_slots_host[:count]
                host_slice.copy_(torch.tensor(slots_tuple, dtype=torch.int32))
                buffer[:count].copy_(host_slice, non_blocking=True)
            else:
                buffer[:count].copy_(
                    torch.as_tensor(slots_tuple, dtype=torch.int32, device=self.device)
                )
        previous_count = self._prepared_state_slot_count
        if previous_count > count:
            buffer[count:previous_count].fill_(-1)
        shifted = self._prepared_state_slots_plus1
        if live_count:
            torch.add(buffer[:live_count], 1, out=shifted[:live_count])
        # Legacy graph padding points at the shared scratch slot. Null-aware
        # kernels must never update it, even when the entire bucket is padding.
        shifted[live_count:max(count, previous_count)].zero_()
        self._prepared_state_slot_count = count
        self._prepared_state_slot_view = buffer[:count]
        self._prepared_state_slots_last = (slots_tuple, live_count)


__all__ = [
    "KDAStateGPUConfig",
    "KDAStateGPUManager",
    "KDAStateGPUStats",
    "KDASpecCheckpointWorkspace",
]
