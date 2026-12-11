"""Admission-sized per-sequence draft KV with device-resident lengths.

Logical lengths are device int64 tensors and never cross to the host: no
method calls item/tolist/cpu/numpy/synchronize or converts a tensor to a
Python scalar, including for validation. Structural validation (shapes,
dtypes, devices, Python-int sequence ids) raises eagerly before any mutation;
value validation (counts, capacity, rollback bounds) uses torch._assert_async,
which raises immediately on CPU tensors and traps the stream on CUDA.

Logical lengths, not raw tail contents, define validity. Rollback changes only
cursors; reads mask stale storage and later appends overwrite from the cursor.
GQA uses admission-sized packed token slabs; MLA uses fixed ring slabs. All
hot-path tensor operations batch rows, with shapes derived from host geometry.
Allocation/repacking happens only at retired membership boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import accumulate
from typing import Any, Mapping, Sequence

import torch

MODULE_CONTRACT = {
    "purpose": "Own fixed-capacity per-sequence draft KV device buffers with device-only logical lengths, append, rollback and eviction.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DraftKVCacheStore._records", "DraftKVCacheStore._k", "DraftKVCacheStore._v",
        "DraftKVCacheStore._lengths", "MLADraftKVCacheStore._records",
        "MLADraftKVCacheStore._latent", "MLADraftKVCacheStore._rope",
        "MLADraftKVCacheStore._ends", "MLADraftKVCacheStore._floors",
        "DraftKVCacheStore._slots", "DraftKVCacheStore._selections",
        "MLADraftKVCacheStore._slots", "MLADraftKVCacheStore._selections",
    ),
    "allowed_collaborators": (),
}


@dataclass(frozen=True)
class DraftKVSlice:
    """Padded [B, max_tokens, N, D] K/V plus device int64 [B] logical lengths.

    Store slices zero invalid positions on read; raw storage may contain stale KV.
    """

    k: torch.Tensor
    v: torch.Tensor
    lengths: torch.Tensor

    @property
    def mask(self) -> torch.Tensor:
        """Bool [B, max_tokens]; True marks logically valid token positions."""
        positions = torch.arange(
            self.k.shape[1], dtype=torch.int64, device=self.lengths.device
        )
        return positions[None, :] < self.lengths[:, None]

    def __len__(self):
        return self.k.shape[0]

    def __getitem__(self, index):
        if isinstance(index, int):
            if not -len(self) <= index < len(self):
                raise IndexError(index)
            index %= len(self)
            index = slice(index, index + 1)
        return DraftKVSlice(self.k[index], self.v[index], self.lengths[index])


@dataclass
class _SequenceRecord:
    k: torch.Tensor  # [num_layers, max_tokens, N, D]
    v: torch.Tensor  # [num_layers, max_tokens, N, D]
    lengths: torch.Tensor  # [num_layers] int64 logical length per layer


def _checked_seq_ids(seq_ids: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(seq_ids)
    if set(map(type, ids)) - {int}:
        raise TypeError("sequence ids must be plain Python ints")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sequence ids in one call")
    return ids


@dataclass
class _BatchSelection:
    """Cached device indexing for a host-known cohort; no length readback."""

    slots: torch.Tensor
    offsets: torch.Tensor
    capacities: torch.Tensor
    host_capacities: tuple[int, ...]
    writes: dict = field(default_factory=dict)

    @property
    def width(self):
        return max(self.host_capacities, default=0)

    def write_lanes(self, width):
        # Each row contributes min(S, capacity) DISTINCT destinations. Building
        # the ragged lane index needs only admission metadata, never GPU values.
        if width not in self.writes:
            sizes = tuple(map(lambda n: min(width, n), self.host_capacities))
            with torch.inference_mode(False):
                device = self.slots.device
                sizes_device = torch.tensor(sizes, dtype=torch.int64).to(device, non_blocking=True)
                rows = torch.repeat_interleave(torch.arange(len(sizes), device=device),
                                               sizes_device, output_size=sum(sizes))
                starts = sizes_device.cumsum(0) - sizes_device
                lanes = torch.arange(sum(sizes), device=device) - starts.index_select(0, rows)
                self.writes[width] = rows, lanes
        return self.writes[width]


class _SlottedCache:
    """Host membership maps to cached device row indices, shared by both stores."""

    def _selection(self, ids):
        if ids not in self._selections:
            slots = tuple(map(self._slots.__getitem__, ids))
            capacities = tuple(map(self._row_capacities.__getitem__, ids))
            with torch.inference_mode(False):
                rows = torch.tensor(slots, dtype=torch.int64).to(self._geometry[-1], non_blocking=True)
                self._selections[ids] = _BatchSelection(
                    rows, self._offsets.index_select(0, rows),
                    self._capacities.index_select(0, rows), capacities)
        return self._selections[ids]


class DraftKVCacheStore(_SlottedCache):
    """Per-sequence draft KV records keyed on Python int sequence ids.

    The maximum capacity is fixed at max_tokens per sequence per layer.
    Admission buffers can grow through prepare_rows at retired boundaries;
    append and rollback never change their capacity.
    Geometry (layers, heads, head_dim, dtype, device) is fixed by the first
    allocate call, including an empty one, and every later call must match it
    exactly. Batch methods accept any subset of allocated ids in any order.
    """

    def __init__(self, max_tokens: int = 4096) -> None:
        if type(max_tokens) is not int or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self._max_tokens = max_tokens
        self._records: dict[int, _SequenceRecord] = {}
        self._slots = {}
        self._selections = {}
        self._k = self._v = self._lengths = None
        self._offsets = self._capacities = None
        self._reserved = False
        self._row_capacities = {}
        self._capacity = None
        self._token_budget = None
        self._geometry: (
            tuple[int, int, int, torch.dtype, torch.device] | None
        ) = None
        self._positions: torch.Tensor | None = (
            None  # [max_tokens] int64, cached
        )

    def reserve(self, capacity, num_layers, num_kv_heads, head_dim, dtype, device):
        """Fix geometry/row limits; sequence pages are provisioned at admission.

        No max_rows * max_tokens allocation is made. The serving planner charges
        private KV per target-pool token and supplies each admitted row's actual
        page-rounded capacity through prepare_rows.
        """
        if self._records or self._reserved or type(capacity) is not int or capacity < 1:
            raise ValueError("draft capacity can be reserved once before admission")
        self.allocate((), num_layers, num_kv_heads, head_dim, dtype, device)
        self._capacity = capacity
        self._reserved = True

    def prepare_rows(self, capacities, *, token_budget=None):
        """Provision admission at a retired boundary, preserving surviving rows."""
        if not self._records.keys() <= capacities.keys():
            raise RuntimeError("evict removed draft rows before reprovisioning")
        if self._capacity is not None and len(capacities) > self._capacity:
            raise ValueError("draft admission exceeds reserved row count")
        if token_budget is not None and sum(capacities.values()) > token_budget:
            raise ValueError("draft admission exceeds the jointly planned token budget")
        if any(type(n) is not int or not 0 < n <= self._max_tokens for n in capacities.values()):
            raise ValueError("draft row capacity must fit the model context")
        if any(capacities[sid] < rec.k.shape[1] for sid, rec in self._records.items()):
            raise ValueError("cannot shrink a resident draft row")
        self._repack(capacities)
        self._token_budget = token_budget

    def slice_rows(self, seq_ids, layer_idx=0):
        """Gather one padded batch from the packed slab, masking logical tails."""
        ids = _checked_seq_ids(seq_ids)
        layers, heads, dim, dtype, device = self._require_geometry()
        self._check_layer(layer_idx, layers)
        self._require_known(ids)
        if not ids:
            shape = (0, self._max_tokens, heads, dim)
            return DraftKVSlice(torch.empty(shape, dtype=dtype, device=device),
                                torch.empty(shape, dtype=dtype, device=device),
                                torch.empty(0, dtype=torch.int64, device=device))
        selected = self._selection(ids)
        lengths = self._lengths[layer_idx].index_select(0, selected.slots)
        positions = self._positions[:selected.width][None, :]
        indices = selected.offsets[:, None] + positions.remainder(selected.capacities[:, None])
        valid = (positions < lengths[:, None])[..., None, None]
        shape = (len(ids), selected.width, heads, dim)
        k = self._k[layer_idx].index_select(0, indices.flatten()).reshape(shape)
        v = self._v[layer_idx].index_select(0, indices.flatten()).reshape(shape)
        return DraftKVSlice(torch.where(valid, k, 0), torch.where(valid, v, 0), lengths)

    @property
    def reserved_bytes(self):
        tensors = (self._k, self._v, self._lengths, self._offsets, self._capacities, self._positions)
        return sum(t.numel() * t.element_size() for t in tensors if t is not None)

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def _require_geometry(
        self,
    ) -> tuple[int, int, int, torch.dtype, torch.device]:
        if self._geometry is None:
            raise RuntimeError("store has no geometry; call allocate first")
        return self._geometry

    def _require_known(self, ids: tuple[int, ...]) -> None:
        missing = set(ids).difference(self._records)
        if missing:
            raise KeyError(f"unknown sequence ids: {missing}")

    def _check_layer(self, layer_idx: int, num_layers: int) -> None:
        if type(layer_idx) is not int or not 0 <= layer_idx < num_layers:
            raise ValueError(
                f"layer_idx must be an int in [0, {num_layers}), got {layer_idx!r}"
            )

    def allocate(
        self,
        seq_ids: Sequence[int],
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
    ) -> None:
        """Create zero-length records; an empty seq_ids still fixes geometry."""
        ids = _checked_seq_ids(seq_ids)
        for name, value in (
            ("num_layers", num_layers),
            ("num_kv_heads", num_kv_heads),
            ("head_dim", head_dim),
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(dtype, torch.dtype):
            raise TypeError("dtype must be a torch.dtype")
        dev = torch.device(device)
        geometry = (num_layers, num_kv_heads, head_dim, dtype, dev)
        if self._geometry is not None and geometry != self._geometry:
            raise ValueError(
                f"allocate geometry {geometry} does not match the store's "
                f"fixed geometry {self._geometry}"
            )
        already = [sid for sid in ids if sid in self._records]
        if already:
            raise ValueError(f"sequence ids already allocated: {already}")
        if self._geometry is None:
            self._geometry = geometry
            with torch.inference_mode(False):
                self._positions = torch.arange(self._max_tokens, dtype=torch.int64, device=dev)
            self._repack({})
        if self._reserved and any(sid not in self._row_capacities for sid in ids):
            raise ValueError("serving draft rows must be provisioned from admission before allocate")
        if not self._reserved:
            capacities = {sid: rec.k.shape[1] for sid, rec in self._records.items()}
            capacities.update(dict.fromkeys(ids, self._max_tokens))
            self._repack(capacities)
        for sid in ids:
            self._lengths[:, self._slots[sid]].zero_()
            self._records[sid] = self._record(sid)
        self._selections.clear()

    def _record(self, sid):
        slot = self._slots[sid]
        start = self._host_offsets[slot]
        stop = start + self._row_capacities[sid]
        return _SequenceRecord(self._k[:, start:stop], self._v[:, start:stop], self._lengths[:, slot])

    def _repack(self, capacities):
        """Retired boundary only: preserve live prefixes while changing storage."""
        if self._k is not None and capacities == self._row_capacities:
            return
        layers, heads, dim, dtype, device = self._require_geometry()
        offsets = (0, *accumulate(capacities.values()))
        with torch.inference_mode(False):
            k = torch.zeros(layers, offsets[-1], heads, dim, dtype=dtype, device=device)
            v = torch.zeros_like(k)
            lengths = torch.zeros(layers, len(capacities), dtype=torch.int64, device=device)
            device_offsets = torch.tensor(offsets[:-1], dtype=torch.int64, device=device)
            device_capacities = torch.tensor(tuple(capacities.values()), dtype=torch.int64, device=device)
        for slot, sid in enumerate(capacities):
            if sid in self._records:
                record = self._records[sid]
                end = offsets[slot] + record.k.shape[1]
                k[:, offsets[slot]:end].copy_(record.k)
                v[:, offsets[slot]:end].copy_(record.v)
                lengths[:, slot].copy_(record.lengths)
        self._k, self._v, self._lengths = k, v, lengths
        self._offsets, self._capacities = device_offsets, device_capacities
        self._slots = dict(zip(capacities, range(len(capacities))))
        self._host_offsets = offsets
        self._row_capacities = dict(capacities)
        self._records = {sid: self._record(sid) for sid in self._records}
        self._selections.clear()

    def append(
        self,
        seq_ids: Sequence[int],
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        counts: torch.Tensor | None = None,
    ) -> None:
        """Append per-row valid prefixes of k/v [B, S, N, D] at layer_idx.

        counts, when given, is a device int64 [B] valid-prefix width in
        [0, S]; omitted means every row appends all S tokens. Existing
        content is preserved; capacity overflow and bad counts trap through
        torch._assert_async after structural validation, before any write
        is issued on CPU.
        """
        ids = _checked_seq_ids(seq_ids)
        num_layers, num_kv_heads, head_dim, dtype, dev = (
            self._require_geometry()
        )
        self._check_layer(layer_idx, num_layers)
        self._require_known(ids)
        for name, t in (("k", k), ("v", v)):
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"{name} must be a torch.Tensor")
        b = len(ids)
        if k.ndim != 4 or k.shape[0] != b:
            raise ValueError(
                f"k must be [B, S, N, D] with B == len(seq_ids) == {b}, "
                f"got shape {tuple(k.shape)}"
            )
        if v.shape != k.shape:
            raise ValueError("v must match k's shape exactly")
        s = k.shape[1]
        if not 1 <= s <= self._max_tokens:
            raise ValueError(
                f"append width S must lie in [1, {self._max_tokens}], got {s}"
            )
        if k.shape[2] != num_kv_heads or k.shape[3] != head_dim:
            raise ValueError(
                f"k/v head geometry {tuple(k.shape[2:])} does not match "
                f"store geometry ({num_kv_heads}, {head_dim})"
            )
        for name, t in (("k", k), ("v", v)):
            if t.dtype != dtype or t.device != dev:
                raise ValueError(
                    f"{name} must be {dtype} on {dev}, got {t.dtype} on {t.device}"
                )
        if counts is not None:
            if not isinstance(counts, torch.Tensor):
                raise TypeError("counts must be a torch.Tensor")
            if (
                counts.dtype != torch.int64
                or counts.shape != (b,)
                or counts.device != dev
            ):
                raise ValueError(f"counts must be int64 [B={b}] on {dev}")
        if b == 0:
            return
        selected = self._selection(ids)
        current = self._lengths[layer_idx].index_select(0, selected.slots)
        if counts is None:
            counts = torch.full_like(current, s)
        torch._assert_async(((counts >= 0) & (counts <= s)).all(),
                            "append counts must lie in [0, S]")
        new_total = current + counts
        torch._assert_async((new_total <= selected.capacities).all(),
                            "draft KV capacity overflow; exceeds admitted page capacity")
        rows, lanes = selected.write_lanes(s)
        length = current.index_select(0, rows)
        positions = (length + lanes).remainder(selected.capacities.index_select(0, rows))
        destinations = selected.offsets.index_select(0, rows) + positions
        write = ((positions >= length) & (positions < new_total.index_select(0, rows)))[:, None, None]
        sources = rows * s + (positions - length).clamp(0, s - 1)
        buf_k, buf_v = self._k[layer_idx], self._v[layer_idx]
        buf_k.index_copy_(0, destinations, torch.where(write,
            k.flatten(0, 1).index_select(0, sources), buf_k.index_select(0, destinations)))
        buf_v.index_copy_(0, destinations, torch.where(write,
            v.flatten(0, 1).index_select(0, sources), buf_v.index_select(0, destinations)))
        self._lengths[layer_idx].index_copy_(0, selected.slots, new_total)

    def slice_active(self, seq_ids, layer_idx=0) -> DraftKVSlice:
        """Return masked padded KV; invalid raw storage is never part of this API."""
        return self.slice_rows(seq_ids, layer_idx)

    def lengths(self, seq_ids, layer_idx=0):
        """Device int64 [B] logical lengths, in the requested row order."""
        ids = _checked_seq_ids(seq_ids)
        self._check_layer(layer_idx, self._require_geometry()[0])
        self._require_known(ids)
        return self._lengths[layer_idx].index_select(0, self._selection(ids).slots)

    def rollback(
        self, seq_ids: Sequence[int], accepted_counts: torch.Tensor
    ) -> None:
        """Set every layer's logical length to the ABSOLUTE values given.

        accepted_counts is a device int64 [B] of new logical lengths, asserted
        nonnegative and at most each layer's current length. Only the cursors
        change: work is independent of context capacity and KV dimensions.
        """
        ids = _checked_seq_ids(seq_ids)
        _, _, _, _, dev = self._require_geometry()
        self._require_known(ids)
        if not isinstance(accepted_counts, torch.Tensor):
            raise TypeError("accepted_counts must be a torch.Tensor")
        b = len(ids)
        if (
            accepted_counts.dtype != torch.int64
            or accepted_counts.shape != (b,)
            or accepted_counts.device != dev
        ):
            raise ValueError(f"accepted_counts must be int64 [B={b}] on {dev}")
        if b == 0:
            return
        slots = self._selection(ids).slots
        current = self._lengths.index_select(1, slots)
        torch._assert_async((accepted_counts >= 0).all(), "rollback length must be nonnegative")
        torch._assert_async((accepted_counts[None] <= current).all(),
                            "rollback length exceeds a layer's current logical length")
        self._lengths.index_copy_(1, slots, accepted_counts[None].expand_as(current))

    def evict(self, seq_ids: Sequence[int]) -> None:
        """Drop the records for seq_ids; unknown ids fail loud."""
        ids = _checked_seq_ids(seq_ids)
        self._require_known(ids)
        for sid in ids:
            self._records.pop(sid)
        if not self._reserved:
            self._repack({sid: record.k.shape[1] for sid, record in self._records.items()})
        self._selections.clear()

    def finish(self, seq_ids: Sequence[int]) -> None:
        """Drop finished sequences; identical lifecycle effect to evict."""
        self.evict(seq_ids)

    def stats(self) -> Mapping[str, Any]:
        """Host counts from metadata only, plus device logical-length tensors.

        allocated_bytes comes from shapes and element sizes, never from
        tensor values; logical_lengths stays a device int64 [num_sequences,
        num_layers] tensor (None before geometry is fixed).
        """
        if self._geometry is None:
            return {
                "num_sequences": 0,
                "num_layers": 0,
                "max_tokens": self._max_tokens,
                "allocated_bytes": 0,
                "sequence_ids": (),
                "logical_lengths": None,
            }
        num_layers, _, _, _, dev = self._geometry
        allocated_bytes = sum(
            rec.k.numel() * rec.k.element_size()
            + rec.v.numel() * rec.v.element_size()
            + rec.lengths.numel() * rec.lengths.element_size()
            for rec in self._records.values()
        )
        if self._records:
            logical = torch.stack(
                [rec.lengths for rec in self._records.values()]
            )
        else:
            logical = torch.zeros(
                (0, num_layers), dtype=torch.int64, device=dev
            )
        return {
            "num_sequences": len(self._records),
            "num_layers": num_layers,
            "max_tokens": self._max_tokens,
            "allocated_bytes": allocated_bytes,
            "sequence_ids": tuple(self._records),
            "logical_lengths": logical,
        }


@dataclass(frozen=True)
class MLADraftKVSlice:
    """Batched compressed [B,C,R] latent and [B,C,D] key, in ring-slot order."""

    latent: torch.Tensor
    rope_key: torch.Tensor
    positions: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor

    def __len__(self):
        return self.latent.shape[0]

    def __getitem__(self, index):
        if isinstance(index, int):
            if not -len(self) <= index < len(self):
                raise IndexError(index)
            index %= len(self)
            index = slice(index, index + 1)
        return MLADraftKVSlice(self.latent[index], self.rope_key[index], self.positions[index], self.mask[index], self.lengths[index])


@dataclass
class _MLARecord:
    latent: torch.Tensor
    rope_key: torch.Tensor
    ends: torch.Tensor
    floors: torch.Tensor


class MLADraftKVCacheStore(_SlottedCache):
    """Sliding MLA context with absolute lengths and bounded rollback retention.

    A ring holds window + rollback_tokens entries. Only the last window is
    visible to attention. Rollback must retain the complete preceding window;
    a request older than the retained history fails, rather than serving a
    truncated context. Serving reserves every row before target-pool sizing.
    No tensor value is read on the host.
    """

    def __init__(self, max_tokens=1024, *, rollback_tokens=5):
        if any(type(n) is not int or n < 1 for n in (max_tokens, rollback_tokens)):
            raise ValueError("MLA window and rollback retention must be positive")
        self.window = max_tokens
        self.rollback_tokens = rollback_tokens
        self.max_tokens = max_tokens + rollback_tokens
        self._geometry = None
        self._records = {}
        self._free_slots = []
        self._slots = {}
        self._row_capacities = {}
        self._selections = {}
        self._latent = self._rope = self._ends = self._floors = None
        self._offsets = self._capacities = None
        self._capacity = None
        self._positions = None
        self._prepared = None

    def _bind(self, num_layers, latent_dim, rope_dim, dtype, device):
        if any(type(n) is not int or n < 1 for n in (num_layers, latent_dim, rope_dim)):
            raise ValueError("MLA cache geometry must be positive integers")
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("MLA cache must retain released BF16 or FP32 precision")
        geometry = (num_layers, latent_dim, rope_dim, dtype, torch.device(device))
        if self._geometry is not None and self._geometry != geometry:
            raise ValueError("MLA cache geometry cannot change")
        if self._geometry is None:
            self._geometry = geometry
            with torch.inference_mode(False):
                self._positions = torch.arange(self.max_tokens, device=device)
            self._resize(0)

    def _resize(self, rows):
        """Allocate normal mutable tensors even when admission runs in inference mode."""
        layers, latent, rope, dtype, device = self._geometry
        with torch.inference_mode(False):
            values = torch.zeros(layers, rows * self.max_tokens, latent, dtype=dtype, device=device)
            keys = torch.zeros(layers, rows * self.max_tokens, rope, dtype=dtype, device=device)
            ends = torch.zeros(layers, rows, dtype=torch.int64, device=device)
            floors = torch.zeros_like(ends)
            offsets = torch.arange(rows, device=device) * self.max_tokens
            capacities = torch.full((rows,), self.max_tokens, dtype=torch.int64, device=device)
        previous = 0 if self._ends is None else self._ends.shape[1]
        if previous:
            values[:, :previous * self.max_tokens].copy_(self._latent)
            keys[:, :previous * self.max_tokens].copy_(self._rope)
            ends[:, :previous].copy_(self._ends)
            floors[:, :previous].copy_(self._floors)
        self._latent, self._rope, self._ends, self._floors = values, keys, ends, floors
        self._offsets, self._capacities = offsets, capacities
        self._free_slots.extend(range(previous, rows))
        self._records = {sid: self._record(sid) for sid in self._records}
        self._selections.clear()

    def _record(self, sid):
        slot = self._slots[sid]
        start = slot * self.max_tokens
        stop = start + self.max_tokens
        return _MLARecord(self._latent[:, start:stop], self._rope[:, start:stop],
                          self._ends[:, slot], self._floors[:, slot])

    def reserve(self, capacity, num_layers, latent_dim, rope_dim, dtype, device):
        if self._capacity is not None or self._records or type(capacity) is not int or capacity < 1:
            raise ValueError("reserve MLA rows once before admission")
        self._bind(num_layers, latent_dim, rope_dim, dtype, device)
        self._capacity = capacity
        self._resize(capacity)

    def prepare_rows(self, capacities, *, token_budget=None):
        if not self._records.keys() <= capacities.keys():
            raise RuntimeError("evict removed MLA rows before reprovisioning")
        ids = _checked_seq_ids(tuple(capacities))
        if self._capacity is not None and len(ids) > self._capacity:
            raise ValueError("MLA admission exceeds reserved rows")
        if any(type(n) is not int or n < 1 for n in capacities.values()):
            raise ValueError("MLA row lengths must be positive")
        # Fixed window storage is already charged at reserve; the target token
        # budget does not allocate or charge these ring buffers a second time.
        self._prepared = set(ids)

    def allocate(self, seq_ids, num_layers, latent_dim, rope_dim, dtype, device):
        ids = _checked_seq_ids(seq_ids)
        self._bind(num_layers, latent_dim, rope_dim, dtype, device)
        if any(sid in self._records for sid in ids):
            raise ValueError("MLA sequence already allocated")
        if self._capacity is not None:
            if self._prepared is None or not set(ids) <= self._prepared:
                raise ValueError("prepare admitted MLA rows before allocation")
            if len(ids) > len(self._free_slots):
                raise ValueError("MLA reserved row capacity exceeded")
        elif len(ids) > len(self._free_slots):
            self._resize(self._ends.shape[1] + len(ids) - len(self._free_slots))
        for sid in ids:
            slot = self._free_slots.pop()
            self._slots[sid] = slot
            self._row_capacities[sid] = self.max_tokens
            self._ends[:, slot].zero_()
            self._floors[:, slot].zero_()
            self._records[sid] = self._record(sid)
        self._selections.clear()

    def _checked(self, seq_ids, layer_idx):
        ids = _checked_seq_ids(seq_ids)
        if self._geometry is None:
            raise RuntimeError("allocate MLA geometry before use")
        if type(layer_idx) is not int or not 0 <= layer_idx < self._geometry[0]:
            raise ValueError("invalid MLA layer index")
        if not set(ids) <= self._records.keys():
            raise KeyError("unknown MLA sequence")
        return ids

    def append(self, seq_ids, layer_idx, latent, rope_key, *, counts=None, positions=None):
        ids = self._checked(seq_ids, layer_idx)
        _, rank, rope, dtype, device = self._geometry
        if latent.ndim != 3 or latent.shape[0] != len(ids) or latent.shape[-1] != rank or latent.shape[1] < 1:
            raise ValueError("MLA latent must be [B,S,latent_dim] with positive S")
        width = latent.shape[1]
        if rope_key.shape != (len(ids), width, rope):
            raise ValueError("MLA RoPE key must be [B,S,rope_dim]")
        if any(t.dtype != dtype or t.device != device for t in (latent, rope_key)):
            raise ValueError("MLA cache input dtype/device mismatch")
        if counts is None:
            counts = torch.full((len(ids),), width, dtype=torch.int64, device=device)
        if counts.shape != (len(ids),) or counts.dtype != torch.int64 or counts.device != device:
            raise ValueError("MLA counts must be device int64 [B]")
        torch._assert_async(((counts >= 0) & (counts <= width)).all(), "invalid MLA append counts")
        ends = self.lengths(ids, layer_idx)
        expected = ends[:, None] + torch.arange(width, device=device)
        if positions is not None:
            if positions.shape != expected.shape or positions.dtype != torch.int64 or positions.device != device:
                raise ValueError("MLA positions must be device int64 [B,S]")
            valid = torch.arange(width, device=device)[None] < counts[:, None]
            torch._assert_async(((positions == expected) | ~valid).all(), "MLA append positions must be contiguous absolute positions")
        selected = self._selection(ids)
        offsets = self._positions[:min(width, self.max_tokens)]
        source = (counts[:, None] - self.max_tokens).clamp_min(0) + offsets
        slots = (ends[:, None] + source).remainder(self.max_tokens)
        destinations = (selected.offsets[:, None] + slots).flatten()
        sources = (torch.arange(len(ids), device=device)[:, None] * width + source).flatten()
        write = (source < counts[:, None]).reshape(-1, 1)
        buf_latent, buf_rope = self._latent[layer_idx], self._rope[layer_idx]
        buf_latent.index_copy_(0, destinations, torch.where(write,
            latent.flatten(0, 1).index_select(0, sources), buf_latent.index_select(0, destinations)))
        buf_rope.index_copy_(0, destinations, torch.where(write,
            rope_key.flatten(0, 1).index_select(0, sources), buf_rope.index_select(0, destinations)))
        new_ends = ends + counts
        floors = self._floors[layer_idx].index_select(0, selected.slots)
        self._ends[layer_idx].index_copy_(0, selected.slots, new_ends)
        self._floors[layer_idx].index_copy_(0, selected.slots,
            torch.maximum(floors, (new_ends - self.max_tokens).clamp_min(0)))

    def lengths(self, seq_ids, layer_idx=0):
        ids = self._checked(seq_ids, layer_idx)
        return self._ends[layer_idx].index_select(0, self._selection(ids).slots)

    def slice_rows(self, seq_ids, layer_idx=0):
        ids = self._checked(seq_ids, layer_idx)
        selected = self._selection(ids)
        ends = self._ends[layer_idx].index_select(0, selected.slots)
        floors = self._floors[layer_idx].index_select(0, selected.slots)
        positions = ends[:, None] - 1 - (ends[:, None] - 1 - self._positions).remainder(self.max_tokens)
        mask = (positions >= (ends[:, None] - self.window).clamp_min(0)) & (positions >= floors[:, None])
        indices = (selected.offsets[:, None] + self._positions).flatten()
        latent = self._latent[layer_idx].index_select(0, indices).reshape(len(ids), self.max_tokens, self._geometry[1])
        rope = self._rope[layer_idx].index_select(0, indices).reshape(len(ids), self.max_tokens, self._geometry[2])
        return MLADraftKVSlice(torch.where(mask[..., None], latent, 0),
                               torch.where(mask[..., None], rope, 0), positions, mask, ends)

    def rollback(self, seq_ids, accepted_counts):
        ids = self._checked(seq_ids, 0)
        if (accepted_counts.shape != (len(ids),) or accepted_counts.dtype != torch.int64
                or accepted_counts.device != self._geometry[-1]):
            raise ValueError("MLA rollback requires absolute device int64 lengths")
        slots = self._selection(ids).slots
        ends = self._ends.index_select(1, slots)
        floors = self._floors.index_select(1, slots)
        length = accepted_counts[None]
        torch._assert_async(((length >= 0) & (length <= ends)
                             & ((length - self.window).clamp_min(0) >= floors)).all(),
                            "MLA rollback exceeds retained complete window")
        self._ends.index_copy_(1, slots, length.expand_as(ends))

    def evict(self, seq_ids):
        ids = self._checked(seq_ids, 0)
        for sid in ids:
            self._records.pop(sid)
            self._free_slots.append(self._slots.pop(sid))
            self._row_capacities.pop(sid)
        self._selections.clear()

    finish = evict

    @property
    def bytes_per_token(self):
        layers, rank, rope, dtype, _ = self._geometry
        return layers * (rank + rope) * torch.empty((), dtype=dtype).element_size()

    @property
    def bytes_per_sequence(self):
        return self.max_tokens * self.bytes_per_token + self._geometry[0] * 2 * 8 + 2 * 8

    @property
    def reserved_bytes(self):
        if self._geometry is None:
            return 0
        tensors = (self._latent, self._rope, self._ends, self._floors,
                   self._positions, self._offsets, self._capacities)
        return sum(t.numel() * t.element_size() for t in tensors)

    def stats(self):
        return dict(num_sequences=len(self._records), sequence_ids=tuple(self._records),
                    allocated_bytes=self.reserved_bytes,
                    logical_lengths=None if self._geometry is None else self.lengths(tuple(self._records)))
