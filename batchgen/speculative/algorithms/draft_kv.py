"""Admission-sized per-sequence draft KV with device-resident lengths.

Logical lengths are device int64 tensors and never cross to the host: no
method calls item/tolist/cpu/numpy/synchronize or converts a tensor to a
Python scalar, including for validation. Structural validation (shapes,
dtypes, devices, Python-int sequence ids) raises eagerly before any mutation;
value validation (counts, capacity, rollback bounds) uses torch._assert_async,
which raises immediately on CPU tensors and traps the stream on CUDA.

Buffer invariant: every buffer position at or beyond a sequence's logical
length holds zeros. append writes exactly the claimed prefix, rollback
re-zeroes the truncated tail, so slice_active can return the raw padded
buffers without re-masking. All output shapes are fixed by geometry and
batch size, never by device-resident values.

This is the bounded eager reference implementation; no performance claims.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch

MODULE_CONTRACT = {
    "purpose": "Own fixed-capacity per-sequence draft KV device buffers with device-only logical lengths, append, rollback and eviction.",
    "state_lifetime": "round",
    "owned_mutable_state": (
        "DraftKVCacheStore._records",
        "DraftKVCacheStore._geometry",
        "DraftKVCacheStore._positions",
        "DraftKVCacheStore._zero",
        "DraftKVCacheStore._free_records",
        "DraftKVCacheStore._reserved",
        "MLADraftKVCacheStore._records", "MLADraftKVCacheStore._free_records",
        "MLADraftKVCacheStore._geometry", "MLADraftKVCacheStore._positions",
        "MLADraftKVCacheStore._capacity", "MLADraftKVCacheStore._prepared",
    ),
    "allowed_collaborators": (),
}


@dataclass(frozen=True)
class DraftKVSlice:
    """Padded [B, max_tokens, N, D] K/V plus device int64 [B] logical lengths.

    Positions at or beyond a row's length are zeros by store invariant.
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


@dataclass
class _SequenceRecord:
    k: torch.Tensor  # [num_layers, max_tokens, N, D]
    v: torch.Tensor  # [num_layers, max_tokens, N, D]
    lengths: torch.Tensor  # [num_layers] int64 logical length per layer


def _checked_seq_ids(seq_ids: Sequence[int]) -> tuple[int, ...]:
    ids = tuple(seq_ids)
    for sid in ids:
        if type(sid) is not int:
            raise TypeError(
                f"sequence ids must be plain Python ints, got {type(sid).__name__}"
            )
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate sequence ids in one call")
    return ids


class DraftKVCacheStore:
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
        self._free_records = []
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
        self._zero: torch.Tensor | None = (
            None  # 0-dim zero in buffer dtype, cached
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
        for sid, rec in self._records.items():
            extra = capacities[sid] - rec.k.shape[1]
            if extra:
                # Growth is an allocator-boundary operation. Preserve all
                # committed KV and its device cursor; never replay its prefix.
                rec.k = torch.nn.functional.pad(rec.k, (0, 0, 0, 0, 0, extra))
                rec.v = torch.nn.functional.pad(rec.v, (0, 0, 0, 0, 0, extra))
        self._row_capacities = dict(capacities)
        self._token_budget = token_budget

    def slice_rows(self, seq_ids, layer_idx=0):
        """Ragged row views avoid a B * longest-context padded GPU copy."""
        ids = _checked_seq_ids(seq_ids)
        self._require_known(ids)
        self._check_layer(layer_idx, self._require_geometry()[0])
        return tuple(DraftKVSlice(rec.k[layer_idx:layer_idx + 1],
                                 rec.v[layer_idx:layer_idx + 1],
                                 rec.lengths[layer_idx:layer_idx + 1])
                     for rec in (self._records[sid] for sid in ids))

    @property
    def reserved_bytes(self):
        records = (*self._records.values(), *self._free_records)
        tensors = [t for rec in records for t in (rec.k, rec.v, rec.lengths)]
        tensors.extend(t for t in (self._positions, self._zero) if t is not None)
        return sum(t.numel() * t.element_size() for t in tensors)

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
        missing = [sid for sid in ids if sid not in self._records]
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
            self._positions = torch.arange(
                self._max_tokens, dtype=torch.int64, device=dev
            )
            self._zero = torch.zeros((), dtype=dtype, device=dev)
        if self._reserved and any(sid not in self._row_capacities for sid in ids):
            raise ValueError("serving draft rows must be provisioned from admission before allocate")
        for sid in ids:
            capacity = self._row_capacities.get(sid, self._max_tokens)
            shape = (num_layers, capacity, num_kv_heads, head_dim)
            self._records[sid] = _SequenceRecord(
                k=torch.zeros(shape, dtype=dtype, device=dev),
                v=torch.zeros(shape, dtype=dtype, device=dev),
                lengths=torch.zeros((num_layers,), dtype=torch.int64, device=dev),
            )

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
        current = torch.stack(
            [self._records[sid].lengths[layer_idx] for sid in ids]
        )
        if counts is None:
            new_total = current + s
        else:
            torch._assert_async(
                ((counts >= 0) & (counts <= s)).all(),
                "append counts must lie in [0, S]",
            )
            new_total = current + counts
        torch._assert_async(
            (new_total <= self._max_tokens).all(),
            "draft KV capacity overflow; capacity never grows",
        )
        # Scatter only the supplied block. Scanning/gathering a complete
        # context for each one-token append makes draft work grow with the
        # context even though only S locations change.
        for i, sid in enumerate(ids):
            torch._assert_async(new_total[i] <= self._records[sid].k.shape[1],
                                "draft row exceeds admitted page capacity")
        for i, sid in enumerate(ids):
            rec = self._records[sid]
            length = rec.lengths[layer_idx]
            capacity = rec.k.shape[1]
            offsets = self._positions[:min(s, capacity)]
            positions = (length + offsets).remainder(capacity)
            cnt: Any = s if counts is None else counts[i]
            write_mask = (positions >= length) & (positions < length + cnt)
            # Modulo produces distinct destinations even at capacity. Wrapped
            # lanes are outside the valid append range and preserve old data.
            # No duplicate scatter index can overwrite a valid final token.
            src_idx = (positions - length).clamp(0, s - 1)
            blend = write_mask[:, None, None]
            buf_k = rec.k[layer_idx]
            buf_v = rec.v[layer_idx]
            buf_k.index_copy_(
                0, positions, torch.where(blend, k[i].index_select(0, src_idx), buf_k.index_select(0, positions))
            )
            buf_v.index_copy_(
                0, positions, torch.where(blend, v[i].index_select(0, src_idx), buf_v.index_select(0, positions))
            )
            rec.lengths[layer_idx] += cnt

    def slice_active(
        self, seq_ids: Sequence[int], layer_idx: int = 0
    ) -> DraftKVSlice:
        """Return padded [B, max_tokens, N, D] K/V and device lengths at layer_idx."""
        ids = _checked_seq_ids(seq_ids)
        num_layers, num_kv_heads, head_dim, dtype, dev = (
            self._require_geometry()
        )
        self._check_layer(layer_idx, num_layers)
        self._require_known(ids)
        if not ids:
            empty_shape = (0, self._max_tokens, num_kv_heads, head_dim)
            return DraftKVSlice(
                k=torch.zeros(empty_shape, dtype=dtype, device=dev),
                v=torch.zeros(empty_shape, dtype=dtype, device=dev),
                lengths=torch.zeros((0,), dtype=torch.int64, device=dev),
            )
        return DraftKVSlice(
            k=torch.stack([torch.nn.functional.pad(self._records[sid].k[layer_idx],
                (0, 0, 0, 0, 0, max(self._records[i].k.shape[1] for i in ids) - self._records[sid].k.shape[1])) for sid in ids]),
            v=torch.stack([torch.nn.functional.pad(self._records[sid].v[layer_idx],
                (0, 0, 0, 0, 0, max(self._records[i].v.shape[1] for i in ids) - self._records[sid].v.shape[1])) for sid in ids]),
            lengths=torch.stack(
                [self._records[sid].lengths[layer_idx] for sid in ids]
            ),
        )

    def lengths(
        self, seq_ids: Sequence[int], layer_idx: int = 0
    ) -> torch.Tensor:
        """Device int64 [B] logical lengths at layer_idx, in seq_ids order."""
        ids = _checked_seq_ids(seq_ids)
        num_layers, _, _, _, dev = self._require_geometry()
        self._check_layer(layer_idx, num_layers)
        self._require_known(ids)
        if not ids:
            return torch.zeros((0,), dtype=torch.int64, device=dev)
        return torch.stack(
            [self._records[sid].lengths[layer_idx] for sid in ids]
        )

    def rollback(
        self, seq_ids: Sequence[int], accepted_counts: torch.Tensor
    ) -> None:
        """Set every layer's logical length to the ABSOLUTE values given.

        accepted_counts is a device int64 [B] of new logical lengths, asserted
        nonnegative and at most each layer's current length. The truncated
        tail is re-zeroed so the zero-beyond-length invariant holds.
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
        current = torch.stack([self._records[sid].lengths for sid in ids])
        torch._assert_async(
            (accepted_counts >= 0).all(), "rollback length must be nonnegative"
        )
        torch._assert_async(
            (accepted_counts[:, None] <= current).all(),
            "rollback length exceeds a layer's current logical length",
        )
        positions = self._positions
        zero = self._zero
        for i, sid in enumerate(ids):
            rec = self._records[sid]
            new_len = accepted_counts[i]
            keep = (positions[:rec.k.shape[1]] < new_len)[None, :, None, None]
            # torch.where (not mul by mask) so stale NaN/Inf tails zero cleanly.
            rec.k.copy_(torch.where(keep, rec.k, zero))
            rec.v.copy_(torch.where(keep, rec.v, zero))
            rec.lengths.copy_(new_len.expand(rec.lengths.shape))

    def evict(self, seq_ids: Sequence[int]) -> None:
        """Drop the records for seq_ids; unknown ids fail loud."""
        ids = _checked_seq_ids(seq_ids)
        self._require_known(ids)
        for sid in ids:
            self._records.pop(sid)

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
    """Compressed [1,C,R] latent and [1,C,D] rotated key, in ring-slot order."""

    latent: torch.Tensor
    rope_key: torch.Tensor
    positions: torch.Tensor
    mask: torch.Tensor
    lengths: torch.Tensor


@dataclass
class _MLARecord:
    latent: torch.Tensor
    rope_key: torch.Tensor
    ends: torch.Tensor
    floors: torch.Tensor


class MLADraftKVCacheStore:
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
        self._free_records = []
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
            self._positions = torch.arange(self.max_tokens, device=device)

    def _new_record(self):
        layers, latent, rope, dtype, device = self._geometry
        return _MLARecord(
            torch.zeros(layers, self.max_tokens, latent, dtype=dtype, device=device),
            torch.zeros(layers, self.max_tokens, rope, dtype=dtype, device=device),
            torch.zeros(layers, dtype=torch.int64, device=device),
            torch.zeros(layers, dtype=torch.int64, device=device),
        )

    def reserve(self, capacity, num_layers, latent_dim, rope_dim, dtype, device):
        if self._capacity is not None or self._records or type(capacity) is not int or capacity < 1:
            raise ValueError("reserve MLA rows once before admission")
        self._bind(num_layers, latent_dim, rope_dim, dtype, device)
        self._capacity = capacity
        self._free_records = [self._new_record() for _ in range(capacity)]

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
            if len(ids) > len(self._free_records):
                raise ValueError("MLA reserved row capacity exceeded")
        for sid in ids:
            record = self._new_record() if self._capacity is None else self._free_records.pop()
            record.latent.zero_()
            record.rope_key.zero_()
            record.ends.zero_()
            record.floors.zero_()
            self._records[sid] = record

    def _checked(self, seq_ids, layer_idx):
        ids = _checked_seq_ids(seq_ids)
        if self._geometry is None:
            raise RuntimeError("allocate MLA geometry before use")
        if type(layer_idx) is not int or not 0 <= layer_idx < self._geometry[0]:
            raise ValueError("invalid MLA layer index")
        if any(sid not in self._records for sid in ids):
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
        offsets = self._positions[:min(width, self.max_tokens)]
        for row, sid in enumerate(ids):
            record = self._records[sid]
            end = ends[row] + counts[row]
            # Retain the last ring-sized suffix of the valid prefix, not of
            # the supplied width. Destinations stay unique even for a block
            # spanning multiple wraps; masked lanes preserve existing slots.
            source = (counts[row] - self.max_tokens).clamp_min(0) + offsets
            slots = (ends[row] + source).remainder(self.max_tokens)
            write = (source < counts[row])[:, None]
            buf_latent, buf_rope = record.latent[layer_idx], record.rope_key[layer_idx]
            buf_latent.index_copy_(0, slots, torch.where(
                write, latent[row].index_select(0, source), buf_latent.index_select(0, slots)))
            buf_rope.index_copy_(0, slots, torch.where(
                write, rope_key[row].index_select(0, source), buf_rope.index_select(0, slots)))
            record.ends[layer_idx].copy_(end)
            record.floors[layer_idx].copy_(torch.maximum(record.floors[layer_idx], (end - self.max_tokens).clamp_min(0)))

    def lengths(self, seq_ids, layer_idx=0):
        ids = self._checked(seq_ids, layer_idx)
        return (torch.stack([self._records[sid].ends[layer_idx] for sid in ids]) if ids else
                torch.empty(0, dtype=torch.int64, device=self._geometry[-1]))

    def slice_rows(self, seq_ids, layer_idx=0):
        ids = self._checked(seq_ids, layer_idx)
        rows = []
        for sid in ids:
            record = self._records[sid]
            end = record.ends[layer_idx:layer_idx + 1]
            positions = end[:, None] - 1 - (end[:, None] - 1 - self._positions).remainder(self.max_tokens)
            mask = (positions >= (end[:, None] - self.window).clamp_min(0)) & (positions >= record.floors[layer_idx])
            rows.append(MLADraftKVSlice(record.latent[layer_idx:layer_idx + 1],
                                       record.rope_key[layer_idx:layer_idx + 1], positions, mask, end))
        return tuple(rows)

    def rollback(self, seq_ids, accepted_counts):
        ids = self._checked(seq_ids, 0)
        if (accepted_counts.shape != (len(ids),) or accepted_counts.dtype != torch.int64
                or accepted_counts.device != self._geometry[-1]):
            raise ValueError("MLA rollback requires absolute device int64 lengths")
        # Validate the whole transaction before the first record is changed.
        for row, sid in enumerate(ids):
            record = self._records[sid]
            length = accepted_counts[row]
            torch._assert_async(((length >= 0) & (length <= record.ends)
                                 & ((length - self.window).clamp_min(0) >= record.floors)).all(),
                                "MLA rollback exceeds retained complete window")
        for row, sid in enumerate(ids):
            record = self._records[sid]
            positions = record.ends[:, None] - 1 - (record.ends[:, None] - 1 - self._positions).remainder(self.max_tokens)
            keep = ((positions >= record.floors[:, None]) & (positions < accepted_counts[row]))[..., None]
            record.latent.copy_(torch.where(keep, record.latent, 0))
            record.rope_key.copy_(torch.where(keep, record.rope_key, 0))
            record.ends.copy_(accepted_counts[row].expand_as(record.ends))

    def evict(self, seq_ids):
        ids = self._checked(seq_ids, 0)
        for sid in ids:
            record = self._records.pop(sid)
            if self._capacity is not None:
                self._free_records.append(record)

    finish = evict

    @property
    def bytes_per_token(self):
        layers, rank, rope, dtype, _ = self._geometry
        return layers * (rank + rope) * torch.empty((), dtype=dtype).element_size()

    @property
    def bytes_per_sequence(self):
        return self.max_tokens * self.bytes_per_token + self._geometry[0] * 2 * 8

    @property
    def reserved_bytes(self):
        if self._geometry is None:
            return 0
        return ((len(self._records) + len(self._free_records)) * self.bytes_per_sequence
                + self._positions.numel() * self._positions.element_size())

    def stats(self):
        return dict(num_sequences=len(self._records), sequence_ids=tuple(self._records),
                    allocated_bytes=self.reserved_bytes,
                    logical_lengths=None if self._geometry is None else self.lengths(tuple(self._records)))
