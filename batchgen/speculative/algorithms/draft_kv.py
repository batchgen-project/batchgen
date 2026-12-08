"""Fixed-capacity per-sequence draft KV buffers with device-resident lengths.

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

    Capacity is fixed at max_tokens per sequence per layer and never grows.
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
        if self._records:
            raise RuntimeError("retire and evict draft rows before reprovisioning")
        if self._capacity is not None and len(capacities) > self._capacity:
            raise ValueError("draft admission exceeds reserved row count")
        if token_budget is not None and sum(capacities.values()) > token_budget:
            raise ValueError("draft admission exceeds the jointly planned token budget")
        if any(type(n) is not int or not 0 < n <= self._max_tokens for n in capacities.values()):
            raise ValueError("draft row capacity must fit the model context")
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
        positions = self._positions
        for i, sid in enumerate(ids):
            rec = self._records[sid]
            length = rec.lengths[layer_idx]
            positions = self._positions[:rec.k.shape[1]]
            torch._assert_async((new_total[i] <= rec.k.shape[1]), "draft row exceeds admitted page capacity")
            cnt: Any = s if counts is None else counts[i]
            write_mask = (positions >= length) & (positions < length + cnt)
            # Static-shaped masked write: gather with clamped source indices,
            # then blend, so no dynamic boolean indexing and no host readback.
            src_idx = (positions - length).clamp(0, s - 1)
            blend = write_mask[:, None, None]
            buf_k = rec.k[layer_idx]
            buf_v = rec.v[layer_idx]
            buf_k.copy_(
                torch.where(blend, k[i].index_select(0, src_idx), buf_k)
            )
            buf_v.copy_(
                torch.where(blend, v[i].index_select(0, src_idx), buf_v)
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
