"""Immutable planning data for one step on one worker's phase-local KV pool.

Responsibility: Validate and serialize immutable admission, eviction and transfer records for a step.
Owns: None (stateless).
Depends on: Standard library collections, data classes and enums.
Out of scope: Choosing admissions or issuing transfers.
"""

from collections.abc import Mapping
from dataclasses import dataclass, fields
from enum import Enum
from typing import Any, Self

MODULE_CONTRACT = {
    "purpose": "Describe a scheduler step and its page operations as immutable values.",
    "state_lifetime": "stateless",
    "owned_mutable_state": [],
    "allowed_collaborators": [],
}


def _require_type(name: str, value: Any, expected: type) -> None:
    if type(value) is not expected:
        raise TypeError(
            f"{name} must be {expected.__name__}, got {type(value).__name__}"
        )


def _integer(name: str, value: int) -> None:
    _require_type(name, value, int)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


def _integers(name: str, values: tuple[int, ...]) -> None:
    _require_type(name, values, tuple)
    for value in values:
        _integer(name, value)


def _aligned(name: str, *columns: tuple) -> None:
    if any(len(column) != len(columns[0]) for column in columns[1:]):
        raise ValueError(f"{name} columns must have matching lengths")


def _unique(name: str, *columns: tuple[int, ...]) -> None:
    seen = set()
    for column in columns:
        for item in column:
            if item in seen:
                raise ValueError(f"duplicate {name}: {item}")
            seen.add(item)


def _wire_object(cls: type, data: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(data, Mapping):
        raise TypeError(f"{cls.__name__} requires a mapping")
    values = dict(data)
    expected = {field.name for field in fields(cls)}
    if values.keys() != expected:
        raise ValueError(
            f"{cls.__name__}: missing {expected - values.keys()}, "
            f"unexpected {values.keys() - expected}"
        )
    return values


def _array(name: str, value: Any) -> tuple:
    _require_type(name, value, list)
    return tuple(value)


def _encode(value: Any) -> Any:
    if isinstance(value, _Record):
        return value.to_dict()
    if isinstance(value, tuple):
        return [_encode(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


@dataclass(frozen=True, slots=True)
class _Record:
    def to_dict(self) -> dict[str, Any]:
        return {f.name: _encode(getattr(self, f.name)) for f in fields(self)}


class _Columns(_Record):
    """Wire format for records consisting entirely of parallel array fields."""

    __slots__ = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            **{k: _array(k, v) for k, v in _wire_object(cls, data).items()}
        )

    def _check_integer_columns(self) -> None:
        for field in fields(self):
            _integers(field.name, getattr(self, field.name))


class PhaseKind(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True, slots=True)
class PhaseKey(_Record):
    """Worker phase identity, including normalized boolean profile selections."""

    phase: PhaseKind
    prefill_moe_mode: str | None
    profile_overrides: tuple[tuple[str, bool], ...] = ()

    def __post_init__(self) -> None:
        _require_type("phase", self.phase, PhaseKind)
        if self.prefill_moe_mode is not None:
            _require_type("prefill_moe_mode", self.prefill_moe_mode, str)
            if not self.prefill_moe_mode.strip():
                raise ValueError("prefill_moe_mode must be non-empty")
        _require_type("profile_overrides", self.profile_overrides, tuple)
        previous = ""
        for pair in self.profile_overrides:
            _require_type("profile override", pair, tuple)
            if len(pair) != 2:
                raise ValueError(
                    "profile override must contain a name and value"
                )
            name, value = pair
            _require_type("profile name", name, str)
            _require_type("profile value", value, bool)
            if not name.strip() or name <= previous:
                raise ValueError(
                    "profile names must be non-empty, unique and sorted"
                )
            previous = name

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        values = _wire_object(cls, data)
        _require_type("phase", values["phase"], str)
        pairs = _array("profile_overrides", values["profile_overrides"])
        return cls(
            phase=PhaseKind(values["phase"]),
            prefill_moe_mode=values["prefill_moe_mode"],
            profile_overrides=tuple(
                _array("profile override", pair) for pair in pairs
            ),
        )


@dataclass(frozen=True, slots=True)
class AdmissionDecision(_Columns):
    """KV token budget per admitted row and physical prefix segments per reader."""

    admitted_seq_ids: tuple[int, ...] = ()
    rejected_seq_ids: tuple[int, ...] = ()
    deferred_seq_ids: tuple[int, ...] = ()
    kv_token_budgets: tuple[int, ...] = ()
    prefix_seq_ids: tuple[int, ...] = ()
    prefix_keys: tuple[int, ...] = ()
    prefix_pages: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self._check_integer_columns()
        _unique(
            "admission seq_id",
            self.admitted_seq_ids,
            self.rejected_seq_ids,
            self.deferred_seq_ids,
        )
        _aligned(
            "admission budget", self.admitted_seq_ids, self.kv_token_budgets
        )
        _aligned(
            "prefix segment",
            self.prefix_seq_ids,
            self.prefix_keys,
            self.prefix_pages,
        )
        admitted = set(self.admitted_seq_ids)
        readers = set()
        sizes = {}
        for seq, key, pages in zip(
            self.prefix_seq_ids, self.prefix_keys, self.prefix_pages
        ):
            if seq not in admitted or (seq, key) in readers:
                raise ValueError(
                    "each prefix reader must be admitted and occur once per key"
                )
            if pages == 0 or sizes.setdefault(key, pages) != pages:
                raise ValueError(
                    "a physical prefix segment must have one positive page count"
                )
            readers.add((seq, key))


@dataclass(frozen=True, slots=True)
class EvictionPlan(_Columns):
    """Device pages released after any listed device-to-host offloads drain."""

    evicted_seq_ids: tuple[int, ...] = ()
    freed_kv_page_ids: tuple[int, ...] = ()
    offload_device_page_ids: tuple[int, ...] = ()
    offload_host_page_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self._check_integer_columns()
        _unique("evicted seq_id", self.evicted_seq_ids)
        _unique("freed page", self.freed_kv_page_ids)
        _aligned(
            "offload", self.offload_device_page_ids, self.offload_host_page_ids
        )
        if not set(self.offload_device_page_ids).issubset(
            self.freed_kv_page_ids
        ):
            raise ValueError(
                "eviction offloads must refer to released device pages"
            )


@dataclass(frozen=True, slots=True)
class DmaTransferPlan(_Columns):
    """Whole KV pages in copy order within each direction and phase-local pool."""

    h2d_host_page_ids: tuple[int, ...] = ()
    h2d_device_page_ids: tuple[int, ...] = ()
    d2h_device_page_ids: tuple[int, ...] = ()
    d2h_host_page_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        self._check_integer_columns()
        _aligned("H2D", self.h2d_host_page_ids, self.h2d_device_page_ids)
        _aligned("D2H", self.d2h_device_page_ids, self.d2h_host_page_ids)


@dataclass(frozen=True, slots=True)
class StepCompletionEvents(_Columns):
    """Reasons and final decoded-token counts follow completed IDs then aborted IDs."""

    completed_seq_ids: tuple[int, ...] = ()
    aborted_seq_ids: tuple[int, ...] = ()
    stop_reasons: tuple[str, ...] = ()
    final_token_counts: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _integers("completed_seq_ids", self.completed_seq_ids)
        _integers("aborted_seq_ids", self.aborted_seq_ids)
        _integers("final_token_counts", self.final_token_counts)
        _require_type("stop_reasons", self.stop_reasons, tuple)
        _unique("terminal seq_id", self.completed_seq_ids, self.aborted_seq_ids)
        _aligned(
            "terminal event",
            self.completed_seq_ids + self.aborted_seq_ids,
            self.stop_reasons,
            self.final_token_counts,
        )
        for i, reason in enumerate(self.stop_reasons):
            _require_type("stop reason", reason, str)
            allowed = (
                ("stop", "length", "repetition")
                if i < len(self.completed_seq_ids)
                else ("aborted",)
            )
            if reason not in allowed:
                raise ValueError(
                    f"invalid stop reason {reason!r} for terminal event {i}"
                )


@dataclass(frozen=True, slots=True)
class StepPlan(_Record):
    """Active sequence and slot rows index a CSR table of device KV page IDs."""

    step_id: int
    phase: PhaseKey
    active_seq_ids: tuple[int, ...]
    slot_ids: tuple[int, ...]
    kv_page_table_flat: tuple[int, ...]
    kv_page_offsets: tuple[int, ...]
    admission: AdmissionDecision
    eviction: EvictionPlan
    dma: DmaTransferPlan
    completions: StepCompletionEvents

    def __post_init__(self) -> None:
        _integer("step_id", self.step_id)
        _require_type("phase", self.phase, PhaseKey)
        _require_type("admission", self.admission, AdmissionDecision)
        _require_type("eviction", self.eviction, EvictionPlan)
        _require_type("dma", self.dma, DmaTransferPlan)
        _require_type("completions", self.completions, StepCompletionEvents)
        _integers("active_seq_ids", self.active_seq_ids)
        _integers("slot_ids", self.slot_ids)
        _integers("kv_page_table_flat", self.kv_page_table_flat)
        _integers("kv_page_offsets", self.kv_page_offsets)
        _aligned("active row", self.active_seq_ids, self.slot_ids)
        _unique("active seq_id", self.active_seq_ids)
        _unique("slot_id", self.slot_ids)
        if self.eviction.offload_device_page_ids:
            offloads = zip(
                self.eviction.offload_device_page_ids,
                self.eviction.offload_host_page_ids,
            )
            copies = set(
                zip(self.dma.d2h_device_page_ids, self.dma.d2h_host_page_ids)
            )
            if any(pair not in copies for pair in offloads):
                raise ValueError("eviction offloads must appear in D2H copies")
        offsets = self.kv_page_offsets
        if len(offsets) != len(self.active_seq_ids) + 1:
            raise ValueError(
                "kv_page_offsets requires one boundary per row plus the end"
            )
        if offsets[0] != 0 or offsets[-1] != len(self.kv_page_table_flat):
            raise ValueError("kv_page_offsets must span the entire page table")
        if any(left > right for left, right in zip(offsets, offsets[1:])):
            raise ValueError("kv_page_offsets must be non-decreasing")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        v = _wire_object(cls, data)
        return cls(
            step_id=v["step_id"],
            phase=PhaseKey.from_dict(v["phase"]),
            active_seq_ids=_array("active_seq_ids", v["active_seq_ids"]),
            slot_ids=_array("slot_ids", v["slot_ids"]),
            kv_page_table_flat=_array(
                "kv_page_table_flat", v["kv_page_table_flat"]
            ),
            kv_page_offsets=_array("kv_page_offsets", v["kv_page_offsets"]),
            admission=AdmissionDecision.from_dict(v["admission"]),
            eviction=EvictionPlan.from_dict(v["eviction"]),
            dma=DmaTransferPlan.from_dict(v["dma"]),
            completions=StepCompletionEvents.from_dict(v["completions"]),
        )
