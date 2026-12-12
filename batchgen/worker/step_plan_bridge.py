"""Pure-data bridge assembling and verifying ``StepPlan`` snapshots.

Responsibility: Build immutable step snapshots and check page tables and prefix charges against them.
Owns: None (stateless).
Depends on: Step plan records, KV projections, sequence rows and prefix accounting.
Out of scope: Mutating live worker state or executing the plan.

Connects read-only projections from ``SequenceTable``, ``SharedPrefixLedger``,
and ``kv_plan`` to the immutable ``batchgen.contracts.step_plan.StepPlan``
contract for shadow-mode replay and cross-language parity checks.

Runtime imports: stdlib, ``batchgen.contracts.step_plan``, and
``batchgen.worker.kv_plan`` (zero ``torch``, zero worker facade).
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Assemble and validate immutable StepPlan snapshots from pure-data "
        "worker state projections for shadow-mode replay."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (
        "batchgen.contracts.step_plan",
        "batchgen.worker.kv_plan",
    ),
}

from typing import Mapping, Optional, Sequence, Tuple

from batchgen.contracts.step_plan import (
    AdmissionDecision,
    DmaTransferPlan,
    EvictionPlan,
    PhaseKey,
    StepCompletionEvents,
    StepPlan,
)
from batchgen.worker.kv_plan import (
    project_csr_page_table,
    validate_csr_page_table,
)

__all__ = [
    "MODULE_CONTRACT",
    "build_step_plan",
    "project_csr_page_table",
    "validate_csr_page_table",
    "verify_step_plan_page_tables",
    "verify_step_plan_prefix_columns",
]


def _unpack_active_rows(
    active_rows: Tuple[Tuple[int, ...], Tuple[int, ...]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    if type(active_rows) is not tuple or len(active_rows) != 2:
        raise TypeError("active_rows must be a 2-tuple of (active_seq_ids, slot_ids)")
    active_seq_ids, slot_ids = active_rows
    if type(active_seq_ids) is not tuple or type(slot_ids) is not tuple:
        raise TypeError("active_rows elements must be tuples of non-negative ints")
    return active_seq_ids, slot_ids


def _unpack_prefix_columns(
    prefix_columns: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    if type(prefix_columns) is not tuple or len(prefix_columns) != 3:
        raise TypeError(
            "prefix_columns must be a 3-tuple of (prefix_seq_ids, prefix_keys, prefix_pages)"
        )
    prefix_seq_ids, prefix_keys, prefix_pages = prefix_columns
    if (
        type(prefix_seq_ids) is not tuple
        or type(prefix_keys) is not tuple
        or type(prefix_pages) is not tuple
    ):
        raise TypeError("prefix_columns elements must be tuples of non-negative ints")
    return prefix_seq_ids, prefix_keys, prefix_pages


def build_step_plan(
    *,
    step_id: int,
    phase: PhaseKey,
    active_rows: Tuple[Tuple[int, ...], Tuple[int, ...]],
    page_tables: Mapping[int, Sequence[int]],
    prefix_columns: Tuple[
        Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]
    ] = ((), (), ()),
    admitted_seq_ids: Tuple[int, ...] = (),
    rejected_seq_ids: Tuple[int, ...] = (),
    deferred_seq_ids: Tuple[int, ...] = (),
    kv_token_budgets: Tuple[int, ...] = (),
    eviction: Optional[EvictionPlan] = None,
    dma: Optional[DmaTransferPlan] = None,
    completions: Optional[StepCompletionEvents] = None,
) -> StepPlan:
    """Assemble and validate an immutable ``StepPlan`` from pure-data projections."""
    active_seq_ids, slot_ids = _unpack_active_rows(active_rows)
    prefix_seq_ids, prefix_keys, prefix_pages = _unpack_prefix_columns(prefix_columns)

    if eviction is None:
        eviction_plan = EvictionPlan()
    elif isinstance(eviction, EvictionPlan):
        eviction_plan = eviction
    else:
        raise TypeError(
            f"eviction must be EvictionPlan or None, got {type(eviction).__name__}"
        )

    if dma is None:
        dma_plan = DmaTransferPlan()
    elif isinstance(dma, DmaTransferPlan):
        dma_plan = dma
    else:
        raise TypeError(
            f"dma must be DmaTransferPlan or None, got {type(dma).__name__}"
        )

    if completions is None:
        completion_events = StepCompletionEvents()
    elif isinstance(completions, StepCompletionEvents):
        completion_events = completions
    else:
        raise TypeError(
            f"completions must be StepCompletionEvents or None, "
            f"got {type(completions).__name__}"
        )

    kv_page_table_flat, kv_page_offsets = project_csr_page_table(
        active_seq_ids, page_tables
    )
    admission = AdmissionDecision(
        admitted_seq_ids=admitted_seq_ids,
        rejected_seq_ids=rejected_seq_ids,
        deferred_seq_ids=deferred_seq_ids,
        kv_token_budgets=kv_token_budgets,
        prefix_seq_ids=prefix_seq_ids,
        prefix_keys=prefix_keys,
        prefix_pages=prefix_pages,
    )
    return StepPlan(
        step_id=step_id,
        phase=phase,
        active_seq_ids=active_seq_ids,
        slot_ids=slot_ids,
        kv_page_table_flat=kv_page_table_flat,
        kv_page_offsets=kv_page_offsets,
        admission=admission,
        eviction=eviction_plan,
        dma=dma_plan,
        completions=completion_events,
    )


def verify_step_plan_page_tables(
    plan: StepPlan,
    page_tables: Mapping[int, Sequence[int]],
) -> None:
    """Require a ``StepPlan``'s CSR page table to match ``page_tables`` exactly."""
    if not isinstance(plan, StepPlan):
        raise TypeError(f"plan must be StepPlan, got {type(plan).__name__}")
    expected_flat, expected_offsets = project_csr_page_table(
        plan.active_seq_ids, page_tables
    )
    if plan.kv_page_table_flat != expected_flat:
        raise ValueError(
            f"kv_page_table_flat mismatch: expected {expected_flat}, "
            f"got {plan.kv_page_table_flat}"
        )
    if plan.kv_page_offsets != expected_offsets:
        raise ValueError(
            f"kv_page_offsets mismatch: expected {expected_offsets}, "
            f"got {plan.kv_page_offsets}"
        )


def verify_step_plan_prefix_columns(
    plan: StepPlan,
    prefix_columns: Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]],
) -> None:
    """Require a ``StepPlan``'s admission prefix columns to match ``prefix_columns``."""
    if not isinstance(plan, StepPlan):
        raise TypeError(f"plan must be StepPlan, got {type(plan).__name__}")
    expected_seq_ids, expected_keys, expected_pages = _unpack_prefix_columns(
        prefix_columns
    )
    actual = (
        plan.admission.prefix_seq_ids,
        plan.admission.prefix_keys,
        plan.admission.prefix_pages,
    )
    expected = (expected_seq_ids, expected_keys, expected_pages)
    if actual != expected:
        raise ValueError(
            f"admission prefix columns mismatch: expected {expected}, got {actual}"
        )
