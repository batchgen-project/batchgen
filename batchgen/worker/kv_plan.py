"""Pure host/GPU KV capacity arithmetic of one ``BatchGenWorker``.

Responsibility: Compute KV demand and capacity verdicts and validate compressed page tables.
Owns: None (stateless).
Depends on: Caller-supplied page counts, pool geometry and sequence metadata.
Out of scope: Allocating pools or applying eviction decisions.

``kv_plan`` owns the capacity terms the worker used to compute inline,
in some cases twice:

* the per-node capacity verdict over gathered rank reports
  (``verdict_node_capacity``). The prefill admission preflight and the
  boundary growth preflight each carried a copy of the same loop; both now
  call this one definition. The same-node capacity-mismatch check is part
  of the verdict for both callers.
* the prefill owner demand in host pages (``prefill_owner_demand_pages``).
* the watermark credit for reclaimable retained prefix pages
  (``credit_reclaimable_pages``), the pure part only.
* the provisional GPU KV pool formula ``total * frac - used``
  (``provisional_pool_gb``), its single definition. Its worker call sites
  keep their intentionally different failure policies (warn-and-floor at
  startup sizing, fail-loud at the measured decode-entry sizing, raw value in
  the post-capture log) on the worker.
* the page-rounded effective host-KV chunk size (``effective_chunk_size``).
* the "this row has no next-token runway" predicate
  (``host_capacity_due``).
* pure-data CSR KV page-table projection and validation
  (``project_csr_page_table``, ``validate_csr_page_table``).

What it deliberately does NOT own: collectives (all_gather / all_reduce),
tensor ``.item()`` conversions, allocator transactions, coordinator reads and
their gating, logging, warnings and raises, the single-rank early returns of
the preflights, the adaptive chunk sizer, the prefill pool wave (callers pass
its already-computed page count), host growth pages (owned by
``SequenceEntry.get_host_growth_pages``), and KV geometry. The pure types
already extracted into ``worker/kv_manager.py`` stay there; this module only
adds new names. It holds no state.

Every input is a plain int, float or mapping; arithmetic is copied verbatim
from the worker, including its float-division rounding, so a multi-rank
consensus computed through it is bit-identical to the old inline code.

Imports: stdlib only (no torch, no batchgen).
"""

from __future__ import annotations

MODULE_CONTRACT = {
    "purpose": (
        "Pure host and GPU KV capacity arithmetic, per-node capacity verdicts, "
        "and CSR KV page-table projection."
    ),
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": (),
}

import math
from collections.abc import Sequence as SequenceABC
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


# ----------------------------------------------------- node capacity verdict


@dataclass(frozen=True)
class NodeCapacityReport:
    """One rank's gathered capacity row.

    ``free`` and ``total`` are ``-1`` on a rank that does not report the
    node's shared allocator (only the node leader does). ``snapshot_error``
    is non-zero when the rank's stats call failed.
    """

    node_id: int
    need: int
    free: int
    total: int
    snapshot_error: int


@dataclass(frozen=True)
class NodeCapacityVerdict:
    """Local (pre-reduction) verdict over all gathered rows.

    ``ok``: every node's summed need fits its free and total pages and the
    snapshot is sound. ``rows_usable`` / ``rows`` are only tracked when the
    caller asked for them (``want_rows=True``); otherwise both are ``None``.
    ``rows`` maps node id to ``(need, free)`` and is ``None`` when the
    snapshot is unusable (a stats failure, a node with no capacity report,
    or two reports of one node that disagree).
    """

    ok: bool
    rows_usable: Optional[bool]
    rows: Optional[Dict[int, Tuple[int, int]]]


def verdict_node_capacity(
    reports: Iterable[NodeCapacityReport], *, want_rows: bool
) -> NodeCapacityVerdict:
    """Aggregate gathered rank reports per node and decide whether they fit.

    Iteration order is the gather order, and dict insertion order follows
    it, exactly as the worker's inline loops did.
    """
    node_needs: Dict[int, int] = {}
    node_capacity: Dict[int, Tuple[int, int]] = {}
    ok = True
    # A rejection that is merely "short of pages" is retryable by reclaim; a
    # broken snapshot is not, and the two must not be confused.
    rows_usable = True
    for report in reports:
        reported_node = report.node_id
        node_needs[reported_node] = node_needs.get(reported_node, 0) + report.need
        if report.snapshot_error != 0:
            ok = False
            rows_usable = False
        if report.free >= 0:
            capacity = (report.free, report.total)
            previous = node_capacity.get(reported_node)
            if previous is not None and previous != capacity:
                ok = False
                rows_usable = False
            node_capacity[reported_node] = capacity
    for node, needed in node_needs.items():
        free_total = node_capacity.get(node)
        if free_total is None:
            ok = False
            rows_usable = False
            continue
        free_pages, total_pages = free_total
        if needed < 0 or needed > free_pages or needed > total_pages:
            ok = False
    if not want_rows:
        return NodeCapacityVerdict(ok=ok, rows_usable=None, rows=None)
    if not rows_usable:
        return NodeCapacityVerdict(ok=ok, rows_usable=False, rows=None)
    return NodeCapacityVerdict(
        ok=ok,
        rows_usable=True,
        rows={
            node: (needed, node_capacity[node][0])
            for node, needed in node_needs.items()
        },
    )


# ------------------------------------------------------- prefill owner demand


def prefill_owner_demand_pages(
    owner_request_tokens: Iterable[int],
    *,
    page_size: int,
    pool_segment_pages: int,
    kda_record_pages_per_sequence: int = 0,
) -> int:
    """Host pages one rank's prefill owner requests need.

    ``pool_segment_pages`` is the prefill pool wave's computed-segment page
    count, already computed by the caller (and 0 for a rank with no owner
    demand: only the wave's host-KV leader allocates the segments).

    ``kda_record_pages_per_sequence`` is the per-sequence KDA state record
    reservation: every owned sequence reserves exactly that many
    pages in the same transaction as its KV pages -- including a sequence
    whose KV demand is 0 tokens (a fully attached prefix still needs its
    record). 0 for a model without recurrent state.
    """
    tokens_list = list(owner_request_tokens)
    return (
        sum(math.ceil(tokens / page_size) for tokens in tokens_list)
        + pool_segment_pages
        + int(kda_record_pages_per_sequence) * len(tokens_list)
    )


# ------------------------------------------------- watermark reclaim credit


def credit_reclaimable_pages(
    stats: Mapping[str, int], releasable: int
) -> Mapping[str, int]:
    """Report ``releasable`` retained prefix pages as free, not as pressure.

    Returns ``stats`` itself (not a copy) when there is nothing to credit;
    otherwise a new dict with ``num_used_pages`` / ``num_free_pages`` moved
    by the credited count, ``num_reclaimable_prefix_pages`` set, and
    ``free_percent`` recomputed.
    """
    releasable = max(0, releasable)
    if releasable == 0:
        return stats
    total = int(stats["num_total_pages"])
    used = int(stats["num_used_pages"])
    # A retained page is charged to `used`, so crediting it moves the same
    # count. Clamped so a stale read can never make `used` negative or
    # free% exceed 100 -- a watermark fed an impossible snapshot would
    # preempt decode on every step.
    credited = min(releasable, used)
    free = int(stats["num_free_pages"]) + credited
    updated = dict(stats)
    updated["num_used_pages"] = used - credited
    updated["num_free_pages"] = free
    updated["num_reclaimable_prefix_pages"] = credited
    updated["free_percent"] = (
        int((free / total) * 100) if total > 0 else 100
    )
    return updated


# ----------------------------------------------------- provisional pool size


def provisional_pool_gb(
    total_gb: float,
    frac: float,
    used_gb: float,
    *,
    floor_gb: Optional[float],
) -> float:
    """Provisional GPU KV pool size: ``total * frac - used``.

    ``floor_gb=None`` returns the raw value, non-positive included; the
    caller decides (fail-loud). A float ``floor_gb`` is substituted when the
    raw value is non-positive (``<= 0``, so a NaN passes through unchanged,
    as it did inline). Warnings and raises stay at the call sites.
    """
    size_gb = total_gb * frac - used_gb
    if floor_gb is not None and size_gb <= 0:
        return floor_gb
    return size_gb


# ------------------------------------------------------ host-KV chunk sizing


def effective_chunk_size(
    chunk: int,
    *,
    page_size: int,
    max_step_tokens: int = 1,
    lookahead_depth: int = 1,
) -> int:
    """Page-rounded runway for in-flight advance, next write and growth cycle."""
    if page_size < 1 or max_step_tokens < 1 or lookahead_depth < 0:
        raise ValueError("invalid decode step runway")
    chunk = max(chunk, (lookahead_depth + 2) * max_step_tokens)
    return (chunk + page_size - 1) // page_size * page_size


def host_capacity_due(
    host_token_capacity: int, current_context_length: int, *,
    kv_token_budget: int, max_step_tokens: int = 1, lookahead_depth: int = 0,
) -> bool:
    """Check the same budget-capped endpoint as decode admission, including in-flight advance."""
    if max_step_tokens < 1 or lookahead_depth < 0:
        raise ValueError("invalid decode step runway")
    endpoint = current_context_length + (lookahead_depth + 1) * max_step_tokens
    return host_token_capacity < min(endpoint, kv_token_budget)


# ------------------------------------------------------- CSR KV page tables


def validate_csr_page_table(
    num_rows: int,
    kv_page_table_flat: Tuple[int, ...],
    kv_page_offsets: Tuple[int, ...],
) -> None:
    """Validate immutable CSR page-table invariants for ``num_rows`` rows."""
    if type(num_rows) is not int:
        raise TypeError(f"num_rows must be int, got {type(num_rows).__name__}")
    if num_rows < 0:
        raise ValueError(f"num_rows must be non-negative: {num_rows}")
    if type(kv_page_table_flat) is not tuple:
        raise TypeError(
            f"kv_page_table_flat must be tuple, got {type(kv_page_table_flat).__name__}"
        )
    if type(kv_page_offsets) is not tuple:
        raise TypeError(
            f"kv_page_offsets must be tuple, got {type(kv_page_offsets).__name__}"
        )
    for page_id in kv_page_table_flat:
        if type(page_id) is not int:
            raise TypeError(
                f"kv_page_table_flat entries must be int, got {type(page_id).__name__}"
            )
        if page_id < 0:
            raise ValueError(
                f"kv_page_table_flat entries must be non-negative: {page_id}"
            )
    for offset in kv_page_offsets:
        if type(offset) is not int:
            raise TypeError(
                f"kv_page_offsets entries must be int, got {type(offset).__name__}"
            )
        if offset < 0:
            raise ValueError(
                f"kv_page_offsets entries must be non-negative: {offset}"
            )
    if len(kv_page_offsets) != num_rows + 1:
        raise ValueError(
            f"kv_page_offsets length {len(kv_page_offsets)} must equal "
            f"num_rows + 1 ({num_rows + 1})"
        )
    if kv_page_offsets[0] != 0 or kv_page_offsets[-1] != len(kv_page_table_flat):
        raise ValueError("kv_page_offsets must span the entire kv_page_table_flat")
    if any(
        left > right
        for left, right in zip(kv_page_offsets, kv_page_offsets[1:])
    ):
        raise ValueError("kv_page_offsets must be non-decreasing")


def project_csr_page_table(
    active_seq_ids: Tuple[int, ...],
    page_tables: Mapping[int, Sequence[int]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Pack per-sequence device KV page lists into immutable CSR tuples.

    Rows follow the exact order of ``active_seq_ids``, and pages within each
    row preserve their logical order. ``page_tables`` keys must match
    ``active_seq_ids`` exactly with no missing or surplus entries.
    """
    if type(active_seq_ids) is not tuple:
        raise TypeError(
            f"active_seq_ids must be tuple, got {type(active_seq_ids).__name__}"
        )
    if not isinstance(page_tables, Mapping):
        raise TypeError("page_tables must be a mapping")

    seen_active: set[int] = set()
    for seq_id in active_seq_ids:
        if type(seq_id) is not int:
            raise TypeError(
                f"active seq_id must be int, got {type(seq_id).__name__}"
            )
        if seq_id < 0:
            raise ValueError(f"active seq_id must be non-negative: {seq_id}")
        if seq_id in seen_active:
            raise ValueError(f"duplicate active seq_id: {seq_id}")
        seen_active.add(seq_id)

    table_keys: set[int] = set()
    for key in page_tables:
        if type(key) is not int:
            raise TypeError(
                f"page_tables key must be int, got {type(key).__name__}"
            )
        if key < 0:
            raise ValueError(f"page_tables key must be non-negative: {key}")
        table_keys.add(key)

    if table_keys != seen_active:
        missing = sorted(seen_active - table_keys)
        extra = sorted(table_keys - seen_active)
        raise ValueError(
            f"page_tables keys mismatch active_seq_ids: "
            f"missing={missing}, extra={extra}"
        )

    flat: List[int] = []
    offsets: List[int] = [0]
    for seq_id in active_seq_ids:
        row = page_tables[seq_id]
        if not isinstance(row, SequenceABC) or isinstance(
            row, (str, bytes, bytearray)
        ):
            raise TypeError(
                f"page table for seq_id {seq_id} must be an ordered sequence of ints"
            )
        for page_id in row:
            if type(page_id) is not int:
                raise TypeError(
                    f"page ID for seq_id {seq_id} must be int, "
                    f"got {type(page_id).__name__}"
                )
            if page_id < 0:
                raise ValueError(
                    f"page ID for seq_id {seq_id} must be non-negative: {page_id}"
                )
            flat.append(page_id)
        offsets.append(len(flat))

    flat_tuple = tuple(flat)
    offsets_tuple = tuple(offsets)
    validate_csr_page_table(len(active_seq_ids), flat_tuple, offsets_tuple)
    return flat_tuple, offsets_tuple
