"""Manage each rank's batch-local query entries alongside its sequence table.

Responsibility: Bind and release worker-local query entries.
Owns: worker.query_book.
Depends on: Local sequence identity and query metadata.
Out of scope: Token page allocation or choosing admissions.
"""

from dataclasses import dataclass
from typing import Dict, MutableMapping, Optional, Set, Tuple

import torch

from batchgen.worker.state.sequence_table import SequenceTable

MODULE_CONTRACT = {
    "purpose": "Bind and release local query entries while SequenceTable owns slot identity.",
    "state_lifetime": "batch",
    "owned_mutable_state": ("worker.query_book",),
    "allowed_collaborators": ("batchgen.worker.state.sequence_table",),
}


@dataclass
class QueryBookEntry:
    encoded: Optional[Dict[str, torch.Tensor]] = None
    decoded_tokens: Optional[torch.Tensor] = None
    kv_token_budget: Optional[int] = None


def make_query_book_entry(sequence) -> QueryBookEntry:
    return QueryBookEntry(
        encoded={"input_ids": sequence.input_ids},
        decoded_tokens=sequence.decoded_tokens,
        kv_token_budget=sequence.kv_token_budget,
    )


def bind_query_book_slot(
    uuid: str,
    sequence,
    *,
    query_book: MutableMapping[int, QueryBookEntry],
    table: SequenceTable,
    local_idx: Optional[int] = None,
) -> int:
    """Bind ``uuid`` in ``table`` and refresh the slot's query-book entry.

    The slot binding (both maps and the free-slot allocator) is
    ``SequenceTable.bind``; this function owns only the query-book half.
    """
    if sequence is None:
        raise KeyError(f"Sequence with UUID {uuid} not found in global_batch")

    entry = make_query_book_entry(sequence)
    local_idx = table.bind(uuid, local_idx)
    query_book[local_idx] = entry
    return local_idx


def release_query_book_slot(
    uuid: str,
    *,
    query_book: MutableMapping[int, QueryBookEntry],
    table: SequenceTable,
) -> Optional[int]:
    """Unbind ``uuid`` from ``table`` and drop its query-book entry.

    Returns the freed slot, or ``None`` if ``uuid`` was not bound. Callers
    release the sequence's KV resources BEFORE this; see
    ``SequenceTable.unbind``.
    """
    local_idx = table.unbind(uuid)
    if local_idx is None:
        return None

    query_book.pop(local_idx, None)
    return local_idx


def refresh_query_book_entry(
    uuid: str,
    sequence,
    *,
    query_book: MutableMapping[int, QueryBookEntry],
    local_of,
) -> int:
    """Rebuild the query-book entry for an ALREADY-BOUND sequence.

    ``bind_query_book_slot`` creates a slot binding together with its first
    entry; this is the owner path for every later rebuild of the same slot's
    entry (migration receive, ON_HOLD resume, evicted re-entry).  A rebuild
    must never create a binding: a sequence without a bound local slot here
    means the caller skipped admission, so this raises instead of binding.
    ``local_of`` is the caller's slot resolver (``SequenceTable.local_of`` or
    an equivalent uuid -> slot lookup): the owner refuses an unbound uuid
    whichever view the caller holds, without reaching for worker state the
    caller does not already own.  Returns the slot whose entry was rebuilt.
    """
    if sequence is None:
        raise KeyError(f"Sequence with UUID {uuid} not found in global_batch")
    local_idx = local_of(uuid)
    if local_idx is None:
        raise KeyError(f"sequence has no bound local slot: {uuid}")
    query_book[local_idx] = make_query_book_entry(sequence)
    return local_idx


def ensure_query_book(worker) -> MutableMapping[int, QueryBookEntry]:
    """Build the holder's empty query book on the first bind of a batch.

    The holder's ``query_book`` attribute lifecycle (``None`` <-> dict) is
    owned here: construction and the per-batch reset go through
    ``reset_query_book``, and the first bind creates the dict through this
    function.  Returns the live mapping.
    """
    if worker.query_book is None:
        worker.query_book = {}
    return worker.query_book


def reset_query_book(worker) -> None:
    """Return the holder to the unbuilt state (construction/per-batch reset).

    ``None`` rather than ``{}`` deliberately: readers distinguish "no query
    book was built for this batch yet" from "a built book with no live
    entries", and ``ensure_query_book`` is the only builder.
    """
    worker.query_book = None


def bind_local_sequence_to_query_book(
    uuid: str,
    sequence,
    *,
    query_book: MutableMapping[int, QueryBookEntry],
    local_to_uuid_map: MutableMapping[int, str],
    uuid_to_local_map: MutableMapping[str, int],
    free_local_indices: Set[int],
    next_local_idx: int,
    local_idx: Optional[int] = None,
) -> Tuple[int, int]:
    """Pinned raw-container form of ``bind_query_book_slot``.

    Mutates the given containers in place through ``SequenceTable.adopting``
    and returns ``(local_idx, next_local_idx)``.
    """
    table = SequenceTable.adopting(
        local_to_uuid=local_to_uuid_map,
        uuid_to_local=uuid_to_local_map,
        free_local_indices=free_local_indices,
        next_local_idx=next_local_idx,
    )
    local_idx = bind_query_book_slot(
        uuid, sequence, query_book=query_book, table=table, local_idx=local_idx
    )
    return local_idx, table.next_local_idx


def release_local_query_slot(
    uuid: str,
    *,
    uuid_to_local_map: MutableMapping[str, int],
    local_to_uuid_map: MutableMapping[int, str],
    query_book: MutableMapping[int, QueryBookEntry],
    free_local_indices: Set[int],
) -> Optional[int]:
    """Pinned raw-container form of ``release_query_book_slot``."""
    table = SequenceTable.adopting(
        local_to_uuid=local_to_uuid_map,
        uuid_to_local=uuid_to_local_map,
        free_local_indices=free_local_indices,
        next_local_idx=0,
    )
    return release_query_book_slot(uuid, query_book=query_book, table=table)
