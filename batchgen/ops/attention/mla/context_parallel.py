# ---------------------------------------------------------------------------- #
#  BatchGen                                                                      #
#  Copyright (c) 2025-2026 BatchGen Team                                         #
#                                                                               #
#  licensed under the apache license, version 2.0 (the "license");              #
# ---------------------------------------------------------------------------- #

"""Which rank of a decode context-parallel group holds each KV token.

Decode context parallel (the decode attention slot's ``kv_shard =
"context_parallel"``) keeps every sequence on all ``G`` ranks of its attention
group but stores each KV token on exactly one of them. Tokens are dealt out in
runs of ``interleave`` consecutive positions, cyclically over the group:

    run(t)   = t // interleave
    owner(t) = run(t) % G
    local(t) = (run(t) // G) * interleave + t % interleave

``interleave == 1`` is the cyclic layout flashinfer's DCP kernels expect
(rank ``r`` holds the tokens with ``t mod G == r``); ``interleave == page_size``
gives every KV page to one rank whole, so a rank's pages are a filtered list of
the sequence's pages and the host-to-device restore copies whole pages.

``local`` numbers a rank's own tokens 0, 1, 2, ... in global order, so a rank's
local KV is a dense prefix of ``local_length`` tokens and its attention over
them is the partial softmax the group merges by log-sum-exp.

Pure arithmetic (no torch, no worker): every identity here is exact and is
checked exhaustively off the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence


class ContextParallelError(ValueError):
    """A context-parallel geometry or index outside this module's contract."""


@dataclass(frozen=True)
class KVOwnership:
    """Token ownership in one decode context-parallel group."""

    group_size: int
    interleave: int

    def __post_init__(self) -> None:
        for name in ("group_size", "interleave"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ContextParallelError(
                    f"{name} must be a positive int, got {value!r}"
                )
        if self.group_size < 2:
            raise ContextParallelError(
                "context parallel needs a group of at least 2 ranks, got "
                f"{self.group_size}"
            )

    def _check_token(self, token: int) -> None:
        if not isinstance(token, int) or isinstance(token, bool) or token < 0:
            raise ContextParallelError(f"token position must be >= 0, got {token!r}")

    def _check_rank(self, rank: int) -> None:
        if not isinstance(rank, int) or isinstance(rank, bool) or not (
            0 <= rank < self.group_size
        ):
            raise ContextParallelError(
                f"rank {rank!r} is outside the group of {self.group_size}"
            )

    def owner(self, token: int) -> int:
        """The group rank that stores global token position ``token``."""
        self._check_token(token)
        return (token // self.interleave) % self.group_size

    def local_position(self, token: int) -> int:
        """``token``'s position in its owner's local KV."""
        self._check_token(token)
        run = token // self.interleave
        return (run // self.group_size) * self.interleave + token % self.interleave

    def local_length(self, length: int, rank: int) -> int:
        """Tokens of a ``length``-token sequence that ``rank`` stores."""
        self._check_token(length)
        self._check_rank(rank)
        full_cycles, rest = divmod(length, self.interleave * self.group_size)
        in_rest = min(max(rest - rank * self.interleave, 0), self.interleave)
        return full_cycles * self.interleave + in_rest

    def global_position(self, local: int, rank: int) -> int:
        """Inverse of ``local_position`` for tokens of ``rank``."""
        self._check_token(local)
        self._check_rank(rank)
        cycle, offset = divmod(local, self.interleave)
        return (cycle * self.group_size + rank) * self.interleave + offset

    def owned_pages(self, num_pages: int, page_size: int, rank: int) -> List[int]:
        """Indices of a sequence's ``num_pages`` KV pages that ``rank`` holds
        whole. Defined only when every page belongs to one rank, i.e. when
        ``interleave`` is a multiple of ``page_size``."""
        self._check_token(num_pages)
        self._check_rank(rank)
        if not isinstance(page_size, int) or page_size < 1:
            raise ContextParallelError(f"page_size must be >= 1, got {page_size!r}")
        if self.interleave % page_size:
            raise ContextParallelError(
                f"interleave {self.interleave} splits {page_size}-token pages "
                "between ranks; whole-page ownership needs a multiple of the "
                "page size"
            )
        pages_per_run = self.interleave // page_size
        return [
            page for page in range(num_pages)
            if (page // pages_per_run) % self.group_size == rank
        ]

    def _check_whole_page(self, page_size: int) -> int:
        """Pages-per-run of a whole-page ownership (see ``owned_pages``)."""
        if not isinstance(page_size, int) or page_size < 1:
            raise ContextParallelError(f"page_size must be >= 1, got {page_size!r}")
        if self.interleave % page_size:
            raise ContextParallelError(
                f"interleave {self.interleave} splits {page_size}-token pages "
                "between ranks; whole-page ownership needs a multiple of the "
                "page size"
            )
        return self.interleave // page_size

    def local_page_count(self, num_pages: int, page_size: int, rank: int) -> int:
        """``len(owned_pages(num_pages, page_size, rank))`` in O(1).

        The pages a rank holds of a ``num_pages``-page sequence, i.e. its
        device page demand under context parallel. Non-increasing in ``rank``:
        page 0 is always rank 0's, so rank 0 holds the most pages of EVERY
        sequence and is the group's binding rank for admission.
        """
        self._check_token(num_pages)
        self._check_rank(rank)
        pages_per_run = self._check_whole_page(page_size)
        full_cycles, rest = divmod(num_pages, pages_per_run * self.group_size)
        in_rest = min(max(rest - rank * pages_per_run, 0), pages_per_run)
        return full_cycles * pages_per_run + in_rest

    def global_page_of_local(self, local_page: int, page_size: int, rank: int) -> int:
        """The global page index that ``rank``'s local page holds.

        The page-table invariant under context parallel: local page ``j`` of
        rank ``r`` holds global page ``(j // ppr * G + r) * ppr + j % ppr``
        (``= j * G + r`` when the interleave is one page).
        """
        self._check_token(local_page)
        self._check_rank(rank)
        pages_per_run = self._check_whole_page(page_size)
        cycle, offset = divmod(local_page, pages_per_run)
        return (cycle * self.group_size + rank) * pages_per_run + offset


# --------------------------------------------------------------------------- #
#  The one page-demand conversion (K3: exact identities, both layouts)        #
# --------------------------------------------------------------------------- #
def pages_on_rank(
    num_pages: int,
    page_size: int,
    ownership: Optional[KVOwnership],
    rank: int,
) -> int:
    """Device pages ``rank`` needs for a sequence of ``num_pages`` GLOBAL pages.

    THE conversion between a sequence's global page count and one rank's
    physical page demand. Every admission, preflight, and capacity site that
    compares a page demand against a pool's free pages must come through here
    (or ``binding_page_demand`` / ``local_page_delta``). ``ownership is None``
    is the replicated layout: local == global, bit-identical to the pre-DCP
    arithmetic.
    """
    if not isinstance(num_pages, int) or isinstance(num_pages, bool) or num_pages < 0:
        raise ContextParallelError(f"num_pages must be >= 0, got {num_pages!r}")
    if ownership is None:
        return num_pages
    return ownership.local_page_count(num_pages, page_size, rank)


def binding_page_demand(
    num_pages: int, page_size: int, ownership: Optional[KVOwnership]
) -> int:
    """The group's binding (largest) per-rank demand: rank 0's page count.

    ``local_page_count`` is non-increasing in the rank (page 0 is rank 0's),
    so rank 0 maximizes the demand of every sequence simultaneously and the
    group admits against rank 0's pool. Replicated (``None``): identity.
    """
    if ownership is None:
        if not isinstance(num_pages, int) or isinstance(num_pages, bool) or num_pages < 0:
            raise ContextParallelError(f"num_pages must be >= 0, got {num_pages!r}")
        return num_pages
    return ownership.local_page_count(num_pages, page_size, 0)


def local_page_delta(
    before_pages: int,
    after_pages: int,
    page_size: int,
    ownership: Optional[KVOwnership],
    rank: int,
) -> int:
    """Pages ``rank`` must ADD when a sequence grows ``before -> after`` pages.

    Computed as a difference of absolutes because the per-rank counts are not
    additive in the global delta (``ceil`` boundaries fall on different
    ranks). Replicated: ``after - before``.
    """
    if after_pages < before_pages:
        raise ContextParallelError(
            f"page growth must not shrink: {before_pages} -> {after_pages}"
        )
    return (
        pages_on_rank(after_pages, page_size, ownership, rank)
        - pages_on_rank(before_pages, page_size, ownership, rank)
    )


def owned_page_rows(
    ownership: Optional[KVOwnership],
    rank: int,
    tables: Sequence[Sequence[int]],
    counts: Sequence[int],
    page_size: int,
) -> List[List[int]]:
    """Filter per-sequence GLOBAL page-id rows down to ``rank``'s owned pages.

    ``tables[i]`` lists sequence ``i``'s pages (e.g. its host KV page ids) in
    global page order; ``counts[i]`` is the rank's LOCAL device page count for
    that sequence. Row ``i`` of the result holds the ``counts[i]`` page ids the
    rank restores, in local page order (local page ``j`` holds global page
    ``global_page_of_local(j)``). Replicated (``None``): the leading
    ``counts[i]`` pages, exactly today's host restore.
    """
    if len(tables) != len(counts):
        raise ContextParallelError(
            f"owned_page_rows: {len(tables)} rows but {len(counts)} counts"
        )
    rows: List[List[int]] = []
    for row_idx, (table, count) in enumerate(zip(tables, counts)):
        count = int(count)
        if count < 0:
            raise ContextParallelError(
                f"owned_page_rows: negative page count {count} for row {row_idx}"
            )
        if ownership is None:
            if count > len(table):
                raise ContextParallelError(
                    f"owned_page_rows: row {row_idx} needs {count} pages but "
                    f"holds {len(table)}"
                )
            rows.append([int(page) for page in table[:count]])
            continue
        picked: List[int] = []
        for local_page in range(count):
            global_page = ownership.global_page_of_local(local_page, page_size, rank)
            if global_page >= len(table):
                raise ContextParallelError(
                    f"owned_page_rows: row {row_idx} local page {local_page} "
                    f"maps to global page {global_page}, beyond the "
                    f"{len(table)}-page table"
                )
            picked.append(int(table[global_page]))
        rows.append(picked)
    return rows
