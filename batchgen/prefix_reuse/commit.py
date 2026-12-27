"""Publish and retain page-aligned Host-KV prefixes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence


def _is_contiguous_cpu_int_tensor(value: object) -> bool:
    device = getattr(value, "device", None)
    if device is None or getattr(device, "type", None) != "cpu":
        return False
    dim = getattr(value, "dim", None)
    is_contiguous = getattr(value, "is_contiguous", None)
    if not callable(dim) or not callable(is_contiguous):
        return False
    if int(dim()) != 1 or not bool(is_contiguous()):
        return False
    return str(getattr(value, "dtype", "")) in ("torch.int32", "torch.int64")


@dataclass(frozen=True)
class PrefixCommitRequest:
    namespace_digest: tuple[int, int, int, int]
    token_ids: object
    commit_tokens: int
    publish_boundary_tokens: int
    page_ids_by_group: dict[int, list[int]]
    base_attachment_handle: int = 0
    base_attached_tokens: int = 0

    def commit(self, coordinator: object):
        groups = [
            (group_id, page_ids)
            for group_id, page_ids in sorted(self.page_ids_by_group.items())
        ]
        if self.base_attachment_handle:
            suffix_fn = getattr(
                coordinator, "commit_prefix_suffix_page_ids", None
            )
            if not callable(suffix_fn):
                raise RuntimeError(
                    "prefix coordinator does not support suffix commits from "
                    "an existing attachment handle"
                )
            return suffix_fn(
                list(self.namespace_digest),
                int(self.base_attachment_handle),
                self.token_ids,
                int(self.commit_tokens),
                groups,
                True,
            )
        return coordinator.commit_prefix_page_ids(
            list(self.namespace_digest),
            self.token_ids,
            int(self.commit_tokens),
            groups,
            True,
        )

    def capacity_requirements(self) -> tuple[int, int, int]:
        new_tokens = max(
            0, int(self.commit_tokens) - int(self.base_attached_tokens)
        )
        nodes = new_tokens // self.publish_boundary_tokens
        return (
            nodes,
            nodes * len(self.page_ids_by_group),
            sum(len(pages) for pages in self.page_ids_by_group.values()),
        )


def aligned_prefix_tokens(total_tokens: int, boundary_tokens: int) -> int:
    boundary = int(boundary_tokens)
    if boundary <= 0:
        raise ValueError("boundary_tokens must be positive")
    tokens = max(0, int(total_tokens))
    return (tokens // boundary) * boundary


def build_prefix_commit_request(
    *,
    namespace_digest: Sequence[int],
    token_ids: Sequence[int] | object,
    publish_boundary_tokens: int,
    pages_by_group: Mapping[int, Sequence[int | object]],
    base_attachment_handle: int = 0,
    base_attached_tokens: int = 0,
    total_tokens: int | None = None,
) -> PrefixCommitRequest | None:
    if base_attachment_handle:
        if base_attached_tokens <= 0:
            raise ValueError(
                "base_attached_tokens must be positive when "
                "base_attachment_handle is set"
            )
        if base_attached_tokens % int(publish_boundary_tokens) != 0:
            raise ValueError(
                "base_attached_tokens must align to publish_boundary_tokens"
            )
        token_len = (
            int(total_tokens)
            if total_tokens is not None
            else int(base_attached_tokens) + len(token_ids)
        )
    else:
        token_len = (
            int(total_tokens) if total_tokens is not None else len(token_ids)
        )
    commit_tokens = aligned_prefix_tokens(token_len, publish_boundary_tokens)
    if commit_tokens == 0 or (
        base_attachment_handle and commit_tokens <= int(base_attached_tokens)
    ):
        return None
    page_ids = {
        int(group_id): [_page_id(page) for page in pages]
        for group_id, pages in pages_by_group.items()
    }
    if not page_ids or any(not pages for pages in page_ids.values()):
        raise ValueError("prefix commit requires pages for every KV group")
    prepared_tokens = (
        token_ids
        if _is_contiguous_cpu_int_tensor(token_ids)
        else [int(token_id) for token_id in token_ids]
    )
    return PrefixCommitRequest(
        namespace_digest=tuple(int(value) for value in namespace_digest),
        token_ids=prepared_tokens,
        commit_tokens=commit_tokens,
        publish_boundary_tokens=int(publish_boundary_tokens),
        page_ids_by_group=page_ids,
        base_attachment_handle=int(base_attachment_handle),
        base_attached_tokens=int(base_attached_tokens),
    )


def collect_batch_group_pages_for_commit(
    *,
    worker_views_by_group: Mapping[int, object],
    sequence_commit_specs: Sequence[tuple[int, int, int]],
    raw_page_tokens_by_group: Mapping[int, int],
) -> dict[int, dict[int, list[int]]]:
    """Batch-fetch Host KV page tables once per KV group for commit specs.

    Each spec is ``(sequence_id, start_tokens, commit_tokens)`` and returns the
    pages covering ``[start_tokens, commit_tokens)`` for every KV group.
    """
    if not sequence_commit_specs:
        return {}
    sids = [int(spec[0]) for spec in sequence_commit_specs]
    result: dict[int, dict[int, list[int]]] = {sid: {} for sid in sids}
    for group_id, raw_page_tokens in sorted(raw_page_tokens_by_group.items()):
        worker_view = worker_views_by_group.get(int(group_id))
        if worker_view is None:
            raise RuntimeError(
                f"missing Host KV worker view for prefix group {group_id}"
            )
        page_tokens = int(raw_page_tokens)
        if page_tokens <= 0:
            raise RuntimeError(
                f"prefix group {group_id} has non-positive raw_page_tokens"
            )
        tables = worker_view.build_page_table(sids)
        for (sid, start_tokens, commit_tokens), logical_pages in zip(
            sequence_commit_specs, tables, strict=True
        ):
            sid_int = int(sid)
            start = int(start_tokens)
            end = int(commit_tokens)
            if start < 0 or end < start:
                raise RuntimeError(
                    f"invalid prefix commit token range [{start}, {end}) "
                    f"for sequence {sid_int}"
                )
            if start % page_tokens != 0 or end % page_tokens != 0:
                raise RuntimeError(
                    f"prefix group {group_id} cannot represent "
                    f"[{start}, {end}) tokens"
                )
            start_page = start // page_tokens
            end_page = end // page_tokens
            expected_pages = end_page - start_page
            pages = [int(page) for page in logical_pages[start_page:end_page]]
            if len(pages) != expected_pages:
                raise RuntimeError(
                    f"prefix group {group_id} has {len(pages)} pages in "
                    f"[{start_page}, {end_page}) for sequence {sid_int}, "
                    f"expected {expected_pages}"
                )
            result[sid_int][int(group_id)] = pages
    return result


def collect_group_pages_for_commit(
    *,
    worker_views_by_group: Mapping[int, object],
    sequence_id: int,
    commit_tokens: int,
    raw_page_tokens_by_group: Mapping[int, int],
) -> dict[int, list[int]]:
    return collect_batch_group_pages_for_commit(
        worker_views_by_group=worker_views_by_group,
        sequence_commit_specs=((int(sequence_id), 0, int(commit_tokens)),),
        raw_page_tokens_by_group=raw_page_tokens_by_group,
    )[int(sequence_id)]


def retain_inserted_prefix_pages(
    *,
    commit_result: object,
    request: PrefixCommitRequest,
    worker_views_by_group: Mapping[int, object],
    sequence_id: int,
) -> dict[int, list[int]]:
    """Transfer only coordinator-confirmed new pages to resident ownership."""

    inserted: dict[int, list[int]] = {}
    for group_pages in commit_result.inserted_group_pages:
        group_id = int(group_pages.group_id)
        if group_id in inserted:
            raise RuntimeError(
                f"duplicate inserted prefix group {group_id} in commit result"
            )
        page_ids = [_page_id(page) for page in group_pages.pages]
        requested = set(request.page_ids_by_group.get(group_id, ()))
        if not requested or any(page not in requested for page in page_ids):
            raise RuntimeError(
                f"coordinator returned unrequested pages for prefix group {group_id}"
            )
        if len(page_ids) != len(set(page_ids)):
            raise RuntimeError(
                f"coordinator returned duplicate pages for prefix group {group_id}"
            )
        if page_ids:
            worker_view = worker_views_by_group.get(group_id)
            if worker_view is None:
                raise RuntimeError(
                    f"missing Host KV worker view for prefix group {group_id}"
                )
            retained = [
                int(page)
                for page in worker_view.retain_sequence_pages(
                    int(sequence_id), page_ids
                )
            ]
            if retained != page_ids:
                raise RuntimeError(
                    f"Host KV retained different pages for prefix group {group_id}"
                )
        inserted[group_id] = page_ids
    return inserted


def release_evicted_prefix_pages(
    *,
    eviction_result: object,
    worker_views_by_group: Mapping[int, object],
    frontier_hook: Callable[[Mapping[int, list[int]]], object] | None = None,
) -> dict[int, int]:
    """Free the pages the coordinator evicted; retire frontiers standing on them.

    ``frontier_hook`` is the M3 trajectory-frontier seam and is ``None`` unless
    the batch asked for ``prefix_trajectory_commit``: with it unset this
    function behaves exactly as before. When set it is called ONCE, after every
    group's pages are released, with the full {group_id: page_ids} map, so a
    frontier record never outlives its prefix pages across a lookup.
    """

    released: dict[int, int] = {}
    evicted_page_ids: dict[int, list[int]] = {}
    for group_pages in eviction_result.evicted_group_pages:
        group_id = int(group_pages.group_id)
        if group_id in released:
            raise RuntimeError(
                f"duplicate evicted prefix group {group_id} in eviction result"
            )
        page_ids = [_page_id(page) for page in group_pages.pages]
        if len(page_ids) != len(set(page_ids)):
            raise RuntimeError(
                f"coordinator returned duplicate evicted pages for group {group_id}"
            )
        worker_view = worker_views_by_group.get(group_id)
        if worker_view is None:
            raise RuntimeError(
                f"missing Host KV worker view for evicted prefix group {group_id}"
            )
        if page_ids:
            worker_view.release_resident_pages(page_ids)
        released[group_id] = len(page_ids)
        evicted_page_ids[group_id] = page_ids
    if frontier_hook is not None:
        frontier_hook(evicted_page_ids)
    return released


def _page_id(page: int | object) -> int:
    return int(getattr(page, "page_id", page))
