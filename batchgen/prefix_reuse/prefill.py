"""Validated prefix-cache lookup helpers for prefill admission."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence


@dataclass(frozen=True)
class PrefixCachePrefillLookup:
    lookup_results: tuple[object, ...]
    attached_tokens: tuple[int, ...]
    compute_cached_tokens: tuple[int, ...]

    @property
    def has_hit(self) -> bool:
        return any(tokens > 0 for tokens in self.compute_cached_tokens)


@dataclass(frozen=True)
class PrefixCacheSequenceState:
    lookup_result: object
    attached_tokens: int
    compute_cached_tokens: int
    commit_attachment_handles: tuple[int, ...] = ()
    # In-wave prefix pool: the planner's chain of segment Host pages per KV
    # group, used instead of a coordinator lookup result.
    planned_shared_page_ids: Mapping[int, tuple[int, ...]] = field(
        default_factory=dict
    )
    # The wave plan's restore decision for this row: the trajectory snapshot
    # boundary its compute start was raised to, or 0 for no restore. Only a
    # row whose plan materialized its frontier carries a boundary; the KDA
    # restore applies to exactly those rows.
    trajectory_restore_boundary: int = 0

    @property
    def attachment_handle(self) -> int:
        return int(getattr(self.lookup_result, "attachment_handle", 0))

    @property
    def shared_page_ids(self) -> tuple[int, ...]:
        """Group-0 Host pages this sequence reads but does not own."""

        return self.shared_page_ids_for_group(0)

    def shared_page_ids_for_group(self, group_id: int) -> tuple[int, ...]:
        if self.attached_tokens == 0:
            return ()
        if self.lookup_result is None:
            return tuple(self.planned_shared_page_ids.get(int(group_id), ()))
        spans = [
            span
            for span in getattr(self.lookup_result, "materialization_spans", ())
            if int(span.group_id) == int(group_id)
        ]
        if len(spans) != 1:
            raise RuntimeError(
                f"prefix state needs exactly one span for KV group {group_id}"
            )
        return tuple(int(page.page_id) for page in spans[0].pages)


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


def lookup_prefix_cache_for_prefill(
    *,
    coordinator: object,
    namespace_digest: Sequence[int],
    prompt_token_ids: Sequence[Sequence[int]],
    page_size_tokens: int,
    num_groups: int = 1,
    max_cached_tokens: Sequence[int] | None = None,
    namespaces: Sequence[Sequence[int]] | None = None,
) -> PrefixCachePrefillLookup:
    """Attach page-aligned prefixes in request order.

    A reusable prefix is resident in every configured KV group, so a hit must
    come back as one span per group (``num_groups``), all covering the same
    tokens. A raw full hit remains fully attached in Host memory, but the
    compute path recomputes the last prompt token so it can produce the first
    output token.
    """

    page_size = int(page_size_tokens)
    if page_size <= 0:
        raise ValueError("page_size_tokens must be positive")

    digest = [int(value) for value in namespace_digest]
    results: list[object] = []
    attached_tokens: list[int] = []
    compute_cached_tokens: list[int] = []
    try:
        if namespaces is not None and len(namespaces) != len(prompt_token_ids):
            raise ValueError("prefix namespaces must match prompt rows")
        if max_cached_tokens is not None and len(max_cached_tokens) != len(prompt_token_ids):
            raise ValueError("prefix artifact limits must match prompt rows")
        for index, prompt in enumerate(prompt_token_ids):
            if _is_contiguous_cpu_int_tensor(prompt):
                token_ids = prompt
                prompt_len = int(prompt.numel())
            else:
                token_ids = [int(token_id) for token_id in prompt]
                prompt_len = len(token_ids)
            if prompt_len == 0:
                raise ValueError("prefix cache lookup requires a non-empty prompt")
            limit = prompt_len if max_cached_tokens is None else max_cached_tokens[index]
            if not 0 <= limit <= prompt_len:
                raise ValueError("invalid prefix artifact token limit")
            row_digest = (
                digest
                if namespaces is None
                else [int(value) for value in namespaces[index]]
            )
            lookup_tokens = token_ids if limit == prompt_len else token_ids[:limit]
            result = coordinator.lookup_and_attach(row_digest, lookup_tokens)
            results.append(result)
            cached = _validate_lookup_result(
                result=result,
                prompt_length=prompt_len,
                page_size_tokens=page_size,
                num_groups=num_groups,
            )
            if cached > limit:
                raise RuntimeError("prefix lookup exceeded the available state-artifact boundary")
            attached_tokens.append(cached)
            compute_cached_tokens.append(
                prompt_len - 1 if cached == prompt_len else cached
            )
    except Exception:
        for result in results:
            handle = int(getattr(result, "attachment_handle", 0))
            if handle:
                coordinator.release_attachment(handle)
        raise

    return PrefixCachePrefillLookup(
        lookup_results=tuple(results),
        attached_tokens=tuple(attached_tokens),
        compute_cached_tokens=tuple(compute_cached_tokens),
    )


def release_prefix_lookup_attachments(
    *, coordinator: object, lookup: PrefixCachePrefillLookup
) -> None:
    for result in lookup.lookup_results:
        handle = int(getattr(result, "attachment_handle", 0))
        if handle:
            coordinator.release_attachment(handle)


def estimate_prefix_cached_pages_for_prefill(
    *,
    coordinator: object,
    namespace_digest: Sequence[int],
    prompt_token_ids: Sequence[int],
    page_size_tokens: int,
) -> int:
    """Estimate reusable Host pages without attaching or evicting them."""
    page_size = int(page_size_tokens)
    if page_size <= 0:
        raise ValueError("page_size_tokens must be positive")
    if _is_contiguous_cpu_int_tensor(prompt_token_ids):
        token_ids = prompt_token_ids
        prompt_len = int(prompt_token_ids.numel())
    else:
        token_ids = [int(token_id) for token_id in prompt_token_ids]
        prompt_len = len(token_ids)
    if prompt_len == 0:
        raise ValueError("prefix cache estimate requires a non-empty prompt")
    result = coordinator.estimate_lookup(
        [int(value) for value in namespace_digest], token_ids
    )
    cached = int(result.common_cached_tokens)
    if cached < 0 or cached > prompt_len:
        raise RuntimeError(
            "prefix cache estimate returned an invalid token count: "
            f"cached={cached}, prompt_length={prompt_len}"
        )
    if cached % page_size:
        raise RuntimeError(
            "prefix cache estimate returned a non-page-aligned hit: "
            f"cached={cached}, page_size={page_size}"
        )
    return cached // page_size


def _validate_lookup_result(
    *,
    result: object,
    prompt_length: int,
    page_size_tokens: int,
    num_groups: int = 1,
) -> int:
    cached = int(result.common_cached_tokens)
    handle = int(result.attachment_handle)
    if cached < 0 or cached > int(prompt_length):
        raise RuntimeError(
            "prefix cache returned an invalid token count: "
            f"cached={cached}, prompt_length={prompt_length}"
        )
    if cached % int(page_size_tokens) != 0:
        raise RuntimeError(
            "prefix cache returned a non-page-aligned hit: "
            f"cached={cached}, page_size={page_size_tokens}"
        )
    if (cached == 0) != (handle == 0):
        raise RuntimeError(
            "prefix cache attachment handle does not match lookup hit state"
        )

    spans = list(getattr(result, "materialization_spans", ()))
    if cached == 0:
        if spans:
            raise RuntimeError("prefix cache miss returned materialization spans")
        return 0
    groups = int(num_groups)
    group_ids = sorted(int(span.group_id) for span in spans)
    if len(spans) != groups or group_ids != list(range(groups)):
        raise RuntimeError(
            "prefix lookup needs exactly one span per KV group: "
            f"groups={groups}, spans={group_ids}"
        )
    expected_pages = cached // int(page_size_tokens)
    for span in spans:
        if int(span.raw_end_token) != cached:
            raise RuntimeError(
                "prefix materialization span does not cover the attached prefix"
            )
        if len(span.pages) != expected_pages:
            raise RuntimeError(
                "prefix materialization span page count mismatch: "
                f"group={int(span.group_id)}, got={len(span.pages)}, "
                f"expected={expected_pages}"
            )
    return cached
