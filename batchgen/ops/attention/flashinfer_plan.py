"""FlashInfer attention planning primitives for capability 10.x and SM120 devices.

Each wrapper owns its workspace for its full lifetime, including graph replay.
Page metadata has a shape-derived capacity: unused indices after the
last indptr are ignored, avoiding a device-dependent allocation or host read.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from batchgen.runtime.kernel_compat import check_flashinfer_version


MODULE_CONTRACT = {
    "purpose": "Own FlashInfer workspace allocation, CPU-planned GQA/MLA schedules, and MLA decode execution.",
    "state_lifetime": "stateless",
    "owned_mutable_state": (),
    "allowed_collaborators": ("batchgen.runtime.kernel_compat",),
}

_WORKSPACE_BYTES = 128 * 1024 * 1024


def is_blackwell() -> bool:
    if not torch.cuda.is_available():
        return False
    capability = torch.cuda.get_device_capability()
    return capability[0] == 10 or capability == (12, 0)


def workspace(device: torch.device) -> torch.Tensor:
    """Allocate a wrapper-owned buffer; distinct plans must never alias it.

    FlashInfer allocates its device-integer and pinned-integer planning buffers
    in each wrapper constructor. The caller supplies only this float workspace.
    Reusing a plan reuses all three; a new window or graph bucket owns new ones.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)


def _window_left(sliding_window: int | None) -> int:
    return sliding_window - 1 if sliding_window is not None and sliding_window > 0 else -1


def _device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def paged_signature(*, num_queries, num_rows, max_pages, page_size, num_q_heads,
                    num_kv_heads, head_dim, dtype, device, softmax_scale=None,
                    sliding_window=None, query_shape=None):
    """Shape-only plan identity, usable before constructing any CPU metadata."""
    scale = head_dim ** -0.5 if softmax_scale is None else softmax_scale
    return (num_queries, num_rows + 1, num_q_heads, num_kv_heads, head_dim,
            head_dim, dtype, _device(device), _window_left(sliding_window), scale,
            query_shape, max_pages, page_size)


def _upload(value, device):
    """Transfer host metadata from owned pinned storage at a planning boundary.

    Each upload owns a fresh source; it is never rewritten while DMA is pending.
    CPU execution needs no staging allocation.
    """
    if device.type == "cuda":
        source = torch.empty_like(value, device="cpu", pin_memory=True)
        source.copy_(value)
    else:
        source = value
    return source.to(device, non_blocking=True)


def _refresh_query_metadata(plan, qo, lengths):
    """Update only changed host-known query layout/masks, with pinned uploads."""
    if plan.qo_cpu is None or not torch.equal(plan.qo_cpu, qo):
        rows = torch.repeat_interleave(torch.arange(len(qo) - 1), qo.diff().long())
        plan.query_rows.copy_(_upload(rows, plan.query_rows.device))
        plan.qo_cpu = qo.clone()
    valid = torch.repeat_interleave(lengths > 0, qo.diff().long())
    if plan.valid_cpu is None or not torch.equal(plan.valid_cpu, valid):
        plan.valid_queries.copy_(_upload(valid, plan.valid_queries.device))
        plan.valid_cpu = valid.clone()


def _paged_kv_metadata(
    page_table: torch.Tensor, cache_seqlens: torch.Tensor, page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compact page IDs into fixed-capacity CSR without device-to-host reads.

    Empty rows use one token in page zero; their result must be masked by the
    caller. This also avoids dereferencing a padding row's sentinel page ID.
    The caller guarantees nonempty rows fit the table and reference live pages.
    """
    batch, max_pages = page_table.shape
    if batch == 0 or max_pages == 0 or page_size <= 0:
        raise ValueError("paged attention requires a nonempty page table and positive page size")
    lengths = cache_seqlens.to(dtype=torch.int32).clamp(min=1)
    pages = (lengths + page_size - 1) // page_size
    indptr = torch.cat((pages.new_zeros(1), pages.cumsum(0, dtype=torch.int32)))
    offsets = torch.arange(batch * max_pages, dtype=torch.int32, device=page_table.device)
    rows = torch.searchsorted(indptr[1:], offsets, right=True).clamp(max=batch - 1)
    columns = (offsets - indptr[rows]).clamp(min=0, max=max_pages - 1)
    indices = page_table[rows, columns].to(dtype=torch.int32)
    indices = torch.where((offsets < indptr[-1]) & (cache_seqlens[rows] > 0), indices, 0)
    last_len = (lengths - 1) % page_size + 1
    return indptr, indices, last_len


def _cpu_indices(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.device.type != "cpu":
        raise ValueError(f"{name} must be CPU metadata prepared before the attention loop")
    if value.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must contain integer indices")
    return value.to(dtype=torch.int32).contiguous()


def _validate_indptr(qo, kv=None):
    if qo.ndim != 1 or qo.numel() < 2 or int(qo[0]) != 0 or bool((qo.diff() < 0).any()):  # gpu-sync: allow CPU metadata validated by _cpu_indices
        raise ValueError("query indptr must start at zero and be nondecreasing")
    if kv is not None and (kv.shape != qo.shape or int(kv[0]) != 0 or bool((kv.diff() < 0).any())):  # gpu-sync: allow CPU metadata validated by _cpu_indices
        raise ValueError("KV indptr must match query rows and be nondecreasing from zero")


@dataclass
class FlashInferPlan:
    """A caller-owned plan, with stable metadata addresses for graph replay.

    Planning and refresh belong to the step boundary. Layers may only run it.
    The paged backend disables split KV, so a CPU-planned upper bound can
    schedule a speculative step whose exact lengths remain on the device.
    The kernel reads refreshed device indptr/last-page lengths, never the bound.
    """

    wrapper: object
    kind: str
    signature: tuple
    valid_queries: torch.Tensor
    query_rows: torch.Tensor
    metadata: tuple = ()
    fixed_schedule: bool = False
    qo_cpu: torch.Tensor | None = None
    valid_cpu: torch.Tensor | None = None

    def matches_paged(self, signature, *, fixed_schedule):
        return (self.kind == "paged" and self.signature == signature
                and self.fixed_schedule == fixed_schedule)

    def refresh_paged(self, page_table, cache_seqlens):
        """Refresh exact device lengths once before the layer loop, without D2H."""
        rows, width = self.signature[1] - 1, self.signature[-2]
        if self.kind != "paged" or page_table.shape != (rows, width) or cache_seqlens.shape != (rows,):
            raise ValueError("page-table capacity changed; prepare a new attention plan")
        if (page_table.device != self.query_rows.device or cache_seqlens.device != page_table.device
                or page_table.dtype not in (torch.int32, torch.int64)
                or cache_seqlens.dtype not in (torch.int32, torch.int64)):
            raise ValueError("paged refresh requires integer metadata on the plan device")
        indptr, indices, last_len = _paged_kv_metadata(
            page_table, cache_seqlens, self.signature[-1]
        )
        for target, source in zip(self.metadata, (indptr, indices, last_len)):
            if source.shape != target.shape:
                raise ValueError("page-table capacity changed; prepare a new attention plan")
            target.copy_(source)
        self.valid_queries.copy_(cache_seqlens[self.query_rows] > 0)
        self.valid_cpu = None  # Device refresh supersedes the last host mask.


def prepare_ragged(
    cu_seqlens_q, cu_seqlens_k, *, num_q_heads, num_kv_heads,
    head_dim_qk, head_dim_vo=None, dtype, device, softmax_scale=None,
    sliding_window=None, previous=None,
):
    """Plan once from CPU cumulative lengths, outside graph capture/layer loops."""
    import flashinfer

    qo = _cpu_indices(cu_seqlens_q, "cu_seqlens_q")
    kv = _cpu_indices(cu_seqlens_k, "cu_seqlens_k")
    _validate_indptr(qo, kv)
    device = _device(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer planning must precede CUDA graph capture")
    head_dim_vo = head_dim_qk if head_dim_vo is None else head_dim_vo
    scale = head_dim_qk ** -0.5 if softmax_scale is None else softmax_scale
    signature = (int(qo[-1]), len(qo), num_q_heads, num_kv_heads,  # gpu-sync: allow CPU metadata validated by _cpu_indices
                 head_dim_qk, head_dim_vo, dtype, device, _window_left(sliding_window), scale)
    if previous is None or previous.signature != signature or previous.kind != "ragged":
        wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(workspace(device), kv_layout="NHD")
        previous = FlashInferPlan(wrapper, "ragged", signature,
                                  torch.empty(signature[0], dtype=torch.bool, device=device),
                                  torch.empty(signature[0], dtype=torch.long, device=device))
    _refresh_query_metadata(previous, qo, kv.diff())
    previous.wrapper.plan(
        qo, kv, num_q_heads, num_kv_heads, head_dim_qk,
        head_dim_vo=head_dim_vo, causal=True, window_left=_window_left(sliding_window),
        sm_scale=scale, q_data_type=dtype, kv_data_type=dtype, non_blocking=True,
    )
    return previous


def prepare_paged(
    qo_indptr, page_table, cache_seqlens, *, page_size, num_q_heads, num_kv_heads,
    head_dim, dtype, device, softmax_scale=None, sliding_window=None, previous=None,
    fixed_schedule=False, query_shape=None,
):
    """Plan from CPU rows; ``cache_seqlens`` may be exact reserved upper bounds.

    When planning bounds, call ``refresh_paged`` with exact device lengths
    before running any layer. Split KV is disabled so the schedule is invariant
    to shorter KV lengths. Padding pages are never consumed by valid queries.
    ``fixed_schedule`` prepares single-query rows at the full table capacity
    once; its caller must refresh before each run, including the first run.
    ``query_shape`` retains the caller's (batch, query_length) identity when
    causal queries have been flattened into those single-query rows.
    """
    import flashinfer

    check_flashinfer_version(flashinfer)
    qo = _cpu_indices(qo_indptr, "qo_indptr")
    table = _cpu_indices(page_table, "page_table")
    lengths = _cpu_indices(cache_seqlens, "cache_seqlens")
    _validate_indptr(qo)
    device = _device(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer planning must precede CUDA graph capture")
    if table.ndim != 2 or lengths.ndim != 1:
        raise ValueError("paged attention requires a matrix page table and vector cache lengths")
    if table.shape[0] == 0 or table.shape[1] == 0 or page_size <= 0:
        raise ValueError("paged attention requires a nonempty page table and positive page size")
    if len(qo) != len(lengths) + 1 or table.shape[0] != len(lengths):
        raise ValueError("query, KV lengths and page table must share the same row order")
    if bool((lengths < 0).any()) or bool((lengths > table.shape[1] * page_size).any()):  # gpu-sync: allow CPU metadata validated by _cpu_indices
        raise ValueError("cache lengths exceed the prepared page-table capacity")
    if fixed_schedule and not bool((qo.diff() == 1).all()):  # gpu-sync: allow CPU metadata validated by _cpu_indices
        raise ValueError("a fixed paged schedule requires one query per row")
    num_queries = int(qo[-1])  # gpu-sync: allow CPU metadata validated by _cpu_indices
    if query_shape is not None and (len(query_shape) != 2 or min(query_shape) <= 0
                                    or math.prod(query_shape) != num_queries):
        raise ValueError("query_shape must be positive (batch, query_length) matching the query count")
    signature = paged_signature(
        num_queries=num_queries, num_rows=len(lengths), max_pages=table.shape[1],
        page_size=page_size, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads,
        head_dim=head_dim, dtype=dtype, device=device, softmax_scale=softmax_scale,
        sliding_window=sliding_window, query_shape=query_shape,
    )
    reuse = previous is not None and previous.matches_paged(signature, fixed_schedule=fixed_schedule)
    if fixed_schedule and reuse:
        # One query per row and no split KV give a length-independent schedule.
        # The caller refreshes device page IDs and exact lengths before run().
        return previous
    planned_lengths = torch.full_like(lengths, table.shape[1] * page_size) if fixed_schedule else lengths
    indptr, indices, last_len = _paged_kv_metadata(table, planned_lengths, page_size)
    if not reuse:
        qo_buf = _upload(qo, device)
        buffers = tuple(_upload(value, device) for value in (indptr, indices, last_len))
        wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            workspace(device), kv_layout="NHD", backend="fa2", use_cuda_graph=True,
            qo_indptr_buf=qo_buf, paged_kv_indptr_buf=buffers[0],
            paged_kv_indices_buf=buffers[1], paged_kv_last_page_len_buf=buffers[2],
        )
        previous = FlashInferPlan(wrapper, "paged", signature,
                                  torch.empty(num_queries, dtype=torch.bool, device=device),
                                  torch.empty(num_queries, dtype=torch.long, device=device),
                                  buffers, fixed_schedule)
    if fixed_schedule:
        previous.query_rows.copy_(torch.arange(num_queries, device=device))
        previous.valid_queries.copy_(_upload(lengths > 0, device))
    else:
        _refresh_query_metadata(previous, qo, lengths)
    previous.wrapper.plan(
        qo, indptr, indices, last_len, num_q_heads, num_kv_heads, head_dim, page_size,
        causal=True, window_left=_window_left(sliding_window), sm_scale=signature[9],
        q_data_type=dtype, kv_data_type=dtype, disable_split_kv=True, non_blocking=True,
    )
    return previous


@dataclass
class FlashInferMLAPlan:
    wrapper: object
    signature: tuple
    valid_rows: torch.Tensor


def prepare_mla_decode(page_table, cache_seqlens, *, page_size, num_heads,
                       head_dim_ckv, head_dim_kpe, dtype, device, softmax_scale,
                       previous=None):
    """Plan once at the step boundary; FA2 MLA scheduling needs exact CPU lengths.

    The SM100 CUTLASS backend does not return LSE. The portable FA2 MLA backend
    supports both LSE and strided views of the packed BF16 latent cache.
    """
    from flashinfer.mla import BatchMLAPagedAttentionWrapper

    table = _cpu_indices(page_table, "page_table")
    lengths = _cpu_indices(cache_seqlens, "cache_seqlens")
    device = torch.device(device)
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("FlashInfer MLA planning must precede CUDA graph capture")
    if table.ndim != 2 or lengths.shape != (table.shape[0],):
        raise ValueError("MLA page table and cache lengths must have the same rows")
    if bool((lengths < 0).any()) or bool((lengths > table.shape[1] * page_size).any()):  # gpu-sync: allow CPU metadata validated by _cpu_indices
        raise ValueError("MLA cache lengths exceed the page-table capacity")
    indptr, indices, _ = _paged_kv_metadata(table, lengths, page_size)
    qo = torch.arange(len(lengths) + 1, dtype=torch.int32)
    signature = (len(lengths), num_heads, head_dim_ckv, head_dim_kpe,
                 page_size, dtype, device, softmax_scale)
    if previous is None or previous.signature != signature:
        wrapper = BatchMLAPagedAttentionWrapper(workspace(device), backend="fa2")
        previous = FlashInferMLAPlan(wrapper, signature, (lengths > 0).to(device, non_blocking=True))
    else:
        previous.valid_rows.copy_((lengths > 0).to(device, non_blocking=True))
    previous.wrapper.plan(qo, indptr, indices, lengths.clamp(min=1), num_heads,
                          head_dim_ckv, head_dim_kpe, page_size, causal=True,
                          sm_scale=softmax_scale, q_data_type=dtype, kv_data_type=dtype)
    return previous


def run_mla_decode(query, blocked_k, head_dim_v, softmax_scale, plan):
    """Return [B, 1, H, Dv] output and natural-log [B, H, 1] LSE."""
    if plan is None:
        raise ValueError("Blackwell MLA LSE requires a flashinfer_plan prepared from CPU metadata")
    expected = (query.shape[0], query.shape[2], head_dim_v, query.shape[-1] - head_dim_v,
                blocked_k.shape[1], query.dtype, query.device, softmax_scale)
    if plan.signature != expected or blocked_k.shape[2] != 1 or blocked_k.dtype != query.dtype:
        raise ValueError("FlashInfer MLA plan does not match query or paged KV geometry")
    # Each slice preserves the page stride and aliases the original KV storage.
    out, lse_b2 = plan.wrapper.run(
        query[:, 0, :, :head_dim_v], query[:, 0, :, head_dim_v:],
        blocked_k[:, :, 0, :head_dim_v], blocked_k[:, :, 0, head_dim_v:],
        return_lse=True,
    )
    out = out.masked_fill(~plan.valid_rows[:, None, None], 0).unsqueeze(1)
    lse = (lse_b2.float() * math.log(2.0)).masked_fill(~plan.valid_rows[:, None], -torch.inf)
    return out, lse.unsqueeze(-1)
