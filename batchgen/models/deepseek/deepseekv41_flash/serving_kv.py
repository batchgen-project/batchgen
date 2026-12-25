"""CSA2 byte storage. A native 64-token page ID leases all its side records."""

from __future__ import annotations

import inspect
import logging
import os
import tempfile

import torch

from batchgen.cuda_graph.vmm_arena import VmmArena
from batchgen_kernels.ue8m0 import ceil_to_ue8m0

from .csa2 import QuantizedKV

MODULE_CONTRACT = {
    "purpose": "Own V4.1 auxiliary KV pages and restore them across DP rank changes.",
    "state_lifetime": ("process", "phase", "round"),
    "owned_mutable_state": (
        "SidePages.compressed",
        "SidePages.indexer",
        "SidePages.tails",
        "SidePages.side_ptrs",
        "SidePages.history",
        "SidePages.lengths",
        "HostPages.data",
        "HostPages.mapped",
        "PagedKV.window",
        "PagedKV.window_ptrs",
        "PagedKV.table",
        "PagedKV.host_table",
        "PagedKV.pages",
        "PagedKV.arena",
        "PagedKV.v4_window",
        "PagedKV.v4_compressed",
        "PagedKV.v4_ptrs",
        "PagedKV.v4_q_buf",
        "SidePages.v4_q_buf",
        "SidePages.v4_meta_cache",
    ),
    "allowed_collaborators": (
        "batchgen.cuda_graph.vmm_arena",
        "batchgen.models.deepseek.deepseekv41_flash.csa2",
        "batchgen_kernels.ue8m0",
        "flash_mla",
        "batchgen_kernels.triton.dsv41_microops",
    ),
}


def _sm90_flash_mla_ops(device):
    if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] != 9:
        return None
    try:
        import flash_mla
        from flash_mla import flash_mla_with_kvcache
        from flash_mla.flash_mla_interface import FlashMLASchedMeta
    except (ImportError, OSError) as exc:
        logging.warning("SM90 FlashMLA unavailable, using Triton CSA2: %s", exc)
        return None
    probe = getattr(flash_mla, "has_legacy", None)
    if not (probe() if probe else "use_legacy" in inspect.signature(flash_mla_with_kvcache).parameters):
        logging.warning("FlashMLA lacks legacy SM90 support, using Triton CSA2")
        return None
    return flash_mla_with_kvcache, FlashMLASchedMeta


def quantize_bf16_to_v4_parts(kv_bf16):
    groups = kv_bf16[..., :448].float().unflatten(-1, (7, 64))
    scale = ceil_to_ue8m0(groups.abs().amax(-1).clamp_min(1e-4) / 448)
    nope = (groups / scale.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    rope = kv_bf16[..., 448:].contiguous().view(torch.uint8)
    data = torch.cat((nope.flatten(-2).view(torch.uint8), rope), -1)
    exponent = (scale.view(torch.int32) >> 23).to(torch.uint8)
    return data, torch.nn.functional.pad(exponent, (0, 1))


def scatter_v4_rows(pool_v4, flat_rows, data_u8, scale_u8):
    # The public token stride is nominal. Data and scales are separate per page.
    pages = pool_v4.view(len(pool_v4), -1)
    rows = flat_rows.flatten()
    page, offset = rows // 64, rows % 64
    pages[:, :64 * 576].view(-1, 64, 576)[page, offset] = data_u8.reshape(-1, 576)
    pages[:, 64 * 576:].view(-1, 64, 8)[page, offset] = scale_u8.reshape(-1, 8)


def convert_window_528_pages_to_v4(raw, pool_v4, rows):
    values = QuantizedKV(raw[..., :512].view(torch.float8_e4m3fn),
                         raw[..., 512:].view(torch.float8_e8m0fnu)).dequantize()
    scatter_v4_rows(pool_v4, rows, *quantize_bf16_to_v4_parts(values))


def convert_compressed_288_pages_to_v4(raw, pool_v4, rows):
    values = QuantizedKV(raw[..., :256], raw[..., 256:].view(torch.float8_e4m3fn)).dequantize()
    scatter_v4_rows(pool_v4, rows, *quantize_bf16_to_v4_parts(values))


def restore_v4_window_reference(windows, v4_windows, local, slots, positions):
    """Rebuild the 3-page slot ring from committed 528-byte rows (eager reference)."""
    # Mask unused bytes before dequantization. Partial pages can contain NaNs.
    offsets = torch.arange(64, device=local.device)
    columns = (positions[:, None] + 63) // 64 - 1 - offsets[:3]
    pages = local.gather(1, columns.clamp_min(0))
    valid = (columns[..., None] >= 0) & (
        columns[..., None] * 64 + offsets < positions[:, None, None]
    )
    src = (pages[..., None] * 64 + offsets).masked_fill(~valid, 0).flatten()
    ring_pages = slots[:, None] * 3 + (columns.clamp_min(0) % 3)
    dst = (ring_pages[..., None] * 64 + offsets).masked_fill(~valid, 0)
    for pool, v4 in zip(windows, v4_windows):
        raw = pool.index_select(0, src).masked_fill_(~valid.reshape(-1, 1), 0)
        convert_window_528_pages_to_v4(raw, v4, dst)


def restore_v4_compressed_reference(sides, v4_compressed, local, live, positions, scratch):
    """Rebuild compressed V4 rows from committed FP4 side pages (eager reference)."""
    offsets = torch.arange(64, device=local.device)
    ncols = local.size(1)
    local, live = local.flatten(), live.flatten()
    for i, pool in sides.items():
        n = pool.size(1)
        for start in range(0, local.numel(), 64):
            block = slice(start, start + 64)
            pages = local[block].masked_fill(~live[block], scratch)
            idx = torch.arange(start, start + len(pages), device=local.device)
            ends = positions.index_select(0, idx // ncols)
            valid = ((idx % ncols)[:, None] * n + offsets[:n]
                     < ends[:, None] // (64 // n))
            raw = pool.index_select(0, pages).masked_fill_(~valid[..., None], 0)
            rows = pages[:, None] * n + offsets[:n]
            convert_compressed_288_pages_to_v4(
                raw, v4_compressed[i], rows.masked_fill(~valid, scratch * n)
            )


def page_layout(c, page_size):
    """Per-page side tensors. A pair never straddles a physical page."""
    yield "length", (1,), torch.int64
    yield "history", (c.engram_max_ngram_size - 1,), torch.int64
    for i in c.kv_source_layer_ids:
        r = c.compress_ratios[i]
        if r not in (1, 2) or page_size % r:
            raise ValueError("CSA2 requires whole ratio-1 or ratio-2 groups")
        if r == 2:
            yield ("tail", i), (2, c.head_dim), torch.float32
        for kind, d, group in (
            ("compressed", c.head_dim, 16),
            ("index", c.index_head_dim, 32),
        ):
            if d % group:
                raise ValueError(f"invalid {kind} group width")
            yield (kind, i), (page_size // r, d // 2 + d // group), torch.uint8


def page_bytes(c, page_size):
    return sum(
        torch.Size(shape).numel() * dtype.itemsize
        for _, shape, dtype in page_layout(c, page_size)
    )


def tail_page_for_length(
    table: torch.Tensor, length: torch.Tensor, page_size: int = 64,
) -> torch.Tensor:
    """Return the last committed physical page per row, or -1 for an empty row."""
    if table.ndim != 2 or length.shape != table.shape[:1] or page_size <= 0:
        raise ValueError("expected a page table and one length per row")
    if any(t.dtype not in (torch.int32, torch.int64) for t in (table, length)):
        raise ValueError("expected integer page IDs and lengths")
    torch._assert_async(
        ((length >= 0) & (length <= table.size(1) * page_size)).all(),
        "V4.1 length outside page table",
    )
    if not table.size(1):
        return torch.full_like(length, -1, dtype=torch.long)
    col = (length.long() - 1).clamp_min(0) // page_size
    page = table.gather(1, col[:, None]).flatten().long()
    torch._assert_async(((length == 0) | (page >= 0)).all(), "missing V4.1 tail page")
    return page.masked_fill(length == 0, -1)


class SidePages:
    """Data and exponent bytes are adjacent inside each token record."""

    def __init__(self, c, page_size, count, data):
        self.page_size = page_size
        self.count = count
        if (
            data.numel() != count * page_bytes(c, page_size)
            or data.dtype != torch.uint8
            or not data.is_contiguous()
        ):
            raise ValueError("wrong V4.1 side arena size or dtype")
        fields = {}
        offset = 0
        for name, shape, dtype in page_layout(c, page_size):
            end = offset + count * torch.Size(shape).numel() * dtype.itemsize
            fields[name] = data[offset:end].view(dtype).view(count, *shape)
            offset = end
        self.lengths = fields["length"].flatten()
        self.history = fields["history"]
        self.tails = {
            i: fields["tail", i]
            for i in c.kv_source_layer_ids
            if c.compress_ratios[i] == 2
        }
        self.compressed = {i: fields["compressed", i] for i in c.kv_source_layer_ids}
        self.indexer = {i: fields["index", i] for i in c.kv_source_layer_ids}
        self.side_ptrs = None
        if data.is_cuda:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_window_pool_ptrs,
            )

            comp_layers = tuple(c.kv_source_layer_ids)
            tail_layers = tuple(self.tails)
            self.side_ptrs = {
                "comp_layers": comp_layers,
                "tail_layers": tail_layers,
                "compressed": dsv41_window_pool_ptrs([self.compressed[i] for i in comp_layers]),
                "indexer": dsv41_window_pool_ptrs([self.indexer[i] for i in comp_layers]),
                "tails": (
                    dsv41_window_pool_ptrs([self.tails[i] for i in tail_layers])
                    if tail_layers else torch.empty(0, dtype=torch.int64, device=data.device)
                ),
                "ratios": torch.tensor(
                    [c.compress_ratios[i] for i in comp_layers], dtype=torch.int32, device=data.device
                ),
            }
        self.v4_ops = self.v4_window = self.v4_compressed = self.v4_meta_cache = None
        self.v4_q_buf = None

    @classmethod
    def empty(cls, c, page_size, count, device):
        data = torch.zeros(
            count * page_bytes(c, page_size), dtype=torch.uint8, device=device
        )
        return cls(c, page_size, count, data)

    def read_state(
        self, table: torch.Tensor, lengths: torch.Tensor, *, limit: int | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Gather Engram history and odd compressor tails. Empty rows use DEAD and zero."""
        pages = tail_page_for_length(table, lengths, self.page_size)
        torch._assert_async((pages < (self.count if limit is None else limit)).all(), "invalid V4.1 tail page")
        ids = pages.clamp_min(0)
        torch._assert_async(
            ((lengths == 0) | (self.lengths[ids] == lengths)).all(),
            "missing or stale V4.1 auxiliary host prefix",
        )
        history = self.history[ids].masked_fill((lengths == 0)[:, None], -1)
        tails = {
            i: pool[ids].masked_fill((lengths % 2 == 0)[:, None, None], 0)
            for i, pool in self.tails.items()
        }
        return history, tails

    def commit_metadata(
        self, table: torch.Tensor, starts: torch.Tensor, counts: torch.Tensor,
        history: torch.Tensor | None, tails: dict[int, torch.Tensor] | None, *, scratch: int,
        interval_width: int | None = None,
    ) -> None:
        """Publish CSA2Batch.history (previous IDs + interval) and per-token tails.

        A missing payload leaves that field untouched. Length-only callers
        supply the interval width explicitly.
        Each touched page must be privately leased. The caller publishes packed
        KV and index records separately. Zero accepted tokens only touch scratch.
        """
        p = self.page_size
        width = interval_width
        if history is not None:
            h = self.history.size(1)
            if (history.ndim != 2 or history.dtype not in (torch.int32, torch.int64)
                    or history.size(0) != len(starts) or history.size(1) < h
                    or (width is not None and history.size(1) != h + width)):
                raise ValueError("invalid V4.1 history geometry")
            width = history.size(1) - h
        if (width is None or table.ndim != 2 or starts.shape != table.shape[:1] or counts.shape != starts.shape
                or (tails is not None and tails.keys() != self.tails.keys())
                or not 0 <= scratch < self.count):
            raise ValueError("invalid V4.1 commit geometry")
        if tails is None:
            tails = {}
        for i, raw in tails.items():
            if raw.shape != (len(starts), width, *self.tails[i].shape[1:]) or raw.dtype != torch.float32:
                raise ValueError("expected FP32 compressor tails per interval token")
        ends = starts + counts
        torch._assert_async(
            ((starts >= 0) & (counts >= 0) & (counts <= width) & (ends <= table.size(1) * p)).all(),
            "invalid V4.1 commit interval",
        )
        if not width or not table.size(1):
            return
        # At most ceil((width + p - 1) / p) pages, even for unaligned starts.
        rows = torch.arange(len(starts), device=starts.device)
        if history is not None:
            offsets = torch.arange(h, device=starts.device)
        pages = min(table.size(1), (width + 2 * p - 2) // p)
        # Tile long prompts without scanning the full context on decode.
        for j in range(0, pages, 64):
            delta = torch.arange(j, min(pages, j + 64), device=starts.device)
            col = starts[:, None] // p + delta
            live = (counts[:, None] > 0) & (col * p < ends[:, None])
            dest = table.gather(1, col.masked_fill(~live, 0).long()).long().masked_fill(~live, scratch)
            torch._assert_async(
                (~live | ((dest >= 0) & (dest < self.count) & (dest != scratch))).all(),
                "missing private V4.1 page",
            )
            stop = torch.minimum(ends[:, None], (col + 1) * p).masked_fill(~live, 0)
            taken = (stop - starts[:, None]).clamp_min(0)
            dest = dest.flatten()
            if history is not None:
                ids = history[rows[:, None, None], taken[..., None] + offsets]
                ids = ids.long().masked_fill(~live[..., None], -1)
                self.history.index_copy_(0, dest, ids.flatten(0, 1))
            for i, raw in tails.items():
                last = raw[rows[:, None], (taken - 1).clamp_min(0)]
                values = last.masked_fill((stop % 2 == 0)[..., None, None], 0)
                self.tails[i].index_copy_(0, dest, values.flatten(0, 1))
            self.lengths.index_copy_(0, dest, stop.long().flatten())

    def restore_pages(
        self, host: HostPages, host_table: torch.Tensor, table: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Copy committed host pages into private local leases and return their live mask.

        Host IDs may repeat across rows. The last local page is reserved for
        masked writes. No length readback is needed, including for empty rows.
        """
        if (host.page_size != self.page_size or table.shape != host_table.shape
                or table.ndim != 2 or lengths.shape != table.shape[:1]):
            raise ValueError("incompatible V4.1 restore geometry")
        p = self.page_size
        ends = (torch.arange(table.size(1), device=table.device) + 1) * p
        live = ends - p < lengths[:, None]
        torch._assert_async(
            ((lengths >= 0) & (lengths <= table.size(1) * p)).all(),
            "V4.1 admission exceeds the host page table",
        )
        torch._assert_async(
            (~live | ((table >= 0) & (table < self.count - 1)
                      & (host_table >= 0) & (host_table < host.count))).all(),
            "missing committed V4.1 pages at admission",
        )
        src = host.mapped
        remote = host_table.masked_fill(~live, host.scratch).long()
        local = table.masked_fill(~live, self.count - 1).long()
        expected = torch.minimum(ends, lengths[:, None])
        torch._assert_async(
            (~live | (src.lengths[remote] == expected)).all(),
            "missing or stale V4.1 auxiliary host prefix",
        )
        # Bound the largest gathered payload independently of context length.
        for j in range(0, table.size(1), 64):
            block = slice(j, j + 64)
            a, b = remote[:, block].flatten(), local[:, block].flatten()
            for old, new in ((src.compressed, self.compressed), (src.indexer, self.indexer)):
                for i, pool in new.items():
                    pool.index_copy_(0, b, old[i].index_select(0, a))
            stop = expected[:, block].masked_fill(~live[:, block], 0).flatten()
            self.history.index_copy_(0, b, src.history[a].masked_fill((stop == 0)[:, None], -1))
            for i, pool in self.tails.items():
                pool.index_copy_(0, b, src.tails[i][a].masked_fill((stop % 2 == 0)[:, None, None], 0))
            self.lengths.index_copy_(0, b, stop)
        return live


class _MappedBytes:
    def __init__(self, address, nbytes):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (address, False),
            "version": 3,
        }


class HostPages:
    """One shared, registered backing per worker cohort, including handoff.

    Native pages hold the AoS window. The extra page per rank is private
    padding for masked CUDA graph writes and never appears in a page table.
    """

    def __init__(self, c, view, page_size, device, rank, world_size):
        from cuda.bindings import runtime

        self.view = view
        count = view.get_stats().num_total_pages
        if count <= 0:
            raise ValueError("empty V4.1 host page pool")
        self.count = count
        self.scratch = count + rank
        self.page_size = page_size
        size = (count + world_size) * page_bytes(c, page_size)
        dist = torch.distributed
        if (
            not dist.is_initialized()
            or dist.get_world_size() != world_size
            or dist.get_rank() != rank
        ):
            raise RuntimeError("V4.1 host KV requires the planned single-node group")
        owner = (
            tempfile.NamedTemporaryFile(dir="/dev/shm", prefix="batchgen-v41-")
            if rank == 0 else None
        )
        try:
            path = [owner.name if owner else None]
            if owner:
                os.ftruncate(owner.fileno(), size)
            dist.broadcast_object_list(path, src=0)
            if os.stat(path[0]).st_size != size:
                raise ValueError("workers disagree about V4.1 host geometry")
            self.data = torch.from_file(
                path[0], shared=True, size=size, dtype=torch.uint8
            )
            dist.barrier()
        finally:
            if owner:
                owner.close()
        self.device = device
        with torch.cuda.device(device):
            status, = runtime.cudaHostRegister(self.data.data_ptr(), size, 2)
            if int(status):
                raise RuntimeError(f"V4.1 host KV registration failed: {status}")
            try:
                status, address = runtime.cudaHostGetDevicePointer(self.data.data_ptr(), 0)
                if int(status) or not address:
                    raise RuntimeError(f"V4.1 host KV mapping failed: {status}")
                raw = torch.as_tensor(_MappedBytes(int(address), size), device=device)
                if raw.data_ptr() != int(address):
                    raise RuntimeError("V4.1 host KV must use a zero-copy mapping")
                self.mapped = SidePages(c, page_size, count + world_size, raw)
            except BaseException:
                runtime.cudaHostUnregister(self.data.data_ptr())
                raise

    def restore_prefix_side_pages(
        self, host_table: torch.Tensor, lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Read boundary state for prefill. Compressed and index pages stay mapped."""
        return self.mapped.read_state(host_table, lengths, limit=self.count)

    def store_prefill_side_pages(
        self, host_table: torch.Tensor, starts: torch.Tensor, ends: torch.Tensor,
        history: torch.Tensor, tails: dict[int, torch.Tensor],
        compressed: dict[int, torch.Tensor], indexer: dict[int, torch.Tensor],
    ) -> None:
        """Publish [start, end) from CSA2Batch.history, tails, compressed and keys.

        Inputs have one lane per query token, including incomplete pairs.
        Only complete groups are scattered. Pages intersecting the interval
        must be private, including a partially filled first page.
        """
        dst, p = self.mapped, self.page_size
        if (host_table.ndim != 2 or starts.shape != host_table.shape[:1] or ends.shape != starts.shape
                or history.ndim != 2 or history.size(0) != len(starts)):
            raise ValueError("invalid V4.1 prefill geometry")
        if compressed.keys() != dst.compressed.keys() or indexer.keys() != dst.indexer.keys():
            raise ValueError("missing V4.1 side source")
        width = history.size(1) - dst.history.size(1)
        if tails.keys() != dst.tails.keys() or width < 0:
            raise ValueError("invalid V4.1 prefill metadata")
        for pools, values in ((dst.compressed, compressed), (dst.indexer, indexer), (dst.tails, tails)):
            for i, pool in pools.items():
                shape = pool.shape[1:] if pools is dst.tails else pool.shape[2:]
                if values[i].shape != (len(starts), width, *shape) or values[i].dtype != pool.dtype:
                    raise ValueError(f"invalid V4.1 prefill payload for layer {i}")
        counts = ends - starts
        torch._assert_async(
            ((starts >= 0) & (ends <= host_table.size(1) * p)
             & (counts >= 0) & (counts <= width)).all(),
            "invalid V4.1 prefill segment",
        )
        # A page needed by two rows can only be read, even if just one
        # of them appends. Check leases before publishing any payload.
        columns = torch.arange(host_table.size(1), device=starts.device) * p
        used = columns < ends[:, None]
        written = used & (columns + p > starts[:, None]) & (counts[:, None] > 0)
        ids, order = host_table.masked_fill(~used, -1).flatten().sort()
        writes = written.flatten()[order]
        torch._assert_async(
            ((ids[1:] != ids[:-1]) | ~(writes[1:] | writes[:-1])).all(),
            "shared writable V4.1 prefill page",
        )
        lanes = torch.arange(width, device=starts.device)
        pos = starts[:, None] + lanes
        live = lanes < counts[:, None]
        if host_table.size(1) == 0:
            return
        pages = host_table.gather(1, (pos // p).masked_fill(~live, 0)).long()
        torch._assert_async(
            (~live | ((pages >= 0) & (pages < self.count))).all(), "missing V4.1 prefill page"
        )
        for i, pool in dst.compressed.items():
            slots = pool.size(1)
            ratio = p // slots
            valid = live & (pos % ratio == ratio - 1)
            rows = (pages * slots + pos % p // ratio).masked_fill(~valid, self.scratch * slots)
            for target, raw in ((pool, compressed[i]), (dst.indexer[i], indexer[i])):
                target.flatten(0, 1).index_copy_(
                    0, rows.flatten(), raw.masked_fill(~valid[..., None], 0).flatten(0, 1)
                )
        dst.commit_metadata(host_table, starts, counts, history, tails, scratch=self.scratch)

    def close(self):
        if self.mapped is None:
            return
        from cuda.bindings import runtime

        with torch.cuda.device(self.device):
            torch.cuda.synchronize(self.device)
            status, = runtime.cudaHostUnregister(self.data.data_ptr())
            if int(status):
                raise RuntimeError(f"V4.1 host KV unregister failed: {status}")
        self.mapped = self.data = None


class PagedKV:
    """Decode views stay fixed across replays. Row zero is never leased."""

    def __init__(self, c, primary, host, capacity, max_length, device):
        self.host = host
        self.page_size = p = primary.config.page_size_tokens
        if p != host.page_size:
            raise ValueError("GPU and host V4.1 page geometries disagree")
        self.max_length = max_length
        self.capacity = capacity
        self.window = []
        for i in range(c.num_hidden_layers):
            k, v = primary.get_layer_kv_cache(i)
            if (
                v is not None
                or k.dtype != torch.float8_e4m3fn
                or k.device != device
                or k.shape[1:] != (p, 1, c.head_dim + c.head_dim // 32)
                or not k.is_contiguous()
            ):
                raise ValueError("V4.1 requires contiguous [pages,64,1,528] E4M3 K")
            self.window.append(k.view(torch.uint8).flatten(0, 2))
        self.window_ptrs = None
        if self.window[0].is_cuda:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_window_pool_ptrs,
            )

            self.window_ptrs = dsv41_window_pool_ptrs(self.window)
        self.num_pages = self.window[0].size(0) // p
        if not self.num_pages or any(k.shape != self.window[0].shape for k in self.window):
            raise ValueError("inconsistent V4.1 layer page counts")
        self.arena = None
        cols = (max_length + p - 1) // p
        storage = primary.get_cuda_graph_page_table_storage()
        if storage.size(1) < cols:
            raise ValueError("worker page table cannot hold the planned V4.1 context")
        self.table = torch.full(
            (capacity + 1, cols), -1, dtype=torch.int64, device=device
        )
        self.host_table = torch.full_like(self.table, -1)
        ops = _sm90_flash_mla_ops(device)
        self.v4_window = self.v4_compressed = None
        if device.type == "cuda":
            count = self.num_pages + 1
            size = side_bytes = count * page_bytes(c, p)
            if ops is not None:
                if p != 64 or c.head_dim != 512:
                    raise ValueError("SM90 V4 requires 64-token pages and head_dim=512")
                # Window attention reads at most sliding_window=128 tokens (<=3
                # 64-token pages) per active slot. Ring-index v4_window by slot
                # so HBM stays O(capacity) (~0.56 GiB) instead of O(num_pages).
                win_pages = (self.capacity + 1) * 3
                comp_pages = {
                    i: (count * (64 // c.compress_ratios[i]) + 63) // 64
                    for i in c.kv_source_layer_ids
                }
                # VmmArena aligns each carve to 256 bytes. V4 pages are aligned.
                size += (-size % 256) + (win_pages * len(self.window) + sum(comp_pages.values())) * 37376
            self.arena = VmmArena(device, size, chunk_bytes=64 << 20)
            self.arena.map()
            try:
                raw = self.arena.carve((side_bytes,), torch.uint8)
                self.pages = SidePages(c, p, count, raw.zero_())
                if ops is not None:
                    def carve(n):
                        return self.arena.carve((n, 64, 1, 584), torch.uint8)

                    self.v4_window = [carve(win_pages) for _ in self.window]
                    self.v4_compressed = {i: carve(n) for i, n in comp_pages.items()}
            except BaseException:
                torch.cuda.synchronize(device)
                self.suspend()
                raise
        else:
            self.pages = SidePages.empty(c, p, self.num_pages + 1, device)
        self.pages.v4_ops = ops
        self.pages.v4_window = self.v4_window
        self.pages.v4_compressed = self.v4_compressed
        self.pages.v4_meta_cache = {} if ops is not None else None
        self.v4_q_buf = None
        if ops is not None:
            # Decode layers share a stream and overwrite only the local heads.
            self.v4_q_buf = torch.zeros(
                (capacity, 1, 64, c.head_dim), dtype=torch.bfloat16, device=device
            )
        self.pages.v4_q_buf = self.v4_q_buf
        self.v4_ptrs = None
        if self.v4_compressed is not None:
            from batchgen_kernels.triton.dsv41_microops import (
                dsv41_window_pool_ptrs,
            )

            # VMM keeps virtual addresses across suspend/resume. Build the
            # restore tables once so admission never copies host metadata.
            layers = list(self.v4_compressed)
            self.v4_ptrs = {
                "window": dsv41_window_pool_ptrs(self.v4_window),
                "side": dsv41_window_pool_ptrs([self.pages.compressed[i] for i in layers]),
                "compressed": dsv41_window_pool_ptrs([self.v4_compressed[i] for i in layers]),
                "ratios": torch.tensor(
                    [c.compress_ratios[i] for i in layers], dtype=torch.int32, device=device
                ),
            }

    def suspend(self):
        # The owner has drained all outstanding graph work at phase exit.
        if self.arena is not None and self.arena.is_mapped:
            self.arena.unmap()

    def resume(self):
        if self.arena is not None and not self.arena.is_mapped:
            self.arena.map()
            # New admissions restore all live pages from their host leases.
            self.pages.lengths.zero_()
            self.table.fill_(-1)
            self.host_table.fill_(-1)

    def restore(
        self, slots: torch.Tensor, positions: torch.Tensor, *, columns: int | None = None,
    ) -> None:
        """Restore side pages after primary admission. Shared host ancestors are read-only."""
        if not len(slots):
            return
        local = self.table.index_select(0, slots)[:, :columns]
        remote = self.host_table.index_select(0, slots)[:, :columns]
        live = self.pages.restore_pages(self.host, remote, local, positions)
        if self.v4_window is not None and local.size(1):
            self._restore_v4(slots, local, positions, live)

    def restore_v4_window(self, slots, positions, *, columns=None):
        """Refresh only the 3-page slot-ring V4 window after a slot move."""
        if self.v4_window is None or not len(slots):
            return
        if self.v4_ptrs is not None:
            self._restore_v4_fused(slots, positions, columns, compressed=False)
            return
        local = self.table.index_select(0, slots)[:, :columns]
        restore_v4_window_reference(self.window, self.v4_window, local, slots, positions)

    def _restore_v4_fused(self, slots, positions, columns, *, compressed):
        # One launch per kind covers every layer. Lanes outside the committed
        # prefix are skipped, so no scratch rows or host readback are needed.
        from batchgen_kernels.triton.dsv41_microops import dsv41_v4_restore

        cols = self.table.size(1) if columns is None else min(columns, self.table.size(1))
        dsv41_v4_restore(
            self.window_ptrs, self.v4_ptrs["window"], self.table, slots, positions,
            kind="window", columns=cols,
        )
        if compressed and len(self.v4_compressed):
            dsv41_v4_restore(
                self.v4_ptrs["side"], self.v4_ptrs["compressed"], self.table, slots, positions,
                kind="compressed", columns=cols, ratios=self.v4_ptrs["ratios"],
            )

    def _restore_v4(self, slots, local, positions, live):
        if self.v4_ptrs is not None:
            self._restore_v4_fused(slots, positions, local.size(1), compressed=True)
            return
        restore_v4_window_reference(self.window, self.v4_window, local, slots, positions)
        restore_v4_compressed_reference(
            self.pages.compressed, self.v4_compressed, local, live, positions, self.num_pages
        )
