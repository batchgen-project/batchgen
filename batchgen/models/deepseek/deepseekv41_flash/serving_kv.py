"""CSA2 byte storage. A native 64-token page ID leases all its side records."""

from __future__ import annotations

import os
import tempfile

import torch

from batchgen.cuda_graph.vmm_arena import VmmArena

MODULE_CONTRACT = {
    "purpose": "Own V4.1 auxiliary KV pages and restore them across DP rank changes.",
    "state_lifetime": ("process", "phase", "round"),
    "owned_mutable_state": (
        "SidePages.compressed",
        "SidePages.indexer",
        "SidePages.tails",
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
    ),
    "allowed_collaborators": (
        "batchgen.cuda_graph.vmm_arena",
        "batchgen_kernels.triton.dsv41_microops",
    ),
}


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

    @classmethod
    def empty(cls, c, page_size, count, device):
        data = torch.zeros(
            count * page_bytes(c, page_size), dtype=torch.uint8, device=device
        )
        return cls(c, page_size, count, data)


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
        if device.type == "cuda":
            size = (self.num_pages + 1) * page_bytes(c, p)
            self.arena = VmmArena(device, size, chunk_bytes=64 << 20)
            self.arena.map()
            try:
                raw = self.arena.carve((size,), torch.uint8)
                self.pages = SidePages(c, p, self.num_pages + 1, raw.zero_())
            except BaseException:
                torch.cuda.synchronize(device)
                self.suspend()
                raise
        else:
            self.pages = SidePages.empty(c, p, self.num_pages + 1, device)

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

    def restore(self, slots, positions, *, columns=None):
        """The worker has already loaded the primary window at admission."""
        if not len(slots):
            return
        local = self.table.index_select(0, slots)[:, :columns]
        remote = self.host_table.index_select(0, slots)[:, :columns]
        torch._assert_async(
            ((positions >= 0) & (positions <= local.size(1) * self.page_size)).all(),
            "V4.1 admission exceeds the host page table",
        )
        live = (
            torch.arange(local.size(1), device=local.device) * self.page_size
            < positions[:, None]
        )
        torch._assert_async(
            (~live | ((local >= 0) & (local < self.num_pages)
                      & (remote >= 0) & (remote < self.host.count))).all(),
            "missing committed V4.1 pages at admission",
        )
        src = self.host.mapped
        dst = self.pages
        # Mask at fixed shape so admission does not need length readback.
        first = remote[:, 0].clamp_min(0)
        head = local[:, 0]
        torch._assert_async(
            ((head >= 0) & (head < self.num_pages)
             & (remote[:, 0] >= 0) & (first < self.host.count)).all(),
            "missing first V4.1 page",
        )
        torch._assert_async(
            ((positions == 0) | (src.lengths[first] == positions)).all(),
            "missing or stale V4.1 auxiliary host prefix",
        )
        for old, new in (
            (src.compressed, dst.compressed),
            (src.indexer, dst.indexer),
        ):
            for layer, pool in new.items():
                # Bound temporary storage independently of deployment length.
                for j in range(0, local.size(1), 64):
                    block = slice(j, j + 64)
                    a = remote[:, block].masked_fill(~live[:, block], self.host.scratch)
                    b = local[:, block].masked_fill(~live[:, block], self.num_pages)
                    pool.index_copy_(0, b.flatten(), old[layer].index_select(0, a.flatten()))
        dst.lengths.index_copy_(0, head, positions.long())
        dst.history.index_copy_(
            0, head, torch.where((positions > 0)[:, None], src.history[first], -1)
        )
        for i in dst.tails:
            dst.tails[i].index_copy_(
                0, head, torch.where(
                    (positions % 2 == 1)[:, None, None], src.tails[i][first], 0
                )
            )
